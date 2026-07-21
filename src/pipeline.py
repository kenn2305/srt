from __future__ import annotations

import json
import re
import shutil
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from .asr_qwen import transcribe_video_audio
from .diarization import diarize
from .media import duration, extract_audio, extract_context_frames
from .models import PipelineSettings, SubtitleSegment, VideoContext
from .ollama_client import OllamaClient
from .ocr_subtitles import transcribe_burned_subtitles
from .srt_utils import read_srt, subtitle_qc, write_srt
from .translator import ContextTranslator


def _job_name(path: Path) -> str:
    safe = re.sub(r"[^a-zA-Z0-9_-]+", "_", path.stem).strip("_") or "video"
    return f"{datetime.now():%Y%m%d_%H%M%S}_{safe}"


class LocalSrtPipeline:
    def __init__(self, settings: PipelineSettings):
        self.settings = settings

    def run(
        self,
        input_path: str | Path,
        progress: Callable[[str], None] | None = None,
    ) -> tuple[list[SubtitleSegment], VideoContext, Path, list[str]]:
        source = Path(input_path)
        if not source.exists():
            raise FileNotFoundError(source)
        if (
            source.suffix.lower() != ".srt"
            and self.settings.enable_diarization
            and not self.settings.hf_token.strip()
        ):
            raise RuntimeError(
                "Bạn đã bật phân vai nhưng chưa nhập Hugging Face token. "
                "Hãy nhập token hoặc tắt 'Phân biệt người nói' trước khi chạy."
            )
        job_dir = Path(self.settings.output_dir) / _job_name(source)
        job_dir.mkdir(parents=True, exist_ok=True)
        run_started = time.perf_counter()
        timings: dict[str, float] = {}

        def report(message: str) -> None:
            if progress:
                try:
                    progress(message)
                except Exception:
                    # Tab có thể mất kết nối trong job dài; xử lý nền vẫn phải hoàn tất.
                    pass

        def timed(stage: str, started: float) -> None:
            timings[stage] = round(time.perf_counter() - started, 2)

        audio_path: Path | None = None
        if source.suffix.lower() == ".srt":
            started = time.perf_counter()
            report("Đọc SRT nguồn")
            segments = read_srt(source)
            shutil.copy2(source, job_dir / "source.srt")
            timed("read_source_srt", started)
        else:
            segments: list[SubtitleSegment] = []
            if self.settings.enable_ocr:
                started = time.perf_counter()
                report("Đọc phụ đề tiếng Trung trên video bằng OCR")
                try:
                    ocr_segments = transcribe_burned_subtitles(source)
                    covered = sum(item.duration for item in ocr_segments)
                    video_seconds = duration(source)
                    if len(ocr_segments) >= 3 and covered >= min(8.0, video_seconds * 0.15):
                        segments = ocr_segments
                        report(f"OCR nhận được {len(segments)} câu; bỏ qua ASR")
                except Exception as exc:
                    report(f"OCR không dùng được ({exc}); chuyển sang ASR")
                timed("ocr", started)
            if not segments:
                started = time.perf_counter()
                report("Tách âm thanh 16 kHz")
                audio_path = extract_audio(source, job_dir / "audio_16k.wav")
                report("Nhận dạng lời thoại tiếng Trung và căn thời gian")
                segments = transcribe_video_audio(
                    audio_path, self.settings.asr_model, self.settings.aligner_model, job_dir
                )
                timed("asr_and_alignment", started)
            write_srt(job_dir / "source.srt", segments, translated=False)
            if self.settings.enable_diarization:
                started = time.perf_counter()
                if audio_path is None:
                    report("Tách âm thanh để phân biệt người nói")
                    audio_path = extract_audio(source, job_dir / "audio_16k.wav")
                report("Phân biệt người nói")
                segments = diarize(
                    audio_path, segments, self.settings.hf_token, self.settings.known_speakers
                )
                timed("diarization", started)

        client = OllamaClient(self.settings.ollama_url, self.settings.llm_model)
        translator = ContextTranslator(client)
        visual_context: dict[str, object] | None = None
        if source.suffix.lower() != ".srt" and self.settings.enable_visual_context:
            started = time.perf_counter()
            report("Đọc khung hình để xác định nhân vật, giới tính và vai trò")
            try:
                frames = extract_context_frames(source, job_dir / "context_frames")
                visual_context = translator.analyze_visual_context(
                    [str(path) for _, path in frames],
                    [timestamp for timestamp, _ in frames],
                    source.name,
                )
                (job_dir / "visual_context.json").write_text(
                    json.dumps(visual_context, ensure_ascii=False, indent=2), encoding="utf-8"
                )
            except Exception as exc:
                client.unload()
                raise RuntimeError(
                    f"Không phân tích được khung hình nên đã dừng để tránh dịch sai ngữ cảnh: {exc}"
                ) from exc
            timed("visual_context", started)

        started = time.perf_counter()
        report("Phân tích toàn cảnh, nhân vật và cách xưng hô")
        context = translator.analyze_context(segments, visual_context, source.name)
        (job_dir / "context.json").write_text(
            json.dumps(context.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
        )
        timed("context_analysis", started)

        started = time.perf_counter()
        report("Dịch theo ngữ cảnh")
        segments = translator.translate(
            segments, context, self.settings.style, self.settings.custom_style,
            self.settings.chunk_size, report,
        )
        timed("translation", started)
        if self.settings.enable_second_pass:
            started = time.perf_counter()
            report("Biên tập lần hai để câu Việt tự nhiên và đúng thời lượng")
            segments = translator.polish(segments, context, self.settings.style)
            timed("second_pass", started)
        client.unload()

        output_srt = write_srt(job_dir / "translated_vi.srt", segments)
        issues = subtitle_qc(segments)
        segments_path = job_dir / "segments.json"
        segments_path.write_text(
            json.dumps([s.to_dict() for s in segments], ensure_ascii=False, indent=2), encoding="utf-8"
        )
        timings["total"] = round(time.perf_counter() - run_started, 2)
        manifest = {
            "completed_at": datetime.now().isoformat(timespec="seconds"),
            "source": str(source.resolve()),
            "job_dir": str(job_dir.resolve()),
            "output_srt": str(output_srt.resolve()),
            "segments_json": str(segments_path.resolve()),
            "context_json": str((job_dir / "context.json").resolve()),
            "issues": issues,
            "timings": timings,
        }
        (job_dir / "result.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        latest_path = Path(self.settings.output_dir) / "latest_result.json"
        latest_path.parent.mkdir(parents=True, exist_ok=True)
        latest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        report("Hoàn tất")
        return segments, context, output_srt, issues
