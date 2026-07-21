from __future__ import annotations

import json
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any

import gradio as gr

from src.hardware import detect_hardware
from src.models import PipelineSettings, SubtitleSegment, VoiceProfile
from src.pipeline import LocalSrtPipeline
from src.srt_utils import subtitle_qc, write_srt
from src.tts_vieneu import synthesize_dub


PROFILE = detect_hardware()
SEGMENT_HEADERS = ["ID", "Bắt đầu", "Kết thúc", "Người nói", "Tiếng Trung", "Tiếng Việt"]
VOICE_HEADERS = ["Người nói", "Giọng preset", "File giọng mẫu (tùy chọn)", "Tốc độ", "Cảm xúc"]
PRESET_VOICES = [
    "Minh Đức", "Phạm Tuyên", "Thái Sơn", "Xuân Vĩnh", "Thanh Bình",
    "Trúc Ly", "Ngọc Linh", "Đoan Trang", "Mai Anh", "Thục Đoan",
    "Minh Triết", "Thùy Dung", "Quang Sơn", "Ngọc Trân",
]


def _rows(value: Any) -> list[list[Any]]:
    if value is None:
        return []
    if hasattr(value, "values"):
        return value.values.tolist()
    return list(value)


def _serialize_segments(segments: list[SubtitleSegment]) -> list[dict[str, Any]]:
    return [segment.to_dict() for segment in segments]


def _deserialize_segments(data: list[dict[str, Any]]) -> list[SubtitleSegment]:
    return [SubtitleSegment(**item) for item in data]


def _segment_table(segments: list[SubtitleSegment]) -> list[list[Any]]:
    return [[s.id, round(s.start, 3), round(s.end, 3), s.speaker, s.source, s.target] for s in segments]


def _voice_table(segments: list[SubtitleSegment]) -> list[list[Any]]:
    speakers = sorted({segment.speaker for segment in segments})
    return [
        [speaker, PRESET_VOICES[index % len(PRESET_VOICES)], "", 1.0, "tự nhiên"]
        for index, speaker in enumerate(speakers)
    ]


def process(
    input_path: Any,
    style: str,
    custom_style: str,
    asr_model: str,
    llm_model: str,
    known_speakers: float,
    ocr_enabled: bool,
    visual_context_enabled: bool,
    diarization_enabled: bool,
    hf_token: str,
    second_pass: bool,
    progress=gr.Progress(),
):
    if not input_path:
        raise gr.Error("Hãy chọn video hoặc SRT nguồn.")
    input_paths = input_path if isinstance(input_path, list) else [input_path]
    settings = PipelineSettings(
        style=style,
        custom_style=(custom_style or "").strip(),
        asr_model=(asr_model or PROFILE.asr_model).strip(),
        llm_model=(llm_model or PROFILE.llm_model).strip(),
        known_speakers=int(known_speakers or 0),
        hf_token=(hf_token or "").strip(),
        enable_ocr=bool(ocr_enabled),
        enable_visual_context=bool(visual_context_enabled),
        enable_diarization=bool(diarization_enabled),
        enable_second_pass=bool(second_pass),
    )
    pipeline = LocalSrtPipeline(settings)
    output_srts: list[Path] = []
    context_items: list[dict[str, Any]] = []
    qc_sections: list[str] = []
    segments: list[SubtitleSegment] = []
    context = None
    for index, path in enumerate(input_paths, 1):
        def safe_progress(message: str, i: int = index) -> None:
            try:
                progress((i - 1) / len(input_paths), desc=f"Video {i}/{len(input_paths)} · {message}")
            except Exception:
                pass

        try:
            segments, context, output_srt, issues = pipeline.run(
                path, safe_progress,
            )
        except Exception as exc:
            raise gr.Error(f"Lỗi ở {Path(path).name}: {exc}") from exc
        output_srts.append(output_srt)
        context_items.append({"file": Path(path).name, **context.to_dict()})
        if issues:
            qc_sections.append(f"**{Path(path).name}:**\n" + "\n".join(f"- {x}" for x in issues))
        else:
            qc_sections.append(f"**{Path(path).name}:** ✅ Không phát hiện lỗi kỹ thuật.")
        result_path = output_srt.parent / "result.json"
        if result_path.exists():
            result_info = json.loads(result_path.read_text(encoding="utf-8"))
            seconds = result_info.get("timings", {}).get("total")
            if seconds is not None:
                qc_sections[-1] += f"\n\n⏱️ Tổng thời gian: **{seconds} giây**."

    download_path: Path = output_srts[0]
    if len(output_srts) > 1:
        download_path = Path("outputs") / f"batch_srt_{datetime.now():%Y%m%d_%H%M%S}.zip"
        download_path.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(download_path, "w", zipfile.ZIP_DEFLATED) as archive:
            for position, srt_path in enumerate(output_srts, 1):
                archive.write(srt_path, arcname=f"{position:02d}_{srt_path.parent.name}.srt")
    qc = "\n\n".join(qc_sections)
    return (
        _serialize_segments(segments),
        _segment_table(segments),
        _voice_table(segments),
        json.dumps(context_items, ensure_ascii=False, indent=2),
        qc,
        str(download_path.resolve()),
        str(output_srts[-1].resolve()),
    )


def restore_latest():
    latest_path = Path("outputs/latest_result.json")
    if not latest_path.exists():
        raise gr.Error("Chưa có kết quả đã lưu để khôi phục.")
    info = json.loads(latest_path.read_text(encoding="utf-8"))
    segments_path = Path(info["segments_json"])
    context_path = Path(info["context_json"])
    output_srt = Path(info["output_srt"])
    if not segments_path.exists() or not context_path.exists() or not output_srt.exists():
        raise gr.Error("Bộ kết quả gần nhất không còn đầy đủ trên ổ đĩa.")
    segments = _deserialize_segments(json.loads(segments_path.read_text(encoding="utf-8")))
    context = json.loads(context_path.read_text(encoding="utf-8"))
    issues = info.get("issues", [])
    qc = "✅ Đã khôi phục kết quả gần nhất."
    if issues:
        qc += "\n\n" + "\n".join(f"- {item}" for item in issues)
    seconds = info.get("timings", {}).get("total")
    if seconds is not None:
        qc += f"\n\n⏱️ Tổng thời gian: **{seconds} giây**."
    resolved = str(output_srt.resolve())
    return (
        _serialize_segments(segments),
        _segment_table(segments),
        _voice_table(segments),
        json.dumps(context, ensure_ascii=False, indent=2),
        qc,
        resolved,
        resolved,
    )


def save_edits(state: list[dict[str, Any]], table: Any, current_srt: str):
    segments = _deserialize_segments(state or [])
    by_id = {segment.id: segment for segment in segments}
    for row in _rows(table):
        if len(row) < 6:
            continue
        item = by_id.get(int(row[0]))
        if item:
            item.start, item.end = float(row[1]), float(row[2])
            item.speaker, item.source, item.target = str(row[3]), str(row[4]), str(row[5])
    path = Path(current_srt) if current_srt else Path("outputs/edited_vi.srt")
    path = path.with_name("translated_vi_edited.srt")
    write_srt(path, segments)
    issues = subtitle_qc(segments)
    qc = "✅ Đã lưu; không phát hiện lỗi kỹ thuật." if not issues else "⚠️ " + "\n".join(issues)
    resolved = str(path.resolve())
    return _serialize_segments(segments), resolved, qc, resolved


def make_dub(state: list[dict[str, Any]], voice_table: Any, current_srt: str, progress=gr.Progress()):
    segments = _deserialize_segments(state or [])
    if not segments:
        raise gr.Error("Chưa có phụ đề để tạo giọng.")
    profiles: list[VoiceProfile] = []
    for row in _rows(voice_table):
        if len(row) >= 5:
            profiles.append(VoiceProfile(
                speaker=str(row[0]), voice=str(row[1]),
                reference_audio=str(row[2]).strip() or None,
                speed=float(row[3]), emotion=str(row[4]),
            ))
    output_dir = Path(current_srt).parent if current_srt else Path("outputs/dub")
    progress(0, desc="Tạo giọng Việt theo từng nhân vật")
    try:
        result = synthesize_dub(segments, profiles, output_dir)
    except Exception as exc:
        raise gr.Error(str(exc)) from exc
    return str(result.resolve())


with gr.Blocks(title="Douyin Local SRT") as demo:
    gr.Markdown(
        "# Douyin → SRT Việt chạy local\n"
        f"**Máy hiện tại:** {PROFILE.gpu_name} · {PROFILE.vram_mb} MB VRAM · {PROFILE.label}\n\n"
        "Luồng chất lượng: nhận dạng → phân vai → hiểu toàn cảnh → dịch → QC → SRT → giọng riêng từng nhân vật."
    )
    segment_state = gr.State([])
    current_srt = gr.State("")
    with gr.Row():
        with gr.Column(scale=2):
            input_file = gr.File(
                label="Một hoặc nhiều video Douyin/SRT tiếng Trung",
                type="filepath", file_count="multiple",
            )
            with gr.Row():
                style = gr.Dropdown(["Tự nhiên", "Nghiêm túc", "Hài hước"], value="Tự nhiên", label="Phong cách")
                known_speakers = gr.Number(value=0, precision=0, minimum=0, maximum=20, label="Số người nói (0 = tự dò)")
            custom_style = gr.Textbox(label="Yêu cầu văn phong riêng", placeholder="Ví dụ: phim cổ trang, xưng hô huynh–muội…")
            with gr.Accordion("Cấu hình model local", open=False):
                asr_model = gr.Textbox(value=PROFILE.asr_model, label="Qwen3-ASR")
                llm_model = gr.Textbox(value=PROFILE.llm_model, label="Model Ollama dịch")
                ocr_enabled = gr.Checkbox(
                    value=True,
                    label="Ưu tiên phụ đề Trung có sẵn trên video (OCR nhanh và chính xác hơn ASR)",
                )
                visual_context_enabled = gr.Checkbox(
                    value=True,
                    label="Phân tích khung hình để xác định đúng nhân vật, giới tính và cách xưng hô",
                )
                diarization_enabled = gr.Checkbox(
                    value=False,
                    label="Phân biệt người nói bằng pyannote (cần Hugging Face token)",
                )
                hf_token = gr.Textbox(type="password", label="Hugging Face token (miễn phí, chỉ cần cho pyannote)")
                second_pass = gr.Checkbox(
                    value=False,
                    label="Biên tập toàn bộ lần hai (chậm hơn; câu lỗi vẫn luôn được tự dịch lại)",
                )
            run_button = gr.Button("Phân tích và tạo SRT", variant="primary")
            restore_button = gr.Button("Khôi phục kết quả gần nhất")
        with gr.Column(scale=1):
            context_box = gr.Code(label="Hồ sơ ngữ cảnh", language="json")
            qc_box = gr.Markdown("Chưa chạy.")
            srt_output = gr.File(label="Tải SRT tiếng Việt")

    subtitle_table = gr.Dataframe(
        headers=SEGMENT_HEADERS,
        datatype=["number", "number", "number", "str", "str", "str"],
        column_count=6, interactive=True, label="Soát và sửa phụ đề",
    )
    save_button = gr.Button("Lưu các chỉnh sửa vào SRT")

    gr.Markdown("## Giọng đọc theo nhân vật\nChỉ dùng giọng mẫu khi bạn có quyền/được sự đồng ý của chủ giọng.")
    voice_table = gr.Dataframe(
        headers=VOICE_HEADERS,
        datatype=["str", "str", "str", "number", "str"],
        column_count=5, interactive=True,
        label="Mỗi SPEAKER chọn một giọng preset hoặc đường dẫn WAV mẫu 3–5 giây",
    )
    dub_button = gr.Button("Tạo WAV lồng tiếng local")
    dub_output = gr.Audio(label="Giọng lồng tiếng", type="filepath")

    run_button.click(
        process,
        inputs=[input_file, style, custom_style, asr_model, llm_model, known_speakers,
                ocr_enabled, visual_context_enabled, diarization_enabled, hf_token, second_pass],
        outputs=[segment_state, subtitle_table, voice_table, context_box, qc_box, srt_output, current_srt],
    )
    restore_button.click(
        restore_latest,
        outputs=[segment_state, subtitle_table, voice_table, context_box, qc_box, srt_output, current_srt],
    )
    save_button.click(
        save_edits, [segment_state, subtitle_table, current_srt],
        [segment_state, srt_output, qc_box, current_srt],
    )
    dub_button.click(make_dub, [segment_state, voice_table, current_srt], dub_output)


if __name__ == "__main__":
    demo.queue(default_concurrency_limit=1).launch(inbrowser=True)
