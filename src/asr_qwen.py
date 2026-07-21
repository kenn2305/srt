from __future__ import annotations

import gc
import re
from pathlib import Path
from typing import Any

from .media import duration, split_audio
from .models import SubtitleSegment


_END_PUNCTUATION = re.compile(r"[。！？!?…]$")


def _release_cuda() -> None:
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def _timestamp_value(item: Any, name: str, default: float) -> float:
    value = getattr(item, name, None)
    if value is None and isinstance(item, dict):
        value = item.get(name)
    return float(default if value is None else value)


def _timestamp_text(item: Any) -> str:
    value = getattr(item, "text", None)
    if value is None and isinstance(item, dict):
        value = item.get("text", "")
    return str(value or "")


def timestamps_to_segments(items: list[Any], offset: float = 0.0) -> list[SubtitleSegment]:
    segments: list[SubtitleSegment] = []
    buffer: list[str] = []
    start: float | None = None
    end = 0.0
    for item in items:
        text = _timestamp_text(item)
        item_start = _timestamp_value(item, "start_time", end)
        item_end = _timestamp_value(item, "end_time", item_start + 0.1)
        if start is None:
            start = item_start
        buffer.append(text)
        end = item_end
        current = "".join(buffer).strip()
        should_break = bool(_END_PUNCTUATION.search(current)) or (end - start >= 5.5)
        if should_break and current:
            segments.append(SubtitleSegment(0, offset + start, offset + end, current))
            buffer, start = [], None
    if buffer and start is not None:
        segments.append(SubtitleSegment(0, offset + start, offset + end, "".join(buffer).strip()))
    return segments


def transcribe_video_audio(
    audio_path: str | Path,
    asr_model: str,
    aligner_model: str,
    work_dir: str | Path,
) -> list[SubtitleSegment]:
    """Run ASR and alignment sequentially so both models never occupy VRAM together."""
    try:
        import torch
        from qwen_asr import Qwen3ASRModel, Qwen3ForcedAligner
    except ImportError as exc:
        raise RuntimeError("Thiếu Qwen3-ASR. Chạy: pip install -U qwen-asr") from exc
    if not torch.cuda.is_available():
        raise RuntimeError("Qwen3-ASR cần CUDA cho tốc độ thực tế. PyTorch hiện chưa nhận GPU NVIDIA.")

    audio = Path(audio_path)
    parts = [audio]
    if duration(audio) > 295:
        parts = split_audio(audio, Path(work_dir) / "audio_parts")

    all_segments: list[SubtitleSegment] = []
    offset = 0.0
    for part in parts:
        asr = Qwen3ASRModel.from_pretrained(
            asr_model,
            dtype=torch.float16,
            device_map="cuda:0",
            max_inference_batch_size=1,
            max_new_tokens=4096,
        )
        result = asr.transcribe(audio=str(part), language="Chinese")[0]
        transcript = result.text.strip()
        del result, asr
        _release_cuda()

        aligner = Qwen3ForcedAligner.from_pretrained(
            aligner_model, dtype=torch.float16, device_map="cuda:0"
        )
        aligned = aligner.align(audio=str(part), text=transcript, language="Chinese")[0]
        all_segments.extend(timestamps_to_segments(list(aligned), offset))
        del aligned, aligner
        _release_cuda()
        offset += duration(part)

    for index, segment in enumerate(all_segments, 1):
        segment.id = index
    if not all_segments:
        raise RuntimeError("ASR không nhận được lời thoại trong video.")
    return all_segments

