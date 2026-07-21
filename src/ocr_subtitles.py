from __future__ import annotations

import json
import re
import subprocess
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np

from .media import require_ffmpeg
from .models import SubtitleSegment


_HAN = re.compile(r"[\u3400-\u9fff]")


@dataclass(slots=True)
class OcrObservation:
    time: float
    text: str
    score: float


def _video_size(path: str | Path) -> tuple[int, int]:
    result = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=width,height", "-of", "json", str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    stream = json.loads(result.stdout)["streams"][0]
    return int(stream["width"]), int(stream["height"])


def _even(value: float) -> int:
    return max(2, int(value) // 2 * 2)


def _normalize(text: str) -> str:
    text = re.sub(r"\s+", "", text.strip())
    text = text.replace("|", "").replace("丨", "")
    # Font viền trắng trong video thường khiến OCR đọc 了 thành số 7.
    text = re.sub(r"(?<=[\u3400-\u9fff])7$", "了", text)
    return text


def _similar(left: str, right: str) -> bool:
    if left == right:
        return True
    if min(len(left), len(right)) >= 4 and (left in right or right in left):
        return True
    return SequenceMatcher(None, left, right).ratio() >= 0.60


def _representative(items: list[OcrObservation]) -> str:
    """Choose the most central OCR variant, then prefer its confidence and length."""
    best_text = items[0].text
    best_key = (-1.0, -1.0, -1)
    for item in items:
        agreement = sum(SequenceMatcher(None, item.text, other.text).ratio() for other in items)
        key = (agreement, item.score, len(item.text))
        if key > best_key:
            best_key = key
            best_text = item.text
    return best_text


def observations_to_segments(
    observations: list[OcrObservation], sample_interval: float
) -> list[SubtitleSegment]:
    groups: list[tuple[float, float, list[OcrObservation]]] = []
    current: list[OcrObservation] = []
    start = 0.0
    last_seen = 0.0

    def close(end: float) -> None:
        nonlocal current
        if current:
            groups.append((start, max(start + sample_interval, end), current))
            current = []

    for item in observations:
        if not item.text:
            if current and item.time - last_seen > sample_interval * 2.1:
                close(last_seen + sample_interval)
            continue
        if not current:
            current = [item]
            start = item.time
        elif _similar(_representative(current), item.text):
            current.append(item)
        else:
            close(item.time)
            current = [item]
            start = item.time
        last_seen = item.time
    close(last_seen + sample_interval)

    merged: list[tuple[float, float, str]] = []
    for group_start, group_end, items in groups:
        text = _representative(items)
        if merged and group_start - merged[-1][1] <= 1.5 and _similar(merged[-1][2], text):
            old_start, _, old_text = merged[-1]
            chosen = text if len(text) > len(old_text) else old_text
            merged[-1] = (old_start, group_end, chosen)
        else:
            merged.append((group_start, group_end, text))

    usable = [
        (start, end, text)
        for start, end, text in merged
        if len(_HAN.findall(text)) >= 2 and end - start >= 0.2
    ]
    return [
        SubtitleSegment(index, start, end, text)
        for index, (start, end, text) in enumerate(usable, 1)
    ]


def transcribe_burned_subtitles(
    video_path: str | Path,
    sample_fps: float = 2.0,
    crop_top: float = 0.5625,
    crop_bottom: float = 0.65625,
) -> list[SubtitleSegment]:
    """Read large, single-line Douyin captions using fast recognition-only OCR.

    The crop covers the usual lower-centre caption band. If the video does not use
    that layout, the caller can safely fall back to speech recognition.
    """
    require_ffmpeg()
    try:
        from rapidocr import RapidOCR
    except ImportError as exc:
        raise RuntimeError("Thiếu RapidOCR. Chạy lại install.ps1.") from exc

    width, height = _video_size(video_path)
    crop_x = _even(width * 0.05)
    crop_width = _even(width * 0.90)
    crop_y = _even(height * crop_top)
    crop_height = _even(height * (crop_bottom - crop_top))
    frame_bytes = crop_width * crop_height * 3
    interval = 1.0 / sample_fps
    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(video_path),
        "-vf", f"fps={sample_fps},crop={crop_width}:{crop_height}:{crop_x}:{crop_y}",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1",
    ]
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if process.stdout is None or process.stderr is None:
        raise RuntimeError("Không mở được luồng khung hình FFmpeg cho OCR.")

    engine = RapidOCR()
    observations: list[OcrObservation] = []
    frame_index = 0
    try:
        while True:
            raw = process.stdout.read(frame_bytes)
            if len(raw) < frame_bytes:
                break
            frame = np.frombuffer(raw, dtype=np.uint8).reshape(crop_height, crop_width, 3)
            result = engine(frame, use_det=False, use_cls=False, use_rec=True)
            text = _normalize(result.txts[0]) if result and result.txts else ""
            score = float(result.scores[0]) if result and result.scores else 0.0
            if score < 0.72 or not _HAN.search(text):
                text = ""
            observations.append(OcrObservation(frame_index * interval, text, score))
            frame_index += 1
    finally:
        process.stdout.close()
    stderr = process.stderr.read().decode("utf-8", errors="replace")
    return_code = process.wait()
    if return_code != 0:
        raise RuntimeError(f"FFmpeg OCR thất bại: {stderr.strip()}")
    return observations_to_segments(observations, interval)
