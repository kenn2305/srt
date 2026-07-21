from __future__ import annotations

import re
from pathlib import Path

from .models import SubtitleSegment


_BLOCK_RE = re.compile(
    r"(?ms)^\s*(\d+)\s*\n"
    r"(\d{1,2}:\d{2}:\d{2}[,.]\d{3})\s*-->\s*(\d{1,2}:\d{2}:\d{2}[,.]\d{3}).*?\n"
    r"(.*?)(?=\n{2,}|\Z)"
)


def parse_timestamp(value: str) -> float:
    hours, minutes, rest = value.replace(",", ".").split(":")
    return int(hours) * 3600 + int(minutes) * 60 + float(rest)


def format_timestamp(seconds: float) -> str:
    milliseconds = max(0, round(seconds * 1000))
    hours, milliseconds = divmod(milliseconds, 3_600_000)
    minutes, milliseconds = divmod(milliseconds, 60_000)
    secs, milliseconds = divmod(milliseconds, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{milliseconds:03d}"


def parse_srt(text: str) -> list[SubtitleSegment]:
    normalized = text.replace("\r\n", "\n").lstrip("\ufeff")
    segments: list[SubtitleSegment] = []
    for match in _BLOCK_RE.finditer(normalized):
        raw_text = " ".join(line.strip() for line in match.group(4).splitlines() if line.strip())
        segments.append(
            SubtitleSegment(
                id=len(segments) + 1,
                start=parse_timestamp(match.group(2)),
                end=parse_timestamp(match.group(3)),
                source=raw_text,
            )
        )
    if not segments:
        raise ValueError("Không đọc được mục phụ đề nào từ file SRT.")
    return segments


def read_srt(path: str | Path) -> list[SubtitleSegment]:
    return parse_srt(Path(path).read_text(encoding="utf-8-sig"))


def render_srt(segments: list[SubtitleSegment], translated: bool = True) -> str:
    blocks: list[str] = []
    for index, segment in enumerate(segments, 1):
        text = segment.target.strip() if translated and segment.target.strip() else segment.source.strip()
        blocks.append(
            f"{index}\n{format_timestamp(segment.start)} --> {format_timestamp(segment.end)}\n{text}"
        )
    return "\n\n".join(blocks) + "\n"


def write_srt(path: str | Path, segments: list[SubtitleSegment], translated: bool = True) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(render_srt(segments, translated), encoding="utf-8-sig")
    return output


def subtitle_qc(segments: list[SubtitleSegment], max_cps: float = 22.0) -> list[str]:
    issues: list[str] = []
    previous_end = 0.0
    for segment in segments:
        text = segment.target.strip() or segment.source.strip()
        cps = len(text) / segment.duration
        if not text:
            issues.append(f"#{segment.id}: trống")
        if segment.end <= segment.start:
            issues.append(f"#{segment.id}: thời gian kết thúc không hợp lệ")
        if segment.start < previous_end - 0.15:
            issues.append(f"#{segment.id}: chồng thời gian với câu trước")
        if cps > max_cps:
            issues.append(f"#{segment.id}: quá nhanh ({cps:.1f} ký tự/giây)")
        if len(text) > 84:
            issues.append(f"#{segment.id}: câu dài {len(text)} ký tự")
        previous_end = max(previous_end, segment.end)
    return issues

