from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path


def require_ffmpeg() -> None:
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        raise RuntimeError("Chưa tìm thấy FFmpeg/FFprobe trong PATH.")


def run(command: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, check=True, capture_output=True, text=True, encoding="utf-8")


def extract_audio(video_path: str | Path, output_path: str | Path) -> Path:
    require_ffmpeg()
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(video_path), "-vn", "-ac", "1", "-ar", "16000",
        "-c:a", "pcm_s16le", str(target),
    ])
    return target


def duration(path: str | Path) -> float:
    require_ffmpeg()
    result = run([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "json", str(path),
    ])
    return float(json.loads(result.stdout)["format"]["duration"])


def extract_context_frames(
    video_path: str | Path,
    output_dir: str | Path,
    count: int = 5,
) -> list[tuple[float, Path]]:
    """Extract compact frames spread across the video for visual context analysis."""
    require_ffmpeg()
    video_seconds = duration(video_path)
    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    if video_seconds <= 0:
        return []
    fractions = [0.01, 0.24, 0.48, 0.72, 0.92]
    if count != len(fractions):
        fractions = [(index + 0.5) / count for index in range(count)]
    frames: list[tuple[float, Path]] = []
    for index, fraction in enumerate(fractions):
        timestamp = min(max(0.0, video_seconds * fraction), max(0.0, video_seconds - 0.05))
        target = target_dir / f"context_{index + 1:02d}_{timestamp:.2f}s.jpg"
        run([
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-ss", f"{timestamp:.3f}", "-i", str(video_path), "-frames:v", "1",
            "-vf", "scale='min(640,iw)':-2", "-q:v", "4", str(target),
        ])
        if target.exists():
            frames.append((timestamp, target))
    return frames


def split_audio(path: str | Path, output_dir: str | Path, seconds: int = 280) -> list[Path]:
    """Split long audio for models whose aligner accepts at most ~5 minutes."""
    require_ffmpeg()
    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    pattern = target_dir / "part_%03d.wav"
    run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(path),
        "-f", "segment", "-segment_time", str(seconds), "-reset_timestamps", "1",
        "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(pattern),
    ])
    return sorted(target_dir.glob("part_*.wav"))
