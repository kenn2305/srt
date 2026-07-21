from __future__ import annotations

import array
import json
import math
import subprocess
import wave
from dataclasses import asdict
from pathlib import Path

from .media import duration, require_ffmpeg
from .models import SubtitleSegment, VoiceProfile


SAMPLE_RATE = 48_000


def _atempo_chain(factor: float) -> str:
    factors: list[float] = []
    factor = max(0.25, min(4.0, factor))
    while factor > 2.0:
        factors.append(2.0)
        factor /= 2.0
    while factor < 0.5:
        factors.append(0.5)
        factor /= 0.5
    factors.append(factor)
    return ",".join(f"atempo={item:.5f}" for item in factors)


def _normalize_to_slot(source: Path, target: Path, slot: float, preferred_speed: float) -> None:
    require_ffmpeg()
    raw_duration = max(0.01, duration(source))
    speed = max(0.7, min(1.4, preferred_speed))
    speed = max(speed, raw_duration / max(0.15, slot))
    filter_audio = f"{_atempo_chain(speed)},apad,atrim=0:{slot:.4f}"
    subprocess.run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(source),
        "-ac", "1", "-ar", str(SAMPLE_RATE), "-c:a", "pcm_s16le",
        "-filter:a", filter_audio, str(target),
    ], check=True)


def _mix_pcm_timeline(files: list[tuple[Path, float]], total_duration: float, output: Path) -> None:
    total_samples = math.ceil(total_duration * SAMPLE_RATE)
    mixed = array.array("i", [0]) * total_samples
    for path, start in files:
        with wave.open(str(path), "rb") as wav:
            if wav.getnchannels() != 1 or wav.getsampwidth() != 2 or wav.getframerate() != SAMPLE_RATE:
                raise RuntimeError(f"Định dạng WAV trung gian không hợp lệ: {path.name}")
            samples = array.array("h")
            samples.frombytes(wav.readframes(wav.getnframes()))
        offset = max(0, round(start * SAMPLE_RATE))
        for index, sample in enumerate(samples):
            target = offset + index
            if target >= total_samples:
                break
            mixed[target] += sample
    pcm = array.array("h", (max(-32768, min(32767, value)) for value in mixed))
    output.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(output), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(SAMPLE_RATE)
        wav.writeframes(pcm.tobytes())


def synthesize_dub(
    segments: list[SubtitleSegment],
    profiles: list[VoiceProfile],
    output_dir: str | Path,
) -> Path:
    try:
        from vieneu import Vieneu
    except ImportError as exc:
        raise RuntimeError("Thiếu VieNeu-TTS. Chạy: pip install vieneu") from exc
    target_dir = Path(output_dir)
    chunks_dir = target_dir / "voice_chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)
    profile_map = {profile.speaker: profile for profile in profiles}
    fallback = VoiceProfile("SPEAKER_00")
    # On 4–6 GB cards, leave VRAM for ASR/diarization and use the optimized
    # int8 ONNX voice backend on CPU. Larger cards can use the PyTorch GPU path.
    low_vram = True
    try:
        import torch
        if torch.cuda.is_available():
            low_vram = torch.cuda.get_device_properties(0).total_memory < 8 * 1024**3
    except ImportError:
        pass
    tts = Vieneu(device="cpu", backend="onnx", precision="int8") if low_vram else Vieneu()
    timeline: list[tuple[Path, float]] = []
    for segment in segments:
        if not segment.target.strip():
            continue
        profile = profile_map.get(segment.speaker, fallback)
        text = segment.target.strip()
        if profile.emotion.strip() and profile.emotion.strip().lower() not in {"tự nhiên", "tu nhien"}:
            text = f"[{profile.emotion.strip()}] {text}"
        raw = chunks_dir / f"{segment.id:05d}_raw.wav"
        fitted = chunks_dir / f"{segment.id:05d}.wav"
        kwargs: dict[str, str] = {}
        if profile.reference_audio:
            kwargs["ref_audio"] = profile.reference_audio
        else:
            kwargs["voice"] = profile.voice
        audio = tts.infer(text, **kwargs)
        tts.save(audio, str(raw))
        _normalize_to_slot(raw, fitted, segment.duration, profile.speed)
        timeline.append((fitted, segment.start))
    result = target_dir / "dubbed_voices.wav"
    total_duration = max((segment.end for segment in segments), default=0.1) + 0.2
    _mix_pcm_timeline(timeline, total_duration, result)
    (target_dir / "voice_map.json").write_text(
        json.dumps([asdict(profile) for profile in profiles], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return result
