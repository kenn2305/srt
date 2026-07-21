from __future__ import annotations

import gc
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

from .models import SubtitleSegment


@dataclass(slots=True)
class SpeakerTurn:
    start: float
    end: float
    speaker: str


def assign_speakers(segments: list[SubtitleSegment], turns: list[SpeakerTurn]) -> list[SubtitleSegment]:
    for segment in segments:
        best_speaker = segment.speaker
        best_overlap = 0.0
        midpoint = (segment.start + segment.end) / 2
        for turn in turns:
            overlap = max(0.0, min(segment.end, turn.end) - max(segment.start, turn.start))
            if overlap > best_overlap or (best_overlap == 0 and turn.start <= midpoint <= turn.end):
                best_overlap, best_speaker = overlap, turn.speaker
        segment.speaker = best_speaker
    return segments


def diarize(
    audio_path: str | Path,
    segments: list[SubtitleSegment],
    hf_token: str,
    known_speakers: int = 0,
) -> list[SubtitleSegment]:
    if not hf_token.strip():
        raise RuntimeError("Phân vai cần Hugging Face token miễn phí cho pyannote Community-1.")
    try:
        import torch
        from pyannote.audio import Pipeline
    except ImportError as exc:
        raise RuntimeError("Thiếu pyannote.audio. Chạy: pip install pyannote.audio") from exc
    pyannote_major = int(version("pyannote.audio").split(".", 1)[0])
    model_id = (
        "pyannote/speaker-diarization-community-1"
        if pyannote_major >= 4
        else "pyannote/speaker-diarization-3.1"
    )
    auth_kwargs = {"token": hf_token.strip()} if pyannote_major >= 4 else {"use_auth_token": hf_token.strip()}
    pipeline = Pipeline.from_pretrained(model_id, **auth_kwargs)
    if torch.cuda.is_available():
        pipeline.to(torch.device("cuda"))
    kwargs = {"num_speakers": known_speakers} if known_speakers > 0 else {}
    output = pipeline(str(audio_path), **kwargs)
    annotation = getattr(output, "speaker_diarization", output)
    if hasattr(annotation, "itertracks"):
        turns = [
            SpeakerTurn(float(turn.start), float(turn.end), str(speaker))
            for turn, _, speaker in annotation.itertracks(yield_label=True)
        ]
    else:
        turns = [
            SpeakerTurn(float(turn.start), float(turn.end), str(speaker))
            for turn, speaker in annotation
        ]
    del output, pipeline
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return assign_speakers(segments, turns)
