from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(slots=True)
class SubtitleSegment:
    id: int
    start: float
    end: float
    source: str
    target: str = ""
    speaker: str = "SPEAKER_00"
    confidence: float | None = None

    @property
    def duration(self) -> float:
        return max(0.001, self.end - self.start)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class VideoContext:
    summary: str = ""
    genre: str = ""
    tone: str = ""
    relationships: list[str] = field(default_factory=list)
    glossary: dict[str, str] = field(default_factory=dict)
    translation_notes: list[str] = field(default_factory=list)
    character_profiles: list[str] = field(default_factory=list)
    addressing_rules: list[str] = field(default_factory=list)
    visual_evidence: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "VideoContext":
        return cls(
            summary=str(value.get("summary", "")),
            genre=str(value.get("genre", "")),
            tone=str(value.get("tone", "")),
            relationships=[str(x) for x in value.get("relationships", [])],
            glossary={str(k): str(v) for k, v in value.get("glossary", {}).items()},
            translation_notes=[str(x) for x in value.get("translation_notes", [])],
            character_profiles=[str(x) for x in value.get("character_profiles", [])],
            addressing_rules=[str(x) for x in value.get("addressing_rules", [])],
            visual_evidence=[str(x) for x in value.get("visual_evidence", [])],
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class VoiceProfile:
    speaker: str
    voice: str = "Thái Sơn"
    reference_audio: str | None = None
    speed: float = 1.0
    pitch: float = 0.0
    emotion: str = "tự nhiên"


@dataclass(slots=True)
class PipelineSettings:
    style: str = "Tự nhiên"
    custom_style: str = ""
    asr_model: str = "Qwen/Qwen3-ASR-1.7B"
    aligner_model: str = "Qwen/Qwen3-ForcedAligner-0.6B"
    ollama_url: str = "http://127.0.0.1:11434"
    llm_model: str = "qwen3.5:4b"
    known_speakers: int = 0
    hf_token: str = ""
    enable_diarization: bool = True
    enable_ocr: bool = True
    enable_visual_context: bool = True
    enable_second_pass: bool = False
    chunk_size: int = 55
    output_dir: str = "outputs"
