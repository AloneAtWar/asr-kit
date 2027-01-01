"""Canonical transcript schema. Derived fields are recomputed on every export."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from typing import Any

SCHEMA_VERSION = "1.0"


@dataclass(frozen=True)
class WordTiming:
    start_sec: float
    end_sec: float
    text: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "start_sec": self.start_sec,
            "end_sec": self.end_sec,
            "text": self.text,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> WordTiming:
        return cls(
            start_sec=float(data["start_sec"]),
            end_sec=float(data["end_sec"]),
            text=str(data["text"]),
        )


@dataclass
class TranscriptSegment:
    id: int
    start_sec: float
    end_sec: float
    text: str
    speaker: str | None = None
    words: list[WordTiming] = field(default_factory=list, repr=False, compare=False)

    def to_dict(self, *, include_words: bool = False) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "id": self.id,
            "start_sec": self.start_sec,
            "end_sec": self.end_sec,
            "text": self.text,
            "speaker": self.speaker,
        }
        if include_words and self.words:
            payload["words"] = [word.to_dict() for word in self.words]
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TranscriptSegment:
        raw_words = data.get("words")
        words = (
            [WordTiming.from_dict(item) for item in raw_words if isinstance(item, Mapping)]
            if isinstance(raw_words, list)
            else []
        )
        return cls(
            id=int(data["id"]),
            start_sec=float(data["start_sec"]),
            end_sec=float(data["end_sec"]),
            text=str(data["text"]),
            speaker=data.get("speaker"),
            words=words,
        )


@dataclass
class DiarizationMeta:
    enabled: bool = False
    backend: str | None = None
    speakers: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DiarizationMeta:
        return cls(
            enabled=data.get("enabled", False),
            backend=data.get("backend"),
            speakers=list(data.get("speakers", [])),
        )


@dataclass
class TranscriptDoc:
    language: str
    detected_language: str | None = None
    origin: str = "asr"
    provider: str = ""
    audio_duration_sec: float | None = None
    segments: list[TranscriptSegment] = field(default_factory=list)
    diarization: DiarizationMeta = field(default_factory=DiarizationMeta)
    runtime_meta: dict[str, Any] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION

    @property
    def transcript_duration_sec(self) -> float:
        """The latest end time on the audio timeline, including gaps."""
        return max((segment.end_sec for segment in self.segments), default=0.0)

    @property
    def coverage_ratio(self) -> float | None:
        """Preserve ratios above one to expose timing overruns."""
        if self.audio_duration_sec is None or self.audio_duration_sec <= 0:
            return None
        return round(self.transcript_duration_sec / self.audio_duration_sec, 4)

    @property
    def full_text(self) -> str:
        texts = (segment.text.strip() for segment in self.segments)
        return "\n".join(text for text in texts if text)

    def to_dict(self, *, include_words: bool = False) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "language": self.language,
            "detected_language": self.detected_language,
            "origin": self.origin,
            "provider": self.provider,
            "audio_duration_sec": self.audio_duration_sec,
            "segment_count": len(self.segments),
            "transcript_duration_sec": self.transcript_duration_sec,
            "coverage_ratio": self.coverage_ratio,
            "diarization": self.diarization.to_dict(),
            "runtime_meta": deepcopy(self.runtime_meta),
            "segments": [segment.to_dict(include_words=include_words) for segment in self.segments],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TranscriptDoc:
        return cls(
            language=data["language"],
            detected_language=data.get("detected_language"),
            origin=data.get("origin", "asr"),
            provider=data.get("provider", ""),
            audio_duration_sec=data.get("audio_duration_sec"),
            segments=[TranscriptSegment.from_dict(seg) for seg in data.get("segments", [])],
            diarization=DiarizationMeta.from_dict(data.get("diarization", {})),
            runtime_meta=deepcopy(data.get("runtime_meta", {})),
            schema_version=data.get("schema_version", SCHEMA_VERSION),
        )
