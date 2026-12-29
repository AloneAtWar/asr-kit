"""Speaker attribution and the future diarizer plugin interface."""

from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .errors import UnsupportedFeatureError
from .models import DiarizationMeta, TranscriptDoc
from .registry import PluginRegistry


@dataclass
class DiarizerOptions:
    num_speakers: int | None = None
    min_speakers: int | None = None
    max_speakers: int | None = None
    device: str = "auto"
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SpeakerTurn:
    start_sec: float
    end_sec: float
    speaker: str


class Diarizer(ABC):
    name: str = "base"

    @abstractmethod
    def is_available(self) -> bool:
        """Return whether this plugin can run with the current configuration."""

    @abstractmethod
    def diarize(self, audio_path: Path, options: DiarizerOptions) -> list[SpeakerTurn]:
        """Identify speaker turns on the same timeline as the audio."""


DIARIZER_REGISTRY: PluginRegistry[Diarizer] = PluginRegistry("diarizer")


def resolve_diarizer(backend: str | None, config: Mapping[str, Any]) -> Diarizer:
    """Select an explicit backend or the first available plugin in priority order."""
    registered = DIARIZER_REGISTRY.names()
    for name in registered:
        if backend is not None and name != backend:
            continue
        candidate = DIARIZER_REGISTRY.create(name, config)
        if candidate.is_available():
            return candidate
    details: dict[str, Any] = {"backend": backend, "available": []}
    if registered:
        details["registered"] = registered
    raise UnsupportedFeatureError(
        "No diarizer is available." if backend is None else f"Diarizer {backend!r} is unavailable.",
        code="DIARIZATION_NOT_AVAILABLE",
        suggested_action="Disable diarization or configure an available diarizer plugin.",
        details=details,
    )


def assign_speakers_to_doc(
    doc: TranscriptDoc, turns: Iterable[SpeakerTurn], *, backend: str
) -> TranscriptDoc:
    """Label each segment in place by total positive overlap per speaker."""
    ordered = sorted(turns, key=lambda turn: turn.start_sec)
    speakers: dict[str, None] = {}
    first = 0
    for segment in sorted(doc.segments, key=lambda seg: seg.start_sec):
        while first < len(ordered) and ordered[first].end_sec <= segment.start_sec:
            first += 1
        totals: dict[str, float] = {}
        for index in range(first, len(ordered)):
            turn = ordered[index]
            if turn.start_sec >= segment.end_sec:
                break
            overlap = min(segment.end_sec, turn.end_sec) - max(segment.start_sec, turn.start_sec)
            if overlap > 0:
                totals[turn.speaker] = totals.get(turn.speaker, 0.0) + overlap
        # max keeps the first equal value, in order of earliest overlapping turn.
        segment.speaker = max(totals, key=totals.__getitem__, default=None)
        if segment.speaker is not None:
            speakers[segment.speaker] = None
    doc.diarization = DiarizationMeta(enabled=True, backend=backend, speakers=list(speakers))
    return doc
