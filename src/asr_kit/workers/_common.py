"""Shared normalization for the local worker implementations."""

import re
import time
from pathlib import Path
from typing import Any

from ..errors import ConfigError
from ..models import TranscriptDoc
from .protocol import write_progress_atomic


def detecting(request: dict[str, Any]) -> bool:
    action = request.get("action", "transcribe")
    if action not in ("transcribe", "detect_language"):
        raise ConfigError(f"Unknown worker action {action!r}.")
    return bool(action == "detect_language")


def progress(
    request: dict[str, Any],
    fraction: float,
    count: int = 0,
    *,
    current_seconds: float | None = None,
    total_seconds: float | None = None,
) -> None:
    if path := request.get("progress_file"):
        payload = {"progress": fraction, "segment_count": count}
        duration = total_seconds or request.get("audio_duration_sec")
        if duration and duration > 0:
            position = current_seconds if current_seconds is not None else fraction * duration
            payload.update(current_seconds=min(position, duration), total_seconds=duration)
        try:
            write_progress_atomic(Path(path), payload)
        except OSError as exc:
            raise ConfigError(
                f"Cannot write progress to {path}.", code="PROGRESS_WRITE_FAILED"
            ) from exc


def out_of_memory(exc: Exception) -> bool:
    text = str(exc).lower()
    return isinstance(exc, MemoryError) or bool(
        re.search(r"out[ _]of[ _]memory|\boom\b|alloc_failed", text)
    )


def finish(
    doc: TranscriptDoc, request: dict[str, Any], started: float, **metadata: Any
) -> dict[str, Any]:
    elapsed = time.monotonic() - started
    duration = doc.audio_duration_sec
    doc.runtime_meta = {
        "engine": doc.provider,
        "model": request["model"],
        "repo_id": request["repo_id"],
        "elapsed_sec": round(elapsed, 3),
        "rtf": round(elapsed / duration, 4) if duration and duration > 0 else None,
        **metadata,
    }
    progress(request, 1.0, len(doc.segments), total_seconds=duration)
    return doc.to_dict(include_words=bool(request.get("word_timestamps")))
