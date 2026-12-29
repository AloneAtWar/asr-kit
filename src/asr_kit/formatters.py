"""Render canonical JSON and common subtitle and text formats."""

import json
from collections.abc import Sequence
from html import escape
from pathlib import Path

from ._files import atomic_write_text
from .errors import ConfigError
from .models import TranscriptDoc, TranscriptSegment

_FORMATS = ("json", "srt", "vtt", "txt")


def format_srt_timestamp(seconds: float) -> str:
    # Round the entire timeline first so a carry propagates across every field.
    total_ms = max(0, int(seconds * 1000 + 0.5))
    minutes, ms = divmod(total_ms, 60_000)
    hours, minutes = divmod(minutes, 60)
    whole_seconds, milliseconds = divmod(ms, 1000)
    return f"{hours:02}:{minutes:02}:{whole_seconds:02},{milliseconds:03}"


def format_vtt_timestamp(seconds: float) -> str:
    return format_srt_timestamp(seconds).replace(",", ".")


def render_json(doc: TranscriptDoc) -> str:
    return json.dumps(doc.to_dict(), ensure_ascii=False, allow_nan=False, indent=2) + "\n"


def _text(segment: TranscriptSegment, include_speaker: bool, *, cue: bool = False) -> str:
    text = segment.text
    if cue:
        # A blank line ends a cue in both formats, including whitespace-only lines.
        text = "\n".join(line for line in text.splitlines() if line.strip())
        if not text:
            return ""
    if include_speaker and segment.speaker:
        return f"[{segment.speaker}] {text}"
    return text


def _render_cues(doc: TranscriptDoc, *, vtt: bool, include_speaker: bool) -> str:
    stamp = format_vtt_timestamp if vtt else format_srt_timestamp
    lines = ["WEBVTT", ""] if vtt else []
    cue_number = 0
    for segment in doc.segments:
        text = _text(segment, include_speaker, cue=True)
        if not text:
            continue
        if not vtt:
            cue_number += 1
            lines.append(str(cue_number))
        lines.append(f"{stamp(segment.start_sec)} --> {stamp(segment.end_sec)}")
        lines.append(escape(text, quote=False) if vtt else text)
        lines.append("")
    return "".join(line + "\n" for line in lines)


def render_srt(doc: TranscriptDoc, *, include_speaker: bool = True) -> str:
    return _render_cues(doc, vtt=False, include_speaker=include_speaker)


def render_vtt(doc: TranscriptDoc, *, include_speaker: bool = True) -> str:
    return _render_cues(doc, vtt=True, include_speaker=include_speaker)


def render_txt(doc: TranscriptDoc, *, include_speaker: bool = True) -> str:
    return "".join(_text(segment, include_speaker) + "\n" for segment in doc.segments)


def parse_formats(raw: str | Sequence[str]) -> list[str]:
    """Normalize a comma-separated argument or sequence, retaining first-seen order."""
    items = [raw] if isinstance(raw, str) else raw
    formats: list[str] = []
    for item in items:
        for part in item.split(","):
            name = part.strip().lower()
            if name not in _FORMATS:
                raise ConfigError(
                    f"Unsupported output format: {part!r}",
                    code="INVALID_FORMAT",
                    suggested_action=f"Choose from {', '.join(_FORMATS)}.",
                )
            if name not in formats:
                formats.append(name)
    if not formats:
        raise ConfigError("Specify at least one output format.", code="INVALID_FORMAT")
    return formats


def write_outputs(
    doc: TranscriptDoc,
    out_dir: Path,
    stem: str,
    formats: str | Sequence[str],
    *,
    include_speaker: bool = True,
) -> dict[str, Path]:
    """Replace each file atomically. JSON always carries the complete schema."""
    if not stem or stem in {".", ".."} or Path(stem).name != stem:
        raise ConfigError("Output stem must be a filename without directories.")
    renderers = {"srt": render_srt, "vtt": render_vtt, "txt": render_txt}
    outputs = {}
    for name in parse_formats(formats):
        path = out_dir / f"{stem}.{name}"
        if name == "json":
            text = render_json(doc)
        else:
            text = renderers[name](doc, include_speaker=include_speaker)
        atomic_write_text(path, text)
        outputs[name] = path
    return outputs
