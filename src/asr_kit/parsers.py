"""Normalize SRT and WebVTT subtitles, including mixed MM:SS and HH:MM:SS timings."""

import math
import re
from html import unescape

from .models import DiarizationMeta, TranscriptDoc, TranscriptSegment

_CLOCK = r"(?:(\d+):)?(\d+):([0-5]\d(?:[.,]\d{1,3})?)"
_TIMING = re.compile(r"(\S+)\s*-->\s*(\S+)(?:\s+.*)?")
_TAG = re.compile(r"</?[A-Za-z][^>]*>|<\d[\d:.]*>")
_SPEAKER = re.compile(r"^\[(SPEAKER_[\w-]+)\]\s*")


def parse_timestamp_sec(raw: str | float | int) -> float:
    """Read numeric seconds (optionally suffixed with s) or MM:SS / HH:MM:SS."""
    if isinstance(raw, str) and ":" in raw:
        match = re.fullmatch(_CLOCK, raw.strip())
        if match is None:
            raise ValueError(f"Invalid timestamp: {raw!r}")
        hours, minutes, seconds = match.groups()
        if hours and int(minutes) > 59:
            raise ValueError(f"Invalid timestamp: {raw!r}")
        return int(hours or 0) * 3600 + int(minutes) * 60 + float(seconds.replace(",", "."))
    value = float(raw.strip().removesuffix("s") if isinstance(raw, str) else raw)
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"Invalid timestamp: {raw!r}")
    return value


def parse_srt_or_vtt(
    text: str, *, language: str = "unknown", origin: str = "asr", provider: str = ""
) -> TranscriptDoc:
    """Read cues in source order and assign consecutive one-based IDs."""
    normalized = text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    segments: list[TranscriptSegment] = []
    speakers: dict[str, None] = {}
    for block in re.split(r"\n[ \t]*\n", normalized.strip()):
        lines = block.strip().splitlines()
        if not lines or lines[0].split(maxsplit=1)[0] in {"NOTE", "STYLE", "REGION"}:
            continue
        # The timestamp line can follow an identifier or a WebVTT header.
        timing = next((i for i, line in enumerate(lines) if "-->" in line), None)
        if timing is None:
            continue
        match = _TIMING.fullmatch(lines[timing].strip())
        if not match:
            continue
        start, end = map(parse_timestamp_sec, match.groups())
        body = " ".join(line.strip() for line in lines[timing + 1 :])
        body = unescape(_TAG.sub("", body)).strip()
        prefix = _SPEAKER.match(body)
        speaker = None
        if prefix:
            speaker = prefix.group(1)
            body = body[prefix.end() :]
        if body:
            segments.append(TranscriptSegment(len(segments) + 1, start, end, body, speaker))
            if speaker:
                speakers[speaker] = None
    return TranscriptDoc(
        language=language,
        origin=origin,
        provider=provider,
        segments=segments,
        diarization=DiarizationMeta(enabled=bool(speakers), speakers=list(speakers)),
    )
