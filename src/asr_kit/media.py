"""Media validation, duration probing and mono WAV extraction."""

import math
import shutil
import wave
from pathlib import Path

from .errors import ASRKitError, ConfigError, FallbackError
from .logging_utils import scrub
from .shell import run_cmd


def find_ffmpeg() -> str | None:
    return shutil.which("ffmpeg")


def find_ffprobe() -> str | None:
    return shutil.which("ffprobe")


def validate_media_file(media_path: Path) -> Path:
    path = media_path.expanduser().resolve()
    if not path.exists():
        raise ConfigError(f"Media file not found: {path}", code="MEDIA_NOT_FOUND")
    if not path.is_file() or path.stat().st_size == 0:
        raise ConfigError(f"Expected a nonempty media file: {path}", code="INVALID_MEDIA")
    return path


def is_pcm16_mono_wav(media_path: Path, *, sample_rate: int = 16000) -> bool:
    """Return whether a file is already a mono 16-bit PCM WAV at the target rate."""
    try:
        with wave.open(str(media_path), "rb") as wav:
            return (
                wav.getnchannels() == 1
                and wav.getsampwidth() == 2
                and wav.getframerate() == sample_rate
                and wav.getcomptype() == "NONE"
            )
    except (OSError, wave.Error, EOFError):
        return False


def probe_media_duration(media_path: Path) -> float | None:
    tool = find_ffprobe()
    if not tool:
        return None
    try:
        result = run_cmd(
            [
                tool,
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(media_path.resolve()),
            ],
            timeout_sec=15,
        )
        if result.returncode:
            return None
        seconds = round(float(result.stdout), 3)
    except (ASRKitError, ValueError):
        return None
    return seconds if math.isfinite(seconds) and seconds > 0 else None


def extract_audio_wav(media_path: Path, out_wav: Path, *, sample_rate: int = 16000) -> Path:
    """Decode any supported audio/video file to a full-length mono 16-bit PCM WAV."""
    tool = find_ffmpeg()
    if not tool:
        raise ConfigError(
            "ffmpeg not found.",
            code="FFMPEG_MISSING",
            suggested_action="Install ffmpeg and add it to PATH.",
        )
    source = validate_media_file(media_path)
    if out_wav.exists() and out_wav.samefile(source):
        raise ConfigError("The output WAV must have a different path from the input media.")
    if sample_rate <= 0:
        raise ConfigError("Sample rate must be positive.")
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    result = run_cmd(
        [
            tool,
            "-y",
            "-i",
            str(source),
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(sample_rate),
            "-c:a",
            "pcm_s16le",
            "-f",
            "wav",
            str(out_wav.absolute()),
        ]
    )
    if result.returncode or not out_wav.is_file() or not out_wav.stat().st_size:
        raise FallbackError(
            "ffmpeg could not extract mono WAV audio.",
            code="AUDIO_EXTRACT_FAILED",
            details={"returncode": result.returncode, "stderr": scrub(result.stderr)[-1000:]},
        )
    return out_wav


def extract_audio_clip(
    media_path: Path, out_wav: Path, *, max_sec: float = 30.0, sample_rate: int = 16000
) -> Path:
    tool = find_ffmpeg()
    if not tool:
        raise ConfigError(
            "ffmpeg not found.",
            code="FFMPEG_MISSING",
            suggested_action="Install ffmpeg and add it to PATH.",
        )
    source = validate_media_file(media_path)
    if out_wav.exists() and out_wav.samefile(source):
        raise ConfigError("The clip must have a different path from the input media.")
    if not math.isfinite(max_sec) or max_sec <= 0 or sample_rate <= 0:
        raise ConfigError("Clip duration and sample rate must be positive.")
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    result = run_cmd(
        [
            tool,
            "-y",
            "-i",
            str(source),
            "-t",
            str(max_sec),
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(sample_rate),
            "-f",
            "wav",
            str(out_wav.absolute()),
        ]
    )
    if result.returncode or not out_wav.is_file() or not out_wav.stat().st_size:
        raise FallbackError(
            "ffmpeg could not extract an audio clip.",
            code="AUDIO_EXTRACT_FAILED",
            details={"returncode": result.returncode, "stderr": scrub(result.stderr)[-1000:]},
        )
    return out_wav
