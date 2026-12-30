"""Offline speaker diarization with sherpa-onnx in an isolated environment."""

from __future__ import annotations

import array
import inspect
import os
import sys
import time
import wave
from importlib import import_module
from pathlib import Path
from typing import Any

from ..errors import ConfigError, FallbackError
from ..gpu import find_nvidia_lib_dirs, register_nvidia_dll_dirs
from ..logging_utils import scrub
from .protocol import worker_entrypoint, write_progress_atomic


def _load_pcm16_mono_wav(path: Path, expected_rate: int = 16000) -> Any:
    try:
        with wave.open(str(path), "rb") as wav:
            channels = wav.getnchannels()
            width = wav.getsampwidth()
            rate = wav.getframerate()
            comptype = wav.getcomptype()
            frames = wav.readframes(wav.getnframes())
    except (OSError, wave.Error, EOFError) as exc:
        raise ConfigError(
            f"Could not read WAV audio for diarization: {scrub(str(exc))}",
            code="INVALID_MEDIA",
        ) from exc
    if channels != 1 or width != 2 or comptype != "NONE" or rate != expected_rate:
        raise ConfigError(
            f"Expected mono 16-bit PCM WAV at {expected_rate} Hz, got "
            f"{channels}ch {width * 8}-bit {rate} Hz ({comptype}).",
            code="INVALID_MEDIA",
        )
    if not frames:
        return []
    try:
        np = import_module("numpy")
        return np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    except ImportError:
        samples = array.array("h")
        samples.frombytes(frames)
        return [sample / 32768.0 for sample in samples]


def _build_diarizer(sherpa_onnx: Any, request: dict[str, Any], provider: str) -> Any:
    num_threads = max(1, int(request.get("num_threads", 2)))
    num_clusters = int(request.get("num_speakers", -1))
    threshold = float(request.get("cluster_threshold", 0.65))
    min_on = float(request.get("min_duration_on", 0.3))
    min_off = float(request.get("min_duration_off", 0.5))

    config = sherpa_onnx.OfflineSpeakerDiarizationConfig(
        segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
            pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(
                model=request["segmentation_model"],
            ),
            num_threads=num_threads,
            provider=provider,
        ),
        embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=request["embedding_model"],
            num_threads=num_threads,
            provider=provider,
        ),
        clustering=sherpa_onnx.FastClusteringConfig(
            num_clusters=num_clusters,
            threshold=threshold,
        ),
        min_duration_on=min_on,
        min_duration_off=min_off,
    )
    if hasattr(config, "validate") and not config.validate():
        raise ConfigError(
            "Invalid sherpa-onnx diarization configuration or missing ONNX model files.",
            code="INVALID_MODEL",
        )
    return sherpa_onnx.OfflineSpeakerDiarization(config)


def _supports_callback(fn: Any) -> bool:
    try:
        params = inspect.signature(fn).parameters
    except (ValueError, TypeError):
        return True
    return "callback" in params or any(p.kind == p.VAR_KEYWORD for p in params.values())


def _register_cuda_dlls() -> None:
    register_nvidia_dll_dirs()
    if sys.platform == "win32":
        dirs = [str(path) for path in find_nvidia_lib_dirs().values()]
        if dirs:
            os.environ["PATH"] = os.pathsep.join([*dirs, os.environ.get("PATH", "")])


def _run_provider(sherpa_onnx: Any, request: dict[str, Any], provider: str) -> list[dict[str, Any]]:
    sd = _build_diarizer(sherpa_onnx, request, provider)
    expected_rate = int(getattr(sd, "sample_rate", 16000) or 16000)
    samples = _load_pcm16_mono_wav(Path(request["audio_path"]), expected_rate=expected_rate)
    if len(samples) == 0:
        return []
    progress_raw = request.get("progress_file")
    progress_path = Path(progress_raw) if progress_raw else None
    if progress_path is not None and _supports_callback(sd.process):
        last_step = -1

        def _on_progress(done: int, total: int) -> int:
            nonlocal last_step
            if total <= 0:
                return 0
            step = int(done * 20 // total)
            if done == 1 or done >= total or step > last_step:
                last_step = step
                write_progress_atomic(
                    progress_path,
                    {
                        "stage": "diarization",
                        "progress": round(min(1.0, done / total), 4),
                        "processed_chunks": int(done),
                        "total_chunks": int(total),
                    },
                )
            return 0

        result = sd.process(samples, callback=_on_progress)
    else:
        result = sd.process(samples)
    ordered = (
        result.sort_by_start_time()
        if hasattr(result, "sort_by_start_time")
        else sorted(result, key=lambda item: float(item.start))
    )
    speaker_map: dict[int, str] = {}
    turns: list[dict[str, Any]] = []
    for item in ordered:
        start = max(0.0, float(item.start))
        end = float(item.end)
        if end <= start:
            continue
        raw_id = int(item.speaker)
        if raw_id not in speaker_map:
            speaker_map[raw_id] = f"SPEAKER_{len(speaker_map):02d}"
        turns.append(
            {
                "start_sec": round(start, 3),
                "end_sec": round(end, 3),
                "speaker": speaker_map[raw_id],
            }
        )
    return turns


def handle_request(request: dict[str, Any]) -> dict[str, Any]:
    started = time.monotonic()
    requested = str(request.get("device", "auto"))
    try_cuda = requested == "cuda" or (requested == "auto" and bool(request.get("try_cuda")))
    if try_cuda:
        _register_cuda_dlls()
    sherpa_onnx = import_module("sherpa_onnx")
    fallback: str | None = None
    actual_device = "cpu"
    if try_cuda:
        try:
            turns = _run_provider(sherpa_onnx, request, "cuda")
            actual_device = "cuda"
        except ConfigError:
            raise
        except Exception as exc:
            if requested == "cuda":
                raise FallbackError(
                    f"CUDA diarization failed in sherpa-onnx: {scrub(str(exc))}",
                    code="CUDA_UNAVAILABLE",
                    suggested_action=(
                        "Use --device cpu or --device auto, or install a CUDA-enabled "
                        "sherpa-onnx wheel."
                    ),
                ) from exc
            fallback = f"sherpa-onnx CUDA unavailable. Using CPU. {scrub(str(exc))}"
            turns = _run_provider(sherpa_onnx, request, "cpu")
    else:
        turns = _run_provider(sherpa_onnx, request, "cpu")
    elapsed = round(time.monotonic() - started, 3)
    return {
        "turns": turns,
        "actual_device": actual_device,
        "elapsed_sec": elapsed,
        "fallback_reason": fallback,
    }


if __name__ == "__main__":
    raise SystemExit(worker_entrypoint(handle_request))
