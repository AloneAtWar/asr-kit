"""CTranslate2 inference in the faster-whisper environment."""

from __future__ import annotations

import gc
import inspect
import time
from importlib import import_module
from typing import Any

from ..errors import ASRKitError, FallbackError
from ..gpu import recommend_cuda_params, register_nvidia_dll_dirs
from ..logging_utils import scrub
from ..models import TranscriptDoc, TranscriptSegment, WordTiming
from ._common import detecting, finish, out_of_memory, progress
from .protocol import worker_entrypoint


def _cuda_error(exc: Exception) -> bool:
    return out_of_memory(exc) or any(
        marker in str(exc).lower()
        for marker in ("cuda", "cublas", "cudnn", "nvidia", "nvrtc", "float16 compute")
    )


def _accepts_kwarg(fn: Any, name: str) -> bool:
    try:
        params = inspect.signature(fn).parameters
    except (ValueError, TypeError):
        return False
    return name in params or any(p.kind == p.VAR_KEYWORD for p in params.values())


def _extract_words(item: Any) -> list[WordTiming]:
    raw_words = getattr(item, "words", None)
    if not raw_words:
        return []
    words: list[WordTiming] = []
    for word in raw_words:
        text = str(getattr(word, "word", "") or "")
        if not text:
            continue
        start = float(getattr(word, "start", 0.0))
        end = float(getattr(word, "end", start))
        words.append(WordTiming(start, max(start, end), text))
    return words


def _transcribe(runner: Any, request: dict[str, Any], batch: int) -> TranscriptDoc:
    language = request.get("language")
    kwargs: dict[str, Any] = {
        "language": None if language == "auto" else language,
        "beam_size": request.get("beam_size", 5),
        "vad_filter": request.get("vad_filter", True),
        "vad_parameters": {"min_silence_duration_ms": request.get("min_silence_duration_ms", 500)},
    }
    if batch > 1:
        kwargs["batch_size"] = batch
    if request.get("prompt"):
        kwargs["initial_prompt"] = request["prompt"]
    if request.get("hotwords") and _accepts_kwarg(runner.transcribe, "hotwords"):
        kwargs["hotwords"] = request["hotwords"]
    want_words = bool(request.get("word_timestamps"))
    if want_words and _accepts_kwarg(runner.transcribe, "word_timestamps"):
        kwargs["word_timestamps"] = True
    stream, info = runner.transcribe(request["media_path"], **kwargs)
    duration = getattr(info, "duration", None) or request.get("audio_duration_sec")
    doc = TranscriptDoc(
        language=kwargs["language"] or info.language,
        detected_language=info.language,
        provider="faster-whisper",
        audio_duration_sec=float(duration) if duration else None,
    )
    # Consume the lazy iterator inside the retry boundary. Never keep partial results.
    for item in stream:
        text = item.text.strip()
        if not text:
            continue
        count = len(doc.segments) + 1
        words = _extract_words(item) if want_words else []
        doc.segments.append(
            TranscriptSegment(count, float(item.start), float(item.end), text, words=words)
        )
        if count % 10 == 0:
            fraction = min(0.99, item.end / duration) if duration else 0.0
            progress(request, fraction, count, current_seconds=item.end, total_seconds=duration)
    return doc


def _infer(
    request: dict[str, Any], device: str, started: float, fallback: str | None
) -> dict[str, Any]:
    fw = import_module("faster_whisper")
    auto_cpu = device == "cpu" and request.get("device", "auto") == "auto"
    tuning = request.get("cpu_options", request) if auto_cpu else request
    recovering = auto_cpu and fallback is not None
    compute, batch = recommend_cuda_params(
        request.get("free_vram_mb"),
        device=device,
        compute_type="int8" if recovering else tuning.get("compute_type", "auto"),
        batch_size=1 if recovering else tuning.get("batch_size", "auto"),
    )
    model = fw.WhisperModel(
        request["repo_id"],
        device=device,
        device_index=request.get("device_index", 0) if device == "cuda" else 0,
        compute_type=compute,
    )
    if detecting(request):
        # The language is computed before the lazy segment generator starts decoding.
        _, info = model.transcribe(request["media_path"], language=None, beam_size=1)
        return {"language": info.language, "probability": float(info.language_probability)}
    pipeline = getattr(fw, "BatchedInferencePipeline", None)
    if pipeline is None:
        batch = 1
    while True:
        try:
            runner = pipeline(model=model) if pipeline is not None and batch > 1 else model
            doc = _transcribe(runner, request, batch)
            break
        except (RuntimeError, MemoryError) as exc:
            if batch <= 1:
                raise
            if out_of_memory(exc):
                batch //= 2
                fallback = f"{device.upper()} ran out of memory. Reduced batch size to {batch}."
            elif not request.get("vad_filter", True) and "clip timestamps" in str(exc).lower():
                batch = 1
                fallback = "Batched inference requires clip timestamps. Using unbatched inference."
            else:
                raise
    return finish(
        doc,
        request,
        started,
        actual_device=device,
        compute_type=compute,
        batch_size=batch,
        batched=batch > 1,
        fallback_reason=fallback,
    )


def handle_request(request: dict[str, Any]) -> dict[str, Any]:
    started = time.monotonic()
    if not detecting(request):
        progress(request, 0.0)
    register_nvidia_dll_dirs()
    requested = request.get("device", "auto")
    cuda = requested == "cuda"
    fallback = None
    if requested == "auto":
        try:
            count = import_module("ctranslate2").get_cuda_device_count()
            cuda = count > request.get("device_index", 0)
        except (ImportError, AttributeError, RuntimeError, OSError) as exc:
            fallback = f"CUDA discovery failed. Using CPU int8. {scrub(str(exc))}"
    if cuda:
        try:
            return _infer(request, "cuda", started, None)
        except ASRKitError:
            raise
        except Exception as exc:
            if requested != "auto" or not _cuda_error(exc):
                raise FallbackError(
                    f"CUDA inference failed: {scrub(str(exc))}", code="CUDA_INFERENCE_FAILED"
                ) from exc
            fallback = f"CUDA failed. Using CPU int8. {scrub(str(exc))}"
        gc.collect()
    return _infer(request, "cpu", started, fallback)


if __name__ == "__main__":
    raise SystemExit(worker_entrypoint(handle_request))
