"""FunASR Paraformer and SenseVoice inference in an isolated environment."""

from __future__ import annotations

import gc
import re
import time
from importlib import import_module
from typing import Any

from ..errors import FallbackError
from ..logging_utils import scrub
from ..models import TranscriptDoc, TranscriptSegment
from ._common import detecting, finish, out_of_memory, progress
from .protocol import worker_entrypoint

_LANG_TAG = re.compile(r"<\|(zh|en|yue|ja|ko)\|>")
_CONTROL = re.compile(r"<\|[^|<>]*\|>")


def _text(raw: str, sensevoice: bool) -> str:
    if sensevoice:
        try:
            post = import_module("funasr.utils.postprocess_utils")
            raw = post.rich_transcription_postprocess(raw)
        except (ImportError, AttributeError):
            pass
    return _CONTROL.sub("", raw).strip()


def _normalize(
    rows: list[dict[str, Any]], request: dict[str, Any], sensevoice: bool
) -> TranscriptDoc:
    language = request.get("language")
    detected = None
    duration = request.get("audio_duration_sec")
    segments: list[TranscriptSegment] = []
    for row in rows:
        match = _LANG_TAG.search(row.get("text", ""))
        detected = detected or (match.group(1) if match else row.get("language"))
        for item in row.get("sentence_info") or [row]:
            raw = item.get("text", "")
            match = _LANG_TAG.search(raw)
            if match and not detected:
                detected = match.group(1)
            text = _text(raw, sensevoice)
            if not text:
                continue
            tokens = item.get("timestamp") or []
            start = item.get("start", tokens[0][0] if tokens else 0)
            end = item.get("end", tokens[-1][1] if tokens else (duration or 0) * 1000)
            segments.append(TranscriptSegment(len(segments) + 1, start / 1000, end / 1000, text))
    if not detected and not sensevoice and request.get("model") == "paraformer-zh":
        detected = "zh"
    return TranscriptDoc(
        language=language if language and language != "auto" else detected or "auto",
        detected_language=detected,
        provider="funasr",
        audio_duration_sec=duration,
        segments=segments,
    )


def _infer(request: dict[str, Any], device: str) -> TranscriptDoc:
    funasr = import_module("funasr")
    sensevoice = "sensevoice" in request["repo_id"].lower()
    aux = request.get("aux_repos", ())
    hub = request.get("hub") or ("hf" if request.get("source") == "huggingface" else "ms")
    init: dict[str, Any] = {
        "model": request["repo_id"],
        "hub": hub,
        "device": device,
        "disable_update": True,
        "disable_pbar": True,
    }
    if aux and request.get("vad_filter", True):
        init["vad_model"] = aux[0]
    if not sensevoice and len(aux) > 1:
        init["punc_model"] = aux[1]
    model = funasr.AutoModel(**init)
    args: dict[str, Any] = {"input": request["media_path"]}
    if sensevoice:
        args.update(language=request.get("language") or "auto", use_itn=True)
    elif "vad_model" in init:
        args["sentence_timestamp"] = True
    if request.get("hotwords"):
        args["hotword"] = request["hotwords"]
    return _normalize(model.generate(**args), request, sensevoice)


def handle_request(request: dict[str, Any]) -> dict[str, Any]:
    started = time.monotonic()
    lid = detecting(request)
    if not lid:
        progress(request, 0.0)
    torch = import_module("torch")
    requested = request.get("device", "auto")
    device = "cpu"
    if requested != "cpu" and torch.cuda.is_available():
        device = f"cuda:{request.get('device_index', 0)}"
    elif requested == "cuda":
        raise FallbackError(
            "CUDA is unavailable in this FunASR environment.", code="CUDA_UNAVAILABLE"
        )
    fallback = None
    try:
        doc = _infer(request, device)
    except Exception as exc:
        if device == "cpu" or not out_of_memory(exc):
            raise
        if requested == "cuda":
            raise FallbackError("FunASR ran out of CUDA memory.", code="CUDA_OOM") from exc
        fallback = f"CUDA ran out of memory. Using CPU. {scrub(str(exc))}"
    if fallback:
        gc.collect()
        device = "cpu"
        doc = _infer(request, device)
    if lid:
        return {"language": doc.detected_language, "probability": None}
    return finish(doc, request, started, actual_device=device, fallback_reason=fallback)


if __name__ == "__main__":
    raise SystemExit(worker_entrypoint(handle_request))
