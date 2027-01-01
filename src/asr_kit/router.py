"""Plan recognition from explicit overrides, language hints and available backends."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from .config import DEFAULT_CONFIG, HomePaths
from .diarization import DiarizerOptions, assign_speakers_to_doc, resolve_diarizer
from .engines import ASR_REGISTRY, ASREngine, FasterWhisperEngine, FunASREngine, TranscribeOptions
from .errors import ASRKitError, FallbackError
from .logging_utils import StderrLogger, scrub
from .media import extract_audio_clip, validate_media_file
from .models import TranscriptDoc
from .models_catalog import resolve_model_spec


def normalize_language(lang: str | None) -> str | None:
    code = (lang or "").strip().lower().replace("_", "-").partition("-")[0]
    if code in ("", "auto"):
        return None
    return "zh" if code == "cmn" else code


@dataclass
class TranscriptionResult:
    doc: TranscriptDoc
    engine: str
    model: str
    repo_id: str | None
    routing_reason: str
    attempts: list[dict[str, Any]]
    warnings: list[str]


def _default_model(engine: str, config: Mapping[str, Any], language: str | None = None) -> str:
    routes = config.get("routing", {}).get("by_language", {})
    for key in (language, "default"):
        route = routes.get(key)
        if route and route.get("engine") == engine:
            model = route.get("model")
            if model and model != "auto":
                return str(model)
    if engine == "cloud-asr":
        return str(config.get("engines", {}).get(engine, {}).get("model", "whisper-1"))
    return {
        "faster-whisper": FasterWhisperEngine.default_model,
        "funasr": FunASREngine.default_model,
    }.get(engine, "auto")


def _detect(
    media: Path,
    recognizers: list[ASREngine],
    options: TranscribeOptions,
    seconds: float,
    warnings: list[str],
) -> str | None:
    probe = replace(
        options, model="auto", language=None, progress_file=None, prompt=None, hotwords=None
    )
    try:
        with TemporaryDirectory(prefix="asr-lid-") as folder:
            clip = extract_audio_clip(media, Path(folder) / "clip.wav", max_sec=seconds)
            for recognizer in recognizers:
                try:
                    result = recognizer.detect_language(clip, probe)
                    if result and (language := normalize_language(result[0])):
                        return language
                except Exception as exc:
                    if isinstance(exc, ASRKitError) and exc.code == "GPU_LOCKED":
                        raise
                    code = exc.code if isinstance(exc, ASRKitError) else type(exc).__name__
                    warnings.append(f"{recognizer.name} language detection failed ({code}).")
    except (ASRKitError, OSError) as exc:
        if isinstance(exc, ASRKitError) and exc.code == "GPU_LOCKED":
            raise
        warnings.append(f"Could not prepare the language detection clip. {scrub(str(exc))}")
    warnings.append("Language detection failed. Using the default route.")
    return None


def transcribe_media(
    media_path: Path,
    config: Mapping[str, Any],
    *,
    engine: str | None = None,
    options: TranscribeOptions | None = None,
    paths: HomePaths | None = None,
    logger: StderrLogger | None = None,
) -> TranscriptionResult:
    media = validate_media_file(media_path)
    opts = options or TranscribeOptions()
    paths = paths or HomePaths()
    raw_diar_cfg = config.get("diarization")
    diar_cfg: Mapping[str, Any] = raw_diar_cfg if isinstance(raw_diar_cfg, Mapping) else {}
    diarize_backend = (
        opts.diarize_backend if opts.diarize_backend is not None else diar_cfg.get("backend")
    )
    diarizer = (
        resolve_diarizer(diarize_backend, config, paths=paths, logger=logger)
        if opts.diarize
        else None
    )
    language = normalize_language(opts.language)
    routing = {**DEFAULT_CONFIG["routing"], **config.get("routing", {})}
    attempts: list[dict[str, Any]] = []
    warnings: list[str] = []
    available: dict[str, ASREngine | None] = {}

    def resolve(name: str) -> ASREngine | None:
        if name not in available:
            recognizer = ASR_REGISTRY.create(name, config, paths=paths, logger=logger)
            available[name] = recognizer if recognizer.is_available() else None
        return available[name]

    selected = opts.model if opts.model and opts.model != "auto" else None
    if engine and engine != "auto":
        chain, reason = [engine], "explicit_engine"
    elif selected:
        chain, reason = [resolve_model_spec(selected, config=config).engine], "explicit_model"
    else:
        chain = list(dict.fromkeys(routing["fallback_chain"]))
        reason = "explicit_language" if language else "default"
        if not language:
            installed = [name for name in chain if resolve(name)]
            local = [available[name] for name in ("faster-whisper", "funasr") if name in installed]
            if len(installed) <= 1:
                chain, reason = installed or chain, "single_available"
            elif len(local) >= 2:
                language = _detect(
                    media, [item for item in local if item], opts, routing["lid_clip_sec"], warnings
                )
                if language:
                    reason = "detected_language"
        if reason != "single_available":
            routes = routing["by_language"]
            route = (
                routes.get(language)
                or routes.get("default")
                or DEFAULT_CONFIG["routing"]["by_language"]["default"]
            )
            chain = list(dict.fromkeys([route["engine"], *chain]))

    for name in chain:
        recognizer = resolve(name)
        if recognizer is None:
            attempts.append({"engine": name, "status": "unavailable"})
            continue
        model = selected or _default_model(name, config, language)
        try:
            doc = recognizer.transcribe(media, replace(opts, model=model, language=language))
        except ASRKitError as exc:
            if not exc.fallbackable:
                raise
            attempts.append(
                {"engine": name, "status": "failed", "code": exc.code, "message": scrub(str(exc))}
            )
            continue
        attempts.append({"engine": name, "status": "success"})
        if reason == "detected_language" and not doc.detected_language:
            doc.detected_language = language
        if fallback := doc.runtime_meta.get("fallback_reason"):
            warnings.append(scrub(str(fallback)))
        if diarizer and not doc.diarization.enabled:
            diar_device = diar_cfg.get("device") or (
                "auto" if diarizer.name == "sherpa-onnx" and opts.device == "cuda" else opts.device
            )
            turns = diarizer.diarize(
                media,
                DiarizerOptions(
                    num_speakers=opts.num_speakers,
                    min_speakers=opts.min_speakers,
                    max_speakers=opts.max_speakers,
                    cluster_threshold=opts.cluster_threshold,
                    device=str(diar_device),
                    device_index=opts.device_index,
                    model=diar_cfg.get("model"),
                    mirror=opts.mirror,
                    lock_timeout_sec=opts.lock_timeout_sec,
                    progress_file=opts.progress_file,
                    stream=opts.stream,
                    extra=opts.extra,
                ),
            )
            assign_speakers_to_doc(doc, turns, backend=diarizer.name)
            if meta := getattr(diarizer, "last_meta", None):
                doc.runtime_meta.update(meta)
            for warning in getattr(diarizer, "last_warnings", ()):
                warnings.append(scrub(str(warning)))
        return TranscriptionResult(
            doc,
            name,
            doc.runtime_meta.get("model", model),
            doc.runtime_meta.get("repo_id"),
            reason,
            attempts,
            warnings,
        )
    raise FallbackError(
        "No ASR engine completed transcription.",
        code="ALL_ASR_FAILED",
        suggested_action=(
            "Install a backend via `asr-kit backend install faster-whisper` (or `funasr`), "
            "or set `OPENAI_API_KEY` for `cloud-asr`."
        ),
        details={"attempts": attempts},
    )
