"""Speaker attribution and diarizer plugin backends."""

from __future__ import annotations

import inspect
import math
import os
from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from .backends import resolve_backend_runtime
from .config import DEFAULT_CONFIG, HomePaths
from .errors import ConfigError, FallbackError, UnsupportedFeatureError
from .gpu import acquire_gpu_lock, probe_nvidia_gpus
from .logging_utils import StderrLogger
from .media import extract_audio_wav, is_pcm16_mono_wav
from .models import DiarizationMeta, TranscriptDoc
from .models_catalog import (
    ModelSpec,
    all_model_sources,
    model_cache_env,
    pull_model,
    resolve_cached_file,
    resolve_cached_source,
    resolve_model_spec,
)
from .registry import PluginRegistry
from .workers.protocol import run_worker


@dataclass
class DiarizerOptions:
    num_speakers: int | None = None
    min_speakers: int | None = None
    max_speakers: int | None = None
    device: str = "auto"
    device_index: int = 0
    model: str | None = None
    mirror: str = "default"
    lock_timeout_sec: float = 600.0
    stream: bool = False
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


def _validate_speaker_count(name: str, value: int | None) -> int | None:
    if value is None:
        return None
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ConfigError(f"{name} must be a positive integer.")
    return value


def _validate_nonnegative(name: str, value: Any) -> float:
    if (
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not math.isfinite(value)
        or value < 0
    ):
        raise ConfigError(f"{name} must be a non-negative finite number.")
    return float(value)


def _first_onnx(repo_id: str, source: str, required: tuple[str, ...], paths: HomePaths) -> Path:
    for filename in required:
        resolved = resolve_cached_file(repo_id, source, filename, paths)
        if resolved is not None:
            return resolved
    raise ConfigError(
        f"Could not locate ONNX model file for {repo_id}.",
        code="INVALID_MODEL",
        suggested_action="Re-download the diarization model with `asr-kit models pull`.",
    )


class SherpaOnnxDiarizer(Diarizer):
    """Offline speaker diarization backed by sherpa-onnx in an isolated worker."""

    name = "sherpa-onnx"
    default_model = "sherpa-pyannote-3dspeaker"
    worker_module = "asr_kit.workers.sherpa_onnx_worker"

    def __init__(
        self,
        config: Mapping[str, Any],
        *,
        paths: HomePaths | None = None,
        logger: StderrLogger | None = None,
    ) -> None:
        self.config = config
        self.paths = paths or HomePaths()
        self.logger = logger
        self.last_meta: dict[str, Any] = {}
        self.last_warnings: list[str] = []

    def is_available(self) -> bool:
        return resolve_backend_runtime(self.name, paths=self.paths) is not None

    def _ensure_model_files(
        self, spec: ModelSpec, mirror: str, *, stream: bool = False
    ) -> tuple[Path, Path, str, str | None]:
        cached = resolve_cached_source(spec, self.paths)
        endpoint: str | None = None
        if cached and cached[2]:
            source = cached[0]
        else:
            result = pull_model(
                spec.alias,
                paths=self.paths,
                mirror=mirror,
                config=self.config,
                engine=self.name,
                logger=self.logger,
                stream=stream,
            )
            source = next(
                item
                for item in all_model_sources(spec)
                if item.source == result["source"] and item.repo_id == result["repo_id"]
            )
            endpoint = result.get("endpoint")
        if not source.aux_repos:
            raise ConfigError(
                f"Diarization model {spec.alias} is missing an embedding repository.",
                code="INVALID_MODEL",
            )
        files_map = dict(source.repo_files)
        seg_candidates = files_map.get(source.repo_id) or ("model.onnx", "model.int8.onnx")
        emb_repo = source.aux_repos[0]
        emb_candidates = files_map.get(emb_repo)
        if not emb_candidates:
            raise ConfigError(
                f"Diarization model {spec.alias} must declare an ONNX filename for {emb_repo}.",
                code="INVALID_MODEL",
            )
        seg_path = _first_onnx(source.repo_id, source.source, seg_candidates, self.paths)
        emb_path = _first_onnx(emb_repo, source.source, emb_candidates, self.paths)
        return seg_path, emb_path, source.source, endpoint

    def diarize(self, audio_path: Path, options: DiarizerOptions) -> list[SpeakerTurn]:
        self.last_meta = {}
        self.last_warnings = []
        runtime = resolve_backend_runtime(self.name, paths=self.paths)
        if runtime is None:
            raise UnsupportedFeatureError(
                f"Diarizer {self.name!r} is unavailable.",
                code="DIARIZATION_NOT_AVAILABLE",
                suggested_action="Install it via `asr-kit backend install sherpa-onnx`.",
            )
        num = _validate_speaker_count("num_speakers", options.num_speakers)
        minimum = _validate_speaker_count("min_speakers", options.min_speakers)
        maximum = _validate_speaker_count("max_speakers", options.max_speakers)
        if minimum is not None and maximum is not None and minimum > maximum:
            raise ConfigError("min_speakers cannot exceed max_speakers.")

        diar_cfg = {
            **DEFAULT_CONFIG["diarization"],
            **(
                self.config.get("diarization", {})
                if isinstance(self.config.get("diarization"), Mapping)
                else {}
            ),
        }
        model_name = options.model or str(diar_cfg.get("model") or self.default_model)
        spec = resolve_model_spec(model_name, engine=self.name, config=self.config)
        threshold = _validate_nonnegative(
            "cluster_threshold",
            options.extra.get("cluster_threshold", diar_cfg.get("cluster_threshold", 0.5)),
        )
        min_on = _validate_nonnegative(
            "min_duration_on",
            options.extra.get("min_duration_on", diar_cfg.get("min_duration_on", 0.3)),
        )
        min_off = _validate_nonnegative(
            "min_duration_off",
            options.extra.get("min_duration_off", diar_cfg.get("min_duration_off", 0.5)),
        )
        default_threads = max(1, min(4, os.cpu_count() or 1))
        num_threads = options.extra.get("num_threads", diar_cfg.get("num_threads", default_threads))
        if not isinstance(num_threads, int) or isinstance(num_threads, bool) or num_threads < 1:
            raise ConfigError("num_threads must be a positive integer.")

        if num is not None:
            num_clusters = num
        elif minimum is not None and maximum is not None and minimum == maximum:
            num_clusters = minimum
        else:
            num_clusters = -1
            if minimum is not None or maximum is not None:
                warning = (
                    "sherpa-onnx fast clustering does not enforce min/max speaker bounds "
                    "without --num-speakers; using cluster_threshold instead."
                )
                self.last_warnings.append(warning)
                if self.logger:
                    self.logger.warning(warning)

        seg_path, emb_path, source, endpoint = self._ensure_model_files(
            spec, options.mirror, stream=options.stream
        )
        env = model_cache_env(self.paths, mirror=options.mirror)
        if endpoint:
            env["HF_ENDPOINT"] = endpoint
        if source == "huggingface":
            env["HF_HUB_OFFLINE"] = "1"

        device = options.device
        try_cuda = False
        if device == "cuda":
            try_cuda = True
        elif device == "auto" and runtime.accelerator == "cuda":
            cards = probe_nvidia_gpus()["devices"]
            try_cuda = any(card["index"] == options.device_index for card in cards)

        lock = (
            acquire_gpu_lock(
                options.device_index,
                timeout_sec=options.lock_timeout_sec,
                locks_dir=self.paths.locks_dir,
                engine=self.name,
                media=str(audio_path),
                logger=self.logger,
            )
            if try_cuda
            else nullcontext()
        )

        with TemporaryDirectory(prefix="asr-diar-") as temp_dir:
            if is_pcm16_mono_wav(audio_path, sample_rate=16000):
                wav_path = audio_path
            else:
                wav_path = extract_audio_wav(
                    audio_path, Path(temp_dir) / "diarize.wav", sample_rate=16000
                )
            request: dict[str, Any] = {
                "audio_path": str(wav_path),
                "segmentation_model": str(seg_path),
                "embedding_model": str(emb_path),
                "device": device,
                "try_cuda": try_cuda,
                "num_speakers": num_clusters,
                "cluster_threshold": threshold,
                "min_duration_on": min_on,
                "min_duration_off": min_off,
                "num_threads": num_threads,
            }
            with lock:
                if self.logger:
                    self.logger.info(f"Diarizing {audio_path.name} with {self.name} ({spec.alias})")
                reply = run_worker(runtime.python_path, self.worker_module, request, env=env)

        if fallback := reply.get("fallback_reason"):
            self.last_warnings.append(str(fallback))
        self.last_meta = {
            "diarization_model": spec.alias,
            "diarization_device": reply.get("actual_device", "cpu"),
            "diarization_elapsed_sec": reply.get("elapsed_sec"),
        }
        turns_raw = reply.get("turns")
        if not isinstance(turns_raw, list):
            raise FallbackError(
                "Invalid diarization worker response.",
                code="WORKER_FAILED",
            )
        return [
            SpeakerTurn(float(item["start_sec"]), float(item["end_sec"]), str(item["speaker"]))
            for item in turns_raw
        ]


DIARIZER_REGISTRY: PluginRegistry[Diarizer] = PluginRegistry("diarizer")
DIARIZER_REGISTRY.register("sherpa-onnx", SherpaOnnxDiarizer, priority=10)


def _create_diarizer(
    name: str,
    config: Mapping[str, Any],
    *,
    paths: HomePaths | None = None,
    logger: StderrLogger | None = None,
) -> Diarizer:
    factory = DIARIZER_REGISTRY.get_factory(name)
    kwargs: dict[str, Any] = {}
    params: Mapping[str, inspect.Parameter]
    try:
        params = inspect.signature(factory).parameters
    except (ValueError, TypeError):
        params = {}
    accepts_var = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    if accepts_var or "paths" in params:
        kwargs["paths"] = paths
    if accepts_var or "logger" in params:
        kwargs["logger"] = logger
    return factory(config, **kwargs)


def resolve_diarizer(
    backend: str | None,
    config: Mapping[str, Any],
    *,
    paths: HomePaths | None = None,
    logger: StderrLogger | None = None,
) -> Diarizer:
    """Select an explicit backend or the first available plugin in priority order."""
    registered = DIARIZER_REGISTRY.names()
    for name in registered:
        if backend is not None and name != backend:
            continue
        candidate = _create_diarizer(name, config, paths=paths, logger=logger)
        if candidate.is_available():
            return candidate
    details: dict[str, Any] = {"backend": backend, "available": []}
    if registered:
        details["registered"] = registered
    install_hint = (
        f"Install it via `asr-kit backend install {backend or 'sherpa-onnx'}`"
        if backend == "sherpa-onnx" or (backend is None and "sherpa-onnx" in registered)
        else "Disable diarization or configure an available diarizer plugin"
    )
    raise UnsupportedFeatureError(
        "No diarizer is available." if backend is None else f"Diarizer {backend!r} is unavailable.",
        code="DIARIZATION_NOT_AVAILABLE",
        suggested_action=f"{install_hint}, or disable diarization."
        if install_hint.startswith("Install")
        else f"{install_hint}.",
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
