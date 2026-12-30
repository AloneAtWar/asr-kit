"""ASR engine API and shared orchestration for isolated inference."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Mapping
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..backends import resolve_backend_runtime
from ..config import HomePaths
from ..errors import ConfigError, FallbackError
from ..gpu import acquire_gpu_lock, probe_nvidia_gpus, recommend_cuda_params
from ..logging_utils import StderrLogger
from ..media import probe_media_duration
from ..models import TranscriptDoc
from ..models_catalog import (
    ModelSpec,
    all_model_sources,
    model_cache_env,
    pull_model,
    resolve_cached_source,
    resolve_model_spec,
)
from ..workers.protocol import run_worker


@dataclass
class TranscribeOptions:
    model: str = "auto"
    language: str | None = "auto"
    device: str = "auto"
    device_index: int = 0
    compute_type: str = "auto"
    batch_size: int | str = "auto"
    beam_size: int = 5
    vad_filter: bool = True
    min_silence_duration_ms: int = 500
    prompt: str | None = None
    hotwords: str | None = None
    progress_file: Path | None = None
    lock_timeout_sec: float = 600.0
    mirror: str = "default"
    diarize: bool = False
    diarize_backend: str | None = None
    num_speakers: int | None = None
    min_speakers: int | None = None
    max_speakers: int | None = None
    cluster_threshold: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)
    stream: bool = False

    def __post_init__(self) -> None:
        if self.device not in ("cpu", "auto", "cuda"):
            raise ConfigError("Choose auto, cpu or cuda.")
        for key, minimum in (("device_index", 0), ("beam_size", 1), ("min_silence_duration_ms", 0)):
            value = getattr(self, key)
            if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
                raise ConfigError(f"{key} must be an integer of at least {minimum}.")
        if not isinstance(self.lock_timeout_sec, (int, float)) or not math.isfinite(
            self.lock_timeout_sec
        ):
            raise ConfigError("Lock timeout must be a finite number.")
        if self.cluster_threshold is not None and (
            not isinstance(self.cluster_threshold, (int, float))
            or isinstance(self.cluster_threshold, bool)
            or not math.isfinite(self.cluster_threshold)
            or self.cluster_threshold < 0
        ):
            raise ConfigError("cluster_threshold must be a non-negative finite number.")
        if self.batch_size != "auto":
            _, self.batch_size = recommend_cuda_params(None, batch_size=self.batch_size)


class ASREngine(ABC):
    name: str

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

    @abstractmethod
    def is_available(self) -> bool:
        """Check whether this installation can run the engine."""

    @abstractmethod
    def transcribe(self, media_path: Path, options: TranscribeOptions) -> TranscriptDoc:
        """Transcribe a validated media file."""

    def detect_language(
        self, clip_path: Path, options: TranscribeOptions
    ) -> tuple[str, float] | None:
        return None


class LocalEngine(ASREngine):
    worker_module: str
    default_model: str
    lid_model: str
    needs_duration = False

    def is_available(self) -> bool:
        return resolve_backend_runtime(self.name, paths=self.paths) is not None

    def ensure_model_source(
        self, spec: ModelSpec, mirror: str, *, stream: bool = False
    ) -> tuple[str, str, tuple[str, ...], str | None]:
        cached = resolve_cached_source(spec, self.paths)
        if cached and cached[2]:
            source = cached[0]
            return source.source, source.repo_id, source.aux_repos, None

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
        return source.source, source.repo_id, source.aux_repos, result.get("endpoint")

    def _invoke(self, path: Path, options: TranscribeOptions, *, detect: bool) -> dict[str, Any]:
        runtime = resolve_backend_runtime(self.name, paths=self.paths)
        if runtime is None:
            raise FallbackError(f"{self.name} is not installed.", code="BACKEND_NOT_INSTALLED")
        model = self.lid_model if detect else options.model
        if not model or model == "auto":
            model = self.default_model
        spec = resolve_model_spec(model, engine=self.name, config=self.config)
        env = model_cache_env(self.paths, mirror=options.mirror)
        source, repo_id, aux_repos, endpoint = self.ensure_model_source(
            spec, options.mirror, stream=options.stream
        )
        if endpoint:
            env["HF_ENDPOINT"] = endpoint
        # Downloads are complete before the GPU lock. Skip SDK metadata requests in the worker.
        if source == "huggingface":
            env["HF_HUB_OFFLINE"] = "1"
        else:
            env["FUNASR_MODELSCOPE_LOCAL_ONLY"] = "1"
        device, index = options.device, options.device_index
        free = None
        if device != "cpu":
            devices = probe_nvidia_gpus()["devices"]
            card = next((item for item in devices if item["index"] == index), None)
            if card:
                free = card["memory_free_mb"]
            if device == "auto" and (
                runtime.accelerator == "cpu" or (not card and runtime.accelerator != "cuda")
            ):
                device = "cpu"
        compute, batch = recommend_cuda_params(
            free, device=device, compute_type=options.compute_type, batch_size=options.batch_size
        )
        request: dict[str, Any] = {
            "action": "detect_language" if detect else "transcribe",
            "media_path": str(path),
            "model": spec.alias,
            "source": source,
            "hub": "hf" if source == "huggingface" else "ms",
            "repo_id": repo_id,
            "aux_repos": aux_repos,
            "device": device,
            "device_index": index,
            "compute_type": compute,
            "batch_size": batch,
            "language": None if detect or options.language == "auto" else options.language,
            "beam_size": options.beam_size,
            "vad_filter": options.vad_filter,
            "min_silence_duration_ms": options.min_silence_duration_ms,
            "prompt": options.prompt,
            "hotwords": options.hotwords,
            "word_timestamps": bool(options.diarize) and not detect,
            "progress_file": str(options.progress_file)
            if options.progress_file and not detect
            else None,
        }
        if device == "auto":
            # The backend may see fewer CUDA devices than the host. Keep the user's
            # original settings available so CPU inference never inherits GPU defaults.
            request["cpu_options"] = {
                "compute_type": options.compute_type,
                "batch_size": options.batch_size,
            }
        if not detect and self.needs_duration:
            # Text-only results need the source duration for the final cue.
            request["audio_duration_sec"] = probe_media_duration(path)
        lock = (
            acquire_gpu_lock(
                index,
                timeout_sec=options.lock_timeout_sec,
                locks_dir=self.paths.locks_dir,
                engine=self.name,
                media=str(path),
                logger=self.logger,
            )
            if device != "cpu"
            else nullcontext()
        )
        with lock:
            if not detect and self.logger:
                self.logger.info(
                    f"Transcribing {path.name} with {self.name} ({spec.alias}) on {device}"
                )
            reply = run_worker(runtime.python_path, self.worker_module, request, env=env)
        if not detect:
            if not reply.get("audio_duration_sec"):
                reply["audio_duration_sec"] = (
                    request["audio_duration_sec"]
                    if self.needs_duration
                    else probe_media_duration(path)
                )
            meta = reply.setdefault("runtime_meta", {})
            meta.update(runtime_mode=runtime.mode)
            meta.setdefault("model", spec.alias)
            meta.setdefault("repo_id", repo_id)
            if (
                reply.get("audio_duration_sec")
                and meta.get("elapsed_sec") is not None
                and meta.get("rtf") is None
            ):
                meta["rtf"] = round(meta["elapsed_sec"] / reply["audio_duration_sec"], 4)
        return reply

    def transcribe(self, media_path: Path, options: TranscribeOptions) -> TranscriptDoc:
        return TranscriptDoc.from_dict(self._invoke(media_path, options, detect=False))

    def detect_language(
        self, clip_path: Path, options: TranscribeOptions
    ) -> tuple[str, float] | None:
        result = self._invoke(clip_path, options, detect=True)
        if not result.get("language"):
            return None
        return result["language"], float(result.get("probability") or 0)
