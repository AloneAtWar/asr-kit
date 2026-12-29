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
from ..models_catalog import model_cache_env, resolve_model_spec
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
    extra: dict[str, Any] = field(default_factory=dict)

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

    def _invoke(self, path: Path, options: TranscribeOptions, *, detect: bool) -> dict[str, Any]:
        runtime = resolve_backend_runtime(self.name, paths=self.paths)
        if runtime is None:
            raise FallbackError(f"{self.name} is not installed.", code="BACKEND_NOT_INSTALLED")
        model = self.lid_model if detect else options.model
        if not model or model == "auto":
            model = self.default_model
        spec = resolve_model_spec(model, engine=self.name, config=self.config)
        env = model_cache_env(self.paths, mirror=options.mirror)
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
            "repo_id": spec.repo_id,
            "aux_repos": spec.aux_repos,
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
            meta.setdefault("repo_id", spec.repo_id)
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
