"""Report local readiness without importing inference packages or downloading models."""

import shutil
from collections.abc import Mapping
from typing import Any

from . import SCHEMA_VERSION, __version__
from .backends import list_backends
from .config import DEFAULT_CONFIG, HomePaths
from .gpu import probe_gpu_locks, probe_hardware
from .media import find_ffmpeg, find_ffprobe
from .models_catalog import list_models, total_models_cache_size
from .updater import check_for_update, update_notice


def run_doctor(
    config: Mapping[str, Any], *, paths: HomePaths | None = None, check_network: bool = True
) -> dict[str, Any]:
    paths = paths or HomePaths()
    tools = {"ffmpeg": find_ffmpeg(), "ffprobe": find_ffprobe(), "uv": shutil.which("uv")}
    hardware = probe_hardware()
    locks = probe_gpu_locks(paths.locks_dir)
    backends = list_backends(paths=paths, config=config)
    models = list_models(paths=paths, installed_only=True)
    routing = {**DEFAULT_CONFIG["routing"], **config.get("routing", {})}
    issues = []
    if not tools["ffmpeg"]:
        issues.append("Install ffmpeg for clip-based language detection.")
    if not tools["ffprobe"]:
        issues.append("Install ffprobe to measure media duration.")
    if not tools["uv"]:
        issues.append("Install uv to provision the recommended backend Python version.")
    if not any(item["installed"] for item in backends if item.get("kind", "asr") == "asr"):
        issues.append("Run asr-kit setup --yes or configure the cloud API key.")
    if locks["locked"]:
        issues.append("A GPU is busy. Wait for its owner or select --device cpu.")
    if locks["stale_locks"]:
        issues.append("Stale GPU locks will be reclaimed on the next acquisition.")
    if config.get("device") == "cuda" and not hardware["nvidia"]["available"]:
        issues.append("Check the NVIDIA driver and nvidia-smi or select --device cpu.")
    status = check_for_update(config, paths=paths, allow_network=check_network)
    return {
        "version": __version__,
        "schema_version": SCHEMA_VERSION,
        "home": {
            key: str(getattr(paths, key))
            for key in ("root", "config_file", "models_dir", "envs_dir", "locks_dir")
        },
        "hardware": hardware,
        "tools": tools,
        "gpu_locks": locks,
        "backends": backends,
        "models": {
            "installed_count": len(models),
            "installed_aliases": [model["alias"] for model in models],
            "total_size_bytes": total_models_cache_size(paths),
        },
        "routing": {key: routing[key] for key in ("by_language", "fallback_chain")},
        "issues": issues,
        "update_status": status,
        "update_available": update_notice(status),
    }
