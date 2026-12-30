"""Create and inspect one independent Python environment per local backend."""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import sys
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from .._files import atomic_write_text, checked_subdir, directory_size
from ..config import DEFAULT_CONFIG, MODEL_MIRRORS, HomePaths, validate_mirror_url
from ..errors import ConfigError
from ..gpu import probe_nvidia_gpus
from ..logging_utils import StderrLogger, scrub
from ..shell import run_cmd
from .recipes import RECIPES, BackendRecipe

_METADATA = "asr-kit-env.json"
_INSTALLING = ".asr-kit-installing"
_INDEXES = {
    "tuna": "https://pypi.tuna.tsinghua.edu.cn/simple",
    "aliyun": "https://mirrors.aliyun.com/pypi/simple/",
}
Accelerator = Literal["cuda", "cpu", "unknown"]


@dataclass
class BackendRuntime:
    backend: str
    mode: Literal["isolated", "direct"]
    python_path: Path
    accelerator: Accelerator = "unknown"
    env_dir: Path | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def venv_python_path(env_dir: Path) -> Path:
    if sys.platform == "win32":
        return env_dir / "Scripts" / "python.exe"
    else:
        return env_dir / "bin" / "python"


def _recipe(backend: str) -> BackendRecipe:
    if backend not in RECIPES:
        raise ConfigError(
            f"Unknown local backend: {backend}",
            code="UNKNOWN_BACKEND",
            suggested_action=f"Choose from {', '.join(RECIPES)}.",
        )
    return RECIPES[backend]


def _env_dir(paths: HomePaths, backend: str) -> Path:
    return checked_subdir(paths.envs_dir, paths.envs_dir / backend)


def _metadata(env_dir: Path) -> dict[str, Any] | None:
    """An absent manifest is valid for manually provisioned environments."""
    try:
        data = json.loads((env_dir / _METADATA).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or data.get("backend", env_dir.name) != env_dir.name:
        return None
    return data


def resolve_backend_runtime(
    backend: str, *, paths: HomePaths | None = None, allow_direct: bool = True
) -> BackendRuntime | None:
    recipe = RECIPES.get(backend)
    if not recipe:
        return None
    env_dir = _env_dir(paths or HomePaths(), backend)
    python = venv_python_path(env_dir)
    if python.is_file() and not (env_dir / _INSTALLING).exists():
        metadata = _metadata(env_dir)
        if metadata is not None:
            accelerator: Accelerator = "unknown"
            if metadata.get("accelerator") in ("cpu", "cuda"):
                accelerator = metadata["accelerator"]
            return BackendRuntime(backend, "isolated", python, accelerator, env_dir, metadata)
    if allow_direct and importlib.util.find_spec(recipe.import_name) is not None:
        return BackendRuntime(backend, "direct", Path(sys.executable))
    return None


def _package_index(mirror: str) -> str | None:
    if mirror in MODEL_MIRRORS:
        return None
    if mirror in _INDEXES:
        return _INDEXES[mirror]
    return validate_mirror_url(mirror)


def _validate_options(accelerator: str, mirror: str) -> str | None:
    if accelerator not in {"auto", "cuda", "cpu"}:
        raise ConfigError("Choose auto, cuda or cpu.", code="INVALID_ACCELERATOR")
    return _package_index(mirror)


def _run_step(
    argv: list[str], step: str, *, timeout_sec: float = 1800, stream: bool = False
) -> None:
    result = run_cmd(argv, timeout_sec=timeout_sec, stream_stderr=stream)
    if result.returncode:
        raise ConfigError(
            f"Backend installation failed during {step}.",
            code="BACKEND_INSTALL_FAILED",
            details={
                "step": step,
                "returncode": result.returncode,
                "stderr": scrub(result.stderr)[-2000:],
            },
        )


def install_backend(
    backend: str,
    *,
    accelerator: str = "auto",
    python_version: str | None = None,
    mirror: str = "default",
    paths: HomePaths | None = None,
    logger: StderrLogger | None = None,
    stream: bool = False,
) -> dict[str, Any]:
    recipe = _recipe(backend)
    index = _validate_options(accelerator, mirror)
    env_dir = _env_dir(paths or HomePaths(), backend)
    python = venv_python_path(env_dir)
    if accelerator == "auto":
        accelerator = "cuda" if probe_nvidia_gpus()["available"] else "cpu"
    cuda = accelerator == "cuda"
    packages = recipe.cuda_packages if cuda else recipe.cpu_packages
    torch_index = recipe.cuda_index_url if cuda else recipe.cpu_index_url
    version = python_version or recipe.python_version
    uv = shutil.which("uv")
    if uv:
        create = [uv, "venv", "--python", version, str(env_dir)]
        install = [uv, "pip", "install", "--python", str(python)]
    else:
        version = f"{sys.version_info.major}.{sys.version_info.minor}"
        if logger and version != recipe.python_version:
            logger.warning(
                f"Using host Python {version} for {backend}. Install uv to provision "
                f"the recommended Python {recipe.python_version} automatically."
            )
        create = [sys.executable, "-m", "venv", str(env_dir)]
        install = [str(python), "-m", "pip", "install"]
    if logger:
        logger.info("Installing backend", backend=backend, accelerator=accelerator, python=version)
    try:
        env_dir.mkdir(parents=True, exist_ok=False)
    except FileExistsError as exc:
        raise ConfigError(
            f"Backend environment already exists: {env_dir}",
            code="BACKEND_ENV_EXISTS",
            suggested_action=f"Run asr-kit backend repair {backend} to rebuild it.",
        ) from exc
    try:
        _run_step(create, "environment creation", stream=stream)
        marker = env_dir / _INSTALLING
        marker.touch()
        remaining = list(packages)
        if torch_index:
            torch = ["torch", "torchaudio"]
            # uv prioritizes extra indexes over --index-url. Explicitly put the
            # accelerator index first, keeping PyPI available for dependencies.
            priority = ["--index", torch_index] if uv else []
            if not uv:
                # pip considers versions across all indexes. Install the requested
                # wheels first so a newer generic build cannot supersede them.
                _run_step(
                    [*install, *torch, "--no-deps", "--index-url", torch_index],
                    "PyTorch wheel installation",
                    stream=stream,
                )
            _run_step(
                [
                    *install,
                    *torch,
                    *priority,
                    "--index-url",
                    torch_index,
                    "--extra-index-url",
                    index or "https://pypi.org/simple",
                ],
                "PyTorch installation",
                stream=stream,
            )
            remaining = [item for item in packages if item not in torch]
        index_args = ["--index-url", index] if index else []
        _run_step([*install, *remaining, *index_args], "package installation", stream=stream)
        _run_step(
            [str(python), "-c", f"import {recipe.import_name}"], "import check", timeout_sec=120
        )
        metadata = {
            "backend": backend,
            "accelerator": accelerator,
            "python_version": version,
            "installer": "uv" if uv else "pip",
            "installed_at": datetime.now(timezone.utc).isoformat(),
            "packages": list(packages),
        }
        atomic_write_text(env_dir / _METADATA, json.dumps(metadata, indent=2) + "\n")
        marker.unlink()
    except BaseException:
        # This invocation created the directory exclusively. Never remove a preexisting env.
        if env_dir.is_dir():
            shutil.rmtree(checked_subdir(env_dir.parent, env_dir))
        raise
    return {**metadata, "env_dir": str(env_dir), "python_path": str(python), "installed": True}


def uninstall_backend(backend: str, *, paths: HomePaths | None = None) -> dict[str, Any]:
    _recipe(backend)
    env_dir = _env_dir(paths or HomePaths(), backend)
    removed = env_dir.is_dir()
    if removed:
        shutil.rmtree(env_dir)
    return {"backend": backend, "env_dir": str(env_dir), "removed": removed}


def repair_backend(
    backend: str,
    *,
    accelerator: str | None = None,
    python_version: str | None = None,
    mirror: str = "default",
    paths: HomePaths | None = None,
    logger: StderrLogger | None = None,
    stream: bool = False,
) -> dict[str, Any]:
    _recipe(backend)
    paths = paths or HomePaths()
    if accelerator is None:
        previous = _metadata(_env_dir(paths, backend)) or {}
        saved = previous.get("accelerator")
        accelerator = saved if saved in ("cpu", "cuda") else "auto"
    _validate_options(accelerator, mirror)
    uninstall_backend(backend, paths=paths)
    return install_backend(
        backend,
        accelerator=accelerator,
        python_version=python_version,
        mirror=mirror,
        paths=paths,
        logger=logger,
        stream=stream,
    )


def list_backends(
    *, paths: HomePaths | None = None, config: Mapping[str, Any] | None = None
) -> list[dict[str, Any]]:
    paths = paths or HomePaths()
    rows: list[dict[str, Any]] = []
    for backend, recipe in RECIPES.items():
        runtime = resolve_backend_runtime(backend, paths=paths)
        env_dir = _env_dir(paths, backend)
        rows.append(
            {
                "backend": backend,
                "kind": recipe.kind,
                "installed": runtime is not None,
                "mode": runtime.mode if runtime else "none",
                "accelerator": runtime.accelerator if runtime else "unknown",
                "python_path": str(runtime.python_path) if runtime else None,
                "env_dir": str(env_dir) if env_dir.is_dir() else None,
                "env_size_bytes": directory_size(env_dir),
            }
        )
    cloud = (config or {}).get("engines", {}).get("cloud-asr", {})
    key_env = cloud.get("api_key_env", DEFAULT_CONFIG["engines"]["cloud-asr"]["api_key_env"])
    present = bool(os.environ.get(key_env, "").strip())
    rows.append(
        {
            "backend": "cloud-asr",
            "kind": "asr",
            "installed": present,
            "mode": "api",
            "accelerator": "unknown",
            "python_path": None,
            "env_dir": None,
            "env_size_bytes": 0,
            "api_key_env": key_env,
            "api_key_present": present,
        }
    )
    return rows
