"""Known model repositories and cache operations shared across backend environments."""

from __future__ import annotations

import json
import os
import re
import shutil
from collections.abc import Iterator, Mapping
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Literal

from ._files import checked_subdir, directory_size
from .backends import resolve_backend_runtime
from .config import HomePaths, validate_mirror_url
from .errors import ConfigError, TransientError
from .logging_utils import StderrLogger, scrub
from .shell import run_cmd

Source = Literal["huggingface", "modelscope"]


@dataclass(frozen=True)
class ModelSpec:
    alias: str
    aliases: tuple[str, ...]
    engine: str
    repo_id: str
    source: Source
    languages: tuple[str, ...]
    description: str
    aux_repos: tuple[str, ...] = ()
    approx_size_mb: int = 0
    min_vram_mb: int = 0


_VAD = "iic/speech_fsmn_vad_zh-cn-16k-common-pytorch"
_PUNC = "iic/punc_ct-transformer_zh-cn-common-vocab272727-pytorch"
BUILTIN_MODELS = (
    ModelSpec(
        "large-v3-turbo-ct2",
        ("large-v3-turbo",),
        "faster-whisper",
        "deepdml/faster-whisper-large-v3-turbo-ct2",
        "huggingface",
        ("multilingual",),
        "Whisper large-v3-turbo for CTranslate2.",
        approx_size_mb=1600,
        min_vram_mb=4000,
    ),
    *(
        ModelSpec(
            size,
            (),
            "faster-whisper",
            f"Systran/faster-whisper-{size}",
            "huggingface",
            ("multilingual",),
            f"Whisper {size} for CTranslate2.",
            approx_size_mb=size_mb,
            min_vram_mb=vram_mb,
        )
        for size, size_mb, vram_mb in (
            ("large-v3", 3000, 6000),
            ("medium", 1500, 4000),
            ("small", 500, 2000),
            ("base", 150, 1000),
            ("tiny", 75, 1000),
        )
    ),
    ModelSpec(
        "paraformer-zh",
        (),
        "funasr",
        "iic/speech_paraformer-large-vad-punc_asr_nat-zh-cn-16k-common-vocab8404-pytorch",
        "modelscope",
        ("zh",),
        "Chinese Paraformer with VAD and punctuation.",
        (_VAD, _PUNC),
        approx_size_mb=900,
        min_vram_mb=2000,
    ),
    ModelSpec(
        "sensevoice-small",
        ("SenseVoiceSmall",),
        "funasr",
        "iic/SenseVoiceSmall",
        "modelscope",
        ("zh", "en", "yue", "ja", "ko"),
        "Multilingual SenseVoice Small.",
        (_VAD,),
        approx_size_mb=900,
        min_vram_mb=2000,
    ),
)


def model_cache_env(paths: HomePaths | None = None, *, mirror: str = "default") -> dict[str, str]:
    """Return subprocess overrides without changing the parent environment."""
    models = (paths or HomePaths()).models_dir
    hf = models / "huggingface"
    env = {
        "HF_HOME": str(hf),
        "HF_HUB_CACHE": str(hf / "hub"),
        "HUGGINGFACE_HUB_CACHE": str(hf / "hub"),
        "MODELSCOPE_CACHE": str(models / "modelscope"),
    }
    if mirror in {"default", "modelscope"}:
        if endpoint := os.environ.get("HF_ENDPOINT"):
            env["HF_ENDPOINT"] = endpoint
    elif mirror == "hf-mirror":
        env["HF_ENDPOINT"] = "https://hf-mirror.com"
    else:
        env["HF_ENDPOINT"] = validate_mirror_url(mirror)
    return env


def _valid_component(part: str) -> bool:
    return bool(re.fullmatch(r"[\w-][\w.-]*", part)) and not part.endswith(".")


def _repo_parts(repo_id: str) -> tuple[str, str]:
    org, _, name = repo_id.partition("/")
    for part in (org, name):
        if not _valid_component(part):
            raise ConfigError(f"Expected an org/repo model ID: {repo_id!r}", code="INVALID_MODEL")
    return org, name


def _custom_spec(
    alias: str, repo: str, engine: str | None, options: Mapping[str, Any]
) -> ModelSpec:
    org, _ = _repo_parts(repo)
    source: Source | None = options.get("source")
    backend = options.get("engine") or engine
    if not backend:
        backend = (
            "funasr"
            if source == "modelscope" or (not source and org == "iic")
            else "faster-whisper"
        )
    if not source:
        source = "modelscope" if backend == "funasr" else "huggingface"
    if source not in ("huggingface", "modelscope") or backend not in ("funasr", "faster-whisper"):
        raise ConfigError("Unknown model source or engine.", code="INVALID_MODEL")
    aux = options.get("aux_repos", ())
    languages = options.get("languages", ())
    for items in (aux, languages):
        if not isinstance(items, (tuple, list)) or not all(isinstance(x, str) for x in items):
            raise ConfigError("Expected a list of model options.", code="INVALID_MODEL")
    for item in aux:
        _repo_parts(item)
    return ModelSpec(
        alias,
        (),
        backend,
        repo,
        source,
        tuple(languages),
        options.get("description", "Custom model repository."),
        tuple(aux),
    )


def resolve_model_spec(
    name: str, *, engine: str | None = None, config: Mapping[str, Any] | None = None
) -> ModelSpec:
    """Resolve a user alias (string or mapping), built-in name, or explicit repo ID."""
    aliases = (config or {}).get("model_aliases", {})
    if not isinstance(aliases, Mapping) or not all(isinstance(alias, str) for alias in aliases):
        raise ConfigError("Expected a mapping of model aliases.", code="INVALID_MODEL")
    key = name.strip().casefold()
    override = next((value for alias, value in aliases.items() if alias.casefold() == key), None)
    if isinstance(override, Mapping):
        repo = override.get("repo_id")
        if not isinstance(repo, str):
            raise ConfigError("A model alias needs a repo_id.", code="INVALID_MODEL")
        spec = _custom_spec(name, repo, engine, override)
    elif isinstance(override, str):
        spec = replace(resolve_model_spec(override, engine=engine), alias=name)
    elif override is not None:
        raise ConfigError("Invalid model alias definition.", code="INVALID_MODEL")
    else:
        for spec in BUILTIN_MODELS:
            if any(key == alias.casefold() for alias in (spec.alias, spec.repo_id, *spec.aliases)):
                break
        else:
            if "/" not in name:
                raise ConfigError(f"Unknown model: {name}", code="UNKNOWN_MODEL")
            spec = _custom_spec(name, name, engine, {})
    if engine is not None and engine != spec.engine:
        raise ConfigError(f"Model {name} does not support {engine}.", code="MODEL_ENGINE_MISMATCH")
    return spec


def _ms_roots(paths: HomePaths) -> tuple[Path, ...]:
    base = paths.models_dir / "modelscope"
    return base / "hub" / "models", base / "hub", base


def _repo_paths(repo_id: str, source: str, paths: HomePaths) -> Iterator[Path]:
    org, repo = _repo_parts(repo_id)
    if source == "huggingface":
        yield paths.models_dir / "huggingface" / "hub" / f"models--{org}--{repo}"
    elif source == "modelscope":
        for root in _ms_roots(paths):
            # The older layouts overlap the newer ones. Never treat a layout root as a repo.
            if (root.name, org.lower()) in {("modelscope", "hub"), ("hub", "models")}:
                continue
            yield root / org / repo
    else:
        raise ConfigError(f"Unknown model source: {source}", code="INVALID_MODEL")


def cached_repo_dir(repo_id: str, source: str, paths: HomePaths | None = None) -> Path | None:
    paths = paths or HomePaths()
    for path in _repo_paths(repo_id, source, paths):
        if path.is_dir():
            return checked_subdir(paths.models_dir, path)
    return None


def _model_info(spec: ModelSpec, paths: HomePaths) -> dict[str, Any]:
    cache = cached_repo_dir(spec.repo_id, spec.source, paths)
    return {
        **asdict(spec),
        "installed": cache is not None,
        "cache_path": str(cache) if cache else None,
        "size_bytes": directory_size(cache) if cache else 0,
        "aux_installed": all(cached_repo_dir(repo, spec.source, paths) for repo in spec.aux_repos),
    }


def _cached_repos(paths: HomePaths) -> Iterator[tuple[Source, str]]:
    hf = paths.models_dir / "huggingface" / "hub"
    for path in sorted(hf.glob("models--*--*")):
        org, _, repo = path.name.removeprefix("models--").partition("--")
        if path.is_dir() and _valid_component(org) and _valid_component(repo):
            yield "huggingface", f"{org}/{repo}"
    for root in _ms_roots(paths):
        for path in sorted(root.glob("*/*")):
            if path.is_dir() and _valid_component(path.name) and _valid_component(path.parent.name):
                repo = f"{path.parent.name}/{path.name}"
                if path in _repo_paths(repo, "modelscope", paths):
                    yield "modelscope", repo


def list_models(
    *, paths: HomePaths | None = None, installed_only: bool = False, engine: str | None = None
) -> list[dict[str, Any]]:
    paths = paths or HomePaths()
    specs = list(BUILTIN_MODELS)
    known = {(s.source, repo) for s in specs for repo in (s.repo_id, *s.aux_repos)}
    for source, repo in _cached_repos(paths):
        if (source, repo) not in known:
            specs.append(_custom_spec(repo, repo, None, {"source": source}))
            known.add((source, repo))
    rows = [_model_info(spec, paths) for spec in specs if engine is None or engine == spec.engine]
    return [row for row in rows if not installed_only or row["installed"]]


def _local_spec(name: str, paths: HomePaths, config: Mapping[str, Any] | None) -> ModelSpec:
    spec = resolve_model_spec(name, config=config)
    # A bare, uncatalogued ID can have been discovered in either cache.
    if name == spec.repo_id == spec.alias and not cached_repo_dir(name, spec.source, paths):
        other = "modelscope" if spec.source == "huggingface" else "huggingface"
        if cached_repo_dir(name, other, paths):
            return _custom_spec(name, name, None, {"source": other})
    return spec


def get_model_info(
    name: str, *, paths: HomePaths | None = None, config: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    paths = paths or HomePaths()
    return _model_info(_local_spec(name, paths, config), paths)


def remove_model(
    name: str, *, paths: HomePaths | None = None, config: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """Remove only the primary repository. Auxiliary models can be shared."""
    paths = paths or HomePaths()
    spec = _local_spec(name, paths, config)
    cache = cached_repo_dir(spec.repo_id, spec.source, paths)
    if cache:
        shutil.rmtree(checked_subdir(paths.models_dir, cache))
    return {
        "alias": spec.alias,
        "repo_id": spec.repo_id,
        "removed": cache is not None,
        "cache_path": str(cache) if cache else None,
    }


_DOWNLOAD = """
import contextlib
import json
import sys

with contextlib.redirect_stdout(sys.stderr):
    if sys.argv[1] == "huggingface":
        from huggingface_hub import snapshot_download
    else:
        from modelscope import snapshot_download
    paths = [str(snapshot_download(repo)) for repo in sys.argv[3:]]
with open(sys.argv[2], "w", encoding="utf-8") as report:
    json.dump({"paths": paths}, report)
"""


def pull_model(
    name: str,
    *,
    paths: HomePaths | None = None,
    mirror: str = "default",
    config: Mapping[str, Any] | None = None,
    engine: str | None = None,
    logger: StderrLogger | None = None,
) -> dict[str, Any]:
    """Pass repository IDs as arguments, never interpolated into Python code."""
    paths = paths or HomePaths()
    spec = resolve_model_spec(name, engine=engine, config=config)
    env = model_cache_env(paths, mirror=mirror)
    runtime = resolve_backend_runtime(spec.engine, paths=paths)
    if runtime is None:
        raise ConfigError(
            f"Missing backend: {spec.engine}",
            code="BACKEND_NOT_INSTALLED",
            suggested_action=f"Run `asr-kit backend install {spec.engine}` first.",
        )
    if logger:
        logger.info("Downloading model", repo_id=spec.repo_id, engine=spec.engine)
    repos = [spec.repo_id, *spec.aux_repos]
    # A native library may write directly to stdout. Close the report before
    # launching the child so Windows permits the child to reopen it.
    with NamedTemporaryFile(prefix="asr-kit-", suffix=".json", delete=False) as file:
        report = Path(file.name)
    try:
        result = run_cmd(
            [str(runtime.python_path), "-c", _DOWNLOAD, spec.source, str(report), *repos],
            env=env,
            timeout_sec=3600,
        )
        if result.returncode:
            raise TransientError(
                f"Download failed for {spec.repo_id}.",
                code="MODEL_DOWNLOAD_FAILED",
                details={"returncode": result.returncode, "stderr": scrub(result.stderr)[-2000:]},
            )
        downloaded = json.loads(report.read_bytes())["paths"]
        if (
            not isinstance(downloaded, list)
            or len(downloaded) != len(repos)
            or not all(isinstance(item, str) and item for item in downloaded)
        ):
            raise ValueError("Invalid download paths")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise TransientError("Invalid download report.", code="MODEL_DOWNLOAD_FAILED") from exc
    finally:
        report.unlink(missing_ok=True)
    return {
        "alias": spec.alias,
        "repo_id": spec.repo_id,
        "engine": spec.engine,
        "source": spec.source,
        "mirror": mirror,
        "paths": downloaded,
    }
