"""Known model repositories and cache operations shared across backend environments."""

from __future__ import annotations

import json
import os
import re
import shutil
import stat
from collections import Counter
from collections.abc import Iterator, Mapping
from contextlib import suppress
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Literal
from urllib.parse import urlsplit

from ._files import checked_subdir, is_link, managed_cache_size, tree_files
from .backends import RECIPES, resolve_backend_runtime
from .config import MODEL_MIRRORS, HomePaths, validate_mirror, validate_mirror_url
from .errors import ConfigError, TransientError
from .logging_utils import StderrLogger, extract_error_summary, scrub
from .shell import run_cmd

Source = Literal["huggingface", "modelscope"]
_HF = "https://huggingface.co"
_MIRROR = "https://hf-mirror.com"


RepoFiles = tuple[tuple[str, tuple[str, ...]], ...]


@dataclass(frozen=True)
class ModelSource:
    source: Source
    repo_id: str
    aux_repos: tuple[str, ...] = ()
    repo_files: RepoFiles = ()


@dataclass(frozen=True)
class DownloadCandidate:
    label: str
    source: Source
    repo_id: str
    aux_repos: tuple[str, ...]
    endpoint: str | None
    repo_files: RepoFiles = ()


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
    alt_sources: tuple[ModelSource, ...] = ()
    repo_files: RepoFiles = ()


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
        alt_sources=(
            ModelSource(
                "huggingface",
                "funasr/paraformer-zh",
                ("funasr/fsmn-vad", "funasr/ct-punc", "funasr/fa-zh"),
            ),
        ),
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
        alt_sources=(
            ModelSource("huggingface", "FunAudioLLM/SenseVoiceSmall", ("funasr/fsmn-vad",)),
        ),
    ),
    ModelSpec(
        "sherpa-pyannote-3dspeaker",
        ("sherpa-diarization",),
        "sherpa-onnx",
        "csukuangfj/sherpa-onnx-pyannote-segmentation-3-0",
        "huggingface",
        ("multilingual",),
        "Pyannote 3.0 segmentation + 3D-Speaker CAM++ zh/en embeddings (ONNX).",
        ("csukuangfj/speaker-embedding-models",),
        approx_size_mb=35,
        min_vram_mb=0,
        repo_files=(
            ("csukuangfj/sherpa-onnx-pyannote-segmentation-3-0", ("model.onnx",)),
            (
                "csukuangfj/speaker-embedding-models",
                ("3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx",),
            ),
        ),
    ),
)


def _files_for_repo(repo_files: RepoFiles, repo_id: str) -> tuple[str, ...]:
    for repo, files in repo_files:
        if repo == repo_id:
            return files
    return ()


def all_model_sources(spec: ModelSpec) -> tuple[ModelSource, ...]:
    primary = ModelSource(spec.source, spec.repo_id, spec.aux_repos, spec.repo_files)
    return (primary, *spec.alt_sources)


def _normalized_endpoint(endpoint: str) -> str:
    url = urlsplit(validate_mirror_url(endpoint))
    host = url.netloc.lower()
    host = host.removesuffix(":443" if url.scheme == "https" else ":80")
    return url._replace(netloc=host, path=url.path.rstrip("/")).geturl()


def download_candidates(spec: ModelSpec, *, mirror: str = "default") -> list[DownloadCandidate]:
    """Choose whole repository sets. Only named preferences permit public fallback."""
    validate_mirror(mirror)
    sources = {s.source: s for s in all_model_sources(spec)}
    hf, ms = sources.get("huggingface"), sources.get("modelscope")
    if mirror not in MODEL_MIRRORS:
        if hf is None:
            raise ConfigError(
                f"{spec.alias} has no Hugging Face repository for a custom mirror.",
                code="INVALID_MIRROR",
            )
        return [
            DownloadCandidate("custom", hf.source, hf.repo_id, hf.aux_repos, mirror, hf.repo_files)
        ]

    candidates = []
    if hf:
        endpoints = [_HF, _MIRROR]
        if mirror == "hf-mirror" or (mirror == "modelscope" and not ms):
            endpoints.reverse()
        elif not ms and (inherited := os.environ.get("HF_ENDPOINT")):
            # A stale environment setting must not disable the public fallbacks.
            try:
                normalized = _normalized_endpoint(inherited)
            except ConfigError:
                pass
            else:
                endpoints.insert(0, normalized if normalized in endpoints else inherited)
        for endpoint in dict.fromkeys(endpoints):
            label = {_HF: "huggingface", _MIRROR: "hf-mirror"}.get(endpoint, "HF_ENDPOINT")
            candidates.append(
                DownloadCandidate(
                    label, hf.source, hf.repo_id, hf.aux_repos, endpoint, hf.repo_files
                )
            )
    if ms:
        primary = DownloadCandidate(
            "modelscope", ms.source, ms.repo_id, ms.aux_repos, None, ms.repo_files
        )
        if mirror in ("default", "modelscope"):
            candidates.insert(0, primary)
        else:
            candidates.append(primary)
    return candidates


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
    elif mirror in ("hf", "huggingface"):
        env["HF_ENDPOINT"] = _HF
    elif mirror == "hf-mirror":
        env["HF_ENDPOINT"] = _MIRROR
    else:
        env["HF_ENDPOINT"] = validate_mirror_url(mirror)
    if "HF_ENDPOINT" in env:
        # Hub staging mode otherwise overrides even an explicit private endpoint.
        env["HUGGINGFACE_CO_STAGING"] = "0"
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
    if source not in ("huggingface", "modelscope") or backend not in RECIPES:
        raise ConfigError("Unknown model source or engine.", code="INVALID_MODEL")
    aux = options.get("aux_repos", ())
    languages = options.get("languages", ())
    for items in (aux, languages):
        if not isinstance(items, (tuple, list)) or not all(isinstance(x, str) for x in items):
            raise ConfigError("Expected a list of model options.", code="INVALID_MODEL")
    for item in aux:
        _repo_parts(item)
    raw_files = options.get("repo_files", {})
    repo_files: list[tuple[str, tuple[str, ...]]] = []
    if isinstance(raw_files, Mapping):
        for r_id, patterns in raw_files.items():
            if (
                not isinstance(r_id, str)
                or not isinstance(patterns, (tuple, list))
                or not all(isinstance(p, str) and p.strip() for p in patterns)
            ):
                raise ConfigError(
                    "Expected repo_files to map repos to file lists.", code="INVALID_MODEL"
                )
            _repo_parts(r_id)
            repo_files.append((r_id, tuple(patterns)))
    elif raw_files:
        raise ConfigError("Expected repo_files to be a mapping.", code="INVALID_MODEL")
    return ModelSpec(
        alias,
        (),
        backend,
        repo,
        source,
        tuple(languages),
        options.get("description", "Custom model repository."),
        tuple(aux),
        repo_files=tuple(repo_files),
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
            names = (spec.alias, *spec.aliases, *(s.repo_id for s in all_model_sources(spec)))
            if any(key == alias.casefold() for alias in names):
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
        yield paths.models_dir / "modelscope" / "models" / f"{org}--{repo}"
        for root in _ms_roots(paths):
            # The older layouts overlap the newer ones. Never treat a layout root as a repo.
            if (root.name, org.lower()) in {
                ("modelscope", "hub"),
                ("modelscope", "models"),
                ("hub", "models"),
            }:
                continue
            yield root / org / repo
    else:
        raise ConfigError(f"Unknown model source: {source}", code="INVALID_MODEL")


def _snapshot_dirs(cache_dir: Path) -> list[Path]:
    snapshots = cache_dir / "snapshots"
    if not snapshots.is_dir():
        return []
    ordered: list[Path] = []
    ref = cache_dir / "refs" / "main"
    if ref.is_file():
        with suppress(OSError):
            rev = ref.read_text(encoding="utf-8").strip()
            candidate = snapshots / rev
            if rev and candidate.is_dir() and candidate.parent == snapshots:
                ordered.append(candidate)
    others = sorted(
        (p for p in snapshots.iterdir() if p.is_dir() and p not in ordered),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return [*ordered, *others]


def _has_required_files(root: Path, required_files: tuple[str, ...]) -> bool:
    return all(
        (candidate := root / name).is_file() and candidate.suffix != ".incomplete"
        for name in required_files
    )


def cached_repo_dir(
    repo_id: str,
    source: str,
    paths: HomePaths | None = None,
    *,
    required_files: tuple[str, ...] = (),
) -> Path | None:
    paths = paths or HomePaths()
    for path in _repo_paths(repo_id, source, paths):
        if not path.is_dir():
            continue
        checked_subdir(paths.models_dir, path)
        # Failed downloads can leave an empty snapshots/master or only a blobs directory.
        snapshots = path / "snapshots"
        if snapshots.is_dir() or (path / "blobs").is_dir():
            if required_files:
                if not any(
                    _has_required_files(snap, required_files) for snap in _snapshot_dirs(path)
                ):
                    continue
            elif not any(p.is_file() and p.suffix != ".incomplete" for p in snapshots.glob("*/*")):
                continue
        elif required_files and not _has_required_files(path, required_files):
            continue
        return path
    return None


def _checked_cached_file(root: Path, candidate: Path) -> Path:
    """Allow HF snapshot symlinks as long as the parent and resolved target stay inside root."""
    checked_subdir(root, candidate.parent)
    base = root.resolve(strict=True)
    target = candidate.resolve(strict=True)
    if not target.is_relative_to(base) or not target.is_file():
        raise ConfigError(f"Unsafe cached model file: {candidate}", code="UNSAFE_PATH")
    return candidate


def resolve_cached_file(
    repo_id: str, source: str, filename: str, paths: HomePaths | None = None
) -> Path | None:
    """Locate a specific file inside a cached repository snapshot or directory."""
    paths = paths or HomePaths()
    cache = cached_repo_dir(repo_id, source, paths, required_files=(filename,))
    if cache is None:
        return None
    if (cache / "snapshots").is_dir():
        for snap in _snapshot_dirs(cache):
            candidate = snap / filename
            if candidate.is_file() and candidate.suffix != ".incomplete":
                return _checked_cached_file(paths.models_dir, candidate)
        return None
    candidate = cache / filename
    return _checked_cached_file(paths.models_dir, candidate) if candidate.is_file() else None


def resolve_cached_source(
    spec: ModelSpec, paths: HomePaths | None = None
) -> tuple[ModelSource, Path, bool] | None:
    """Prefer a complete set from one hub, retaining partial installs for inspection."""
    paths = paths or HomePaths()
    partial = None
    for source in all_model_sources(spec):
        cache = cached_repo_dir(
            source.repo_id,
            source.source,
            paths,
            required_files=_files_for_repo(source.repo_files, source.repo_id),
        )
        if cache is None:
            continue
        if all(
            cached_repo_dir(
                repo,
                source.source,
                paths,
                required_files=_files_for_repo(source.repo_files, repo),
            )
            for repo in source.aux_repos
        ):
            return source, cache, True
        if partial is None:
            partial = (source, cache, False)
    return partial


def _model_info(spec: ModelSpec, paths: HomePaths) -> dict[str, Any]:
    resolved = resolve_cached_source(spec, paths)
    cache = resolved[1] if resolved else None
    auxiliary = []
    if resolved:
        source = resolved[0]
        auxiliary = [
            path
            for repo in source.aux_repos
            if (
                path := cached_repo_dir(
                    repo,
                    source.source,
                    paths,
                    required_files=_files_for_repo(source.repo_files, repo),
                )
            )
            is not None
        ]
    data = asdict(spec)
    data.pop("repo_files", None)
    for alt in data.get("alt_sources", ()):
        if isinstance(alt, dict):
            alt.pop("repo_files", None)
    return {
        **data,
        "installed": cache is not None,
        "cached_source": resolved[0].source if resolved else None,
        "cache_path": str(cache) if cache else None,
        "size_bytes": managed_cache_size([cache], root=paths.models_dir) if cache else 0,
        "aux_size_bytes": managed_cache_size(auxiliary, root=paths.models_dir) if auxiliary else 0,
        "aux_installed": resolved[2] if resolved else not spec.aux_repos,
    }


def total_models_cache_size(paths: HomePaths | None = None) -> int:
    """Include auxiliary repositories and shared files, even outside catalog entries."""
    root = (paths or HomePaths()).models_dir
    return managed_cache_size([root], root=root) if root.is_dir() else 0


def _cached_repos(paths: HomePaths) -> Iterator[tuple[Source, str]]:
    hf = paths.models_dir / "huggingface" / "hub"
    for path in sorted(hf.glob("models--*--*")):
        org, _, repo = path.name.removeprefix("models--").partition("--")
        if path.is_dir() and _valid_component(org) and _valid_component(repo):
            yield "huggingface", f"{org}/{repo}"
    for root in _ms_roots(paths):
        for path in sorted(root.glob("*/*")):
            if path.parent == paths.models_dir / "modelscope" / "models":
                org, _, name = path.name.partition("--")
                if path.is_dir() and _valid_component(org) and _valid_component(name):
                    yield "modelscope", f"{org}/{name}"
                continue
            if path.is_dir() and _valid_component(path.name) and _valid_component(path.parent.name):
                repo = f"{path.parent.name}/{path.name}"
                if path in _repo_paths(repo, "modelscope", paths):
                    yield "modelscope", repo


def list_models(
    *, paths: HomePaths | None = None, installed_only: bool = False, engine: str | None = None
) -> list[dict[str, Any]]:
    paths = paths or HomePaths()
    specs = list(BUILTIN_MODELS)
    known = {
        (source.source, repo)
        for spec in specs
        for source in all_model_sources(spec)
        for repo in (source.repo_id, *source.aux_repos)
    }
    for source, repo in _cached_repos(paths):
        if (source, repo) not in known:
            specs.append(_custom_spec(repo, repo, None, {"source": source}))
            known.add((source, repo))
    rows = [_model_info(spec, paths) for spec in specs if engine is None or engine == spec.engine]
    return [row for row in rows if not installed_only or row["installed"]]


def resolve_local_spec(name: str, paths: HomePaths, config: Mapping[str, Any] | None) -> ModelSpec:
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
    return _model_info(resolve_local_spec(name, paths, config), paths)


def _shared_blob(link: Path, blobs: Path) -> Path | None:
    """Resolve snapshot → repo blob → shared blob chains without trusting link text."""
    try:
        target = link.resolve(strict=True)
        if target.is_relative_to(blobs) and stat.S_ISREG(target.stat().st_mode):
            return checked_subdir(blobs, target)
    except FileNotFoundError:
        pass  # Incomplete downloads can leave dangling links.
    return None


def _prune_blobs(blobs: Path, candidates: set[Path]) -> tuple[int, int]:
    """Keep references from every remaining HF repository, including auxiliary models."""
    try:
        if blobs.resolve(strict=True) != blobs:
            return 0, 0  # The shared root was redirected after the initial validation.
        for repo in blobs.parent.iterdir():
            if not repo.match("models--*"):
                continue
            for entry, info in tree_files(repo, strict=True):
                if not is_link(info):
                    continue
                if entry.is_dir():
                    # A linked directory could hide references. Never traverse it.
                    return 0, 0
                if target := _shared_blob(entry, blobs):
                    candidates.discard(target)
    except (OSError, RuntimeError, ConfigError):
        # An incomplete scan cannot prove that any blob is unreferenced.
        return 0, 0

    pruned = reclaimed = 0
    for blob in candidates:
        with suppress(OSError, RuntimeError):
            # Candidates were canonical when collected. Reject any new redirection.
            if blob.resolve(strict=True) != blob:
                continue
            info = blob.lstat()
            if is_link(info) or not stat.S_ISREG(info.st_mode):
                continue
            blob.unlink()
            pruned += 1
            if info.st_nlink == 1:
                reclaimed += info.st_size
            if blob.parent.parent == blobs and len(blob.parent.name) == 2:
                blob.parent.rmdir()  # Succeeds only for an empty fanout directory.
    return pruned, reclaimed


def _unused_auxiliaries(
    spec: ModelSpec, caches: list[Path], paths: HomePaths, config: Mapping[str, Any] | None
) -> dict[Path, str]:
    """Plan auxiliary removals by hub, including dependencies of cached custom models."""
    requested = [
        (source.source, repo) for source in all_model_sources(spec) for repo in source.aux_repos
    ]
    if not caches or not requested:
        return {}

    others = list(BUILTIN_MODELS)
    for alias in (config or {}).get("model_aliases", {}):
        with suppress(ConfigError):
            others.append(resolve_model_spec(alias, config=config))
    still_needed: set[tuple[str, str]] = set()
    for other in others:
        if other == spec:
            continue
        for source in all_model_sources(other):
            cached = cached_repo_dir(source.repo_id, source.source, paths)
            # An alias for a primary being removed is not a separate installation.
            if cached is not None and cached not in caches:
                still_needed.update(
                    (source.source, os.path.normcase(repo))
                    for repo in (source.repo_id, *source.aux_repos)
                )

    return {
        checked_subdir(paths.models_dir, path): repo
        for hub, repo in requested
        if (hub, os.path.normcase(repo)) not in still_needed
        for path in _repo_paths(repo, hub, paths)
        if path not in caches and path.is_dir()
    }


def remove_model(
    name: str | ModelSpec,
    *,
    paths: HomePaths | None = None,
    config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate every primary and unused auxiliary before removing any directory."""
    paths = paths or HomePaths()
    spec = name if isinstance(name, ModelSpec) else resolve_local_spec(name, paths, config)
    caches = [
        checked_subdir(paths.models_dir, path)
        for source in all_model_sources(spec)
        for path in _repo_paths(source.repo_id, source.source, paths)
        if path.is_dir()
    ]
    auxiliary = _unused_auxiliaries(spec, caches, paths, config)
    removals = [*caches, *auxiliary]
    hub = paths.models_dir / "huggingface" / "hub"
    blobs = None
    if any(cache.parent == hub for cache in removals) and (hub / "blobs").is_dir():
        blobs = checked_subdir(paths.models_dir, hub / "blobs").resolve()
    candidates: set[Path] = set()
    reclaimed = pruned = 0
    links: Counter[tuple[int, int]] = Counter()
    for cache in removals:
        for entry, info in tree_files(cache):
            if not is_link(info):
                # Only the last hard link to a regular file reclaims its bytes.
                key = (info.st_dev, info.st_ino)
                links[key] += 1
                if links[key] == info.st_nlink:
                    reclaimed += info.st_size
            elif blobs is not None and cache.parent == hub:
                with suppress(OSError, RuntimeError, ConfigError):
                    if target := _shared_blob(entry, blobs):
                        candidates.add(target)
    for cache in removals:
        shutil.rmtree(checked_subdir(paths.models_dir, cache))
    if candidates and blobs is not None and blobs.is_dir():
        pruned, blob_bytes = _prune_blobs(blobs, candidates)
        reclaimed += blob_bytes
    return {
        "alias": spec.alias,
        "repo_id": spec.repo_id,
        "removed": bool(caches),
        "cache_path": str(caches[0]) if caches else None,
        "cache_paths": [str(cache) for cache in caches],
        "removed_aux": list(dict.fromkeys(auxiliary.values())),
        "pruned_blobs": pruned,
        "reclaimed_bytes": reclaimed,
    }


_DOWNLOAD = """
import contextlib
import json
import os
import sys

with contextlib.redirect_stdout(sys.stderr):
    if sys.argv[1] == "huggingface":
        from huggingface_hub import snapshot_download
    else:
        from modelscope import snapshot_download
    patterns = json.loads(os.environ.get("ASR_KIT_DOWNLOAD_PATTERNS", "{}"))
    paths = [
        str(
            snapshot_download(repo, allow_patterns=patterns[repo])
            if patterns.get(repo)
            else snapshot_download(repo)
        )
        for repo in sys.argv[3:]
    ]
with open(sys.argv[2], "w", encoding="utf-8") as report:
    json.dump({"paths": paths}, report)
"""


def _download_candidate(
    python: Path, candidate: DownloadCandidate, paths: HomePaths, *, stream: bool = False
) -> list[str]:
    """Use a fresh process and report for each hub, including its auxiliary models."""
    env = model_cache_env(paths, mirror=candidate.endpoint or "modelscope")
    if candidate.label == "hf-mirror":
        env["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    if candidate.label == "custom":
        env.update(
            HF_HUB_DISABLE_XET="1", HF_HUB_DISABLE_TELEMETRY="1", HF_HUB_DISABLE_UPDATE_CHECK="1"
        )
    if candidate.repo_files:
        env["ASR_KIT_DOWNLOAD_PATTERNS"] = json.dumps(
            {repo: list(files) for repo, files in candidate.repo_files if files}
        )
    repos = [candidate.repo_id, *candidate.aux_repos]
    # A native library may write directly to stdout. Close the report before
    # launching the child so Windows permits the child to reopen it.
    with NamedTemporaryFile(prefix="asr-kit-", suffix=".json", delete=False) as file:
        report = Path(file.name)
    try:
        result = run_cmd(
            [str(python), "-c", _DOWNLOAD, candidate.source, str(report), *repos],
            env=env,
            timeout_sec=3600,
            stream_stderr=stream,
        )
        if result.returncode:
            raise TransientError(
                f"Downloader exited with status {result.returncode}.",
                details={"returncode": result.returncode, "stderr": result.stderr},
            )
        try:
            downloaded = json.loads(report.read_bytes())["paths"]
            if (
                not isinstance(downloaded, list)
                or len(downloaded) != len(repos)
                or not all(isinstance(item, str) and item.strip() for item in downloaded)
            ):
                raise ValueError("Invalid download paths")
            return downloaded
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise TransientError(
                "Invalid download report.",
                details={"returncode": result.returncode, "stderr": result.stderr},
            ) from exc
    finally:
        report.unlink(missing_ok=True)


def pull_model(
    name: str,
    *,
    paths: HomePaths | None = None,
    mirror: str = "default",
    config: Mapping[str, Any] | None = None,
    engine: str | None = None,
    logger: StderrLogger | None = None,
    stream: bool = False,
) -> dict[str, Any]:
    paths = paths or HomePaths()
    spec = resolve_model_spec(name, engine=engine, config=config)
    candidates = download_candidates(spec, mirror=mirror)
    runtime = resolve_backend_runtime(spec.engine, paths=paths)
    if runtime is None:
        raise ConfigError(
            f"Missing backend: {spec.engine}",
            code="BACKEND_NOT_INSTALLED",
            suggested_action=f"Run `asr-kit backend install {spec.engine}` first.",
        )
    if logger:
        logger.info(f"Downloading {spec.alias} via {candidates[0].label} ({candidates[0].repo_id})")
    attempts: list[dict[str, Any]] = []
    for index, candidate in enumerate(candidates):
        attempt: dict[str, Any] = {
            "source": candidate.label,
            "hub": candidate.source,
            "repo_id": candidate.repo_id,
            "endpoint": scrub(candidate.endpoint) if candidate.endpoint else None,
        }
        attempts.append(attempt)
        try:
            downloaded = _download_candidate(runtime.python_path, candidate, paths, stream=stream)
        except TransientError as exc:
            stderr = exc.details.get("stderr", "")
            reason = extract_error_summary(stderr)
            if not reason:
                reason = extract_error_summary(str(exc))
            elif exc.details.get("returncode") == 0:
                reason = f"{exc} {reason}"[:240]
            attempt.update(
                status="failed",
                returncode=exc.details.get("returncode"),
                reason=reason,
                stderr=scrub(stderr)[-1500:],
            )
            if logger and index + 1 < len(candidates):
                following = candidates[index + 1]
                logger.warning(
                    f"Source {candidate.label!r} failed ({reason}). "
                    f"Trying fallback source {following.label!r} ({following.repo_id})..."
                )
            continue
        attempt["status"] = "ok"
        return {
            "alias": spec.alias,
            "repo_id": candidate.repo_id,
            "engine": spec.engine,
            "source": candidate.source,
            "source_label": candidate.label,
            "mirror": mirror,
            "endpoint": candidate.endpoint,
            "paths": downloaded,
            "attempts": attempts,
            "fallback_used": len(attempts) > 1,
        }

    reasons = "; ".join(f"{a['source']} ({a['reason']})" for a in attempts)
    sources = f"all {len(attempts)} sources" if len(attempts) > 1 else "the selected source"
    raise TransientError(
        f"Failed to download {spec.alias} from {sources}: {reasons}.",
        code="MODEL_DOWNLOAD_FAILED",
        suggested_action=(
            "Check network or proxy settings (e.g. direct vs TUN routing for modelscope.cn / "
            "huggingface.co), retry later, or pass --mirror hf-mirror / --mirror <url>."
        ),
        details={"alias": spec.alias, "attempts": attempts},
    )
