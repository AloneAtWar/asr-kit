"""Layered configuration and per-user storage paths."""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Iterator, Mapping
from contextlib import suppress
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from difflib import get_close_matches
from importlib import import_module
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from ._files import atomic_write_text
from ._yaml_subset import load_subset
from .errors import ConfigError
from .retry import RetryPolicy

_BACKENDS = ("faster-whisper", "funasr", "cloud-asr")
MODEL_MIRRORS = ("default", "modelscope", "huggingface", "hf", "hf-mirror")

DEFAULT_CONFIG: dict[str, Any] = {
    "device": "auto",
    "device_index": 0,
    "compute_type": "auto",
    "batch_size": "auto",
    "beam_size": 5,
    "vad_filter": True,
    "min_silence_duration_ms": 500,
    "lock_timeout_sec": 600,
    "mirror": "default",
    "formats": ["json", "srt"],
    "routing": {
        "by_language": {
            "zh": {"engine": "funasr", "model": "paraformer-zh"},
            "default": {"engine": "faster-whisper", "model": "large-v3-turbo-ct2"},
        },
        "fallback_chain": list(_BACKENDS),
        "lid_clip_sec": 30,
    },
    "engines": {
        "faster-whisper": {},
        "funasr": {},
        "cloud-asr": {
            "base_url": "https://api.openai.com/v1",
            "api_key_env": "OPENAI_API_KEY",
            "model": "whisper-1",
        },
    },
    "diarization": {
        "backend": None,
        "model": "sherpa-pyannote-3dspeaker",
        "cluster_threshold": 0.65,
        "min_duration_on": 0.3,
        "min_duration_off": 0.5,
    },
    "update": {
        "enabled": True,
        "repo": "AloneAtWar/asr-kit",
        "ttl_hours": 24,
        "timeout_sec": 3.0,
    },
    "retry": asdict(RetryPolicy()),
}


def validate_mirror(mirror: str) -> str:
    return mirror if mirror in MODEL_MIRRORS else validate_mirror_url(mirror)


def validate_mirror_url(mirror: str) -> str:
    """Validate a custom package or model endpoint without echoing credentials."""
    try:
        url = urlsplit(mirror)
        if (
            url.scheme in {"http", "https"}
            and url.hostname
            and not any(char.isspace() for char in mirror)
            and url.port != 0
        ):
            return mirror
    except ValueError as exc:
        raise ConfigError("Invalid mirror URL.", code="INVALID_MIRROR") from exc
    raise ConfigError("Expected an HTTP or HTTPS mirror URL.", code="INVALID_MIRROR")


def resolve_home_dir() -> Path:
    if home := os.environ.get("ASR_KIT_HOME"):
        return Path(home).expanduser()
    variable = "LOCALAPPDATA" if sys.platform == "win32" else "XDG_DATA_HOME"
    if base := os.environ.get(variable):
        return Path(base).expanduser() / "asr-kit"
    return Path.home() / ".asr-kit"


@dataclass
class HomePaths:
    """Resolve paths without creating directories or changing the environment."""

    root: Path = field(default_factory=resolve_home_dir)
    config_file: Path = field(init=False)
    cache_dir: Path = field(init=False)
    locks_dir: Path = field(init=False)
    models_dir: Path = field(init=False)
    envs_dir: Path = field(init=False)
    update_cache_file: Path = field(init=False)

    def __post_init__(self) -> None:
        candidates = [self.root / f"config.{ext}" for ext in ("yaml", "yml", "json")]
        self.config_file = next((path for path in candidates if path.is_file()), candidates[0])
        self.cache_dir = self.root / "cache"
        self.locks_dir = self.root / "locks"
        self.models_dir = self.root / "models"
        self.envs_dir = self.root / "envs"
        self.update_cache_file = self.cache_dir / "update.json"


def _load_yaml(text: str) -> Any:
    try:
        yaml = import_module("yaml")
    except ImportError:
        return load_subset(text)
    try:
        return yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ValueError("Invalid YAML") from exc


def load_structured_file(path: Path) -> dict[str, Any]:
    """Read an explicit configuration file. A missing file is an error."""
    try:
        text = path.read_text(encoding="utf-8-sig")
        data = json.loads(text) if path.suffix.lower() == ".json" else _load_yaml(text)
    except FileNotFoundError as exc:
        raise ConfigError(f"Config file not found: {path}", code="CONFIG_FILE_NOT_FOUND") from exc
    except OSError as exc:
        raise ConfigError(f"Cannot read {path}: {exc}", code="CONFIG_READ_ERROR") from exc
    except ValueError as exc:
        raise ConfigError(
            f"Invalid configuration in {path}.",
            code="INVALID_CONFIG_FORMAT",
            suggested_action="Check the syntax, use JSON or install asr-kit[yaml] for full YAML.",
        ) from exc
    if data is None and path.suffix.lower() != ".json":
        return {}
    if not isinstance(data, dict) or not all(isinstance(key, str) for key in data):
        raise ConfigError(f"Expected a mapping in {path}.", code="INVALID_CONFIG_FORMAT")
    return data


def load_user_config(path: Path | None = None) -> dict[str, Any]:
    """Load just the user's overrides, keeping defaults and environment out of saved files."""
    path = path or HomePaths().config_file
    return load_structured_file(path) if path.exists() else {}


def save_user_config(config: Mapping[str, Any], path: Path | None = None) -> Path:
    """Save JSON when PyYAML is absent. Both YAML loaders can read it."""
    path = path or HomePaths().config_file
    yaml = None
    if path.suffix.lower() != ".json":
        with suppress(ImportError):
            yaml = import_module("yaml")
    if yaml:
        text = yaml.safe_dump(dict(config), sort_keys=False, allow_unicode=True)
    else:
        text = json.dumps(dict(config), indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    try:
        atomic_write_text(path, text)
    except OSError as exc:
        raise ConfigError(f"Cannot write {path}: {exc}", code="CONFIG_WRITE_ERROR") from exc
    return path


def _parts(key: str) -> list[str]:
    parts = key.split(".")
    if not all(parts):
        raise ConfigError(f"Invalid config key: {key!r}")
    return parts


def get_config_value(config: Mapping[str, Any], key: str, default: Any = None) -> Any:
    value: Any = config
    for name in _parts(key):
        if not isinstance(value, Mapping) or name not in value:
            return default
        value = value[name]
    return value


def _dotted_keys(section: Mapping[str, Any], prefix: str = "") -> Iterator[str]:
    for name, value in section.items():
        key = prefix + name
        yield key
        if isinstance(value, Mapping):
            yield from _dotted_keys(value, key + ".")


def unknown_config_key_warning(key: str) -> str | None:
    """Suggest corrections without restricting aliases, engine options or language codes."""
    parts = _parts(key)
    if parts[0] == "model_aliases":
        return None
    if len(parts) >= 2 and parts[0] == "diarization":
        return None
    if len(parts) >= 3 and parts[0] == "engines" and parts[1] in DEFAULT_CONFIG["engines"]:
        return None
    if parts[:2] == ["routing", "by_language"] and (
        len(parts) == 3 or (len(parts) == 4 and parts[3] in ("engine", "model"))
    ):
        return None
    known = [*_dotted_keys(DEFAULT_CONFIG), "model_aliases"]
    if key in known:
        return None
    matches = get_close_matches(key, known, n=1, cutoff=0.6)
    if matches:
        return f"Unknown config key {key!r} (did you mean {matches[0]!r}?)"
    return f"Unknown config key {key!r}. Run 'asr-kit config show' to list supported keys."


def set_config_value(config: dict[str, Any], key: str, value: Any) -> None:
    """Set a dotted key in memory without replacing a scalar parent."""
    *parents, leaf = _parts(key)
    for name in parents:
        child = config.setdefault(name, {})
        if not isinstance(child, dict):
            raise ConfigError(f"Cannot set {key!r} under a non-mapping value.")
        config = child
    config[leaf] = value


def reset_user_config(key: str | None = None, *, path: Path | None = None) -> None:
    """Remove one saved override (pruning empty parents), or the whole user file."""
    path = path or HomePaths().config_file
    if key is None:
        try:
            path.unlink(missing_ok=True)
        except OSError as exc:
            raise ConfigError(f"Cannot reset {path}: {exc}", code="CONFIG_WRITE_ERROR") from exc
        return
    config = load_user_config(path)
    *parents, leaf = _parts(key)
    node = config
    trail = []
    for name in parents:
        child = node.get(name)
        if not isinstance(child, dict):
            return
        trail.append((node, name))
        node = child
    if leaf not in node:
        return
    del node[leaf]
    for parent, name in reversed(trail):
        if parent[name]:
            break
        del parent[name]
    save_user_config(config, path)


def _merge(config: dict[str, Any], layer: Mapping[str, Any]) -> None:
    for key, value in layer.items():
        if isinstance(value, Mapping) and isinstance(config.get(key), dict):
            _merge(config[key], value)
        else:
            config[key] = deepcopy(value)


def _without_none(overrides: Mapping[str, Any]) -> dict[str, Any]:
    """An unset CLI argument inherits the lower layer, even in nested options."""
    return {
        key: _without_none(value) if isinstance(value, Mapping) else value
        for key, value in overrides.items()
        if value is not None
    }


def _env_bool(name: str, raw: str) -> bool:
    if raw.lower() in {"1", "yes", "true", "on"}:
        return True
    if raw.lower() in {"0", "no", "false", "off"}:
        return False
    raise ConfigError(f"Expected a boolean for {name}.")


def _env_value(name: str, raw: str, default: Any) -> Any:
    if isinstance(default, bool):
        return _env_bool(name, raw)
    try:
        if isinstance(default, int) or (name == "ASR_KIT_BATCH_SIZE" and raw != "auto"):
            return int(raw)
        if isinstance(default, float):
            return float(raw)
        if isinstance(default, list):
            value = json.loads(raw) if raw.startswith("[") else raw.split(",")
            if not all(isinstance(item, str) and item.strip() for item in value):
                raise ValueError("Expected a list of nonempty names")
            return [item.strip() for item in value]
    except ValueError as exc:
        raise ConfigError(f"Invalid value for {name}.") from exc
    return raw


def _apply_env(config: dict[str, Any], defaults: Mapping[str, Any], prefix: str = "") -> None:
    """Map known keys to ASR_KIT_DEVICE, ASR_KIT_RETRY__MAX_ATTEMPTS, etc."""
    for key, default in defaults.items():
        dotted = prefix + key
        if isinstance(default, dict):
            _apply_env(config, default, dotted + ".")
            continue
        name = "ASR_KIT_" + dotted.upper().replace("-", "_").replace(".", "__")
        # Accept the shorter ASR_KIT_UPDATE_ENABLED form, too.
        raw = os.environ.get(name, os.environ.get(name.replace("__", "_")))
        if raw and raw.strip():
            set_config_value(config, dotted, _env_value(name, raw.strip(), default))


def load_config(
    config_file: Path | None = None, *, cli_overrides: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """Merge defaults, user file, explicit file, environment and CLI in that order."""
    config = deepcopy(DEFAULT_CONFIG)
    _merge(config, load_user_config())
    if config_file is not None:
        _merge(config, load_structured_file(config_file))
    _apply_env(config, DEFAULT_CONFIG)
    no_update = os.environ.get("ASR_KIT_NO_UPDATE_CHECK")
    if no_update is not None and _env_bool("ASR_KIT_NO_UPDATE_CHECK", no_update.strip()):
        set_config_value(config, "update.enabled", False)
    if cli_overrides:
        _merge(config, _without_none(cli_overrides))
    return config
