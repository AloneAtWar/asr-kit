"""Validation and local readiness for routing edits and setup."""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .config import HomePaths, load_user_config, save_user_config, set_config_value
from .engines import ASR_REGISTRY
from .errors import ConfigError
from .models_catalog import ModelSpec, all_model_sources, resolve_cached_source, resolve_model_spec
from .router import _default_model, normalize_language


def route_language(raw: str) -> str:
    if raw.strip().lower() == "default":
        return "default"
    lang = normalize_language(raw)
    if not lang or not re.fullmatch(r"[a-zA-Z]{2,3}(?:[-_][a-zA-Z0-9]{1,8})*", raw.strip()):
        raise ConfigError(
            "Use a language code such as zh, en-US or default.", code="INVALID_LANGUAGE"
        )
    return lang


def model_rule(model: str, config: Mapping[str, Any], engine: str | None = None) -> dict[str, str]:
    model = model.strip()
    if not model:
        raise ConfigError("Choose a non-empty model name.", code="INVALID_MODEL")
    if engine == "cloud-asr":
        return {"engine": engine, "model": model}
    spec = resolve_model_spec(model, engine=engine, config=config)
    if spec.engine not in ASR_REGISTRY.names():
        raise ConfigError(
            f"Model {spec.alias} belongs to {spec.engine}, not an ASR engine.",
            code="MODEL_ENGINE_MISMATCH",
        )
    return {"engine": spec.engine, "model": spec.alias}


def fallback_chain(csv: str) -> list[str]:
    names = list(dict.fromkeys(name.strip() for name in csv.split(",")))
    if "" in names:
        raise ConfigError("Enter a comma-separated list of engines.", code="INVALID_FALLBACK_CHAIN")
    for name in names:
        ASR_REGISTRY.get_factory(name)
    return names


def fallback_warnings(rules: Mapping[str, Any], chain: list[str]) -> list[str]:
    """A fallback restriction alone cannot exclude a primary cloud route."""
    if "cloud-asr" in chain:
        return []
    cloud = [lang for lang, rule in rules.items() if rule.get("engine") == "cloud-asr"]
    if not cloud:
        return []
    return ["Explicit cloud routes remain active for " + ", ".join(cloud) + "."]


def save_settings(path: Path, changes: Mapping[str, Any]) -> None:
    """Write only selected overrides, never the entire merged configuration."""
    user = load_user_config(path)
    for key, value in changes.items():
        set_config_value(user, key, value)
    save_user_config(user, path)


def cached_model(spec: ModelSpec, paths: HomePaths) -> bool:
    resolved = resolve_cached_source(spec, paths)
    return resolved is not None and resolved[2]


def model_routes(config: Mapping[str, Any]) -> dict[tuple[str, str], list[str]]:
    """Match aliases to catalog rows by repository, without scanning caches."""
    tags: dict[tuple[str, str], list[str]] = {}
    for lang, rule in config["routing"]["by_language"].items():
        if not isinstance(rule, Mapping) or not isinstance(rule.get("engine"), str):
            continue
        engine = rule["engine"]
        if engine == "cloud-asr":
            continue
        try:
            spec = resolve_model_spec(
                _default_model(engine, config, lang), engine=engine, config=config
            )
        except ConfigError:
            # A broken route should not prevent browsing replacement models.
            continue
        for source in all_model_sources(spec):
            tags.setdefault((source.source, source.repo_id), []).append(lang)
    return tags


def route_report(config: Mapping[str, Any], paths: HomePaths) -> dict[str, Any]:
    routing = config["routing"]
    # None distinguishes an invalid backend from a valid but missing one.
    backends: dict[str, bool | None] = {}
    rows = []
    for lang, rule in routing["by_language"].items():
        engine = str(rule.get("engine", ""))
        model = _default_model(engine, config, lang)
        if engine not in backends:
            try:
                backends[engine] = ASR_REGISTRY.create(engine, config, paths=paths).is_available()
            except ConfigError:
                backends[engine] = None
        row: dict[str, Any] = {
            "language": lang,
            "engine": engine,
            "model": model,
            "backend_installed": bool(backends[engine]),
            "model_cached": False,
        }
        if backends[engine] is None:
            row.update(valid=False, invalid_field="engine")
        elif engine == "cloud-asr":
            row["model_cached"] = None
        else:
            try:
                spec = resolve_model_spec(model, engine=engine, config=config)
                row["model_cached"] = cached_model(spec, paths)
            except ConfigError:
                row.update(valid=False, invalid_field="model")
        rows.append(row)
    return {**routing, "routes": rows}
