"""Collect and validate a setup plan before any install, download or config write."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

from . import display
from .backends import ASR_RECIPES, RECIPES
from .config import MODEL_MIRRORS, HomePaths, set_config_value, validate_mirror, validate_mirror_url
from .errors import ConfigError
from .logging_utils import scrub
from .models_catalog import ModelSpec, resolve_model_spec
from .router import _default_model
from .routing_config import cached_model, model_rule


@dataclass
class SetupPlan:
    data: dict[str, Any]
    changes: dict[str, Any]
    downloads: list[ModelSpec]
    package_mirror: str
    execute: bool


def _choices(prompt: str, options: list[str], default: str, *, hint: str | None = None) -> str:
    while True:
        answer = input(f"{prompt} [{hint or default}] ").strip().lower() or default
        if answer in options:
            return answer
        print(f"Choose one of {', '.join(options)}.")


def _backend_selection(
    hardware: Mapping[str, Any], installed: set[str], missing: list[str], accelerator: str
) -> tuple[list[str], str]:
    print("Step 1/4 — Backends & Accelerator")
    print(scrub(display.hardware(hardware)))
    for backend in RECIPES:
        print(f"  {backend}  {'installed' if backend in installed else 'missing'}")
    if not missing:
        print("All selected backends are installed.")
        return [], accelerator
    print("Missing selections  " + ", ".join(missing))
    while True:
        raw = input("Install all, none or comma-separated backend names [all] ").strip().lower()
        if raw in ("none", "skip", "no", "n"):
            return [], accelerator
        if raw in ("", "all", "yes", "y"):
            selected = missing
            break
        selected = list(dict.fromkeys(name.strip() for name in raw.split(",")))
        if all(name in missing for name in selected):
            break
        print("Choose from " + ", ".join(missing) + " or enter none.")
    return selected, _choices("Accelerator (cuda/cpu)", ["cuda", "cpu"], accelerator)


def _mirror(current: str) -> str:
    print("\nStep 2/4 — Model Download Mirror")
    print("  1) default           Auto-failover (ModelScope → Hugging Face → hf-mirror)")
    print("  2) hf-mirror         Prefer hf-mirror.com (fast in China)")
    print("  3) custom URL        Private HTTP/HTTPS Hugging Face mirror")
    print("  4) huggingface (hf)  Prefer huggingface.co directly")
    print("  5) modelscope        Prefer ModelScope first")
    print(f"  Enter keeps {scrub(current)}.")
    choices = {"1": "default", "2": "hf-mirror", "4": "huggingface", "5": "modelscope"}
    choice = _choices("Preferred source", [*choices, "3", "keep", *MODEL_MIRRORS], "keep")
    if choice == "3":
        return validate_mirror_url(input("Mirror URL (HTTP or HTTPS) ").strip())
    return current if choice == "keep" else choices.get(choice, choice)


def _select_model(
    language: str, config: Mapping[str, Any], ready: set[str]
) -> dict[str, str] | None:
    current = config["routing"]["by_language"][language]
    print("Chinese (zh)" if language == "zh" else "Other languages (default)")
    if language == "zh" and "funasr" in ready:
        models = ["paraformer-zh", "sensevoice-small"]
        print("  1) paraformer-zh  Recommended for punctuation and timestamps (~900 MB)")
        print("  2) sensevoice-small  Fast multilingual recognition (~900 MB)")
    elif "faster-whisper" in ready:
        models = ["large-v3-turbo-ct2", "large-v3", "medium", "small"]
        print("  1) large-v3-turbo-ct2 (recommended, ~1.6 GB)   2) large-v3 (~3 GB)")
        print("  3) medium (~1.5 GB)               4) small (~500 MB)")
    elif "funasr" in ready:
        models = ["sensevoice-small"]
        print("  1) sensevoice-small  Multilingual recognition (~900 MB)")
    else:
        print("  No local backend selected. Keeping current model.")
        return None
    keep = str(len(models) + 1)
    name = current.get("model", "auto")
    print(scrub(f"  {keep}) Keep current ({current['engine']} / {name})"))
    default = keep if current["engine"] in ready or current["engine"] == "cloud-asr" else "1"
    if name in models and current["engine"] in ready:
        default = str(models.index(name) + 1)
    choice = _choices("Model", [str(i) for i in range(1, len(models) + 2)], default)
    return None if choice == keep else model_rule(models[int(choice) - 1], config)


def _fallback(chain: list[str]) -> list[str]:
    print("  1) Allow cloud-asr fallback when a key is present   2) Local fallback only")
    choice = _choices("Fallback privacy", ["1", "2"], "1" if "cloud-asr" in chain else "2")
    if choice == "2":
        return _local_chain(chain)
    return chain if "cloud-asr" in chain else [*chain, "cloud-asr"]


def _local_chain(chain: list[str]) -> list[str]:
    return [name for name in chain if name in ASR_RECIPES] or list(ASR_RECIPES)


def _pending(config: Mapping[str, Any], ready: set[str], paths: HomePaths) -> list[ModelSpec]:
    pending: dict[tuple[str, str], ModelSpec] = {}
    for lang in ("zh", "default"):
        engine = config["routing"]["by_language"][lang]["engine"]
        if engine not in ready:
            continue
        spec = resolve_model_spec(
            _default_model(engine, config, lang), engine=engine, config=config
        )
        if not cached_model(spec, paths):
            pending[spec.source, spec.repo_id] = spec
    return list(pending.values())


def plan_setup(
    args: argparse.Namespace,
    config: dict[str, Any],
    paths: HomePaths,
    hardware: dict[str, Any],
    installed: set[str],
) -> SetupPlan:
    names = list(dict.fromkeys(name.strip() for name in args.backends.split(",")))
    if not all(name in RECIPES for name in names):
        raise ConfigError(f"Choose local backends from {', '.join(RECIPES)}.")
    interactive = not args.yes and not args.json and sys.stdin.isatty() and sys.stdout.isatty()
    missing = [name for name in names if name not in installed]
    accelerator = args.accelerator
    if not accelerator or accelerator == "auto":
        accelerator = "cuda" if hardware["nvidia"]["available"] else "cpu"
    if interactive:
        missing, accelerator = _backend_selection(hardware, installed, missing, accelerator)
        names = [name for name in names if name in installed or name in missing]
    ready = installed.union(missing)
    changes: dict[str, Any] = {}
    # A custom Hugging Face endpoint must never become a Python package index.
    requested = args.mirror if args.mirror is not None else config["mirror"]
    package_mirror = requested if requested in ("tuna", "aliyun") else "default"
    mirror = requested if package_mirror == "default" else config["mirror"]
    if mirror in ("tuna", "aliyun"):
        mirror = "default"
    if interactive:
        mirror = _mirror(mirror)
    validate_mirror(mirror)
    if interactive or (args.mirror is not None and package_mirror == "default"):
        changes["mirror"] = mirror

    if interactive:
        print("\nStep 3/4 — Language & Model Routing Policy")
    for language, model in (("zh", args.zh_model), ("default", args.default_model)):
        rule = None
        if model is not None:
            rule = model_rule(model, config)
            if interactive:
                print(scrub(f"  {language} → {rule['engine']} / {rule['model']}"))
        elif interactive:
            rule = _select_model(language, config, ready)
        if rule:
            changes[f"routing.by_language.{language}"] = rule

    chain = config["routing"]["fallback_chain"]
    if args.local_only:
        changes["routing.fallback_chain"] = _local_chain(chain)
    elif interactive:
        changes["routing.fallback_chain"] = _fallback(chain)

    effective = deepcopy(config)
    for key, value in changes.items():
        set_config_value(effective, key, value)
    pending = _pending(effective, ready, paths)
    pull = args.pull_models
    if interactive:
        print("\nStep 4/4 — Pre-download Selected Default Models")
        if pending:
            print(scrub("Uncached models  " + ", ".join(spec.alias for spec in pending)))
            if not pull:
                pull = _choices(
                    "Download selected default models now?",
                    ["y", "yes", "n", "no"],
                    "n",
                    hint="y/N",
                ) in ("y", "yes")
        else:
            print("No downloads needed for the selected backends.")
    data = {
        "backends": names,
        "accelerator": accelerator,
        "missing": missing,
        "executed": False,
        "mirror": mirror if package_mirror == "default" else package_mirror,
        "hardware": hardware,
        "routing": effective["routing"],
        "models_to_pull": [spec.alias for spec in pending],
        "pull_models": pull,
    }
    if package_mirror != "default":
        # Legacy setup --mirror tuna/aliyun describes only the package installer.
        data["model_mirror"] = mirror
    return SetupPlan(
        data, changes, pending if pull else [], package_mirror, args.yes or interactive
    )
