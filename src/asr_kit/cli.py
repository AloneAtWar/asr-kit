"""CLI dispatch and a single stdout boundary for human and agent responses."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

from ._arguments import build_parser
from .backends import (
    RECIPES,
    install_backend,
    list_backends,
    repair_backend,
    resolve_backend_runtime,
    uninstall_backend,
)
from .config import (
    HomePaths,
    load_config,
    load_user_config,
    reset_user_config,
    save_user_config,
    set_config_value,
)
from .doctor import run_doctor
from .engines import TranscribeOptions
from .errors import ASRKitError, ConfigError
from .formatters import parse_formats, write_outputs
from .gpu import probe_hardware
from .logging_utils import StderrLogger, emit_json_envelope, ensure_utf8_stdio, scrub
from .models_catalog import get_model_info, list_models, pull_model, remove_model
from .router import transcribe_media
from .updater import check_for_update, envelope_update_notice, perform_update


@dataclass
class _Result:
    data: Any
    summary: str | None = None
    warnings: list[str] = field(default_factory=list)
    next_action: str | None = None
    notice: dict[str, Any] | None = None


def _coerce(raw: str) -> Any:
    if raw.lower() in ("true", "false"):
        return raw.lower() == "true"
    try:
        value = json.loads(raw)
    except ValueError:
        return raw
    if isinstance(value, float) and not math.isfinite(value):
        return raw
    return value


def _config(args: argparse.Namespace, path: Path) -> _Result:
    if args.action == "path":
        return _Result({"path": str(path)}, str(path))
    if args.action == "reset":
        reset_user_config(args.key, path=path)
    else:
        user = load_user_config(path)
        set_config_value(user, args.key, _coerce(args.value))
        save_user_config(user, path)
    return _Result({"path": str(path), "key": args.key}, f"Updated {path}")


def _transcribe(
    args: argparse.Namespace, config: dict[str, Any], paths: HomePaths, logger: StderrLogger
) -> _Result:
    values = {option.name: getattr(args, option.name, None) for option in fields(TranscribeOptions)}
    for key, value in values.items():
        if value is None:
            values[key] = config.get(key)
    opts = TranscribeOptions(**{key: value for key, value in values.items() if value is not None})
    formats = parse_formats(args.formats or config["formats"])
    media = args.file.expanduser().resolve()
    directory = (args.out_dir or media.parent).expanduser().resolve()
    stem = args.output_stem if args.output_stem is not None else media.stem
    if not stem or Path(stem).name != stem or stem in (".", ".."):
        raise ConfigError("Output stem must be a filename without directories.")
    targets = {(directory / f"{stem}.{fmt}").resolve() for fmt in formats}
    if media in targets:
        raise ConfigError("Output would overwrite the media file.")
    if opts.progress_file:
        opts.progress_file = Path(opts.progress_file).expanduser().resolve()
        if opts.progress_file in targets or opts.progress_file == media:
            raise ConfigError("Use a separate file for progress.")
    result = transcribe_media(
        media, config, engine=args.engine, options=opts, paths=paths, logger=logger
    )
    doc = result.doc
    outputs = write_outputs(
        doc, directory, stem, formats, include_speaker=not args.no_speaker_prefix
    )
    data = {
        "engine": result.engine,
        "model": result.model,
        "repo_id": result.repo_id,
        "routing_reason": result.routing_reason,
        "attempts": result.attempts,
        "outputs": {key: str(path) for key, path in outputs.items()},
        "schema_version": doc.schema_version,
        "language": doc.language,
        "detected_language": doc.detected_language,
        "segment_count": len(doc.segments),
        "audio_duration_sec": doc.audio_duration_sec,
        "transcript_duration_sec": doc.transcript_duration_sec,
        "coverage_ratio": doc.coverage_ratio,
        "runtime_meta": doc.runtime_meta,
        "diarization": doc.diarization.to_dict(),
    }
    summary = f"{result.engine} ({result.model}) · {doc.language} · {len(doc.segments)} segments"
    summary += "".join(f"\n{path}" for path in outputs.values())
    notice = None
    if args.json or sys.stderr.isatty():
        notice = envelope_update_notice(config, paths=paths)
    return _Result(data, summary, result.warnings, notice=notice)


def _setup(
    args: argparse.Namespace, paths: HomePaths, mirror: str, logger: StderrLogger
) -> _Result:
    names = list(dict.fromkeys(name.strip() for name in args.backends.split(",")))
    if not all(name in RECIPES for name in names):
        raise ConfigError(f"Choose local backends from {', '.join(RECIPES)}.")
    hardware = probe_hardware()
    accelerator = args.accelerator
    if not accelerator or accelerator == "auto":
        accelerator = "cuda" if hardware["nvidia"]["available"] else "cpu"
    missing = [name for name in names if resolve_backend_runtime(name, paths=paths) is None]
    data = {
        "backends": names,
        "accelerator": accelerator,
        "missing": missing,
        "executed": False,
        "mirror": mirror,
        "hardware": hardware,
    }
    if not missing:
        return _Result(data, "All selected backends are available.")
    description = f"Install {', '.join(missing)} for {accelerator}"
    execute = args.yes
    if not execute and not args.json and sys.stdin.isatty() and sys.stdout.isatty():
        execute = input(f"{description}? [y/N] ").strip().lower() in ("y", "yes")
    if not execute:
        return _Result(data, description, next_action="Repeat this setup command with --yes.")
    data["installed"] = [
        install_backend(name, paths=paths, mirror=mirror, accelerator=accelerator, logger=logger)
        for name in missing
    ]
    data["executed"] = True
    return _Result(data, f"Installed {', '.join(missing)} for {accelerator}.")


def _dispatch(args: argparse.Namespace, logger: StderrLogger) -> _Result:
    paths = HomePaths()
    if args.command == "config" and args.action != "show":
        return _config(args, args.config or paths.config_file)
    config = load_config(args.config)
    if args.no_update_check:
        config["update"]["enabled"] = False
    mirror = getattr(args, "mirror", None) or config["mirror"]
    if args.command == "config":
        return _Result(config)
    if args.command == "transcribe":
        return _transcribe(args, config, paths, logger)
    if args.command == "setup":
        return _setup(args, paths, mirror, logger)
    if args.command == "doctor":
        report = run_doctor(config, paths=paths, check_network=not args.no_network)
        return _Result(report, notice=report["update_available"])
    if args.command == "backend":
        if args.action == "list":
            return _Result(list_backends(paths=paths, config=config))
        if args.action == "uninstall":
            return _Result(uninstall_backend(args.name, paths=paths))
        kwargs = dict(paths=paths, mirror=mirror, python_version=args.python_version, logger=logger)
        if args.action == "repair":
            return _Result(repair_backend(args.name, accelerator=args.accelerator, **kwargs))
        return _Result(install_backend(args.name, accelerator=args.accelerator or "auto", **kwargs))
    if args.command == "models":
        if args.action == "list":
            return _Result(
                list_models(paths=paths, installed_only=args.installed, engine=args.engine)
            )
        if args.action == "pull":
            return _Result(
                pull_model(args.model, paths=paths, config=config, mirror=mirror, logger=logger)
            )
        model_fn = remove_model if args.action == "rm" else get_model_info
        return _Result(model_fn(args.model, paths=paths, config=config))
    allow_network = not args.no_update_check
    if args.check:
        return _Result(
            check_for_update(config, paths=paths, force=args.force, allow_network=allow_network)
        )
    plan = perform_update(config, paths=paths, yes=args.yes, allow_network=allow_network)
    if plan.get("returncode"):
        raise ConfigError("Upgrade command failed.", code="UPDATE_FAILED", details=plan)
    return _Result(plan)


def _output(result: _Result, command: str, machine: bool, logger: StderrLogger) -> None:
    if machine:
        emit_json_envelope(
            True,
            command,
            data=result.data,
            warnings=[*result.warnings],
            next_action=result.next_action,
            update_available=result.notice,
        )
        return
    print(scrub(result.summary or json.dumps(result.data, ensure_ascii=False, indent=2)))
    if result.next_action:
        print(result.next_action)
    for warning in result.warnings:
        logger.warning(warning)
    if result.notice and sys.stderr.isatty():
        logger.info(
            f"asr-kit {result.notice['latest']} is available. Run {result.notice['upgrade_cmd']}."
        )


def main(argv: Sequence[str] | None = None) -> int:
    ensure_utf8_stdio()
    tokens = list(sys.argv[1:] if argv is None else argv)
    machine = "--json" in tokens
    command = "asr-kit"
    logger = StderrLogger()
    try:
        parser = build_parser()
        if not tokens:
            parser.print_help()
            return 0
        args = parser.parse_args(
            tokens, namespace=argparse.Namespace(json=False, no_update_check=False, config=None)
        )
        command = args.command
        if hasattr(args, "action"):
            command += " " + args.action
        _output(_dispatch(args, logger), command, args.json, logger)
        return 0
    except ASRKitError as exc:
        error = exc
        code = 2
    except Exception as exc:
        error = ASRKitError(scrub(str(exc)), code="UNEXPECTED_ERROR")
        code = 1
    if machine:
        emit_json_envelope(False, command, error=error, next_action=error.suggested_action)
    else:
        logger.error(str(error), code=error.code)
        if error.suggested_action:
            logger.info(error.suggested_action)
    return code
