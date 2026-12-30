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

from . import display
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
    unknown_config_key_warning,
)
from .doctor import run_doctor
from .engines import TranscribeOptions
from .errors import ASRKitError, ConfigError
from .formatters import parse_formats, write_outputs
from .gpu import probe_hardware
from .logging_utils import StderrLogger, emit_json_envelope, ensure_utf8_stdio, scrub, scrub_fields
from .models_catalog import (
    all_model_sources,
    get_model_info,
    list_models,
    pull_model,
    remove_model,
    resolve_local_spec,
)
from .router import transcribe_media
from .routing_config import (
    fallback_chain,
    fallback_warnings,
    model_routes,
    model_rule,
    route_language,
    route_report,
    save_settings,
)
from .setup_wizard import plan_setup
from .shell import should_stream_progress
from .updater import (
    apply_update_plan,
    can_apply_update,
    check_for_update,
    detect_install_method,
    envelope_update_notice,
    perform_update,
)


@dataclass
class _Result:
    data: Any
    summary: str | None = None
    warnings: list[str] = field(default_factory=list)
    next_action: str | None = None
    notice: dict[str, Any] | None = None


class _ProgressLogger(StderrLogger):
    """Defer warnings to the final result when progress output is disabled."""

    def __init__(self, stream: bool) -> None:
        self.stream = stream
        self.warnings: list[str] = []

    def emit(self, level: str, message: str, **fields: Any) -> None:
        if self.stream:
            super().emit(level, message, **fields)
        elif level == "warning":
            self.warnings.append(scrub(message))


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
    warnings = []
    if args.action == "reset":
        reset_user_config(args.key, path=path)
    else:
        user = load_user_config(path)
        set_config_value(user, args.key, _coerce(args.value))
        save_user_config(user, path)
        if warning := unknown_config_key_warning(args.key):
            warnings.append(warning)
    return _Result({"path": str(path), "key": args.key}, f"Updated {path}", warnings)


def _finite_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _transcribe(
    args: argparse.Namespace, config: dict[str, Any], paths: HomePaths, logger: _ProgressLogger
) -> _Result:
    values = {option.name: getattr(args, option.name, None) for option in fields(TranscribeOptions)}
    for key, value in values.items():
        if value is None:
            values[key] = config.get(key)
    values["stream"] = logger.stream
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
    if doc.diarization.enabled:
        summary += f" · {len(doc.diarization.speakers)} speakers"
    if device := doc.runtime_meta.get("actual_device"):
        summary += f" · {device}"
    elapsed = doc.runtime_meta.get("elapsed_sec")
    rtf = doc.runtime_meta.get("rtf")
    if _finite_number(elapsed):
        summary += f" · {elapsed:.1f}s"
        if _finite_number(rtf):
            summary += f" (RTF {rtf:.3f})"
    summary += "".join(f"\n{path}" for path in outputs.values())
    notice = None
    if args.json or sys.stderr.isatty():
        notice = envelope_update_notice(config, paths=paths)
    return _Result(data, summary, result.warnings, notice=notice)


def _route(args: argparse.Namespace, config: dict[str, Any], paths: HomePaths) -> _Result:
    path = args.config or paths.config_file
    if args.action == "show":
        return _Result(route_report(config, paths))
    if args.action == "reset":
        reset_user_config("routing", path=path)
        return _Result({"path": str(path)}, f"Reset routing overrides in {path}.")
    if args.action == "fallback":
        chain = fallback_chain(args.engines)
        warnings = fallback_warnings(config["routing"]["by_language"], chain)
        save_settings(path, {"routing.fallback_chain": chain})
        return _Result(
            {"fallback_chain": chain, "path": str(path)},
            f"Fallback chain  {' → '.join(chain)}",
            warnings,
        )
    lang = route_language(args.lang)
    key = f"routing.by_language.{lang}"
    data = {"language": lang, "path": str(path)}
    if args.action == "rm":
        if lang == "default":
            raise ConfigError(
                "The default route is required.",
                code="DEFAULT_ROUTE_REQUIRED",
                suggested_action="Run asr-kit route set default <model> or asr-kit route reset.",
            )
        reset_user_config(key, path=path)
        return _Result(data, f"Cleared the {lang} override in {path}.")
    rule = model_rule(args.model, config, args.engine)
    save_settings(path, {key: rule})
    return _Result({**data, **rule}, f"{lang} → {rule['engine']} / {rule['model']}")


def _setup(
    args: argparse.Namespace, config: dict[str, Any], paths: HomePaths, logger: _ProgressLogger
) -> _Result:
    installed = {name for name in RECIPES if resolve_backend_runtime(name, paths=paths) is not None}
    plan = plan_setup(args, config, paths, probe_hardware(), installed)
    data = plan.data
    routing = data["routing"]
    warnings = fallback_warnings(routing["by_language"], routing["fallback_chain"])
    if data["pull_models"]:
        for language in ("zh", "default"):
            rule = routing["by_language"][language]
            engine = rule["engine"]
            if engine in RECIPES and engine not in installed and engine not in data["missing"]:
                warnings.append(
                    f"Skipping the {language} download. Install {engine} to use that route."
                )
    result = _Result(data, warnings=warnings)
    if not plan.execute:
        result.next_action = "Repeat this setup command with --yes."
        return result
    if data["missing"]:
        data["installed"] = [
            install_backend(
                name,
                paths=paths,
                mirror=plan.package_mirror,
                accelerator=data["accelerator"],
                logger=logger,
                stream=logger.stream,
            )
            for name in data["missing"]
        ]
    if plan.downloads:
        data["pulled"] = [
            pull_model(
                spec.alias,
                paths=paths,
                mirror=data.get("model_mirror", data["mirror"]),
                config=config,
                engine=spec.engine,
                logger=logger,
                stream=logger.stream,
            )
            for spec in plan.downloads
        ]
    if plan.changes:
        save_settings(args.config or paths.config_file, plan.changes)
    data["executed"] = bool(data["missing"] or plan.changes or plan.downloads)
    return result


def _confirm_update() -> bool:
    try:
        while True:
            answer = input("Upgrade now? [Y/n] ").strip().lower()
            if answer in ("", "y", "yes"):
                return True
            if answer in ("n", "no"):
                return False
            print("Please enter y or n.")
    except (KeyboardInterrupt, EOFError) as exc:
        raise ConfigError("Update cancelled.", code="UPDATE_CANCELLED") from exc


def _update(
    args: argparse.Namespace, config: dict[str, Any], paths: HomePaths, *, stream: bool
) -> _Result:
    allow_network = not args.no_update_check
    if args.check:
        return _Result(
            check_for_update(config, paths=paths, force=args.force, allow_network=allow_network)
        )
    plan = perform_update(
        config, paths=paths, yes=args.yes, allow_network=allow_network, stream=stream
    )
    summary = None
    if not args.yes and can_apply_update(plan):
        action = "Run asr-kit update --yes to apply this upgrade."
        if args.json or not (sys.stdin.isatty() and sys.stdout.isatty()):
            return _Result(plan, next_action=action)
        print(scrub(display.update(plan)))
        if not _confirm_update():
            return _Result(plan, "Upgrade skipped.", next_action=action)
        plan = apply_update_plan(plan, stream=stream)
        summary = "Upgrade completed."
    if plan.get("returncode"):
        raise ConfigError("Upgrade command failed.", code="UPDATE_FAILED", details=plan)
    return _Result(plan, summary)


def _remove_model(name: str, config: dict[str, Any], paths: HomePaths) -> _Result:
    # Only the on-disk cache distinguishes the hub of a bare, uncatalogued repo ID.
    spec = resolve_local_spec(name, paths, config)
    receipt = remove_model(spec, paths=paths, config=config)
    result = _Result(receipt)
    if receipt["removed"]:
        tags = model_routes(config)
        languages = dict.fromkeys(
            lang
            for source in all_model_sources(spec)
            for lang in tags.get((source.source, source.repo_id), ())
        )
        if languages:
            result.warnings.append(
                f"{receipt['alias']} is still used by active route(s): {', '.join(languages)}. "
                "It will re-download on next use, or change it with "
                "'asr-kit route set <lang> <model>'."
            )
    return result


def _dispatch(args: argparse.Namespace, logger: _ProgressLogger) -> _Result:
    paths = HomePaths()
    if args.command == "config" and args.action != "show":
        return _config(args, args.config or paths.config_file)
    if args.command == "models" and args.action == "path":
        return _Result(
            {
                "models_dir": str(paths.models_dir),
                "huggingface_dir": str(paths.models_dir / "huggingface"),
                "modelscope_dir": str(paths.models_dir / "modelscope"),
                "home_dir": str(paths.root),
            },
            str(paths.models_dir),
        )
    editing = args.command == "setup" or (args.command == "route" and args.action != "show")
    new_file = editing and args.config is not None and not args.config.exists()
    config = load_config(None if new_file else args.config)
    if args.no_update_check:
        config["update"]["enabled"] = False
    mirror = getattr(args, "mirror", None) or config["mirror"]
    if args.command == "config":
        return _Result(config)
    if args.command == "transcribe":
        return _transcribe(args, config, paths, logger)
    if args.command == "setup":
        try:
            return _setup(args, config, paths, logger)
        except (KeyboardInterrupt, EOFError) as exc:
            raise ConfigError(
                "Setup cancelled. No changes made to configuration.", code="SETUP_CANCELLED"
            ) from exc
    if args.command == "route":
        return _route(args, config, paths)
    if args.command == "doctor":
        report = run_doctor(config, paths=paths, check_network=not args.no_network)
        return _Result(report, notice=report["update_available"])
    if args.command == "backend":
        if args.action == "list":
            return _Result(list_backends(paths=paths, config=config))
        if args.action == "uninstall":
            return _Result(uninstall_backend(args.name, paths=paths))
        kwargs = dict(
            paths=paths,
            mirror=args.mirror or (mirror if mirror in ("tuna", "aliyun") else "default"),
            python_version=args.python_version,
            logger=logger,
            stream=logger.stream,
        )
        if args.action == "repair":
            return _Result(repair_backend(args.name, accelerator=args.accelerator, **kwargs))
        return _Result(install_backend(args.name, accelerator=args.accelerator or "auto", **kwargs))
    if args.command == "models":
        if args.action == "list":
            rows = list_models(paths=paths, installed_only=args.installed, engine=args.engine)
            if args.available:
                rows = [row for row in rows if not row["installed"]]
            summary = (
                None
                if args.json
                else display.models(
                    rows,
                    config,
                    installed=args.installed,
                    available=args.available,
                    models_dir=paths.models_dir,
                )
            )
            return _Result(rows, summary)
        if args.action == "pull":
            report = pull_model(
                args.model,
                paths=paths,
                config=config,
                mirror=mirror,
                logger=None if args.json else logger,
                stream=logger.stream,
            )
            # Preserve the concise JSON warnings derived from individual attempts.
            warnings = (
                [
                    f"{attempt['source']} failed: {attempt['reason']}"
                    for attempt in report["attempts"]
                    if attempt["status"] == "failed"
                ]
                if args.json
                else []
            )
            return _Result(report, warnings=warnings)
        if args.action == "rm":
            return _remove_model(args.model, config, paths)
        info = get_model_info(args.model, paths=paths, config=config)
        return _Result(
            info,
            None if args.json else display.model_info(info, config, models_dir=paths.models_dir),
        )
    return _update(args, config, paths, stream=logger.stream)


def _human(command: str, data: Any) -> str:
    if command == "models pull":
        return display.download(data)
    if command == "models rm":
        return display.model_removed(data)
    if command == "backend list":
        return display.backends(data)
    if command in ("backend install", "backend repair"):
        return display.backend_installed(data, repaired=command == "backend repair")
    if command == "backend uninstall":
        return display.backend_uninstalled(data)
    if command == "route show":
        return display.routes(data)
    if command == "doctor":
        return display.doctor(data)
    if command == "setup":
        return display.setup(data)
    if command == "update":
        return display.update(data if "method" in data else {**data, **detect_install_method()})
    return display.settings(scrub_fields(data))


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
    print(scrub(result.summary or _human(command, result.data)))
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
        progress = _ProgressLogger(should_stream_progress(args.json))
        result = _dispatch(args, progress)
        result.warnings = [*progress.warnings, *result.warnings]
        _output(result, command, args.json, logger)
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
        logger.error(display.error_details(error))
    return code
