"""Command-line grammar. Suppressed defaults preserve flags at any parser depth."""

import argparse
from pathlib import Path
from typing import NoReturn

from . import __version__
from .backends import RECIPES
from .engines import ASR_REGISTRY
from .errors import ConfigError


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        raise ConfigError(message, code="CLI_USAGE_ERROR", suggested_action="Run asr-kit --help.")


def _accelerator(parser: argparse.ArgumentParser) -> None:
    choices = parser.add_mutually_exclusive_group()
    for device in ("cuda", "cpu", "auto"):
        choices.add_argument(f"--{device}", dest="accelerator", action="store_const", const=device)
    parser.add_argument("--mirror")


def _transcribe(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("file", type=Path)
    parser.add_argument("--lang", dest="language", help="Language code or auto")
    parser.add_argument("--engine", choices=["auto", *ASR_REGISTRY.names()])
    parser.add_argument("--model", help="Catalog alias, org/repo, or cloud model")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--device-index", type=int)
    parser.add_argument("--compute-type")
    parser.add_argument("--batch-size")
    parser.add_argument("--beam-size", type=int)
    parser.add_argument("--vad", dest="vad_filter", action=argparse.BooleanOptionalAction)
    parser.add_argument("--min-silence-duration-ms", type=int)
    parser.add_argument("--prompt")
    parser.add_argument("--hotwords")
    parser.add_argument("-f", "--format", dest="formats", action="append", help="CSV or repeatable")
    parser.add_argument("-o", "--out-dir", type=Path, help="Defaults to the input directory")
    parser.add_argument("--output-stem")
    parser.add_argument("--progress-file", type=Path)
    parser.add_argument("--lock-timeout", dest="lock_timeout_sec", type=float)
    parser.add_argument("--mirror")
    parser.add_argument("--diarize", action="store_true", help="Requires a diarization plugin")
    parser.add_argument("--diarize-backend")
    for name in ("num", "min", "max"):
        parser.add_argument(f"--{name}-speakers", type=int)
    parser.add_argument("--no-speaker-prefix", action="store_true")


def build_parser() -> argparse.ArgumentParser:
    common = _Parser(add_help=False, argument_default=argparse.SUPPRESS)
    common.add_argument("--config", type=Path, help="Additional configuration file")
    common.add_argument("--json", action="store_true", help="Emit a single JSON envelope")
    common.add_argument("--no-update-check", action="store_true", help="Skip release notices")
    parser = _Parser(prog="asr-kit", description="Local-first ASR toolkit", parents=[common])
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)
    _transcribe(commands.add_parser("transcribe", parents=[common], help="Transcribe a media file"))
    backend = commands.add_parser("backend", parents=[common], help="Manage local environments")
    actions = backend.add_subparsers(dest="action", required=True)
    actions.add_parser("list", parents=[common])
    for name in ("install", "uninstall", "repair"):
        action = actions.add_parser(name, parents=[common])
        action.add_argument("name", choices=list(RECIPES))
        if name != "uninstall":
            _accelerator(action)
            action.add_argument("--python", dest="python_version")

    models = commands.add_parser("models", parents=[common], help="Manage the shared model cache")
    actions = models.add_subparsers(dest="action", required=True)
    listing = actions.add_parser("list", parents=[common])
    cache = listing.add_mutually_exclusive_group()
    cache.add_argument("--installed", action="store_true", help="Show cached models only")
    cache.add_argument("--available", action="store_true", help="Show uncached models only")
    listing.add_argument("--engine", choices=list(RECIPES))
    for name in ("info", "rm", "pull"):
        action = actions.add_parser(name, parents=[common])
        action.add_argument("model")
        if name == "pull":
            action.add_argument("--mirror")

    route = commands.add_parser("route", parents=[common], help="Inspect or edit language routing")
    actions = route.add_subparsers(dest="action", required=True)
    actions.add_parser("show", parents=[common], help="Show routes and local readiness")
    rule = actions.add_parser("set", parents=[common], help="Choose a model for a language")
    rule.add_argument("lang", help="Language code or default")
    rule.add_argument("model")
    rule.add_argument("--engine", choices=ASR_REGISTRY.names(), help="Inferred for local models")
    remove = actions.add_parser("rm", parents=[common], help="Remove a language override")
    remove.add_argument("lang")
    chain = actions.add_parser("fallback", parents=[common], help="Set fallback order")
    chain.add_argument("engines", help="Comma-separated engine names")
    actions.add_parser("reset", parents=[common], help="Reset routing overrides")

    doctor = commands.add_parser("doctor", parents=[common], help="Diagnose local readiness")
    doctor.add_argument("--no-network", action="store_true", help="Use only cached update data")
    config = commands.add_parser("config", parents=[common], help="Inspect and edit configuration")
    actions = config.add_subparsers(dest="action", required=True)
    for name in ("show", "path", "set", "reset"):
        action = actions.add_parser(name, parents=[common])
        if name == "set":
            action.add_argument("key")
            action.add_argument("value")
        if name == "reset":
            action.add_argument("key", nargs="?")

    update = commands.add_parser("update", parents=[common], help="Check, plan or apply an upgrade")
    mode = update.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Only check for a stable release")
    mode.add_argument("--yes", action="store_true", help="Execute the upgrade when available")
    update.add_argument("--force", action="store_true", help="Bypass cached release data")
    setup = commands.add_parser("setup", parents=[common], help="Configure backends and models")
    setup.add_argument(
        "--backends", default=",".join(RECIPES), help="Comma-separated backend names"
    )
    setup.add_argument("--yes", action="store_true", help="Apply the plan without prompting")
    setup.add_argument("--zh-model", help="Choose the Chinese language model")
    setup.add_argument("--default-model", help="Choose the default language model")
    setup.add_argument("--local-only", action="store_true", help="Remove cloud fallback")
    setup.add_argument("--pull-models", action="store_true", help="Fetch uncached default models")
    _accelerator(setup)
    return parser
