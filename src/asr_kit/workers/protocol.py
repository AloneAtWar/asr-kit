"""JSON files isolate the worker protocol from Python and native library logging."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Callable, Mapping, Sequence
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from .._files import atomic_write_text
from ..errors import (
    ASRKitError,
    ConfigError,
    FallbackError,
    TransientError,
    UnsupportedFeatureError,
)
from ..logging_utils import ensure_utf8_stdio, scrub
from ..shell import run_cmd

_ERRORS: dict[str, type[ASRKitError]] = {
    cls.__name__: cls
    for cls in (ASRKitError, ConfigError, FallbackError, TransientError, UnsupportedFeatureError)
}


def write_progress_atomic(progress_file: Path, payload: Mapping[str, Any]) -> None:
    atomic_write_text(progress_file, json.dumps(dict(payload), ensure_ascii=False, allow_nan=False))


def run_worker(
    python_path: Path,
    worker_module: str,
    request: Mapping[str, Any],
    *,
    env: Mapping[str, str] | None = None,
    timeout_sec: float = 7200.0,
) -> dict[str, Any]:
    overrides = dict(env or {})
    inherited = overrides.get("PYTHONPATH", os.environ.get("PYTHONPATH", ""))
    package_root = str(Path(__file__).resolve().parents[2])
    overrides["PYTHONPATH"] = os.pathsep.join(filter(None, (package_root, inherited)))
    # TemporaryDirectory cleans up in __exit__, including launch failures and timeouts.
    with TemporaryDirectory(prefix="asr-kit-") as work:
        req, resp = Path(work) / "request.json", Path(work) / "response.json"
        req.write_text(json.dumps(dict(request), allow_nan=False), encoding="utf-8")
        resp.touch()
        result = run_cmd(
            [str(python_path), "-m", worker_module, "--request", str(req), "--response", str(resp)],
            env=overrides,
            timeout_sec=timeout_sec,
        )
        try:
            reply = json.loads(resp.read_bytes())
            if not isinstance(reply, dict):
                raise ValueError("Expected a response object")
            if reply.get("ok") is True and result.returncode == 0:
                return reply
            error = reply.get("error")
            if reply.get("ok") is not False or not isinstance(error, dict):
                raise ValueError("Missing worker error")
            cls = _ERRORS.get(error.get("type", ""), ASRKitError)
            raise cls(
                str(error["message"]),
                code=error.get("code"),
                suggested_action=error.get("suggested_action"),
                details=error.get("details"),
            )
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise FallbackError(
                f"Worker {worker_module} failed to return a valid response.",
                code="WORKER_CRASHED",
                details={"returncode": result.returncode, "stderr": scrub(result.stderr)[-2000:]},
            ) from exc


def worker_entrypoint(
    handler: Callable[[dict[str, Any]], dict[str, Any]], argv: Sequence[str] | None = None
) -> int:
    ensure_utf8_stdio()
    parser = argparse.ArgumentParser()
    parser.add_argument("--request", required=True, type=Path)
    parser.add_argument("--response", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        with redirect_stdout(sys.stderr):
            request = json.loads(args.request.read_bytes())
            if not isinstance(request, dict):
                raise ConfigError("Worker request must be an object.")
            response = {**handler(request), "ok": True}
            payload = json.dumps(response, ensure_ascii=False, allow_nan=False)
    except Exception as exc:
        error = (
            exc
            if isinstance(exc, ASRKitError)
            else FallbackError(scrub(str(exc)), code="WORKER_FAILED")
        )
        payload = json.dumps({"ok": False, "error": error.to_dict()})
        atomic_write_text(args.response, payload)
        return 2
    atomic_write_text(args.response, payload)
    return 0
