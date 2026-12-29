"""Execute argument vectors without a shell and capture both output streams."""

import os
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from .errors import ConfigError, TransientError


@dataclass
class CmdResult:
    returncode: int
    stdout: str
    stderr: str
    argv: list[str]


def run_cmd(
    argv: Sequence[str],
    *,
    cwd: Path | None = None,
    timeout_sec: float = 120.0,
    env: Mapping[str, str] | None = None,
) -> CmdResult:
    """Return even nonzero exit codes so the caller can interpret tool-specific errors."""
    if isinstance(argv, str) or not argv or not argv[0]:
        raise ConfigError("Expected a non-empty command argument list.")
    if cwd is not None and not cwd.is_dir():
        raise ConfigError(f"Invalid working directory: {cwd}", code="INVALID_CWD")
    child_env = {**os.environ, "PYTHONIOENCODING": "utf-8", **(env or {})}
    try:
        result = subprocess.run(
            argv,
            cwd=cwd,
            env=child_env,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_sec,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise TransientError(
            f"{argv[0]} timed out after {timeout_sec}s.",
            code="COMMAND_TIMEOUT",
            suggested_action="Retry or increase the command timeout.",
        ) from exc
    except FileNotFoundError as exc:
        raise ConfigError(
            f"Executable not found: {argv[0]}",
            code="EXECUTABLE_NOT_FOUND",
            suggested_action="Install the executable or check PATH.",
        ) from exc
    except (OSError, ValueError) as exc:
        raise ConfigError(f"Cannot launch {argv[0]}: {exc}", code="COMMAND_FAILED") from exc
    return CmdResult(result.returncode, result.stdout, result.stderr, list(argv))
