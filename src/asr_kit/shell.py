"""Execute argument vectors without a shell and capture both output streams."""

import codecs
import os
import re
import subprocess
import sys
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from threading import Thread
from time import monotonic
from typing import IO

from .errors import ConfigError, TransientError
from .logging_utils import scrub

_STDERR_LIMIT = 256 * 1024


@dataclass
class CmdResult:
    returncode: int
    stdout: str
    stderr: str
    argv: list[str]


def should_stream_progress(machine: bool) -> bool:
    return not machine and sys.stderr.isatty()


def _drain_stdout(pipe: IO[bytes], output: bytearray) -> None:
    with pipe:
        output.extend(pipe.read())


def _stream_stderr(pipe: IO[bytes], tail: bytearray) -> None:
    """Preserve carriage returns and split UTF-8 characters from progress bars."""
    decoder = codecs.getincrementaldecoder("utf-8")("replace")
    pending = ""

    def emit(segment: str) -> None:
        safe = scrub(segment)
        tail.extend(safe.encode("utf-8"))
        del tail[:-_STDERR_LIMIT]
        with suppress(OSError, ValueError):
            sys.stderr.write(safe)
            sys.stderr.flush()

    with pipe:
        read = getattr(pipe, "read1", pipe.read)
        while chunk := read(4096):
            pending += decoder.decode(chunk)
            start = 0
            for match in re.finditer(r"[\r\n]", pending):
                emit(pending[start : match.end()])
                start = match.end()
            pending = pending[start:]
            if len(pending) > 512:
                # Keep context for a credential or assignment split across pipe reads.
                # Redact before splitting so we never print half of a recognized secret.
                safe = scrub(pending)
                if len(safe) > 256:
                    emit(safe[:-256])
                pending = safe[-256:]
        pending += decoder.decode(b"", final=True)
        if pending:
            emit(pending)


def _run_streaming(
    argv: Sequence[str], cwd: Path | None, env: Mapping[str, str], timeout_sec: float
) -> CmdResult:
    proc = subprocess.Popen(argv, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdout is not None and proc.stderr is not None
    stdout, stderr = bytearray(), bytearray()
    readers = (
        Thread(target=_drain_stdout, args=(proc.stdout, stdout), daemon=True),
        Thread(target=_stream_stderr, args=(proc.stderr, stderr), daemon=True),
    )
    deadline = monotonic() + timeout_sec
    try:
        for reader in readers:
            reader.start()
        proc.wait(timeout=timeout_sec)
        for reader in readers:
            # A grandchild may still hold a pipe open after the command exits.
            reader.join(max(0, deadline - monotonic()))
            if reader.is_alive():
                raise subprocess.TimeoutExpired(argv, timeout_sec)
    except BaseException:
        proc.kill()
        proc.wait()
        for reader in readers:
            if reader.is_alive():
                reader.join(0.25)
        raise
    return CmdResult(
        proc.returncode,
        stdout.decode("utf-8", "replace"),
        stderr.decode("utf-8", "ignore"),  # The byte limit can cut the first character.
        list(argv),
    )


def run_cmd(
    argv: Sequence[str],
    *,
    cwd: Path | None = None,
    timeout_sec: float = 120.0,
    env: Mapping[str, str] | None = None,
    stream_stderr: bool = False,
) -> CmdResult:
    """Return even nonzero exit codes so the caller can interpret tool-specific errors."""
    if isinstance(argv, str) or not argv or not argv[0]:
        raise ConfigError("Expected a non-empty command argument list.")
    if cwd is not None and not cwd.is_dir():
        raise ConfigError(f"Invalid working directory: {cwd}", code="INVALID_CWD")
    child_env = {**os.environ, "PYTHONIOENCODING": "utf-8", **(env or {})}
    try:
        if stream_stderr:
            return _run_streaming(argv, cwd, child_env, timeout_sec)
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
