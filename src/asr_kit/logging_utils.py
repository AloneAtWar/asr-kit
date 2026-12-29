"""Keep machine-readable results on stdout and diagnostics on stderr."""

import json
import os
import re
import sys
from contextlib import suppress
from typing import Any, TextIO

from .errors import ASRKitError

_SECRET_ENV = ("OPENAI_API_KEY", "HF_TOKEN", "MODELSCOPE_API_TOKEN")
_SECRET_NAME = r"(?:[\w-]+[_-])?(?:api[_-]?key|token|secret|password)"
_BEARER = re.compile(r"""(?i)(\bBearer\s+)[^\s,;"']+""")
_ASSIGNMENT = re.compile(
    rf"""(?i)(\b{_SECRET_NAME}["']?\s*[:=]\s*)"""
    r"""(?:"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|[^\s,;&]+)"""
)


def _ensure_utf8(stream: TextIO) -> None:
    reconfigure = getattr(stream, "reconfigure", None)
    if callable(reconfigure) and getattr(stream, "encoding", None) != "utf-8":
        with suppress(OSError, ValueError):
            reconfigure(encoding="utf-8", errors="replace")


def ensure_utf8_stdio() -> None:
    """Redirected Windows streams can otherwise inherit a legacy code page."""
    _ensure_utf8(sys.stdout)
    _ensure_utf8(sys.stderr)


def scrub(text: str) -> str:
    """Redact configured credentials, bearer tokens and named secrets."""
    values = (os.environ.get(key, "") for key in _SECRET_ENV)
    for value in sorted(filter(None, values), key=len, reverse=True):
        text = text.replace(value, "[redacted]")
    text = _BEARER.sub(r"\1[redacted]", text)
    return _ASSIGNMENT.sub(r"\1[redacted]", text)


def scrub_fields(value: Any) -> Any:
    """Redact secrets by field name before rendering nested text or JSON."""
    if isinstance(value, str):
        return scrub(value)
    if isinstance(value, dict):
        return {
            name: "[redacted]"
            if re.fullmatch(_SECRET_NAME, str(name), re.IGNORECASE)
            else scrub_fields(item)
            for name, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [scrub_fields(item) for item in value]
    return value


def emit_json_envelope(
    ok: bool,
    command: str,
    *,
    data: Any = None,
    warnings: list[str | dict[str, Any]] | None = None,
    error: ASRKitError | dict[str, Any] | None = None,
    next_action: str | None = None,
    update_available: bool | dict[str, Any] | None = None,
) -> None:
    """Emit one JSON line, preserving false and empty optional values."""
    fields = {
        "ok": ok,
        "command": command,
        "data": data,
        "warnings": warnings,
        "error": error.to_dict() if isinstance(error, ASRKitError) else error,
        "next_action": next_action,
        "update_available": update_available,
    }
    payload = {key: scrub_fields(value) for key, value in fields.items() if value is not None}
    _ensure_utf8(sys.stdout)
    print(json.dumps(payload, ensure_ascii=False, allow_nan=False), flush=True)


class StderrLogger:
    """Write redacted diagnostics without changing global logging configuration."""

    def emit(self, level: str, message: str, **fields: Any) -> None:
        suffix = " " + json.dumps(scrub_fields(fields), ensure_ascii=False) if fields else ""
        _ensure_utf8(sys.stderr)
        print(f"[{level.upper()}] {scrub(message)}{suffix}", file=sys.stderr, flush=True)

    def info(self, message: str, **fields: Any) -> None:
        self.emit("info", message, **fields)

    def warning(self, message: str, **fields: Any) -> None:
        self.emit("warning", message, **fields)

    def error(self, message: str, **fields: Any) -> None:
        self.emit("error", message, **fields)

    def debug(self, message: str, **fields: Any) -> None:
        self.emit("debug", message, **fields)
