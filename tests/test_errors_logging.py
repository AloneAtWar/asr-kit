import json
import sys
from io import BytesIO, StringIO, TextIOWrapper
from unittest.mock import Mock

import pytest

from asr_kit.errors import (
    ASRKitError,
    ConfigError,
    FallbackError,
    TransientError,
    UnsupportedFeatureError,
)
from asr_kit.logging_utils import StderrLogger, emit_json_envelope, ensure_utf8_stdio, scrub


def test_structured_errors():
    error = ConfigError("invalid", code="BAD", details={"path": "a"}, suggested_action="fix")
    assert error.to_dict() == {
        "code": "BAD",
        "type": "ConfigError",
        "message": "invalid",
        "retryable": False,
        "fallbackable": False,
        "suggested_action": "fix",
        "details": {"path": "a"},
    }
    assert ConfigError("other").details == {}
    assert ConfigError("other").code == "CONFIG_ERROR"
    assert not ASRKitError("unknown").retryable
    assert not ASRKitError("unknown").fallbackable
    assert TransientError("again").retryable
    assert FallbackError("other").fallbackable
    assert UnsupportedFeatureError("missing").code == "UNSUPPORTED_FEATURE"


@pytest.mark.parametrize("key", ["OPENAI_API_KEY", "HF_TOKEN", "MODELSCOPE_API_TOKEN"])
def test_scrub_environment_values(key, monkeypatch):
    monkeypatch.setenv(key, "test-credential")
    assert scrub("prefix test-credential suffix") == "prefix [redacted] suffix"


@pytest.mark.parametrize(
    "value",
    [
        "Bearer abc.255",
        "authorization: bearer abc.255",
        "api_key=abc.255",
        "TOKEN:abc.255",
        "password='abc.255 with words'",
        '"secret": "abc.255 with words"',
        "https://example.com?access_token=abc.255&x=1",
        "OPENAI_API_KEY=abc.255",
        "HF_TOKEN=abc.255",
        "MODELSCOPE_API_TOKEN=abc.255",
        "api-key: abc.255",
    ],
)
def test_scrub_named_credentials(value):
    safe = scrub(value)
    assert "[redacted]" in safe
    assert "abc.255" not in safe
    assert "with words" not in safe


def test_envelope_is_one_utf8_line_and_logs_are_only_on_stderr(capsys):
    logger = StderrLogger()
    logger.info("loading", model="模型")
    logger.debug("debug", nested={"api_key": "oops"})
    logger.warning("token=oops")
    logger.error("failed with Bearer oops")
    emit_json_envelope(True, "status", data={"model": "模型"}, warnings=[], update_available=False)
    captured = capsys.readouterr()
    assert len(captured.out.splitlines()) == 1
    assert "模型" in captured.out
    assert json.loads(captured.out) == {
        "ok": True,
        "command": "status",
        "data": {"model": "模型"},
        "warnings": [],
        "update_available": False,
    }
    assert "oops" not in captured.err
    assert "模型" in captured.err
    assert len(captured.err.splitlines()) == 4


def test_nested_errors_are_redacted_without_mutating_original(capsys):
    error = ConfigError("secret=oops", details={"nested": [{"password": "oops"}]})
    emit_json_envelope(
        False,
        "status",
        error=error,
        warnings=[{"token": "oops"}],
        next_action="retry with api_key=oops",
        update_available={"version": "0.2.0"},
    )
    result = capsys.readouterr().out
    assert "oops" not in result
    payload = json.loads(result)
    assert payload["error"]["code"] == error.code
    assert payload["error"]["details"]["nested"][0]["password"] == "[redacted]"
    assert payload["warnings"] == [{"token": "[redacted]"}]
    assert payload["update_available"] == {"version": "0.2.0"}
    assert payload["next_action"] == "retry with api_key=[redacted]"
    assert error.details["nested"][0]["password"] == "oops"


def test_stdio_reconfiguration_is_safe_for_redirected_streams(monkeypatch):
    stream = Mock()
    stream.reconfigure.side_effect = OSError("unsupported")
    monkeypatch.setattr(sys, "stdout", StringIO())
    monkeypatch.setattr(sys, "stderr", stream)
    ensure_utf8_stdio()
    stream.reconfigure.assert_called_once_with(encoding="utf-8", errors="replace")


def test_utf8_output_even_outside_cli_with_legacy_streams(monkeypatch):
    stdout, stderr = BytesIO(), BytesIO()
    monkeypatch.setattr(sys, "stdout", TextIOWrapper(stdout, encoding="ascii"))
    monkeypatch.setattr(sys, "stderr", TextIOWrapper(stderr, encoding="ascii"))
    emit_json_envelope(True, "status", data={"model": "模型"})
    StderrLogger().info("模型")
    assert "模型".encode() in stdout.getvalue()
    assert json.loads(stdout.getvalue())["data"]["model"] == "模型"
    assert "模型".encode() in stderr.getvalue()
