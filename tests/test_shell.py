import io
import os
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from asr_kit import shell
from asr_kit.errors import ConfigError, TransientError
from asr_kit.shell import run_cmd, should_stream_progress


def test_child_env_cwd_and_utf8_output(tmp_path, monkeypatch):
    monkeypatch.setenv("PARENT_VALUE", "inherited")
    monkeypatch.setenv("CHILD_VALUE", "old")
    argv = [
        sys.executable,
        "-c",
        "import os,sys; print(os.getcwd()); print(os.environ['PARENT_VALUE']); "
        "print(os.environ['CHILD_VALUE']); print('错误',file=sys.stderr); sys.exit(5)",
    ]
    result = run_cmd(argv, cwd=tmp_path, env={"CHILD_VALUE": "你好"})
    assert result.argv == argv
    assert result.returncode == 5
    assert result.stdout.splitlines() == [str(tmp_path.resolve()), "inherited", "你好"]
    assert result.stderr == "错误\n"
    assert os.environ["CHILD_VALUE"] == "old"


def test_malformed_utf8_does_not_hide_command_result():
    result = run_cmd([sys.executable, "-c", r"import sys; sys.stdout.buffer.write(b'bad\xff')"])
    assert result.returncode == 0
    assert result.stdout == "bad\ufffd"


def test_missing_executable_and_invalid_cwd(tmp_path):
    with pytest.raises(ConfigError) as error:
        run_cmd([str(tmp_path / "nonexistent-bin")])
    assert error.value.code == "EXECUTABLE_NOT_FOUND"
    with pytest.raises(ConfigError) as error:
        run_cmd([sys.executable], cwd=tmp_path / "missing")
    assert error.value.code == "INVALID_CWD"


@pytest.mark.parametrize("args", [[], "dir", [""], ["bad\x00name"]])
def test_invalid_commands(args):
    with pytest.raises(ConfigError):
        run_cmd(args)


@pytest.mark.parametrize("stream", [False, True])
def test_command_timeout_does_not_log_arguments(monkeypatch, stream):
    processes = []
    launch = subprocess.Popen

    def track(*args, **kwargs):
        processes.append(launch(*args, **kwargs))
        return processes[-1]

    monkeypatch.setattr(subprocess, "Popen", track)
    with pytest.raises(TransientError) as error:
        run_cmd(
            [sys.executable, "-c", "import time; time.sleep(15)", "private"],
            timeout_sec=0.05,
            stream_stderr=stream,
        )
    assert error.value.code == "COMMAND_TIMEOUT"
    assert error.value.retryable
    assert "private" not in str(error.value)
    assert len(processes) == 1 and processes[0].poll() is not None
    assert processes[0].stdout.closed and processes[0].stderr.closed


@pytest.mark.parametrize("tty", [True, False])
def test_progress_only_in_human_terminal(monkeypatch, tty):
    monkeypatch.setattr(sys.stderr, "isatty", lambda: tty)
    assert should_stream_progress(False) is tty
    assert not should_stream_progress(True)


def test_stream_live_carriage_returns_scrubs_secrets_and_drains_stdout(tmp_path, monkeypatch):
    """The child waits for each flush, so replaying a completed log would time out."""

    class Terminal(io.StringIO):
        def flush(self):
            if "loading\r" in self.getvalue():
                (tmp_path / "seen").touch()
            if "x" * 128 in self.getvalue():
                (tmp_path / "long").touch()

    terminal = Terminal()
    monkeypatch.setattr(shell, "sys", SimpleNamespace(stderr=terminal))
    monkeypatch.setenv("HF_TOKEN", "configured-secret")
    script = r"""
import os, sys, time
from pathlib import Path
sys.stdout.buffer.write(b'out' * 100000)
sys.stdout.flush()
os.write(2, b'loading\r\xe4')
while not Path('seen').exists():
    time.sleep(0.01)
os.write(2, b'\xb8\xad\n' + b'x' * 700 + b' api_ke')
while not Path('long').exists():
    time.sleep(0.01)
os.write(2, b'y=split-secret\rBearer auth-secret\n')
os.write(2, os.environ['HF_TOKEN'].encode() + b'\n')
os.write(2, b'final\xff')
sys.exit(5)
"""
    argv = [sys.executable, "-c", script]
    result = run_cmd(argv, cwd=tmp_path, stream_stderr=True, timeout_sec=8)
    assert result.returncode == 5 and result.argv == argv
    assert result.stdout == "out" * 100000
    assert result.stderr == terminal.getvalue()
    assert result.stderr.startswith("loading\r中\n" + "x" * 700)
    assert result.stderr.endswith("api_key=[redacted]\rBearer [redacted]\n[redacted]\nfinal\ufffd")
    assert "secret" not in result.stderr


def test_stream_bounded_tail_and_broken_terminal(monkeypatch):
    terminal = Mock()
    terminal.write.side_effect = BrokenPipeError()
    monkeypatch.setattr(shell, "sys", SimpleNamespace(stderr=terminal))
    script = "import sys; sys.stderr.buffer.write(b'prefix' + b'a' * 500000 + b'\\rFinalError')"
    result = run_cmd([sys.executable, "-c", script], stream_stderr=True)
    assert terminal.write.call_count > 1 and result.returncode == 0
    assert len(result.stderr.encode()) == 256 * 1024
    assert "prefix" not in result.stderr and result.stderr.endswith("\rFinalError")


def test_stream_disabled_remains_quiet(capsys):
    script = "import sys; print('out'); print('captured', file=sys.stderr)"
    result = run_cmd([sys.executable, "-c", script], stream_stderr=False)
    assert result.stdout == "out\n" and result.stderr == "captured\n"
    assert capsys.readouterr() == ("", "")
