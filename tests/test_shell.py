import os
import sys

import pytest

from asr_kit.errors import ConfigError, TransientError
from asr_kit.shell import run_cmd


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


def test_command_timeout_does_not_log_arguments():
    with pytest.raises(TransientError) as error:
        run_cmd(
            [sys.executable, "-c", "import time; time.sleep(15)", "private"],
            timeout_sec=0.05,
        )
    assert error.value.code == "COMMAND_TIMEOUT"
    assert error.value.retryable
    assert "private" not in str(error.value)
