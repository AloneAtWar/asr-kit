import subprocess
import sys
from importlib.metadata import version

import pytest

from asr_kit import __version__
from asr_kit.cli import main


@pytest.mark.parametrize(
    ("args", "expected"),
    [(["--version"], f"asr-kit {__version__}"), (["--help"], "usage: asr-kit")],
)
def test_cli_main(args, expected, capsys):
    with pytest.raises(SystemExit) as result:
        main(args)
    assert result.value.code == 0
    captured = capsys.readouterr()
    assert expected in captured.out
    assert captured.err == ""


def test_empty_arguments_print_help(capsys):
    assert main([]) == 0
    assert "--version" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("command", "phrases"),
    [
        (["backend"], ["Show backend status", "Create an isolated", "Remove a managed", "Rebuild"]),
        (
            ["models"],
            ["Print the model cache", "Inspect model", "Download a model", "Remove cached"],
        ),
        (
            ["config"],
            ["Show effective", "Print the configuration", "Save a setting", "Remove a saved"],
        ),
        (
            ["backend", "install"],
            ["NVIDIA CUDA", "CPU packages", "Package index", "Python version"],
        ),
        (["models", "pull"], ["Model source preference"]),
        (["models", "list"], ["Filter by local engine"]),
        (
            ["transcribe"],
            [
                "Choose an engine",
                "Local inference device",
                "Zero-based CUDA",
                "Inference precision",
                "Segments per inference",
                "decoding beams",
                "voice activity",
                "Silence needed",
                "Initial text",
                "Terms to emphasize",
                "Output filename",
                "local progress",
                "GPU lock",
                "diarization plugin",
                "Exact number",
                "Minimum number",
                "Maximum number",
                "Speaker clustering threshold",
                "Omit speaker labels",
            ],
        ),
    ],
)
def test_subcommand_help(capsys, command, phrases):
    with pytest.raises(SystemExit) as result:
        main([*command, "--help"])
    assert result.value.code == 0
    help_text = " ".join(capsys.readouterr().out.split())
    for phrase in phrases:
        assert phrase in help_text


@pytest.mark.parametrize("argv", [["asr-kit"], [sys.executable, "-m", "asr_kit"]])
def test_version_entry_points(argv):
    assert __version__ == version("asr-kit")
    result = subprocess.run([*argv, "--version"], capture_output=True, encoding="utf-8", check=True)
    assert result.stdout.strip() == f"asr-kit {__version__}"
    assert result.stderr == ""
