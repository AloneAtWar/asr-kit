import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from asr_kit import cli, doctor, updater
from asr_kit.config import HomePaths, load_user_config
from asr_kit.models import TranscriptDoc, TranscriptSegment
from asr_kit.router import TranscriptionResult

NOTICE = {
    "current": "0.1.0",
    "latest": "0.2.0",
    "release_url": "https://example.org",
    "upgrade_cmd": "asr-kit update --yes",
}


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    for name in list(os.environ):
        if name.startswith("ASR_KIT_") or name == "OPENAI_API_KEY":
            monkeypatch.delenv(name)
    monkeypatch.setenv("ASR_KIT_HOME", str(tmp_path / "h"))
    monkeypatch.setenv("ASR_KIT_NO_UPDATE_CHECK", "1")
    return HomePaths()


@pytest.fixture
def media(tmp_path):
    path = tmp_path / "talk.wav"
    path.write_bytes(b"fake audio")
    return path


@pytest.fixture
def invoke(capsys):
    def execute(*args, code=0):
        assert cli.main([str(arg) for arg in args]) == code
        captured = capsys.readouterr()
        if "--json" in args:
            assert len(captured.out.splitlines()) == 1
            result = json.loads(captured.out)
            assert result["ok"] == (code == 0)
            return result
        return captured

    return execute


def test_doctor_compact_report_and_notice(monkeypatch, home, invoke):
    monkeypatch.setattr(doctor, "probe_hardware", lambda: {"nvidia": {"available": False}})
    monkeypatch.setattr(doctor, "find_ffmpeg", lambda: None)
    monkeypatch.setattr(doctor, "find_ffprobe", lambda: None)
    monkeypatch.setattr(doctor, "list_backends", lambda **kwargs: [{"installed": False}])
    monkeypatch.setattr(
        doctor, "list_models", lambda **kwargs: [{"alias": "tiny", "size_bytes": 32}]
    )
    monkeypatch.setattr(
        doctor, "probe_gpu_locks", lambda path: {"locked": True, "stale_locks": [{}]}
    )
    status = {**NOTICE, "update_available": True}
    check = Mock(return_value=status)
    monkeypatch.setattr(doctor, "check_for_update", check)
    result = invoke("doctor", "--no-network", "--json")
    assert result["update_available"] == NOTICE
    data = result["data"]
    assert data["version"] == "0.1.0" and data["schema_version"] == "1.0"
    assert data["home"]["root"] == str(home.root)
    assert data["models"] == {
        "installed_count": 1,
        "installed_aliases": ["tiny"],
        "total_size_bytes": 32,
    }
    assert (
        data["update_status"] == status
        and data["routing"]["by_language"]["zh"]["engine"] == "funasr"
    )
    assert len(data["issues"]) >= 5 and check.call_args.kwargs["allow_network"] is False


@pytest.mark.parametrize("machine", [True, False])
def test_cli_subprocess_through_real_worker(media, tmp_path, monkeypatch, machine):
    (tmp_path / "faster_whisper.py").write_text(
        """
import os
from types import SimpleNamespace as Object

class WhisperModel:
    def __init__(self, repo, **kwargs):
        print("model loading")
        os.write(1,b"native log")
        assert repo == "Systran/faster-whisper-tiny"
        assert kwargs["device"] == "cpu"
        assert kwargs["compute_type"] == "float32"
    def transcribe(self, path, **kwargs):
        return [Object(start=0,end=1,text="hello")],Object(language="en",duration=2)
""",
        encoding="utf-8",
    )
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    progress = tmp_path / "status.json"
    argv = [
        sys.executable,
        "-m",
        "asr_kit",
        "transcribe",
        str(media),
        "--device",
        "cpu",
        "--compute-type",
        "float32",
        "--model",
        "tiny",
        "--progress-file",
        str(progress),
        "-f",
        "json,txt",
        "-f",
        "vtt",
    ]
    if machine:
        argv.append("--json")
    completed = subprocess.run(argv, capture_output=True, encoding="utf-8", timeout=25)
    assert completed.returncode == 0, (completed.stdout, completed.stderr)
    assert "native log" not in completed.stdout and not completed.stderr
    if machine:
        result = json.loads(completed.stdout)
        assert result["ok"] and result["data"]["runtime_meta"]["runtime_mode"] == "direct"
        assert result["data"]["runtime_meta"]["compute_type"] == "float32"
        assert set(result["data"]["outputs"]) == {"json", "txt", "vtt"}
    else:
        assert "faster-whisper (tiny)" in completed.stdout
    assert media.with_suffix(".txt").read_text(encoding="utf-8") == "hello\n"
    assert json.loads(media.with_suffix(".json").read_bytes())["segments"][0]["speaker"] is None
    assert json.loads(progress.read_bytes()) == {
        "progress": 1.0,
        "segment_count": 1,
        "current_seconds": 2.0,
        "total_seconds": 2.0,
    }


@pytest.fixture
def transcript(monkeypatch):
    doc = TranscriptDoc("en", segments=[TranscriptSegment(1, 0, 1, "你好", "A")])
    result = TranscriptionResult(
        doc, "faster-whisper", "tiny", "org/test", "explicit_model", [], ["warning"]
    )
    mock = Mock(return_value=result)
    monkeypatch.setattr(cli, "transcribe_media", mock)
    return mock


def test_transcription_options_outputs_and_notice(media, tmp_path, invoke, transcript, monkeypatch):
    monkeypatch.delenv("ASR_KIT_NO_UPDATE_CHECK")
    monkeypatch.setattr(cli, "envelope_update_notice", Mock(return_value=NOTICE))
    config = tmp_path / "settings.json"
    config.write_text('{"beam_size":7,"device_index":1}', encoding="utf-8")
    result = invoke(
        "--json",
        "--config",
        config,
        "transcribe",
        media,
        "--lang",
        "en",
        "--engine",
        "faster-whisper",
        "--model",
        "tiny",
        "--device",
        "cuda",
        "--compute-type",
        "int8",
        "--batch-size",
        "4",
        "--no-vad",
        "--prompt",
        "title",
        "--hotwords",
        "Orca",
        "-f",
        "txt,srt",
        "-o",
        tmp_path / "out",
        "--output-stem",
        "result",
        "--lock-timeout",
        "0",
        "--mirror",
        "hf-mirror",
        "--diarize",
        "--diarize-backend",
        "plugin",
        "--num-speakers",
        "2",
        "--min-speakers",
        "1",
        "--max-speakers",
        "3",
        "--no-speaker-prefix",
    )
    assert result["update_available"] == NOTICE and result["warnings"] == ["warning"]
    assert Path(result["data"]["outputs"]["txt"]).read_text(encoding="utf-8") == "你好\n"
    opts = transcript.call_args.kwargs["options"]
    assert opts.beam_size == 7 and opts.device_index == 1 and opts.device == "cuda"
    assert not opts.vad_filter and opts.diarize and opts.diarize_backend == "plugin"
    assert opts.prompt == "title" and opts.hotwords == "Orca"
    assert (opts.num_speakers, opts.min_speakers, opts.max_speakers) == (2, 1, 3)
    assert opts.lock_timeout_sec == 0 and opts.mirror == "hf-mirror"


def test_human_notices_only_on_tty(invoke, transcript, media, monkeypatch):
    monkeypatch.setattr(cli, "envelope_update_notice", Mock(return_value=NOTICE))
    monkeypatch.setattr(sys.stderr, "isatty", lambda: True)
    output = invoke("transcribe", media)
    assert "warning" in output.err and "0.2.0" in output.err and "0.2.0" not in output.out


@pytest.mark.parametrize(
    "args",
    [["--beam-size", "0"], ["--batch-size", "-1"], ["-f", "bad"], ["--output-stem", "../name"]],
)
def test_reject_bad_options_before_inference(args, invoke, transcript, media):
    invoke("transcribe", media, *args, "--json", code=2)
    transcript.assert_not_called()


def test_error_contract_and_no_input_overwrite(media, invoke, monkeypatch):
    result = invoke("--json", "transcribe", media, "--diarize", code=2)
    assert result["error"]["code"] == "DIARIZATION_NOT_AVAILABLE"
    result = invoke("transcribe", media, "--progress-file", media, "--json", code=2)
    assert media.read_bytes() == b"fake audio"
    assert (
        invoke("--json", "transcribe", "--device", "bad", code=2)["error"]["code"]
        == "CLI_USAGE_ERROR"
    )
    human = invoke("transcribe", media.parent / "missing", code=2)
    assert "MEDIA_NOT_FOUND" in human.err and not human.out
    monkeypatch.setattr(cli, "run_doctor", Mock(side_effect=RuntimeError("token=test-secret")))
    unexpected = invoke("doctor", "--json", code=1)
    assert unexpected["error"]["code"] == "UNEXPECTED_ERROR"
    assert "test-secret" not in json.dumps(unexpected)


@pytest.mark.parametrize("machine", [False, True])
def test_config_commands(invoke, home, machine):
    flags = ["--json"] if machine else []
    output = invoke(*flags, "config", "path")
    assert (output["data"]["path"] if machine else output.out.strip()) == str(home.config_file)
    for key, value in [
        ("beam_size", "7"),
        ("vad_filter", "false"),
        ("retry.base_delay_sec", "0.25"),
        ("formats", '["json","vtt"]'),
        ("device", "cpu"),
    ]:
        invoke("config", *flags, "set", key, value)
    expected = {
        "beam_size": 7,
        "vad_filter": False,
        "retry": {"base_delay_sec": 0.25},
        "formats": ["json", "vtt"],
        "device": "cpu",
    }
    assert load_user_config() == expected
    shown = invoke("config", "show", *flags)
    assert (shown["data"]["device"] if machine else json.loads(shown.out)["device"]) == "cpu"
    invoke("config", "reset", "device", *flags)
    assert "device" not in load_user_config()
    invoke(*flags, "config", "reset")
    assert not home.config_file.exists()


@pytest.mark.parametrize("machine", [False, True])
def test_backend_and_model_subcommands(invoke, monkeypatch, machine):
    flags = ["--json"] if machine else []
    for action in ("install", "repair", "uninstall"):
        mock = Mock(return_value={"backend": "funasr"})
        monkeypatch.setattr(cli, f"{action}_backend", mock)
        args = [] if action == "uninstall" else ["--cuda", "--python", "3.11", "--mirror", "tuna"]
        invoke("backend", action, "funasr", *args, *flags)
        assert mock.call_args.args == ("funasr",)
        if args:
            assert mock.call_args.kwargs["accelerator"] == "cuda"
            assert mock.call_args.kwargs["python_version"] == "3.11"
    rows = invoke(*flags, "backend", "list")
    if machine:
        assert rows["command"] == "backend list" and len(rows["data"]) == 3
    invoke("models", "list", "--engine", "funasr", "--installed", *flags)
    info = invoke("models", *flags, "info", "tiny")
    if machine:
        assert info["data"]["repo_id"] == "Systran/faster-whisper-tiny"
    invoke("models", "rm", "tiny", *flags)
    pull = Mock(return_value={"paths": ["cached"]})
    monkeypatch.setattr(cli, "pull_model", pull)
    invoke(*flags, "models", "pull", "tiny", "--mirror", "hf-mirror")
    assert pull.call_args.kwargs["mirror"] == "hf-mirror"


@pytest.mark.parametrize("machine", [False, True])
def test_setup_plans_and_installs_only_missing(invoke, monkeypatch, machine):
    flags = ["--json"] if machine else []
    monkeypatch.setattr(cli, "probe_hardware", lambda: {"nvidia": {"available": True}})
    monkeypatch.setattr(
        cli,
        "resolve_backend_runtime",
        lambda name, **kwargs: None if name == "funasr" else object(),
    )
    install = Mock(return_value={"installed": True})
    monkeypatch.setattr(cli, "install_backend", install)
    monkeypatch.setattr("builtins.input", Mock(side_effect=AssertionError("unexpected prompt")))
    monkeypatch.setattr(sys.stdin, "isatty", lambda: machine)
    planned = invoke(*flags, "setup")
    if machine:
        assert planned["next_action"] and not planned["data"]["executed"]
        assert planned["data"]["missing"] == ["funasr"] and planned["data"]["accelerator"] == "cuda"
    else:
        assert "--yes" in planned.out
    install.assert_not_called()
    invoke("setup", "--backends", "faster-whisper,funasr", "--yes", "--cpu", *flags)
    assert install.call_count == 1 and install.call_args.args == ("funasr",)
    assert install.call_args.kwargs["accelerator"] == "cpu"
    invoke("setup", "--backends", "bad", "--yes", *flags, code=2)
    install.assert_called_once()


@pytest.mark.parametrize("machine", [True, False])
def test_update_and_doctor_modes(invoke, monkeypatch, machine):
    flags = ["--json"] if machine else []
    check = Mock(return_value={"enabled": False})
    monkeypatch.setattr(cli, "check_for_update", check)
    invoke(*flags, "update", "--check", "--force")
    assert check.call_args.kwargs["force"]
    upgrade = Mock(return_value={"executed": False})
    monkeypatch.setattr(cli, "perform_update", upgrade)
    invoke("update", "--yes", *flags)
    assert upgrade.call_args.kwargs["yes"]
    report = Mock(return_value={"update_available": None, "issues": []})
    monkeypatch.setattr(cli, "run_doctor", report)
    invoke("doctor", "--no-network", *flags)
    assert not report.call_args.kwargs["check_network"]


def test_manual_update_and_explicit_network_opt_out(invoke, monkeypatch):
    monkeypatch.delenv("ASR_KIT_NO_UPDATE_CHECK")
    invoke("config", "set", "update.enabled", "false")
    fetch = Mock(return_value={"tag_name": "v0.2.0"})
    run = Mock()
    run.return_value.returncode = 0
    monkeypatch.setattr(updater, "_fetch_release", fetch)
    monkeypatch.setattr(updater, "run_cmd", run)
    monkeypatch.setattr(
        updater, "detect_install_method", lambda: {"method": "pip", "argv": ["mock-upgrade"]}
    )
    assert not invoke("update", "--check", "--json")["data"]["update_available"]
    assert not invoke("--no-update-check", "update", "--check", "--force", "--json")["data"][
        "update_available"
    ]
    fetch.assert_not_called()
    assert invoke("update", "--check", "--force", "--json")["data"]["update_available"]
    assert not invoke("update", "--yes", "--no-update-check", "--json")["data"]["executed"]
    fetch.assert_called_once()
    run.assert_not_called()
    assert invoke("update", "--yes", "--json")["data"]["executed"]
    assert fetch.call_count == 2
    run.assert_called_once_with(["mock-upgrade"], timeout_sec=600)


@pytest.mark.parametrize("position", [0, 1, 2])
def test_common_flags_at_each_level(invoke, monkeypatch, tmp_path, position):
    monkeypatch.delenv("ASR_KIT_NO_UPDATE_CHECK")
    config = tmp_path / "custom.json"
    config.write_text('{"beam_size":9}', encoding="utf-8")
    args = ["config", "show"]
    args[position:position] = ["--no-update-check", "--json", "--config", config]
    data = invoke(*args)["data"]
    assert data["beam_size"] == 9 and not data["update"]["enabled"]
