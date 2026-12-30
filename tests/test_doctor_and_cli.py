import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from asr_kit import __version__, cli, doctor, models_catalog, updater
from asr_kit.backends import BackendRuntime
from asr_kit.config import load_user_config
from asr_kit.errors import ConfigError
from asr_kit.models import TranscriptDoc, TranscriptSegment
from asr_kit.router import TranscriptionResult
from asr_kit.shell import CmdResult

NOTICE = {
    "current": "0.1.0",
    "latest": "0.2.0",
    "release_url": "https://example.org",
    "upgrade_cmd": "asr-kit update --yes",
}


@pytest.fixture
def media(tmp_path):
    path = tmp_path / "talk.wav"
    path.write_bytes(b"fake audio")
    return path


def test_doctor_compact_report_and_notice(monkeypatch, home, invoke):
    monkeypatch.setattr(doctor, "probe_hardware", lambda: {"nvidia": {"available": False}})
    monkeypatch.setattr(doctor, "find_ffmpeg", lambda: None)
    monkeypatch.setattr(doctor, "find_ffprobe", lambda: None)
    monkeypatch.setattr(doctor, "list_backends", lambda **kwargs: [{"installed": False}])
    cache = home.models_dir / "huggingface" / "hub"
    tiny = cache / "models--Systran--faster-whisper-tiny"
    tiny.mkdir(parents=True)
    (tiny / "weights").write_bytes(b"x" * 12)
    (cache / "extra").write_bytes(b"x" * 20)
    monkeypatch.setattr(
        doctor, "probe_gpu_locks", lambda path: {"locked": True, "stale_locks": [{}]}
    )
    status = {**NOTICE, "update_available": True}
    check = Mock(return_value=status)
    monkeypatch.setattr(doctor, "check_for_update", check)
    result = invoke("doctor", "--no-network", "--json")
    assert result["update_available"] == NOTICE
    data = result["data"]
    assert data["version"] == __version__ and data["schema_version"] == "1.0"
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
def test_cli_subprocess_through_real_worker(media, tmp_path, monkeypatch, machine, home):
    (home.models_dir / "huggingface" / "hub" / "models--Systran--faster-whisper-tiny").mkdir(
        parents=True
    )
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


def test_fun_cli_first_pull_then_offline_reuse(media, home, tmp_path, monkeypatch):
    """Use real downloader and worker subprocesses with offline stand-ins for both hubs."""
    (tmp_path / "modelscope.py").write_text(
        "def snapshot_download(repo):\n"
        '    raise RuntimeError("<title>504 Gateway Time-out</title>")\n'
    )
    (tmp_path / "huggingface_hub.py").write_text(
        """
import os
from pathlib import Path

def snapshot_download(repo):
    assert os.environ["HF_ENDPOINT"] == "https://huggingface.co"
    target = Path(os.environ["HF_HUB_CACHE"]) / ("models--" + repo.replace("/", "--"))
    target.mkdir(parents=True)
    (target / "model.pt").write_bytes(b"fixture")
    return target
"""
    )
    (tmp_path / "torch.py").write_text("")
    (tmp_path / "funasr.py").write_text(
        """
import os

class AutoModel:
    def __init__(self, **kwargs):
        assert os.environ["HF_HUB_OFFLINE"] == "1"
        assert kwargs["hub"] == "hf" and kwargs["model"] == "funasr/paraformer-zh"
        assert kwargs["vad_model"] == "funasr/fsmn-vad" and kwargs["punc_model"] == "funasr/ct-punc"

    def generate(self, **kwargs):
        return [{"text": "hello", "start": 0, "end": 1000}]
"""
    )
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    monkeypatch.setenv("HF_ENDPOINT", "https://stale.example")
    argv = [
        sys.executable,
        "-m",
        "asr_kit",
        "transcribe",
        str(media),
        "--device",
        "cpu",
        "--model",
        "paraformer-zh",
        "--json",
        "-f",
        "txt",
    ]
    for first in (True, False):
        result = subprocess.run(argv, capture_output=True, encoding="utf-8", timeout=25)
        assert result.returncode == 0, (result.stdout, result.stderr)
        payload = json.loads(result.stdout)
        assert payload["data"]["repo_id"] == "funasr/paraformer-zh"
        assert not result.stderr
        assert media.with_suffix(".txt").read_text(encoding="utf-8") == "hello\n"
        if first:
            (warning,) = payload["warnings"]
            assert "504 Gateway Time-out" in warning and "huggingface" in warning
        else:
            assert not payload["warnings"]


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
    ("meta", "suffix"),
    [
        (
            {"actual_device": "cuda", "elapsed_sec": 2.345, "rtf": 0.1256},
            " · cuda · 2.3s (RTF 0.126)",
        ),
        ({"actual_device": "cpu", "elapsed_sec": 0, "rtf": 0}, " · cpu · 0.0s (RTF 0.000)"),
        ({"elapsed_sec": 8.0, "rtf": None}, " · 8.0s"),
        ({"actual_device": "cloud", "elapsed_sec": "unknown"}, " · cloud"),
        ({"elapsed_sec": float("nan")}, ""),
        ({"elapsed_sec": False}, ""),
    ],
)
def test_transcribe_telemetry(invoke, media, transcript, meta, suffix):
    transcript.return_value.doc.runtime_meta = meta
    first, path = invoke("transcribe", media, "-f", "txt").out.splitlines()
    assert first == f"faster-whisper (tiny) · en · 1 segments{suffix}"
    assert path == str(media.with_suffix(".txt"))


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


def test_human_error_shows_cause_and_hint(invoke, monkeypatch):
    error = ConfigError(
        "Install failed",
        code="INSTALL_FAILED",
        suggested_action="Check the connection.",
        details={
            "stderr": 'Traceback (most recent call last):\n  File "bad.py", line 1\n'
            "OSError: token=hidden"
        },
    )
    monkeypatch.setattr(cli, "install_backend", Mock(side_effect=error))
    result = invoke("backend", "install", "funasr", code=2)
    assert not result.out
    assert result.err.splitlines() == [
        "[ERROR] Install failed (INSTALL_FAILED)",
        "  Cause: OSError: token=[redacted]",
        "  Hint: Check the connection.",
    ]
    payload = invoke("backend", "install", "funasr", "--json", code=2)
    assert "hidden" not in json.dumps(payload)
    assert "Traceback" in payload["error"]["details"]["stderr"]
    assert payload["next_action"] == error.suggested_action


@pytest.mark.parametrize(("machine", "tty"), [(True, True), (False, False), (False, True)])
def test_real_download_subprocess_progress_is_terminal_only(
    home, tmp_path, monkeypatch, capsys, machine, tty
):
    (tmp_path / "huggingface_hub.py").write_text(
        "import os\n"
        "def snapshot_download(repo):\n"
        "    os.write(1, b'native stdout')\n"
        "    os.write(2, b'Loading 50%\\rLoaded token=private\\n')\n"
        "    return repo\n"
    )
    runtime = BackendRuntime("faster-whisper", "direct", Path(sys.executable))
    monkeypatch.setattr(models_catalog, "resolve_backend_runtime", Mock(return_value=runtime))
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    monkeypatch.setattr(sys.stderr, "isatty", lambda: tty)
    args = ["models", "pull", "tiny"]
    if machine:
        args.append("--json")
    assert cli.main(args) == 0
    output = capsys.readouterr()
    assert "native stdout" not in output.out and "private" not in output.err + output.out
    if machine:
        assert len(output.out.splitlines()) == 1 and json.loads(output.out)["ok"]
    else:
        assert output.out.startswith("Downloaded tiny via ")
    if tty and not machine:
        assert "[INFO] Downloading tiny" in output.err
        assert "Loading 50%" in output.err and "Loaded token=[redacted]" in output.err
    else:
        assert not output.err


@pytest.mark.parametrize("success", [False, True])
def test_download_failover_diagnostics(invoke, monkeypatch, success):
    runtime = BackendRuntime("funasr", "direct", Path(sys.executable))
    monkeypatch.setattr(models_catalog, "resolve_backend_runtime", Mock(return_value=runtime))

    def run(argv, **kwargs):
        if argv[3] == "modelscope":
            return CmdResult(
                1, "", "token=hidden\n<html><title>504 Gateway Time-out</title></html>", argv
            )
        if not success:
            return CmdResult(2, "", "HTTPError: 503 unavailable Bearer hidden", argv)
        Path(argv[4]).write_text(json.dumps({"paths": argv[5:]}))
        return CmdResult(0, "", "", argv)

    monkeypatch.setattr(models_catalog, "run_cmd", run)
    args = ("models", "pull", "paraformer-zh")
    code = 0 if success else 2
    output = invoke(*args, code=code)
    payload = invoke(*args, "--json", code=code)
    assert "hidden" not in output.err + output.out + json.dumps(payload)
    assert "504 Gateway Time-out" in output.err and "<html>" not in output.err
    if success:
        assert (
            output.out.strip() == "Downloaded paraformer-zh via huggingface (funasr/paraformer-zh)"
        )
        assert "[WARNING]" in output.err and "modelscope" in output.err
        assert payload["warnings"] == ["modelscope failed: 504 Gateway Time-out"]
        assert payload["data"]["fallback_used"] and len(payload["data"]["attempts"]) == 2
    else:
        assert not output.out and "(MODEL_DOWNLOAD_FAILED)" in output.err
        assert "  - modelscope (iic/" in output.err
        assert "  - huggingface (funasr/paraformer-zh): HTTPError: 503" in output.err
        assert "  - hf-mirror (funasr/paraformer-zh): HTTPError: 503" in output.err
        assert "  Hint: Check network" in output.err
        assert len(payload["error"]["details"]["attempts"]) == 3
        assert payload["error"]["code"] == "MODEL_DOWNLOAD_FAILED"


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
    if machine:
        assert shown["data"]["device"] == "cpu"
    else:
        assert "device: cpu" in shown.out
    invoke("config", "reset", "device", *flags)
    assert "device" not in load_user_config()
    invoke(*flags, "config", "reset")
    assert not home.config_file.exists()


def test_config_typo_warns_without_rejecting_the_setting(invoke):
    expected = "Unknown config key 'devcie' (did you mean 'device'?)"
    result = invoke("config", "set", "devcie", "cuda")
    assert result.err.strip() == f"[WARNING] {expected}"
    assert load_user_config()["devcie"] == "cuda"
    result = invoke("config", "set", "devcie", "cpu", "--json")
    assert result["warnings"] == [expected] and load_user_config()["devcie"] == "cpu"
    assert not invoke("config", "reset", "devcie", "--json")["warnings"]
    for key in ("engines.funasr.custom", "model_aliases.my", "routing.by_language.ko.model"):
        assert not invoke("config", "set", key, "tiny", "--json")["warnings"]
    assert invoke("config", "set", "routing.by_language.ko.engien", "funasr", "--json")["warnings"]
    assert invoke("models", "list", "--installed").out


@pytest.mark.parametrize(("machine", "tty"), [(True, True), (False, True), (False, False)])
def test_progress_mode_for_all_long_commands(invoke, transcript, media, monkeypatch, machine, tty):
    flags = ["--json"] if machine else []
    monkeypatch.setattr(sys.stderr, "isatty", lambda: tty)
    stream = tty and not machine
    monkeypatch.setattr(cli, "resolve_backend_runtime", Mock(return_value=None))
    monkeypatch.setattr(cli, "probe_hardware", Mock(return_value={"nvidia": {"available": False}}))
    install = Mock(
        return_value={
            "backend": "funasr",
            "env_dir": "home",
            "accelerator": "cpu",
            "python_version": "3.11",
        }
    )
    pull = Mock(
        return_value={
            "alias": "tiny",
            "repo_id": "org/tiny",
            "source_label": "huggingface",
            "attempts": [],
        }
    )
    update = Mock(return_value={"method": "pip", "executed": True})
    monkeypatch.setattr(cli, "install_backend", install)
    monkeypatch.setattr(cli, "repair_backend", install)
    monkeypatch.setattr(cli, "pull_model", pull)
    monkeypatch.setattr(cli, "perform_update", update)
    invoke("setup", "--yes", "--pull-models", *flags)
    invoke("models", "pull", "tiny", *flags)
    invoke("backend", "install", "funasr", *flags)
    invoke("backend", "repair", "funasr", *flags)
    invoke("update", "--yes", *flags)
    invoke("transcribe", media, *flags)
    assert install.call_count == 4 and pull.call_count == 3
    for mock in (install, pull, update):
        assert all(call.kwargs["stream"] is stream for call in mock.call_args_list)
    assert transcript.call_args.kwargs["options"].stream is stream


@pytest.mark.parametrize("machine", [False, True])
def test_backend_and_model_subcommands(invoke, monkeypatch, machine):
    flags = ["--json"] if machine else []
    for action in ("install", "repair", "uninstall"):
        mock = Mock(
            return_value={
                "backend": "funasr",
                "env_dir": "local/env",
                "accelerator": "cuda",
                "python_version": "3.11",
                "removed": action == "uninstall",
            }
        )
        monkeypatch.setattr(cli, f"{action}_backend", mock)
        args = [] if action == "uninstall" else ["--cuda", "--python", "3.11", "--mirror", "tuna"]
        output = invoke("backend", action, "funasr", *args, *flags)
        if machine:
            assert output["data"] == mock.return_value
        else:
            assert (
                output.out.strip()
                == {
                    "install": "Installed funasr (cuda, Python 3.11) at local/env",
                    "repair": "Rebuilt funasr (cuda, Python 3.11) at local/env",
                    "uninstall": "Removed funasr environment (local/env)",
                }[action]
            )
        assert mock.call_args.args == ("funasr",)
        if args:
            assert mock.call_args.kwargs["accelerator"] == "cuda"
            assert mock.call_args.kwargs["python_version"] == "3.11"
    rows = invoke(*flags, "backend", "list")
    if machine:
        assert rows["command"] == "backend list" and len(rows["data"]) == 4
    invoke("models", "list", "--engine", "funasr", "--installed", *flags)
    info = invoke("models", *flags, "info", "tiny")
    if machine:
        assert info["data"]["repo_id"] == "Systran/faster-whisper-tiny"
    invoke("models", "rm", "tiny", *flags)
    pull = Mock(
        return_value={
            "alias": "tiny",
            "repo_id": "Systran/faster-whisper-tiny",
            "source_label": "hf-mirror",
            "attempts": [],
            "paths": ["cached"],
        }
    )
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
    monkeypatch.setattr(
        doctor,
        "probe_hardware",
        lambda: {"os": "test", "arch": "test", "cpu_count": 4, "nvidia": {"available": False}},
    )
    report = Mock(wraps=doctor.run_doctor)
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
    run.assert_called_once_with(["mock-upgrade"], timeout_sec=600, stream_stderr=False)


UPDATE_ACTION = "Run asr-kit update --yes to apply this upgrade."


@pytest.fixture
def upgrade(monkeypatch):
    command = "uv tool upgrade asr-kit"
    state = SimpleNamespace(
        prompt=Mock(side_effect=AssertionError("unexpected prompt")),
        fetch=Mock(return_value={"tag_name": "v0.2.0"}),
        method={"method": "uv-tool", "argv": command.split(), "command": command},
        apply=Mock(wraps=updater.apply_update_plan),
        run=Mock(return_value=CmdResult(0, "", "", [])),
    )
    streams = SimpleNamespace(stdin=Mock(), stdout=Mock())
    streams.stdin.isatty.return_value = streams.stdout.isatty.return_value = True
    monkeypatch.setattr(cli, "sys", streams)
    monkeypatch.setattr("builtins.input", state.prompt)
    monkeypatch.setattr(updater, "_fetch_release", state.fetch)
    monkeypatch.setattr(updater, "detect_install_method", lambda: state.method)
    monkeypatch.setattr(updater, "run_cmd", state.run)
    monkeypatch.setattr(cli, "apply_update_plan", state.apply)
    return state


@pytest.mark.parametrize("answer", ["", "y", " YES "])
def test_interactive_update_accepts_exact_preview(invoke, upgrade, answer, monkeypatch):
    monkeypatch.setattr(sys.stderr, "isatty", lambda: True)
    upgrade.prompt.side_effect = [answer]
    output = invoke("update").out
    upgrade.prompt.assert_called_once_with("Upgrade now? [Y/n] ")
    assert output.count("Update available") == 1 and output.count("uv tool upgrade asr-kit") == 1
    assert output.index("Update available") < output.index("Upgrade completed")
    assert UPDATE_ACTION not in output
    upgrade.fetch.assert_called_once()
    upgrade.apply.assert_called_once()
    assert not upgrade.apply.call_args.args[0]["executed"]
    upgrade.run.assert_called_once_with(upgrade.method["argv"], timeout_sec=600, stream_stderr=True)


@pytest.mark.parametrize("answer", ["n", " NO "])
def test_interactive_update_decline(invoke, upgrade, answer):
    upgrade.prompt.side_effect = ["maybe", answer]
    output = invoke("update").out
    assert upgrade.prompt.call_count == 2
    assert output.count("Update available") == 1 and "Upgrade skipped" in output
    assert output.count(UPDATE_ACTION) == 1
    upgrade.fetch.assert_called_once()
    upgrade.run.assert_not_called()
    upgrade.apply.assert_not_called()


@pytest.mark.parametrize("interrupt", [KeyboardInterrupt, EOFError])
def test_interactive_update_cancelled(invoke, upgrade, interrupt):
    upgrade.prompt.side_effect = interrupt
    output = invoke("update", code=2)
    assert "Update cancelled. (UPDATE_CANCELLED)" in output.err
    assert "Traceback" not in output.err and "Upgrade completed" not in output.out
    upgrade.run.assert_not_called()


@pytest.mark.parametrize("mode", ["editable", "no-command", "up-to-date"])
def test_update_no_runnable_upgrade(invoke, upgrade, mode):
    if mode == "editable":
        upgrade.method.update(method="editable", command="Sync manually.", argv=None)
    elif mode == "no-command":
        upgrade.method["argv"] = None
    else:
        upgrade.fetch.return_value = {"tag_name": "v" + __version__}
    assert UPDATE_ACTION not in invoke("update").out
    assert "next_action" not in invoke("update", "--json")
    upgrade.prompt.assert_not_called()
    upgrade.run.assert_not_called()


@pytest.mark.parametrize("redirected", ["stdin", "stdout", "both"])
def test_update_redirected_streams_are_previews(invoke, upgrade, redirected):
    cli.sys.stdin.isatty.return_value = redirected == "stdout"
    cli.sys.stdout.isatty.return_value = redirected == "stdin"
    output = invoke("update").out
    assert "Update available" in output and UPDATE_ACTION in output
    upgrade.prompt.assert_not_called()
    upgrade.run.assert_not_called()


def test_update_json_and_explicit_modes_never_prompt_in_tty(invoke, upgrade):
    preview = invoke("--json", "update")
    assert preview["next_action"] == UPDATE_ACTION and not preview["data"]["executed"]
    assert "Update available" in invoke("update", "--check", "--force").out
    status = invoke("update", "--check", "--force", "--json")
    assert status["data"]["update_available"] and "next_action" not in status
    upgrade.run.assert_not_called()
    assert "Upgrade completed" in invoke("update", "--yes").out
    result = invoke("update", "--yes", "--json")
    assert result["data"]["executed"] and "next_action" not in result
    assert upgrade.run.call_count == 2
    upgrade.prompt.assert_not_called()


def test_update_failure_after_confirmation_or_yes(invoke, upgrade):
    upgrade.prompt.side_effect = ["y"]
    upgrade.run.return_value = CmdResult(1, "", "Failed: password=secret", [])
    failure = invoke("update", code=2)
    assert "UPDATE_FAILED" in failure.err and "Upgrade completed" not in failure.out
    assert "secret" not in failure.err
    error = invoke("update", "--yes", "--json", code=2)["error"]
    assert error["code"] == "UPDATE_FAILED" and error["details"]["returncode"] == 1
    assert "secret" not in error["details"]["stderr"]
    upgrade.prompt.assert_called_once()


@pytest.mark.parametrize("position", [0, 1, 2])
def test_common_flags_at_each_level(invoke, monkeypatch, tmp_path, position):
    monkeypatch.delenv("ASR_KIT_NO_UPDATE_CHECK")
    config = tmp_path / "custom.json"
    config.write_text('{"beam_size":9}', encoding="utf-8")
    args = ["config", "show"]
    args[position:position] = ["--no-update-check", "--json", "--config", config]
    data = invoke(*args)["data"]
    assert data["beam_size"] == 9 and not data["update"]["enabled"]


def test_doctor_still_flags_missing_asr_when_only_diarizer_installed(invoke, monkeypatch):
    monkeypatch.setattr(
        doctor,
        "list_backends",
        lambda **kwargs: [
            {
                "backend": "faster-whisper",
                "kind": "asr",
                "installed": False,
                "mode": "none",
                "accelerator": "unknown",
                "python_path": None,
                "env_dir": None,
                "env_size_bytes": 0,
            },
            {
                "backend": "sherpa-onnx",
                "kind": "diarizer",
                "installed": True,
                "mode": "isolated",
                "accelerator": "cpu",
                "python_path": "/venv/python",
                "env_dir": "/venv",
                "env_size_bytes": 100,
            },
        ],
    )
    report = invoke("doctor", "--no-network", "--json")["data"]
    assert any("asr-kit setup --yes" in issue for issue in report["issues"])
