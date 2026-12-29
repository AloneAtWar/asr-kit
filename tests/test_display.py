import json
from unittest.mock import Mock

import pytest

from asr_kit import __version__, cli, display, doctor
from asr_kit.backends import venv_python_path
from asr_kit.config import save_user_config
from asr_kit.errors import FallbackError


def test_failed_engine_details_and_download_summary():
    error = FallbackError(
        "No engine completed transcription.",
        code="ALL_ASR_FAILED",
        details={
            "attempts": [
                {"engine": "funasr", "status": "unavailable"},
                {"engine": "faster-whisper", "status": "failed", "message": "Out of memory"},
                {"engine": "cloud-asr", "status": "failed", "code": "CLOUD_ASR_REJECTED"},
                {"engine": "ignore", "status": "success"},
            ]
        },
        suggested_action="Install a backend.",
    )
    assert display.error_details(error).splitlines() == [
        "No engine completed transcription. (ALL_ASR_FAILED)",
        "  - funasr: unavailable",
        "  - faster-whisper: Out of memory",
        "  - cloud-asr: CLOUD_ASR_REJECTED",
        "  Hint: Install a backend.",
    ]
    summary = display.download(
        {"alias": "paraformer-zh", "source_label": "huggingface", "repo_id": "funasr/paraformer-zh"}
    )
    assert summary == "Downloaded paraformer-zh via huggingface (funasr/paraformer-zh)"


def test_table_aligns_wide_and_combining_characters():
    table = display.format_table(
        ("NAME", "ENGINE", "SIZE"),
        [("中文", "funasr", "1"), ("日本語", "引擎", "2"), ("Cafe\u0301", "test", "3")],
    )
    assert display.display_width("中文") == 4
    assert display.display_width("Cafe\u0301") == 4
    assert all(line == line.rstrip() for line in table.splitlines())
    for line in table.splitlines():
        assert display.display_width(line[: line.rindex(" ") + 1]) == 16
    assert display.format_table(("EMPTY",), []) == "EMPTY"


@pytest.mark.parametrize(
    ("size", "label"),
    [
        (0, "0 B"),
        (5, "5 B"),
        (1024, "1 KB"),
        (892 * 1024**2, "892 MB"),
        (int(2.17 * 1024**3), "2.17 GB"),
        (1024**4, "1 TB"),
    ],
)
def test_byte_units(size, label):
    assert display.format_bytes(size) == label
    assert display.format_mb(1600) == "1.6 GB"
    assert display.format_mb(900) == "900 MB"


def test_catalog_sections_filters_and_unchanged_rows(invoke, home):
    first = invoke("models", "list").out
    assert "Installed Models (0)\n(none installed yet)" in first
    assert "Available to Download (8)" in first and "asr-kit route show" in first
    assert "ALIASES" in first and "VRAM" in first and "1.6 GB" in first
    assert "default" in next(
        line for line in first.splitlines() if line.startswith("large-v3-turbo")
    )
    cache = home.models_dir / "huggingface" / "hub" / "models--Systran--faster-whisper-medium"
    cache.mkdir(parents=True)
    (cache / "weights.bin").write_bytes(b"abcd")
    save_user_config({"model_aliases": {"meeting": "medium"}})
    invoke("route", "set", "ja", "meeting")
    invoke("route", "set", "en", "medium")
    installed = invoke("models", "list", "--installed").out
    assert "Installed Models (1)" in installed and "Available to Download" not in installed
    assert "4 B" in installed and "ja, en" in installed
    available = invoke("models", "list", "--available", "--engine", "faster-whisper").out
    assert "Available to Download (5)" in available and "Installed Models" not in available
    assert "medium" not in available and "funasr" not in available
    rows = invoke("models", "--json", "list")["data"]
    cached = invoke("models", "list", "--installed", "--json")["data"]
    pending = invoke("models", "list", "--available", "--json")["data"]
    assert cached == [r for r in rows if r["installed"]]
    assert pending == [r for r in rows if not r["installed"]]
    assert len(rows) == 8 and cached[0]["size_bytes"] == 4
    assert set(cached[0]) == {
        "alias",
        "aliases",
        "engine",
        "repo_id",
        "source",
        "languages",
        "description",
        "aux_repos",
        "approx_size_mb",
        "min_vram_mb",
        "alt_sources",
        "cached_source",
        "installed",
        "cache_path",
        "size_bytes",
        "aux_size_bytes",
        "aux_installed",
    }
    error = invoke("models", "list", "--installed", "--available", "--json", code=2)
    assert error["error"]["code"] == "CLI_USAGE_ERROR"


def test_auxiliary_status_and_model_info(invoke, home):
    cache = home.models_dir / "modelscope" / "iic"
    (cache / "SenseVoiceSmall").mkdir(parents=True)
    invoke("route", "set", "zh", "sensevoice-small")
    assert "missing" in invoke("models", "list", "--installed").out
    assert "Auxiliary size" not in invoke("models", "info", "SenseVoiceSmall").out
    vad = cache / "speech_fsmn_vad_zh-cn-16k-common-pytorch"
    vad.mkdir()
    (vad / "weights.bin").write_bytes(b"x" * 1024)
    assert "ready" in invoke("models", "list", "--installed").out
    summary = invoke("models", "info", "SenseVoiceSmall").out
    for text in (
        "iic/SenseVoiceSmall",
        "funasr",
        "modelscope",
        "zh, en",
        "900 MB",
        "2 GB",
        "Installed",
        "Cache path",
        "Disk size",
        "Auxiliary repos",
        "Auxiliary size   1 KB",
        "Routes",
        "ready",
    ):
        assert text in summary
    info = invoke("models", "info", "SenseVoiceSmall", "--json")["data"]
    assert info["aux_installed"] and info["aux_size_bytes"] == 1024


def test_backend_status_and_diagnostics(invoke, home, monkeypatch):
    python = venv_python_path(home.envs_dir / "funasr")
    python.parent.mkdir(parents=True)
    python.write_bytes(b"stub")
    monkeypatch.setenv("OPENAI_API_KEY", "dont-print-this")
    backend = invoke("backend", "list").out
    assert all(
        label in backend
        for label in (
            "BACKEND",
            "STATUS",
            "MODE",
            "ACCELERATOR",
            "SIZE",
            "DETAIL",
            "OPENAI_API_KEY",
            "configured",
            str(python),
            "4 B",
        )
    )
    assert "dont-print-this" not in backend
    hw = {
        "os": "Windows",
        "arch": "AMD64",
        "cpu_count": 8,
        "nvidia": {
            "available": True,
            "devices": [{"name": "RTX 4060", "memory_total_mb": 8192, "memory_free_mb": 4096}],
        },
    }
    monkeypatch.setattr(doctor, "probe_hardware", lambda: hw)
    monkeypatch.setattr(
        doctor,
        "probe_gpu_locks",
        lambda _: {
            "locked": True,
            "active_locks": [{"device_index": 0, "pid": 111}],
            "stale_locks": [],
        },
    )
    report = invoke("doctor", "--no-network").out
    for label in (
        f"asr-kit {__version__}",
        str(home.root),
        "Hardware",
        "RTX 4060",
        "Tools",
        "GPU Locks",
        "PID 111",
        "Backends",
        "Models",
        "Routing",
        "Update status",
        "Issues",
        "A GPU is busy",
    ):
        assert label in report
    doctor_json = invoke("doctor", "--json", "--no-network")
    assert set(doctor_json) == {"ok", "data", "warnings", "command"}
    assert set(doctor_json["data"]) == {
        "version",
        "schema_version",
        "home",
        "hardware",
        "tools",
        "gpu_locks",
        "backends",
        "models",
        "routing",
        "issues",
        "update_status",
        "update_available",
    }
    assert doctor_json["data"]["hardware"] == hw
    assert "dont-print-this" not in json.dumps(doctor_json)


def test_config_table_redacts_nested_values(invoke):
    save_user_config({"custom": {"password": "top secret phrase"}})
    view = invoke("config", "show").out
    assert "routing:\n  by_language:\n    zh:\n      engine: funasr" in view
    assert "secret phrase" not in view and "password: [redacted]" in view
    payload = invoke("config", "show", "--json")
    assert payload["data"]["custom"]["password"] == "[redacted]"


@pytest.mark.parametrize("available", [True, False])
def test_update_plan_and_check(invoke, monkeypatch, available):
    status = {
        "current": "0.1.0",
        "latest": "0.2.0" if available else "0.1.0",
        "enabled": True,
        "update_available": available,
        "from_cache": True,
    }
    command = "uv tool upgrade asr-kit"
    method = {"method": "uv-tool", "command": command, "argv": command.split()}
    detector = Mock(return_value=method)
    monkeypatch.setattr(cli, "detect_install_method", detector)
    monkeypatch.setattr(cli, "check_for_update", Mock(return_value=status))
    monkeypatch.setattr(cli, "perform_update", Mock(return_value={**status, **method}))
    assert invoke("update", "--check", "--json")["data"] == status
    detector.assert_not_called()
    for args in ([], ["--check"]):
        output = invoke("update", *args).out
        assert "Current 0.1.0" in output and f"Latest {status['latest']}" in output
        assert ("Update available" if available else "Up to date") in output
        assert "uv-tool" in output and "uv tool upgrade asr-kit" in output
        assert ("Run asr-kit update --yes" in output) == (available and not args)


@pytest.mark.parametrize(
    "args",
    [
        ("config", "show"),
        ("backend", "list"),
        ("models", "list"),
        ("models", "info", "tiny"),
        ("route", "show"),
        ("update", "--check"),
    ],
)
def test_human_text_and_json_are_separate(invoke, args):
    text = invoke(*args).out
    assert text.strip() and not text.lstrip().startswith(("[", "{"))
    assert invoke(*args, "--json")["ok"]
