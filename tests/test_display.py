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


def test_models_path_and_uncached_hint(invoke, home):
    assert invoke("models", "path").out == f"{home.models_dir}\n"
    paths = invoke("--json", "models", "path")
    assert paths["command"] == "models path" and not paths["warnings"]
    assert paths["data"] == {
        "models_dir": str(home.models_dir),
        "huggingface_dir": str(home.models_dir / "huggingface"),
        "modelscope_dir": str(home.models_dir / "modelscope"),
        "home_dir": str(home.root),
    }
    assert not home.models_dir.exists()
    for flags in ([], ["--installed"], ["--available"]):
        footer = invoke("models", "list", *flags).out.splitlines()[-2:]
        assert footer[0] == f"Model cache  {home.models_dir}  (set ASR_KIT_HOME to change root)"
        assert footer[1].startswith("Tip:")
    hint = invoke("models", "info", "tiny").out
    assert f"Cache path       - (downloads to {home.models_dir})" in hint
    assert invoke("models", "info", "tiny", "--json")["data"]["cache_path"] is None


@pytest.mark.parametrize("machine", [True, False])
def test_models_rm_summary_and_active_routes(invoke, home, machine):
    hub = home.models_dir / "huggingface" / "hub"
    for name in ("paraformer-zh", "ct-punc", "fsmn-vad"):
        repo = hub / f"models--funasr--{name}"
        repo.mkdir(parents=True)
        (repo / "weights").write_bytes(b"x" * 1024)
    invoke("route", "set", "ja", "paraformer-zh")
    flags = ["--json"] if machine else []
    result = invoke("models", "rm", "paraformer-zh", *flags)
    if machine:
        assert result["data"]["removed_aux"] == ["funasr/fsmn-vad", "funasr/ct-punc"]
        assert result["data"]["reclaimed_bytes"] == 3072
        (warning,) = result["warnings"]
    else:
        assert "Removed paraformer-zh (reclaimed 3 KB" in result.out
        assert "removed unused aux funasr/fsmn-vad, funasr/ct-punc" in result.out
        assert "pruned" not in result.out
        warning = result.err
        assert warning.startswith("[WARNING] ")
    assert "active route(s): zh, ja." in warning and "asr-kit route set <lang> <model>" in warning
    missing = invoke("models", "rm", "paraformer-zh", *flags)
    if machine:
        assert not missing["warnings"] and not missing["data"]["removed"]
    else:
        assert missing.out.strip() == "Model paraformer-zh is not installed." and not missing.err


def test_remove_bare_repo_warns_for_alias_on_actual_hub(invoke, home):
    (home.models_dir / "modelscope" / "custom" / "voice").mkdir(parents=True)
    save_user_config(
        {"model_aliases": {"meeting": {"repo_id": "custom/voice", "source": "modelscope"}}}
    )
    invoke("route", "set", "zh", "meeting")
    receipt = invoke("models", "rm", "custom/voice", "--json")
    assert receipt["data"]["removed"]
    assert "active route(s): zh." in receipt["warnings"][0]


def test_removal_summaries(invoke):
    assert invoke("backend", "uninstall", "funasr").out == "Backend funasr is not installed.\n"
    receipt = {"removed": True, "alias": "tiny", "reclaimed_bytes": 0, "pruned_blobs": 0}
    assert display.model_removed(receipt) == "Removed tiny (reclaimed 0 B)"
    assert "pruned 1 shared blob)" in display.model_removed({**receipt, "pruned_blobs": 1})
    assert "pruned 12 shared blobs)" in display.model_removed({**receipt, "pruned_blobs": 12})


def test_catalog_sections_filters_and_unchanged_rows(invoke, home):
    first = invoke("models", "list").out
    assert "Installed Models (0)\n(none installed yet)" in first
    assert "Available to Download (9)" in first and "asr-kit route show" in first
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
    assert len(rows) == 9 and cached[0]["size_bytes"] == 4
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
    installed = invoke("models", "list", "--installed").out
    assert "ready" in installed and "0 B (+1 KB aux)" in installed
    summary = invoke("models", "info", "SenseVoiceSmall").out
    assert "downloads to" not in summary
    assert f"Cache path       {cache / 'SenseVoiceSmall'}" in summary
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
    assert "Models  0 cached  ·  0 B" in report and "Upgrade          " not in report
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
    cache = home.models_dir / "huggingface" / "hub"
    for model in ("tiny", "base"):
        (cache / f"models--Systran--faster-whisper-{model}").mkdir(parents=True)
    status = {
        "current": __version__,
        "latest": "0.2.0",
        "update_available": True,
        "upgrade_cmd": "asr-kit update --yes",
        "release_url": "https://example.test/",
    }
    monkeypatch.setattr(doctor, "check_for_update", Mock(return_value=status))
    report = invoke("doctor", "--no-network").out
    assert "Models  2 cached (base, tiny)  ·  0 B" in report
    assert "Upgrade          asr-kit update" in report.splitlines() and "--yes" not in report
    assert invoke("doctor", "--no-network", "--json")["data"]["update_status"] == status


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
        assert "Install method   uv-tool" in output
        assert ("Upgrade          uv tool upgrade asr-kit" in output) is available
        assert ("Run asr-kit update --yes" in output) == (available and not args)


@pytest.mark.parametrize("state", [{"enabled": False}, {"latest": "0.1.3"}, {"latest": None}])
def test_no_upgrade_command_when_unavailable(state):
    status = {**state, "method": "pip", "upgrade_cmd": "asr-kit update --yes"}
    view = display.update(status, upgrade_hint="asr-kit update")
    assert "Install method   pip" in view and "Upgrade" not in view
    done = display.update({**status, "executed": True, "command": "upgrade asr-kit"})
    assert "Upgrade completed" in done and "Upgrade          upgrade asr-kit" in done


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
