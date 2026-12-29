from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from asr_kit import cli, setup_wizard
from asr_kit.config import DEFAULT_CONFIG, load_config, load_user_config, save_user_config
from asr_kit.errors import ConfigError


@pytest.fixture
def wizard(monkeypatch, home):
    installed = set()
    hardware = {
        "nvidia": {
            "available": True,
            "devices": [{"name": "RTX 4060", "memory_free_mb": 4096, "memory_total_mb": 8192}],
        },
    }
    install = Mock(side_effect=lambda name, **kwargs: {"backend": name, "installed": True})
    pull = Mock(side_effect=lambda name, **kwargs: {"alias": name})
    prompt = Mock(side_effect=AssertionError("unexpected prompt"))
    monkeypatch.setattr(cli, "probe_hardware", lambda: hardware)
    monkeypatch.setattr(
        cli,
        "resolve_backend_runtime",
        lambda name, **kwargs: object() if name in installed else None,
    )
    monkeypatch.setattr(cli, "install_backend", install)
    monkeypatch.setattr(cli, "pull_model", pull)
    monkeypatch.setattr("builtins.input", prompt)
    streams = SimpleNamespace(stdin=Mock(), stdout=Mock())
    streams.stdin.isatty.return_value = streams.stdout.isatty.return_value = True
    monkeypatch.setattr(setup_wizard, "sys", streams)
    return SimpleNamespace(
        streams=streams,
        installed=installed,
        hardware=hardware,
        install=install,
        pull=pull,
        prompt=prompt,
    )


@pytest.mark.parametrize("cuda", [True, False])
def test_four_steps_default_enter(invoke, wizard, cuda):
    if not cuda:
        wizard.hardware["nvidia"] = {"available": False}
    wizard.prompt.side_effect = [""] * 7
    output = invoke("setup").out
    for step in range(1, 5):
        assert f"Step {step}/4" in output
    for description in (
        "1) default           Auto-failover (ModelScope → Hugging Face → hf-mirror)",
        "2) hf-mirror         Prefer hf-mirror.com (fast in China)",
        "3) custom URL        Private HTTP/HTTPS Hugging Face mirror",
        "4) huggingface (hf)  Prefer huggingface.co directly",
        "5) modelscope        Prefer ModelScope first",
        "Enter keeps default.",
    ):
        assert description in output
    assert ("RTX 4060" if cuda else "CPU only") in output
    assert "Setup complete" in output and "Uncached" in output
    assert "Download selected default models now? [y/N]" in wizard.prompt.call_args.args[0]
    assert [call.args[0] for call in wizard.install.call_args_list] == ["faster-whisper", "funasr"]
    for call in wizard.install.call_args_list:
        assert call.kwargs["accelerator"] == ("cuda" if cuda else "cpu")
    wizard.pull.assert_not_called()
    assert load_config()["routing"] == DEFAULT_CONFIG["routing"]
    assert load_user_config()["mirror"] == "default"


@pytest.mark.parametrize("choice,mirror", [("4", "huggingface"), ("hf", "hf"), ("5", "modelscope")])
def test_setup_named_sources(invoke, wizard, choice, mirror):
    assert invoke("setup", "--json", "--mirror", mirror)["data"]["mirror"] == mirror
    wizard.prompt.side_effect = ["", "", choice, "", "", "", "y"]
    invoke("setup")
    assert load_user_config()["mirror"] == mirror
    assert wizard.install.call_args.kwargs["mirror"] == "default"
    assert wizard.pull.call_args.kwargs["mirror"] == mirror


def test_select_mirror_models_privacy_and_download(invoke, wizard):
    save_user_config({"beam_size": 7, "routing": {"lid_clip_sec": 17}})
    wizard.prompt.side_effect = ["", "cpu", "2", "2", "3", "2", "Y"]
    output = invoke("setup").out
    assert "Downloaded" in output and "sensevoice-small" in output
    assert wizard.install.call_args.kwargs["accelerator"] == "cpu"
    assert [call.args[0] for call in wizard.pull.call_args_list] == ["sensevoice-small", "medium"]
    assert all(call.kwargs["mirror"] == "hf-mirror" for call in wizard.pull.call_args_list)
    assert load_user_config() == {
        "beam_size": 7,
        "mirror": "hf-mirror",
        "routing": {
            "lid_clip_sec": 17,
            "by_language": {
                "zh": {"engine": "funasr", "model": "sensevoice-small"},
                "default": {"engine": "faster-whisper", "model": "medium"},
            },
            "fallback_chain": ["faster-whisper", "funasr"],
        },
    }


def test_already_installed_skips_install_step_and_keeps_preferences(invoke, wizard, home):
    wizard.installed.update(["faster-whisper", "funasr"])
    save_user_config(
        {
            "mirror": "hf-mirror",
            "routing": {
                "by_language": {"zh": {"model": "sensevoice-small"}, "default": {"model": "small"}},
                "fallback_chain": ["funasr", "faster-whisper"],
            },
        }
    )
    cached = home.models_dir / "huggingface" / "hub" / "models--Systran--faster-whisper-small"
    cached.mkdir(parents=True)
    (home.models_dir / "modelscope" / "iic" / "SenseVoiceSmall").mkdir(parents=True)
    wizard.prompt.side_effect = ["", "", "", "", "yes"]
    output = invoke("setup").out
    wizard.install.assert_not_called()
    assert "All selected backends are installed" in output and "Step 4/4" in output
    assert wizard.prompt.call_count == 5
    assert wizard.pull.call_count == 1 and wizard.pull.call_args.args[0] == "sensevoice-small"
    assert wizard.pull.call_args.kwargs["mirror"] == "hf-mirror"
    assert load_config()["routing"]["fallback_chain"] == ["funasr", "faster-whisper"]


def test_skip_one_backend_offer_whisper_and_deduplicate(invoke, wizard):
    wizard.prompt.side_effect = [
        "unknown",
        "faster-whisper",
        "bad",
        "cpu",
        "3",
        "https://hf.example",
        "1",
        "1",
        "2",
        "y",
    ]
    output = invoke("setup").out
    assert "Choose from" in output and "Choose one of" in output
    wizard.install.assert_called_once()
    assert wizard.install.call_args.args[0] == "faster-whisper"
    assert wizard.install.call_args.kwargs["mirror"] == "default"
    wizard.pull.assert_called_once()
    assert wizard.pull.call_args.kwargs["mirror"] == "https://hf.example"
    rules = load_user_config()["routing"]["by_language"]
    assert (
        rules["zh"]
        == rules["default"]
        == {"engine": "faster-whisper", "model": "large-v3-turbo-ct2"}
    )


def test_funasr_only_and_skip_install(invoke, wizard):
    wizard.installed.add("funasr")
    wizard.prompt.side_effect = ["none", "1", "1", "1", "1", ""]
    output = invoke("setup").out
    assert "sensevoice-small" in output
    assert load_config()["routing"]["by_language"]["default"]["model"] == "sensevoice-small"
    wizard.install.assert_not_called()
    wizard.pull.assert_not_called()


@pytest.mark.parametrize("exc", [KeyboardInterrupt(), EOFError()])
def test_cancellation_at_last_prompt_is_side_effect_free(invoke, wizard, home, exc):
    save_user_config({"beam_size": 7})
    before = home.config_file.read_bytes()
    wizard.prompt.side_effect = ["", "cuda", "2", "2", "3", "2", exc]
    output = invoke("setup", code=2)
    assert "SETUP_CANCELLED" in output.err and "No changes made" in output.err
    assert home.config_file.read_bytes() == before
    wizard.install.assert_not_called()
    wizard.pull.assert_not_called()


@pytest.mark.parametrize(("stdin", "stdout"), [(False, True), (True, False), (False, False)])
def test_redirected_streams_only_plan(invoke, wizard, home, stdin, stdout):
    wizard.streams.stdin.isatty.return_value = stdin
    wizard.streams.stdout.isatty.return_value = stdout
    output = invoke("setup", "--mirror", "hf-mirror", "--pull-models").out
    assert "Setup plan" in output and "--yes" in output and "To download" in output
    wizard.prompt.assert_not_called()
    wizard.install.assert_not_called()
    wizard.pull.assert_not_called()
    assert not home.config_file.exists()


def test_automated_preview_then_apply_explicit_config(invoke, wizard, home, tmp_path):
    wizard.installed.add("funasr")
    other = tmp_path / "custom.json"
    args = [
        "setup",
        "--mirror",
        "hf-mirror",
        "--zh-model",
        "SenseVoiceSmall",
        "--default-model",
        "medium",
        "--local-only",
        "--pull-models",
        "--config",
        other,
        "--json",
    ]
    preview = invoke(*args)
    plan = preview["data"]
    assert set(plan) >= {
        "backends",
        "accelerator",
        "missing",
        "executed",
        "hardware",
        "mirror",
        "routing",
        "models_to_pull",
    }
    assert plan["backends"] == ["faster-whisper", "funasr"]
    assert plan["missing"] == ["faster-whisper"] and plan["accelerator"] == "cuda"
    assert plan["routing"]["by_language"]["zh"]["model"] == "sensevoice-small"
    assert plan["routing"]["fallback_chain"] == ["faster-whisper", "funasr"]
    assert plan["models_to_pull"] == ["sensevoice-small", "medium"]
    assert not plan["executed"] and "--yes" in preview["next_action"]
    assert not other.exists()
    wizard.install.assert_not_called()
    wizard.pull.assert_not_called()
    result = invoke(*args, "--yes")["data"]
    assert result["executed"] and result["installed"][0]["backend"] == "faster-whisper"
    assert [row["alias"] for row in result["pulled"]] == plan["models_to_pull"]
    assert all(call.kwargs["mirror"] == "hf-mirror" for call in wizard.pull.call_args_list)
    assert load_config(other)["routing"] == plan["routing"]
    assert load_user_config(other)["mirror"] == "hf-mirror"
    assert not home.config_file.exists()
    wizard.install.assert_called_once()
    wizard.prompt.assert_not_called()


def test_yes_configures_when_nothing_to_install(invoke, wizard, home):
    wizard.installed.update(["faster-whisper", "funasr"])
    output = invoke("setup", "--yes", "--default-model", "base", "--local-only").out
    assert "Setup complete" in output
    assert load_config()["routing"]["by_language"]["default"]["model"] == "base"
    assert set(load_user_config()) == {"routing"}
    wizard.install.assert_not_called()
    wizard.prompt.assert_not_called()
    wizard.pull.assert_not_called()


def test_skip_cached_and_unavailable_models(invoke, wizard, home):
    wizard.installed.add("faster-whisper")
    cache = home.models_dir / "huggingface" / "hub" / "models--Systran--faster-whisper-tiny"
    cache.mkdir(parents=True)
    args = ["setup", "--backends", "faster-whisper", "--default-model", "tiny", "--pull-models"]
    result = invoke(*args, "--json", "--yes")["data"]
    assert result["models_to_pull"] == []
    assert not any(key in load_user_config() for key in ("device", "mirror", "update"))
    wizard.install.assert_not_called()
    wizard.pull.assert_not_called()
    wizard.prompt.assert_not_called()


def test_custom_repo_uses_route_engine_and_cloud_warning(invoke, wizard):
    invoke("route", "set", "zh", "org/custom", "--engine", "funasr")
    invoke("route", "set", "default", "special", "--engine", "cloud-asr")
    result = invoke("setup", "--yes", "--json", "--local-only", "--pull-models")
    assert result["data"]["models_to_pull"] == ["org/custom"]
    assert result["warnings"] and "default" in result["warnings"][0]
    assert wizard.pull.call_args.kwargs["engine"] == "funasr"


@pytest.mark.parametrize(
    "args",
    [
        ["--mirror", "ftp://invalid"],
        ["--zh-model", "unknown"],
        ["--default-model", ""],
    ],
)
def test_validate_before_install(invoke, wizard, home, args):
    invoke("setup", "--yes", "--json", *args, code=2)
    assert not home.config_file.exists()
    wizard.install.assert_not_called()
    wizard.pull.assert_not_called()


def test_failed_download_does_not_partially_write_config(invoke, wizard, home):
    save_user_config({"device_index": 2})
    before = home.config_file.read_bytes()
    wizard.pull.side_effect = ConfigError("no disk space")
    invoke("setup", "--yes", "--mirror", "hf-mirror", "--pull-models", "--json", code=2)
    assert home.config_file.read_bytes() == before


def test_explicit_wizard_flags_do_not_ask_again(invoke, wizard):
    wizard.installed.update(["funasr", "faster-whisper"])
    wizard.prompt.side_effect = ["2"]
    output = invoke(
        "setup",
        "--zh-model",
        "sensevoice-small",
        "--default-model",
        "small",
        "--local-only",
        "--pull-models",
    ).out
    assert "Step 4/4" in output and "Downloaded" in output
    wizard.prompt.assert_called_once()
    assert [call.args[0] for call in wizard.pull.call_args_list] == ["sensevoice-small", "small"]
    assert load_config()["routing"]["fallback_chain"] == ["faster-whisper", "funasr"]


def test_no_local_backend_and_no_download_prompts(invoke, wizard):
    wizard.prompt.side_effect = ["none", "", "2"]
    output = invoke("setup").out
    assert "No local backend selected" in output and "No downloads needed" in output
    wizard.install.assert_not_called()
    wizard.pull.assert_not_called()


def test_package_only_mirror_preserves_setup_contract(invoke, wizard):
    save_user_config({"mirror": "hf-mirror"})
    result = invoke("setup", "--yes", "--mirror", "tuna", "--pull-models", "--json")["data"]
    assert result["mirror"] == "tuna" and result["model_mirror"] == "hf-mirror"
    assert wizard.install.call_args.kwargs["mirror"] == "tuna"
    assert wizard.pull.call_args.kwargs["mirror"] == "hf-mirror"
    assert load_user_config() == {"mirror": "hf-mirror"}


def test_interrupted_install_keeps_configuration_intact(invoke, wizard, home):
    wizard.install.side_effect = KeyboardInterrupt()
    result = invoke("setup", "--yes", "--zh-model", "sensevoice-small", "--json", code=2)
    assert result["error"]["code"] == "SETUP_CANCELLED"
    assert not home.config_file.exists()
    wizard.pull.assert_not_called()
