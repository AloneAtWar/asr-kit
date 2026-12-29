import json
import os
import sys
from pathlib import Path

import pytest

from asr_kit.config import (
    DEFAULT_CONFIG,
    HomePaths,
    get_config_value,
    load_config,
    load_structured_file,
    load_user_config,
    reset_user_config,
    resolve_home_dir,
    save_user_config,
    set_config_value,
    unknown_config_key_warning,
)
from asr_kit.errors import ConfigError


@pytest.fixture(autouse=True)
def isolate_config(tmp_path, monkeypatch):
    for name in os.environ.copy():
        if name.startswith("ASR_KIT_"):
            monkeypatch.delenv(name)
    monkeypatch.setenv("ASR_KIT_HOME", str(tmp_path / "asr"))


@pytest.mark.parametrize(
    ("platform", "base_name"),
    [("win32", "LOCALAPPDATA"), ("linux", "XDG_DATA_HOME"), ("darwin", "XDG_DATA_HOME")],
)
def test_home_precedence(tmp_path, monkeypatch, platform, base_name):
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "LOCALAPPDATA"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "XDG_DATA_HOME"))
    assert resolve_home_dir() == tmp_path / "asr"
    monkeypatch.delenv("ASR_KIT_HOME")
    assert resolve_home_dir() == tmp_path / base_name / "asr-kit"
    monkeypatch.delenv(base_name)
    assert resolve_home_dir() == Path.home() / ".asr-kit"


@pytest.mark.parametrize(
    "key",
    [
        "device",
        "update",
        "update.enabled",
        "engines.cloud-asr.base_url",
        "routing.lid_clip_sec",
        "model_aliases",
        "model_aliases.name.repo_id",
        "engines.funasr.custom.foo",
        "engines.faster-whisper.batch",
        "engines.cloud-asr.arbitrary",
        "routing.by_language.nl",
        "routing.by_language.es.model",
        "routing.by_language.fr.engine",
    ],
)
def test_known_and_extensible_config_keys(key):
    assert unknown_config_key_warning(key) is None


def test_unknown_config_keys_with_and_without_suggestions():
    assert (
        unknown_config_key_warning("devcie")
        == "Unknown config key 'devcie' (did you mean 'device'?)"
    )
    assert "'routing.by_language.zh.engine'?" in unknown_config_key_warning(
        "routing.by_language.zh.engien"
    )
    assert unknown_config_key_warning("engines.typo.anything")
    assert unknown_config_key_warning("xyz") == (
        "Unknown config key 'xyz'. Run 'asr-kit config show' to list supported keys."
    )


def test_paths_and_defaults_do_not_create_files(tmp_path):
    paths = HomePaths()
    root = tmp_path / "asr"
    assert paths.root == root
    assert paths.config_file == root / "config.yaml"
    assert paths.cache_dir == root / "cache"
    assert paths.locks_dir == root / "locks"
    assert paths.models_dir == root / "models"
    assert paths.envs_dir == root / "envs"
    assert paths.update_cache_file.parent == paths.cache_dir
    config = load_config()
    assert config == DEFAULT_CONFIG
    assert config["formats"] == ["json", "srt"]
    assert config["routing"]["by_language"] == {
        "zh": {"engine": "funasr", "model": "paraformer-zh"},
        "default": {"engine": "faster-whisper", "model": "large-v3-turbo-ct2"},
    }
    assert config["routing"]["fallback_chain"] == ["faster-whisper", "funasr", "cloud-asr"]
    assert config["engines"] == {
        "faster-whisper": {},
        "funasr": {},
        "cloud-asr": {
            "base_url": "https://api.openai.com/v1",
            "api_key_env": "OPENAI_API_KEY",
            "model": "whisper-1",
        },
    }
    config["formats"].clear()
    config["engines"]["funasr"]["device"] = "cuda"
    assert load_config()["formats"] == ["json", "srt"]
    assert load_config()["engines"]["funasr"] == {}
    assert not root.exists()


@pytest.mark.parametrize("ext", ["yaml", "yml", "json"])
def test_layers_and_nested_merges(tmp_path, monkeypatch, ext):
    user = {"device": "cpu", "update": {"enabled": False, "ttl_hours": 5}, "formats": ["txt"]}
    path = HomePaths().root / f"config.{ext}"
    save_user_config(user, path)
    assert HomePaths().config_file == path
    assert load_config()["device"] == "cpu"
    custom = tmp_path / "experiment.json"
    custom.write_text('{"device":"cuda","update":{"ttl_hours": 6}}', encoding="utf-8")
    assert load_config(custom)["device"] == "cuda"
    monkeypatch.setenv("ASR_KIT_DEVICE", "auto")
    monkeypatch.setenv("ASR_KIT_UPDATE__TTL_HOURS", "7")
    assert load_config(custom)["device"] == "auto"
    cli = {"device": "chosen", "update": {"timeout_sec": 0.2}, "formats": None}
    config = load_config(custom, cli_overrides=cli)
    assert config["device"] == "chosen"
    assert config["formats"] == ["txt"]
    assert config["update"] == {
        "enabled": False,
        "ttl_hours": 7,
        "timeout_sec": 0.2,
        "repo": "AloneAtWar/asr-kit",
    }
    assert load_user_config() == user


def test_nested_cli_none_inherits_defaults_files_and_env(monkeypatch):
    save_user_config({"routing": {"by_language": {"zh": {"model": "custom"}}}})
    monkeypatch.setenv("ASR_KIT_UPDATE__ENABLED", "false")
    cli = {
        "update": {"enabled": None, "ttl_hours": 0},
        "routing": {"by_language": {"zh": {"model": None, "engine": None}}},
        "engines": {"funasr": {"options": {"unset": None, "enabled": False}}},
    }
    config = load_config(cli_overrides=cli)
    assert config["update"]["enabled"] is False
    assert config["update"]["ttl_hours"] == 0
    assert config["routing"]["by_language"]["zh"] == {"engine": "funasr", "model": "custom"}
    assert config["engines"]["funasr"]["options"] == {"enabled": False}
    assert cli["engines"]["funasr"]["options"] == {"unset": None, "enabled": False}


@pytest.mark.parametrize("raw", ["1", "true", " YES ", "On"])
def test_no_update_check_precedence(monkeypatch, raw):
    monkeypatch.setenv("ASR_KIT_UPDATE_ENABLED", "true")
    monkeypatch.setenv("ASR_KIT_NO_UPDATE_CHECK", raw)
    assert load_config()["update"]["enabled"] is False
    assert load_config(cli_overrides={"update": {"enabled": None}})["update"]["enabled"] is False
    assert load_config(cli_overrides={"update": {"enabled": True}})["update"]["enabled"] is True


@pytest.mark.parametrize("raw", ["0", "false", "NO", "off"])
def test_false_no_update_check_preserves_previous_setting(monkeypatch, raw):
    monkeypatch.setenv("ASR_KIT_NO_UPDATE_CHECK", raw)
    assert load_config()["update"]["enabled"] is True
    save_user_config({"update": {"enabled": False}})
    assert load_config()["update"]["enabled"] is False


def test_typed_env_overrides(monkeypatch):
    for suffix, raw in {
        "BATCH_SIZE": "16",
        "DEVICE_INDEX": "2",
        "COMPUTE_TYPE": "float16",
        "VAD_FILTER": "0",
        "FORMATS": "json, txt",
        "UPDATE_ENABLED": "no",
        "RETRY__BASE_DELAY_SEC": "0.25",
        "ROUTING__BY_LANGUAGE__ZH__MODEL": "tiny",
        "ROUTING__FALLBACK_CHAIN": '["funasr"]',
        "ENGINES__CLOUD_ASR__MODEL": "custom",
    }.items():
        monkeypatch.setenv(f"ASR_KIT_{suffix}", raw)
    cfg = load_config()
    assert cfg["batch_size"] == 16
    assert cfg["device_index"] == 2
    assert cfg["compute_type"] == "float16"
    assert cfg["vad_filter"] is False
    assert cfg["formats"] == ["json", "txt"]
    assert cfg["update"]["enabled"] is False
    assert cfg["retry"]["base_delay_sec"] == 0.25
    assert cfg["routing"]["by_language"]["zh"]["model"] == "tiny"
    assert cfg["routing"]["fallback_chain"] == ["funasr"]
    assert cfg["engines"]["cloud-asr"]["model"] == "custom"
    assert "home" not in cfg
    monkeypatch.setenv("ASR_KIT_BATCH_SIZE", "auto")
    monkeypatch.setenv("ASR_KIT_VAD_FILTER", "ON")
    assert load_config()["batch_size"] == "auto"
    assert load_config()["vad_filter"] is True


@pytest.mark.parametrize(
    "name", ["ASR_KIT_DEVICE_INDEX", "ASR_KIT_VAD_FILTER", "ASR_KIT_NO_UPDATE_CHECK"]
)
def test_invalid_env_has_structured_error(monkeypatch, name):
    monkeypatch.setenv(name, "oops")
    with pytest.raises(ConfigError, match=name):
        load_config()


@pytest.mark.parametrize("raw", ["json,,srt", "[1, 2]", "[broken"])
def test_invalid_env_lists(monkeypatch, raw):
    monkeypatch.setenv("ASR_KIT_FORMATS", raw)
    with pytest.raises(ConfigError, match="ASR_KIT_FORMATS"):
        load_config()


@pytest.mark.parametrize("no_yaml", [True, False])
def test_yaml_subset_and_round_trip(no_yaml, monkeypatch, tmp_path):
    if no_yaml:
        monkeypatch.setitem(sys.modules, "yaml", None)
    path = tmp_path / "input.yml"
    path.write_text(
        "\ufeff---\n# hello\n"
        "device: 'cuda:0'\nbeam_size: 3 # inline\nvad_filter: false\n"
        "formats: [json, \"srt\", 'txt']\n"
        "routing:\n  fallback_chain:\n    - funasr\n    - faster-whisper\n"
        "  lid_clip_sec: 4\n"
        'engines:\n  funasr:\n    model: "汉字 # value" # trailing comment\n'
        "    path: 'C:\\audio\\file.wav'\n"
        "retry:\n  base_delay_sec: 0.5\n"
        "custom:\n- true\n- null\n- 'a,b'\n"
        'other: "one \\"two\\" # three"\n',
        encoding="utf-8",
    )
    expected = {
        "device": "cuda:0",
        "beam_size": 3,
        "vad_filter": False,
        "formats": ["json", "srt", "txt"],
        "routing": {"fallback_chain": ["funasr", "faster-whisper"], "lid_clip_sec": 4},
        "engines": {"funasr": {"model": "汉字 # value", "path": r"C:\audio\file.wav"}},
        "retry": {"base_delay_sec": 0.5},
        "custom": [True, None, "a,b"],
        "other": 'one "two" # three',
    }
    assert load_structured_file(path) == expected
    saved = save_user_config(expected)
    assert load_user_config() == expected
    if no_yaml:
        assert json.loads(saved.read_bytes()) == expected


@pytest.mark.parametrize(
    "bad",
    [
        "device: [cpu",
        "a: 1\n   b: 2",
        "a: |\n  text",
        "a: 'open",
        "a:\n\tb: true",
        "formats:\n  - key: value",
        "a: &anchor 2",
        "missing colon",
    ],
)
def test_stdlib_fallback_rejects_unsupported_yaml(tmp_path, monkeypatch, bad):
    monkeypatch.setitem(sys.modules, "yaml", None)
    path = tmp_path / "bad.yaml"
    path.write_text(bad, encoding="utf-8")
    with pytest.raises(ConfigError) as error:
        load_config(path)
    assert error.value.code == "INVALID_CONFIG_FORMAT"
    assert "asr-kit[yaml]" in error.value.suggested_action


def test_file_errors_and_empty_yaml(tmp_path):
    path = tmp_path / "missing.yaml"
    with pytest.raises(ConfigError) as error:
        load_config(path)
    assert error.value.code == "CONFIG_FILE_NOT_FOUND"
    path.write_text("# only a comment", encoding="utf-8")
    assert load_config(path) == DEFAULT_CONFIG
    for name, text in [("test.yaml", "bad: ["), ("test.json", "[]"), ("test.json", "broken")]:
        path = tmp_path / name
        path.write_text(text, encoding="utf-8")
        with pytest.raises(ConfigError) as error:
            load_config(path)
        assert error.value.code == "INVALID_CONFIG_FORMAT"


def test_directory_is_neither_config_nor_reset_target(tmp_path):
    with pytest.raises(ConfigError) as error:
        load_config(tmp_path)
    assert error.value.code == "CONFIG_READ_ERROR"
    with pytest.raises(ConfigError) as error:
        reset_user_config(path=tmp_path)
    assert error.value.code == "CONFIG_WRITE_ERROR"
    assert tmp_path.is_dir()


def test_set_get_reset_user_overrides():
    config = load_user_config()
    set_config_value(config, "routing.by_language.zh.model", "custom")
    set_config_value(config, "update.enabled", False)
    set_config_value(config, "update.ttl_hours", 3)
    assert get_config_value(config, "update.enabled") is False
    assert get_config_value(config, "update.enabled.extra", "missing") == "missing"
    with pytest.raises(ConfigError):
        set_config_value(config, "update.enabled.extra", 1)
    with pytest.raises(ConfigError):
        set_config_value(config, "update..extra", 1)
    path = save_user_config(config)
    assert load_user_config() == config
    assert get_config_value(load_config(), "routing.by_language.zh.model") == "custom"
    reset_user_config("routing.by_language.zh.model")
    reset_user_config("update.enabled")
    reset_user_config("update.enabled")
    reset_user_config("missing.key")
    assert load_user_config() == {"update": {"ttl_hours": 3}}
    assert get_config_value(load_config(), "routing.by_language.zh.model") == "paraformer-zh"
    reset_user_config()
    assert not path.exists()
    assert load_config() == DEFAULT_CONFIG
    reset_user_config()


def test_failed_atomic_save_preserves_previous_config(monkeypatch):
    path = save_user_config({"device": "cpu"})
    old = path.read_bytes()

    def replace(src, dst):
        assert Path(src).suffix == ".tmp"
        assert Path(src).parent == path.parent
        assert dst == path
        raise PermissionError("busy")

    monkeypatch.setattr(os, "replace", replace)
    with pytest.raises(ConfigError) as error:
        save_user_config({"device": "auto"})
    assert error.value.code == "CONFIG_WRITE_ERROR"
    assert path.read_bytes() == old
    assert list(path.parent.iterdir()) == [path]
