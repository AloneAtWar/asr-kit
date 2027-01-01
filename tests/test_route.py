import json

import pytest

from asr_kit.backends import venv_python_path
from asr_kit.config import DEFAULT_CONFIG, load_config, load_user_config, save_user_config
from asr_kit.engines import FasterWhisperEngine, FunASREngine


def test_route_and_catalog_use_complete_hf_set(invoke, home):
    cache = home.models_dir / "huggingface" / "hub"
    for repo in ("funasr--paraformer-zh", "funasr--fsmn-vad"):
        (cache / f"models--{repo}").mkdir(parents=True)
    assert not invoke("route", "show", "--json")["data"]["routes"][0]["model_cached"]
    (cache / "models--funasr--ct-punc").mkdir()
    assert not invoke("route", "show", "--json")["data"]["routes"][0]["model_cached"]
    (cache / "models--funasr--fa-zh").mkdir()
    assert invoke("route", "show", "--json")["data"]["routes"][0]["model_cached"]
    assert "cached" in next(
        line for line in invoke("route", "show").out.splitlines() if line.startswith("zh")
    )
    summary = invoke("models", "info", "paraformer-zh").out
    assert "huggingface" in summary and "funasr/ct-punc" in summary
    assert "Routes           zh" in summary
    installed = invoke("models", "list", "--installed").out
    row = next(line for line in installed.splitlines() if line.startswith("paraformer-zh"))
    assert "zh" in row.split() and "ready" in row


def test_show_effective_routes_and_availability(invoke, home, monkeypatch):
    python = venv_python_path(home.envs_dir / "funasr")
    python.parent.mkdir(parents=True)
    python.touch()
    monkeypatch.setattr(FasterWhisperEngine, "is_available", lambda self: False)
    invoke("route", "set", "zh", "SenseVoiceSmall")
    invoke("config", "set", "routing.lid_clip_sec", "12")
    cache = home.models_dir / "modelscope" / "iic"
    (cache / "SenseVoiceSmall").mkdir(parents=True)
    result = invoke("--json", "route", "show")
    assert result["command"] == "route show"
    report = result["data"]
    assert (
        report["by_language"]
        == invoke("config", "show", "--json")["data"]["routing"]["by_language"]
    )
    assert report["lid_clip_sec"] == 12
    assert report["fallback_chain"] == ["faster-whisper", "funasr", "cloud-asr"]
    assert report["routes"][0] == {
        "language": "zh",
        "engine": "funasr",
        "model": "sensevoice-small",
        "backend_installed": True,
        "model_cached": False,
    }
    assert not report["routes"][1]["backend_installed"]
    (cache / "speech_fsmn_vad_zh-cn-16k-common-pytorch").mkdir()
    assert invoke("route", "--json", "show")["data"]["routes"][0]["model_cached"]
    output = invoke("route", "show").out
    assert all(
        s in output
        for s in (
            "LANGUAGE",
            "MODEL CACHE",
            "BACKEND",
            "installed",
            "cached",
            "missing",
            "LID clip",
            "12 s",
            "Fallback chain",
            "sensevoice-small",
            "large-v3-turbo-ct2",
        )
    )


@pytest.mark.parametrize(
    ("field", "value"),
    [("model", "unknown"), ("model", "medium"), ("engine", "unknown")],
)
def test_show_identifies_invalid_route_without_hiding_others(invoke, monkeypatch, field, value):
    monkeypatch.setattr(FunASREngine, "is_available", lambda self: True)
    invoke("config", "set", f"routing.by_language.zh.{field}", value)

    output = invoke("route", "show").out
    assert value in output and "invalid" in output and "large-v3-turbo-ct2" in output
    report = invoke("route", "show", "--json")["data"]
    rows = {row["language"]: row for row in report["routes"]}
    assert rows["zh"][field] == report["by_language"]["zh"][field] == value
    assert rows["zh"]["valid"] is False and rows["zh"]["invalid_field"] == field
    assert rows["zh"]["backend_installed"] is (field == "model")
    assert rows["zh"]["model_cached"] is False
    assert rows["default"]["model"] == "large-v3-turbo-ct2"
    assert rows["default"].get("valid", True)


@pytest.mark.parametrize(
    ("raw", "lang", "model", "engine", "alias"),
    [
        ("zh-CN", "zh", "SenseVoiceSmall", "funasr", "sensevoice-small"),
        ("cmn", "zh", "paraformer-zh", "funasr", "paraformer-zh"),
        (" DEFAULT ", "default", "large-v3", "faster-whisper", "large-v3"),
        ("en-US", "en", "large-v3-turbo", "faster-whisper", "large-v3-turbo-ct2"),
        ("ja", "ja", "small", "faster-whisper", "small"),
        ("ko_KR", "ko", "org/other", "faster-whisper", "org/other"),
    ],
)
def test_set_normalizes_and_infers_engine(invoke, home, raw, lang, model, engine, alias):
    result = invoke("route", "set", raw, model, "--json")
    assert result["data"] == {
        "language": lang,
        "engine": engine,
        "model": alias,
        "path": str(home.config_file),
    }
    assert load_user_config() == {
        "routing": {"by_language": {lang: {"engine": engine, "model": alias}}}
    }
    assert load_config()["routing"]["by_language"][lang]["model"] == alias


@pytest.mark.parametrize(
    ("args", "code"),
    [
        (["set", "auto", "tiny"], "INVALID_LANGUAGE"),
        (["set", "  ", "tiny"], "INVALID_LANGUAGE"),
        (["rm", "zh.xyz"], "INVALID_LANGUAGE"),
        (["set", "en", "paraformer-zh", "--engine", "faster-whisper"], "MODEL_ENGINE_MISMATCH"),
        (["set", "en", "medium", "--engine", "funasr"], "MODEL_ENGINE_MISMATCH"),
        (["set", "en", "whisper-1"], "UNKNOWN_MODEL"),
        (["set", "en", "  ", "--engine", "cloud-asr"], "INVALID_MODEL"),
        (["fallback", ""], "INVALID_FALLBACK_CHAIN"),
        (["fallback", "funasr, "], "INVALID_FALLBACK_CHAIN"),
        (["fallback", "funasr,unknown"], "UNKNOWN_ENGINE"),
    ],
)
def test_invalid_routes_do_not_write(invoke, home, args, code):
    result = invoke("route", *args, "--json", code=2)
    assert result["error"]["type"] == "ConfigError" and result["error"]["code"] == code
    assert not home.config_file.exists()


def test_cloud_route_requires_no_local_model_and_never_leaks_key(invoke, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "private-value")
    invoke("route", "set", "en", "remote-v2", "--engine", "cloud-asr")
    result = invoke("route", "show", "--json")
    assert "private-value" not in json.dumps(result)
    row = next(row for row in result["data"]["routes"] if row["language"] == "en")
    assert row["engine"] == "cloud-asr" and row["model"] == "remote-v2"
    assert row["backend_installed"] and row["model_cached"] is None
    assert "remote" in invoke("route", "show").out


def test_fallback_removal_and_reset_preserve_other_settings(invoke):
    save_user_config({"beam_size": 3, "routing": {"lid_clip_sec": 7}})
    result = invoke("route", "fallback", "funasr, faster-whisper,funasr", "--json")
    assert result["data"]["fallback_chain"] == ["funasr", "faster-whisper"]
    invoke("route", "set", "en", "tiny")
    invoke("route", "set", "zh", "sensevoice-small")
    invoke("route", "rm", "en-US", "--json")
    assert "en" not in load_config()["routing"]["by_language"]
    invoke("route", "rm", "zh-Hant")
    assert load_config()["routing"]["by_language"]["zh"]["model"] == "paraformer-zh"
    result = invoke("route", "rm", "default", "--json", code=2)
    assert "route set default" in result["next_action"] and "route reset" in result["next_action"]
    assert load_user_config()["routing"]["fallback_chain"] == ["funasr", "faster-whisper"]
    invoke("route", "reset", "--json")
    assert load_user_config() == {"beam_size": 3}
    assert load_config()["routing"] == DEFAULT_CONFIG["routing"]


def test_config_target_and_lower_layer_alias(invoke, home, tmp_path):
    save_user_config({"model_aliases": {"meet": "medium"}, "device": "cpu"})
    before = home.config_file.read_bytes()
    other = tmp_path / "other.json"
    invoke("route", "--config", other, "set", "en", "meet")
    rule = {"model": "meet", "engine": "faster-whisper"}
    assert load_user_config(other) == {"routing": {"by_language": {"en": rule}}}
    invoke("--config", other, "route", "fallback", "funasr")
    routing = invoke("route", "show", "--config", other, "--json")["data"]
    assert routing["by_language"]["en"] == rule and routing["fallback_chain"] == ["funasr"]
    invoke("route", "rm", "en", "--config", other)
    assert "by_language" not in load_user_config(other)["routing"]
    invoke("route", "reset", "--config", other)
    assert load_user_config(other) == {} and home.config_file.read_bytes() == before


def test_local_fallback_warns_about_explicit_cloud_rules(invoke):
    invoke("route", "set", "ja", "custom", "--engine", "cloud-asr")
    result = invoke("route", "fallback", "faster-whisper,funasr", "--json")
    assert "ja" in result["warnings"][0]
    assert "cloud-asr" not in result["data"]["fallback_chain"]
    assert load_config()["routing"]["by_language"]["ja"]["engine"] == "cloud-asr"


def test_catalog_browsing_survives_unknown_or_remote_models(invoke):
    invoke("route", "set", "ja", "special", "--engine", "cloud-asr")
    invoke("config", "set", "routing.by_language.zh.model", "unknown")
    assert "Available to Download" in invoke("models", "list").out
    assert "Routes" in invoke("models", "info", "tiny").out


def test_route_rejects_diarizer_models(invoke):
    result = invoke("route", "set", "zh", "sherpa-diarization", "--json", code=2)
    assert result["error"]["code"] == "MODEL_ENGINE_MISMATCH"
