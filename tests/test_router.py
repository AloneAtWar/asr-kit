from unittest.mock import Mock

import pytest

from asr_kit import diarization, router
from asr_kit.config import HomePaths
from asr_kit.diarization import Diarizer, SpeakerTurn
from asr_kit.engines import TranscribeOptions
from asr_kit.errors import ConfigError, FallbackError, TransientError, UnsupportedFeatureError
from asr_kit.models import TranscriptDoc, TranscriptSegment
from asr_kit.registry import PluginRegistry


@pytest.fixture
def media(tmp_path):
    path = tmp_path / "test.wav"
    path.write_bytes(b"audio")
    return path


@pytest.fixture
def engines(monkeypatch):
    registry = PluginRegistry("engine")
    instances = {}
    for name in ("faster-whisper", "funasr", "cloud-asr"):
        engine = Mock()
        engine.name = name
        engine.is_available.return_value = name != "cloud-asr"
        engine.detect_language.return_value = None
        engine.transcribe.return_value = TranscriptDoc(
            "en", provider=name, segments=[TranscriptSegment(1, 0, 2, "hello")]
        )
        registry.register(name, Mock(return_value=engine))
        instances[name] = engine
    monkeypatch.setattr(router, "ASR_REGISTRY", registry)
    return instances


@pytest.fixture
def clip(monkeypatch):
    def write(media, target, *, max_sec):
        target.write_bytes(b"test")
        return target

    extract = Mock(side_effect=write)
    monkeypatch.setattr(router, "extract_audio_clip", extract)
    return extract


@pytest.mark.parametrize(
    ("lang", "code"),
    [
        ("auto", None),
        (None, None),
        ("", None),
        ("zh-CN", "zh"),
        ("zh-TW", "zh"),
        ("zh-Hans", "zh"),
        ("zh-Hant", "zh"),
        ("cmn", "zh"),
        ("en-US", "en"),
        (" pt_BR ", "pt"),
    ],
)
def test_language_normalization(lang, code):
    assert router.normalize_language(lang) == code


@pytest.mark.parametrize(
    ("lang", "expected", "model"),
    [("zh-CN", "funasr", "paraformer-zh"), ("en-US", "faster-whisper", "large-v3-turbo-ct2")],
)
def test_language_route(engines, media, lang, expected, model):
    request = TranscribeOptions(language=lang)
    result = router.transcribe_media(media, {}, options=request)
    assert (result.engine, result.model) == (expected, model)
    assert result.routing_reason == "explicit_language"
    options = engines[expected].transcribe.call_args.args[1]
    assert options.model == model and options.language == lang[:2]
    assert request.language == lang and request.model == "auto"


def test_unavailable_primary_and_runtime_warning(engines, media):
    engines["funasr"].is_available.return_value = False
    engines["faster-whisper"].transcribe.return_value.runtime_meta["fallback_reason"] = "Using CPU"
    result = router.transcribe_media(media, {}, options=TranscribeOptions(language="zh"))
    assert result.engine == "faster-whisper" and result.model == "large-v3-turbo-ct2"
    assert result.attempts == [
        {"engine": "funasr", "status": "unavailable"},
        {"engine": "faster-whisper", "status": "success"},
    ]
    assert result.warnings == ["Using CPU"]


@pytest.mark.parametrize(
    ("engine", "model", "expected_engine", "expected_model"),
    [
        ("funasr", "auto", "funasr", "sensevoice-small"),
        ("faster-whisper", "auto", "faster-whisper", "medium"),
        (None, "auto", "faster-whisper", "medium"),
        ("funasr", "paraformer-zh", "funasr", "paraformer-zh"),
    ],
)
def test_configured_models_for_explicit_and_fallback_engines(
    engines, media, engine, model, expected_engine, expected_model
):
    routes = {
        "zh": {"engine": "funasr", "model": "sensevoice-small"},
        "default": {"engine": "faster-whisper", "model": "medium"},
    }
    if engine is None:
        engines["funasr"].is_available.return_value = False
    opts = TranscribeOptions(language="zh-TW", model=model)
    result = router.transcribe_media(
        media, {"routing": {"by_language": routes}}, engine=engine, options=opts
    )
    assert (result.engine, result.model) == (expected_engine, expected_model)
    assert engines[expected_engine].transcribe.call_args.args[1].model == expected_model
    if engine is None:
        assert result.attempts[0] == {"engine": "funasr", "status": "unavailable"}


def test_language_route_takes_priority_over_same_engine_default(engines, media, clip):
    routes = {
        "en": {"engine": "faster-whisper", "model": "small"},
        "default": {"engine": "faster-whisper", "model": "medium"},
    }
    engines["faster-whisper"].detect_language.return_value = ("en-US", 0.99)
    result = router.transcribe_media(media, {"routing": {"by_language": routes}})
    assert result.routing_reason == "detected_language" and result.model == "small"


def test_explicit_engine_wins_and_does_not_fall_back(engines, media):
    cloud = engines["cloud-asr"]
    cloud.is_available.return_value = True
    config = {"engines": {"cloud-asr": {"model": "speech"}}}
    result = router.transcribe_media(
        media, config, engine="cloud-asr", options=TranscribeOptions(language="zh")
    )
    assert result.routing_reason == "explicit_engine" and result.model == "speech"
    cloud.transcribe.side_effect = FallbackError("remote rejection", code="REJECTED")
    with pytest.raises(FallbackError) as exc:
        router.transcribe_media(media, config, engine="cloud-asr")
    assert exc.value.code == "ALL_ASR_FAILED"
    assert exc.value.details["attempts"] == [
        {
            "engine": "cloud-asr",
            "status": "failed",
            "code": "REJECTED",
            "message": "remote rejection",
        }
    ]
    engines["funasr"].is_available.assert_not_called()


def test_explicit_model_selects_backend(engines, media, clip):
    config = {"model_aliases": {"mine": "SenseVoiceSmall"}}
    result = router.transcribe_media(
        media, config, engine="auto", options=TranscribeOptions(model="mine")
    )
    assert (
        result.engine == "funasr"
        and result.model == "mine"
        and result.routing_reason == "explicit_model"
    )
    clip.assert_not_called()


def test_single_engine_no_lid(engines, media, clip):
    engines["faster-whisper"].is_available.return_value = False
    result = router.transcribe_media(media, {})
    assert result.engine == "funasr" and result.routing_reason == "single_available"
    assert engines["funasr"].transcribe.call_args.args[1].language is None
    clip.assert_not_called()


def test_two_local_engines_probe_first_30_seconds(engines, media, clip):
    fast = engines["faster-whisper"]
    fast.detect_language.return_value = ("zh-Hant", 0.99)
    result = router.transcribe_media(media, {})
    assert result.engine == "funasr" and result.routing_reason == "detected_language"
    assert result.doc.detected_language == "zh"
    assert clip.call_args.kwargs == {"max_sec": 30}
    wav, opts = fast.detect_language.call_args.args
    assert wav.suffix == ".wav" and not wav.exists() and opts.language is None
    assert engines["funasr"].transcribe.call_args.args[1].language == "zh"
    engines["funasr"].detect_language.assert_not_called()


def test_lid_fallback_and_override(engines, media, clip):
    engines["faster-whisper"].detect_language.side_effect = FallbackError("failed probe")
    engines["funasr"].detect_language.return_value = ("zh", 0)
    result = router.transcribe_media(media, {"routing": {"lid_clip_sec": 12}})
    assert clip.call_args.kwargs["max_sec"] == 12
    assert result.engine == "funasr" and result.warnings


@pytest.mark.parametrize("missing", [False, True])
def test_unavailable_lid_uses_default(engines, media, clip, missing):
    if missing:
        clip.side_effect = ConfigError("ffmpeg missing", code="FFMPEG_MISSING")
    result = router.transcribe_media(media, {})
    assert (
        result.routing_reason == "default" and result.warnings and result.engine == "faster-whisper"
    )


@pytest.mark.parametrize(
    "error",
    [
        TransientError("GPU busy", code="GPU_LOCKED"),
        ConfigError("bad config"),
        UnsupportedFeatureError("unavailable"),
    ],
)
def test_deterministic_errors_stop_chain(engines, media, error):
    engines["faster-whisper"].transcribe.side_effect = error
    with pytest.raises(type(error)) as exc:
        router.transcribe_media(media, {}, options=TranscribeOptions(language="en"))
    assert exc.value is error
    engines["funasr"].is_available.assert_not_called()


def test_fallback_then_all_failed(engines, media):
    engines["faster-whisper"].transcribe.side_effect = FallbackError("failed")
    opts = TranscribeOptions(language="en")
    result = router.transcribe_media(media, {}, options=opts)
    assert result.engine == "funasr" and result.attempts[0]["status"] == "failed"
    engines["funasr"].transcribe.side_effect = FallbackError("no usable model")
    with pytest.raises(FallbackError) as exc:
        router.transcribe_media(media, {}, options=opts)
    assert exc.value.code == "ALL_ASR_FAILED" and "backend install" in exc.value.suggested_action
    assert [item["status"] for item in exc.value.details["attempts"]] == [
        "failed",
        "failed",
        "unavailable",
    ]


def test_no_engine_installed(engines, media, clip):
    for instance in engines.values():
        instance.is_available.return_value = False
    with pytest.raises(FallbackError) as error:
        router.transcribe_media(media, {})
    assert error.value.code == "ALL_ASR_FAILED"
    assert len(error.value.details["attempts"]) == 3
    clip.assert_not_called()


def test_diarization_fails_before_asr(monkeypatch, engines, media, clip, tmp_path):
    monkeypatch.setattr(diarization, "resolve_backend_runtime", lambda *args, **kwargs: None)
    with pytest.raises(UnsupportedFeatureError) as error:
        router.transcribe_media(
            media, {}, options=TranscribeOptions(diarize=True), paths=HomePaths(tmp_path)
        )
    assert error.value.code == "DIARIZATION_NOT_AVAILABLE"
    clip.assert_not_called()
    for instance in engines.values():
        instance.is_available.assert_not_called()


def test_registered_diarizer_labels_segments(monkeypatch, engines, media, tmp_path):
    class Example(Diarizer):
        name = "example"

        def is_available(self):
            return True

        def diarize(self, audio_path, options):
            assert audio_path == media and options.num_speakers == 2
            assert options.device == "cpu"
            return [SpeakerTurn(0, 1.8, "alice"), SpeakerTurn(1.8, 2, "bob")]

    registry = PluginRegistry("diarizer")
    registry.register("example", lambda config: Example())
    monkeypatch.setattr(diarization, "DIARIZER_REGISTRY", registry)
    opts = TranscribeOptions(language="en", device="cpu", diarize=True, num_speakers=2)
    result = router.transcribe_media(media, {}, options=opts, paths=HomePaths(tmp_path))
    assert result.doc.diarization.enabled and result.doc.diarization.backend == "example"
    assert result.doc.segments[0].speaker == "alice"


def test_diarizer_meta_and_warnings_propagate_and_skip_when_already_diarized(
    monkeypatch, engines, media, tmp_path
):
    class RichDiarizer(Diarizer):
        name = "rich"

        def __init__(self, config, *, paths=None, logger=None):
            self.paths = paths
            self.last_meta = {"diarization_elapsed_sec": 0.25}
            self.last_warnings = ["token=secret warning"]

        def is_available(self):
            return True

        def diarize(self, audio_path, options):
            assert options.model == "custom-diar"
            return [SpeakerTurn(0, 2, "SPEAKER_00")]

    registry = PluginRegistry("diarizer")
    registry.register("rich", RichDiarizer)
    monkeypatch.setattr(diarization, "DIARIZER_REGISTRY", registry)
    opts = TranscribeOptions(language="en", device="cpu", diarize=True)
    result = router.transcribe_media(
        media,
        {"diarization": {"backend": "rich", "model": "custom-diar"}},
        options=opts,
        paths=HomePaths(tmp_path),
    )
    assert result.doc.runtime_meta["diarization_elapsed_sec"] == 0.25
    assert any("token=[redacted]" in w for w in result.warnings)


def test_sherpa_uses_auto_device_when_asr_requests_cuda(monkeypatch, engines, media, tmp_path):
    seen = {}

    class FakeSherpa(Diarizer):
        name = "sherpa-onnx"

        def is_available(self):
            return True

        def diarize(self, audio_path, options):
            seen["device"] = options.device
            seen["threshold"] = options.cluster_threshold
            seen["progress"] = options.progress_file
            return [SpeakerTurn(0, 2, "SPEAKER_04")]

    registry = PluginRegistry("diarizer")
    registry.register("sherpa-onnx", lambda config: FakeSherpa())
    monkeypatch.setattr(diarization, "DIARIZER_REGISTRY", registry)
    progress = tmp_path / "prog.json"
    opts = TranscribeOptions(
        language="en",
        device="cuda",
        diarize=True,
        cluster_threshold=0.7,
        progress_file=progress,
    )
    result = router.transcribe_media(media, {}, options=opts, paths=HomePaths(tmp_path))
    assert seen == {"device": "auto", "threshold": 0.7, "progress": progress}
    assert result.doc.segments[0].speaker == "SPEAKER_00"
    assert result.doc.diarization.speakers == ["SPEAKER_00"]


def test_lid_respects_busy_device(engines, media, clip):
    engines["faster-whisper"].detect_language.side_effect = TransientError(
        "GPU busy", code="GPU_LOCKED"
    )
    with pytest.raises(TransientError):
        router.transcribe_media(media, {})
    engines["funasr"].detect_language.assert_not_called()
    for instance in engines.values():
        instance.transcribe.assert_not_called()
