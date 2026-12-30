import wave
from pathlib import Path
from unittest.mock import Mock

import pytest

from asr_kit import DiarizationMeta, TranscriptDoc, TranscriptSegment, UnsupportedFeatureError
from asr_kit import diarization as diar
from asr_kit.backends import BackendRuntime
from asr_kit.config import HomePaths
from asr_kit.diarization import (
    Diarizer,
    DiarizerOptions,
    SherpaOnnxDiarizer,
    SpeakerTurn,
    assign_speakers_to_doc,
    resolve_diarizer,
)
from asr_kit.errors import ConfigError
from asr_kit.models import WordTiming
from asr_kit.registry import PluginRegistry


def _write_pcm16_wav(path: Path, *, rate: int = 16000, channels: int = 1, frames: int = 160):
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(b"\x00\x00" * frames * channels)


def _seed_sherpa_cache(paths: HomePaths) -> tuple[Path, Path]:
    hub = paths.models_dir / "huggingface" / "hub"
    seg_snap = (
        hub / "models--csukuangfj--sherpa-onnx-pyannote-segmentation-3-0" / "snapshots" / "r1"
    )
    emb_snap = hub / "models--csukuangfj--speaker-embedding-models" / "snapshots" / "r1"
    seg_snap.mkdir(parents=True)
    emb_snap.mkdir(parents=True)
    seg = seg_snap / "model.onnx"
    emb = emb_snap / "3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx"
    seg.write_bytes(b"seg")
    emb.write_bytes(b"emb")
    return seg, emb


@pytest.mark.parametrize("backend", [None, "sherpa-onnx", "future"])
def test_builtin_diarizer_unavailable_when_uninstalled(backend, tmp_path, monkeypatch):
    monkeypatch.setattr(diar, "resolve_backend_runtime", lambda name, paths=None: None)
    assert diar.DIARIZER_REGISTRY.names() == ["sherpa-onnx"]
    with pytest.raises(UnsupportedFeatureError) as error:
        resolve_diarizer(backend, {}, paths=HomePaths(tmp_path))
    assert error.value.code == "DIARIZATION_NOT_AVAILABLE"
    assert not error.value.retryable
    assert error.value.suggested_action
    assert error.value.details == {
        "backend": backend,
        "available": [],
        "registered": ["sherpa-onnx"],
    }
    if backend in (None, "sherpa-onnx"):
        assert "asr-kit backend install sherpa-onnx" in error.value.suggested_action


def test_extra_options_have_independent_defaults():
    options = DiarizerOptions()
    options.extra["threshold"] = 0.75
    assert DiarizerOptions().extra == {}


def test_registered_factory_receives_config(monkeypatch):
    class TestDiarizer(Diarizer):
        def __init__(self, config):
            self.label = config["label"]

        def is_available(self) -> bool:
            return True

        def diarize(self, audio_path: Path, options: DiarizerOptions) -> list[SpeakerTurn]:
            assert options.num_speakers == 1
            return [SpeakerTurn(0.0, 2.0, self.label)]

    registry = PluginRegistry[Diarizer]("diarizer")
    registry.register("test", TestDiarizer)
    monkeypatch.setattr(diar, "DIARIZER_REGISTRY", registry)
    plugin = resolve_diarizer("test", {"label": "alice"})
    assert plugin.name == "base"
    assert plugin.diarize(Path("audio.wav"), DiarizerOptions(num_speakers=1)) == [
        SpeakerTurn(0, 2, "alice")
    ]


def test_auto_selection_probes_in_priority_order_and_stops_when_available(monkeypatch):
    registry = PluginRegistry[Diarizer]("diarizer")
    unavailable = Mock(spec=Diarizer)
    unavailable.is_available.return_value = False
    ready = Mock(spec=Diarizer)
    ready.is_available.return_value = True
    unused_factory = Mock()
    registry.register("last", unused_factory, priority=30)
    registry.register("ready", lambda config: ready, priority=20)
    registry.register("unavailable", lambda config: unavailable, priority=10)
    monkeypatch.setattr(diar, "DIARIZER_REGISTRY", registry)

    assert resolve_diarizer(None, {}) is ready
    unavailable.is_available.assert_called_once_with()
    ready.is_available.assert_called_once_with()
    unused_factory.assert_not_called()

    with pytest.raises(UnsupportedFeatureError) as error:
        resolve_diarizer("unavailable", {})
    assert error.value.code == "DIARIZATION_NOT_AVAILABLE"
    ready.is_available.assert_called_once_with()


def test_auto_selection_with_no_available_plugin(monkeypatch):
    registry = PluginRegistry[Diarizer]("diarizer")
    plugin = Mock(spec=Diarizer)
    plugin.is_available.return_value = False
    registry.register("missing", lambda config: plugin)
    monkeypatch.setattr(diar, "DIARIZER_REGISTRY", registry)
    with pytest.raises(UnsupportedFeatureError) as error:
        resolve_diarizer(None, {})
    assert error.value.code == "DIARIZATION_NOT_AVAILABLE"
    assert error.value.suggested_action
    assert error.value.details["available"] == []
    assert error.value.details["registered"] == ["missing"]


def test_split_turns_are_summed_per_speaker_and_ties_prefer_earliest():
    doc = TranscriptDoc(
        "en",
        segments=[
            TranscriptSegment(1, 0, 7, "Six seconds against three and a half"),
            TranscriptSegment(2, 1.5, 6, "Three and a half seconds each"),
            TranscriptSegment(3, 2, 6, "Only three seconds for the split speaker"),
        ],
    )
    turns = [
        SpeakerTurn(2.5, 6, "A"),
        SpeakerTurn(4, 7, "B"),
        SpeakerTurn(0, 3, "B"),
    ]
    assign_speakers_to_doc(doc, turns, backend="fake")
    assert [segment.speaker for segment in doc.segments] == ["B", "B", "A"]
    assert doc.diarization.speakers == ["B", "A"]


def test_longest_overlap_ties_boundaries_and_unordered_inputs():
    doc = TranscriptDoc(
        "en",
        segments=[
            TranscriptSegment(1, 3.5, 6, "Mostly B"),
            TranscriptSegment(2, 0, 1, "Touches A", "old"),
            TranscriptSegment(3, 3, 5, "Tie goes to A"),
            TranscriptSegment(4, 1, 3, "Only A"),
            TranscriptSegment(5, 6, 7, "Touching B and C"),
            TranscriptSegment(6, 4, 4, "Zero length"),
        ],
    )
    turns = [SpeakerTurn(7, 9, "C"), SpeakerTurn(4, 6, "B"), SpeakerTurn(1, 4, "A")]
    assert assign_speakers_to_doc(doc, iter(turns), backend="fake") is doc
    assert [seg.speaker for seg in doc.segments] == ["B", None, "A", "A", None, None]
    assert doc.diarization == DiarizationMeta(True, "fake", ["A", "B"])
    assign_speakers_to_doc(doc, [], backend="other")
    assert all(segment.speaker is None for segment in doc.segments)
    assert doc.diarization == DiarizationMeta(True, "other", [])


def test_nested_and_overlapping_turns():
    doc = TranscriptDoc(
        "en",
        segments=[
            TranscriptSegment(1, 2.0, 7.0, "Long"),
            TranscriptSegment(2, 2.5, 2.9, "Short"),
            TranscriptSegment(3, 5.0, 6.0, "Later"),
        ],
    )
    turns = [SpeakerTurn(0, 3, "A"), SpeakerTurn(2, 7, "B"), SpeakerTurn(4, 5, "C")]
    assign_speakers_to_doc(doc, turns, backend="fake")
    assert [seg.speaker for seg in doc.segments] == ["B", "A", "B"]


@pytest.fixture
def paths(tmp_path_factory):
    # Keep cache paths short under Windows TEMP directories.
    return HomePaths(tmp_path_factory.mktemp("d") / "h")


def test_sherpa_diarizer_reuses_cached_model_and_direct_wav(paths, tmp_path, monkeypatch):
    seg, emb = _seed_sherpa_cache(paths)
    wav = tmp_path / "meeting.wav"
    _write_pcm16_wav(wav)
    runtime = BackendRuntime("sherpa-onnx", "isolated", Path("/venv/python"), "cpu")
    monkeypatch.setattr(diar, "resolve_backend_runtime", lambda name, paths=None: runtime)
    pull = Mock()
    monkeypatch.setattr(diar, "pull_model", pull)
    extract = Mock()
    monkeypatch.setattr(diar, "extract_audio_wav", extract)
    worker = Mock(
        return_value={
            "turns": [
                {"start_sec": 0.0, "end_sec": 1.2, "speaker": "SPEAKER_00"},
                {"start_sec": 1.3, "end_sec": 2.5, "speaker": "SPEAKER_01"},
            ],
            "actual_device": "cpu",
            "elapsed_sec": 0.42,
            "fallback_reason": None,
        }
    )
    monkeypatch.setattr(diar, "run_worker", worker)

    plugin = resolve_diarizer(None, {}, paths=paths)
    assert isinstance(plugin, SherpaOnnxDiarizer)
    turns = plugin.diarize(wav, DiarizerOptions(num_speakers=2, device="cpu"))
    assert turns == [
        SpeakerTurn(0.0, 1.2, "SPEAKER_00"),
        SpeakerTurn(1.3, 2.5, "SPEAKER_01"),
    ]
    pull.assert_not_called()
    extract.assert_not_called()
    req = worker.call_args.args[2]
    assert req["audio_path"] == str(wav)
    assert req["segmentation_model"] == str(seg)
    assert req["embedding_model"] == str(emb)
    assert req["num_speakers"] == 2 and not req["try_cuda"]
    assert worker.call_args.kwargs["env"]["HF_HUB_OFFLINE"] == "1"
    assert plugin.last_meta["diarization_elapsed_sec"] == 0.42


def test_sherpa_diarizer_auto_pulls_and_extracts_non_wav(paths, tmp_path, monkeypatch):
    mp4 = tmp_path / "talk.mp4"
    mp4.write_bytes(b"mp4-data")
    runtime = BackendRuntime("sherpa-onnx", "isolated", Path("/venv/python"), "cpu")
    monkeypatch.setattr(diar, "resolve_backend_runtime", lambda name, paths=None: runtime)

    def fake_pull(alias, **kwargs):
        _seed_sherpa_cache(paths)
        return {
            "alias": alias,
            "source": "huggingface",
            "repo_id": "csukuangfj/sherpa-onnx-pyannote-segmentation-3-0",
            "endpoint": "https://hf-mirror.com",
        }

    pull = Mock(side_effect=fake_pull)
    monkeypatch.setattr(diar, "pull_model", pull)

    def fake_extract(src, dst, *, sample_rate=16000):
        assert src == mp4 and sample_rate == 16000
        _write_pcm16_wav(dst)
        return dst

    monkeypatch.setattr(diar, "extract_audio_wav", fake_extract)
    worker = Mock(
        return_value={
            "turns": [{"start_sec": 0.0, "end_sec": 1.0, "speaker": "SPEAKER_00"}],
            "actual_device": "cpu",
            "elapsed_sec": 0.1,
            "fallback_reason": "CUDA unavailable",
        }
    )
    monkeypatch.setattr(diar, "run_worker", worker)

    plugin = SherpaOnnxDiarizer({}, paths=paths)
    turns = plugin.diarize(mp4, DiarizerOptions(min_speakers=2, max_speakers=4, mirror="hf-mirror"))
    assert len(turns) == 1
    pull.assert_called_once()
    assert pull.call_args.kwargs["mirror"] == "hf-mirror"
    req = worker.call_args.args[2]
    assert req["num_speakers"] == -1
    assert req["max_speakers"] == 4
    assert worker.call_args.kwargs["env"]["HF_ENDPOINT"] == "https://hf-mirror.com"
    assert any("--min-speakers" in w for w in plugin.last_warnings)
    assert "CUDA unavailable" in plugin.last_warnings


def test_sherpa_diarizer_speaker_bounds_validation(paths, tmp_path, monkeypatch):
    _seed_sherpa_cache(paths)
    wav = tmp_path / "a.wav"
    _write_pcm16_wav(wav)
    runtime = BackendRuntime("sherpa-onnx", "isolated", Path("/venv/python"), "cpu")
    monkeypatch.setattr(diar, "resolve_backend_runtime", lambda name, paths=None: runtime)
    worker = Mock(
        return_value={
            "turns": [],
            "actual_device": "cpu",
            "elapsed_sec": 0.05,
            "fallback_reason": None,
        }
    )
    monkeypatch.setattr(diar, "run_worker", worker)
    plugin = SherpaOnnxDiarizer({}, paths=paths)

    with pytest.raises(ConfigError):
        plugin.diarize(wav, DiarizerOptions(num_speakers=0))
    with pytest.raises(ConfigError):
        plugin.diarize(wav, DiarizerOptions(min_speakers=4, max_speakers=2))

    # Equal min and max maps directly to exact num_clusters with no warning.
    plugin.diarize(wav, DiarizerOptions(min_speakers=3, max_speakers=3))
    assert worker.call_args.args[2]["num_speakers"] == 3
    assert worker.call_args.args[2]["cluster_threshold"] == 0.65
    assert not plugin.last_warnings

    # Explicit cluster_threshold and progress_file propagate to worker request.
    progress = tmp_path / "progress.json"
    plugin.diarize(wav, DiarizerOptions(cluster_threshold=0.72, progress_file=progress))
    req = worker.call_args.args[2]
    assert req["cluster_threshold"] == 0.72
    assert req["progress_file"] == str(progress)


def test_word_level_alignment_splits_speakers_and_smooths_glitches():
    words = [
        WordTiming(0.0, 0.4, "你"),
        WordTiming(0.4, 0.8, "好"),
        WordTiming(0.8, 1.0, "呀"),
        WordTiming(1.0, 1.4, "朋"),
        WordTiming(1.4, 1.8, "友\uff0c"),
        WordTiming(2.0, 2.5, "我"),
        WordTiming(2.5, 3.0, "来"),
        WordTiming(3.0, 3.5, "接"),
        WordTiming(3.5, 4.0, "话\u3002"),
    ]
    doc = TranscriptDoc(
        "zh",
        segments=[TranscriptSegment(1, 0.0, 4.0, "你好呀朋友\uff0c我来接话\u3002", words=words)],
    )
    # Turn SPEAKER_02 has a tiny 0.2s glitch in the middle of SPEAKER_05's speech;
    # smoothing absorbs it, then splits cleanly at 2.0s and renumbers SPEAKER_05/02 -> 00/01.
    turns = [
        SpeakerTurn(0.0, 0.8, "SPEAKER_05"),
        SpeakerTurn(0.8, 1.0, "SPEAKER_02"),
        SpeakerTurn(1.0, 1.9, "SPEAKER_05"),
        SpeakerTurn(1.95, 4.1, "SPEAKER_02"),
    ]
    assign_speakers_to_doc(doc, turns, backend="sherpa-onnx")
    assert [(s.id, s.speaker, s.text, s.start_sec, s.end_sec) for s in doc.segments] == [
        (1, "SPEAKER_00", "你好呀朋友\uff0c", 0.0, 1.8),
        (2, "SPEAKER_01", "我来接话\u3002", 2.0, 4.0),
    ]
    assert doc.diarization == DiarizationMeta(True, "sherpa-onnx", ["SPEAKER_00", "SPEAKER_01"])
    # Public v1.0 JSON omits internal word timings.
    assert "words" not in doc.to_dict()["segments"][0]


def test_word_level_alignment_edge_smoothing_and_english_spacing():
    words = [
        WordTiming(0.0, 0.15, "Oh"),
        WordTiming(0.2, 0.7, " hello"),
        WordTiming(0.7, 1.3, " there,"),
        WordTiming(1.5, 2.0, " nice"),
        WordTiming(2.0, 2.6, " to"),
        WordTiming(2.6, 3.2, " meet"),
        WordTiming(3.2, 3.7, " you."),
    ]
    doc = TranscriptDoc(
        "en",
        segments=[TranscriptSegment(1, 0.0, 3.7, "Oh hello there, nice to meet you.", words=words)],
    )
    # "Oh" is a 0.15s edge overlap with B before 1.1s of A -> absorbed into A.
    turns = [
        SpeakerTurn(0.0, 0.18, "SPEAKER_09"),
        SpeakerTurn(0.18, 1.4, "SPEAKER_03"),
        SpeakerTurn(1.45, 3.8, "SPEAKER_09"),
    ]
    assign_speakers_to_doc(doc, turns, backend="sherpa-onnx")
    assert [(s.speaker, s.text) for s in doc.segments] == [
        ("SPEAKER_00", "Oh hello there,"),
        ("SPEAKER_01", "nice to meet you."),
    ]


def test_generic_speaker_renumbering_preserves_custom_names():
    doc = TranscriptDoc(
        "zh",
        segments=[
            TranscriptSegment(1, 0.0, 1.0, "one"),
            TranscriptSegment(2, 2.0, 3.0, "two"),
        ],
    )
    assign_speakers_to_doc(
        doc,
        [SpeakerTurn(0.0, 1.0, "SPEAKER_07"), SpeakerTurn(2.0, 3.0, "SPEAKER_02")],
        backend="sherpa-onnx",
    )
    assert [s.speaker for s in doc.segments] == ["SPEAKER_00", "SPEAKER_01"]
    assert doc.diarization.speakers == ["SPEAKER_00", "SPEAKER_01"]


def test_boundary_snapping_aligns_mid_word_splits_to_nearby_punctuation():
    # Raw turn boundary lands between "十" and "分" at 1.0s, while the comma is at 1.25s.
    words = [
        WordTiming(0.0, 0.25, "给"),
        WordTiming(0.25, 0.50, "节"),
        WordTiming(0.50, 0.75, "目"),
        WordTiming(0.75, 0.90, "打"),
        WordTiming(0.90, 1.00, "十"),
        WordTiming(1.00, 1.12, "分"),
        WordTiming(1.12, 1.25, "啊\uff0c"),
        WordTiming(1.26, 1.50, "他"),
        WordTiming(1.50, 1.75, "也"),
        WordTiming(1.75, 2.00, "打"),
        WordTiming(2.00, 2.25, "十"),
        WordTiming(2.25, 2.50, "分\u3002"),
    ]
    doc = TranscriptDoc(
        "zh",
        segments=[
            TranscriptSegment(1, 0.0, 2.5, "给节目打十分啊\uff0c他也打十分\u3002", words=words)
        ],
    )
    turns = [
        SpeakerTurn(0.0, 1.0, "SPEAKER_00"),
        SpeakerTurn(1.0, 2.5, "SPEAKER_01"),
    ]
    assign_speakers_to_doc(doc, turns, backend="sherpa-onnx")
    assert [(s.speaker, s.text) for s in doc.segments] == [
        ("SPEAKER_00", "给节目打十分啊\uff0c"),
        ("SPEAKER_01", "他也打十分\u3002"),
    ]


def test_boundary_snapping_does_not_shift_far_away_punctuation():
    # Comma is 1.0s earlier (> 0.35s snap window), so true unpunctuated speaker switch stays put.
    words = [
        WordTiming(0.0, 0.4, "灯"),
        WordTiming(0.4, 0.8, "火\uff0c"),
        WordTiming(0.9, 1.2, "明"),
        WordTiming(1.2, 1.5, "明"),
        WordTiming(1.5, 1.8, "暗"),
        WordTiming(1.8, 2.0, "暗"),
        WordTiming(2.1, 2.4, "和"),
        WordTiming(2.4, 2.7, "你"),
        WordTiming(2.7, 3.0, "们\u3002"),
    ]
    doc = TranscriptDoc(
        "zh",
        segments=[TranscriptSegment(1, 0.0, 3.0, "灯火\uff0c明明暗暗和你们\u3002", words=words)],
    )
    turns = [SpeakerTurn(0.0, 2.05, "SPEAKER_00"), SpeakerTurn(2.05, 3.1, "SPEAKER_01")]
    assign_speakers_to_doc(doc, turns, backend="sherpa-onnx")
    assert [(s.speaker, s.text) for s in doc.segments] == [
        ("SPEAKER_00", "灯火\uff0c明明暗暗"),
        ("SPEAKER_01", "和你们\u3002"),
    ]
