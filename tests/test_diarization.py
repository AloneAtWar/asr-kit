from pathlib import Path
from unittest.mock import Mock

import pytest

from asr_kit import DiarizationMeta, TranscriptDoc, TranscriptSegment, UnsupportedFeatureError
from asr_kit import diarization as diar
from asr_kit.diarization import (
    Diarizer,
    DiarizerOptions,
    SpeakerTurn,
    assign_speakers_to_doc,
    resolve_diarizer,
)
from asr_kit.registry import PluginRegistry


@pytest.mark.parametrize("backend", [None, "future"])
def test_no_builtin_diarizer(backend):
    assert diar.DIARIZER_REGISTRY.names() == []
    with pytest.raises(UnsupportedFeatureError) as error:
        resolve_diarizer(backend, {})
    assert error.value.code == "DIARIZATION_NOT_AVAILABLE"
    assert not error.value.retryable
    assert error.value.suggested_action
    assert error.value.details == {"backend": backend, "available": []}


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
