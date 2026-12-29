import json

import pytest

from asr_kit import SCHEMA_VERSION, DiarizationMeta, TranscriptDoc, TranscriptSegment


def test_v1_schema_and_round_trip() -> None:
    doc = TranscriptDoc(
        "auto",
        detected_language="zh",
        origin="asr",
        provider="test",
        audio_duration_sec=3.0,
        segments=[
            TranscriptSegment(1, 0.5, 1.0, "你好"),
            TranscriptSegment(2, 1.5, 2.0, "world", "SPEAKER_01"),
        ],
        diarization=DiarizationMeta(True, "test", ["SPEAKER_01"]),
        runtime_meta={"model": {"precision": "fp32"}},
    )
    payload = json.loads(json.dumps(doc.to_dict()))
    assert SCHEMA_VERSION == "1.0"
    assert payload == {
        "schema_version": "1.0",
        "language": "auto",
        "detected_language": "zh",
        "origin": "asr",
        "provider": "test",
        "audio_duration_sec": 3.0,
        "segment_count": 2,
        "transcript_duration_sec": 2.0,
        "coverage_ratio": 0.6667,
        "diarization": {"enabled": True, "backend": "test", "speakers": ["SPEAKER_01"]},
        "runtime_meta": {"model": {"precision": "fp32"}},
        "segments": [
            {"id": 1, "start_sec": 0.5, "end_sec": 1.0, "text": "你好", "speaker": None},
            {"id": 2, "start_sec": 1.5, "end_sec": 2.0, "text": "world", "speaker": "SPEAKER_01"},
        ],
    }
    restored = TranscriptDoc.from_dict(payload)
    assert restored == doc
    assert restored.full_text == "你好\nworld"
    assert TranscriptSegment.from_dict(payload["segments"][0]) == doc.segments[0]
    assert DiarizationMeta.from_dict(payload["diarization"]) == doc.diarization
    payload["runtime_meta"]["model"].clear()
    payload["diarization"]["speakers"].clear()
    assert restored.runtime_meta == doc.runtime_meta == {"model": {"precision": "fp32"}}
    assert restored.diarization.speakers == doc.diarization.speakers == ["SPEAKER_01"]


def test_segment_coerces_serialized_fields() -> None:
    segment = TranscriptSegment.from_dict(
        {"id": "7", "start_sec": "0.25", "end_sec": "2", "text": 123, "speaker": "SPEAKER_00"}
    )
    assert segment == TranscriptSegment(7, 0.25, 2.0, "123", "SPEAKER_00")
    assert isinstance(segment.end_sec, float)


def test_full_text_preserves_cjk_sentence_boundaries_and_skips_empty_lines() -> None:
    doc = TranscriptDoc(
        "zh",
        segments=[
            TranscriptSegment(1, 0, 1, "  你好。 "),
            TranscriptSegment(2, 1, 2, "\t\n "),
            TranscriptSegment(3, 2, 3, "世界。\n"),
        ],
    )
    assert doc.full_text == "你好。\n世界。"


def test_empty_and_independent_defaults() -> None:
    a = TranscriptDoc("en")
    b = TranscriptDoc.from_dict({"language": "en"})
    assert a == b
    assert a.transcript_duration_sec == 0.0
    assert a.full_text == ""
    assert a.coverage_ratio is None
    assert a.diarization.to_dict() == {"enabled": False, "backend": None, "speakers": []}
    a.audio_duration_sec = 10
    assert a.coverage_ratio == 0
    a.diarization.speakers.append("SPEAKER_00")
    a.segments.append(TranscriptSegment(1, 0, 1, "hello"))
    a.runtime_meta["key"] = 1
    assert b == TranscriptDoc("en")


@pytest.mark.parametrize(("duration", "ratio"), [(None, None), (0, None), (-1, None), (3, 1.3333)])
def test_derived_fields_ignore_stale_values_and_segment_order(duration, ratio) -> None:
    doc = TranscriptDoc.from_dict(
        {
            "language": "en",
            "audio_duration_sec": duration,
            "transcript_duration_sec": 99,
            "coverage_ratio": 0.1,
            "segment_count": 99,
            "segments": [
                {"id": 2, "start_sec": 3, "end_sec": 4, "text": " ok "},
                {"id": 1, "start_sec": 0, "end_sec": 1, "text": " "},
            ],
        }
    )
    assert doc.transcript_duration_sec == 4
    assert doc.coverage_ratio == ratio
    assert doc.to_dict()["segment_count"] == 2
    assert doc.full_text == "ok"
