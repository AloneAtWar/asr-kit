import pytest

from asr_kit import DiarizationMeta, TranscriptSegment
from asr_kit.parsers import parse_srt_or_vtt, parse_timestamp_sec


@pytest.mark.parametrize(
    ("raw", "seconds"),
    [
        (0, 0.0),
        (2.25, 2.25),
        ("0.08s", 0.08),
        ("3.5", 3.5),
        ("01:23", 83),
        ("01:02.04", 62.04),
        (" 01:00:02.05 ", 3602.05),
        ("02:03:04,005", 7384.005),
    ],
)
def test_timestamps(raw, seconds):
    assert parse_timestamp_sec(raw) == pytest.approx(seconds)


@pytest.mark.parametrize("raw", ["", "invalid", "01:03:61", "02:60:00", -3, "inf", "nan"])
def test_invalid_timestamps(raw):
    with pytest.raises(ValueError):
        parse_timestamp_sec(raw)


def test_srt_mixed_timestamps_and_html() -> None:
    parsed = parse_srt_or_vtt(
        "1\r\n59:59.12 --> 01:00:00.01\r\n<b>First</b>\r\nline\r\n\r\n"
        "2\r\n01:00:01.23 --> 01:00:02,456\r\n[SPEAKER_02] <i>Next</i>",
        language="en",
        provider="example",
        origin="asr",
    )
    assert (parsed.language, parsed.provider, parsed.origin) == ("en", "example", "asr")
    assert parsed.segments == [
        TranscriptSegment(1, 3599.12, 3600.01, "First line"),
        TranscriptSegment(2, 3601.23, 3602.456, "Next", "SPEAKER_02"),
    ]
    assert parsed.diarization == DiarizationMeta(True, None, ["SPEAKER_02"])


def test_webvtt_skips_entire_note_block_and_preserves_non_speaker_labels():
    parsed = parse_srt_or_vtt(
        "\ufeffWEBVTT - test\nKind: captions\nLanguage: en\n\n"
        "NOTE ignore this cue\n00:00.000 --> 00:00.500\ncomment\n\n"
        "cue-a\n00:00.500 --> 00:01.000 align:start position:10%\n"
        "<v Narrator>[SPEAKER_00] <c.red>你好</c> &amp; hello\n\n"
        "NOTE\nmetadata\n\n00:01.000 --> 00:02.000\n[Music] 1 < 2\n\n"
        "00:02.000 --> 00:03.000\n<i></i>\n\n"
        "00:03.000 --> 00:04.000\n[SPEAKER_00] Again\n"
    )
    assert parsed.segments == [
        TranscriptSegment(1, 0.5, 1, "你好 & hello", "SPEAKER_00"),
        TranscriptSegment(2, 1, 2, "[Music] 1 < 2"),
        TranscriptSegment(3, 3, 4, "Again", "SPEAKER_00"),
    ]
    assert parsed.diarization.speakers == ["SPEAKER_00"]


def test_empty_subtitles():
    assert parse_srt_or_vtt("WEBVTT\n\nNOTE hi\n\n").segments == []
    assert parse_srt_or_vtt("").diarization == DiarizationMeta()
