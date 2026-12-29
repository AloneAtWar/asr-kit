import json
import os
from pathlib import Path

import pytest

from asr_kit import ConfigError, TranscriptDoc, TranscriptSegment
from asr_kit.formatters import (
    format_srt_timestamp,
    format_vtt_timestamp,
    parse_formats,
    render_json,
    render_srt,
    render_txt,
    render_vtt,
    write_outputs,
)
from asr_kit.parsers import parse_srt_or_vtt


@pytest.fixture
def doc() -> TranscriptDoc:
    return TranscriptDoc(
        "en",
        segments=[
            TranscriptSegment(7, 0.01, 59.9999, "Hi & 你好", "SPEAKER_00"),
            TranscriptSegment(8, 60, 61, "Bye"),
        ],
    )


@pytest.mark.parametrize(
    ("seconds", "expected"),
    [
        (-0.1, "00:00:00,000"),
        (0, "00:00:00,000"),
        (0.0005, "00:00:00,001"),
        (59.9994, "00:00:59,999"),
        (59.9999, "00:01:00,000"),
        (3599.9999, "01:00:00,000"),
        (360001.032, "100:00:01,032"),
    ],
)
def test_timestamp_carries(seconds, expected) -> None:
    assert format_srt_timestamp(seconds) == expected
    assert format_vtt_timestamp(seconds) == expected.replace(",", ".")


def test_render_all(doc) -> None:
    assert "你好" in render_json(doc)
    assert json.loads(render_json(doc)) == doc.to_dict()
    assert render_srt(doc) == (
        "1\n00:00:00,010 --> 00:01:00,000\n[SPEAKER_00] Hi & 你好\n\n"
        "2\n00:01:00,000 --> 00:01:01,000\nBye\n\n"
    )
    assert render_vtt(doc) == (
        "WEBVTT\n\n00:00:00.010 --> 00:01:00.000\n[SPEAKER_00] Hi &amp; 你好\n\n"
        "00:01:00.000 --> 00:01:01.000\nBye\n\n"
    )
    assert render_txt(doc) == "[SPEAKER_00] Hi & 你好\nBye\n"
    for render in (render_srt, render_vtt, render_txt):
        assert render(doc, include_speaker=False) == render(doc).replace("[SPEAKER_00] ", "")
    for render in (render_srt, render_vtt):
        first = parse_srt_or_vtt(render(doc)).segments[0]
        assert (first.text, first.speaker, first.end_sec) == ("Hi & 你好", "SPEAKER_00", 60)


@pytest.mark.parametrize("render", [render_srt, render_vtt])
def test_multiline_cues_keep_valid_boundaries(render) -> None:
    text = "\r\nFirst\n\nsecond\r\n \t\r\nthird\rfourth\n\n"
    doc = TranscriptDoc(
        "en",
        segments=[
            TranscriptSegment(1, 0, 1, text, "SPEAKER_00"),
            TranscriptSegment(2, 1, 2, " \r\n\t\n", "SPEAKER_01"),
            TranscriptSegment(3, 2, 3, "Last"),
        ],
    )
    output = render(doc)
    assert "\r" not in output
    assert output.count("-->") == 2
    assert "[SPEAKER_00] First\nsecond\nthird\nfourth\n\n" in output
    if render is render_srt:
        assert "\n\n2\n00:00:02,000" in output
    assert [segment.text for segment in parse_srt_or_vtt(output).segments] == [
        "First second third fourth",
        "Last",
    ]
    assert doc.segments[0].text == text


def test_empty_document() -> None:
    doc = TranscriptDoc("en")
    assert render_srt(doc) == render_txt(doc) == ""
    assert render_vtt(doc) == "WEBVTT\n\n"
    assert json.loads(render_json(doc))["segments"] == []


def test_parse_formats() -> None:
    assert parse_formats(" JSON ,srt,json") == ["json", "srt"]
    assert parse_formats(["SRT", "VtT, txt", "srt"]) == ["srt", "vtt", "txt"]


@pytest.mark.parametrize("formats", ["", [], "txt,bad", ["vtt", " "]])
def test_invalid_format_avoids_partial_output(doc, tmp_path, formats) -> None:
    with pytest.raises(ConfigError, match="format"):
        write_outputs(doc, tmp_path, "demo", formats)
    assert not list(tmp_path.iterdir())


def test_write_outputs_replace_utf8_lf_and_preserve_json(doc, tmp_path) -> None:
    directory = tmp_path / "nested"
    paths = write_outputs(doc, directory, "video.en", "json,srt,vtt,txt")
    assert paths == {name: directory / f"video.en.{name}" for name in ("json", "srt", "vtt", "txt")}
    assert paths["srt"].read_bytes() == render_srt(doc).encode()
    write_outputs(doc, directory, "video.en", list(paths), include_speaker=False)
    assert json.loads(paths["json"].read_bytes()) == doc.to_dict()
    for name in ("srt", "vtt", "txt"):
        assert b"SPEAKER" not in paths[name].read_bytes()
    assert not list(directory.glob("*.tmp"))


def test_failed_replace_keeps_previous_file_and_removes_temporary(doc, tmp_path, monkeypatch):
    path = tmp_path / "out.txt"
    path.write_bytes(b"old")

    def fail_replace(src, dst):
        assert Path(src).suffix == ".tmp"
        assert Path(src).parent == tmp_path
        assert Path(src).read_bytes() == render_txt(doc).encode()
        assert dst == path
        raise PermissionError("in use")

    monkeypatch.setattr(os, "replace", fail_replace)
    with pytest.raises(PermissionError):
        write_outputs(doc, tmp_path, "out", ["txt"])
    assert list(tmp_path.iterdir()) == [path]
    assert path.read_bytes() == b"old"


def test_output_stem_cannot_escape_directory(doc, tmp_path) -> None:
    with pytest.raises(ConfigError):
        write_outputs(doc, tmp_path, "../elsewhere", "txt")
