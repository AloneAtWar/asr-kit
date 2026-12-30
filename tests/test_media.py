from unittest.mock import Mock

import pytest

from asr_kit import media
from asr_kit.errors import ConfigError, FallbackError, TransientError
from asr_kit.shell import CmdResult


@pytest.fixture
def source(tmp_path):
    path = tmp_path / "片 段.mp4"
    path.write_bytes(b"media")
    return path


def test_validate_media_file(tmp_path, source):
    assert media.validate_media_file(source) == source.resolve()
    missing = tmp_path / "absent"
    with pytest.raises(ConfigError) as error:
        media.validate_media_file(missing)
    assert error.value.code == "MEDIA_NOT_FOUND"
    missing.touch()
    for path in (missing, tmp_path):
        with pytest.raises(ConfigError) as error:
            media.validate_media_file(path)
        assert error.value.code == "INVALID_MEDIA"


def test_missing_tools(monkeypatch, source):
    monkeypatch.setattr(media.shutil, "which", lambda _: None)
    assert media.probe_media_duration(source) is None
    with pytest.raises(ConfigError) as error:
        media.extract_audio_clip(source, source.with_suffix(".wav"))
    assert error.value.code == "FFMPEG_MISSING"


@pytest.mark.parametrize(
    ("output", "expected"),
    [
        (" 123.4567\n", 123.457),
        ("-1", None),
        ("0", None),
        ("NaN", None),
        ("inf", None),
        ("N/A", None),
        ("", None),
    ],
)
def test_probe_duration(source, monkeypatch, output, expected):
    monkeypatch.setattr(media.shutil, "which", lambda tool: tool)
    run = Mock(return_value=CmdResult(0, output, "", []))
    monkeypatch.setattr(media, "run_cmd", run)
    assert media.probe_media_duration(source) == expected
    run.assert_called_once_with(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(source.resolve()),
        ],
        timeout_sec=15,
    )


@pytest.mark.parametrize("response", [CmdResult(1, "42", "error", []), TransientError("timeout")])
def test_duration_failure_is_optional(source, monkeypatch, response):
    monkeypatch.setattr(media, "find_ffprobe", lambda: "ffprobe")
    monkeypatch.setattr(media, "run_cmd", Mock(side_effect=[response]))
    assert media.probe_media_duration(source) is None


def test_extract_mono_wav(source, monkeypatch, tmp_path):
    target = tmp_path / "new" / "sample.wav"
    monkeypatch.setattr(media, "find_ffmpeg", lambda: "ffmpeg")

    def run(args):
        assert args == [
            "ffmpeg",
            "-y",
            "-i",
            str(source.resolve()),
            "-t",
            "5.5",
            "-vn",
            "-ac",
            "1",
            "-ar",
            "8000",
            "-f",
            "wav",
            str(target),
        ]
        target.write_bytes(b"RIFF")
        return CmdResult(0, "", "", args)

    monkeypatch.setattr(media, "run_cmd", run)
    assert media.extract_audio_clip(source, target, max_sec=5.5, sample_rate=8000) == target
    assert target.read_bytes() == b"RIFF"


@pytest.mark.parametrize("returncode", [0, 1])
def test_missing_output_or_failed_command(source, monkeypatch, returncode):
    monkeypatch.setattr(media, "find_ffmpeg", lambda: "ffmpeg")
    monkeypatch.setattr(
        media, "run_cmd", Mock(return_value=CmdResult(returncode, "", "token=private", []))
    )
    with pytest.raises(FallbackError) as error:
        media.extract_audio_clip(source, source.with_suffix(".wav"))
    assert error.value.code == "AUDIO_EXTRACT_FAILED"
    assert "private" not in str(error.value.details)


def test_reject_invalid_destination_or_settings(source, monkeypatch):
    monkeypatch.setattr(media, "find_ffmpeg", lambda: "ffmpeg")
    run = Mock()
    monkeypatch.setattr(media, "run_cmd", run)
    with pytest.raises(ConfigError):
        media.extract_audio_clip(source, source)
    with pytest.raises(ConfigError):
        media.extract_audio_clip(source, source.with_suffix(".wav"), max_sec=0)
    run.assert_not_called()


def test_reject_hard_link_to_input(source, monkeypatch):
    destination = source.with_suffix(".wav")
    try:
        destination.hardlink_to(source)
    except OSError:
        pytest.skip("Hard links unavailable")
    monkeypatch.setattr(media, "find_ffmpeg", lambda: "ffmpeg")
    monkeypatch.setattr(media, "run_cmd", pytest.fail)
    with pytest.raises(ConfigError, match="different path"):
        media.extract_audio_clip(source, destination)


def test_is_pcm16_mono_wav_and_extract_audio_wav(source, monkeypatch, tmp_path):
    import wave

    good = tmp_path / "mono16k.wav"
    with wave.open(str(good), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(b"\x00\x00" * 16)
    stereo = tmp_path / "stereo.wav"
    with wave.open(str(stereo), "wb") as wav:
        wav.setnchannels(2)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(b"\x00\x00" * 32)
    assert media.is_pcm16_mono_wav(good, sample_rate=16000)
    assert not media.is_pcm16_mono_wav(good, sample_rate=8000)
    assert not media.is_pcm16_mono_wav(stereo, sample_rate=16000)
    assert not media.is_pcm16_mono_wav(source, sample_rate=16000)

    target = tmp_path / "full" / "audio.wav"
    monkeypatch.setattr(media, "find_ffmpeg", lambda: "ffmpeg")

    def run(args):
        assert args == [
            "ffmpeg",
            "-y",
            "-i",
            str(source.resolve()),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            "-f",
            "wav",
            str(target),
        ]
        target.write_bytes(b"RIFF")
        return CmdResult(0, "", "", args)

    monkeypatch.setattr(media, "run_cmd", run)
    assert media.extract_audio_wav(source, target) == target
