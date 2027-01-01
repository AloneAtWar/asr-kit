import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from asr_kit.errors import ASRKitError, ConfigError, FallbackError, TransientError
from asr_kit.workers import _common, protocol
from asr_kit.workers import faster_whisper_worker as fw
from asr_kit.workers import funasr_worker as fun


@pytest.fixture
def worker(tmp_path):
    (tmp_path / "offline_worker.py").write_text(
        """
import os, sys
from asr_kit import errors
from asr_kit.workers.protocol import worker_entrypoint

def handle(req):
    print("SDK progress")
    os.write(1, b"native noise")
    if req.get("crash"):
        os.write(2, b"token=secretvalue")
        os._exit(13)
    if req.get("error"):
        raise getattr(errors, req["error"])(
            "message", code="SPECIFIC", suggested_action="try this", details={"device": 3}
        )
    if req.get("other"):
        raise ValueError("token=secretvalue")
    return {"echo": req, "env": os.environ["TEST_VAR"], "argv": sys.argv}

raise SystemExit(worker_entrypoint(handle))
""",
        encoding="utf-8",
    )

    def run(request):
        return protocol.run_worker(
            Path(sys.executable),
            "offline_worker",
            request,
            env={"PYTHONPATH": str(tmp_path), "TEST_VAR": "visible"},
            timeout_sec=15,
        )

    return run


def test_real_worker_protocol_with_native_logs(worker, capsys):
    result = worker({"text": "语音", "extra": [1, 2]})
    assert result["ok"] and result["env"] == "visible"
    assert result["echo"] == {"text": "语音", "extra": [1, 2]}
    assert not Path(result["argv"][2]).exists() and not Path(result["argv"][4]).exists()
    assert not capsys.readouterr().out


@pytest.mark.parametrize("kind", [ASRKitError, TransientError, FallbackError, ConfigError])
def test_structured_worker_errors(worker, kind):
    with pytest.raises(kind) as error:
        worker({"error": kind.__name__})
    assert type(error.value) is kind
    assert str(error.value) == "message"
    assert error.value.code == "SPECIFIC"
    assert error.value.suggested_action == "try this"
    assert error.value.details == {"device": 3}


@pytest.mark.parametrize(
    ("mode", "code"), [("other", "WORKER_FAILED"), ("crash", "WORKER_CRASHED")]
)
def test_worker_crash_or_unexpected_exception(worker, mode, code):
    with pytest.raises(FallbackError) as err:
        worker({mode: True})
    assert err.value.code == code
    assert "secretvalue" not in str(err.value.to_dict())
    if mode == "crash":
        assert err.value.details["returncode"] == 13


def test_worker_launch_timeout_cleans_files(monkeypatch):
    mock = Mock(side_effect=TransientError("timeout"))
    monkeypatch.setattr(protocol, "run_cmd", mock)
    with pytest.raises(TransientError):
        protocol.run_worker(Path(sys.executable), "module", {})
    argv = mock.call_args.args[0]
    assert not Path(argv[4]).exists() and not Path(argv[6]).exists()


@pytest.fixture
def job(tmp_path):
    return {
        "media_path": "audio.mp3",
        "model": "small",
        "repo_id": "org/repo",
        "device": "auto",
        "device_index": 1,
        "language": "auto",
        "batch_size": 8,
        "compute_type": "float16",
        "progress_file": str(tmp_path / "progress.json"),
        "beam_size": 3,
        "min_silence_duration_ms": 350,
        "hotwords": "Orca",
        "prompt": "Names",
    }


@pytest.fixture
def whisper(monkeypatch):
    monkeypatch.setitem(
        sys.modules, "ctranslate2", SimpleNamespace(get_cuda_device_count=lambda: 2)
    )
    module = SimpleNamespace(WhisperModel=Mock(), BatchedInferencePipeline=Mock())
    monkeypatch.setitem(sys.modules, "faster_whisper", module)
    monkeypatch.setattr(fw, "register_nvidia_dll_dirs", Mock())
    return module


def _info():
    return SimpleNamespace(duration=20.0, language="en", language_probability=0.95)


def _stream(count=1):
    return (SimpleNamespace(text=" hello ", start=i, end=i + 1) for i in range(count))


def test_batched_progress_and_options(whisper, job, monkeypatch):
    runner = whisper.BatchedInferencePipeline.return_value
    runner.transcribe.return_value = (_stream(12), _info())
    progress = Mock(wraps=protocol.write_progress_atomic)
    monkeypatch.setattr(_common, "write_progress_atomic", progress)
    result = fw.handle_request(job)
    fw.register_nvidia_dll_dirs.assert_called_once()
    whisper.WhisperModel.assert_called_once_with(
        "org/repo", device="cuda", device_index=1, compute_type="float16"
    )
    runner.transcribe.assert_called_once_with(
        "audio.mp3",
        language=None,
        beam_size=3,
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 350},
        initial_prompt="Names",
        hotwords="Orca",
        batch_size=8,
    )
    assert result["segment_count"] == 12
    assert result["segments"][0]["text"] == "hello"
    meta = result["runtime_meta"]
    assert meta["actual_device"] == "cuda" and meta["batched"] and meta["rtf"] is not None
    updates = [call.args[1] for call in progress.call_args_list]
    assert updates == [
        {"progress": 0.0, "segment_count": 0},
        {"progress": 0.5, "segment_count": 10, "current_seconds": 10, "total_seconds": 20},
        {"progress": 1.0, "segment_count": 12, "current_seconds": 20, "total_seconds": 20},
    ]
    path = Path(job["progress_file"])
    assert json.loads(path.read_bytes()) == updates[-1]
    assert not list(path.parent.glob("*.tmp"))


@pytest.mark.parametrize("device", ["cpu", "auto"])
def test_cpu_uses_requested_precision_and_batch(whisper, job, monkeypatch, device):
    monkeypatch.setattr(sys.modules["ctranslate2"], "get_cuda_device_count", lambda: 0)
    job.update(device=device, compute_type="float32", batch_size=3)
    runner = whisper.BatchedInferencePipeline.return_value
    runner.transcribe.return_value = (_stream(), _info())
    meta = fw.handle_request(job)["runtime_meta"]
    whisper.WhisperModel.assert_called_once_with(
        "org/repo", device="cpu", device_index=0, compute_type="float32"
    )
    assert runner.transcribe.call_args.kwargs["batch_size"] == 3
    assert meta["compute_type"] == "float32" and meta["batch_size"] == 3
    assert meta["batched"] and meta["fallback_reason"] is None


def test_auto_cpu_recomputes_host_gpu_defaults(whisper, job, monkeypatch):
    monkeypatch.setattr(sys.modules["ctranslate2"], "get_cuda_device_count", lambda: 0)
    job["cpu_options"] = {"compute_type": "auto", "batch_size": "auto"}
    whisper.WhisperModel.return_value.transcribe.return_value = (_stream(), _info())
    meta = fw.handle_request(job)["runtime_meta"]
    assert (meta["actual_device"], meta["compute_type"], meta["batch_size"]) == ("cpu", "int8", 1)
    assert meta["fallback_reason"] is None


def test_cpu_batch_reduction_names_the_actual_device(whisper, job):
    runner = whisper.BatchedInferencePipeline.return_value
    runner.transcribe.side_effect = [MemoryError(), (_stream(), _info())]
    meta = fw.handle_request({**job, "device": "cpu", "compute_type": "float32"})["runtime_meta"]
    assert meta["batch_size"] == 4 and meta["fallback_reason"].startswith("CPU")


def test_oom_during_lazy_iteration_restarts_with_smaller_batches(whisper, job):
    attempts = []

    def broken():
        yield from _stream()
        raise RuntimeError("CUDA out of memory")

    def invoke(path, **kwargs):
        batch = kwargs.get("batch_size", 1)
        attempts.append(batch)
        return (broken() if batch > 1 else _stream(), _info())

    whisper.BatchedInferencePipeline.return_value.transcribe.side_effect = invoke
    whisper.WhisperModel.return_value.transcribe.side_effect = invoke
    result = fw.handle_request(job)
    assert attempts == [8, 4, 2, 1]
    assert result["segment_count"] == 1
    assert result["runtime_meta"]["batch_size"] == 1
    assert result["runtime_meta"]["actual_device"] == "cuda"
    assert not result["runtime_meta"]["batched"]


@pytest.mark.parametrize("stage", ["init", "decode"])
def test_cuda_library_error_switches_only_auto_to_cpu(whisper, job, stage):
    devices = []

    def create(repo, **kwargs):
        devices.append((kwargs["device"], kwargs["compute_type"]))
        if kwargs["device"] == "cuda":
            if stage == "init":
                raise RuntimeError("cublas library missing")
            return Mock(transcribe=Mock(side_effect=RuntimeError("CUDNN failed")))
        return Mock(transcribe=Mock(return_value=(_stream(), _info())))

    whisper.WhisperModel.side_effect = create
    if stage == "decode":
        job["batch_size"] = 1
    meta = fw.handle_request(job)["runtime_meta"]
    assert devices == [("cuda", "float16"), ("cpu", "int8")]
    assert meta["actual_device"] == "cpu" and meta["fallback_reason"]
    assert meta["batch_size"] == 1 and not meta["batched"]
    with pytest.raises(FallbackError):
        fw.handle_request({**job, "device": "cuda"})
    assert devices[-1] == ("cuda", "float16") and len(devices) == 3


def test_whisper_old_signature_and_no_pipeline(whisper, job):
    del whisper.BatchedInferencePipeline

    class Old:
        def transcribe(self, path, language, beam_size, vad_filter, vad_parameters, initial_prompt):
            return _stream(), _info()

    whisper.WhisperModel.return_value = Old()
    assert fw.handle_request(job)["runtime_meta"]["batch_size"] == 1


def test_whisper_lid_does_not_decode(whisper, job):
    def fail():
        pytest.fail("must not decode segments")
        yield

    whisper.WhisperModel.return_value.transcribe.return_value = (fail(), _info())
    assert fw.handle_request({**job, "action": "detect_language"}) == {
        "language": "en",
        "probability": 0.95,
    }
    assert not Path(job["progress_file"]).exists()


@pytest.fixture
def funasr(monkeypatch, job):
    module = SimpleNamespace(AutoModel=Mock())
    monkeypatch.setitem(sys.modules, "funasr", module)
    monkeypatch.setitem(
        sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True))
    )
    job.update(
        model="paraformer-zh",
        repo_id="iic/paraformer",
        aux_repos=["iic/vad", "iic/punc"],
        audio_duration_sec=5,
    )
    return module.AutoModel


def test_paraformer_sentences_progress_and_hotwords(funasr, job, monkeypatch):
    funasr.return_value.generate.return_value = [
        {
            "text": "你好",
            "sentence_info": [
                {"start": 50, "end": 800, "text": "你"},
                {"start": 995, "end": 2200, "text": "好"},
            ],
        }
    ]
    progress = Mock(wraps=protocol.write_progress_atomic)
    monkeypatch.setattr(_common, "write_progress_atomic", progress)
    result = fun.handle_request(job)
    kwargs = funasr.call_args.kwargs
    assert kwargs["vad_model"] == "iic/vad" and kwargs["punc_model"] == "iic/punc"
    assert kwargs["hub"] == "ms"
    assert kwargs["device"] == "cuda:1"
    assert funasr.return_value.generate.call_args.kwargs["hotword"] == "Orca"
    assert [(s["start_sec"], s["end_sec"]) for s in result["segments"]] == [
        (0.05, 0.8),
        (0.995, 2.2),
    ]
    assert result["detected_language"] == "zh"
    assert [call.args[1] for call in progress.call_args_list] == [
        {"progress": 0.0, "segment_count": 0, "current_seconds": 0, "total_seconds": 5},
        {"progress": 1.0, "segment_count": 2, "current_seconds": 5, "total_seconds": 5},
    ]


@pytest.mark.parametrize(
    "source,hub,expected",
    [("huggingface", None, "hf"), ("modelscope", None, "ms"), ("modelscope", "hf", "hf")],
)
def test_fun_hub_selection(funasr, job, source, hub, expected):
    funasr.return_value.generate.return_value = [{"text": "test"}]
    fun.handle_request({**job, "source": source, "hub": hub})
    assert funasr.call_args.kwargs["hub"] == expected


@pytest.mark.parametrize(
    ("tokens", "expected"), [([], (0, 5)), ([[100, 200], [400, 500]], (0.1, 0.5))]
)
def test_paraformer_text_and_token_fallback(funasr, job, tokens, expected):
    funasr.return_value.generate.return_value = [{"text": "test", "timestamp": tokens}]
    segment = fun.handle_request({**job, "device": "cpu"})["segments"][0]
    assert (segment["start_sec"], segment["end_sec"]) == expected


@pytest.mark.parametrize("rich", [True, False])
def test_sensevoice_tags_language_and_lid(funasr, job, monkeypatch, rich):
    job.update(model="sensevoice-small", repo_id="iic/SenseVoiceSmall", aux_repos=["iic/vad"])
    post = SimpleNamespace(rich_transcription_postprocess=lambda raw: "processed")
    monkeypatch.setitem(sys.modules, "funasr.utils.postprocess_utils", post if rich else None)
    funasr.return_value.generate.return_value = [{"text": "<|en|><|NEUTRAL|><|Speech|><|woitn|>Hi"}]
    result = fun.handle_request(job)
    assert "punc_model" not in funasr.call_args.kwargs
    args = funasr.return_value.generate.call_args.kwargs
    assert args["language"] == "auto" and args["use_itn"]
    assert result["segments"][0]["text"] == ("processed" if rich else "Hi")
    assert result["detected_language"] == "en"
    assert fun.handle_request({**job, "action": "detect_language"})["language"] == "en"


def test_funasr_cuda_oom_and_strict_device(funasr, job, monkeypatch):
    funasr.return_value.generate.side_effect = [
        RuntimeError("CUDA out of memory"),
        [{"text": "你好"}],
    ]
    meta = fun.handle_request(job)["runtime_meta"]
    assert [call.kwargs["device"] for call in funasr.call_args_list] == ["cuda:1", "cpu"]
    assert meta["actual_device"] == "cpu" and "memory" in meta["fallback_reason"]
    funasr.side_effect = RuntimeError("CUDA out of memory")
    with pytest.raises(FallbackError) as error:
        fun.handle_request({**job, "device": "cuda"})
    assert error.value.code == "CUDA_OOM"
    monkeypatch.setattr(sys.modules["torch"].cuda, "is_available", lambda: False)
    with pytest.raises(FallbackError) as error:
        fun.handle_request({**job, "device": "cuda"})
    assert error.value.code == "CUDA_UNAVAILABLE"


@pytest.mark.parametrize("case", ["ok", "invalid", "structured", "unexpected"])
def test_entrypoint_writes_one_response(tmp_path, case, capsys):
    req = tmp_path / "in.json"
    response = tmp_path / "out.json"
    req.write_bytes(b"[]" if case == "invalid" else b"{}")

    def handler(payload):
        print("backend detail")
        if case == "structured":
            raise ConfigError("invalid model", code="INVALID_MODEL")
        if case == "unexpected":
            raise RuntimeError("token=private")
        return {"data": "done"}

    status = protocol.worker_entrypoint(
        handler, ["--request", str(req), "--response", str(response)]
    )
    reply = json.loads(response.read_bytes())
    captured = capsys.readouterr()
    assert not captured.out
    assert ("backend detail" in captured.err) == (case != "invalid")
    assert not list(tmp_path.glob("*.tmp"))
    if case == "ok":
        assert status == 0 and reply == {"ok": True, "data": "done"}
    else:
        assert not reply["ok"] and status == 2 and "private" not in str(reply)
        assert (
            reply["error"]["code"]
            == {
                "invalid": "CONFIG_ERROR",
                "structured": "INVALID_MODEL",
                "unexpected": "WORKER_FAILED",
            }[case]
        )


def test_invalid_progress_destination_is_not_fallbackable(job, tmp_path):
    job["progress_file"] = str(tmp_path)
    with pytest.raises(ConfigError) as error:
        fw.handle_request(job)
    assert error.value.code == "PROGRESS_WRITE_FAILED" and not error.value.fallbackable
    with pytest.raises(ConfigError):
        fw.handle_request({"action": "invalid"})


def test_no_vad_clip_error_uses_unbatched_decode(whisper, job):
    whisper.BatchedInferencePipeline.return_value.transcribe.side_effect = RuntimeError(
        "No clip timestamps found."
    )
    whisper.WhisperModel.return_value.transcribe.return_value = (_stream(), _info())
    result = fw.handle_request({**job, "vad_filter": False})
    assert not result["runtime_meta"]["batched"]
    assert "clip timestamps" in result["runtime_meta"]["fallback_reason"]
    assert not whisper.WhisperModel.return_value.transcribe.call_args.kwargs["vad_filter"]


def test_auto_discovery_failure_is_visible(whisper, job, monkeypatch):
    monkeypatch.setattr(
        sys.modules["ctranslate2"],
        "get_cuda_device_count",
        Mock(side_effect=OSError("CUDA missing")),
    )
    whisper.WhisperModel.return_value.transcribe.return_value = (_stream(), _info())
    meta = fw.handle_request(job)["runtime_meta"]
    assert meta["actual_device"] == "cpu" and "CUDA missing" in meta["fallback_reason"]


def test_unrelated_error_does_not_trigger_gpu_retry(whisper, job):
    whisper.BatchedInferencePipeline.return_value.transcribe.side_effect = RuntimeError(
        "missing room audio"
    )
    with pytest.raises(FallbackError, match="room audio"):
        fw.handle_request(job)
    whisper.WhisperModel.assert_called_once()


def _fake_sherpa_module(monkeypatch, segments, *, fail_providers=()):
    providers_seen = []

    class FakeResult(list):
        def sort_by_start_time(self):
            return sorted(self, key=lambda item: item.start)

    class FakeDiarizer:
        sample_rate = 16000

        def __init__(self, config):
            provider = config.segmentation.provider
            providers_seen.append(provider)
            if provider in fail_providers:
                raise RuntimeError(f"{provider} provider failed")
            self.config = config

        def process(self, samples):
            self.samples = samples
            return FakeResult(segments)

    module = SimpleNamespace(
        OfflineSpeakerSegmentationPyannoteModelConfig=lambda **kw: SimpleNamespace(**kw),
        OfflineSpeakerSegmentationModelConfig=lambda **kw: SimpleNamespace(**kw),
        SpeakerEmbeddingExtractorConfig=lambda **kw: SimpleNamespace(**kw),
        FastClusteringConfig=lambda **kw: SimpleNamespace(**kw),
        OfflineSpeakerDiarizationConfig=lambda **kw: SimpleNamespace(**kw, validate=lambda: True),
        OfflineSpeakerDiarization=FakeDiarizer,
    )
    monkeypatch.setitem(sys.modules, "sherpa_onnx", module)
    return providers_seen


def _make_wav(path, *, rate=16000, channels=1, frames=b"\x00\x00" * 160):
    import wave

    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(frames)
    return path


def test_sherpa_worker_normalizes_speaker_ids_in_order(tmp_path, monkeypatch):
    from asr_kit.workers import sherpa_onnx_worker as sherpa_worker

    wav = _make_wav(tmp_path / "sample.wav")
    segments = [
        SimpleNamespace(start=2.0, end=3.5, speaker=7),
        SimpleNamespace(start=0.2, end=1.4, speaker=3),
        SimpleNamespace(start=3.6, end=4.0, speaker=3),
        SimpleNamespace(start=1.5, end=1.5, speaker=9),
    ]
    providers = _fake_sherpa_module(monkeypatch, segments)
    reply = sherpa_worker.handle_request(
        {
            "audio_path": str(wav),
            "segmentation_model": "seg.onnx",
            "embedding_model": "emb.onnx",
            "device": "cpu",
            "num_speakers": 2,
            "cluster_threshold": 0.45,
        }
    )
    assert providers == ["cpu"]
    assert reply["actual_device"] == "cpu" and reply["fallback_reason"] is None
    assert reply["turns"] == [
        {"start_sec": 0.2, "end_sec": 1.4, "speaker": "SPEAKER_00"},
        {"start_sec": 2.0, "end_sec": 3.5, "speaker": "SPEAKER_01"},
        {"start_sec": 3.6, "end_sec": 4.0, "speaker": "SPEAKER_00"},
    ]


def test_sherpa_worker_cuda_fallback_and_strict_error(tmp_path, monkeypatch):
    from asr_kit.workers import sherpa_onnx_worker as sherpa_worker

    wav = _make_wav(tmp_path / "sample.wav")
    segments = [SimpleNamespace(start=0.0, end=1.0, speaker=2)]
    providers = _fake_sherpa_module(monkeypatch, segments, fail_providers={"cuda"})
    req = {
        "audio_path": str(wav),
        "segmentation_model": "seg.onnx",
        "embedding_model": "emb.onnx",
        "device": "auto",
        "try_cuda": True,
    }
    reply = sherpa_worker.handle_request(req)
    assert providers == ["cuda", "cpu"]
    assert reply["actual_device"] == "cpu"
    assert "CUDA unavailable" in reply["fallback_reason"]

    with pytest.raises(FallbackError) as error:
        sherpa_worker.handle_request({**req, "device": "cuda"})
    assert error.value.code == "CUDA_UNAVAILABLE"


def test_sherpa_worker_empty_and_invalid_wav(tmp_path, monkeypatch):
    from asr_kit.workers import sherpa_onnx_worker as sherpa_worker

    _fake_sherpa_module(monkeypatch, [])
    empty = _make_wav(tmp_path / "empty.wav", frames=b"")
    reply = sherpa_worker.handle_request(
        {
            "audio_path": str(empty),
            "segmentation_model": "seg.onnx",
            "embedding_model": "emb.onnx",
        }
    )
    assert reply["turns"] == []

    bad = _make_wav(tmp_path / "stereo.wav", channels=2)
    with pytest.raises(ConfigError) as error:
        sherpa_worker.handle_request(
            {
                "audio_path": str(bad),
                "segmentation_model": "seg.onnx",
                "embedding_model": "emb.onnx",
            }
        )
    assert error.value.code == "INVALID_MEDIA"


def test_sherpa_worker_progress_callback(tmp_path, monkeypatch):
    from asr_kit.workers import sherpa_onnx_worker as sherpa_worker

    wav = _make_wav(tmp_path / "sample.wav")
    progress_file = tmp_path / "diar_progress.json"

    class ProgressDiarizer:
        sample_rate = 16000

        def __init__(self, config):
            self.config = config

        def process(self, samples, callback=None):
            if callback:
                callback(1, 4)
                callback(4, 4)
            return [SimpleNamespace(start=0.0, end=1.0, speaker=0)]

    module = SimpleNamespace(
        OfflineSpeakerSegmentationPyannoteModelConfig=lambda **kw: SimpleNamespace(**kw),
        OfflineSpeakerSegmentationModelConfig=lambda **kw: SimpleNamespace(**kw),
        SpeakerEmbeddingExtractorConfig=lambda **kw: SimpleNamespace(**kw),
        FastClusteringConfig=lambda **kw: SimpleNamespace(**kw),
        OfflineSpeakerDiarizationConfig=lambda **kw: SimpleNamespace(**kw, validate=lambda: True),
        OfflineSpeakerDiarization=ProgressDiarizer,
    )
    monkeypatch.setitem(sys.modules, "sherpa_onnx", module)
    reply = sherpa_worker.handle_request(
        {
            "audio_path": str(wav),
            "segmentation_model": "seg.onnx",
            "embedding_model": "emb.onnx",
            "device": "cpu",
            "progress_file": str(progress_file),
        }
    )
    assert len(reply["turns"]) == 1
    assert json.loads(progress_file.read_bytes()) == {
        "stage": "diarization",
        "progress": 1.0,
        "processed_chunks": 4,
        "total_chunks": 4,
    }


def test_whisper_word_timestamps_enabled_on_request(whisper, job):
    runner = whisper.BatchedInferencePipeline.return_value
    words = [
        SimpleNamespace(start=0.0, end=0.5, word="Hello"),
        SimpleNamespace(start=0.5, end=1.0, word=" world"),
    ]
    runner.transcribe.return_value = (
        iter([SimpleNamespace(text=" Hello world ", start=0.0, end=1.0, words=words)]),
        _info(),
    )
    result = fw.handle_request({**job, "word_timestamps": True})
    assert runner.transcribe.call_args.kwargs["word_timestamps"] is True
    assert result["segments"][0]["words"] == [
        {"start_sec": 0.0, "end_sec": 0.5, "text": "Hello"},
        {"start_sec": 0.5, "end_sec": 1.0, "text": " world"},
    ]


def test_funasr_vad_max_segment_and_fa_zh_forced_alignment(funasr, job, monkeypatch):
    load_mod = SimpleNamespace(load_audio_text_image_video=lambda path, fs=16000: [0.0] * 160000)
    monkeypatch.setitem(sys.modules, "funasr.utils.load_utils", load_mod)
    asr_model = Mock()
    asr_model.generate.return_value = [
        {
            "text": "你好\u3002AI很好\uff01",
            "sentence_info": [
                {"start": 1000, "end": 5000, "text": "你好AI很好", "timestamp": []},
            ],
        }
    ]
    fa_model = Mock()
    fa_model.generate.return_value = [
        {
            "text": "你 好 AI 很 好",
            "timestamp": [[0, 300], [300, 600], [700, 1100], [1100, 1400], [1400, 1700]],
        }
    ]
    funasr.side_effect = [asr_model, fa_model]
    job.update(
        source="huggingface",
        hub="hf",
        repo_id="funasr/paraformer-zh",
        aux_repos=["funasr/fsmn-vad", "funasr/ct-punc", "funasr/fa-zh"],
        word_timestamps=True,
    )
    result = fun.handle_request(job)
    assert funasr.call_args_list[0].kwargs["vad_kwargs"] == {"max_single_segment_time": 15000}
    assert funasr.call_args_list[1].kwargs["model"] == "funasr/fa-zh"
    segs = result["segments"]
    assert [(s["text"], s["start_sec"], s["end_sec"]) for s in segs] == [
        ("你好\u3002", 1.0, 1.6),
        ("AI很好\uff01", 1.7, 2.7),
    ]
    assert [w["text"] for w in segs[1]["words"]] == ["AI", "很", "好\uff01"]


def test_funasr_restores_punctuation_when_timestamps_missing_without_fa(funasr, job):
    funasr.return_value.generate.return_value = [
        {
            "text": "第一句\uff0c第二句\u3002",
            "sentence_info": [
                {"start": 0, "end": 1000, "text": "第一句", "timestamp": []},
                {"start": 1000, "end": 2000, "text": "第二句", "timestamp": []},
            ],
        }
    ]
    result = fun.handle_request(job)
    assert [s["text"] for s in result["segments"]] == ["第一句\uff0c", "第二句\u3002"]


def test_sherpa_centroid_consolidation_merges_duplicates_tails_and_respects_max_speakers():
    from asr_kit.workers import sherpa_onnx_worker as sherpa_worker

    # Two distinct speakers A=[1,0,0], B=[0,1,0], duplicate A2=[0.95,0.31,0] (sim 0.95),
    # tiny tail T=[0.4,0.9,0.1] (dur 4s out of 1000s -> <1% and <15s, sim 0.90 to B),
    # plus third speaker C=[0,0,1] (dur 200s).
    centroids = {
        "S0": [1.0, 0.0, 0.0],
        "S1": [0.95, 0.3122, 0.0],
        "S2": [0.0, 1.0, 0.0],
        "S3": [0.0, 0.0, 1.0],
        "S4": [0.35, 0.60, 0.72],
    }
    # Normalize all vectors
    centroids = {k: sherpa_worker._normalize_vec(v) for k, v in centroids.items()}
    durations = {"S0": 500.0, "S1": 120.0, "S2": 400.0, "S3": 200.0, "S4": 4.0}
    mapping = sherpa_worker._consolidate_cluster_map(centroids, durations, merge_sim=0.65)
    # S1 merges into S0 (high sim), S4 tail merges into closest major (S3), leaving 3 speakers.
    assert mapping["S1"] == mapping["S0"]
    assert mapping["S4"] == mapping["S3"]
    assert len(set(mapping.values())) == 3

    # Enforcing max_speakers=2 merges down to 2 speakers.
    capped = sherpa_worker._consolidate_cluster_map(
        centroids, durations, merge_sim=0.65, max_speakers=2
    )
    assert len(set(capped.values())) == 2


def test_sherpa_worker_runs_centroid_consolidation_in_auto_mode(tmp_path, monkeypatch):
    from asr_kit.workers import sherpa_onnx_worker as sherpa_worker

    # 4 seconds of audio so 1.0s turns have >= 0.4s samples.
    wav = _make_wav(tmp_path / "sample.wav", frames=b"\x00\x00" * 16000 * 4)
    segments = [
        SimpleNamespace(start=0.0, end=1.2, speaker=0),
        SimpleNamespace(start=1.3, end=2.5, speaker=1),
        SimpleNamespace(start=2.6, end=3.8, speaker=2),
    ]

    class FakeExtractor:
        def __init__(self, cfg):
            self.calls = 0

        def create_stream(self):
            return SimpleNamespace(
                samples=None,
                accept_waveform=lambda sr, arr: None,
                input_finished=lambda: None,
            )

        def is_ready(self, stream):
            return True

        def compute(self, stream):
            # Cluster 0 and Cluster 2 are the same speaker; Cluster 1 is different.
            vecs = [[1.0, 0.0], [0.0, 1.0], [0.99, 0.1]]
            vec = vecs[self.calls % len(vecs)]
            self.calls += 1
            return vec

    _fake_sherpa_module(monkeypatch, segments)
    monkeypatch.setattr(
        sys.modules["sherpa_onnx"], "SpeakerEmbeddingExtractor", FakeExtractor, raising=False
    )
    reply = sherpa_worker.handle_request(
        {
            "audio_path": str(wav),
            "segmentation_model": "seg.onnx",
            "embedding_model": "emb.onnx",
            "device": "cpu",
            "num_speakers": -1,
        }
    )
    # Cluster 0 and 2 merge into SPEAKER_00; Cluster 1 stays SPEAKER_01.
    assert [t["speaker"] for t in reply["turns"]] == ["SPEAKER_00", "SPEAKER_01", "SPEAKER_00"]
