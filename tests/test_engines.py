import json
import sys
from email import policy
from email.parser import BytesParser
from pathlib import Path
from unittest.mock import Mock
from urllib.error import URLError

import pytest

from asr_kit import models_catalog
from asr_kit.backends import BackendRuntime
from asr_kit.config import HomePaths
from asr_kit.engines import (
    ASR_REGISTRY,
    CloudASREngine,
    FasterWhisperEngine,
    FunASREngine,
    TranscribeOptions,
    base,
    cloud_asr,
)
from asr_kit.errors import ConfigError, FallbackError, TransientError
from asr_kit.gpu import gpu_lock_path
from asr_kit.models import TranscriptDoc


def test_registry():
    assert [(item["name"], item["priority"]) for item in ASR_REGISTRY.describe()] == [
        ("faster-whisper", 10),
        ("funasr", 20),
        ("cloud-asr", 30),
    ]


@pytest.fixture
def media(tmp_path):
    path = tmp_path / "speech.wav"
    path.write_bytes(b"\x00\x01audio")
    return path


@pytest.mark.parametrize("engine", [FasterWhisperEngine, FunASREngine])
@pytest.mark.parametrize(
    ("device", "accelerator", "locked"),
    [
        ("cuda", "cuda", True),
        ("cpu", "cuda", False),
        ("auto", "cuda", True),
        ("auto", "cpu", False),
    ],
)
def test_local_engines_and_lid(tmp_path, media, monkeypatch, engine, device, accelerator, locked):
    paths = HomePaths(tmp_path)
    runtime = BackendRuntime(engine.name, "isolated", Path("other-python"), accelerator)
    monkeypatch.setattr(base, "resolve_backend_runtime", Mock(return_value=runtime))
    probe = Mock(return_value={"devices": [{"index": 1, "memory_free_mb": 4500}]})
    monkeypatch.setattr(base, "probe_nvidia_gpus", probe)
    monkeypatch.setattr(base, "probe_media_duration", Mock(return_value=10))
    lock = gpu_lock_path(1, paths.locks_dir)

    def download(name, **kwargs):
        assert not lock.exists()
        assert kwargs["engine"] == engine.name and kwargs["paths"] == paths
        assert kwargs["mirror"] == "hf-mirror"
        spec = models_catalog.resolve_model_spec(name)
        candidate = models_catalog.download_candidates(spec, mirror=kwargs["mirror"])[0]
        return {
            "source": candidate.source,
            "repo_id": candidate.repo_id,
            "endpoint": candidate.endpoint,
        }

    pull = Mock(side_effect=download)
    monkeypatch.setattr(base, "pull_model", pull)

    def run(python, module, request, env):
        assert lock.exists() == locked
        assert python == runtime.python_path and module == engine.worker_module
        assert env["HF_ENDPOINT"] == "https://hf-mirror.com"
        assert request["hub"] == "hf" and request["source"] == "huggingface"
        assert request["device_index"] == 1
        if request["action"] == "detect_language":
            assert request["language"] is None and request["progress_file"] is None
            assert request["model"] == (
                "tiny" if engine == FasterWhisperEngine else "sensevoice-small"
            )
            return {"language": "zh", "probability": 0.7}
        if engine == FunASREngine:
            assert request["model"] == "paraformer-zh" and len(request["aux_repos"]) == 3
        else:
            assert request["model"] == "large-v3-turbo-ct2"
            assert request["batch_size"] == (4 if locked else 1)
            assert request["compute_type"] == ("int8_float16" if locked else "int8")
            if request["device"] == "auto":
                assert request["cpu_options"] == {"compute_type": "auto", "batch_size": "auto"}
        return TranscriptDoc(
            "zh",
            audio_duration_sec=request.get("audio_duration_sec"),
            runtime_meta={"elapsed_sec": 1.25},
        ).to_dict()

    monkeypatch.setattr(base, "run_worker", run)
    options = TranscribeOptions(
        device=device,
        device_index=1,
        mirror="hf-mirror",
        progress_file=tmp_path / "progress",
        language="zh",
    )
    logger = Mock()
    recognizer = engine({}, paths=paths, logger=logger)
    assert recognizer.is_available()
    doc = recognizer.transcribe(media, options)
    assert doc.audio_duration_sec == 10 and doc.runtime_meta["rtf"] == 0.125
    assert doc.runtime_meta["runtime_mode"] == "isolated"
    assert recognizer.detect_language(media, options) == ("zh", 0.7)
    logger.info.assert_called_once_with(
        f"Transcribing speech.wav with {engine.name} ({engine.default_model}) "
        f"on {device if locked else 'cpu'}"
    )
    assert pull.call_count == 2
    assert not lock.exists()
    if device == "cpu":
        probe.assert_not_called()


def test_missing_engine_and_direct_mode(monkeypatch, media, tmp_path):
    engine = FasterWhisperEngine({}, paths=HomePaths(tmp_path))
    monkeypatch.setattr(base, "resolve_backend_runtime", Mock(return_value=None))
    assert not engine.is_available()
    with pytest.raises(FallbackError):
        engine.transcribe(media, TranscribeOptions())
    runtime = BackendRuntime(engine.name, "direct", Path(sys.executable))
    for spec in (engine.default_model, engine.lid_model):
        repo = models_catalog.resolve_model_spec(spec).repo_id.replace("/", "--")
        (engine.paths.models_dir / "huggingface" / "hub" / f"models--{repo}").mkdir(parents=True)
    monkeypatch.setattr(base, "resolve_backend_runtime", Mock(return_value=runtime))
    monkeypatch.setattr(base, "probe_nvidia_gpus", lambda: {"devices": []})
    run = Mock(return_value={"language": "en", "audio_duration_sec": 5})
    monkeypatch.setattr(base, "run_worker", run)
    assert engine.transcribe(media, TranscribeOptions()).runtime_meta["runtime_mode"] == "direct"
    assert run.call_args.args[2]["device"] == "cpu"
    run.return_value = {"language": None}
    assert engine.detect_language(media, TranscribeOptions()) is None


@pytest.mark.parametrize("hub", ["hf", "ms"])
def test_offline_fun_cache(tmp_path_factory, media, monkeypatch, hub):
    paths = HomePaths(tmp_path_factory.mktemp("e"))
    spec = models_catalog.resolve_model_spec("paraformer-zh")
    source = spec.alt_sources[0] if hub == "hf" else spec
    for repo in (source.repo_id, *source.aux_repos):
        cache = paths.models_dir / source.source
        directory = (
            cache / "hub" / ("models--" + repo.replace("/", "--")) if hub == "hf" else cache / repo
        )
        directory.mkdir(parents=True)
    runtime = BackendRuntime("funasr", "isolated", Path("test-python"), "cpu")
    monkeypatch.setattr(base, "resolve_backend_runtime", Mock(return_value=runtime))
    monkeypatch.setattr(base, "probe_media_duration", lambda path: 2)
    monkeypatch.setattr(base, "pull_model", Mock(side_effect=AssertionError("Unexpected pull")))
    run = Mock(return_value=TranscriptDoc("zh").to_dict())
    monkeypatch.setattr(base, "run_worker", run)
    doc = FunASREngine({}, paths=paths).transcribe(media, TranscribeOptions(device="cpu"))
    request, env = run.call_args.args[2], run.call_args.kwargs["env"]
    assert request["source"] == source.source and request["hub"] == hub
    assert request["repo_id"] == doc.runtime_meta["repo_id"] == source.repo_id
    assert request["aux_repos"] == source.aux_repos
    assert env["HF_HUB_OFFLINE" if hub == "hf" else "FUNASR_MODELSCOPE_LOCAL_ONLY"] == "1"


def test_partial_cache_pulls_with_fallback_before_gpu_lock(monkeypatch, home, media):
    from asr_kit.shell import CmdResult

    runtime = BackendRuntime("funasr", "isolated", Path("test-python"), "cuda")
    for module in (base, models_catalog):
        monkeypatch.setattr(module, "resolve_backend_runtime", Mock(return_value=runtime))
    monkeypatch.setenv("HF_ENDPOINT", "https://old.example")
    monkeypatch.setattr(base, "probe_nvidia_gpus", lambda: {"devices": []})
    monkeypatch.setattr(base, "probe_media_duration", lambda path: 2)
    (home.models_dir / "huggingface" / "hub" / "models--funasr--paraformer-zh").mkdir(parents=True)
    events = []

    def download(argv, **kwargs):
        events.append(argv[3])
        assert kwargs["stream_stderr"]
        if argv[3] == "modelscope":
            return CmdResult(1, "", "504 Gateway Time-out", argv)
        Path(argv[4]).write_text(json.dumps({"paths": argv[5:]}))
        return CmdResult(0, "", "", argv)

    real_lock = base.acquire_gpu_lock

    def acquire(*args, **kwargs):
        events.append("lock")
        return real_lock(*args, **kwargs)

    def worker(python, module, request, *, env):
        events.append("worker")
        assert gpu_lock_path(0, home.locks_dir).exists()
        assert env["HF_ENDPOINT"] == "https://huggingface.co"
        assert request["hub"] == "hf" and request["repo_id"] == "funasr/paraformer-zh"
        assert request["aux_repos"] == ("funasr/fsmn-vad", "funasr/ct-punc", "funasr/fa-zh")
        return TranscriptDoc("zh").to_dict()

    monkeypatch.setattr(models_catalog, "run_cmd", download)
    monkeypatch.setattr(base, "acquire_gpu_lock", acquire)
    monkeypatch.setattr(base, "run_worker", worker)

    def log(message):
        if message.startswith("Transcribing"):
            assert gpu_lock_path(0, home.locks_dir).exists()
            events.append("start")

    logger = Mock()
    logger.info.side_effect = log
    FunASREngine({}, paths=home, logger=logger).transcribe(
        media, TranscribeOptions(device="cuda", stream=True)
    )
    assert events == ["modelscope", "huggingface", "lock", "start", "worker"]


@pytest.fixture
def cloud(http_server, monkeypatch):
    monkeypatch.setenv("CUSTOM_ASR_KEY", "private-123")
    config = {
        "engines": {
            "cloud-asr": {
                "base_url": http_server.url + "/v1/",
                "model": "remote",
                "api_key_env": "CUSTOM_ASR_KEY",
            }
        },
        "retry": {"max_attempts": 2, "base_delay_sec": 0},
    }
    return CloudASREngine(config)


def _multipart(request):
    method, path, headers, data = request
    assert method == "POST" and path == "/v1/audio/transcriptions"
    assert headers["Authorization"] == "Bearer private-123"
    raw = f"Content-Type: {headers['Content-Type']}\r\n\r\n".encode() + data
    parts = BytesParser(policy=policy.default).parsebytes(raw).iter_parts()
    return {
        part.get_param("name", header="content-disposition"): part.get_payload(decode=True)
        for part in parts
    }


def test_cloud_multipart_success_with_retry(cloud, http_server, media):
    cloud.logger = Mock()
    http_server.responses.extend(
        [
            (503, {}),
            (
                200,
                {
                    "language": "en",
                    "duration": 6.5,
                    "segments": [{"start": 0.15, "end": 3.1, "text": "hello"}],
                },
            ),
        ]
    )
    assert cloud.is_available()
    assert cloud.detect_language(media, TranscribeOptions()) is None
    doc = cloud.transcribe(media, TranscribeOptions(language="en", prompt="名字"))
    cloud.logger.info.assert_called_once_with("Transcribing speech.wav with cloud-asr (remote)")
    assert len(http_server.requests) == 2
    assert _multipart(http_server.requests[-1]) == {
        "model": b"remote",
        "response_format": b"verbose_json",
        "language": b"en",
        "prompt": "名字".encode(),
        "file": media.read_bytes(),
    }
    assert (
        doc.provider == "cloud-asr"
        and doc.detected_language == "en"
        and doc.audio_duration_sec == 6.5
    )
    assert doc.segments[0].start_sec == 0.15 and doc.full_text == "hello"
    assert doc.runtime_meta["actual_device"] == "cloud" and doc.runtime_meta["rtf"] is not None
    assert "private-123" not in json.dumps(doc.to_dict())


def test_cloud_text_only_auto_language(cloud, media, http_server, monkeypatch):
    monkeypatch.setattr(cloud_asr, "probe_media_duration", lambda _: 4)
    http_server.responses.append((200, {"text": "hello"}))
    doc = cloud.transcribe(media, TranscribeOptions(model="other"))
    assert doc.segments[0].end_sec == 4
    fields = _multipart(http_server.requests[0])
    assert "language" not in fields and "prompt" not in fields and fields["model"] == b"other"


@pytest.mark.parametrize(
    ("status", "kind", "code"),
    [
        (401, ConfigError, "CLOUD_ASR_AUTH_FAILED"),
        (403, ConfigError, "CLOUD_ASR_AUTH_FAILED"),
        (400, FallbackError, "CLOUD_ASR_REJECTED"),
        (413, FallbackError, "CLOUD_ASR_REJECTED"),
        (429, TransientError, "CLOUD_ASR_HTTP_ERROR"),
        (503, TransientError, "CLOUD_ASR_HTTP_ERROR"),
        (200, FallbackError, "CLOUD_ASR_INVALID_RESPONSE"),
    ],
)
def test_cloud_http_errors(cloud, http_server, media, status, kind, code):
    http_server.responses.extend([(status, b"private-123")] * 2)
    with pytest.raises(kind) as err:
        cloud.transcribe(media, TranscribeOptions())
    assert err.value.code == code
    assert len(http_server.requests) == (2 if kind == TransientError else 1)
    assert "private-123" not in json.dumps(err.value.to_dict())


def test_cloud_network_failure_and_missing_key(cloud, monkeypatch, media):
    send = Mock(side_effect=URLError("private-123"))
    monkeypatch.setattr(cloud_asr, "urlopen", send)
    with pytest.raises(TransientError) as err:
        cloud.transcribe(media, TranscribeOptions())
    assert err.value.code == "CLOUD_ASR_REQUEST_ERROR" and send.call_count == 2
    assert "private-123" not in str(err.value)
    monkeypatch.delenv("CUSTOM_ASR_KEY")
    assert not cloud.is_available()
    with pytest.raises(ConfigError):
        cloud.transcribe(media, TranscribeOptions())


@pytest.mark.parametrize(
    "payload",
    [
        {"unexpected": "missing transcript"},
        {"text": "private-123", "duration": 5},
        {"language": ["en"], "text": "hi", "duration": 2},
        {"segments": [{"start": 3, "end": 1, "text": "bad"}], "duration": 4},
    ],
)
def test_cloud_bad_data_never_enters_a_transcript(cloud, http_server, media, payload):
    http_server.responses.append((200, payload))
    with pytest.raises(FallbackError) as err:
        cloud.transcribe(media, TranscribeOptions())
    assert err.value.code == "CLOUD_ASR_INVALID_RESPONSE"
    assert "private-123" not in str(err.value.to_dict())
