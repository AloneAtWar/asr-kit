import json
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from asr_kit import models_catalog as catalog
from asr_kit.backends import BackendRuntime
from asr_kit.config import HomePaths
from asr_kit.errors import ConfigError, TransientError
from asr_kit.shell import CmdResult, run_cmd


@pytest.fixture
def paths(tmp_path_factory):
    # Leave room for full ModelScope repo IDs below a long Windows TEMP path.
    return HomePaths(tmp_path_factory.mktemp("m") / "h")


def test_builtin_models_and_case_insensitive_aliases():
    assert [spec.alias for spec in catalog.BUILTIN_MODELS] == [
        "large-v3-turbo-ct2",
        "large-v3",
        "medium",
        "small",
        "base",
        "tiny",
        "paraformer-zh",
        "sensevoice-small",
    ]
    assert catalog.resolve_model_spec("large-v3-turbo") == catalog.BUILTIN_MODELS[0]
    assert catalog.resolve_model_spec("LARGE-V3-TURBO-CT2").repo_id == (
        "deepdml/faster-whisper-large-v3-turbo-ct2"
    )
    for size in ("large-v3", "medium", "small", "base", "tiny"):
        spec = catalog.resolve_model_spec(size, engine="faster-whisper")
        assert spec.repo_id == f"Systran/faster-whisper-{size}"
        assert catalog.resolve_model_spec(spec.repo_id) == spec
    sense = catalog.resolve_model_spec("SenseVoiceSmall")
    assert sense == catalog.resolve_model_spec("sensevoicesmall")
    assert sense.repo_id == "iic/SenseVoiceSmall"
    assert sense.engine == "funasr" and sense.source == "modelscope"
    assert sense.aux_repos == ("iic/speech_fsmn_vad_zh-cn-16k-common-pytorch",)
    para = catalog.resolve_model_spec("paraformer-zh")
    assert (
        para.repo_id
        == "iic/speech_paraformer-large-vad-punc_asr_nat-zh-cn-16k-common-vocab8404-pytorch"
    )
    assert para.aux_repos == (
        *sense.aux_repos,
        "iic/punc_ct-transformer_zh-cn-common-vocab272727-pytorch",
    )


def test_catalog_size_and_vram_estimates(paths):
    rows = catalog.list_models(paths=paths)
    assert {row["alias"]: (row["approx_size_mb"], row["min_vram_mb"]) for row in rows} == {
        "large-v3-turbo-ct2": (1600, 4000),
        "large-v3": (3000, 6000),
        "medium": (1500, 4000),
        "small": (500, 2000),
        "base": (150, 1000),
        "tiny": (75, 1000),
        "paraformer-zh": (900, 2000),
        "sensevoice-small": (900, 2000),
    }


def test_custom_repos_and_user_aliases():
    assert catalog.resolve_model_spec("org/project").engine == "faster-whisper"
    assert catalog.resolve_model_spec("org/project", engine="funasr").source == "modelscope"
    aliases = {
        "tiny": "my-org/replacement",
        "personal": {"engine": "funasr", "repo_id": "org/test", "aux_repos": ["org/vad"]},
        "short": "SenseVoiceSmall",
    }
    config = {"model_aliases": aliases}
    assert catalog.resolve_model_spec("Tiny", config=config).repo_id == "my-org/replacement"
    spec = catalog.resolve_model_spec("personal", config=config)
    assert spec.alias == "personal" and spec.source == "modelscope"
    assert spec.aux_repos == ("org/vad",)
    assert catalog.resolve_model_spec("short", config=config).repo_id == "iic/SenseVoiceSmall"
    with pytest.raises(ConfigError):
        catalog.resolve_model_spec("tiny", engine="funasr")
    with pytest.raises(ConfigError):
        catalog.resolve_model_spec("not-a-model")
    with pytest.raises(ConfigError):
        catalog.resolve_model_spec("bad", config={"model_aliases": {"bad": {"engine": "funasr"}}})
    with pytest.raises(ConfigError):
        catalog.resolve_model_spec("org/test", engine="cloud-asr")


def test_default_and_mirror_environment(paths, monkeypatch):
    monkeypatch.delenv("HF_ENDPOINT", raising=False)
    env = catalog.model_cache_env(paths)
    hf = paths.models_dir / "huggingface"
    assert env["HF_HOME"] == str(hf)
    assert env["HUGGINGFACE_HUB_CACHE"] == env["HF_HUB_CACHE"] == str(hf / "hub")
    assert env["MODELSCOPE_CACHE"] == str(paths.models_dir / "modelscope")
    assert "HF_ENDPOINT" not in env
    monkeypatch.setenv("HF_ENDPOINT", "https://existing.example")
    for mirror in ("default", "modelscope"):
        assert (
            catalog.model_cache_env(paths, mirror=mirror)["HF_ENDPOINT"]
            == "https://existing.example"
        )
    assert (
        catalog.model_cache_env(paths, mirror="hf-mirror")["HF_ENDPOINT"] == "https://hf-mirror.com"
    )
    for custom in ("https://my.example/hf", "http://localhost:8080"):
        assert catalog.model_cache_env(paths, mirror=custom)["HF_ENDPOINT"] == custom
    assert catalog.model_cache_env(paths)["HF_ENDPOINT"] == "https://existing.example"
    assert not paths.root.exists()


@pytest.mark.parametrize(
    "mirror",
    ["bogus", "file:///path", "https://", "http://[invalid", "https://bad host", "https://x:bad"],
)
def test_invalid_mirror(mirror, paths):
    with pytest.raises(ConfigError) as error:
        catalog.model_cache_env(paths, mirror=mirror)
    assert error.value.code == "INVALID_MIRROR"


def _cache(path):
    (path / "subdir").mkdir(parents=True)
    (path / "weights.bin").write_bytes(b"123456")
    (path / "subdir" / "config.json").write_bytes(b"{}")
    return path


def test_hf_cache_install_status_and_removal(tmp_path):
    paths = HomePaths(tmp_path / "ASR data")
    assert len(catalog.list_models(paths=paths)) == 8
    assert not catalog.list_models(paths=paths, installed_only=True)
    root = paths.models_dir / "huggingface" / "hub"
    known = _cache(root / "models--Systran--faster-whisper-base")
    unknown = _cache(root / "models--org--custom-repo")
    (root / "models--org--unfinished folder").mkdir()
    assert catalog.cached_repo_dir("Systran/faster-whisper-base", "huggingface", paths) == known
    info = catalog.get_model_info("base", paths=paths)
    assert info["installed"] and info["size_bytes"] == 8
    assert info["cache_path"] == str(known)
    assert catalog.get_model_info("tiny", paths=paths)["cache_path"] is None
    assert [row["alias"] for row in catalog.list_models(paths=paths, installed_only=True)] == [
        "base",
        "org/custom-repo",
    ]
    assert catalog.list_models(paths=paths, installed_only=True, engine="funasr") == []
    assert catalog.remove_model("base", paths=paths)["removed"]
    assert not known.exists() and unknown.exists()
    assert not catalog.remove_model("base", paths=paths)["removed"]


def test_size_scan_handles_concurrent_cache_removal(paths, monkeypatch):
    repo = _cache(paths.models_dir / "huggingface" / "hub" / "models--Systran--faster-whisper-base")
    disappearing = repo / "subdir"
    original = Path.lstat

    def remove_before_stat(path):
        if path == disappearing and path.exists():
            (path / "config.json").unlink()
            path.rmdir()
        return original(path)

    monkeypatch.setattr(Path, "lstat", remove_before_stat)
    assert catalog.get_model_info("base", paths=paths)["size_bytes"] == 6
    assert not disappearing.exists()


@pytest.mark.parametrize("layout", ["hub/models", "hub", ""])
def test_ms_layouts_and_aux(paths, layout):
    root = paths.models_dir / "modelscope" / layout
    spec = catalog.resolve_model_spec("paraformer-zh")
    cached = _cache(root / spec.repo_id)
    assert catalog.cached_repo_dir(spec.repo_id, "modelscope", paths) == cached
    info = catalog.get_model_info("paraformer-zh", paths=paths)
    assert info["installed"] and not info["aux_installed"]
    assert info["size_bytes"] == 8
    for repo in spec.aux_repos:
        _cache(root / repo)
    custom = _cache(root / "example" / "model")
    assert catalog.get_model_info("paraformer-zh", paths=paths)["aux_installed"]
    assert catalog.get_model_info("example/model", paths=paths)["cache_path"] == str(custom)
    rows = catalog.list_models(paths=paths, installed_only=True)
    assert {row["alias"] for row in rows} == {"paraformer-zh", "example/model"}
    assert len(rows) == 2
    assert catalog.remove_model("paraformer-zh", paths=paths)["removed"]
    assert not cached.exists()
    assert all((root / repo).exists() for repo in spec.aux_repos)
    assert catalog.remove_model("example/model", paths=paths)["removed"]
    assert not custom.exists()


@pytest.mark.parametrize(
    "repo", ["org/../bad", "../bad", "org/..", "/absolute", "C:/Windows", r"org\fake/bad"]
)
def test_reject_repo_path_traversal(paths, repo):
    with pytest.raises(ConfigError):
        catalog.remove_model(repo, paths=paths)
    assert not paths.root.exists()


def test_reject_cache_symlink_escape(paths, tmp_path):
    external = _cache(tmp_path / "keep")
    link = paths.models_dir / "huggingface" / "hub" / "models--my-org--model"
    link.parent.mkdir(parents=True)
    try:
        link.symlink_to(external, target_is_directory=True)
    except OSError:
        pytest.skip("Directory symlinks unavailable")
    with pytest.raises(ConfigError) as error:
        catalog.remove_model("my-org/model", paths=paths)
    assert error.value.code == "UNSAFE_PATH"
    assert (external / "weights.bin").read_bytes() == b"123456"


def test_never_remove_modelscope_layout_root(paths):
    keep = _cache(paths.models_dir / "modelscope" / "hub" / "models" / "org" / "repo")
    assert not catalog.remove_model("hub/models", paths=paths)["removed"]
    assert not catalog.remove_model("models/org", paths=paths)["removed"]
    assert keep.is_dir()


def test_missing_backend_is_actionable(paths, monkeypatch):
    monkeypatch.setattr(catalog, "resolve_backend_runtime", lambda *args, **kwargs: None)
    with pytest.raises(ConfigError) as error:
        catalog.pull_model("tiny", paths=paths)
    assert error.value.code == "BACKEND_NOT_INSTALLED"
    assert error.value.suggested_action == "Run `asr-kit backend install faster-whisper` first."


@pytest.mark.parametrize("name", ["large-v3-turbo", "paraformer-zh", "SenseVoiceSmall"])
def test_pull_uses_isolated_python_cache_env_and_aux_repos(paths, monkeypatch, name):
    model = catalog.resolve_model_spec(name)
    python = paths.envs_dir / model.engine / "python"
    runtime = BackendRuntime(model.engine, "isolated", python)
    resolver = Mock(return_value=runtime)
    monkeypatch.setattr(catalog, "resolve_backend_runtime", resolver)
    repos = [model.repo_id, *model.aux_repos]
    downloads = [f"cached/{repo}" for repo in repos]

    def download(argv, **kwargs):
        result_file = Path(argv[4])
        assert result_file.is_file()
        result_file.write_text(json.dumps({"paths": downloads}), encoding="utf-8")
        return CmdResult(0, "native stdout", "", argv)

    execute = Mock(side_effect=download)
    monkeypatch.setattr(catalog, "run_cmd", execute)
    logger = Mock()
    report = catalog.pull_model(name, paths=paths, mirror="hf-mirror", logger=logger)
    resolver.assert_called_once_with(model.engine, paths=paths)
    args = execute.call_args.args[0]
    assert args[:2] == [str(python), "-c"]
    assert args[3] == model.source and args[5:] == repos
    assert not Path(args[4]).exists()
    assert model.repo_id not in args[2]
    assert execute.call_args.kwargs["env"] == catalog.model_cache_env(paths, mirror="hf-mirror")
    assert report == {
        "alias": model.alias,
        "repo_id": model.repo_id,
        "engine": model.engine,
        "source": model.source,
        "mirror": "hf-mirror",
        "paths": downloads,
    }
    logger.info.assert_called_once()


@pytest.mark.parametrize(
    ("name", "library"), [("tiny", "huggingface_hub"), ("paraformer-zh", "modelscope")]
)
def test_download_ignores_native_stdout(paths, tmp_path, monkeypatch, name, library):
    # Use the real Python subprocess and a local fake downloader. No SDK or network required.
    (tmp_path / f"{library}.py").write_text(
        "import os\n"
        "def snapshot_download(repo):\n"
        "    print('progress')\n"
        "    os.write(1, b'native stdout')\n"
        "    return 'downloaded/' + repo\n",
        encoding="utf-8",
    )
    runtime = BackendRuntime("test", "direct", Path(sys.executable))
    monkeypatch.setattr(catalog, "resolve_backend_runtime", Mock(return_value=runtime))

    def offline_run(argv, *, env, timeout_sec):
        # Disable imports from real site-packages, even if a hub SDK is installed.
        result = run_cmd([argv[0], "-E", "-S", *argv[1:]], cwd=tmp_path, env=env, timeout_sec=10)
        assert "native stdout" in result.stdout
        return result

    monkeypatch.setattr(catalog, "run_cmd", offline_run)
    report = catalog.pull_model(name, paths=paths)
    spec = catalog.resolve_model_spec(name)
    assert report["paths"] == ["downloaded/" + repo for repo in (spec.repo_id, *spec.aux_repos)]


@pytest.mark.parametrize(
    ("code", "output"), [(1, ""), (0, None), (0, "invalid"), (0, '{"paths":[]}')]
)
def test_download_failures(paths, monkeypatch, code, output):
    runtime = BackendRuntime("test", "direct", Path(sys.executable))
    monkeypatch.setattr(catalog, "resolve_backend_runtime", Mock(return_value=runtime))

    def fail(argv, **kwargs):
        report = Path(argv[4])
        if output is None:
            report.unlink()
        else:
            report.write_text(output, encoding="utf-8")
        return CmdResult(code, '{"paths":["ignored"]}', "token=private", argv)

    run = Mock(side_effect=fail)
    monkeypatch.setattr(catalog, "run_cmd", run)
    with pytest.raises(TransientError) as error:
        catalog.pull_model("base", paths=paths)
    assert error.value.code == "MODEL_DOWNLOAD_FAILED"
    assert "private" not in str(error.value.details)
    assert not Path(run.call_args.args[0][4]).exists()


def test_report_removed_on_timeout(paths, monkeypatch):
    runtime = BackendRuntime("test", "direct", Path(sys.executable))
    monkeypatch.setattr(catalog, "resolve_backend_runtime", Mock(return_value=runtime))
    run = Mock(side_effect=TransientError("timeout", code="COMMAND_TIMEOUT"))
    monkeypatch.setattr(catalog, "run_cmd", run)
    with pytest.raises(TransientError) as error:
        catalog.pull_model("base", paths=paths)
    assert error.value.code == "COMMAND_TIMEOUT"
    assert not Path(run.call_args.args[0][4]).exists()
