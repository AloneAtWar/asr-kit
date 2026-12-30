import json
import sys
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from asr_kit._files import checked_subdir
from asr_kit.backends import RECIPES, manager
from asr_kit.config import HomePaths
from asr_kit.errors import ConfigError, TransientError
from asr_kit.shell import CmdResult


@pytest.fixture
def paths(tmp_path):
    return HomePaths(tmp_path / "ASR home")


@pytest.fixture
def installer(monkeypatch):
    """Prevent all package installation and GPU discovery during these tests."""

    def execute(argv, **kwargs):
        if "venv" in argv:
            python = manager.venv_python_path(Path(argv[-1]))
            python.parent.mkdir(parents=True, exist_ok=True)
            python.write_bytes(b"python")
        return CmdResult(0, "", "", argv)

    runner = Mock(side_effect=execute)
    monkeypatch.setattr(manager, "run_cmd", runner)
    monkeypatch.setattr(manager.shutil, "which", lambda _: "uv")
    monkeypatch.setattr(manager, "probe_nvidia_gpus", lambda: {"available": False})
    return runner


def test_recipes_and_python_path(paths):
    assert set(RECIPES) == {"faster-whisper", "funasr", "sherpa-onnx"}
    fast = RECIPES["faster-whisper"]
    assert fast.cpu_packages == ("faster-whisper>=1.1.0",)
    assert fast.cuda_packages == (*fast.cpu_packages, "nvidia-cublas-cu12", "nvidia-cudnn-cu12")
    assert not any("torch" in p for p in fast.cuda_packages)
    assert fast.kind == "asr"
    fun = RECIPES["funasr"]
    assert fast.python_version == fun.python_version == "3.11"
    assert fun.kind == "asr"
    assert (
        fun.cpu_packages
        == fun.cuda_packages
        == (
            "torch",
            "torchaudio",
            "funasr>=1.1.0",
            "modelscope>=1.18.0",
            "soundfile",
            "huggingface-hub",
        )
    )
    sherpa = RECIPES["sherpa-onnx"]
    assert sherpa.kind == "diarizer" and sherpa.python_version == "3.11"
    assert sherpa.import_name == "sherpa_onnx"
    assert (
        sherpa.cpu_packages
        == sherpa.cuda_packages
        == (
            "sherpa-onnx>=1.10.0",
            "numpy",
            "huggingface-hub",
        )
    )
    assert (fast.import_name, fun.import_name) == ("faster_whisper", "funasr")
    expected = "Scripts/python.exe" if sys.platform == "win32" else "bin/python"
    assert manager.venv_python_path(paths.root) == paths.root / expected


@pytest.mark.parametrize("cuda", [False, True])
def test_uv_install_and_metadata(paths, installer, monkeypatch, cuda):
    monkeypatch.setattr(manager, "probe_nvidia_gpus", lambda: {"available": cuda})
    logger = Mock()
    summary = manager.install_backend(
        "faster-whisper", paths=paths, logger=logger, python_version="3.12"
    )
    env = paths.envs_dir / "faster-whisper"
    py = manager.venv_python_path(env)
    recipe = RECIPES["faster-whisper"]
    packages = recipe.cuda_packages if cuda else recipe.cpu_packages
    assert [call.args[0] for call in installer.call_args_list] == [
        ["uv", "venv", "--python", "3.12", str(env)],
        ["uv", "pip", "install", "--python", str(py), *packages],
        [str(py), "-c", "import faster_whisper"],
    ]
    metadata = json.loads((env / "asr-kit-env.json").read_bytes())
    assert metadata["installer"] == "uv"
    assert metadata["backend"] == "faster-whisper"
    assert metadata["accelerator"] == ("cuda" if cuda else "cpu")
    assert metadata["python_version"] == "3.12"
    assert datetime.fromisoformat(metadata["installed_at"]).tzinfo
    assert metadata["packages"] == list(packages)
    assert summary["installed"] and summary["python_path"] == str(py)
    assert not list(env.glob("*.tmp"))
    logger.info.assert_called_once()
    assert all(not call.kwargs["stream_stderr"] for call in installer.call_args_list)


@pytest.mark.parametrize("uv", [True, False])
def test_repair_streams_all_long_steps_but_not_import_check(paths, installer, monkeypatch, uv):
    if not uv:
        monkeypatch.setattr(manager.shutil, "which", lambda _: None)
    manager.repair_backend("funasr", paths=paths, stream=True)
    *long_steps, verify = installer.call_args_list
    assert len(long_steps) == (3 if uv else 4)
    assert all(call.kwargs["stream_stderr"] for call in long_steps)
    assert verify.args[0][-1] == "import funasr" and not verify.kwargs["stream_stderr"]


@pytest.mark.parametrize("uv", [True, False])
@pytest.mark.parametrize(("accel", "index"), [("cuda", "cu124"), ("cpu", "cpu")])
def test_only_torch_uses_dedicated_index(paths, installer, monkeypatch, uv, accel, index):
    if not uv:
        monkeypatch.setattr(manager.shutil, "which", lambda _: None)
    mirror = "https://test.example/simple"
    summary = manager.install_backend("funasr", paths=paths, accelerator=accel, mirror=mirror)
    env = paths.envs_dir / "funasr"
    py = str(manager.venv_python_path(env))
    create, *wheels, torch, rest, verify = [call.args[0] for call in installer.call_args_list]
    torch_index = f"https://download.pytorch.org/whl/{index}"
    if uv:
        assert create == ["uv", "venv", "--python", "3.11", str(env)]
        install = ["uv", "pip", "install", "--python", py]
        assert not wheels
    else:
        assert create == [sys.executable, "-m", "venv", str(env)]
        install = [py, "-m", "pip", "install"]
        assert summary["installer"] == "pip"
        assert summary["python_version"] == f"{sys.version_info.major}.{sys.version_info.minor}"
        assert wheels == [
            [*install, "torch", "torchaudio", "--no-deps", "--index-url", torch_index]
        ]
    assert torch == [
        *install,
        "torch",
        "torchaudio",
        *(["--index", torch_index] if uv else []),
        "--index-url",
        torch_index,
        "--extra-index-url",
        mirror,
    ]
    assert rest == [
        *install,
        "funasr>=1.1.0",
        "modelscope>=1.18.0",
        "soundfile",
        "huggingface-hub",
        "--index-url",
        mirror,
    ]
    assert verify == [py, "-c", "import funasr"]


@pytest.mark.parametrize("minor", [11, 14])
def test_pip_fallback_warns_only_for_different_python(paths, installer, monkeypatch, minor):
    monkeypatch.setattr(manager.shutil, "which", lambda _: None)
    host = SimpleNamespace(
        platform=sys.platform,
        executable=sys.executable,
        version_info=SimpleNamespace(major=3, minor=minor),
    )
    monkeypatch.setattr(manager, "sys", host)
    logger = Mock()
    manager.install_backend("funasr", paths=paths, logger=logger)
    torch = installer.call_args_list[-3].args[0]
    assert torch[-2:] == ["--extra-index-url", "https://pypi.org/simple"]
    if minor == 11:
        logger.warning.assert_not_called()
    else:
        logger.warning.assert_called_once()
        message = logger.warning.call_args.args[0]
        assert "uv" in message and "3.11" in message and "3.14" in message


@pytest.mark.parametrize("fail_at", [0, 1, 2])
def test_failed_steps_remove_only_new_environment(paths, installer, fail_at):
    ok = CmdResult(0, "", "", [])
    installer.side_effect = [ok] * fail_at + [CmdResult(1, "", "api_key=private", [])]
    with pytest.raises(ConfigError) as error:
        manager.install_backend("faster-whisper", paths=paths, accelerator="cpu")
    assert error.value.code == "BACKEND_INSTALL_FAILED"
    assert "private" not in str(error.value.details)
    assert not (paths.envs_dir / "faster-whisper").exists()


def test_exception_cleanup_and_preexisting_protection(paths, installer):
    installer.side_effect = TransientError("timeout")
    env = paths.envs_dir / "funasr"
    with pytest.raises(TransientError):
        manager.install_backend("funasr", paths=paths)
    assert not env.exists()
    env.mkdir()
    (env / "keep").write_bytes(b"keep")
    with pytest.raises(ConfigError) as error:
        manager.install_backend("funasr", paths=paths)
    assert error.value.code == "BACKEND_ENV_EXISTS"
    assert (env / "keep").read_bytes() == b"keep"


def test_isolated_resolution_and_direct_fallback(paths, monkeypatch):
    detect = Mock(return_value=object())
    monkeypatch.setattr(manager.importlib.util, "find_spec", detect)
    assert manager.resolve_backend_runtime("cloud-asr", paths=paths) is None
    assert manager.resolve_backend_runtime("funasr", paths=paths, allow_direct=False) is None
    direct = manager.resolve_backend_runtime("funasr", paths=paths)
    assert direct.mode == "direct" and direct.python_path == Path(sys.executable)
    detect.assert_called_once_with("funasr")
    env = paths.envs_dir / "funasr"
    py = manager.venv_python_path(env)
    py.parent.mkdir(parents=True)
    py.touch()
    isolated = manager.resolve_backend_runtime("funasr", paths=paths)
    assert isolated.mode == "isolated" and isolated.accelerator == "unknown"
    assert isolated.env_dir == env and isolated.python_path == py
    meta = env / "asr-kit-env.json"
    meta.write_bytes(b'{"accelerator":"cuda"}')
    assert manager.resolve_backend_runtime("funasr", paths=paths).accelerator == "cuda"
    for invalid in [b"invalid", b'{"backend":"other"}', b"[]"]:
        meta.write_bytes(invalid)
        assert manager.resolve_backend_runtime("funasr", paths=paths) == direct
        assert manager.resolve_backend_runtime("funasr", paths=paths, allow_direct=False) is None


def test_uninstall_and_repair_preserve_accelerator(paths, installer):
    manager.install_backend("funasr", paths=paths, accelerator="cuda")
    env = paths.envs_dir / "funasr"
    marker = env / "old"
    marker.touch()
    with pytest.raises(ConfigError):
        manager.repair_backend("funasr", paths=paths, accelerator="gpu")
    assert marker.exists()
    assert manager.repair_backend("funasr", paths=paths, mirror="tuna")["accelerator"] == "cuda"
    assert not marker.exists()
    assert manager.repair_backend("funasr", paths=paths, accelerator="cpu")["accelerator"] == "cpu"
    assert manager.uninstall_backend("funasr", paths=paths)["removed"]
    assert not env.exists()
    assert not manager.uninstall_backend("funasr", paths=paths)["removed"]


def test_validation_precedes_installer(paths, installer):
    for name in ("cloud-asr", "../other", "not-real"):
        with pytest.raises(ConfigError):
            manager.install_backend(name, paths=paths)
        with pytest.raises(ConfigError):
            manager.uninstall_backend(name, paths=paths)
    with pytest.raises(ConfigError):
        manager.install_backend("funasr", accelerator="gpu", paths=paths)
    with pytest.raises(ConfigError):
        manager.install_backend("funasr", mirror="oops", paths=paths)
    installer.assert_not_called()


def test_refuse_environment_symlink_escape(paths, tmp_path):
    outside = tmp_path / "keep"
    outside.mkdir()
    paths.envs_dir.mkdir(parents=True)
    link = paths.envs_dir / "funasr"
    try:
        link.symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("Directory symlinks unavailable")
    with pytest.raises(ConfigError) as error:
        manager.uninstall_backend("funasr", paths=paths)
    assert error.value.code == "UNSAFE_PATH"
    assert outside.exists()


def test_reject_nonrelative_managed_path(tmp_path):
    root = tmp_path / "nested" / ".."
    child = tmp_path / "child"
    assert child.resolve().is_relative_to(root.resolve())
    with pytest.raises(ConfigError) as error:
        checked_subdir(root, child)
    assert error.value.code == "UNSAFE_PATH"


def test_symlink_root_requires_matching_lexical_path(tmp_path):
    root = tmp_path / "root"
    target = tmp_path / "target"
    target.mkdir()
    try:
        root.symlink_to(target, target_is_directory=True)
    except OSError:
        pytest.skip("Directory symlinks unavailable")
    assert checked_subdir(root, root / "child") == root / "child"
    with pytest.raises(ConfigError) as error:
        checked_subdir(root, target / "child")
    assert error.value.code == "UNSAFE_PATH"


def test_status_is_json_safe_and_never_contains_credentials(paths, installer, monkeypatch):
    manager.install_backend("faster-whisper", paths=paths, accelerator="cpu")
    monkeypatch.setattr(manager.importlib.util, "find_spec", lambda _: None)
    monkeypatch.setenv("CUSTOM_KEY", "do-not-leak")
    config = {"engines": {"cloud-asr": {"api_key_env": "CUSTOM_KEY"}}}
    rows = manager.list_backends(paths=paths, config=config)
    assert "do-not-leak" not in json.dumps(rows)
    fast, fun, sherpa, cloud = rows
    assert fast["backend"] == "faster-whisper" and fast["installed"] and fast["kind"] == "asr"
    assert fast["mode"] == "isolated" and fast["accelerator"] == "cpu"
    assert fast["env_size_bytes"] > 0
    assert fun["mode"] == "none" and not fun["installed"] and fun["kind"] == "asr"
    assert sherpa["backend"] == "sherpa-onnx" and not sherpa["installed"]
    assert sherpa["kind"] == "diarizer"
    assert cloud["mode"] == "api" and cloud["api_key_present"] and cloud["kind"] == "asr"
    monkeypatch.delenv("CUSTOM_KEY")
    assert not manager.list_backends(paths=paths, config=config)[-1]["api_key_present"]
