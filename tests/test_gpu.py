import errno
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import UUID

import pytest

from asr_kit import gpu
from asr_kit.errors import ConfigError, TransientError
from asr_kit.shell import CmdResult


def test_pid_liveness():
    assert gpu.is_pid_alive(os.getpid())
    assert not gpu.is_pid_alive(-1)
    assert not gpu.is_pid_alive(0)
    assert not gpu.is_pid_alive(2**40)
    with subprocess.Popen([sys.executable, "-c", "pass"]) as child:
        assert child.wait(timeout=10) == 0
    assert not gpu.is_pid_alive(child.pid)


def test_lock_metadata_per_device_and_release_on_error(tmp_path, monkeypatch):
    monkeypatch.setenv("ASR_KIT_HOME", str(tmp_path))
    first = gpu.gpu_lock_path()
    assert first == tmp_path / "locks" / "gpu-0.lock"
    with (
        pytest.raises(RuntimeError, match="inside"),
        gpu.acquire_gpu_lock(
            engine="funasr",
            media="语音.wav",
        ) as path,
    ):
        assert path == first
        owner = json.loads(first.read_bytes())
        assert owner["pid"] == os.getpid()
        assert UUID(owner["token"]).version == 4
        assert owner["device_index"] == 0
        assert owner["engine"] == "funasr"
        assert owner["media"] == "语音.wav"
        assert datetime.fromisoformat(owner["started_at"]).utcoffset() == timedelta()
        with gpu.acquire_gpu_lock(1, timeout_sec=0) as second:
            assert second == first.with_name("gpu-1.lock")
            assert second.is_file() and first.is_file()
        assert not second.exists()
        raise RuntimeError("inside")
    assert not first.exists()


def test_token_protects_replaced_lock_even_with_same_pid(tmp_path):
    with gpu.acquire_gpu_lock(locks_dir=tmp_path) as path:
        replacement = {"pid": os.getpid(), "token": "another-owner"}
        path.write_text(json.dumps(replacement), encoding="utf-8")
    assert json.loads(path.read_bytes()) == replacement


@pytest.mark.parametrize("content", [b"not json", b"\xff", b"[]", b"42", b'{"pid": 42}'])
def test_stale_lock_recovered_without_sleep(tmp_path, monkeypatch, content):
    path = gpu.gpu_lock_path(locks_dir=tmp_path)
    path.write_bytes(content)
    monkeypatch.setattr(gpu, "is_pid_alive", lambda pid: pid != 42)
    with gpu.acquire_gpu_lock(locks_dir=tmp_path, timeout_sec=0, sleep_fn=pytest.fail):
        assert json.loads(path.read_bytes())["pid"] == os.getpid()
    assert not path.exists()


def test_empty_file_has_grace_period_then_recovers(tmp_path):
    path = gpu.gpu_lock_path(locks_dir=tmp_path)
    path.touch()
    with (
        pytest.raises(TransientError) as exc,
        gpu.acquire_gpu_lock(locks_dir=tmp_path, timeout_sec=0),
    ):
        pytest.fail("a fresh empty file may still be in use")
    assert exc.value.code == "GPU_LOCKED"
    os.utime(path, (1000, 1000))
    with gpu.acquire_gpu_lock(locks_dir=tmp_path, timeout_sec=0):
        assert path.stat().st_size > 0


def test_live_legacy_owner_and_non_destructive_probe(tmp_path):
    active = gpu.gpu_lock_path(locks_dir=tmp_path)
    active.write_text(str(os.getpid()), encoding="utf-8")
    stale = gpu.gpu_lock_path(1, tmp_path)
    stale.write_bytes(b"corrupt")
    with (
        pytest.raises(TransientError) as err,
        gpu.acquire_gpu_lock(locks_dir=tmp_path, timeout_sec=0, monotonic_fn=lambda: 2.0),
    ):
        pytest.fail("lock already held")
    assert err.value.code == "GPU_LOCKED" and err.value.suggested_action
    assert err.value.details == {
        "device_index": 0,
        "lock_path": str(active),
        "pid": os.getpid(),
        "waited_sec": 0.0,
    }
    status = gpu.probe_gpu_locks(tmp_path)
    assert status["locked"] and status["locks_dir"] == str(tmp_path)
    assert status["active_locks"][0]["pid"] == os.getpid()
    assert status["stale_locks"][0]["device_index"] == 1
    assert stale.read_bytes() == b"corrupt"
    assert active.read_text(encoding="utf-8") == str(os.getpid())
    active.unlink()
    assert not gpu.probe_gpu_locks(tmp_path)["locked"]


def test_deadline_caps_sleep_and_logs_once(tmp_path):
    logger = Mock()
    sleeps = []
    with (
        gpu.acquire_gpu_lock(locks_dir=tmp_path),
        pytest.raises(TransientError) as exc,
        gpu.acquire_gpu_lock(
            locks_dir=tmp_path,
            timeout_sec=1.25,
            poll_interval_sec=0.5,
            logger=logger,
            sleep_fn=sleeps.append,
            monotonic_fn=lambda: sum(sleeps),
        ),
    ):
        pytest.fail("unexpected acquisition")
    assert sleeps == [0.5, 0.5, 0.25]
    logger.info.assert_called_once()
    assert exc.value.details["waited_sec"] == 1.25


def test_real_child_releases_lock_while_parent_queues(tmp_path):
    script = """
import os
import sys
from pathlib import Path
from asr_kit.gpu import acquire_gpu_lock

with acquire_gpu_lock(locks_dir=Path(sys.argv[1]), timeout_sec=0):
    print(os.getpid(), flush=True)
    sys.stdin.readline()
"""
    with subprocess.Popen(
        [sys.executable, "-c", script, str(tmp_path)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as child:
        try:
            # On Windows Popen.pid can refer to the venv launcher instead of Python.
            owner = int(child.stdout.readline())
            assert owner != os.getpid()
            assert gpu.probe_gpu_locks(tmp_path)["active_locks"][0]["pid"] == owner

            def release_child(delay):
                assert delay > 0
                child.communicate("release\n", timeout=10)
                assert child.returncode == 0

            with gpu.acquire_gpu_lock(
                locks_dir=tmp_path, timeout_sec=10, sleep_fn=release_child
            ) as lock:
                assert json.loads(lock.read_bytes())["pid"] == os.getpid()
        finally:
            if child.poll() is None:
                child.kill()
    assert not lock.exists()


def test_zero_timeout_waits_for_inflight_release(tmp_path):
    path = gpu.gpu_lock_path(locks_dir=tmp_path)
    path.write_text(str(os.getpid()), encoding="utf-8")
    started = threading.Event()
    finished = threading.Event()

    def acquire():
        started.set()
        try:
            with gpu.acquire_gpu_lock(locks_dir=tmp_path, timeout_sec=0) as lock:
                assert json.loads(lock.read_bytes())["token"]
        finally:
            finished.set()

    with ThreadPoolExecutor(max_workers=1) as pool:
        with gpu._metadata_guard(path, wait=True):
            future = pool.submit(acquire)
            assert started.wait(timeout=5)
            assert not finished.wait(timeout=0.05)
            path.unlink()
        future.result(timeout=5)
    assert not path.exists()


def test_windows_guard_retries_only_lock_contention(tmp_path, monkeypatch):
    path = gpu.gpu_lock_path(locks_dir=tmp_path)
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(errno, "EDEADLOCK", errno.EDEADLK, raising=False)
    lock = Mock(side_effect=[OSError(errno.EDEADLOCK, "busy"), OSError(errno.EACCES, "busy"), None])
    monkeypatch.setitem(sys.modules, "msvcrt", SimpleNamespace(locking=lock, LK_NBLCK=2))
    with gpu._metadata_guard(path, wait=True) as acquired:
        assert acquired
    assert lock.call_count == 3
    lock.side_effect = OSError(errno.EDEADLOCK, "busy")
    with gpu._metadata_guard(path, wait=False) as acquired:
        assert not acquired
    lock.side_effect = OSError(errno.EBADF, "bad descriptor")
    with pytest.raises(OSError, match="bad descriptor"), gpu._metadata_guard(path, wait=True):
        pytest.fail("unexpected acquisition")


def test_posix_zero_timeout_blocks_only_for_metadata(tmp_path, monkeypatch):
    path = gpu.gpu_lock_path(locks_dir=tmp_path)
    monkeypatch.setattr(sys, "platform", "linux")
    flock = Mock()
    fcntl = SimpleNamespace(flock=flock, LOCK_EX=2, LOCK_NB=4)
    monkeypatch.setitem(sys.modules, "fcntl", fcntl)
    with gpu.acquire_gpu_lock(locks_dir=tmp_path, timeout_sec=0):
        assert flock.call_count == 1
    assert [call.args[1] for call in flock.call_args_list] == [fcntl.LOCK_EX, fcntl.LOCK_EX]
    flock.side_effect = BlockingIOError("busy")
    with gpu._metadata_guard(path, wait=False) as acquired:
        assert not acquired
    assert flock.call_args.args[1] == fcntl.LOCK_EX | fcntl.LOCK_NB


def test_simultaneous_stale_recovery_excludes_other_threads(tmp_path):
    gpu.gpu_lock_path(locks_dir=tmp_path).write_bytes(b"stale")
    barrier = threading.Barrier(6)
    critical_section = threading.Lock()

    def compete(_):
        barrier.wait(timeout=10)
        with gpu.acquire_gpu_lock(
            locks_dir=tmp_path, timeout_sec=15, poll_interval_sec=0.01
        ) as path:
            assert critical_section.acquire(blocking=False)
            try:
                token = json.loads(path.read_bytes())["token"]
                time.sleep(0.01)
                assert json.loads(path.read_bytes())["token"] == token
                return token
            finally:
                critical_section.release()

    with ThreadPoolExecutor(max_workers=6) as pool:
        assert len(set(pool.map(compete, range(6)))) == 6


def test_concurrent_probes_do_not_block_owner_release(tmp_path):
    stop = threading.Event()
    observed = threading.Event()

    def watch():
        while not stop.is_set():
            if gpu.probe_gpu_locks(tmp_path)["locked"]:
                observed.set()

    with ThreadPoolExecutor(max_workers=2) as pool:
        readers = [pool.submit(watch) for _ in range(2)]
        try:
            for _ in range(20):
                with gpu.acquire_gpu_lock(
                    locks_dir=tmp_path, timeout_sec=5, poll_interval_sec=0.005
                ):
                    assert observed.wait(timeout=5)
        finally:
            stop.set()
            for reader in readers:
                reader.result()
    assert not gpu.probe_gpu_locks(tmp_path)["locked"]


def test_probe_nvidia_parses_csv_and_skips_unusable_rows(monkeypatch):
    monkeypatch.setattr(gpu.shutil, "which", lambda _: "nvidia-smi")
    result = CmdResult(0, '0, RTX 4090, 24000, 9000\nbad\n1, "Card, two", 1000, 900', "", [])
    run = Mock(return_value=result)
    monkeypatch.setattr(gpu, "run_cmd", run)
    assert gpu.probe_nvidia_gpus() == {
        "available": True,
        "tool_path": "nvidia-smi",
        "reason": None,
        "devices": [
            {"index": 0, "name": "RTX 4090", "memory_total_mb": 24000, "memory_free_mb": 9000},
            {"index": 1, "name": "Card, two", "memory_total_mb": 1000, "memory_free_mb": 900},
        ],
    }
    run.assert_called_once_with(
        [
            "nvidia-smi",
            "--query-gpu=index,name,memory.total,memory.free",
            "--format=csv,noheader,nounits",
        ],
        timeout_sec=5,
    )


@pytest.mark.parametrize(
    "failure",
    [TransientError("timeout"), CmdResult(2, "", "error", []), CmdResult(0, "N/A", "", [])],
)
def test_probe_failure(monkeypatch, failure):
    monkeypatch.setattr(gpu.shutil, "which", lambda _: "nvidia-smi")
    monkeypatch.setattr(gpu, "run_cmd", Mock(side_effect=[failure]))
    result = gpu.probe_nvidia_gpus()
    assert result["reason"] and not result["available"] and result["devices"] == []


def test_missing_tool_and_windows_fallback(monkeypatch):
    monkeypatch.setattr(gpu.shutil, "which", lambda _: None)
    monkeypatch.setattr(gpu.sys, "platform", "win32")
    monkeypatch.setattr(Path, "is_file", lambda _: False)
    assert gpu.probe_nvidia_gpus()["tool_path"] is None
    monkeypatch.setattr(Path, "is_file", lambda _: True)
    monkeypatch.setattr(gpu, "run_cmd", Mock(return_value=CmdResult(0, "0, Test, 1, 1", "", [])))
    result = gpu.probe_nvidia_gpus()
    assert Path(result["tool_path"]).name == "nvidia-smi.exe"
    assert result["available"]


def test_apple_silicon(monkeypatch):
    monkeypatch.setattr(gpu.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(gpu.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(gpu.platform, "platform", lambda: "platform")
    monkeypatch.setattr(gpu, "probe_nvidia_gpus", lambda: {"available": False})
    info = gpu.probe_hardware()
    assert info["apple_silicon"] and not info["nvidia"]["available"]
    assert info["cpu_count"] == os.cpu_count()


@pytest.mark.parametrize(
    ("free", "compute", "batch"),
    [
        (None, "float16", 8),
        (4999, "int8_float16", 4),
        (5000, "int8_float16", 8),
        (7500, "int8_float16", 8),
        (7501, "float16", 8),
        (8999, "float16", 8),
        (9000, "float16", 16),
        (14999, "float16", 16),
        (15000, "float16", 24),
    ],
)
def test_cuda_recommendations(free, compute, batch):
    assert gpu.recommend_cuda_params(free) == (compute, batch)


@pytest.mark.parametrize("invalid", [0, -1, "0", "x", "1.5", True])
def test_bad_batch_sizes(invalid):
    with pytest.raises(ConfigError):
        gpu.recommend_cuda_params(1500, batch_size=invalid)


def test_cpu_and_user_overrides():
    assert gpu.recommend_cuda_params(None, device="cpu") == ("int8", 1)
    for device in ("cpu", "cuda"):
        assert gpu.recommend_cuda_params(
            10, device=device, compute_type="float32", batch_size="3"
        ) == ("float32", 3)


@pytest.mark.parametrize(("system", "preferred"), [("win32", "bin"), ("linux", "lib")])
def test_discover_nvidia_dirs(tmp_path, monkeypatch, system, preferred):
    root = tmp_path / "nvidia"
    libraries = ("cublas", "cudnn", "cuda_runtime", "cuda_nvrtc")
    for library in libraries:
        for folder in ("bin", "lib"):
            (root / library / folder).mkdir(parents=True)
    monkeypatch.setattr(sys, "platform", system)
    monkeypatch.setattr(gpu.importlib.util, "find_spec", lambda _: None)
    assert gpu.find_nvidia_lib_dirs() == {}
    spec = SimpleNamespace(submodule_search_locations=[str(root)])
    monkeypatch.setattr(gpu.importlib.util, "find_spec", lambda _: spec)
    assert gpu.find_nvidia_lib_dirs() == {lib: root / lib / preferred for lib in libraries}


def _patch_nvidia_dirs(monkeypatch, tmp_path):
    """Discover two fake NVIDIA wheel dirs and capture every add_dll_directory call."""
    dirs = {lib: tmp_path / lib for lib in ("cublas", "cudnn")}
    register = Mock(side_effect=lambda _: object())
    monkeypatch.setattr(gpu, "find_nvidia_lib_dirs", lambda: dirs)
    monkeypatch.setattr(gpu, "_DLL_HANDLES", {})
    monkeypatch.setattr(os, "add_dll_directory", register, raising=False)
    return [str(path) for path in dirs.values()], register


def test_register_nvidia_dirs_once(tmp_path, monkeypatch):
    expected, _ = _patch_nvidia_dirs(monkeypatch, tmp_path)
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setenv("PATH", "C:\\Windows")
    monkeypatch.delattr(os, "add_dll_directory", raising=False)
    # Native LoadLibrary calls ignore add_dll_directory, so PATH must expose the dirs anyway.
    assert gpu.register_nvidia_dll_dirs() == []
    assert os.environ["PATH"] == ";".join([*expected, "C:\\Windows"])
    handle = object()
    register = Mock(side_effect=[OSError("unavailable"), handle, handle])
    monkeypatch.setattr(os, "add_dll_directory", register, raising=False)
    assert gpu.register_nvidia_dll_dirs() == [expected[1]]
    assert set(gpu.register_nvidia_dll_dirs()) == set(expected)
    assert set(gpu.register_nvidia_dll_dirs()) == set(expected)
    assert register.call_count == 3
    assert all(item is handle for item in gpu._DLL_HANDLES.values())
    assert os.environ["PATH"] == ";".join([*expected, "C:\\Windows"])


@pytest.mark.parametrize(
    ("initial", "tail"), [(None, ""), ("", ""), ("C:\\Windows;C:\\Tools", ";C:\\Windows;C:\\Tools")]
)
def test_register_nvidia_dirs_prepends_path(tmp_path, monkeypatch, initial, tail):
    expected, register = _patch_nvidia_dirs(monkeypatch, tmp_path)
    monkeypatch.setattr(sys, "platform", "win32")
    if initial is None:
        monkeypatch.delenv("PATH", raising=False)
    else:
        monkeypatch.setenv("PATH", initial)
    assert gpu.register_nvidia_dll_dirs() == expected
    assert os.environ["PATH"] == ";".join(expected) + tail
    assert gpu.register_nvidia_dll_dirs() == expected
    assert os.environ["PATH"] == ";".join(expected) + tail
    assert [call.args for call in register.call_args_list] == [(item,) for item in expected]


def test_register_nvidia_dirs_path_dedup_ignores_case(tmp_path, monkeypatch):
    expected, register = _patch_nvidia_dirs(monkeypatch, tmp_path)
    monkeypatch.setattr(sys, "platform", "win32")
    # Windows matches PATH entries regardless of case, slash style and trailing separators.
    present = expected[0].upper().replace("\\", "/") + "/"
    monkeypatch.setenv("PATH", f"{present};C:\\Windows")
    assert gpu.register_nvidia_dll_dirs() == expected
    assert os.environ["PATH"] == f"{expected[1]};{present};C:\\Windows"
    assert [call.args for call in register.call_args_list] == [(item,) for item in expected]


def test_register_nvidia_dirs_path_dedups_shared_dir(tmp_path, monkeypatch):
    _, register = _patch_nvidia_dirs(monkeypatch, tmp_path)
    shared = tmp_path / "shared"
    monkeypatch.setattr(gpu, "find_nvidia_lib_dirs", lambda: {"cublas": shared, "cudnn": shared})
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setenv("PATH", "C:\\Windows")
    gpu.register_nvidia_dll_dirs()
    assert os.environ["PATH"] == f"{shared};C:\\Windows"
    assert register.call_count == 1


@pytest.mark.parametrize("system", ["linux", "darwin"])
def test_register_nvidia_dirs_off_windows(tmp_path, monkeypatch, system):
    _, register = _patch_nvidia_dirs(monkeypatch, tmp_path)
    monkeypatch.setattr(sys, "platform", system)
    monkeypatch.setenv("PATH", "/usr/bin")
    assert gpu.register_nvidia_dll_dirs() == []
    assert os.environ["PATH"] == "/usr/bin"
    register.assert_not_called()
