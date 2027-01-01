"""GPU coordination, hardware discovery and inference tuning without importing torch."""

from __future__ import annotations

import csv
import errno
import importlib.util
import json
import ntpath
import os
import platform
import shutil
import sys
import time
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager, nullcontext, suppress
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from .config import HomePaths
from .errors import ASRKitError, ConfigError, TransientError
from .logging_utils import StderrLogger
from .shell import run_cmd


def is_pid_alive(pid: int) -> bool:
    """Treat denied access as evidence of a live process, never risking its lock."""
    if pid <= 0 or pid > 0xFFFFFFFF:
        return False
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        handle = kernel.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return ctypes.get_last_error() == 5  # ERROR_ACCESS_DENIED
        try:
            code = wintypes.DWORD()
            if not kernel.GetExitCodeProcess(handle, ctypes.byref(code)):
                return True
            return code.value == 259  # STILL_ACTIVE
        finally:
            kernel.CloseHandle(handle)
    else:
        try:
            os.kill(pid, 0)
        except PermissionError:
            return True
        except (ProcessLookupError, OverflowError):
            return False
        return True


def gpu_lock_path(device_index: int = 0, locks_dir: Path | None = None) -> Path:
    return (locks_dir or HomePaths().locks_dir) / f"gpu-{device_index}.lock"


@contextmanager
def _metadata_guard(path: Path, *, wait: bool = False) -> Iterator[bool]:
    """Serialize check/unlink/create across processes and threads.

    Never unlink the guard: all contenders must lock the same inode. Closing
    the descriptor (including on process exit) releases the OS lock.
    """
    with path.with_suffix(".guard").open("a+b") as guard:
        if sys.platform == "win32":
            import msvcrt

            guard.seek(0)
            # LK_LOCK sleeps a full second on each collision, even during release.
            while True:
                try:
                    msvcrt.locking(guard.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError as exc:
                    if exc.errno not in {errno.EACCES, errno.EDEADLOCK}:
                        raise
                    if not wait:
                        yield False
                        return
                    time.sleep(0.005)
        else:
            import fcntl

            flags = fcntl.LOCK_EX if wait else fcntl.LOCK_EX | fcntl.LOCK_NB
            try:
                fcntl.flock(guard, flags)
            except (BlockingIOError, PermissionError):
                if wait:
                    raise
                yield False
                return
        yield True


def _read_owner(path: Path) -> dict[str, Any]:
    """Read old integer PID files and current JSON records."""
    try:
        value = json.loads(path.read_bytes())
    except ValueError:
        return {}
    if isinstance(value, int) and not isinstance(value, bool):
        return {"pid": value}
    return value if isinstance(value, dict) else {}


def _active(path: Path, owner: dict[str, Any]) -> bool:
    pid = owner.get("pid")
    if isinstance(pid, int) and not isinstance(pid, bool):
        return is_pid_alive(pid)
    # A legacy writer may just have created its file without taking the guard.
    stat = path.stat()
    return stat.st_size == 0 and time.time() - stat.st_mtime < 1.0


def _try_acquire(path: Path, metadata: dict[str, Any]) -> tuple[bool, int | None]:
    # Even a zero-timeout request must let an in-flight release finish.
    with _metadata_guard(path, wait=True):
        while True:
            try:
                fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            except FileExistsError:
                if path.is_symlink():
                    raise ConfigError(f"Refusing to follow a GPU lock symlink: {path}") from None
                try:
                    owner = _read_owner(path)
                    if _active(path, owner):
                        return False, owner.get("pid")
                    if _read_owner(path) == owner:
                        path.unlink()
                except FileNotFoundError:
                    pass
                continue
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as stream:
                    metadata["started_at"] = datetime.now(timezone.utc).isoformat()
                    json.dump(metadata, stream, ensure_ascii=False)
            except BaseException:
                path.unlink(missing_ok=True)
                raise
            return True, None


@contextmanager
def acquire_gpu_lock(
    device_index: int = 0,
    *,
    timeout_sec: float = 600.0,
    poll_interval_sec: float = 0.5,
    locks_dir: Path | None = None,
    engine: str | None = None,
    media: str | None = None,
    logger: StderrLogger | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    monotonic_fn: Callable[[], float] = time.monotonic,
) -> Iterator[Path]:
    path = gpu_lock_path(device_index, locks_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    token = uuid4().hex
    metadata = {
        "pid": os.getpid(),
        "token": token,
        "device_index": device_index,
        "engine": engine,
        "media": media,
    }
    start = monotonic_fn()
    logged = False
    while True:
        acquired, pid = _try_acquire(path, metadata)
        if acquired:
            break
        waited = monotonic_fn() - start
        if waited >= timeout_sec:
            raise TransientError(
                f"GPU {device_index} is locked.",
                code="GPU_LOCKED",
                suggested_action="Wait for the current job, increase the lock timeout or use CPU.",
                details={
                    "device_index": device_index,
                    "lock_path": str(path),
                    "pid": pid,
                    "waited_sec": round(waited, 3),
                },
            )
        if logger and not logged:
            logger.info(f"Waiting for GPU {device_index}", pid=pid)
            logged = True
        sleep_fn(min(poll_interval_sec, timeout_sec - waited))
    try:
        yield path
    finally:
        with _metadata_guard(path, wait=True), suppress(FileNotFoundError):
            if _read_owner(path).get("token") == token:
                path.unlink()


def probe_gpu_locks(locks_dir: Path | None = None) -> dict[str, Any]:
    directory = locks_dir or HomePaths().locks_dir
    active: list[dict[str, Any]] = []
    stale: list[dict[str, Any]] = []
    for path in sorted(directory.glob("gpu-*.lock")):
        if path.is_symlink() or not path.is_file():
            continue
        try:
            # On Windows an open reader can prevent the owner from unlinking its file.
            # Use existing guards only. Inspecting a legacy lock must not create files.
            guarded = path.with_suffix(".guard").is_file()
            with _metadata_guard(path, wait=True) if guarded else nullcontext():
                owner = _read_owner(path)
                entries = active if _active(path, owner) else stale
        except FileNotFoundError:
            continue
        owner.pop("token", None)
        owner["lock_path"] = str(path)
        owner.setdefault("device_index", int(path.stem[4:]) if path.stem[4:].isdigit() else None)
        entries.append(owner)
    return {
        "locked": bool(active),
        "active_locks": active,
        "stale_locks": stale,
        "locks_dir": str(directory),
    }


def probe_nvidia_gpus() -> dict[str, Any]:
    tool = shutil.which("nvidia-smi")
    if tool is None and sys.platform == "win32":
        fallback = Path("C:/Windows/System32/nvidia-smi.exe")
        if fallback.is_file():
            tool = str(fallback)
    result: dict[str, Any] = {"available": False, "tool_path": tool, "devices": [], "reason": None}
    if not tool:
        result["reason"] = "nvidia-smi not found"
        return result
    try:
        proc = run_cmd(
            [
                tool,
                "--query-gpu=index,name,memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ],
            timeout_sec=5,
        )
    except ASRKitError as exc:
        result["reason"] = str(exc)
        return result
    if proc.returncode:
        result["reason"] = proc.stderr.strip() or f"nvidia-smi exited with {proc.returncode}"
        return result
    for row in csv.reader(proc.stdout.splitlines(), skipinitialspace=True):
        try:
            index, name, total, free = row
            result["devices"].append(
                {
                    "index": int(index),
                    "name": name.strip(),
                    "memory_total_mb": int(total),
                    "memory_free_mb": int(free),
                }
            )
        except ValueError:
            continue
    result["available"] = bool(result["devices"])
    if not result["available"]:
        result["reason"] = "No usable GPU data from nvidia-smi"
    return result


def probe_hardware() -> dict[str, Any]:
    system, arch = platform.system(), platform.machine()
    return {
        "os": system,
        "platform": platform.platform(),
        "arch": arch,
        "cpu_count": os.cpu_count(),
        "apple_silicon": system == "Darwin" and arch.lower() in {"arm64", "aarch64"},
        "nvidia": probe_nvidia_gpus(),
    }


def recommend_cuda_params(
    free_vram_mb: int | None,
    *,
    compute_type: str = "auto",
    batch_size: int | str = "auto",
    device: str = "cuda",
) -> tuple[str, int]:
    if compute_type == "auto":
        if device == "cpu":
            compute_type = "int8"
        elif free_vram_mb is not None and free_vram_mb <= 7500:
            compute_type = "int8_float16"
        else:
            compute_type = "float16"
    if batch_size != "auto":
        if not str(batch_size).isdecimal() or int(batch_size) <= 0:
            raise ConfigError("batch_size must be 'auto' or a positive integer.")
        return compute_type, int(batch_size)
    if device == "cpu":
        return compute_type, 1
    if free_vram_mb is None:
        return compute_type, 8
    for ceiling, size in ((5000, 4), (9000, 8), (15000, 16)):
        if free_vram_mb < ceiling:
            return compute_type, size
    return compute_type, 24


def find_nvidia_lib_dirs() -> dict[str, Path]:
    """Locate the NVIDIA wheel payloads without importing their Python modules."""
    spec = importlib.util.find_spec("nvidia")
    found: dict[str, Path] = {}
    folders = ("bin", "lib") if sys.platform == "win32" else ("lib", "bin")
    if spec and spec.submodule_search_locations:
        for root in spec.submodule_search_locations:
            for library in ("cublas", "cudnn", "cuda_runtime", "cuda_nvrtc"):
                for folder in folders:
                    path = Path(root) / library / folder
                    if path.is_dir():
                        found.setdefault(library, path.resolve())
                        break
    return found


_DLL_HANDLES: dict[str, object] = {}


def _path_key(path: str) -> str:
    """Normalize a path for Windows PATH comparison, ignoring case and slash style."""
    # ntpath rather than os.path: this runs for Windows only, whatever the host is.
    return ntpath.normcase(ntpath.normpath(path))


def _prepend_dll_path(dirs: Iterable[str]) -> None:
    """Put dirs in front of PATH once each, leaving existing entries untouched."""
    current = os.environ.get("PATH", "")
    entries = current.split(ntpath.pathsep) if current else []
    known = {_path_key(entry) for entry in entries if entry}
    fresh: list[str] = []
    for path in dirs:
        key = _path_key(path)
        if key not in known:
            known.add(key)
            fresh.append(path)
    if fresh:
        os.environ["PATH"] = ntpath.pathsep.join(fresh + entries)


def register_nvidia_dll_dirs() -> list[str]:
    """Expose the NVIDIA wheel DLLs to this process.

    os.add_dll_directory only serves Python's own extension imports. Native
    LoadLibrary calls such as ctranslate2 -> cublas64_12.dll search PATH instead,
    so the directories are prepended there as well, idempotently and whether or
    not a handle could be obtained. Returns the directories whose add_dll_directory
    handles are kept alive for the lifetime of this process.
    """
    if sys.platform == "win32":
        dirs = [str(path) for path in find_nvidia_lib_dirs().values()]
        _prepend_dll_path(dirs)
        if hasattr(os, "add_dll_directory"):
            for key in dirs:
                if key not in _DLL_HANDLES:
                    with suppress(OSError):
                        _DLL_HANDLES[key] = os.add_dll_directory(key)
    return list(_DLL_HANDLES)
