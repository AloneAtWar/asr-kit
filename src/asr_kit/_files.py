"""Shared file operations for atomic writes and managed directories."""

import os
import stat
from contextlib import suppress
from pathlib import Path
from tempfile import NamedTemporaryFile

from .errors import ConfigError


def atomic_write_text(path: Path, text: str) -> None:
    """Close the temporary file before replacing the destination on Windows."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n", dir=path.parent, suffix=".tmp", delete=False
        ) as file:
            temporary = Path(file.name)
            file.write(text)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def checked_subdir(root: Path, path: Path) -> Path:
    """Require a strict descendant without symlinks or junctions to other trees."""
    try:
        relative = path.relative_to(root)
    except ValueError as exc:
        raise ConfigError(f"Unsafe managed directory: {path}", code="UNSAFE_PATH") from exc
    base = root.resolve()
    actual = path.resolve()
    if actual == base or not actual.is_relative_to(base) or actual != base / relative:
        raise ConfigError(f"Unsafe managed directory: {path}", code="UNSAFE_PATH")
    return path


def _is_link(info: os.stat_result) -> bool:
    return stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    )


def directory_size(path: Path) -> int:
    """Skip links, junctions and entries removed during a cache or environment scan."""
    size = 0
    for directory, subdirs, files in os.walk(path):
        root = Path(directory)
        children = subdirs.copy()
        subdirs.clear()
        for name in children:
            with suppress(FileNotFoundError):
                if not _is_link((root / name).lstat()):
                    subdirs.append(name)
        for name in files:
            with suppress(FileNotFoundError):
                info = (root / name).lstat()
                if stat.S_ISREG(info.st_mode) and not _is_link(info):
                    size += info.st_size
    return size
