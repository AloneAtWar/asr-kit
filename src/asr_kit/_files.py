"""Shared file operations for atomic writes and managed directories."""

import os
import stat
from collections.abc import Iterable, Iterator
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


def is_link(info: os.stat_result) -> bool:
    return stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    )


def tree_files(path: Path, *, strict: bool = False) -> Iterator[tuple[Path, os.stat_result]]:
    """Yield files and links with lstat metadata. Never descend into links or junctions."""
    pending = [path]
    while pending:
        entry = pending.pop()
        try:
            info = entry.lstat()
            if is_link(info) or stat.S_ISREG(info.st_mode):
                yield entry, info
            elif stat.S_ISDIR(info.st_mode):
                pending.extend(entry.iterdir())
        except OSError:
            # Sizes are best effort. A scan authorizing deletion must be complete.
            if strict:
                raise


def directory_size(path: Path) -> int:
    """Skip links, junctions and entries removed during a cache or environment scan."""
    return sum(info.st_size for _, info in tree_files(path) if not is_link(info))


def managed_cache_size(paths: Iterable[Path], *, root: Path) -> int:
    """Count each regular file once, including file links within the managed cache."""
    try:
        base = root.resolve(strict=True)
    except (OSError, RuntimeError):
        return 0
    seen: set[tuple[int, int]] = set()
    size = 0
    for path in paths:
        for entry, _ in tree_files(path):
            # Broken/cyclic snapshot links and concurrent downloads are harmless.
            with suppress(OSError, RuntimeError):
                target = entry.resolve(strict=True)
                if not target.is_relative_to(base):
                    continue
                info = target.stat()
                key = (info.st_dev, info.st_ino)
                if stat.S_ISREG(info.st_mode) and key not in seen:
                    seen.add(key)
                    size += info.st_size
    return size
