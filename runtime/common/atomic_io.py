"""Atomic file writes with restrictive permissions set before any bytes are written.

Writes stage into a unique sibling temporary file created with
``os.O_WRONLY | os.O_CREAT | os.O_EXCL`` at the requested mode, tighten the open
descriptor with ``os.fchmod`` (where supported by the host OS) before writing
any payload, flush and ``fsync`` the descriptor, and atomically publish the
target with ``os.replace``. This eliminates write-then-``chmod`` TOCTOU windows
where sensitive site files or deployment manifests could briefly exist with
wider umask permissions or partial contents.
"""
from __future__ import annotations

import os
from pathlib import Path
import secrets
from typing import BinaryIO, Callable


def _open_private_temp(target: Path, *, mode: int) -> tuple[Path, int]:
    flags = (
        os.O_WRONLY
        | os.O_CREAT
        | os.O_EXCL
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_BINARY", 0)
    )
    for _ in range(16):
        candidate = target.parent / f".{target.name}.{secrets.token_hex(8)}.tmp"
        try:
            fd = os.open(candidate, flags, mode)
        except FileExistsError:
            continue
        return candidate, fd
    raise FileExistsError(f"Could not allocate a unique temporary file beside {target}")


def atomic_write_stream(
    path: str | os.PathLike[str],
    writer: Callable[[BinaryIO], None],
    *,
    mode: int = 0o600,
    exclusive: bool = False,
    dir_mode: int = 0o700,
) -> Path:
    """Create ``path`` atomically via ``writer(binary_stream)`` with ``mode`` set before writing.

    When ``exclusive=True``, raises ``FileExistsError`` if ``path`` already exists.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True, mode=dir_mode)
    if exclusive and target.exists():
        raise FileExistsError(f"File already exists: {target}")
    tmp, fd = _open_private_temp(target, mode=mode)
    owned_by_stream = False
    try:
        if hasattr(os, "fchmod"):
            os.fchmod(fd, mode)
        with os.fdopen(fd, "wb") as stream:
            owned_by_stream = True
            writer(stream)
            stream.flush()
            os.fsync(stream.fileno())
        if exclusive and target.exists():
            raise FileExistsError(f"File already exists: {target}")
        os.replace(tmp, target)
    except BaseException:
        if not owned_by_stream:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return target


def atomic_write_bytes(
    path: str | os.PathLike[str],
    data: bytes,
    *,
    mode: int = 0o600,
    exclusive: bool = False,
    dir_mode: int = 0o700,
) -> Path:
    """Atomically write ``data`` to ``path`` with ``mode`` enforced before writing."""
    return atomic_write_stream(
        path,
        lambda stream: stream.write(data),
        mode=mode,
        exclusive=exclusive,
        dir_mode=dir_mode,
    )


def atomic_write_text(
    path: str | os.PathLike[str],
    text: str,
    *,
    mode: int = 0o600,
    exclusive: bool = False,
    dir_mode: int = 0o700,
) -> Path:
    """Atomically write UTF-8 LF ``text`` to ``path`` with ``mode`` enforced before writing."""
    return atomic_write_bytes(
        path,
        text.encode("utf-8"),
        mode=mode,
        exclusive=exclusive,
        dir_mode=dir_mode,
    )
