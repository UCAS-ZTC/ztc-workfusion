"""Cross-process file primitives: atomic JSON writes, tolerant reads and OS-level file locks.

Locks use msvcrt (Windows) or flock (POSIX). The OS drops them when the holding process dies,
so a crashed runner never leaves a stale lock behind.
"""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Optional

if os.name == "nt":
    import msvcrt
else:  # pragma: no cover - exercised only on POSIX
    import fcntl


def atomic_write_text(path: Path, text: str, *, newline: str = "\n", encoding: str = "utf-8") -> None:
    """Write UTF-8 text to a temp file and os.replace it in (retrying Windows sharing violations)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        with open(tmp, "w", encoding=encoding, newline=newline) as fh:
            fh.write(text)
    except BaseException:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise
    last_exc: Optional[BaseException] = None
    for _ in range(60):
        try:
            os.replace(tmp, path)
            return
        except PermissionError as exc:  # reader holds the file open on Windows
            last_exc = exc
            time.sleep(0.05)
    try:
        os.remove(tmp)
    except OSError:
        pass
    raise last_exc  # type: ignore[misc]


def atomic_write_json(path: Path, data: Any) -> None:
    """Write JSON to a temp file and os.replace it in (retrying Windows sharing violations)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=1)
    last_exc: Optional[BaseException] = None
    for _ in range(60):
        try:
            os.replace(tmp, path)
            return
        except PermissionError as exc:  # reader holds the file open on Windows
            last_exc = exc
            time.sleep(0.05)
    try:
        os.remove(tmp)
    except OSError:
        pass
    raise last_exc  # type: ignore[misc]


def atomic_create_json_if_absent(path: Path, data: Any) -> bool:
    """Atomically write JSON only if `path` does not exist yet. Returns True if created, False if present."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=1)
    try:
        last_exc: Optional[BaseException] = None
        for _ in range(60):
            try:
                os.link(tmp, path)
                return True
            except FileExistsError:
                return False
            except PermissionError as exc:
                last_exc = exc
                time.sleep(0.05)
            except OSError:
                # Filesystems without hard-link support (e.g. FAT32/exFAT): exclusive create fallback
                try:
                    with open(path, "x", encoding="utf-8", newline="\n") as dst_fh:
                        json.dump(data, dst_fh, ensure_ascii=False, indent=1)
                    return True
                except FileExistsError:
                    return False
        raise last_exc  # type: ignore[misc]
    finally:
        try:
            os.remove(tmp)
        except OSError:
            pass


def read_json(path: Path, default: Any = None) -> Any:
    """Read JSON, retrying briefly on partial/locked files; return default if missing or unreadable."""
    for _ in range(20):
        try:
            with open(path, encoding="utf-8") as fh:
                return json.load(fh)
        except FileNotFoundError:
            return default
        except (PermissionError, json.JSONDecodeError, UnicodeDecodeError):
            time.sleep(0.05)
        except OSError:
            return default
    return default


_INPROC_LOCKS_GUARD = threading.Lock()
_INPROC_LOCKS: dict[str, threading.Lock] = {}


def _inproc_lock_for(path: Path) -> threading.Lock:
    try:
        key = os.path.normcase(os.path.abspath(str(path)))
    except OSError:
        key = str(path)
    with _INPROC_LOCKS_GUARD:
        lk = _INPROC_LOCKS.get(key)
        if lk is None:
            lk = threading.Lock()
            _INPROC_LOCKS[key] = lk
        return lk


class FileLock:
    """Exclusive, non-reentrant lock on a file (one byte), safe across threads and processes."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._fh = None
        self._tlock: Optional[threading.Lock] = None

    @property
    def held(self) -> bool:
        return self._fh is not None

    def try_acquire(self) -> bool:
        if self._fh is not None:
            return True
        tlock = _inproc_lock_for(self.path)
        if not tlock.acquire(blocking=False):
            return False
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            fh = open(self.path, "a+b")
        except BaseException:
            tlock.release()
            raise
        try:
            if os.name == "nt":
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
            else:  # pragma: no cover
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            fh.close()
            tlock.release()
            return False
        self._fh = fh
        self._tlock = tlock
        return True

    def acquire(self, timeout: float = 30.0, poll: float = 0.05) -> bool:
        deadline = time.monotonic() + timeout
        while True:
            if self.try_acquire():
                return True
            if time.monotonic() >= deadline:
                return False
            time.sleep(poll)

    def release(self) -> None:
        fh, self._fh = self._fh, None
        tlock, self._tlock = self._tlock, None
        if fh is not None:
            try:
                if os.name == "nt":
                    fh.seek(0)
                    msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
                else:  # pragma: no cover
                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
            finally:
                fh.close()
        if tlock is not None:
            tlock.release()

    def __enter__(self) -> "FileLock":
        if not self.acquire():
            raise TimeoutError(f"Could not acquire lock {self.path}")
        return self

    def __exit__(self, *exc: object) -> None:
        self.release()


def is_lock_held_elsewhere(path: Path) -> bool:
    """True if another process (or handle) currently holds the lock file."""
    probe = FileLock(path)
    if probe.try_acquire():
        probe.release()
        return False
    return True
