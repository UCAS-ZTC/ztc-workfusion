"""Cross-process file primitives: atomic JSON writes, tolerant reads and OS-level file locks.

Locks use msvcrt (Windows) or flock (POSIX). The OS drops them when the holding process dies,
so a crashed runner never leaves a stale lock behind.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

if os.name == "nt":
    import msvcrt
else:  # pragma: no cover - exercised only on POSIX
    import fcntl


def _fsync_file(fh: Any) -> None:
    fh.flush()
    os.fsync(fh.fileno())


def _current_windows_user_sid() -> Optional[str]:
    """Return the current process user's SID string (e.g. 'S-1-5-21-...'), or None on failure."""
    if os.name != "nt":  # pragma: no cover
        return None
    try:
        import ctypes
        from ctypes import wintypes

        advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

        TOKEN_QUERY = 0x0008
        TokenUser = 1

        class _SID_AND_ATTRIBUTES(ctypes.Structure):
            _fields_ = [("Sid", wintypes.LPVOID), ("Attributes", wintypes.DWORD)]

        class _TOKEN_USER(ctypes.Structure):
            _fields_ = [("User", _SID_AND_ATTRIBUTES)]

        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        advapi32.OpenProcessToken.argtypes = (wintypes.HANDLE, wintypes.DWORD, ctypes.POINTER(wintypes.HANDLE))
        advapi32.OpenProcessToken.restype = wintypes.BOOL
        advapi32.GetTokenInformation.argtypes = (
            wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD)
        )
        advapi32.GetTokenInformation.restype = wintypes.BOOL
        advapi32.ConvertSidToStringSidW.argtypes = (wintypes.LPVOID, ctypes.POINTER(wintypes.LPWSTR))
        advapi32.ConvertSidToStringSidW.restype = wintypes.BOOL
        kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
        kernel32.CloseHandle.restype = wintypes.BOOL
        kernel32.LocalFree.argtypes = (wintypes.HLOCAL,)
        kernel32.LocalFree.restype = wintypes.HLOCAL

        token = wintypes.HANDLE()
        if not advapi32.OpenProcessToken(kernel32.GetCurrentProcess(), TOKEN_QUERY, ctypes.byref(token)):
            return None
        try:
            needed = wintypes.DWORD(0)
            advapi32.GetTokenInformation(token, TokenUser, None, 0, ctypes.byref(needed))
            if needed.value == 0:
                return None
            buf = ctypes.create_string_buffer(needed.value)
            if not advapi32.GetTokenInformation(token, TokenUser, buf, needed.value, ctypes.byref(needed)):
                return None
            tu = _TOKEN_USER.from_buffer(buf)
            sid_ptr = wintypes.LPWSTR()
            if not advapi32.ConvertSidToStringSidW(tu.User.Sid, ctypes.byref(sid_ptr)):
                return None
            try:
                return str(sid_ptr.value) if sid_ptr.value else None
            finally:
                kernel32.LocalFree(sid_ptr)
        finally:
            kernel32.CloseHandle(token)
    except Exception as exc:  # noqa: BLE001
        logger.debug("Could not resolve current Windows user SID: %s", exc)
        return None


def restrict_file_to_current_user(path: Path) -> bool:
    """Restrict a secret file to the current user (POSIX 0600; Windows icacls user + SYSTEM + Administrators).

    Best-effort: returns True on success, False if ACL tightening could not be applied (logs at DEBUG).
    """
    if os.name != "nt":  # pragma: no cover - exercised on POSIX
        try:
            os.chmod(path, 0o600)
            return True
        except OSError as exc:
            logger.debug("chmod 0600 failed for %s: %s", path, exc)
            return False
    user_sid = _current_windows_user_sid()
    if not user_sid:
        logger.debug("Skipping icacls ACL hardening for %s: current user SID unavailable", path)
        return False
    cmd = [
        "icacls",
        str(path),
        "/inheritance:r",
        "/grant:r",
        f"*{user_sid}:F",
        "*S-1-5-18:F",
        "*S-1-5-32-544:F",
    ]
    try:
        res = subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            check=False,
            timeout=10,
            creationflags=_NO_WINDOW,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        logger.debug("icacls ACL hardening failed for %s: %s", path, exc)
        return False
    if res.returncode != 0:
        logger.debug("icacls ACL hardening returned %s for %s", res.returncode, path)
        return False
    return True


def atomic_write_text(path: Path, text: str, *, newline: str = "\n", encoding: str = "utf-8") -> None:
    """Write UTF-8 text to a temp file, fsync it, and os.replace it in (retrying Windows sharing violations)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        with open(tmp, "w", encoding=encoding, newline=newline) as fh:
            fh.write(text)
            _fsync_file(fh)
    except BaseException:
        with contextlib.suppress(OSError):
            os.remove(tmp)
        raise
    last_exc: Optional[BaseException] = None
    for _ in range(60):
        try:
            os.replace(tmp, path)
            return
        except PermissionError as exc:  # reader holds the file open on Windows
            last_exc = exc
            time.sleep(0.05)
    with contextlib.suppress(OSError):
        os.remove(tmp)
    raise last_exc  # type: ignore[misc]


def atomic_write_json(path: Path, data: Any) -> None:
    """Write JSON to a temp file, fsync it, and os.replace it in (retrying Windows sharing violations)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(data, fh, ensure_ascii=False, indent=1)
            _fsync_file(fh)
    except BaseException:
        with contextlib.suppress(OSError):
            os.remove(tmp)
        raise
    last_exc: Optional[BaseException] = None
    for _ in range(60):
        try:
            os.replace(tmp, path)
            return
        except PermissionError as exc:  # reader holds the file open on Windows
            last_exc = exc
            time.sleep(0.05)
    with contextlib.suppress(OSError):
        os.remove(tmp)
    raise last_exc  # type: ignore[misc]


def atomic_create_json_if_absent(path: Path, data: Any) -> bool:
    """Atomically write JSON only if `path` does not exist yet. Returns True if created, False if present."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(data, fh, ensure_ascii=False, indent=1)
            _fsync_file(fh)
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
                        _fsync_file(dst_fh)
                    return True
                except FileExistsError:
                    return False
        raise last_exc  # type: ignore[misc]
    finally:
        with contextlib.suppress(OSError):
            os.remove(tmp)


def read_json(path: Path, default: Any = None, *, strict: bool = False) -> Any:
    """Read JSON, retrying briefly on partial/locked files.

    `FileNotFoundError` always returns `default`. When `strict=False` (default, read-only callers),
    unreadable or corrupt files also return `default` after retries. When `strict=True` (used on
    read-modify-write paths), decode/permission/OS errors are re-raised so callers never silently
    overwrite corrupt or locked state with `default`.
    """
    last_exc: Optional[BaseException] = None
    for _ in range(20):
        try:
            with open(path, encoding="utf-8") as fh:
                return json.load(fh)
        except FileNotFoundError:
            return default
        except (PermissionError, json.JSONDecodeError, UnicodeDecodeError) as exc:
            last_exc = exc
            time.sleep(0.05)
        except OSError:
            if strict:
                raise
            return default
    if strict and last_exc is not None:
        raise last_exc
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
