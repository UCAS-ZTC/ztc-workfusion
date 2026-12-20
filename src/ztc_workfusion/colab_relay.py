"""Runner-side file-based Colab exec/fetch/cache_put relay (v1.2.0).

`agy.exe` injects a per-command local HTTPS proxy into worker shells that permits regular HTTPS
requests but rejects WebSocket upgrades (`HTTP 403 Forbidden: WebSocket upgrades are not allowed.`),
preventing `google-colab-cli` `colab exec` from running directly inside a worker. The detached
`runner.py` process runs outside `agy.exe` and serves this file-based relay without bypassing or
unsetting `agy.exe`'s proxy.

Security & concurrency design (see v1.2.0 review):
- Trust nothing in a request file except the validated payload parameters; job identity comes solely
  from the `ColabExecRelay`'s own `job_dir`, never from the request body.
- Windows handle-based reparse-point & hardlink (`nNumberOfLinks == 1`) checks via
  `FILE_FLAG_OPEN_REPARSE_POINT` + `GetFileInformationByHandle`; relay directory pinned open without
  `FILE_SHARE_DELETE` for the relay's lifetime so it cannot be renamed or swapped for a junction.
- Runner temp files created with `O_CREAT | O_EXCL | O_WRONLY` + runner-random names and swapped via
  `replace_with_retry`. Readers use `CreateFileW` with `FILE_SHARE_READ | WRITE | DELETE`.
- Request serialized JSON hard-capped at 64 KiB (`65,536` bytes). Worker `-f FILE` reads files
  client-side (never passing host paths to the runner).
- `env` pairs are injected strictly into the *remote* Python code preamble, NEVER into the local
  runner subprocess environment. Local child env is built from a fixed clean allowlist.
- Atomic claim-once protocol (`req-<uuid>.tmp` -> `.json` -> `os.rename` `.claimed` -> `started-<uuid>`
  -> `resp-<uuid>.tmp` -> `.json`), with `epoch` + `not_after` + `cancel-<uuid>` guards against
  abandoned/ghost execution. Exec is never auto-retried; deduped by UUID.
- Bounded concurrency off `ColabWatchdog`: 1 FIFO executor thread per job, global cross-runner cap 3
  via `<state_dir>/locks/colab_relay/relay_slot_{0,1,2}.lock`, per-runtime thread-reentrant lock
  `rt_op_<session>.lock` held ONLY by the runner or direct coordinator (never by workers).
- Audit log lives under `<state_dir>/colab/relay/<job_id>/audit.jsonl` (outside worker `job_dir`).
- Output capped strictly to <= 1 MiB UTF-8 per stream (head + tail) AFTER decoding & redacting
  (including >= 8-char split-secret stripping across the truncation cut).
"""

from __future__ import annotations

import collections
import contextlib
import hashlib
import json
import logging
import math
import os
import queue
import random
import re
import subprocess
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

from .config import WorkfusionConfig
from .fsutil import FileLock, read_json
from .jobstore import JobFiles, is_terminal_value, read_status, runner_alive
from .process_utils import KillOnCloseJob, process_identity

logger = logging.getLogger(__name__)

# Relay protocol limits & constants.
RELAY_PROTOCOL_VERSION: int = 1
MAX_RELAY_REQUEST_BYTES: int = 65_536       # 64 KiB hard cap on serialized request JSON
MAX_RELAY_ENV_COUNT: int = 32
MAX_RELAY_ENV_TOTAL_BYTES: int = 16_384     # 16 KiB total across all env KEY=VALUE entries
DEFAULT_RELAY_WALL_TIMEOUT_S: float = 120.0
MAX_RELAY_WALL_TIMEOUT_S: float = 300.0
MIN_RELAY_WALL_TIMEOUT_S: float = 1.0
MAX_RELAY_ASYNC_TIMEOUT_S: float = 21_600.0  # 6 h upper cap for async Drive fetch/cache_put
MAX_RELAY_OUTPUT_BYTES: int = 1_048_576     # 1 MiB per stream (stdout / stderr)
_CAPTURE_HALF_BYTES: int = 560 * 1024       # slightly over 512 KiB before UTF-8 decode + redact + trim
GLOBAL_RELAY_SLOTS: int = 3
HEARTBEAT_INTERVAL_S: float = 3.0
HEARTBEAT_STALE_S: float = 15.0
SCAN_INTERVAL_S: float = 0.1
WORKER_POLL_INTERVAL_S: float = 0.12
GC_INTERVAL_S: float = 60.0
GC_RESP_MAX_AGE_S: float = 3600.0
GC_RESP_MIN_AGE_S: float = 600.0
GC_RESP_MAX_KEEP: int = 200
GC_TMP_MAX_AGE_S: float = 600.0
_STOP_ABORT_CHECK_INTERVAL_S: float = 0.8
_SECRET_FRAG_MIN_LEN: int = 8

_REQ_FILE_RE = re.compile(r"^req-([0-9a-f]{32})\.json$")
_CLAIMED_FILE_RE = re.compile(r"^req-([0-9a-f]{32})\.claimed$")
_RESP_FILE_RE = re.compile(r"^resp-([0-9a-f]{32})\.json$")
_UUID_HEX_RE = re.compile(r"^[0-9a-f]{32}$")
_DRIVE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{4,128}$")
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_SAFE_SESSION_LOCK_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_ALLOWED_RELAY_OPS = frozenset({
    "exec", "fetch", "cache_put", "cache_list", "cache_rm", "cache_verify",
    "drive_fetch", "drive_save", "drive_pull", "drive_push",
})
_DRIVE_LANE_OPS = frozenset({
    "fetch", "cache_put", "cache_list", "cache_rm", "cache_verify",
    "drive_fetch", "drive_save", "drive_pull",
})
_PUSH_LANE_OPS = frozenset({"drive_push"})
_DRIVE_SAVE_ALLOWED_KEYS = frozenset({
    "version", "req_id", "epoch", "created_at", "not_after", "op",
    "session", "src", "drive_path", "allow_datasets", "overwrite", "timeout",
})
_DRIVE_PUSH_ALLOWED_KEYS = frozenset({
    "version", "req_id", "epoch", "created_at", "not_after", "op",
    "host", "drive_path", "src", "base", "names", "overwrite", "dereference", "timeout",
})

# Allowlisted host environment variable prefixes/names for runner-spawned Colab CLI children.
_CLEAN_RUNNER_ENV_KEYS = frozenset({
    "PATH", "PATHEXT", "SYSTEMROOT", "SYSTEMDRIVE", "COMSPEC", "WINDIR", "OS",
    "NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE",
    "TEMP", "TMP", "TMPDIR",
    "USERPROFILE", "HOMEDRIVE", "HOMEPATH", "HOME", "USERNAME", "USER", "LOGNAME",
    "APPDATA", "LOCALAPPDATA", "PROGRAMDATA", "PROGRAMFILES", "PROGRAMFILES(X86)", "COMMONPROGRAMFILES",
    "XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_CACHE_HOME", "XDG_RUNTIME_DIR",
    "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "ALL_PROXY",
    "http_proxy", "https_proxy", "no_proxy", "all_proxy",
    "SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE",
    "LANG", "LC_ALL", "LC_CTYPE", "TZ",
    "UV_TOOL_DIR", "SSH_AUTH_SOCK",
    "GOOGLE_APPLICATION_CREDENTIALS", "CLOUDSDK_CONFIG",
})

# Thread-local reentrant lock depth map for `runtime_op_serialize_lock`.
_RT_LOCK_TLS = threading.local()


# ---------------------------------------------------------------------------- Windows-safe atomic I/O & handle checks

def _is_reparse_point_win(path: Path) -> bool:
    if os.name != "nt":  # pragma: no cover
        return path.is_symlink()
    try:
        import ctypes
        from ctypes import wintypes

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetFileAttributesW.argtypes = (wintypes.LPCWSTR,)
        k32.GetFileAttributesW.restype = wintypes.DWORD
        attrs = k32.GetFileAttributesW(str(path))
        if attrs == 0xFFFFFFFF:
            err = ctypes.get_last_error()
            # Non-existent file/path is not a reparse point; fail closed on access denied or other errors!
            if err in (2, 3, 21, 123, 267):
                return False
            return True
        # FILE_ATTRIBUTE_REPARSE_POINT = 0x0400
        return bool(attrs & 0x0400)
    except Exception:  # noqa: BLE001
        return True  # fail closed on unexpected Win32 probe error


def _path_within(root: Path, target: Path) -> bool:
    try:
        rr = os.path.normcase(os.path.realpath(str(root)))
        rt = os.path.normcase(os.path.realpath(str(target)))
        return rt == rr or rt.startswith(rr + os.sep)
    except OSError:
        return False


class _DirPin:
    """Pins a directory open on Windows without FILE_SHARE_DELETE so it cannot be renamed/swapped."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self._handle: Any = None

    def acquire(self) -> bool:
        if os.name != "nt":  # pragma: no cover
            return True
        if _is_reparse_point_win(self.directory):
            return False
        try:
            import ctypes
            from ctypes import wintypes

            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.CreateFileW.argtypes = (
                wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
                wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE,
            )
            k32.CreateFileW.restype = wintypes.HANDLE
            k32.CloseHandle.argtypes = (wintypes.HANDLE,)
            k32.CloseHandle.restype = wintypes.BOOL
            # FILE_LIST_DIRECTORY (0x1) | SYNCHRONIZE (0x100000); SHARE_READ|SHARE_WRITE (0x3, NO SHARE_DELETE!)
            # FILE_FLAG_BACKUP_SEMANTICS (0x02000000) | FILE_FLAG_OPEN_REPARSE_POINT (0x00200000)
            invalid = wintypes.HANDLE(-1).value
            h = k32.CreateFileW(
                str(self.directory),
                0x00000001,
                0x00000003,
                None,
                3,  # OPEN_EXISTING
                0x02200000,
                None,
            )
            if h in (None, 0, invalid):
                return False
            # Confirm opened handle is a directory and NOT a reparse point!
            if not _handle_is_safe_dir_win(h):
                k32.CloseHandle(h)
                return False
            self._handle = h
            return True
        except Exception:  # noqa: BLE001
            return False

    def release(self) -> None:
        if self._handle is not None and os.name == "nt":
            try:
                import ctypes
                from ctypes import wintypes

                k32 = ctypes.WinDLL("kernel32", use_last_error=True)
                k32.CloseHandle.argtypes = (wintypes.HANDLE,)
                k32.CloseHandle.restype = wintypes.BOOL
                k32.CloseHandle(self._handle)
            except Exception:  # noqa: BLE001
                pass
            self._handle = None


if os.name == "nt":
    import ctypes as _ct
    from ctypes import wintypes as _wt

    class _BY_HANDLE_FILE_INFORMATION(_ct.Structure):
        _fields_ = [
            ("dwFileAttributes", _wt.DWORD),
            ("ftCreationTime", _wt.FILETIME),
            ("ftLastAccessTime", _wt.FILETIME),
            ("ftLastWriteTime", _wt.FILETIME),
            ("dwVolumeSerialNumber", _wt.DWORD),
            ("nFileSizeHigh", _wt.DWORD),
            ("nFileSizeLow", _wt.DWORD),
            ("nNumberOfLinks", _wt.DWORD),
            ("nFileIndexHigh", _wt.DWORD),
            ("nFileIndexLow", _wt.DWORD),
        ]

    def _get_handle_info_win(handle: Any) -> Optional[_BY_HANDLE_FILE_INFORMATION]:
        k32 = _ct.WinDLL("kernel32", use_last_error=True)
        k32.GetFileInformationByHandle.argtypes = (_wt.HANDLE, _ct.POINTER(_BY_HANDLE_FILE_INFORMATION))
        k32.GetFileInformationByHandle.restype = _wt.BOOL
        info = _BY_HANDLE_FILE_INFORMATION()
        if not k32.GetFileInformationByHandle(handle, _ct.byref(info)):
            return None
        return info

    def _handle_is_safe_dir_win(handle: Any) -> bool:
        info = _get_handle_info_win(handle)
        if info is None:
            return False
        # FILE_ATTRIBUTE_DIRECTORY = 0x10; FILE_ATTRIBUTE_REPARSE_POINT = 0x0400
        return bool(info.dwFileAttributes & 0x10) and not bool(info.dwFileAttributes & 0x0400)
else:  # pragma: no cover
    def _handle_is_safe_dir_win(handle: Any) -> bool:
        return True


def read_safe_bounded_file(path: Path, *, max_bytes: int = MAX_RELAY_REQUEST_BYTES) -> tuple[Optional[bytes], Optional[str]]:
    """Open `path` rejecting symlinks, Windows reparse points, hardlinks (nLinks > 1), and > max_bytes.

    Returns `(raw_bytes, None)` on success or `(None, reason_code)` on rejection/error.
    Never leaks file content in `reason_code`.
    """
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CreateFileW.argtypes = (
            wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
            wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE,
        )
        k32.CreateFileW.restype = wintypes.HANDLE
        k32.ReadFile.argtypes = (
            wintypes.HANDLE, wintypes.LPVOID, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD), wintypes.LPVOID,
        )
        k32.ReadFile.restype = wintypes.BOOL
        k32.CloseHandle.argtypes = (wintypes.HANDLE,)
        k32.CloseHandle.restype = wintypes.BOOL

        invalid = wintypes.HANDLE(-1).value
        # GENERIC_READ (0x80000000); SHARE_READ|WRITE|DELETE (0x7); OPEN_EXISTING (3);
        # FILE_FLAG_OPEN_REPARSE_POINT (0x00200000) | FILE_ATTRIBUTE_NORMAL (0x80)
        h = k32.CreateFileW(str(path), 0x80000000, 0x00000007, None, 3, 0x00200080, None)
        if h in (None, 0, invalid):
            err_no = ctypes.get_last_error()
            if err_no in (2, 3):
                return None, "not_found"
            if err_no in (5, 32, 33):
                return None, "sharing_violation"
            return None, "open_failed"
        try:
            info = _get_handle_info_win(h)
            if info is None:
                return None, "stat_failed"
            if info.dwFileAttributes & 0x0400:
                return None, "reparse_point_rejected"
            if info.dwFileAttributes & 0x10:
                return None, "directory_rejected"
            if info.nNumberOfLinks > 1:
                return None, "hardlink_rejected"
            file_size = (int(info.nFileSizeHigh) << 32) | int(info.nFileSizeLow)
            if file_size > max_bytes:
                return None, "request_too_large"
            buf = bytearray()
            want_cap = max_bytes + 1
            chunk = ctypes.create_string_buffer(min(65536, want_cap))
            read_n = wintypes.DWORD(0)
            while len(buf) < want_cap:
                to_read = min(len(chunk), want_cap - len(buf))
                if not k32.ReadFile(h, chunk, to_read, ctypes.byref(read_n), None):
                    return None, "read_failed"
                if read_n.value == 0:
                    break
                buf.extend(chunk.raw[: read_n.value])
            if len(buf) > max_bytes:
                return None, "request_too_large"
            return bytes(buf), None
        finally:
            k32.CloseHandle(h)
    else:  # pragma: no cover
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        try:
            fd = os.open(str(path), flags)
        except FileNotFoundError:
            return None, "not_found"
        except OSError:
            return None, "open_failed"
        try:
            st = os.fstat(fd)
            import stat as _stat
            if not _stat.S_ISREG(st.st_mode):
                return None, "non_regular_rejected"
            if st.st_nlink > 1:
                return None, "hardlink_rejected"
            if st.st_size > max_bytes:
                return None, "request_too_large"
            data = os.read(fd, max_bytes + 1)
            if len(data) > max_bytes:
                return None, "request_too_large"
            return data, None
        finally:
            os.close(fd)


def replace_with_retry(src: Path, dst: Path, *, attempts: int = 24) -> None:
    """Atomically replace `dst` with `src`, retrying Windows Defender / sharing violations."""
    last_exc: Optional[OSError] = None
    for i in range(max(1, attempts)):
        try:
            os.replace(str(src), str(dst))
            return
        except OSError as exc:
            last_exc = exc
            if i == attempts - 1:
                break
            time.sleep(0.025 + random.random() * 0.025)
    assert last_exc is not None
    raise last_exc


def write_json_excl_atomic(dst: Path, payload: Any, *, prefix: str = ".wf_tmp_", ensure_ascii: bool = False) -> None:
    """Create a runner-random temp file with `O_CREAT|O_EXCL|O_WRONLY` and atomically replace `dst`.

    Prevents pre-created symlink / hardlink redirection attacks on predictable `.tmp` names.
    """
    dst.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(payload, ensure_ascii=ensure_ascii).encode("utf-8")
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    tmp_path: Optional[Path] = None
    fd = -1
    for _ in range(8):
        cand = dst.parent / f"{prefix}{os.getpid()}_{uuid.uuid4().hex[:12]}.tmp"
        try:
            fd = os.open(str(cand), flags, 0o600)
            tmp_path = cand
            break
        except FileExistsError:
            continue
    if fd < 0 or tmp_path is None:
        raise OSError(f"Could not create exclusive temp file in {dst.parent}")
    try:
        view = memoryview(raw)
        sent = 0
        while sent < len(raw):
            n = os.write(fd, view[sent:])
            if n <= 0:
                raise OSError("short write on temp file")
            sent += n
        with contextlib.suppress(OSError):
            os.fsync(fd)
        os.close(fd)
        fd = -1
        replace_with_retry(tmp_path, dst)
        tmp_path = None
    finally:
        if fd >= 0:
            with contextlib.suppress(OSError):
                os.close(fd)
        if tmp_path is not None:
            with contextlib.suppress(OSError):
                tmp_path.unlink()


def read_json_shared(path: Path, *, max_bytes: int = 4 * 1024 * 1024) -> Optional[dict[str, Any]]:
    """Read a JSON object using Windows `FILE_SHARE_READ|WRITE|DELETE` so writers never hit EACCES."""
    from .colab import _read_text_shared

    txt = _read_text_shared(path, max_bytes=max_bytes)
    if not txt or not txt.strip():
        return None
    try:
        obj = json.loads(txt)
        return obj if isinstance(obj, dict) else None
    except ValueError:
        return None


# ---------------------------------------------------------------------------- head+tail output capping & secret stripping

class _HeadTailByteBuffer:
    """Streams an arbitrary-length byte pipe using bounded RAM (~2 * half_bytes)."""

    def __init__(self, half_bytes: int = _CAPTURE_HALF_BYTES) -> None:
        self.half_bytes = max(1024, int(half_bytes))
        self.total_bytes = 0
        self._head = bytearray()
        self._tail: collections.deque[bytes] = collections.deque()
        self._tail_len = 0
        self.overflowed = False

    def feed(self, chunk: bytes) -> None:
        if not chunk:
            return
        self.total_bytes += len(chunk)
        if len(self._head) < self.half_bytes:
            need = self.half_bytes - len(self._head)
            self._head.extend(chunk[:need])
            rem = chunk[need:]
            if not rem:
                return
            chunk = rem
        # Maintain rolling tail window of at most `half_bytes`.
        if len(chunk) >= self.half_bytes:
            if self._tail_len > 0 or len(chunk) > self.half_bytes:
                self.overflowed = True
            self._tail.clear()
            self._tail.append(chunk[-self.half_bytes :])
            self._tail_len = self.half_bytes
            return
        self._tail.append(chunk)
        self._tail_len += len(chunk)
        while self._tail_len > self.half_bytes:
            self.overflowed = True
            drop = self._tail_len - self.half_bytes
            first = self._tail[0]
            if len(first) <= drop:
                self._tail.popleft()
                self._tail_len -= len(first)
            else:
                self._tail[0] = first[drop:]
                self._tail_len -= drop

    def parts(self) -> tuple[bytes, bytes, int]:
        """Return `(head_bytes, tail_bytes, dropped_bytes)`."""
        tail_b = b"".join(self._tail)
        if not self.overflowed:
            return bytes(self._head) + tail_b, b"", 0
        dropped = max(0, self.total_bytes - len(self._head) - len(tail_b))
        return bytes(self._head), tail_b, dropped


def _trim_utf8_prefix(text: str, max_bytes: int) -> str:
    if max_bytes <= 0:
        return ""
    raw = text.encode("utf-8", errors="replace")
    if len(raw) <= max_bytes:
        return text
    return raw[:max_bytes].decode("utf-8", errors="ignore")


def _trim_utf8_suffix(text: str, max_bytes: int) -> str:
    if max_bytes <= 0:
        return ""
    raw = text.encode("utf-8", errors="replace")
    if len(raw) <= max_bytes:
        return text
    return raw[-max_bytes:].decode("utf-8", errors="ignore")


def _strip_split_secret_fragments(
    head: str, tail: str, secrets: tuple[str, ...], *, min_len: int = _SECRET_FRAG_MIN_LEN
) -> tuple[str, str]:
    """Strip any suffix of `head` or prefix of `tail` matching >= `min_len` chars of a secret."""
    if not secrets:
        return head, tail
    for sec in secrets:
        if not sec or len(sec) < min_len:
            continue
        slen = len(sec)
        # Check if `head` ends with a prefix of `sec` of length >= min_len
        max_k = min(slen, len(head))
        for k in range(max_k, min_len - 1, -1):
            if head.endswith(sec[:k]):
                head = head[:-k] + "[REDACTED]"
                break
        # Check if `tail` starts with a suffix of `sec` of length >= min_len
        max_k2 = min(slen, len(tail))
        for k in range(max_k2, min_len - 1, -1):
            if tail.startswith(sec[-k:]):
                tail = "[REDACTED]" + tail[k:]
                break
    return head, tail


def cap_and_redact_head_tail(
    head_b: bytes,
    tail_b: bytes,
    dropped_raw: int,
    *,
    max_bytes: int = MAX_RELAY_OUTPUT_BYTES,
    extra_secrets: tuple[str, ...] = (),
) -> tuple[str, bool, int]:
    """Decode UTF-8 (replace), redact secrets (incl. split-secret cuts), and cap strictly <= `max_bytes`.

    Returns `(final_text, truncated, original_raw_bytes)`.
    """
    from .colab import redact_secrets

    orig_total = len(head_b) + len(tail_b) + max(0, dropped_raw)
    if dropped_raw <= 0 and not tail_b:
        decoded = head_b.decode("utf-8", errors="replace")
        red = redact_secrets(decoded, extra_secrets=extra_secrets)
        red_b = red.encode("utf-8", errors="replace")
        if len(red_b) <= max_bytes:
            return red, False, orig_total
        # Redaction or U+FFFD expansion pushed single buffer over `max_bytes` -> split head+tail cleanly!
        marker_est = f"\n...[truncated {max(1, len(red_b) - max_bytes)} bytes]...\n"
        half = max(64, (max_bytes - len(marker_est.encode("utf-8"))) // 2)
        h_txt = _trim_utf8_prefix(red, half)
        t_txt = _trim_utf8_suffix(red, half)
        h_txt, t_txt = _strip_split_secret_fragments(h_txt, t_txt, extra_secrets)
        dropped_eff = max(1, len(red_b) - len(h_txt.encode("utf-8")) - len(t_txt.encode("utf-8")))
        marker = f"\n...[truncated {dropped_eff} bytes]...\n"
        budget = max(0, max_bytes - len(marker.encode("utf-8")))
        h_txt = _trim_utf8_prefix(h_txt, budget // 2)
        t_txt = _trim_utf8_suffix(t_txt, budget - len(h_txt.encode("utf-8")))
        out = h_txt + marker + t_txt
        if len(out.encode("utf-8")) > max_bytes:
            out = _trim_utf8_prefix(out, max_bytes)
        return out, True, orig_total

    h_dec = head_b.decode("utf-8", errors="replace")
    t_dec = tail_b.decode("utf-8", errors="replace")
    h_dec, t_dec = _strip_split_secret_fragments(h_dec, t_dec, extra_secrets)
    h_red = redact_secrets(h_dec, extra_secrets=extra_secrets)
    t_red = redact_secrets(t_dec, extra_secrets=extra_secrets)
    marker = f"\n...[truncated {max(1, dropped_raw)} bytes]...\n"
    m_len = len(marker.encode("utf-8"))
    if m_len >= max_bytes:
        return _trim_utf8_prefix(marker, max_bytes), True, orig_total
    avail = max_bytes - m_len
    h_fit = _trim_utf8_prefix(h_red, avail // 2)
    t_fit = _trim_utf8_suffix(t_red, avail - len(h_fit.encode("utf-8")))
    # Re-check extra dropped bytes after fitting post-redaction text.
    extra_drop = max(
        0,
        (len(h_red.encode("utf-8")) - len(h_fit.encode("utf-8")))
        + (len(t_red.encode("utf-8")) - len(t_fit.encode("utf-8"))),
    )
    if extra_drop > 0:
        marker = f"\n...[truncated {dropped_raw + extra_drop} bytes]...\n"
        avail2 = max(0, max_bytes - len(marker.encode("utf-8")))
        h_fit = _trim_utf8_prefix(h_fit, avail2 // 2)
        t_fit = _trim_utf8_suffix(t_fit, avail2 - len(h_fit.encode("utf-8")))
    h_fit, t_fit = _strip_split_secret_fragments(h_fit, t_fit, extra_secrets)
    out = h_fit + marker + t_fit
    if len(out.encode("utf-8")) > max_bytes:
        avail3 = max(0, max_bytes - len(marker.encode("utf-8")))
        h_fit = _trim_utf8_prefix(h_fit, avail3 // 2)
        t_fit = _trim_utf8_suffix(t_fit, avail3 - len(h_fit.encode("utf-8")))
        out = h_fit + marker + t_fit
    return out, True, orig_total


def build_clean_runner_subprocess_env() -> dict[str, str]:
    """Fixed allowlist environment for runner-spawned Colab CLI children (never worker env)."""
    env: dict[str, str] = {}
    for k, v in os.environ.items():
        if k in _CLEAN_RUNNER_ENV_KEYS or k.upper() in _CLEAN_RUNNER_ENV_KEYS:
            env[k] = v
    env["PYTHONUTF8"] = "1"
    env["MSYS_NO_PATHCONV"] = "1"
    env["NO_COLOR"] = "1"
    env["RICH_FORCE_TERMINAL"] = "0"
    env["TERM"] = "dumb"
    return env


def run_subprocess_head_tail(
    cmd: list[str],
    *,
    timeout: float,
    stdin_bytes: Optional[bytes] = None,
    env: Optional[dict[str, str]] = None,
    cwd: Optional[Path] = None,
    tick_cb: Optional[Callable[[], bool]] = None,
) -> tuple[Optional[int], _HeadTailByteBuffer, _HeadTailByteBuffer, bool, bool]:
    """Run subprocess with process-tree kill (Windows Job + taskkill /T fallback) and bounded head+tail pipes."""
    out_buf = _HeadTailByteBuffer()
    err_buf = _HeadTailByteBuffer()
    job = KillOnCloseJob()
    job_assigned = False
    proc: Optional[subprocess.Popen[bytes]] = None
    timed_out = False
    aborted = False

    def _drain(stream: Any, target: _HeadTailByteBuffer) -> None:
        try:
            while True:
                b = stream.read(65536)
                if not b:
                    break
                target.feed(b)
        except Exception:  # noqa: BLE001
            pass

    def _feed_stdin(stream: Any, data: bytes) -> None:
        try:
            for off in range(0, len(data), 65536):
                stream.write(data[off : off + 65536])
            stream.flush()
        except Exception:  # noqa: BLE001
            pass
        finally:
            with contextlib.suppress(Exception):
                stream.close()

    def _kill_tree(p: subprocess.Popen[bytes]) -> None:
        if job_assigned:
            with contextlib.suppress(Exception):
                job.close()
        if os.name == "nt" and p.poll() is None:
            with contextlib.suppress(Exception):
                subprocess.run(
                    ["taskkill", "/F", "/T", "/PID", str(p.pid)],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=10.0,
                    creationflags=_NO_WINDOW,
                )
        if p.poll() is None:
            with contextlib.suppress(Exception):
                p.kill()

    cwd_str: Optional[str] = None
    if cwd is not None:
        cwd.mkdir(parents=True, exist_ok=True)
        cwd_str = str(cwd)

    try:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE if stdin_bytes is not None else subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
            cwd=cwd_str,
            creationflags=_NO_WINDOW if os.name == "nt" else 0,
        )
        try:
            job_assigned = bool(job.assign(proc.pid))
        except Exception:  # noqa: BLE001
            job_assigned = False
        assert proc.stdout is not None and proc.stderr is not None
        t_out = threading.Thread(target=_drain, args=(proc.stdout, out_buf), daemon=True)
        t_err = threading.Thread(target=_drain, args=(proc.stderr, err_buf), daemon=True)
        t_out.start()
        t_err.start()
        t_in: Optional[threading.Thread] = None
        if stdin_bytes is not None and proc.stdin is not None:
            t_in = threading.Thread(target=_feed_stdin, args=(proc.stdin, stdin_bytes), daemon=True)
            t_in.start()

        deadline = time.monotonic() + max(0.2, float(timeout))
        while True:
            rc = proc.poll()
            if rc is not None:
                break
            if tick_cb is not None and tick_cb():
                aborted = True
                _kill_tree(proc)
                break
            if time.monotonic() >= deadline:
                timed_out = True
                _kill_tree(proc)
                break
            time.sleep(0.1)

        with contextlib.suppress(Exception):
            proc.wait(timeout=5.0)
        if t_in is not None:
            t_in.join(timeout=1.5)
        t_out.join(timeout=2.0)
        t_err.join(timeout=2.0)
        return proc.returncode, out_buf, err_buf, timed_out, aborted
    finally:
        if proc is not None and proc.poll() is None:
            _kill_tree(proc)
        with contextlib.suppress(Exception):
            job.close()


# ---------------------------------------------------------------------------- per-runtime & global slot locks

def _rt_lock_path(state_dir: Path, session_name: str) -> Path:
    safe = session_name if _SAFE_SESSION_LOCK_RE.match(session_name) else hashlib.sha256(session_name.encode()).hexdigest()[:16]
    return state_dir / "locks" / "colab_relay" / f"rt_op_{safe}.lock"


@contextlib.contextmanager
def runtime_op_serialize_lock(
    state_dir: Path,
    session_name: str,
    *,
    timeout: float = 20.0,
    abort_cb: Optional[Callable[[], bool]] = None,
) -> Iterator[bool]:
    """Thread-reentrant cross-process lock serializing exec and stop/teardown per runtime (level 3.5).

    MUST ONLY be acquired by the runner or direct coordinator CLI — NEVER by worker processes
    (prevents cross-process deadlock when a worker sends a relayed request to its own runner).
    Yields `True` if acquired, `False` if timed out or aborted.
    """
    lpath = _rt_lock_path(state_dir, session_name)
    key = os.path.normcase(os.path.normpath(str(lpath)))
    held: dict[str, int] = getattr(_RT_LOCK_TLS, "held", None)
    if held is None:
        held = {}
        _RT_LOCK_TLS.held = held
    depth = held.get(key, 0)
    if depth > 0:
        held[key] = depth + 1
        try:
            yield True
        finally:
            held[key] = depth
        return

    lpath.parent.mkdir(parents=True, exist_ok=True)
    fl = FileLock(lpath)
    deadline = time.monotonic() + max(0.0, float(timeout))
    got = False
    while True:
        try:
            if fl.try_acquire():
                got = True
                break
        except OSError:
            pass
        if abort_cb is not None and abort_cb():
            break
        if time.monotonic() >= deadline:
            break
        time.sleep(0.08)
    if not got:
        yield False
        return
    held[key] = 1
    try:
        yield True
    finally:
        held.pop(key, None)
        with contextlib.suppress(Exception):
            fl.release()


def _acquire_global_relay_slot(
    state_dir: Path,
    *,
    num_slots: int = GLOBAL_RELAY_SLOTS,
    abort_cb: Optional[Callable[[], bool]] = None,
) -> Optional[FileLock]:
    """Acquire one of `num_slots` global cross-runner relay slot lockfiles (level 3.2)."""
    sdir = state_dir / "locks" / "colab_relay"
    sdir.mkdir(parents=True, exist_ok=True)
    locks = [FileLock(sdir / f"relay_slot_{i}.lock") for i in range(max(1, int(num_slots)))]
    while True:
        for fl in locks:
            with contextlib.suppress(OSError):
                if fl.try_acquire():
                    return fl
        if abort_cb is not None and abort_cb():
            return None
        time.sleep(0.1)


def _inject_remote_env_preamble(code: str, env_pairs: list[str]) -> str:
    """Serialize validated `KEY=VALUE` pairs strictly into remote Python code (never local env)."""
    if not env_pairs:
        return code
    mapping: dict[str, str] = {}
    for kv in env_pairs:
        k, v = kv.split("=", 1)
        mapping[k] = v
    lit = json.dumps(mapping, ensure_ascii=True)
    return (
        "import json as _wf_json, os as _wf_os\n"
        f"_wf_os.environ.update(_wf_json.loads({lit!r}))\n"
        "del _wf_json, _wf_os\n"
        + code
    )


# ---------------------------------------------------------------------------- Worker-side client API

def should_use_relay(ctx: Any) -> bool:
    """True when invoked inside a worker job (Toolhelp32 ancestry or live ZTC_WF_JOB_DIR)."""
    return bool(getattr(ctx, "is_worker", False) and getattr(ctx, "job_dir", None))


def relay_has_capability(job_dir: Path, op: str) -> bool:
    """True if `<job_dir>/colab_relay/heartbeat.json` is live and explicitly advertises `op`."""
    relay_dir = JobFiles(Path(job_dir)).colab_relay_dir
    hb = read_json_shared(relay_dir / "heartbeat.json", max_bytes=16_384)
    if not isinstance(hb, dict) or hb.get("stopped") is True:
        return False
    upd = hb.get("updated_at")
    if isinstance(upd, (int, float)) and (time.time() - float(upd)) > HEARTBEAT_STALE_S:
        return False
    caps = hb.get("capabilities")
    return isinstance(caps, list) and op in caps


def _check_heartbeat_fresh(relay_dir: Path, files: JobFiles) -> dict[str, Any]:
    """Verify runner relay heartbeat exists, is not stopped, and was recently updated."""
    from .colab import ColabError

    hb_path = relay_dir / "heartbeat.json"
    hb: Optional[dict[str, Any]] = None
    for _ in range(5):
        hb = read_json_shared(hb_path, max_bytes=16_384)
        if hb is not None:
            break
        time.sleep(0.04)
    if hb is None:
        raise ColabError(
            "Colab exec relay heartbeat missing: runner may not be running or is an older version without relay support."
        )
    if hb.get("stopped") is True:
        raise ColabError("Colab exec relay has stopped (job terminating or parked).")
    upd = hb.get("updated_at")
    if isinstance(upd, (int, float)) and (time.time() - float(upd)) > HEARTBEAT_STALE_S:
        raise ColabError(
            f"Colab exec relay heartbeat is stale ({time.time() - float(upd):.1f}s > {HEARTBEAT_STALE_S:.0f}s)."
        )
    if not runner_alive(files):
        # Allow unit tests that run ColabExecRelay standalone without holding runner.lock if pid is alive!
        from .process_utils import pid_alive
        hb_pid = hb.get("pid")
        if not (isinstance(hb_pid, int) and pid_alive(hb_pid)):
            raise ColabError("Colab exec relay runner process is no longer alive.")
    return hb


def serialize_and_check_request(payload: dict[str, Any]) -> bytes:
    """Serialize relay request JSON (`ensure_ascii=False`) and enforce the 64 KiB cap."""
    from .colab import ColabPolicyError

    raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    if len(raw) > MAX_RELAY_REQUEST_BYTES:
        raise ColabPolicyError(
            f"Colab exec relay request is {len(raw)} bytes (exceeds {MAX_RELAY_REQUEST_BYTES} byte / 64 KiB cap). "
            "Upload large scripts first with `ztc-wf colab upload -s <S> <file> /content/<file>` "
            "and exec a short launcher."
        )
    return raw


def _submit_relay_request(
    job_dir: Path,
    payload: dict[str, Any],
    *,
    wait_after_start_s: Optional[float],
    queue_wait_cap_s: float = 360.0,
    stale_s: float = HEARTBEAT_STALE_S,
    progress_cb: Optional[Callable[[int, float, float], None]] = None,
) -> dict[str, Any]:
    """Atomically write `req-<uuid>.json`, monitor heartbeat `seq` monotonically, return `resp-<uuid>.json`.

    When `wait_after_start_s is None` (e.g. `drive-push --timeout 0`), there is no fixed wall-clock
    execution limit after launch; the worker relies on heartbeat `seq` freshness and the runner's
    stall watchdog / cancellation checks.
    """
    from .colab import ColabError

    files = JobFiles(job_dir)
    relay_dir = files.colab_relay_dir
    if _is_reparse_point_win(job_dir) or _is_reparse_point_win(relay_dir):
        raise ColabError("Refused: relay directory is a symlink or reparse point.")

    hb0 = _check_heartbeat_fresh(relay_dir, files)
    epoch = str(hb0.get("epoch") or "")
    last_seq = hb0.get("seq")
    last_seq_mono = time.monotonic()

    req_id = uuid.uuid4().hex
    now_wall = time.time()
    # Absolute expiry covering pre-launch queue wait (+ execution window when bounded) so abandoned requests never ghost-execute.
    na_window = queue_wait_cap_s if wait_after_start_s is None else max(wait_after_start_s, queue_wait_cap_s)
    not_after = now_wall + na_window + 30.0
    full_payload = dict(payload)
    full_payload["version"] = RELAY_PROTOCOL_VERSION
    full_payload["req_id"] = req_id
    full_payload["epoch"] = epoch
    full_payload["created_at"] = round(now_wall, 3)
    full_payload["not_after"] = round(not_after, 3)

    raw = serialize_and_check_request(full_payload)

    req_path = relay_dir / f"req-{req_id}.json"
    resp_path = relay_dir / f"resp-{req_id}.json"
    started_path = relay_dir / f"started-{req_id}"
    cancel_path = relay_dir / f"cancel-{req_id}"
    abandoned_path = relay_dir / f"req-{req_id}.abandoned"

    # Write tmp -> os.replace to req-<uuid>.json (exclusive temp file).
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_BINARY", 0)
    tmp_path = relay_dir / f"req-{req_id}.{os.getpid()}.tmp"
    fd = os.open(str(tmp_path), flags, 0o600)
    try:
        os.write(fd, raw)
        with contextlib.suppress(OSError):
            os.fsync(fd)
        os.close(fd)
        fd = -1
        replace_with_retry(tmp_path, req_path)
    finally:
        if fd >= 0:
            with contextlib.suppress(OSError):
                os.close(fd)
        if tmp_path.exists():
            with contextlib.suppress(OSError):
                tmp_path.unlink()

    def _abandon() -> None:
        # 1. Try renaming unclaimed request -> .abandoned
        try:
            os.rename(str(req_path), str(abandoned_path))
            return
        except FileNotFoundError:
            pass
        except OSError:
            pass
        # 2. Already claimed (or busy): write cancel-<uuid> marker so runner skips launch or aborts!
        with contextlib.suppress(OSError):
            write_json_excl_atomic(cancel_path, {"req_id": req_id, "cancelled_at": round(time.time(), 3)}, prefix=".c_")

    t_submit = time.monotonic()
    t_started: Optional[float] = None
    last_hb_check = t_submit
    last_prog_m = t_submit
    last_prog_bytes = -1

    try:
        while True:
            # Check response first.
            if resp_path.exists():
                resp = read_json_shared(resp_path, max_bytes=16 * 1024 * 1024)
                if resp is not None and resp.get("req_id") == req_id:
                    return resp

            now_m = time.monotonic()
            if t_started is None and started_path.exists():
                t_started = now_m

            # Monitor runner heartbeat monotonically via `seq` (immune to wall-clock jumps!).
            if (now_m - last_hb_check) >= 0.8:
                last_hb_check = now_m
                hb = read_json_shared(relay_dir / "heartbeat.json", max_bytes=16_384)
                if hb is not None:
                    if hb.get("stopped") is True:
                        # One final check for response written right before stop.
                        resp_last = read_json_shared(resp_path, max_bytes=16 * 1024 * 1024)
                        if resp_last is not None and resp_last.get("req_id") == req_id:
                            return resp_last
                        _abandon()
                        raise ColabError("Colab exec relay stopped while waiting for response.")
                    hb_epoch = str(hb.get("epoch") or "")
                    if epoch and hb_epoch and hb_epoch != epoch:
                        # Runner restarted! Give it a brief moment to emit outcome_unknown response.
                        time.sleep(0.3)
                        resp_r = read_json_shared(resp_path, max_bytes=16 * 1024 * 1024)
                        if resp_r is not None and resp_r.get("req_id") == req_id:
                            return resp_r
                        _abandon()
                        raise ColabError("Colab exec relay runner restarted; outcome unknown (command not re-run).")
                    cur_seq = hb.get("seq")
                    if cur_seq != last_seq:
                        last_seq = cur_seq
                        last_seq_mono = now_m
                    if t_started is None and hb.get("active_req_id") == req_id and hb.get("phase") == "running":
                        t_started = now_m
                    if (
                        progress_cb is not None
                        and hb.get("active_req_id") == req_id
                        and isinstance(hb.get("bytes_streamed"), int)
                        and not isinstance(hb.get("bytes_streamed"), bool)
                    ):
                        bs = int(hb["bytes_streamed"])
                        if (now_m - last_prog_m) >= 30.0 or (bs != last_prog_bytes and (now_m - last_prog_m) >= 25.0):
                            elapsed = max(0.001, now_m - (t_started if t_started is not None else t_submit))
                            with contextlib.suppress(Exception):
                                progress_cb(bs, elapsed, (float(bs) / 1_000_000.0) / elapsed)
                            last_prog_m = now_m
                            last_prog_bytes = bs
                if (now_m - last_seq_mono) > stale_s:
                    _abandon()
                    raise ColabError(
                        f"Colab exec relay heartbeat stale for > {stale_s:.0f}s (runner unresponsive)."
                    )

            # Deadline: execution clock starts at `started` (not claim), with queue wait cap before start.
            if t_started is not None:
                if wait_after_start_s is not None and (now_m - t_started) > wait_after_start_s:
                    _abandon()
                    raise ColabError(
                        f"Timed out waiting for relay response ({wait_after_start_s:.0f}s after start); "
                        "remote command may still be running."
                    )
            else:
                q_lim = queue_wait_cap_s if wait_after_start_s is None else max(queue_wait_cap_s, wait_after_start_s)
                if (now_m - t_submit) > q_lim:
                    _abandon()
                    raise ColabError(
                        f"Timed out waiting in Colab relay queue ({q_lim:.0f}s)."
                    )

            time.sleep(WORKER_POLL_INTERVAL_S)
    except KeyboardInterrupt:
        _abandon()
        raise


def submit_relay_exec(
    job_dir: Path,
    session_name: str,
    *,
    code: Optional[str] = None,
    file: Optional[str | Path] = None,
    timeout: float = 60.0,
    wall_timeout: Optional[float] = None,
    env: Optional[list[str]] = None,
    stale_s: float = HEARTBEAT_STALE_S,
) -> Any:
    """Worker-side entry point: send an `exec` request to the runner relay and return `ExecResult`."""
    from .colab import ColabError, ColabPolicyError, ExecResult, validate_env_pairs

    if (code is None) == (file is None):
        raise ColabPolicyError("exec requires exactly one of `code` or `file`.")
    if file is not None:
        fp = Path(file).expanduser().resolve()
        if not fp.is_file():
            raise ColabPolicyError(f"Script file not found: {fp}")
        raw_sz = fp.stat().st_size
        if raw_sz > MAX_RELAY_REQUEST_BYTES:
            raise ColabPolicyError(
                f"Script '{fp.name}' is {raw_sz} bytes (exceeds 64 KiB relay cap). "
                "Upload it first via `ztc-wf colab upload -s <S> <file> /content/<file>` and run a short launcher."
            )
        code_text = fp.read_text(encoding="utf-8")
    else:
        code_text = str(code or "")

    wt = DEFAULT_RELAY_WALL_TIMEOUT_S if wall_timeout is None else float(wall_timeout)
    if not math.isfinite(wt) or wt < MIN_RELAY_WALL_TIMEOUT_S or wt > MAX_RELAY_WALL_TIMEOUT_S:
        raise ColabPolicyError(
            f"Invalid wall_timeout {wt!r}: must be between {MIN_RELAY_WALL_TIMEOUT_S:g}s and "
            f"{MAX_RELAY_WALL_TIMEOUT_S:g}s (run long jobs detached with `nohup ... &`)."
        )
    it = float(timeout)
    if not math.isfinite(it) or it < 0.0:
        raise ColabPolicyError(f"Invalid idle timeout: {timeout!r}.")
    it_clamped = min(it, wt)

    clean_env = validate_env_pairs(env)
    if len(clean_env) > MAX_RELAY_ENV_COUNT:
        raise ColabPolicyError(f"Too many --env entries ({len(clean_env)} > {MAX_RELAY_ENV_COUNT}).")
    if sum(len(x.encode("utf-8")) for x in clean_env) > MAX_RELAY_ENV_TOTAL_BYTES:
        raise ColabPolicyError(f"Total --env size exceeds {MAX_RELAY_ENV_TOTAL_BYTES} bytes (16 KiB).")

    payload: dict[str, Any] = {
        "op": "exec",
        "session": str(session_name),
        "code": code_text,
        "idle_timeout": round(it_clamped, 3),
        "wall_timeout": round(wt, 3),
        "env": clean_env,
    }
    margin = max(45.0, wt * 0.2)
    resp = _submit_relay_request(job_dir, payload, wait_after_start_s=wt + margin, stale_s=stale_s)
    kind = resp.get("error_kind")
    if kind == "policy":
        raise ColabPolicyError(str(resp.get("error") or "Relay policy refusal."))
    if resp.get("outcome_unknown"):
        raise ColabError(str(resp.get("error") or "Runner restarted; outcome unknown."))
    return ExecResult(
        returncode=int(resp.get("returncode") if resp.get("returncode") is not None else 1),
        stdout=str(resp.get("stdout") or ""),
        stderr=str(resp.get("stderr") or (resp.get("error") or "")),
        timed_out=bool(resp.get("timed_out")),
        interrupted=bool(resp.get("interrupted")),
        aborted=bool(resp.get("aborted")),
        truncated=bool(resp.get("truncated")),
    )


def submit_relay_fetch(
    job_dir: Path,
    *,
    session_name: str,
    file_id: Optional[str] = None,
    key: Optional[str] = None,
    name: Optional[str] = None,
    dst: str,
    timeout: float = 600.0,
    verify_manifest: bool = True,
    stale_s: float = HEARTBEAT_STALE_S,
) -> dict[str, Any]:
    """Worker-side entry point: dispatch a Drive `fetch` request to the runner relay."""
    from .colab import ColabError, ColabPolicyError

    to_s = float(timeout)
    if not math.isfinite(to_s) or to_s < 10.0 or to_s > MAX_RELAY_ASYNC_TIMEOUT_S:
        raise ColabPolicyError(f"Invalid fetch timeout {timeout!r} (allowed 10..{MAX_RELAY_ASYNC_TIMEOUT_S:g}s).")
    payload: dict[str, Any] = {
        "op": "fetch",
        "session": str(session_name),
        "file_id": file_id,
        "key": key,
        "name": name,
        "dst": str(dst),
        "timeout": round(to_s, 3),
        "verify_manifest": bool(verify_manifest),
    }
    resp = _submit_relay_request(
        job_dir,
        payload,
        wait_after_start_s=to_s + 90.0,
        queue_wait_cap_s=max(360.0, to_s + 90.0),
        stale_s=stale_s,
    )
    if not resp.get("ok"):
        msg = str(resp.get("error") or "Relayed fetch failed.")
        if resp.get("error_kind") == "policy":
            raise ColabPolicyError(msg)
        raise ColabError(msg)
    result = resp.get("result")
    return dict(result) if isinstance(result, dict) else {"ok": True}


def submit_relay_cache_put(
    job_dir: Path,
    *,
    host: str,
    src: str,
    name: Optional[str] = None,
    chunk_bytes: int = 16 * 1024 * 1024,
    ephemeral: bool = False,
    dereference: bool = True,
    timeout: float = 3600.0,
    stale_s: float = HEARTBEAT_STALE_S,
) -> dict[str, Any]:
    """Worker-side entry point: delegate `cache put` (server -> Drive stream) to the runner outside agy."""
    from .colab import ColabError, ColabPolicyError

    to_s = float(timeout)
    if not math.isfinite(to_s) or to_s < 15.0 or to_s > MAX_RELAY_ASYNC_TIMEOUT_S:
        raise ColabPolicyError(f"Invalid cache put timeout {timeout!r} (allowed 15..{MAX_RELAY_ASYNC_TIMEOUT_S:g}s).")
    payload: dict[str, Any] = {
        "op": "cache_put",
        "host": str(host),
        "src": str(src),
        "name": name,
        "chunk_bytes": int(chunk_bytes),
        "ephemeral": bool(ephemeral),
        "dereference": bool(dereference),
        "timeout": round(to_s, 3),
    }
    resp = _submit_relay_request(
        job_dir,
        payload,
        wait_after_start_s=to_s + 120.0,
        queue_wait_cap_s=max(360.0, to_s + 120.0),
        stale_s=stale_s,
    )
    if not resp.get("ok"):
        msg = str(resp.get("error") or "Relayed cache put failed.")
        if resp.get("error_kind") == "policy":
            raise ColabPolicyError(msg)
        raise ColabError(msg)
    result = resp.get("result")
    return dict(result) if isinstance(result, dict) else {"ok": True}


def submit_relay_cache_list(
    job_dir: Path,
    *,
    sync: bool = False,
    include_ephemeral: bool = False,
    stale_s: float = HEARTBEAT_STALE_S,
) -> dict[str, Any]:
    """Worker-side entry point: delegate `cache list` sync to the runner outside agy."""
    from .colab import ColabError, ColabPolicyError

    payload: dict[str, Any] = {
        "op": "cache_list",
        "sync": bool(sync),
        "include_ephemeral": bool(include_ephemeral),
    }
    resp = _submit_relay_request(job_dir, payload, wait_after_start_s=120.0, stale_s=stale_s)
    if not resp.get("ok"):
        msg = str(resp.get("error") or "Relayed cache list failed.")
        if resp.get("error_kind") == "policy":
            raise ColabPolicyError(msg)
        raise ColabError(msg)
    result = resp.get("result")
    return dict(result) if isinstance(result, dict) else {"ok": True, "entries": []}


def submit_relay_cache_rm(
    job_dir: Path,
    *,
    target: str,
    stale_s: float = HEARTBEAT_STALE_S,
) -> dict[str, Any]:
    """Worker-side entry point: delegate `cache rm` (restricted to this job's entries) to runner."""
    from .colab import ColabError, ColabPolicyError

    payload: dict[str, Any] = {
        "op": "cache_rm",
        "target": str(target),
    }
    resp = _submit_relay_request(job_dir, payload, wait_after_start_s=120.0, stale_s=stale_s)
    if not resp.get("ok"):
        msg = str(resp.get("error") or "Relayed cache rm failed.")
        if resp.get("error_kind") == "policy":
            raise ColabPolicyError(msg)
        raise ColabError(msg)
    result = resp.get("result")
    return dict(result) if isinstance(result, dict) else {"ok": True}


def submit_relay_cache_verify(
    job_dir: Path,
    *,
    target: str,
    stale_s: float = HEARTBEAT_STALE_S,
) -> dict[str, Any]:
    """Worker-side entry point: delegate `cache verify` to the runner outside agy."""
    from .colab import ColabError, ColabPolicyError

    payload: dict[str, Any] = {
        "op": "cache_verify",
        "target": str(target),
    }
    resp = _submit_relay_request(job_dir, payload, wait_after_start_s=120.0, stale_s=stale_s)
    if not resp.get("ok") and not isinstance(resp.get("result"), dict):
        msg = str(resp.get("error") or "Relayed cache verify failed.")
        if resp.get("error_kind") == "policy":
            raise ColabPolicyError(msg)
        raise ColabError(msg)
    result = resp.get("result")
    return dict(result) if isinstance(result, dict) else {"ok": False, "mismatches": ["unknown"]}


def submit_relay_drive_fetch(
    job_dir: Path,
    *,
    session_name: str,
    drive_path: str,
    dst: str,
    tar_map: Optional[list[str]] = None,
    overwrite: bool = False,
    timeout: float = 1800.0,
    stale_s: float = HEARTBEAT_STALE_S,
) -> dict[str, Any]:
    """Worker-side entry point: delegate Data Drive `fetch --drive` to the v1.4 runner relay."""
    from .colab import ColabError, ColabPolicyError

    to_s = float(timeout)
    if not math.isfinite(to_s) or to_s < 15.0 or to_s > MAX_RELAY_ASYNC_TIMEOUT_S:
        raise ColabPolicyError(f"Invalid fetch timeout {timeout!r} (allowed 15..{MAX_RELAY_ASYNC_TIMEOUT_S:g}s).")
    payload: dict[str, Any] = {
        "op": "drive_fetch",
        "session": str(session_name),
        "drive_path": str(drive_path),
        "dst": str(dst),
        "tar_map": list(tar_map or ()),
        "overwrite": bool(overwrite),
        "timeout": round(to_s, 3),
    }
    resp = _submit_relay_request(
        job_dir,
        payload,
        wait_after_start_s=to_s + 120.0,
        queue_wait_cap_s=max(360.0, to_s + 120.0),
        stale_s=stale_s,
    )
    if not resp.get("ok"):
        msg = str(resp.get("error") or "Relayed drive_fetch failed.")
        if resp.get("error_kind") == "policy":
            raise ColabPolicyError(msg)
        raise ColabError(msg)
    result = resp.get("result")
    return dict(result) if isinstance(result, dict) else {"ok": True}


def submit_relay_drive_save(
    job_dir: Path,
    *,
    session_name: str,
    src: str,
    drive_path: str,
    allow_datasets: bool = False,
    overwrite: bool = False,
    timeout: float = 1800.0,
    stale_s: float = HEARTBEAT_STALE_S,
) -> dict[str, Any]:
    """Worker-side entry point: delegate Data Drive `save` to the runner relay."""
    from .colab import ColabError, ColabPolicyError

    to_s = float(timeout)
    if not math.isfinite(to_s) or to_s < 15.0 or to_s > MAX_RELAY_ASYNC_TIMEOUT_S:
        raise ColabPolicyError(f"Invalid save timeout {timeout!r} (allowed 15..{MAX_RELAY_ASYNC_TIMEOUT_S:g}s).")
    payload: dict[str, Any] = {
        "op": "drive_save",
        "session": str(session_name),
        "src": str(src),
        "drive_path": str(drive_path),
        "allow_datasets": bool(allow_datasets),
        "overwrite": bool(overwrite),
        "timeout": round(to_s, 3),
    }
    resp = _submit_relay_request(
        job_dir,
        payload,
        wait_after_start_s=to_s + 120.0,
        queue_wait_cap_s=max(360.0, to_s + 120.0),
        stale_s=stale_s,
    )
    if not resp.get("ok"):
        msg = str(resp.get("error") or "Relayed drive_save failed.")
        if resp.get("error_kind") == "policy":
            raise ColabPolicyError(msg)
        raise ColabError(msg)
    result = resp.get("result")
    return dict(result) if isinstance(result, dict) else {"ok": True}


def submit_relay_drive_push(
    job_dir: Path,
    *,
    host: str,
    drive_path: str,
    src: Optional[str] = None,
    base: Optional[str] = None,
    names: Optional[list[str]] = None,
    overwrite: bool = False,
    dereference: bool = True,
    timeout: float = 0.0,
    stale_s: float = HEARTBEAT_STALE_S,
    progress_cb: Optional[Callable[[int, float, float], None]] = None,
) -> dict[str, Any]:
    """Worker-side entry point: delegate Data Drive `drive-push` to the v1.5 runner relay."""
    from .colab import ColabError, ColabPolicyError
    from .colab_rclone import _validate_drive_push_timeout

    to_s = _validate_drive_push_timeout(timeout)
    payload: dict[str, Any] = {
        "op": "drive_push",
        "host": str(host),
        "drive_path": str(drive_path),
        "overwrite": bool(overwrite),
        "dereference": bool(dereference),
        "timeout": 0.0 if to_s == 0.0 else round(to_s, 3),
    }
    if src is not None:
        payload["src"] = str(src)
    if base is not None:
        payload["base"] = str(base)
    if names is not None:
        payload["names"] = [str(n) for n in names]

    wait_after: Optional[float] = None if to_s == 0.0 else (to_s + 120.0)
    queue_cap = 360.0 if to_s == 0.0 else max(360.0, to_s + 120.0)
    resp = _submit_relay_request(
        job_dir,
        payload,
        wait_after_start_s=wait_after,
        queue_wait_cap_s=queue_cap,
        stale_s=stale_s,
        progress_cb=progress_cb,
    )
    if not resp.get("ok"):
        msg = str(resp.get("error") or "Relayed drive_push failed.")
        if resp.get("error_kind") == "policy":
            raise ColabPolicyError(msg)
        raise ColabError(msg)
    result = resp.get("result")
    return dict(result) if isinstance(result, dict) else {"ok": True}


def submit_relay_drive_pull(
    job_dir: Path,
    *,
    drive_path: str,
    host: str,
    dst: str,
    overwrite: bool = False,
    timeout: float = 1800.0,
    stale_s: float = HEARTBEAT_STALE_S,
) -> dict[str, Any]:
    """Worker-side entry point: delegate Data Drive `drive-pull` to the v1.4 runner relay."""
    from .colab import ColabError, ColabPolicyError

    to_s = float(timeout)
    if not math.isfinite(to_s) or to_s < 15.0 or to_s > MAX_RELAY_ASYNC_TIMEOUT_S:
        raise ColabPolicyError(f"Invalid drive-pull timeout {timeout!r} (allowed 15..{MAX_RELAY_ASYNC_TIMEOUT_S:g}s).")
    payload: dict[str, Any] = {
        "op": "drive_pull",
        "drive_path": str(drive_path),
        "host": str(host),
        "dst": str(dst),
        "overwrite": bool(overwrite),
        "timeout": round(to_s, 3),
    }
    resp = _submit_relay_request(
        job_dir,
        payload,
        wait_after_start_s=to_s + 120.0,
        queue_wait_cap_s=max(360.0, to_s + 120.0),
        stale_s=stale_s,
    )
    if not resp.get("ok"):
        msg = str(resp.get("error") or "Relayed drive_pull failed.")
        if resp.get("error_kind") == "policy":
            raise ColabPolicyError(msg)
        raise ColabError(msg)
    result = resp.get("result")
    return dict(result) if isinstance(result, dict) else {"ok": True}


# ---------------------------------------------------------------------------- Runner-side relay server

@dataclass
class _QueuedRequest:
    req_id: str
    claimed_path: Path
    enqueued_at: float


class ColabExecRelay:
    """Runner-side file-based relay executing worker Colab `exec`/`fetch`/`cache_put` outside agy.exe.

    Runs 2 lightweight daemon threads (scanner/heartbeat + FIFO executor) completely separate from
    `ColabWatchdog`. Per-job concurrency is strictly 1 (FIFO); global concurrency across all runners
    is bounded to 3 via cross-process OS lockfiles.
    """

    def __init__(
        self,
        config: WorkfusionConfig,
        job_id: str,
        job_dir: Path,
        spec: dict[str, Any],
        *,
        heartbeat_interval_s: float = HEARTBEAT_INTERVAL_S,
        scan_interval_s: float = SCAN_INTERVAL_S,
        global_slots: int = GLOBAL_RELAY_SLOTS,
        client_factory: Optional[Callable[[WorkfusionConfig, Any], Any]] = None,
        drive_token_provider: Optional[Callable[[], Any]] = None,
        ssh_builder: Optional[Callable[[str, str], list[str]]] = None,
    ) -> None:
        self.config = config
        self.job_id = str(job_id)
        self.job_dir = Path(job_dir)
        self.files = JobFiles(self.job_dir)
        self.relay_dir = self.files.colab_relay_dir
        self.spec = dict(spec)
        self.heartbeat_interval_s = max(0.2, float(heartbeat_interval_s))
        self.scan_interval_s = max(0.02, float(scan_interval_s))
        self.global_slots = max(1, int(global_slots))
        self._client_factory = client_factory
        self._drive_token_provider = drive_token_provider
        self._ssh_builder = ssh_builder

        # Freeze policy in memory at start using strict frozen AND current worker rules (never re-read worker-writable policy!).
        from .colab import CallerContext, load_effective_policy
        worker_init_ctx = CallerContext(
            is_worker=True,
            job_id=self.job_id,
            job_dir=self.job_dir,
            state_dir=self.config.state_dir,
        )
        self._policy = load_effective_policy(self.config, worker_init_ctx, self.spec)

        # Authoritative audit log lives under `<state_dir>/colab/relay/<job_id>/audit.jsonl`!
        self.audit_path = self.config.colab_relay_audit_dir / self.job_id / "audit.jsonl"
        self.work_dir = self.config.colab_relay_work_dir

        self.epoch = uuid.uuid4().hex[:16]
        self._seq = 0
        self._phase = "idle"
        self._active_req_id: Optional[str] = None
        self._bytes_streamed: Optional[int] = None
        self._state_lock = threading.Lock()
        self._active_drive_targets: set[tuple[str, str]] = set()
        self._stop_ev = threading.Event()
        self._cancel_sticky = False
        self._abort_sessions: set[str] = set()
        self._seen_uuids: set[str] = set()
        self._queue: queue.Queue[Optional[_QueuedRequest]] = queue.Queue()
        self._drive_queue: queue.Queue[Optional[_QueuedRequest]] = queue.Queue()
        self._push_queue: queue.Queue[Optional[_QueuedRequest]] = queue.Queue()
        self._pin: Optional[_DirPin] = None
        self._t_scan: Optional[threading.Thread] = None
        self._t_exec: Optional[threading.Thread] = None
        self._t_drive: Optional[threading.Thread] = None
        self._t_push: Optional[threading.Thread] = None
        self._pid = os.getpid()
        self._pid_ident = process_identity(self._pid)
        self._last_gc_m = 0.0

    def start(self) -> None:
        """Create/pin relay directory, recover orphaned `.claimed` files, write initial heartbeat, spawn threads."""
        if _is_reparse_point_win(self.job_dir):
            raise OSError("Job directory is a symlink or reparse point; refusing to start Colab relay.")
        self.relay_dir.mkdir(parents=True, exist_ok=True)
        if _is_reparse_point_win(self.relay_dir):
            raise OSError("Relay directory is a symlink or reparse point; refusing to start Colab relay.")
        self.audit_path.parent.mkdir(parents=True, exist_ok=True)
        self.work_dir.mkdir(parents=True, exist_ok=True)

        pin = _DirPin(self.relay_dir)
        if not pin.acquire():
            raise OSError("Could not safely pin Colab relay directory (possible reparse point).")
        self._pin = pin

        self._stop_ev.clear()
        self._load_seen_uuids()
        self._recover_claimed_on_startup()
        self._write_heartbeat(stopped=False)  # synchronous before spawning agy.exe!

        self._t_scan = threading.Thread(target=self._scanner_loop, name=f"wf-relay-scan-{self.job_id[-6:]}", daemon=True)
        self._t_exec = threading.Thread(target=self._executor_loop, args=(self._queue, True), name=f"wf-relay-exec-{self.job_id[-6:]}", daemon=True)
        self._t_drive = threading.Thread(target=self._executor_loop, args=(self._drive_queue, False), name=f"wf-relay-drv-{self.job_id[-6:]}", daemon=True)
        self._t_push = threading.Thread(target=self._executor_loop, args=(self._push_queue, False), name=f"wf-relay-push-{self.job_id[-6:]}", daemon=True)
        self._t_scan.start()
        self._t_exec.start()
        self._t_drive.start()
        self._t_push.start()

    def abort_session(self, session_name: str) -> None:
        """Signal any active/queued exec targeting `session_name` to abort immediately (used before teardown)."""
        with self._state_lock:
            self._abort_sessions.add(str(session_name))

    def mark_cancelled(self) -> None:
        """Record sticky job cancellation (never cleared even if worker deletes cancel.request)."""
        self._cancel_sticky = True

    def stop(self, *, timeout: float = 10.0) -> None:
        """Stop scanner/executor threads, drain pending queue with clean error, write stopped heartbeat, unpin dir."""
        self._stop_ev.set()
        self._queue.put(None)
        self._drive_queue.put(None)
        self._push_queue.put(None)
        if self._t_scan is not None:
            self._t_scan.join(timeout=max(1.0, timeout * 0.25))
            self._t_scan = None
        if self._t_exec is not None:
            self._t_exec.join(timeout=max(1.0, timeout * 0.25))
            self._t_exec = None
        if self._t_drive is not None:
            self._t_drive.join(timeout=max(1.0, timeout * 0.25))
            self._t_drive = None
        if self._t_push is not None:
            self._t_push.join(timeout=max(1.0, timeout * 0.25))
            self._t_push = None
        # Drain any queued items that never launched across all lanes.
        for q_ref in (self._queue, self._drive_queue, self._push_queue):
            while True:
                try:
                    item = q_ref.get_nowait()
                except queue.Empty:
                    break
                if item is not None:
                    self._emit_error_response(
                        item.req_id,
                        op="exec",
                        session=None,
                        code_sha256=None,
                        returncode=1,
                        error="Colab exec relay stopped before command started.",
                        error_kind="runtime",
                        duration_s=0.0,
                        claimed_path=item.claimed_path,
                    )
        with contextlib.suppress(OSError):
            self._write_heartbeat(stopped=True)
        if self._pin is not None:
            self._pin.release()
            self._pin = None

    def _is_job_cancelled(self) -> bool:
        if self._cancel_sticky:
            return True
        if self.files.cancel.exists():
            self._cancel_sticky = True
            return True
        return False

    def _set_phase(self, phase: str, req_id: Optional[str]) -> None:
        with self._state_lock:
            self._phase = phase
            self._active_req_id = req_id

    def _write_heartbeat(self, *, stopped: bool = False) -> None:
        with self._state_lock:
            self._seq += 1
            payload = {
                "version": RELAY_PROTOCOL_VERSION,
                "capabilities": sorted(_ALLOWED_RELAY_OPS),
                "job_id": self.job_id,
                "pid": self._pid,
                "pid_identity": self._pid_ident,
                "epoch": self.epoch,
                "seq": self._seq,
                "phase": "stopped" if stopped else self._phase,
                "active_req_id": None if stopped else self._active_req_id,
                "bytes_streamed": None if stopped else self._bytes_streamed,
                "updated_at": round(time.time(), 3),
                "stopped": bool(stopped),
            }
        write_json_excl_atomic(self.relay_dir / "heartbeat.json", payload, prefix=".hb_")

    def _effective_drive_policy(self) -> Any:
        """Tightening-only refresh of `self._policy` against current global `policy.json` (never loosens)."""
        import dataclasses
        from .colab import _read_global_policy_checked, effective_drive_worker_write, policy_from_dict

        pol = self._policy
        p_exists, p_corrupt, frozen = _read_global_policy_checked(self.config.colab_policy_file)
        if not p_exists and not p_corrupt:
            return pol
        rt_colab = (
            self.spec["runtime"]["colab"]
            if (isinstance(self.spec.get("runtime"), dict) and isinstance(self.spec["runtime"].get("colab"), dict))
            else None
        )
        eff_dww = "results"
        if pol.drive_worker_write == "full":
            eff_dww = effective_drive_worker_write(
                rt_colab,
                frozen,
                self.config,
                require_spec=True,
                global_policy_exists=p_exists,
                global_policy_corrupt=p_corrupt,
                ambient_env_raw=os.environ.get("ZTC_WF_DRIVE_WORKER_WRITE"),
            )
        if isinstance(frozen, dict):
            fpol = policy_from_dict(frozen, self.config)
            union_globs = tuple(dict.fromkeys((*pol.drive_deny_globs, *fpol.drive_deny_globs)))
            pos_caps = [x for x in (pol.push_max_gb, fpol.push_max_gb) if x > 0.0]
            stricter_push_max = min(pos_caps) if pos_caps else 0.0
            ddr = pol.data_drive_remote if fpol.data_drive_remote is not None else None
            return dataclasses.replace(
                pol,
                data_drive_remote=ddr,
                drive_deny_globs=union_globs,
                push_max_gb=stricter_push_max,
                drive_worker_write=eff_dww,
                allow_datasets=False,
            )
        return dataclasses.replace(pol, drive_worker_write=eff_dww, allow_datasets=False)

    @contextlib.contextmanager
    def _drive_target_lock(self, remote: str, rel_drive: str) -> Iterator[bool]:
        """Refuse overlapping Drive writes to the same or prefix-overlapping `(remote, rel_drive)` within this relay."""
        rem_s = str(remote)
        rel_l = str(rel_drive).strip().strip("/").lower()
        key = (rem_s, rel_l)
        with self._state_lock:
            conflict = any(
                k_rem == rem_s and (
                    k_rel == rel_l
                    or k_rel.startswith(rel_l + "/")
                    or rel_l.startswith(k_rel + "/")
                )
                for (k_rem, k_rel) in self._active_drive_targets
            )
            if conflict:
                acquired = False
            else:
                self._active_drive_targets.add(key)
                acquired = True
        try:
            yield acquired
        finally:
            if acquired:
                with self._state_lock:
                    self._active_drive_targets.discard(key)

    def _append_audit(self, entry: dict[str, Any]) -> None:
        try:
            self.audit_path.parent.mkdir(parents=True, exist_ok=True)
            line = json.dumps(entry, ensure_ascii=False) + "\n"
            with open(self.audit_path, "a", encoding="utf-8") as fh:
                fh.write(line)
        except OSError as exc:
            logger.debug("Relay audit write failed: %s", exc)

    def _load_seen_uuids(self) -> None:
        with contextlib.suppress(OSError):
            for p in self.relay_dir.iterdir():
                m = _RESP_FILE_RE.match(p.name)
                if m:
                    self._seen_uuids.add(m.group(1))
        if self.audit_path.is_file():
            with contextlib.suppress(OSError):
                for ln in self.audit_path.read_text(encoding="utf-8", errors="replace").splitlines():
                    if not ln.strip():
                        continue
                    with contextlib.suppress(ValueError):
                        obj = json.loads(ln)
                        rid = obj.get("req_id")
                        if isinstance(rid, str) and _UUID_HEX_RE.match(rid):
                            self._seen_uuids.add(rid)

    def _recover_claimed_on_startup(self) -> None:
        """Mark leftover `req-*.claimed` without response cleanly; NEVER re-run them."""
        try:
            entries = sorted(self.relay_dir.iterdir(), key=lambda p: p.name)
        except OSError:
            return
        for p in entries:
            m = _CLAIMED_FILE_RE.match(p.name)
            if not m:
                continue
            rid = m.group(1)
            self._seen_uuids.add(rid)
            resp_p = self.relay_dir / f"resp-{rid}.json"
            started_p = self.relay_dir / f"started-{rid}"
            was_started = started_p.exists()
            if not resp_p.exists():
                msg = (
                    "runner restarted; outcome unknown (command was not re-run)"
                    if was_started
                    else "runner restarted before command started (not re-run)"
                )
                resp = {
                    "version": RELAY_PROTOCOL_VERSION,
                    "req_id": rid,
                    "job_id": self.job_id,
                    "ok": False,
                    "returncode": 1,
                    "stdout": "",
                    "stderr": msg,
                    "truncated": False,
                    "stdout_truncated": False,
                    "stderr_truncated": False,
                    "timed_out": False,
                    "interrupted": False,
                    "aborted": True,
                    "outcome_unknown": bool(was_started),
                    "error": msg,
                    "error_kind": "runtime",
                    "finished_at": round(time.time(), 3),
                }
                with contextlib.suppress(OSError):
                    write_json_excl_atomic(resp_p, resp, prefix=".resp_")
                self._append_audit({
                    "ts": round(time.time(), 3),
                    "req_id": rid,
                    "job_id": self.job_id,
                    "op": "recovered_claimed",
                    "session": None,
                    "code_sha256": None,
                    "returncode": 1,
                    "duration_s": 0.0,
                    "stdout_bytes": 0,
                    "stderr_bytes": len(msg.encode("utf-8")),
                    "truncated": False,
                    "timed_out": False,
                    "outcome_unknown": bool(was_started),
                    "error": msg,
                })
            with contextlib.suppress(OSError):
                p.unlink()
            with contextlib.suppress(OSError):
                started_p.unlink()

    def _emit_error_response(
        self,
        req_id: str,
        *,
        op: str,
        session: Optional[str],
        code_sha256: Optional[str],
        returncode: int,
        error: str,
        error_kind: str,
        duration_s: float,
        claimed_path: Optional[Path] = None,
        aborted: bool = False,
        outcome_unknown: bool = False,
    ) -> None:
        resp_p = self.relay_dir / f"resp-{req_id}.json"
        if not resp_p.exists():
            payload = {
                "version": RELAY_PROTOCOL_VERSION,
                "req_id": req_id,
                "job_id": self.job_id,
                "ok": False,
                "returncode": int(returncode),
                "stdout": "",
                "stderr": error,
                "truncated": False,
                "stdout_truncated": False,
                "stderr_truncated": False,
                "timed_out": False,
                "interrupted": False,
                "aborted": bool(aborted),
                "outcome_unknown": bool(outcome_unknown),
                "error": error,
                "error_kind": error_kind,
                "duration_s": round(duration_s, 3),
                "finished_at": round(time.time(), 3),
            }
            with contextlib.suppress(OSError):
                write_json_excl_atomic(resp_p, payload, prefix=".resp_")
        self._append_audit({
            "ts": round(time.time(), 3),
            "req_id": req_id,
            "job_id": self.job_id,
            "op": op,
            "session": session,
            "code_sha256": code_sha256,
            "returncode": int(returncode),
            "duration_s": round(duration_s, 3),
            "stdout_bytes": 0,
            "stderr_bytes": len(error.encode("utf-8")),
            "truncated": False,
            "timed_out": False,
            "outcome_unknown": bool(outcome_unknown),
            "error": error[:200],
        })
        if claimed_path is not None:
            with contextlib.suppress(OSError):
                claimed_path.unlink()
        with contextlib.suppress(OSError):
            (self.relay_dir / f"started-{req_id}").unlink()

    def _scanner_loop(self) -> None:
        last_hb = time.monotonic()
        self._last_gc_m = last_hb
        while not self._stop_ev.is_set():
            try:
                now_m = time.monotonic()
                if (now_m - last_hb) >= self.heartbeat_interval_s:
                    self._write_heartbeat(stopped=False)
                    last_hb = now_m
                self._scan_once()
                if (now_m - self._last_gc_m) >= GC_INTERVAL_S:
                    self._gc_old_files()
                    self._last_gc_m = now_m
            except Exception as exc:  # noqa: BLE001 - never let scanner/heartbeat thread die silently
                logger.debug("Relay scanner tick error: %s", exc)
                time.sleep(0.25)
            self._stop_ev.wait(timeout=self.scan_interval_s)

    def _scan_once(self) -> None:
        candidates: list[tuple[float, str, Path, str]] = []
        try:
            for ent in os.scandir(str(self.relay_dir)):
                m = _REQ_FILE_RE.match(ent.name)
                if not m:
                    continue
                rid = m.group(1)
                try:
                    st = ent.stat(follow_symlinks=False)
                    mtime = float(st.st_mtime)
                except OSError:
                    continue
                candidates.append((mtime, ent.name, Path(ent.path), rid))
        except OSError:
            return
        # Strict FIFO per job sorted by (mtime, filename).
        candidates.sort(key=lambda t: (t[0], t[1]))
        for _, _, req_p, rid in candidates:
            if self._stop_ev.is_set():
                return
            if rid in self._seen_uuids:
                # Duplicate request UUID: NEVER re-run and NEVER overwrite existing resp-<uuid>.json!
                with contextlib.suppress(OSError):
                    req_p.unlink()
                continue
            if _is_reparse_point_win(req_p) or not _path_within(self.relay_dir, req_p):
                self._seen_uuids.add(rid)
                self._emit_error_response(
                    rid, op="invalid", session=None, code_sha256=None, returncode=2,
                    error="Rejected request: symlink or reparse point not allowed.",
                    error_kind="policy", duration_s=0.0,
                )
                with contextlib.suppress(OSError):
                    req_p.unlink()
                continue
            claimed_p = self.relay_dir / f"req-{rid}.claimed"
            try:
                os.rename(str(req_p), str(claimed_p))
            except FileExistsError:
                self._seen_uuids.add(rid)
                continue
            except FileNotFoundError:
                continue
            except PermissionError:
                # Windows Defender / AV momentary lock -> retry on next scan tick!
                continue
            except OSError:
                continue
            self._seen_uuids.add(rid)
            q_item = _QueuedRequest(req_id=rid, claimed_path=claimed_p, enqueued_at=time.monotonic())
            # Route long Drive ops onto dedicated Drive/Push lanes so `drive_push` never starves `save`/`fetch` or `exec`!
            target_q = self._queue
            raw_peek, err_peek = read_safe_bounded_file(claimed_p, max_bytes=MAX_RELAY_REQUEST_BYTES)
            if err_peek is None and raw_peek is not None:
                with contextlib.suppress(ValueError, UnicodeDecodeError):
                    op_peek = json.loads(raw_peek.decode("utf-8")).get("op")
                    if op_peek in _PUSH_LANE_OPS:
                        target_q = self._push_queue
                    elif op_peek in _DRIVE_LANE_OPS:
                        target_q = self._drive_queue
            target_q.put(q_item)

    def _gc_old_files(self) -> None:
        now = time.time()
        resps: list[tuple[float, Path]] = []
        try:
            for ent in os.scandir(str(self.relay_dir)):
                p = Path(ent.path)
                try:
                    age = now - float(ent.stat(follow_symlinks=False).st_mtime)
                except OSError:
                    continue
                if _RESP_FILE_RE.match(ent.name):
                    resps.append((age, p))
                elif (ent.name.endswith(".tmp") or ent.name.endswith(".abandoned") or ent.name.startswith("cancel-")) and age > GC_TMP_MAX_AGE_S:
                    with contextlib.suppress(OSError):
                        p.unlink()
        except OSError:
            return
        # Sort oldest first; never delete responses younger than GC_RESP_MIN_AGE_S.
        resps.sort(key=lambda t: t[0], reverse=True)
        for idx, (age, p) in enumerate(resps):
            excess = len(resps) - idx > GC_RESP_MAX_KEEP
            if age > GC_RESP_MAX_AGE_S or (excess and age > GC_RESP_MIN_AGE_S):
                with contextlib.suppress(OSError):
                    p.unlink()

    def _executor_loop(self, q_ref: "queue.Queue[Optional[_QueuedRequest]]", is_exec_lane: bool = True) -> None:
        while True:
            item = q_ref.get()
            if item is None:
                return
            try:
                self._process_item(item)
            except Exception as exc:  # noqa: BLE001
                from .colab import sanitize_diagnostic
                self._emit_error_response(
                    item.req_id, op="unknown", session=None, code_sha256=None, returncode=1,
                    error=f"Internal relay error: {sanitize_diagnostic(exc, limit=180)}",
                    error_kind="runtime", duration_s=0.0, claimed_path=item.claimed_path,
                )
            finally:
                if is_exec_lane:
                    self._set_phase("idle", None)

    def _check_pre_exec_gates(
        self, req_id: str, session_name: Optional[str], *, epoch_req: str, not_after: float
    ) -> Optional[tuple[int, str, str]]:
        """Verify request not cancelled/expired/stale-epoch, job active, within budget, and runtime owned & active."""
        from .colab import (
            WF_SESSION_RE,
            _LOCK_LEVEL_RUNTIMES,
            _accrue_all_unlocked,
            _job_budget_from_sources,
            _load_registry_unlocked,
            _ordered_lock,
            effective_daily_spent_unlocked,
        )

        if self._stop_ev.is_set() or self._is_job_cancelled():
            return 1, "Job cancelled or relay stopping; command not run.", "runtime"
        if (self.relay_dir / f"cancel-{req_id}").exists():
            return 1, "Request abandoned/cancelled by worker before launch; not run.", "runtime"
        if not isinstance(epoch_req, str) or not epoch_req or epoch_req != self.epoch:
            return 1, "Stale or missing relay request epoch; not run.", "runtime"
        if time.time() > not_after:
            return 1, "Relay request expired (past not_after deadline); not run.", "runtime"

        st = read_status(self.files)
        if is_terminal_value(st.get("status")):
            return 2, "Job is already terminal; refusing relay request.", "policy"

        if session_name is not None:
            if not WF_SESSION_RE.match(session_name):
                return 2, "Invalid Colab session name.", "policy"
            with self._state_lock:
                if session_name in self._abort_sessions:
                    return 1, f"Runtime '{session_name}' is stopping/stopped.", "runtime"

        now = time.time()
        with _ordered_lock(self.config.colab_runtimes_lock, _LOCK_LEVEL_RUNTIMES, timeout=10.0):
            reg = _load_registry_unlocked(self.config.colab_runtimes_file)
            _accrue_all_unlocked(reg, now)
            if self.job_id in reg["closed_jobs"]:
                return 2, "Job Colab lease is closed; refusing relay request.", "policy"
            if session_name is not None:
                rec = reg["runtimes"].get(session_name)
                if not isinstance(rec, dict) or rec.get("job_id") != self.job_id:
                    return 2, "Session is not owned by this job.", "policy"
                if rec.get("state") != "active":
                    return 1, f"Runtime '{session_name}' is not active (state={rec.get('state')!r}).", "runtime"
                job_budget = _job_budget_from_sources(reg, self.job_id, self.spec)
                job_spent = float(reg["job_cu"].get(self.job_id) or 0.0)
                if job_budget > 0 and job_spent >= job_budget:
                    return 2, f"Per-job Colab budget exceeded ({job_spent:.2f}/{job_budget:.2f} CU).", "policy"
                daily_spent = effective_daily_spent_unlocked(reg, now)
                if self._policy.daily_cu > 0 and daily_spent >= self._policy.daily_cu:
                    return 2, f"Global daily Colab budget exceeded ({daily_spent:.2f}/{self._policy.daily_cu:.2f} CU).", "policy"
        return None

    def _runtime_still_active_unlocked(self, session_name: str) -> bool:
        with self._state_lock:
            if session_name in self._abort_sessions:
                return False
        data = read_json_shared(self.config.colab_runtimes_file, max_bytes=4 * 1024 * 1024)
        if not isinstance(data, dict):
            return True  # don't kill on momentary read glitch
        rec = (data.get("runtimes") or {}).get(session_name) if isinstance(data.get("runtimes"), dict) else None
        if not isinstance(rec, dict):
            return False
        return rec.get("state") == "active"

    def _process_item(self, item: _QueuedRequest) -> None:
        t0 = time.monotonic()
        rid = item.req_id
        raw, err_code = read_safe_bounded_file(item.claimed_path, max_bytes=MAX_RELAY_REQUEST_BYTES)
        if raw is None:
            msg_map = {
                "request_too_large": "Request exceeds 64 KiB cap; upload script via `ztc-wf colab upload` first.",
                "reparse_point_rejected": "Rejected request: symlink or reparse point not allowed.",
                "hardlink_rejected": "Rejected request: hardlinked request file not allowed.",
                "directory_rejected": "Rejected request: directory is not a valid request.",
            }
            msg = msg_map.get(err_code or "", f"Rejected unreadable request ({err_code or 'io_error'}).")
            self._emit_error_response(
                rid, op="invalid", session=None, code_sha256=None, returncode=2,
                error=msg, error_kind="policy", duration_s=time.monotonic() - t0, claimed_path=item.claimed_path,
            )
            return

        # Never echo raw request field values in validation errors (Finding #2).
        try:
            obj = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            self._emit_error_response(
                rid, op="invalid", session=None, code_sha256=None, returncode=2,
                error="Malformed UTF-8/JSON in relay request.", error_kind="policy",
                duration_s=time.monotonic() - t0, claimed_path=item.claimed_path,
            )
            return
        if not isinstance(obj, dict):
            self._emit_error_response(
                rid, op="invalid", session=None, code_sha256=None, returncode=2,
                error="Relay request must be a JSON object.", error_kind="policy",
                duration_s=time.monotonic() - t0, claimed_path=item.claimed_path,
            )
            return
        if obj.get("req_id") != rid:
            self._emit_error_response(
                rid, op="invalid", session=None, code_sha256=None, returncode=2,
                error="Relay request req_id does not match filename.", error_kind="policy",
                duration_s=time.monotonic() - t0, claimed_path=item.claimed_path,
            )
            return
        op = obj.get("op")
        if not isinstance(op, str) or op not in _ALLOWED_RELAY_OPS:
            self._emit_error_response(
                rid, op="invalid", session=None, code_sha256=None, returncode=2,
                error="Unsupported relay operation.", error_kind="policy",
                duration_s=time.monotonic() - t0, claimed_path=item.claimed_path,
            )
            return
        epoch_req = obj.get("epoch") if isinstance(obj.get("epoch"), str) else ""
        raw_na = obj.get("not_after")
        now_w = time.time()
        max_na = now_w + MAX_RELAY_ASYNC_TIMEOUT_S + 3600.0
        if isinstance(raw_na, (int, float)) and not isinstance(raw_na, bool) and math.isfinite(float(raw_na)):
            not_after = min(float(raw_na), max_na)
        else:
            not_after = now_w + 600.0

        if op == "exec":
            self._handle_exec(item, obj, epoch_req=epoch_req, not_after=not_after, t0=t0)
        elif op == "fetch":
            self._handle_fetch(item, obj, epoch_req=epoch_req, not_after=not_after, t0=t0)
        elif op == "cache_put":
            self._handle_cache_put(item, obj, epoch_req=epoch_req, not_after=not_after, t0=t0)
        elif op == "cache_list":
            self._handle_cache_meta_op(item, "cache_list", obj, epoch_req=epoch_req, not_after=not_after, t0=t0)
        elif op == "cache_rm":
            self._handle_cache_meta_op(item, "cache_rm", obj, epoch_req=epoch_req, not_after=not_after, t0=t0)
        elif op == "cache_verify":
            self._handle_cache_meta_op(item, "cache_verify", obj, epoch_req=epoch_req, not_after=not_after, t0=t0)
        elif op == "drive_fetch":
            self._handle_drive_fetch(item, obj, epoch_req=epoch_req, not_after=not_after, t0=t0)
        elif op == "drive_save":
            self._handle_drive_save(item, obj, epoch_req=epoch_req, not_after=not_after, t0=t0)
        elif op == "drive_pull":
            self._handle_drive_pull(item, obj, epoch_req=epoch_req, not_after=not_after, t0=t0)
        elif op == "drive_push":
            self._handle_drive_push(item, obj, epoch_req=epoch_req, not_after=not_after, t0=t0)

    def _make_client(self) -> Any:
        from .colab import ColabClient
        if self._client_factory is not None:
            return self._client_factory(self.config, self._policy)
        return ColabClient(self.config, policy=self._policy)

    def _handle_exec(
        self, item: _QueuedRequest, obj: dict[str, Any], *, epoch_req: str, not_after: float, t0: float
    ) -> None:
        from .colab import ColabPolicyError, _runtime_op_lease, read_cli_session_entry, validate_env_pairs

        rid = item.req_id
        sess = obj.get("session")
        code = obj.get("code")
        if not isinstance(sess, str) or not isinstance(code, str):
            self._emit_error_response(
                rid, op="exec", session=None, code_sha256=None, returncode=2,
                error="Relay exec requires string `session` and `code`.", error_kind="policy",
                duration_s=time.monotonic() - t0, claimed_path=item.claimed_path,
            )
            return
        code_sha = hashlib.sha256(code.encode("utf-8", errors="replace")).hexdigest()

        raw_wt = obj.get("wall_timeout", DEFAULT_RELAY_WALL_TIMEOUT_S)
        raw_it = obj.get("idle_timeout", 60.0)
        if isinstance(raw_wt, bool) or not isinstance(raw_wt, (int, float)):
            self._emit_error_response(
                rid, op="exec", session=sess, code_sha256=code_sha, returncode=2,
                error="Invalid wall_timeout type.", error_kind="policy",
                duration_s=time.monotonic() - t0, claimed_path=item.claimed_path,
            )
            return
        wt = float(raw_wt)
        if not math.isfinite(wt) or wt < MIN_RELAY_WALL_TIMEOUT_S or wt > MAX_RELAY_WALL_TIMEOUT_S:
            self._emit_error_response(
                rid, op="exec", session=sess, code_sha256=code_sha, returncode=2,
                error=f"wall_timeout outside allowed range ({MIN_RELAY_WALL_TIMEOUT_S:g}..{MAX_RELAY_WALL_TIMEOUT_S:g}s).",
                error_kind="policy", duration_s=time.monotonic() - t0, claimed_path=item.claimed_path,
            )
            return
        if isinstance(raw_it, bool) or not isinstance(raw_it, (int, float)):
            it = min(60.0, wt)
        else:
            it_f = float(raw_it)
            it = min(max(0.0, it_f), wt) if math.isfinite(it_f) else min(60.0, wt)

        raw_env = obj.get("env")
        if raw_env is None:
            clean_env: list[str] = []
        elif isinstance(raw_env, list) and len(raw_env) <= MAX_RELAY_ENV_COUNT:
            try:
                clean_env = validate_env_pairs(raw_env)
            except ColabPolicyError:
                self._emit_error_response(
                    rid, op="exec", session=sess, code_sha256=code_sha, returncode=2,
                    error="Rejected invalid or secret-like --env entry.", error_kind="policy",
                    duration_s=time.monotonic() - t0, claimed_path=item.claimed_path,
                )
                return
            if sum(len(x.encode("utf-8")) for x in clean_env) > MAX_RELAY_ENV_TOTAL_BYTES:
                self._emit_error_response(
                    rid, op="exec", session=sess, code_sha256=code_sha, returncode=2,
                    error="Total --env bytes exceed 16 KiB limit.", error_kind="policy",
                    duration_s=time.monotonic() - t0, claimed_path=item.claimed_path,
                )
                return
        else:
            self._emit_error_response(
                rid, op="exec", session=sess, code_sha256=code_sha, returncode=2,
                error="Invalid --env list or count exceeds limit.", error_kind="policy",
                duration_s=time.monotonic() - t0, claimed_path=item.claimed_path,
            )
            return

        gate = self._check_pre_exec_gates(rid, sess, epoch_req=epoch_req, not_after=not_after)
        if gate is not None:
            rc_g, err_g, kind_g = gate
            self._emit_error_response(
                rid, op="exec", session=sess, code_sha256=code_sha, returncode=rc_g,
                error=err_g, error_kind=kind_g, duration_s=time.monotonic() - t0, claimed_path=item.claimed_path,
            )
            return

        # Wait for one of 3 global cross-runner relay slots (level 3.2).
        self._set_phase("waiting_slot", rid)
        with contextlib.suppress(OSError):
            self._write_heartbeat(stopped=False)

        def _wait_abort() -> bool:
            return (
                self._stop_ev.is_set()
                or self._is_job_cancelled()
                or time.time() > not_after
                or (self.relay_dir / f"cancel-{rid}").exists()
                or not self._runtime_still_active_unlocked(sess)
            )

        slot_lock = _acquire_global_relay_slot(self.config.state_dir, num_slots=self.global_slots, abort_cb=_wait_abort)
        if slot_lock is None:
            self._emit_error_response(
                rid, op="exec", session=sess, code_sha256=code_sha, returncode=1,
                error="Aborted waiting for global relay slot (cancelled, expired, or runtime stopping).",
                error_kind="runtime", duration_s=time.monotonic() - t0, claimed_path=item.claimed_path, aborted=True,
            )
            return

        try:
            # Acquire per-runtime serialization lock (level 3.5).
            with runtime_op_serialize_lock(
                self.config.state_dir, sess, timeout=max(5.0, min(60.0, not_after - time.time())), abort_cb=_wait_abort
            ) as got_rt:
                if not got_rt:
                    self._emit_error_response(
                        rid, op="exec", session=sess, code_sha256=code_sha, returncode=1,
                        error=f"Runtime '{sess}' busy or stopping; could not acquire execution lock.",
                        error_kind="runtime", duration_s=time.monotonic() - t0, claimed_path=item.claimed_path, aborted=True,
                    )
                    return

                # Final gate check right BEFORE launching (catches stop/cancel/expire during slot wait!).
                gate2 = self._check_pre_exec_gates(rid, sess, epoch_req=epoch_req, not_after=not_after)
                if gate2 is not None:
                    rc_g, err_g, kind_g = gate2
                    self._emit_error_response(
                        rid, op="exec", session=sess, code_sha256=code_sha, returncode=rc_g,
                        error=err_g, error_kind=kind_g, duration_s=time.monotonic() - t0, claimed_path=item.claimed_path,
                    )
                    return

                client = self._make_client()
                # Best-effort kernel wedged-busy check (Finding #18).
                with contextlib.suppress(Exception):
                    hc_pre = client.http_for_session(sess, refresh=False, timeout=5.0)
                    ent_pre = read_cli_session_entry(sess, cli_config=self._policy.cli_config)
                    kid_pre = ent_pre.get("kernel_id") if isinstance(ent_pre, dict) else None
                    if hc_pre is not None and isinstance(kid_pre, str) and kid_pre:
                        kernels = hc_pre.list_kernels(timeout=3.0)
                        if isinstance(kernels, list):
                            km = next((k for k in kernels if k.get("id") == kid_pre), None)
                            if isinstance(km, dict) and str(km.get("execution_state") or "").lower() == "busy":
                                self._emit_error_response(
                                    rid, op="exec", session=sess, code_sha256=code_sha, returncode=1,
                                    error=f"Remote Jupyter kernel '{kid_pre}' on '{sess}' is currently busy (previous command may still be running).",
                                    error_kind="runtime", duration_s=time.monotonic() - t0, claimed_path=item.claimed_path,
                                )
                                return

                # Mark started-<uuid> synchronously BEFORE spawning subprocess!
                started_p = self.relay_dir / f"started-{rid}"
                with contextlib.suppress(OSError):
                    write_json_excl_atomic(started_p, {"req_id": rid, "started_at": round(time.time(), 3)}, prefix=".st_")
                self._set_phase("running", rid)
                with contextlib.suppress(OSError):
                    self._write_heartbeat(stopped=False)

                remote_code = _inject_remote_env_preamble(code, clean_env)
                argv = client._base_argv() + [
                    "exec", "-s", sess, "--timeout",
                    str(int(it) if it.is_integer() else round(it, 2)),
                ]
                last_state_chk = [time.monotonic()]
                last_hb_renew = [time.monotonic()]

                try:
                    with _runtime_op_lease(self.config, sess, "exec") as renew_lease:
                        def _exec_tick() -> bool:
                            if self._stop_ev.is_set() or self._is_job_cancelled():
                                return True
                            nm = time.monotonic()
                            if (nm - last_hb_renew[0]) >= 30.0:
                                renew_lease()
                                last_hb_renew[0] = nm
                            if (nm - last_state_chk[0]) >= _STOP_ABORT_CHECK_INTERVAL_S:
                                last_state_chk[0] = nm
                                if not self._runtime_still_active_unlocked(sess):
                                    return True
                            return False

                        rc_sub, out_buf, err_buf, timed_out, aborted = run_subprocess_head_tail(
                            argv,
                            timeout=wt,
                            stdin_bytes=remote_code.encode("utf-8"),
                            env=build_clean_runner_subprocess_env(),
                            cwd=self.work_dir,
                            tick_cb=_exec_tick,
                        )
                except Exception as exc:  # noqa: BLE001
                    from .colab import sanitize_diagnostic
                    self._emit_error_response(
                        rid, op="exec", session=sess, code_sha256=code_sha, returncode=1,
                        error=sanitize_diagnostic(exc, limit=220),
                        error_kind="runtime", duration_s=time.monotonic() - t0, claimed_path=item.claimed_path,
                    )
                    return

                interrupted = False
                if timed_out:
                    with contextlib.suppress(Exception):
                        hc = client.http_for_session(sess, refresh=False, timeout=5.0)
                        ent = read_cli_session_entry(sess, cli_config=self._policy.cli_config)
                        kid = ent.get("kernel_id") if isinstance(ent, dict) else None
                        if hc is not None and isinstance(kid, str) and kid.strip():
                            interrupted = hc.interrupt_kernel(kid.strip(), timeout=5.0)

                secrets = tuple(client._extra_secrets())
                oh, ot, od = out_buf.parts()
                eh, et, ed = err_buf.parts()
                out_s, out_trunc, out_orig = cap_and_redact_head_tail(oh, ot, od, extra_secrets=secrets)
                err_s, err_trunc, err_orig = cap_and_redact_head_tail(eh, et, ed, extra_secrets=secrets)
                if timed_out:
                    note = f"colab exec relay hard timeout after {wt:g}s: remote command may still be running"
                    if interrupted:
                        note += " (kernel interrupt sent)"
                    combined_err = (err_s.rstrip() + "\n" + note).strip() if err_s else note
                    err_s = _trim_utf8_suffix(combined_err, MAX_RELAY_OUTPUT_BYTES) if len(combined_err.encode("utf-8")) > MAX_RELAY_OUTPUT_BYTES else combined_err
                elif aborted:
                    note = f"colab exec aborted: runtime '{sess}' stopping or job cancelled"
                    err_s = (err_s.rstrip() + "\n" + note).strip() if err_s else note

                final_rc = 124 if timed_out else (130 if aborted else (1 if rc_sub is None else int(rc_sub)))
                dur = round(time.monotonic() - t0, 3)
                resp = {
                    "version": RELAY_PROTOCOL_VERSION,
                    "req_id": rid,
                    "job_id": self.job_id,
                    "ok": (final_rc == 0 and not timed_out and not aborted),
                    "returncode": final_rc,
                    "stdout": out_s,
                    "stderr": err_s,
                    "stdout_truncated": out_trunc,
                    "stderr_truncated": err_trunc,
                    "truncated": bool(out_trunc or err_trunc),
                    "timed_out": bool(timed_out),
                    "interrupted": bool(interrupted),
                    "aborted": bool(aborted),
                    "outcome_unknown": False,
                    "duration_s": dur,
                    "finished_at": round(time.time(), 3),
                }
                with contextlib.suppress(OSError):
                    write_json_excl_atomic(self.relay_dir / f"resp-{rid}.json", resp, prefix=".resp_")
                self._append_audit({
                    "ts": round(time.time(), 3),
                    "req_id": rid,
                    "job_id": self.job_id,
                    "op": "exec",
                    "session": sess,
                    "code_sha256": code_sha,
                    "returncode": final_rc,
                    "duration_s": dur,
                    "stdout_bytes": out_orig,
                    "stderr_bytes": err_orig,
                    "truncated": bool(out_trunc or err_trunc),
                    "timed_out": bool(timed_out),
                    "outcome_unknown": False,
                    "error": None if final_rc == 0 else (err_s[-180:] if err_s else f"exit {final_rc}"),
                })
                with contextlib.suppress(OSError):
                    item.claimed_path.unlink()
                with contextlib.suppress(OSError):
                    started_p.unlink()
        finally:
            with contextlib.suppress(Exception):
                slot_lock.release()

    def _handle_fetch(
        self, item: _QueuedRequest, obj: dict[str, Any], *, epoch_req: str, not_after: float, t0: float
    ) -> None:
        from .colab import CallerContext, ColabError, ColabPolicyError, sanitize_diagnostic
        from .colab_drive import fetch_to_runtime

        rid = item.req_id
        sess = obj.get("session")
        dst = obj.get("dst")
        file_id = obj.get("file_id")
        key = obj.get("key")
        name = obj.get("name")
        raw_to = obj.get("timeout", 600.0)
        verify_manifest = bool(obj.get("verify_manifest", True))

        if not isinstance(sess, str) or not isinstance(dst, str):
            self._emit_error_response(
                rid, op="fetch", session=None, code_sha256=None, returncode=2,
                error="Relay fetch requires string `session` and `dst`.", error_kind="policy",
                duration_s=time.monotonic() - t0, claimed_path=item.claimed_path,
            )
            return
        if file_id is not None and (not isinstance(file_id, str) or not _DRIVE_ID_RE.match(file_id)):
            self._emit_error_response(
                rid, op="fetch", session=sess, code_sha256=None, returncode=2,
                error="Invalid Drive file_id format.", error_kind="policy",
                duration_s=time.monotonic() - t0, claimed_path=item.claimed_path,
            )
            return
        if key is not None and (not isinstance(key, str) or not re.match(r"^[0-9a-f]{8,64}$", key)):
            self._emit_error_response(
                rid, op="fetch", session=sess, code_sha256=None, returncode=2,
                error="Invalid cache key format.", error_kind="policy",
                duration_s=time.monotonic() - t0, claimed_path=item.claimed_path,
            )
            return
        to_s = float(raw_to) if isinstance(raw_to, (int, float)) and not isinstance(raw_to, bool) else 600.0
        to_s = max(10.0, min(MAX_RELAY_ASYNC_TIMEOUT_S, to_s if math.isfinite(to_s) else 600.0))

        gate = self._check_pre_exec_gates(rid, sess, epoch_req=epoch_req, not_after=not_after)
        if gate is not None:
            rc_g, err_g, kind_g = gate
            self._emit_error_response(
                rid, op="fetch", session=sess, code_sha256=key, returncode=rc_g,
                error=err_g, error_kind=kind_g, duration_s=time.monotonic() - t0, claimed_path=item.claimed_path,
            )
            return

        started_p = self.relay_dir / f"started-{rid}"
        with contextlib.suppress(OSError):
            write_json_excl_atomic(started_p, {"req_id": rid, "started_at": round(time.time(), 3)}, prefix=".st_")
        self._set_phase("running", rid)
        with contextlib.suppress(OSError):
            self._write_heartbeat(stopped=False)

        # Runner runs fetch directly (is_worker=False so it doesn't re-enter relay, while enforcing job ownership!).
        runner_ctx = CallerContext(is_worker=False, job_id=self.job_id, job_dir=self.job_dir, state_dir=self.config.state_dir)
        try:
            res = fetch_to_runtime(
                self.config,
                runner_ctx,
                session=sess,
                file_id=file_id,
                key=key,
                name=name if isinstance(name, str) else None,
                dst=dst,
                timeout=to_s,
                verify_manifest=verify_manifest,
                client_factory=self._client_factory,
                token_provider=self._drive_token_provider,
                abort_cb=lambda: (
                    self._stop_ev.is_set() or self._is_job_cancelled() or not self._runtime_still_active_unlocked(sess)
                ),
                _spec_override=self.spec,
                _policy_override=self._policy,
                _clamp_timeout=True,
            )
        except ColabPolicyError as exc:
            self._emit_error_response(
                rid, op="fetch", session=sess, code_sha256=key, returncode=2,
                error=sanitize_diagnostic(exc, limit=260), error_kind="policy",
                duration_s=time.monotonic() - t0, claimed_path=item.claimed_path,
            )
            return
        except (ColabError, OSError, TimeoutError) as exc:
            self._emit_error_response(
                rid, op="fetch", session=sess, code_sha256=key, returncode=1,
                error=sanitize_diagnostic(exc, limit=260), error_kind="runtime",
                duration_s=time.monotonic() - t0, claimed_path=item.claimed_path,
            )
            return

        dur = round(time.monotonic() - t0, 3)
        resp = {
            "version": RELAY_PROTOCOL_VERSION,
            "req_id": rid,
            "job_id": self.job_id,
            "ok": True,
            "returncode": 0,
            "result": res,
            "duration_s": dur,
            "finished_at": round(time.time(), 3),
        }
        with contextlib.suppress(OSError):
            write_json_excl_atomic(self.relay_dir / f"resp-{rid}.json", resp, prefix=".resp_")
        self._append_audit({
            "ts": round(time.time(), 3),
            "req_id": rid,
            "job_id": self.job_id,
            "op": "fetch",
            "session": sess,
            "code_sha256": res.get("key"),
            "returncode": 0,
            "duration_s": dur,
            "stdout_bytes": int(res.get("tar_bytes") or 0),
            "stderr_bytes": 0,
            "truncated": False,
            "timed_out": False,
            "outcome_unknown": False,
            "error": None,
        })
        with contextlib.suppress(OSError):
            item.claimed_path.unlink()
        with contextlib.suppress(OSError):
            started_p.unlink()

    def _handle_cache_put(
        self, item: _QueuedRequest, obj: dict[str, Any], *, epoch_req: str, not_after: float, t0: float
    ) -> None:
        from .colab import CallerContext, ColabError, ColabPolicyError, sanitize_diagnostic
        from .colab_drive import cache_put

        rid = item.req_id
        host = obj.get("host")
        src = obj.get("src")
        name = obj.get("name")
        ephemeral = bool(obj.get("ephemeral", False))
        dereference = bool(obj.get("dereference", True))
        raw_cb = obj.get("chunk_bytes", 16 * 1024 * 1024)
        raw_to = obj.get("timeout", 3600.0)
        if not isinstance(host, str) or not isinstance(src, str):
            self._emit_error_response(
                rid, op="cache_put", session=None, code_sha256=None, returncode=2,
                error="Relay cache_put requires string `host` and `src`.", error_kind="policy",
                duration_s=time.monotonic() - t0, claimed_path=item.claimed_path,
            )
            return
        if self.spec.get("read_only") is True or str(self.spec.get("mode") or "").strip().lower() in ("read_only", "readonly", "ro"):
            self._emit_error_response(
                rid, op="cache_put", session=None, code_sha256=None, returncode=2,
                error="cache put is refused in read_only job mode.", error_kind="policy",
                duration_s=time.monotonic() - t0, claimed_path=item.claimed_path,
            )
            return
        spec_hosts = self.spec.get("ssh_hosts")
        if not isinstance(spec_hosts, list) or not spec_hosts or host not in spec_hosts:
            self._emit_error_response(
                rid, op="cache_put", session=None, code_sha256=None, returncode=2,
                error="SSH host is not in this job's allowed ssh_hosts.", error_kind="policy",
                duration_s=time.monotonic() - t0, claimed_path=item.claimed_path,
            )
            return
        cbytes = int(raw_cb) if isinstance(raw_cb, int) and not isinstance(raw_cb, bool) else (16 * 1024 * 1024)
        to_s = float(raw_to) if isinstance(raw_to, (int, float)) and not isinstance(raw_to, bool) else 3600.0
        to_s = max(15.0, min(MAX_RELAY_ASYNC_TIMEOUT_S, to_s if math.isfinite(to_s) else 3600.0))

        gate = self._check_pre_exec_gates(rid, None, epoch_req=epoch_req, not_after=not_after)
        if gate is not None:
            rc_g, err_g, kind_g = gate
            self._emit_error_response(
                rid, op="cache_put", session=None, code_sha256=None, returncode=rc_g,
                error=err_g, error_kind=kind_g, duration_s=time.monotonic() - t0, claimed_path=item.claimed_path,
            )
            return

        started_p = self.relay_dir / f"started-{rid}"
        with contextlib.suppress(OSError):
            write_json_excl_atomic(started_p, {"req_id": rid, "started_at": round(time.time(), 3)}, prefix=".st_")
        self._set_phase("running", rid)
        with contextlib.suppress(OSError):
            self._write_heartbeat(stopped=False)

        runner_ctx = CallerContext(is_worker=False, job_id=self.job_id, job_dir=self.job_dir, state_dir=self.config.state_dir)
        try:
            res = cache_put(
                self.config,
                runner_ctx,
                host=host,
                src=src,
                name=name if isinstance(name, str) else None,
                chunk_bytes=cbytes,
                ephemeral=ephemeral,
                dereference=dereference,
                timeout=to_s,
                token_provider=self._drive_token_provider,
                ssh_builder=self._ssh_builder,
                abort_cb=lambda: self._stop_ev.is_set() or self._is_job_cancelled(),
                _spec_override=self.spec,
                _policy_override=self._policy,
            )
        except ColabPolicyError as exc:
            self._emit_error_response(
                rid, op="cache_put", session=None, code_sha256=None, returncode=2,
                error=sanitize_diagnostic(exc, limit=260), error_kind="policy",
                duration_s=time.monotonic() - t0, claimed_path=item.claimed_path,
            )
            return
        except (ColabError, OSError, TimeoutError) as exc:
            self._emit_error_response(
                rid, op="cache_put", session=None, code_sha256=None, returncode=1,
                error=sanitize_diagnostic(exc, limit=260), error_kind="runtime",
                duration_s=time.monotonic() - t0, claimed_path=item.claimed_path,
            )
            return

        dur = round(time.monotonic() - t0, 3)
        resp = {
            "version": RELAY_PROTOCOL_VERSION,
            "req_id": rid,
            "job_id": self.job_id,
            "ok": True,
            "returncode": 0,
            "result": res,
            "duration_s": dur,
            "finished_at": round(time.time(), 3),
        }
        with contextlib.suppress(OSError):
            write_json_excl_atomic(self.relay_dir / f"resp-{rid}.json", resp, prefix=".resp_")
        self._append_audit({
            "ts": round(time.time(), 3),
            "req_id": rid,
            "job_id": self.job_id,
            "op": "cache_put",
            "session": None,
            "code_sha256": res.get("key"),
            "returncode": 0,
            "duration_s": dur,
            "stdout_bytes": int(res.get("tar_bytes") or 0),
            "stderr_bytes": 0,
            "truncated": False,
            "timed_out": False,
            "outcome_unknown": False,
            "error": None,
        })
        with contextlib.suppress(OSError):
            item.claimed_path.unlink()
        with contextlib.suppress(OSError):
            started_p.unlink()

    def _handle_cache_meta_op(
        self,
        item: _QueuedRequest,
        op: str,
        obj: dict[str, Any],
        *,
        epoch_req: str,
        not_after: float,
        t0: float,
    ) -> None:
        from .colab import CallerContext, ColabError, ColabPolicyError, sanitize_diagnostic
        from .colab_drive import cache_list, cache_rm, cache_verify

        rid = item.req_id
        gate = self._check_pre_exec_gates(rid, None, epoch_req=epoch_req, not_after=not_after)
        if gate is not None:
            rc_g, err_g, kind_g = gate
            self._emit_error_response(
                rid, op=op, session=None, code_sha256=None, returncode=rc_g,
                error=err_g, error_kind=kind_g, duration_s=time.monotonic() - t0, claimed_path=item.claimed_path,
            )
            return

        if op == "cache_rm" and (
            self.spec.get("read_only") is True
            or str(self.spec.get("mode") or "").strip().lower() in ("read_only", "readonly", "ro")
        ):
            self._emit_error_response(
                rid, op=op, session=None, code_sha256=None, returncode=2,
                error="cache rm is refused in read_only job mode.", error_kind="policy",
                duration_s=time.monotonic() - t0, claimed_path=item.claimed_path,
            )
            return

        started_p = self.relay_dir / f"started-{rid}"
        with contextlib.suppress(OSError):
            write_json_excl_atomic(started_p, {"req_id": rid, "started_at": round(time.time(), 3)}, prefix=".st_")
        self._set_phase("running", rid)
        runner_ctx = CallerContext(is_worker=False, job_id=self.job_id, job_dir=self.job_dir, state_dir=self.config.state_dir)
        try:
            if op == "cache_list":
                res = cache_list(
                    self.config,
                    runner_ctx,
                    sync=bool(obj.get("sync", False)),
                    include_ephemeral=bool(obj.get("include_ephemeral", False)),
                    token_provider=self._drive_token_provider,
                    _spec_override=self.spec,
                    _policy_override=self._policy,
                )
            elif op == "cache_rm":
                tgt = obj.get("target")
                if not isinstance(tgt, str) or not tgt.strip() or len(tgt) > 160:
                    raise ColabPolicyError("cache_rm requires a non-empty target string.")
                res = cache_rm(
                    self.config,
                    runner_ctx,
                    target=tgt.strip(),
                    token_provider=self._drive_token_provider,
                    _enforce_owner_job_id=self.job_id,
                    _spec_override=self.spec,
                    _policy_override=self._policy,
                )
            else:
                tgt = obj.get("target")
                if not isinstance(tgt, str) or not tgt.strip() or len(tgt) > 160:
                    raise ColabPolicyError("cache_verify requires a non-empty target string.")
                res = cache_verify(
                    self.config,
                    runner_ctx,
                    target=tgt.strip(),
                    token_provider=self._drive_token_provider,
                    _spec_override=self.spec,
                    _policy_override=self._policy,
                )
        except ColabPolicyError as exc:
            self._emit_error_response(
                rid, op=op, session=None, code_sha256=None, returncode=2,
                error=sanitize_diagnostic(exc, limit=260), error_kind="policy",
                duration_s=time.monotonic() - t0, claimed_path=item.claimed_path,
            )
            return
        except (ColabError, OSError, TimeoutError) as exc:
            self._emit_error_response(
                rid, op=op, session=None, code_sha256=None, returncode=1,
                error=sanitize_diagnostic(exc, limit=260), error_kind="runtime",
                duration_s=time.monotonic() - t0, claimed_path=item.claimed_path,
            )
            return

        dur = round(time.monotonic() - t0, 3)
        ok_val = bool(res.get("ok", True))
        resp = {
            "version": RELAY_PROTOCOL_VERSION,
            "req_id": rid,
            "job_id": self.job_id,
            "ok": ok_val,
            "returncode": 0 if ok_val else 1,
            "result": res,
            "duration_s": dur,
            "finished_at": round(time.time(), 3),
        }
        with contextlib.suppress(OSError):
            write_json_excl_atomic(self.relay_dir / f"resp-{rid}.json", resp, prefix=".resp_")
        self._append_audit({
            "ts": round(time.time(), 3),
            "req_id": rid,
            "job_id": self.job_id,
            "op": op,
            "session": None,
            "code_sha256": res.get("key") if isinstance(res.get("key"), str) else None,
            "returncode": 0 if ok_val else 1,
            "duration_s": dur,
            "stdout_bytes": 0,
            "stderr_bytes": 0,
            "truncated": False,
            "timed_out": False,
            "outcome_unknown": False,
            "error": None if ok_val else "verify_mismatch",
        })
        with contextlib.suppress(OSError):
            item.claimed_path.unlink()
        with contextlib.suppress(OSError):
            started_p.unlink()

    def _handle_drive_fetch(
        self, item: _QueuedRequest, obj: dict[str, Any], *, epoch_req: str, not_after: float, t0: float
    ) -> None:
        from .colab import CallerContext, ColabError, ColabPolicyError, sanitize_diagnostic
        from .colab_rclone import drive_fetch_to_runtime

        rid = item.req_id
        sess = obj.get("session")
        drive_path = obj.get("drive_path")
        dst = obj.get("dst")
        raw_map = obj.get("tar_map")
        raw_to = obj.get("timeout", 1800.0)
        if not isinstance(sess, str) or not isinstance(drive_path, str) or not isinstance(dst, str):
            self._emit_error_response(
                rid, op="drive_fetch", session=None, code_sha256=None, returncode=2,
                error="Relay drive_fetch requires string `session`, `drive_path`, and `dst`.", error_kind="policy",
                duration_s=time.monotonic() - t0, claimed_path=item.claimed_path,
            )
            return
        if raw_map is not None and (not isinstance(raw_map, list) or not all(isinstance(x, str) for x in raw_map) or len(raw_map) > 128):
            self._emit_error_response(
                rid, op="drive_fetch", session=sess, code_sha256=None, returncode=2,
                error="Invalid tar_map list in relay drive_fetch.", error_kind="policy",
                duration_s=time.monotonic() - t0, claimed_path=item.claimed_path,
            )
            return
        to_s = float(raw_to) if isinstance(raw_to, (int, float)) and not isinstance(raw_to, bool) else 1800.0
        to_s = max(15.0, min(MAX_RELAY_ASYNC_TIMEOUT_S, to_s if math.isfinite(to_s) else 1800.0))

        gate = self._check_pre_exec_gates(rid, sess, epoch_req=epoch_req, not_after=not_after)
        if gate is not None:
            rc_g, err_g, kind_g = gate
            self._emit_error_response(
                rid, op="drive_fetch", session=sess, code_sha256=None, returncode=rc_g,
                error=err_g, error_kind=kind_g, duration_s=time.monotonic() - t0, claimed_path=item.claimed_path,
            )
            return

        started_p = self.relay_dir / f"started-{rid}"
        with contextlib.suppress(OSError):
            write_json_excl_atomic(started_p, {"req_id": rid, "started_at": round(time.time(), 3)}, prefix=".st_")
        self._set_phase("running", rid)
        with contextlib.suppress(OSError):
            self._write_heartbeat(stopped=False)

        # Runner executes with frozen `self._policy` & `self.spec` (never trusting remote/rclone fields in request!).
        runner_ctx = CallerContext(is_worker=False, job_id=self.job_id, job_dir=self.job_dir, state_dir=self.config.state_dir)
        req_overwrite = bool(obj.get("overwrite", False))
        rem_to = max(15.0, to_s - (time.monotonic() - t0))
        try:
            res = drive_fetch_to_runtime(
                self.config,
                runner_ctx,
                session=sess,
                drive_path=drive_path,
                dst=dst,
                tar_map=list(raw_map or ()),
                overwrite=req_overwrite,
                timeout=rem_to,
                client_factory=self._client_factory,
                abort_cb=lambda: (
                    self._stop_ev.is_set() or self._is_job_cancelled() or not self._runtime_still_active_unlocked(sess)
                ),
                _spec_override=self.spec,
                _policy_override=self._policy,
            )
        except ColabPolicyError as exc:
            self._emit_error_response(
                rid, op="drive_fetch", session=sess, code_sha256=None, returncode=2,
                error=sanitize_diagnostic(exc, limit=260), error_kind="policy",
                duration_s=time.monotonic() - t0, claimed_path=item.claimed_path,
            )
            return
        except (ColabError, OSError, TimeoutError) as exc:
            self._emit_error_response(
                rid, op="drive_fetch", session=sess, code_sha256=None, returncode=1,
                error=sanitize_diagnostic(exc, limit=260), error_kind="runtime",
                duration_s=time.monotonic() - t0, claimed_path=item.claimed_path,
            )
            return

        dur = round(time.monotonic() - t0, 3)
        resp = {
            "version": RELAY_PROTOCOL_VERSION,
            "req_id": rid,
            "job_id": self.job_id,
            "ok": True,
            "returncode": 0,
            "result": res,
            "duration_s": dur,
            "finished_at": round(time.time(), 3),
        }
        with contextlib.suppress(OSError):
            write_json_excl_atomic(self.relay_dir / f"resp-{rid}.json", resp, prefix=".resp_")
        self._append_audit({
            "ts": round(time.time(), 3),
            "req_id": rid,
            "job_id": self.job_id,
            "op": "drive_fetch",
            "session": sess,
            "code_sha256": None,
            "returncode": 0,
            "duration_s": dur,
            "stdout_bytes": int(res.get("total_bytes") or 0),
            "stderr_bytes": 0,
            "truncated": False,
            "timed_out": False,
            "outcome_unknown": False,
            "error": None,
        })
        with contextlib.suppress(OSError):
            item.claimed_path.unlink()
        with contextlib.suppress(OSError):
            started_p.unlink()

    def _handle_drive_save(
        self, item: _QueuedRequest, obj: dict[str, Any], *, epoch_req: str, not_after: float, t0: float
    ) -> None:
        from .colab import CallerContext, ColabError, ColabPolicyError, sanitize_diagnostic
        from .colab_rclone import _require_data_drive_remote, drive_save_from_runtime, normalize_drive_path

        rid = item.req_id
        extra_keys = set(obj.keys()) - _DRIVE_SAVE_ALLOWED_KEYS
        if extra_keys:
            self._emit_error_response(
                rid, op="drive_save", session=None, code_sha256=None, returncode=2,
                error="Unexpected field(s) in relay drive_save request.", error_kind="policy",
                duration_s=time.monotonic() - t0, claimed_path=item.claimed_path,
            )
            return
        sess = obj.get("session")
        src = obj.get("src")
        drive_path = obj.get("drive_path")
        raw_allow_ds = obj.get("allow_datasets", False)
        raw_overwrite = obj.get("overwrite", False)
        raw_to = obj.get("timeout", 1800.0)
        if not isinstance(sess, str) or not isinstance(src, str) or not isinstance(drive_path, str):
            self._emit_error_response(
                rid, op="drive_save", session=None, code_sha256=None, returncode=2,
                error="Relay drive_save requires string `session`, `src`, and `drive_path`.", error_kind="policy",
                duration_s=time.monotonic() - t0, claimed_path=item.claimed_path,
            )
            return
        if not isinstance(raw_allow_ds, bool) or not isinstance(raw_overwrite, bool):
            self._emit_error_response(
                rid, op="drive_save", session=sess, code_sha256=None, returncode=2,
                error="Relay drive_save `allow_datasets` and `overwrite` must be booleans.", error_kind="policy",
                duration_s=time.monotonic() - t0, claimed_path=item.claimed_path,
            )
            return
        if self.spec.get("read_only") is True or str(self.spec.get("mode") or "").strip().lower() in ("read_only", "readonly", "ro"):
            self._emit_error_response(
                rid, op="drive_save", session=sess, code_sha256=None, returncode=2,
                error="`colab save` is refused in read_only job mode.", error_kind="policy",
                duration_s=time.monotonic() - t0, claimed_path=item.claimed_path,
            )
            return
        req_policy = self._effective_drive_policy()
        if raw_allow_ds and str(getattr(req_policy, "drive_worker_write", "results") or "results").strip().lower() != "full":
            self._emit_error_response(
                rid, op="drive_save", session=sess, code_sha256=None, returncode=2,
                error="Refused: worker `colab save` is restricted to `ztc-results/<job_id>/...` (`ZTC_WF_DRIVE_WORKER_WRITE=results`); `--allow-datasets` is not permitted.",
                error_kind="policy", duration_s=time.monotonic() - t0, claimed_path=item.claimed_path,
            )
            return
        to_s = float(raw_to) if isinstance(raw_to, (int, float)) and not isinstance(raw_to, bool) else 1800.0
        to_s = max(15.0, min(MAX_RELAY_ASYNC_TIMEOUT_S, to_s if math.isfinite(to_s) else 1800.0))

        gate = self._check_pre_exec_gates(rid, sess, epoch_req=epoch_req, not_after=not_after)
        if gate is not None:
            rc_g, err_g, kind_g = gate
            self._emit_error_response(
                rid, op="drive_save", session=sess, code_sha256=None, returncode=rc_g,
                error=err_g, error_kind=kind_g, duration_s=time.monotonic() - t0, claimed_path=item.claimed_path,
            )
            return

        try:
            lock_remote = _require_data_drive_remote(self.config, req_policy)
            lock_rel = normalize_drive_path(
                drive_path, remote=lock_remote, allow_root=False, reject_stray_colon=True, label="--drive"
            )
        except ColabPolicyError as exc:
            self._emit_error_response(
                rid, op="drive_save", session=sess, code_sha256=None, returncode=2,
                error=sanitize_diagnostic(exc, limit=260), error_kind="policy",
                duration_s=time.monotonic() - t0, claimed_path=item.claimed_path,
            )
            return

        with self._drive_target_lock(lock_remote, lock_rel) as got_target:
            if not got_target:
                self._emit_error_response(
                    rid, op="drive_save", session=sess, code_sha256=None, returncode=2,
                    error=f"Refused: another Drive write to '{lock_remote}:{lock_rel}' is already in progress in this job.",
                    error_kind="policy", duration_s=time.monotonic() - t0, claimed_path=item.claimed_path,
                )
                return

            started_p = self.relay_dir / f"started-{rid}"
            with contextlib.suppress(OSError):
                write_json_excl_atomic(started_p, {"req_id": rid, "started_at": round(time.time(), 3)}, prefix=".st_")
            self._set_phase("running", rid)
            with contextlib.suppress(OSError):
                self._write_heartbeat(stopped=False)

            runner_ctx = CallerContext(is_worker=False, job_id=self.job_id, job_dir=self.job_dir, state_dir=self.config.state_dir)
            rem_to = max(15.0, to_s - (time.monotonic() - t0))
            try:
                res = drive_save_from_runtime(
                    self.config,
                    runner_ctx,
                    session=sess,
                    src=src,
                    drive_path=drive_path,
                    allow_datasets=bool(raw_allow_ds),
                    overwrite=bool(raw_overwrite),
                    timeout=rem_to,
                    client_factory=self._client_factory,
                    abort_cb=lambda: (
                        self._stop_ev.is_set()
                        or self._is_job_cancelled()
                        or (self.relay_dir / f"cancel-{rid}").exists()
                        or not self._runtime_still_active_unlocked(sess)
                    ),
                    _enforce_worker_job_id=self.job_id,
                    _spec_override=self.spec,
                    _policy_override=req_policy,
                )
            except ColabPolicyError as exc:
                self._emit_error_response(
                    rid, op="drive_save", session=sess, code_sha256=None, returncode=2,
                    error=sanitize_diagnostic(exc, limit=260), error_kind="policy",
                    duration_s=time.monotonic() - t0, claimed_path=item.claimed_path,
                )
                return
            except (ColabError, OSError, TimeoutError) as exc:
                self._emit_error_response(
                    rid, op="drive_save", session=sess, code_sha256=None, returncode=1,
                    error=sanitize_diagnostic(exc, limit=260), error_kind="runtime",
                    duration_s=time.monotonic() - t0, claimed_path=item.claimed_path,
                )
                return
            finally:
                with self._state_lock:
                    if self._active_req_id == rid:
                        self._phase = "idle"
                        self._active_req_id = None

            dur = round(time.monotonic() - t0, 3)
            resp = {
                "version": RELAY_PROTOCOL_VERSION,
                "req_id": rid,
                "job_id": self.job_id,
                "ok": True,
                "returncode": 0,
                "result": res,
                "duration_s": dur,
                "finished_at": round(time.time(), 3),
            }
            with contextlib.suppress(OSError):
                write_json_excl_atomic(self.relay_dir / f"resp-{rid}.json", resp, prefix=".resp_")
            self._append_audit({
                "ts": round(time.time(), 3),
                "req_id": rid,
                "job_id": self.job_id,
                "op": "drive_save",
                "session": sess,
                "code_sha256": None,
                "returncode": 0,
                "duration_s": dur,
                "stdout_bytes": int(res.get("bytes") or 0),
                "stderr_bytes": 0,
                "truncated": False,
                "timed_out": False,
                "outcome_unknown": False,
                "error": None,
            })
            with contextlib.suppress(OSError):
                item.claimed_path.unlink()
            with contextlib.suppress(OSError):
                started_p.unlink()

    def _handle_drive_pull(
        self, item: _QueuedRequest, obj: dict[str, Any], *, epoch_req: str, not_after: float, t0: float
    ) -> None:
        from .colab import CallerContext, ColabError, ColabPolicyError, sanitize_diagnostic
        from .colab_rclone import drive_pull_to_server

        rid = item.req_id
        drive_path = obj.get("drive_path")
        host = obj.get("host")
        dst = obj.get("dst")
        overwrite = bool(obj.get("overwrite", False))
        raw_to = obj.get("timeout", 1800.0)
        if not isinstance(drive_path, str) or not isinstance(host, str) or not isinstance(dst, str):
            self._emit_error_response(
                rid, op="drive_pull", session=None, code_sha256=None, returncode=2,
                error="Relay drive_pull requires string `drive_path`, `host`, and `dst`.", error_kind="policy",
                duration_s=time.monotonic() - t0, claimed_path=item.claimed_path,
            )
            return
        if self.spec.get("read_only") is True or str(self.spec.get("mode") or "").strip().lower() in ("read_only", "readonly", "ro"):
            self._emit_error_response(
                rid, op="drive_pull", session=None, code_sha256=None, returncode=2,
                error="`colab drive-pull` is refused in read_only job mode.", error_kind="policy",
                duration_s=time.monotonic() - t0, claimed_path=item.claimed_path,
            )
            return
        spec_hosts = self.spec.get("ssh_hosts")
        if not isinstance(spec_hosts, list) or not spec_hosts or host not in spec_hosts:
            self._emit_error_response(
                rid, op="drive_pull", session=None, code_sha256=None, returncode=2,
                error="SSH host is not in this job's allowed ssh_hosts.", error_kind="policy",
                duration_s=time.monotonic() - t0, claimed_path=item.claimed_path,
            )
            return
        to_s = float(raw_to) if isinstance(raw_to, (int, float)) and not isinstance(raw_to, bool) else 1800.0
        to_s = max(15.0, min(MAX_RELAY_ASYNC_TIMEOUT_S, to_s if math.isfinite(to_s) else 1800.0))

        gate = self._check_pre_exec_gates(rid, None, epoch_req=epoch_req, not_after=not_after)
        if gate is not None:
            rc_g, err_g, kind_g = gate
            self._emit_error_response(
                rid, op="drive_pull", session=None, code_sha256=None, returncode=rc_g,
                error=err_g, error_kind=kind_g, duration_s=time.monotonic() - t0, claimed_path=item.claimed_path,
            )
            return

        started_p = self.relay_dir / f"started-{rid}"
        with contextlib.suppress(OSError):
            write_json_excl_atomic(started_p, {"req_id": rid, "started_at": round(time.time(), 3)}, prefix=".st_")
        self._set_phase("running", rid)
        with contextlib.suppress(OSError):
            self._write_heartbeat(stopped=False)

        # Runner executes with job_id=self.job_id so `_check_pull_write_scope` is strictly enforced!
        runner_ctx = CallerContext(is_worker=False, job_id=self.job_id, job_dir=self.job_dir, state_dir=self.config.state_dir)
        rem_to = max(15.0, to_s - (time.monotonic() - t0))
        try:
            res = drive_pull_to_server(
                self.config,
                runner_ctx,
                drive_path=drive_path,
                host=host,
                dst=dst,
                overwrite=overwrite,
                timeout=rem_to,
                ssh_builder=self._ssh_builder,
                abort_cb=lambda: self._stop_ev.is_set() or self._is_job_cancelled(),
                _spec_override=self.spec,
                _policy_override=self._policy,
            )
        except ColabPolicyError as exc:
            self._emit_error_response(
                rid, op="drive_pull", session=None, code_sha256=None, returncode=2,
                error=sanitize_diagnostic(exc, limit=260), error_kind="policy",
                duration_s=time.monotonic() - t0, claimed_path=item.claimed_path,
            )
            return
        except (ColabError, OSError, TimeoutError) as exc:
            self._emit_error_response(
                rid, op="drive_pull", session=None, code_sha256=None, returncode=1,
                error=sanitize_diagnostic(exc, limit=260), error_kind="runtime",
                duration_s=time.monotonic() - t0, claimed_path=item.claimed_path,
            )
            return

        dur = round(time.monotonic() - t0, 3)
        resp = {
            "version": RELAY_PROTOCOL_VERSION,
            "req_id": rid,
            "job_id": self.job_id,
            "ok": True,
            "returncode": 0,
            "result": res,
            "duration_s": dur,
            "finished_at": round(time.time(), 3),
        }
        with contextlib.suppress(OSError):
            write_json_excl_atomic(self.relay_dir / f"resp-{rid}.json", resp, prefix=".resp_")
        self._append_audit({
            "ts": round(time.time(), 3),
            "req_id": rid,
            "job_id": self.job_id,
            "op": "drive_pull",
            "session": None,
            "code_sha256": None,
            "returncode": 0,
            "duration_s": dur,
            "stdout_bytes": int(res.get("bytes") or 0),
            "stderr_bytes": 0,
            "truncated": False,
            "timed_out": False,
            "outcome_unknown": False,
            "error": None,
        })
        with contextlib.suppress(OSError):
            item.claimed_path.unlink()
        with contextlib.suppress(OSError):
            started_p.unlink()

    def _handle_drive_push(
        self, item: _QueuedRequest, obj: dict[str, Any], *, epoch_req: str, not_after: float, t0: float
    ) -> None:
        from .colab import CallerContext, ColabError, ColabPolicyError, sanitize_diagnostic
        from .colab_rclone import (
            _redact_host_user,
            _require_data_drive_remote,
            _validate_drive_push_timeout,
            drive_push_from_server,
            normalize_drive_path,
        )

        rid = item.req_id
        extra_keys = set(obj.keys()) - _DRIVE_PUSH_ALLOWED_KEYS
        if extra_keys:
            self._emit_error_response(
                rid, op="drive_push", session=None, code_sha256=None, returncode=2,
                error="Unexpected field(s) in relay drive_push request.", error_kind="policy",
                duration_s=time.monotonic() - t0, claimed_path=item.claimed_path,
            )
            return

        host = obj.get("host")
        drive_path = obj.get("drive_path")
        src = obj.get("src")
        base = obj.get("base")
        names = obj.get("names")
        overwrite = obj.get("overwrite", False)
        dereference = obj.get("dereference", True)
        raw_to = obj.get("timeout", 0.0)

        if not isinstance(host, str) or not host.strip() or not isinstance(drive_path, str) or not drive_path.strip():
            self._emit_error_response(
                rid, op="drive_push", session=None, code_sha256=None, returncode=2,
                error="Relay drive_push requires non-empty string `host` and `drive_path`.", error_kind="policy",
                duration_s=time.monotonic() - t0, claimed_path=item.claimed_path,
            )
            return
        if src is not None and not isinstance(src, str):
            self._emit_error_response(
                rid, op="drive_push", session=None, code_sha256=None, returncode=2,
                error="Relay drive_push `src` must be a string.", error_kind="policy",
                duration_s=time.monotonic() - t0, claimed_path=item.claimed_path,
            )
            return
        if base is not None and not isinstance(base, str):
            self._emit_error_response(
                rid, op="drive_push", session=None, code_sha256=None, returncode=2,
                error="Relay drive_push `base` must be a string.", error_kind="policy",
                duration_s=time.monotonic() - t0, claimed_path=item.claimed_path,
            )
            return
        if names is not None and (not isinstance(names, list) or len(names) > 4096 or not all(isinstance(x, str) for x in names)):
            self._emit_error_response(
                rid, op="drive_push", session=None, code_sha256=None, returncode=2,
                error="Relay drive_push `names` must be a list of strings.", error_kind="policy",
                duration_s=time.monotonic() - t0, claimed_path=item.claimed_path,
            )
            return
        if not isinstance(overwrite, bool) or not isinstance(dereference, bool):
            self._emit_error_response(
                rid, op="drive_push", session=None, code_sha256=None, returncode=2,
                error="Relay drive_push `overwrite` and `dereference` must be booleans.", error_kind="policy",
                duration_s=time.monotonic() - t0, claimed_path=item.claimed_path,
            )
            return
        try:
            to_s = _validate_drive_push_timeout(raw_to)
        except ColabPolicyError as exc:
            self._emit_error_response(
                rid, op="drive_push", session=None, code_sha256=None, returncode=2,
                error=sanitize_diagnostic(exc, limit=260), error_kind="policy",
                duration_s=time.monotonic() - t0, claimed_path=item.claimed_path,
            )
            return

        if self.spec.get("read_only") is True or str(self.spec.get("mode") or "").strip().lower() in ("read_only", "readonly", "ro"):
            self._emit_error_response(
                rid, op="drive_push", session=None, code_sha256=None, returncode=2,
                error="`colab drive-push` is refused in read_only job mode.", error_kind="policy",
                duration_s=time.monotonic() - t0, claimed_path=item.claimed_path,
            )
            return
        spec_hosts = self.spec.get("ssh_hosts")
        if not isinstance(spec_hosts, list) or not spec_hosts or host not in spec_hosts:
            self._emit_error_response(
                rid, op="drive_push", session=None, code_sha256=None, returncode=2,
                error="SSH host is not in this job's allowed ssh_hosts.", error_kind="policy",
                duration_s=time.monotonic() - t0, claimed_path=item.claimed_path,
            )
            return

        gate = self._check_pre_exec_gates(rid, None, epoch_req=epoch_req, not_after=not_after)
        if gate is not None:
            rc_g, err_g, kind_g = gate
            self._emit_error_response(
                rid, op="drive_push", session=None, code_sha256=None, returncode=rc_g,
                error=err_g, error_kind=kind_g, duration_s=time.monotonic() - t0, claimed_path=item.claimed_path,
            )
            return

        req_policy = self._effective_drive_policy()
        try:
            lock_remote = _require_data_drive_remote(self.config, req_policy)
            lock_rel = normalize_drive_path(
                drive_path, remote=lock_remote, allow_root=False, reject_trailing_slash=True, reject_stray_colon=True, label="--drive"
            )
        except ColabPolicyError as exc:
            self._emit_error_response(
                rid, op="drive_push", session=None, code_sha256=None, returncode=2,
                error=sanitize_diagnostic(exc, limit=260), error_kind="policy",
                duration_s=time.monotonic() - t0, claimed_path=item.claimed_path,
            )
            return

        with self._drive_target_lock(lock_remote, lock_rel) as got_target:
            if not got_target:
                self._emit_error_response(
                    rid, op="drive_push", session=None, code_sha256=None, returncode=2,
                    error=f"Refused: another Drive write to '{lock_remote}:{lock_rel}' is already in progress in this job.",
                    error_kind="policy", duration_s=time.monotonic() - t0, claimed_path=item.claimed_path,
                )
                return

            started_p = self.relay_dir / f"started-{rid}"
            with contextlib.suppress(OSError):
                write_json_excl_atomic(started_p, {"req_id": rid, "started_at": round(time.time(), 3)}, prefix=".st_")
            with self._state_lock:
                self._phase = "running"
                self._active_req_id = rid
                self._bytes_streamed = 0
            with contextlib.suppress(OSError):
                self._write_heartbeat(stopped=False)

            def _on_progress(n_bytes: int, _elapsed_s: float, _rate_bps: float) -> None:
                with self._state_lock:
                    self._bytes_streamed = int(n_bytes)
                with contextlib.suppress(OSError):
                    self._write_heartbeat(stopped=False)

            runner_ctx = CallerContext(is_worker=False, job_id=self.job_id, job_dir=self.job_dir, state_dir=self.config.state_dir)
            eff_to = 0.0 if to_s == 0.0 else max(1.0, to_s - (time.monotonic() - t0))
            try:
                res = drive_push_from_server(
                    self.config,
                    runner_ctx,
                    host=host,
                    drive_path=drive_path,
                    src=src,
                    base=base,
                    names=list(names) if names is not None else None,
                    overwrite=overwrite,
                    dereference=dereference,
                    timeout=eff_to,
                    progress_cb=_on_progress,
                    ssh_builder=self._ssh_builder,
                    abort_cb=lambda: (
                        self._stop_ev.is_set()
                        or self._is_job_cancelled()
                        or (self.relay_dir / f"cancel-{rid}").exists()
                    ),
                    _enforce_worker_job_id=self.job_id,
                    _spec_override=self.spec,
                    _policy_override=req_policy,
                )
            except ColabPolicyError as exc:
                self._emit_error_response(
                    rid, op="drive_push", session=None, code_sha256=None, returncode=2,
                    error=sanitize_diagnostic(exc, limit=260), error_kind="policy",
                    duration_s=time.monotonic() - t0, claimed_path=item.claimed_path,
                )
                return
            except (ColabError, OSError, TimeoutError) as exc:
                self._emit_error_response(
                    rid, op="drive_push", session=None, code_sha256=None, returncode=1,
                    error=sanitize_diagnostic(exc, limit=260), error_kind="runtime",
                    duration_s=time.monotonic() - t0, claimed_path=item.claimed_path,
                )
                return
            finally:
                with self._state_lock:
                    self._bytes_streamed = None
                    if self._active_req_id == rid:
                        self._phase = "idle"
                        self._active_req_id = None

            dur = round(time.monotonic() - t0, 3)
            resp = {
                "version": RELAY_PROTOCOL_VERSION,
                "req_id": rid,
                "job_id": self.job_id,
                "ok": True,
                "returncode": 0,
                "result": res,
                "duration_s": dur,
                "finished_at": round(time.time(), 3),
            }
            with contextlib.suppress(OSError):
                write_json_excl_atomic(self.relay_dir / f"resp-{rid}.json", resp, prefix=".resp_")
            self._append_audit({
                "ts": round(time.time(), 3),
                "req_id": rid,
                "job_id": self.job_id,
                "op": "drive_push",
                "session": None,
                "host": _redact_host_user(host),
                "drive_path": res.get("drive_path"),
                "md5": res.get("md5"),
                "code_sha256": None,
                "returncode": 0,
                "duration_s": dur,
                "stdout_bytes": int(res.get("bytes") or 0),
                "stderr_bytes": 0,
                "truncated": False,
                "timed_out": False,
                "outcome_unknown": False,
                "error": None,
            })
            with contextlib.suppress(OSError):
                item.claimed_path.unlink()
            with contextlib.suppress(OSError):
                started_p.unlink()
