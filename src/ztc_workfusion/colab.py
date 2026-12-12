"""Google Colab supplementary GPU backend (v1.1.0+).

Wraps the official `google-colab-cli` (`colab`), adding:
  - Strict CLI resolution (excludes CWD on Windows, rejects `.bat`/`.cmd` shims, optional
    in-process no-history / no-debug-log shim when using `google-colab-cli`'s own Python).
  - Secret redaction (OAuth tokens, runtime proxy tokens, quota project, auth headers).
  - Ownership + dual registry: `<state_dir>/colab/runtimes.json` (global, locked) and
    `<job_dir>/colab_runtimes.json` (per-job mirror), naming every runtime `wf-<job_short>-<n>`.
  - Two-phase create serialized by `colab_create.lock`, with compare-and-swap reservation,
    per-job tombstone (`closed_jobs`), and `[?]` endpoint snapshot/diff adoption so a killed or
    timed-out `colab new` never silently leaks a billable VM.
  - Confirmed stops (endpoint-aware; marks `stopped` only after `list_sessions` confirms absence,
    else `stop_pending` for automatic retry).
  - Conservative budget accounting: per-job `colab_budget_cu` (default 20 CU), global UTC daily
    cap `ZTC_WF_COLAB_DAILY_CU` (default 100 CU, cross-midnight split + balance-drop floor),
    max concurrent `wf-` runtimes `ZTC_WF_COLAB_MAX_RUNTIMES` (default 2), allowed accelerators
    `ZTC_WF_COLAB_ALLOWED` (default `T4,L4,G4,A100,H100`), min-window admission, soft 80% warning.
  - Zero-token reaper & orphan reconciliation (job end, crash, cancel, abandoned park timeout,
    budget exceeded, idle timeout on RUNNING jobs with in-flight lease + kernel/GPU/proc checks).
    NEVER touches non-`wf-` runtimes opened by the user by hand.
  - Zero-PC-disk streaming data path `push` (server -> PC RAM -> Colab) and `pull`
    (Colab -> PC RAM -> server, staged + member-validated + canonicalized `write_scope` check),
    verified with both tar-stream and per-file sorted SHA-256 manifests.
  - Cross-process locked `<state_dir>/colab_status.json` poller (MCP lifespan + runner watchdog).

Lock ordering (strict DAG — never acquire a lower-numbered lock while holding a higher one):
  1. `colab_status.lock`
  2. `colab_create.lock`
  3. `runner.lock`
  4. `colab_runtimes.lock`
Subprocesses (`colab ...`, `ssh ...`) are NEVER executed while holding `colab_runtimes.lock`.

Threat model note:
  Policy freezing, worker env scrubbing, and process-ancestry binding guard against accidents
  and prompt injection. A hostile worker running under the same OS user account could still
  invoke OS tools directly; use OS sandboxing if stronger isolation is needed.
  Streaming `push`/`pull` writes zero file artifacts to the PC's disk; OS virtual memory
  paging (`pagefile.sys`/`hiberfil.sys`) is inherent to RAM buffers on non-mlocked hosts.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import dataclasses
import hashlib
import json
import logging
import math
import os
import posixpath
import random
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Optional

from . import claude_origin
from .config import (
    DEFAULT_COLAB_ALLOWED,
    DEFAULT_COLAB_BUDGET_CU,
    DEFAULT_COLAB_DAILY_CU,
    DEFAULT_COLAB_IDLE_MIN,
    DEFAULT_COLAB_MAX_RUNTIMES,
    DEFAULT_COLAB_POLL_SEC,
    DEFAULT_COLAB_RESUME_GRACE_MIN,
    DEFAULT_DATA_DRIVE_REMOTE,
    DEFAULT_DRIVE_CACHE_GB,
    DEFAULT_DRIVE_WORKER_WRITE,
    DEFAULT_PUSH_MAX_GB,
    DEFAULT_PUSH_STALL_SECONDS,
    KNOWN_COLAB_ACCELERATORS,
    KNOWN_COLAB_GPU_ACCELERATORS,
    KNOWN_COLAB_TPU_ACCELERATORS,
    VALID_DRIVE_WORKER_WRITE,
    WorkfusionConfig,
    load_local_env,
    normalize_colab_allowed,
    normalize_data_drive_remote,
    normalize_drive_deny_globs,
    resolve_default_colab_cli,
    resolve_default_rclone,
    validate_colab_budget_cu,
)
from .fsutil import FileLock, atomic_write_json, read_json
from .gpu_status import parse_iso_epoch, utc_iso_now
from .jobstore import (
    JOB_ID_RE,
    RUNNER_START_GRACE_S,
    JobFiles,
    JobStore,
    job_effectively_parked,
    read_status,
    runner_alive,
)
from .models import JobStatus, is_terminal_value
from .process_utils import KillOnCloseJob, kill_process_tree, pid_alive, process_identity
from .scope import parse_scope_entry, path_in_scope

logger = logging.getLogger("ztc-workfusion.colab")

_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

WF_SESSION_PREFIX = "wf-"
WF_SESSION_RE = re.compile(r"^wf-[a-z0-9][a-z0-9-]{0,47}$")
ENDPOINT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
POSIX_ABS_PATH_RE = re.compile(r"^/[A-Za-z0-9_./:@+,=-]{1,511}$")
POSIX_REMOTE_PATH_RE = re.compile(r"^(?:/|~/)[A-Za-z0-9_./:@+,=-]{1,511}$")
ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,127}$")
_CTRL_STRICT_RE = re.compile(r"[\x00-\x1f\x7f]")
_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)")

# Upper-bound fallback estimate rates (CU/hr) used only when `colab usage` reports 0 or
# cannot isolate a single runtime's marginal burn rate. T4 (1.32 CU/h) is measured; others
# are conservative estimates and should be calibrated from `colab usage` when possible.
DEFAULT_RATES_CU_H: dict[str, float] = {
    "CPU": 0.20,
    "T4": 1.32,
    "L4": 5.00,
    "G4": 5.00,
    "A100": 13.00,
    "H100": 25.00,
    "V5E1": 3.50,
    "V6E1": 7.00,
}
MAX_KNOWN_ACCEL_RATE_CU_H: float = max(DEFAULT_RATES_CU_H.values())
FORFEITURE_SLACK_CU: float = 1.0
MAX_BALANCE_EVENTS: int = 200

# Minimum remaining budget window (minutes of estimated burn) required to admit a new runtime.
MIN_ADMISSION_MINUTES: float = 5.0
MIN_BALANCE_FLOOR_CU: float = 0.05
SOFT_BUDGET_WARN_RATIO: float = 0.80
STALE_CREATING_SECONDS: float = 600.0
UNMAPPED_ADOPT_MAX_AGE_S: float = 86400.0
PARK_ABANDON_GRACE_S: float = 900.0
DAILY_HISTORY_RETENTION_DAYS: int = 90
LEASE_STALE_SECONDS: float = 180.0
DEFAULT_EXEC_WALL_WHEN_UNLIMITED_S: float = 600.0
DEFAULT_STREAM_CHUNK_BYTES: int = 4 * 1024 * 1024
MIN_STREAM_CHUNK_BYTES: int = 256 * 1024
MAX_STREAM_CHUNK_BYTES: int = 16 * 1024 * 1024
DEFAULT_DOWNLOAD_MAX_MB: float = 50.0
MAX_CLI_STDOUT_BYTES: int = 1 * 1024 * 1024
MAX_CLI_STDERR_BYTES: int = 256 * 1024
DEFAULT_SSH_CONNECT_TIMEOUT_S: int = 15
_FUTURE_SKEW_GRACE_S: float = 60.0
_AUTH_BACKOFF_MAX_S: float = 1800.0
_ACTIVE_RECORD_STATES = frozenset({"creating", "active", "stopping", "stop_pending", "orphan_suspect"})
_ALLOWED_COLAB_DST_ROOTS = ("/content", "/tmp")
_ALLOWED_PROXY_HOST_SUFFIXES = (
    ".colab.dev",
    ".googleusercontent.com",
    ".colab.research.google.com",
    ".googleapis.com",
)
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})

_SECRET_ENV_KEY_RE = re.compile(
    r"(?:^|_)(?:TOKEN|SECRET|PASSWORD|PASSWD|API_KEY|APIKEY|PRIVATE_KEY|CREDENTIALS?)(?:$|_)",
    re.IGNORECASE,
)

# Server paths refused by `push` to prevent accidentally sending credentials to a Colab VM.
_DENIED_PUSH_SEGMENTS = frozenset({
    ".ssh",
    ".gnupg",
    ".aws",
    ".netrc",
    ".git-credentials",
    ".pypirc",
    ".npmrc",
    ".kube",
    ".docker",
})
_DENIED_PUSH_SUBPATHS = (
    (".config", "gcloud"),
    (".config", "colab-cli"),
    (".config", "rclone"),
    (".config", "gh"),
    ("etc", "shadow"),
    ("etc", "gshadow"),
    ("etc", "sudoers"),
    ("etc", "sudoers.d"),
)
_ALLOWED_ENV_TEMPLATES = frozenset({".env.example", ".env.sample", ".env.template"})
_DENIED_PUSH_FILE_EXACT = frozenset({
    ".env",
    ".env.local",
    ".env.production",
    "token.json",
    "credentials.json",
    "rclone.conf",
    "application_default_credentials.json",
    "authorized_keys",
    "id_rsa",
    "id_ed25519",
    "id_ecdsa",
    "id_dsa",
})
_DENIED_PUSH_EXTS = frozenset({".pem", ".key", ".p12", ".pfx", ".jks", ".kdbx"})

_AUTH_ERR_RE = re.compile(
    r"enter the authorization code|no valid default credentials|invalid_grant|"
    r"token has been expired|http\s*(?:401|403)\b|unauthorized|to authorize colab-cli|"
    r"eof when reading a line",
    re.IGNORECASE,
)

# Secret redaction patterns (single-pass safe regexes without catastrophic backtracking).
_REDACT_RE = re.compile(
    r"(\b(?:authorization|cookie|set-cookie|x-colab-runtime-proxy-token|x-goog-colab-token|"
    r"x-goog-user-project)\s*[:=]\s*(?:(?:bearer|basic)\s+)?)[^\s'\",;\r\n]+"
    r"|((?:colab-runtime-proxy-token|access_token|refresh_token|id_token|client_secret|upload_id|token)"
    r"(?:=|%(?:25)?3D))[^\s&'\"#\r\n]+"
    r"|(['\"](?:access_token|refresh_token|id_token|client_secret|proxy_token|token)['\"]\s*:\s*['\"])[^'\"\r\n]+"
    r'|(\\"(?:access_token|refresh_token|id_token|client_secret|proxy_token|token)\\"\s*:\s*\\")[^"\\\r\n]+'
    r"|(\b(?:bearer|basic)\s+)[A-Za-z0-9._~+/=-]{8,}",
    re.IGNORECASE,
)
_INI_SECRET_LINE_RE = re.compile(
    r"^([ \t]*(?:client_secret|token|refresh_token|access_token|id_token|service_account_credentials|password|password2|pass)[ \t]*=[ \t]*).+$",
    re.IGNORECASE | re.MULTILINE,
)
_GOOGLE_TOKEN_RE = re.compile(
    r"\b(?:ya29\.[A-Za-z0-9._-]{10,}|1//[A-Za-z0-9._-]{10,}|GOCSPX-[A-Za-z0-9._-]{6,})"
)

# Strict anchored parsers for `colab usage` and `colab sessions` / `colab status`.
_BALANCE_RE = re.compile(r"^\s*Current balance:\s*([0-9]+(?:\.[0-9]+)?)\s*compute units\s*$", re.IGNORECASE)
_RATE_RE = re.compile(r"^\s*Usage rate:\s*([0-9]+(?:\.[0-9]+)?)\s*/\s*hr\s*$", re.IGNORECASE)
_ASSIGN_RE = re.compile(r"^\s*Active assignments:\s*([0-9]+)\s*$", re.IGNORECASE)
_SESSION_LINE_RE = re.compile(
    r"^\[([^\[\]\r\n]+)\]\s+(\S+)\s*\|\s*Hardware:\s*([^|\r\n]+?)"
    r"(?:\s*\|\s*Shape:\s*([^|\r\n]+?))?"
    r"\s*\|\s*Variant:\s*([^|\r\n]+?)"
    r"(?:\s*\|\s*Status:\s*([^|\r\n]+?))?\s*$"
)
_NO_SESSIONS_RE = re.compile(r"\[colab\]\s+No active sessions(?:\s+found on server)?\.", re.IGNORECASE)
_NOT_FOUND_RE = re.compile(r"session\s+['\"][^'\"]+['\"]\s+not found", re.IGNORECASE)

# Lock hierarchy enforcement (in-process debug assertion).
_LOCK_LOCAL = threading.local()
_LOCK_LEVEL_STATUS = 1
_LOCK_LEVEL_CREATE = 2
_LOCK_LEVEL_RUNNER = 3
_LOCK_LEVEL_RUNTIMES = 4


class ColabError(RuntimeError):
    """Operational error talking to Colab CLI or runtime proxy."""


class ColabPolicyError(ValueError):
    """Policy, ownership, naming, budget, or write_scope refusal (CLI exit code 2)."""


@dataclass
class UsageInfo:
    balance_cu: float
    burn_rate_cu_h: float
    active_assignments: int


@dataclass
class LiveSession:
    name: str
    endpoint: str
    accelerator: str
    shape: str = "Standard"
    variant: str = "DEFAULT"
    status: Optional[str] = None

    @property
    def is_unmapped(self) -> bool:
        return self.name == "?"

    @property
    def is_wf(self) -> bool:
        return bool(WF_SESSION_RE.match(self.name))


@dataclass
class ExecResult:
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool = False
    interrupted: bool = False
    aborted: bool = False
    truncated: bool = False


@dataclass
class StopResult:
    stopped: bool
    confirmed_gone: bool
    already_gone: bool = False
    error: Optional[str] = None


@dataclass
class CallerContext:
    """Resolved caller identity (worker anchored by runner PID ancestry vs coordinator)."""

    is_worker: bool
    job_id: Optional[str]
    job_dir: Optional[Path]
    state_dir: Path
    via_ancestry: bool = False


@dataclass
class ColabPolicy:
    """Authoritative Colab policy (frozen on disk for workers; from config for coordinator)."""

    daily_cu: float = DEFAULT_COLAB_DAILY_CU
    max_runtimes: int = DEFAULT_COLAB_MAX_RUNTIMES
    allowed: tuple[str, ...] = DEFAULT_COLAB_ALLOWED
    idle_min: float = DEFAULT_COLAB_IDLE_MIN
    # Minutes after an owner job resumes (park / quota wait / runner restart) before idle reaping may
    # apply to its runtimes; negative = same as `idle_min`.
    resume_grace_min: float = DEFAULT_COLAB_RESUME_GRACE_MIN
    poll_seconds: int = DEFAULT_COLAB_POLL_SEC
    cli_config: Optional[str] = None
    auth: Optional[str] = None
    cli_path: Optional[str] = None
    command_prefix: Optional[tuple[str, ...]] = None
    colab_python: Optional[str] = None
    allow_loopback: bool = False
    allowed_ssh_hosts: tuple[str, ...] = ()
    data_drive_remote: Optional[str] = DEFAULT_DATA_DRIVE_REMOTE
    drive_worker_write: str = "results"
    rclone_cli: Optional[str] = None
    rclone_command_prefix: Optional[tuple[str, ...]] = None
    rclone_config: Optional[str] = None
    drive_deny_globs: tuple[str, ...] = ()
    push_max_gb: float = DEFAULT_PUSH_MAX_GB
    push_stall_seconds: float = DEFAULT_PUSH_STALL_SECONDS
    allow_datasets: bool = False


TickCallback = Callable[[], bool]


# ---------------------------------------------------------------------------- text / secret / OS helpers

def strip_ansi(text: str) -> str:
    return _ANSI_RE.sub("", str(text or ""))


def redact_secrets(text: Any, extra_secrets: Iterable[str] = ()) -> str:
    """Mask OAuth tokens, client secrets, INI credentials, runtime proxy tokens, auth headers, and literal secrets."""
    s = str(text or "")
    if not s:
        return ""
    for sec in extra_secrets:
        if isinstance(sec, str) and len(sec) >= 6 and sec in s:
            s = s.replace(sec, "REDACTED")
    s = _INI_SECRET_LINE_RE.sub(lambda m: m.group(1) + "REDACTED", s)
    s = _REDACT_RE.sub(lambda m: (m.group(m.lastindex) or "") + "REDACTED", s)
    s = _GOOGLE_TOKEN_RE.sub("REDACTED", s)
    return s


def sanitize_diagnostic(text: Any, *, limit: int = 240, extra_secrets: Iterable[str] = ()) -> str:
    s = redact_secrets(strip_ansi(str(text or "")), extra_secrets=extra_secrets)
    s = _CTRL_STRICT_RE.sub(" ", s)
    s = " ".join(s.split())
    if len(s) > limit:
        if "Traceback (most recent call last)" in s:
            return "…" + s[-(max(1, limit - 1)) :]
        return s[: max(1, limit - 1)] + "…"
    return s


def sanitize_log_tail(
    text: str, *, max_lines: int = 40, max_bytes: int = 4096, extra_secrets: Iterable[str] = ()
) -> str:
    """Strip ANSI + dangerous control chars, redact secrets, and keep bounded tail lines."""
    clean = redact_secrets(strip_ansi(text or ""), extra_secrets=extra_secrets)
    clean = clean.replace("\r\n", "\n").replace("\r", "\n")
    clean = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", clean)
    lines = clean.splitlines()
    if len(lines) > max_lines:
        lines = lines[-max_lines:]
    out = "\n".join(lines)
    raw = out.encode("utf-8", errors="replace")
    if len(raw) > max_bytes:
        out = raw[-max_bytes:].decode("utf-8", errors="ignore")
    return out


def dynamic_code_fence(content: str, *, min_ticks: int = 3) -> str:
    """Return a backtick fence strictly longer than any run of backticks inside `content`."""
    runs = re.findall(r"`+", content or "")
    longest = max((len(r) for r in runs), default=0)
    return "`" * max(min_ticks, longest + 1)


def is_auth_error(text: str) -> bool:
    return bool(_AUTH_ERR_RE.search(text or ""))


def _suppress_wer_dialogs() -> None:
    """Best-effort Windows SetErrorMode so transfer crashes don't pop WER dialogs/dumps."""
    if os.name != "nt":
        return
    try:
        import ctypes
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        # SEM_FAILCRITICALERRORS (0x0001) | SEM_NOGPFAULTERRORBOX (0x0002)
        k32.SetErrorMode(0x0001 | 0x0002)
    except Exception:  # noqa: BLE001
        pass


def _read_text_shared(path: Path, *, max_bytes: int = 4 * 1024 * 1024) -> Optional[str]:
    """Read a UTF-8 file using `FILE_SHARE_READ|WRITE|DELETE` on Windows so we never block writers."""
    if not path.exists():
        return None
    if os.name != "nt":  # pragma: no cover
        try:
            with open(path, "rb") as fh:
                return fh.read(max_bytes).decode("utf-8", errors="replace")
        except OSError:
            return None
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
    # GENERIC_READ = 0x80000000; SHARE_READ|WRITE|DELETE = 0x7; OPEN_EXISTING = 3
    h = k32.CreateFileW(str(path), 0x80000000, 0x00000007, None, 3, 0x00000080, None)
    if h in (None, 0, invalid):
        return None
    buf = bytearray()
    chunk = ctypes.create_string_buffer(65536)
    read_n = wintypes.DWORD(0)
    try:
        while len(buf) < max_bytes:
            want = min(65536, max_bytes - len(buf))
            if not k32.ReadFile(h, chunk, want, ctypes.byref(read_n), None):
                break
            if read_n.value == 0:
                break
            buf.extend(chunk.raw[: read_n.value])
    finally:
        k32.CloseHandle(h)
    return buf.decode("utf-8", errors="replace")


def _lock_stack() -> list[tuple[int, str]]:
    st = getattr(_LOCK_LOCAL, "stack", None)
    if st is None:
        st = []
        _LOCK_LOCAL.stack = st
    return st


@contextlib.contextmanager
def _ordered_lock(path: Path, level: int, *, timeout: float = 30.0, try_only: bool = False) -> Iterator[bool]:
    """Acquire `FileLock(path)` enforcing strict non-reentrant DAG lock order in-process."""
    stack = _lock_stack()
    norm = os.path.normcase(os.path.normpath(str(path)))
    for held_lvl, held_path in stack:
        if held_path == norm:
            raise RuntimeError(f"Reentrant FileLock acquisition detected on {path}")
        if level < held_lvl:
            raise RuntimeError(
                f"Lock-order violation: attempting level {level} ({path.name}) while holding level {held_lvl}"
            )
    lk = FileLock(path)
    acquired = lk.try_acquire() if try_only else lk.acquire(timeout=timeout)
    if not acquired:
        if try_only:
            yield False
            return
        raise TimeoutError(f"Could not acquire lock {path} within {timeout:.1f}s")
    stack.append((level, norm))
    try:
        yield True
    finally:
        stack.pop()
        lk.release()


def _pid_matches(pid: Any, identity: Any) -> bool:
    """True if `pid` is alive AND (when `identity` recorded on Windows) matches its creation identity."""
    if not pid_alive(pid):
        return False
    if os.name == "nt" and isinstance(identity, list) and len(identity) == 2:
        cur = process_identity(int(pid))
        if cur is None:
            return False
        return cur == identity
    return True


def short_job_id(job_id: str) -> str:
    """Short lowercase alphanumeric suffix for `wf-<short>-<n>` naming."""
    s = str(job_id or "").strip()
    parts = s.split("_")
    cand = parts[-1] if len(parts) >= 4 and parts[-1] else s[-8:]
    cleaned = re.sub(r"[^a-z0-9]", "", cand.lower())
    if not cleaned:
        cleaned = hashlib.sha1(s.encode("utf-8")).hexdigest()[:6]
    return cleaned[:16]


def is_wf_session_name(name: Any) -> bool:
    return isinstance(name, str) and bool(WF_SESSION_RE.match(name.strip()))


def normalize_accelerator(value: Optional[str]) -> str:
    s = str(value or "").strip().upper()
    if s in ("", "NONE"):
        return "CPU"
    return s


def fallback_rate_cu_h(accelerator: str) -> float:
    return float(DEFAULT_RATES_CU_H.get(normalize_accelerator(accelerator), 5.0))


def _q_remote(path: str) -> str:
    """Shell-quote a POSIX remote path while allowing leading `~/` to expand to `$HOME/`."""
    if path == "~":
        return '"$HOME"'
    if path.startswith("~/"):
        return '"$HOME"/' + shlex.quote(path[2:])
    return shlex.quote(path)


def validate_colab_path(path: Any, *, allowed_roots: Optional[tuple[str, ...]] = None, label: str = "path") -> str:
    if not isinstance(path, str) or not path.strip():
        raise ColabPolicyError(f"{label} must be a non-empty POSIX path.")
    raw = path.strip()
    if raw != path or raw.startswith("//") or not POSIX_ABS_PATH_RE.match(raw):
        raise ColabPolicyError(f"Unsafe or non-absolute {label}: {path!r}.")
    if any(seg == ".." for seg in raw.split("/")):
        raise ColabPolicyError(f"{label} must not contain '..': {path!r}.")
    norm = posixpath.normpath(raw)
    if norm in ("", "/", "//") or norm.startswith("//"):
        raise ColabPolicyError(f"{label} cannot be '/': {path!r}.")
    if allowed_roots is not None:
        if not any(norm == r or norm.startswith(r.rstrip("/") + "/") for r in allowed_roots):
            raise ColabPolicyError(
                f"{label} '{norm}' must be inside one of: {', '.join(allowed_roots)}."
            )
    return norm


def validate_server_path(path: Any, *, label: str = "remote path") -> str:
    if not isinstance(path, str) or not path.strip():
        raise ColabPolicyError(f"{label} must be a non-empty POSIX path.")
    raw = path.strip()
    if raw != path or raw.startswith("-") or raw.startswith("//") or not POSIX_REMOTE_PATH_RE.match(raw):
        raise ColabPolicyError(f"Unsafe or non-absolute {label}: {path!r} (expected /... or ~/...).")
    if any(seg == ".." for seg in raw.split("/")):
        raise ColabPolicyError(f"{label} must not contain '..': {path!r}.")
    if raw.startswith("~/"):
        body = posixpath.normpath(raw[2:])
        if body in ("", ".", "..") or body.startswith("../"):
            raise ColabPolicyError(f"Invalid {label}: {path!r}.")
        return f"~/{body}"
    norm = posixpath.normpath(raw)
    if norm in ("", "/", "//") or norm.startswith("//"):
        raise ColabPolicyError(f"{label} cannot be '/': {path!r}.")
    return norm


def check_push_path_allowed(remote_path: str) -> None:
    """Refuse pushing credential/key directories or files from the SSH server to Colab."""
    body = remote_path[2:] if remote_path.startswith("~/") else remote_path.lstrip("/")
    segs = [s for s in body.split("/") if s]
    low_segs = [s.lower() for s in segs]
    for s in low_segs:
        if s in _DENIED_PUSH_SEGMENTS:
            raise ColabPolicyError(
                f"Refused to push credential path segment '{s}' in '{remote_path}'."
            )
    for sub in _DENIED_PUSH_SUBPATHS:
        n = len(sub)
        for i in range(max(0, len(low_segs) - n + 1)):
            if tuple(low_segs[i : i + n]) == sub:
                raise ColabPolicyError(
                    f"Refused to push credential path '{'/'.join(sub)}' in '{remote_path}'."
                )
    if low_segs:
        leaf = low_segs[-1]
        if (
            leaf in _DENIED_PUSH_FILE_EXACT
            or (leaf.startswith(".env.") and leaf not in _ALLOWED_ENV_TEMPLATES)
            or leaf.startswith(("id_rsa.", "id_ed25519.", "id_ecdsa.", "id_dsa."))
        ):
            raise ColabPolicyError(f"Refused to push credential file '{segs[-1]}' in '{remote_path}'.")
        _, ext = posixpath.splitext(leaf)
        if ext in _DENIED_PUSH_EXTS:
            raise ColabPolicyError(f"Refused to push private key/certificate file '*{ext}' in '{remote_path}'.")


def validate_env_pairs(env_items: Optional[Iterable[str]]) -> list[str]:
    """Validate repeatable `KEY=VALUE` pairs for `colab exec --env`."""
    cleaned: list[str] = []
    for item in env_items or ():
        if not isinstance(item, str) or "=" not in item:
            raise ColabPolicyError(f"Invalid --env entry (expected KEY=VALUE): {item!r}.")
        key, val = item.split("=", 1)
        if not ENV_KEY_RE.match(key):
            raise ColabPolicyError(f"Invalid --env key {key!r} (expected ^[A-Za-z_][A-Za-z0-9_]*$).")
        if _SECRET_ENV_KEY_RE.search(key):
            raise ColabPolicyError(
                f"Refused --env key {key!r}: passing secret/token-like keys via CLI argv is disallowed."
            )
        if _CTRL_STRICT_RE.search(val):
            raise ColabPolicyError(f"Invalid --env value for {key!r}: control characters are disallowed.")
        cleaned.append(f"{key}={val}")
    return cleaned


def _validate_base_name(base: str) -> str:
    if (not base or base in (".", "..") or "/" in base or "\\" in base
            or base.startswith("-") or _CTRL_STRICT_RE.search(base)):
        raise ColabPolicyError(f"Unsafe transfer basename: {base!r}.")
    return base


# ---------------------------------------------------------------------------- MSYS path restoration & deny globs (v1.4.0)

_WIN_DRIVE_RE = re.compile(r"^[A-Za-z]:[/\\]")


def _norm_win_prefix(p: str) -> str:
    return p.strip().replace("\\", "/").rstrip("/")


def detect_git_for_windows_roots() -> tuple[str, ...]:
    """Return known Git-for-Windows / MSYS2 installation roots on Windows for CLI path restoration."""
    roots: list[str] = []
    seen: set[str] = set()

    def _add(cand: Optional[str]) -> None:
        if not cand:
            return
        norm = _norm_win_prefix(cand)
        if not norm or not _WIN_DRIVE_RE.match(norm + "/"):
            return
        low = norm.lower()
        if low not in seen:
            seen.add(low)
            roots.append(norm)

    _add(os.environ.get("EXEPATH"))
    msys_pref = os.environ.get("MSYSTEM_PREFIX", "").strip()
    if msys_pref:
        p = Path(msys_pref)
        if p.name.lower() in ("mingw64", "mingw32", "ucrt64", "clang64", "usr"):
            _add(str(p.parent))
        else:
            _add(str(p))

    git_exe = shutil.which("git")
    if git_exe:
        gp = Path(git_exe).resolve()
        if gp.parent.name.lower() == "cmd":
            _add(str(gp.parent.parent))
        elif gp.parent.name.lower() == "bin" and gp.parent.parent.name.lower() in ("mingw64", "mingw32", "ucrt64", "usr"):
            _add(str(gp.parent.parent.parent))

    if os.name == "nt":
        for env_k, rel in (
            ("ProgramFiles", "Git"),
            ("ProgramFiles(x86)", "Git"),
            ("LOCALAPPDATA", "Programs/Git"),
        ):
            base = os.environ.get(env_k)
            if base:
                cand = Path(base) / rel
                if cand.is_dir():
                    _add(str(cand))
        for fallback in ("C:/Program Files/Git", "C:/Program Files (x86)/Git"):
            if Path(fallback).is_dir():
                _add(fallback)
    return tuple(roots)


def detect_msys_tmp_roots() -> tuple[str, ...]:
    """Return normalized Windows temp dir prefixes when running inside MSYS/Git Bash (`MSYSTEM` set)."""
    if not os.environ.get("MSYSTEM", "").strip():
        return ()
    roots: list[str] = []
    seen: set[str] = set()
    for env_k in ("TEMP", "TMP"):
        raw = os.environ.get(env_k, "").strip()
        if not raw:
            continue
        for variant in (raw, str(Path(raw).resolve()) if Path(raw).exists() else ""):
            if not variant:
                continue
            norm = _norm_win_prefix(variant)
            if _WIN_DRIVE_RE.match(norm + "/") and norm.lower() not in seen:
                seen.add(norm.lower())
                roots.append(norm)
    return tuple(roots)


def restore_msys_posix_path(
    raw: str,
    *,
    git_roots: Optional[Iterable[str]] = None,
    tmp_roots: Optional[Iterable[str]] = None,
) -> tuple[str, Optional[str]]:
    """Restore a Git-Bash/MSYS2-mangled remote POSIX path at the CLI layer.

    Only rewrites paths under a detected Git-for-Windows root (e.g. `C:/Program Files/Git/content/data`
    -> `/content/data`) or under an MSYS `/tmp` mount (`%TEMP%/...` -> `/tmp/...` when `MSYSTEM` is set).
    Other Windows drive paths are returned unchanged so path validators still reject them cleanly.
    """
    if not isinstance(raw, str) or not _WIN_DRIVE_RE.match(raw):
        return raw, None
    norm = raw.replace("\\", "/")
    norm_low = norm.lower()

    g_roots = list(detect_git_for_windows_roots() if git_roots is None else git_roots)
    # Longest root first so nested roots match accurately.
    g_roots_clean = sorted(
        {_norm_win_prefix(r) for r in g_roots if r and _norm_win_prefix(r)},
        key=len,
        reverse=True,
    )
    for root in g_roots_clean:
        rlow = root.lower()
        if norm_low == rlow:
            restored = "/"
            return restored, (
                f"Restored MSYS-mangled path '{raw}' -> '{restored}' "
                "(tip: set MSYS_NO_PATHCONV=1 in Git Bash)."
            )
        if norm_low.startswith(rlow + "/"):
            restored = "/" + norm[len(root) + 1 :].lstrip("/")
            return restored, (
                f"Restored MSYS-mangled path '{raw}' -> '{restored}' "
                "(tip: set MSYS_NO_PATHCONV=1 in Git Bash)."
            )

    t_roots = list(detect_msys_tmp_roots() if tmp_roots is None else tmp_roots)
    t_roots_clean = sorted(
        {_norm_win_prefix(r) for r in t_roots if r and _norm_win_prefix(r)},
        key=len,
        reverse=True,
    )
    for troot in t_roots_clean:
        tlow = troot.lower()
        if norm_low == tlow:
            restored = "/tmp"
            return restored, (
                f"Restored MSYS /tmp-mangled path '{raw}' -> '{restored}' "
                "(tip: set MSYS_NO_PATHCONV=1 in Git Bash)."
            )
        if norm_low.startswith(tlow + "/"):
            restored = "/tmp/" + norm[len(troot) + 1 :].lstrip("/")
            return restored, (
                f"Restored MSYS /tmp-mangled path '{raw}' -> '{restored}' "
                "(tip: set MSYS_NO_PATHCONV=1 in Git Bash)."
            )
    return raw, None


def _glob_pattern_to_regex(pat: str, *, case_insensitive: bool = False) -> re.Pattern[str]:
    """Translate a POSIX glob (`**`, `*`, `?`) into a full-string regex without backtracking traps."""
    i = 0
    n = len(pat)
    out = ["^"]
    while i < n:
        ch = pat[i]
        if ch == "*":
            if i + 1 < n and pat[i + 1] == "*":
                while i + 1 < n and pat[i + 1] == "*":
                    i += 1
                if i + 1 < n and pat[i + 1] == "/":
                    out.append("(?:.*/)?")
                    i += 2
                    continue
                out.append(".*")
                i += 1
                continue
            out.append("[^/]*")
            i += 1
        elif ch == "?":
            out.append("[^/]")
            i += 1
        else:
            out.append(re.escape(ch))
            i += 1
    out.append("$")
    flags = re.IGNORECASE if case_insensitive else 0
    return re.compile("".join(out), flags)


def _split_deny_glob_scope(pattern: str) -> tuple[Optional[str], str]:
    s = str(pattern or "").strip()
    low = s.lower()
    if low.startswith("drive:"):
        return "drive", s[6:].strip()
    if low.startswith("server:"):
        return "server", s[7:].strip()
    return None, s


def match_drive_deny_glob(path: str, pattern: str, *, target_kind: str = "server") -> bool:
    """Match a POSIX server or Drive path against one `ZTC_WF_DRIVE_DENY_GLOBS` rule.

    Supports optional `drive:` / `server:` prefix; unprefixed rules apply to both.
    Drive paths match case-insensitively; server paths match case-sensitively.
    """
    scope, body = _split_deny_glob_scope(pattern)
    if scope is not None and scope != target_kind:
        return False
    if not body:
        return False

    norm_path = str(path or "").strip().replace("\\", "/")
    if norm_path.startswith("~/"):
        norm_path = norm_path[2:]
    norm_path = re.sub(r"/+", "/", norm_path).strip("/")
    if not norm_path:
        return False

    ci = target_kind == "drive"
    segs = [s for s in norm_path.split("/") if s]
    pat_clean = body.replace("\\", "/")
    anchored = pat_clean.startswith("/")
    dir_prefix = pat_clean.endswith("/")
    pat_stripped = pat_clean.lstrip("/").rstrip("/")
    if not pat_stripped:
        return False

    # Bare name / filename glob without `/` -> matches any path segment (or basename).
    if "/" not in pat_stripped:
        rx = _glob_pattern_to_regex(pat_stripped, case_insensitive=ci)
        return any(rx.match(seg) is not None for seg in segs)

    # Path pattern containing `/`: anchored if pattern began with `/` (or `**/`), otherwise unanchored like rclone (`(?:.*/)?`).
    eff_pat = pat_stripped if (anchored or pat_stripped.startswith("**/")) else ("**/" + pat_stripped)
    rx_exact = _glob_pattern_to_regex(eff_pat, case_insensitive=ci)
    if rx_exact.match(norm_path) is not None:
        return True
    if dir_prefix or not pat_stripped.endswith("/**"):
        rx_under = _glob_pattern_to_regex(eff_pat + "/**", case_insensitive=ci)
        if rx_under.match(norm_path) is not None:
            return True
    return False


def check_drive_deny_globs(
    path: str,
    deny_globs: Iterable[str],
    *,
    target_kind: str = "server",
    label: str = "path",
) -> None:
    """Raise `ColabPolicyError` if `path` matches any configured `ZTC_WF_DRIVE_DENY_GLOBS` rule."""
    for pat in deny_globs or ():
        if match_drive_deny_glob(path, pat, target_kind=target_kind):
            raise ColabPolicyError(
                f"Refused {label} '{path}': matches ZTC_WF_DRIVE_DENY_GLOBS rule {pat!r}."
            )


# ---------------------------------------------------------------------------- colab_cli discovery & shim

_NO_HISTORY_SHIM = (
    "import logging, sys\n"
    "import colab_cli.common as _c\n"
    "import colab_cli.history as _h\n"
    "import colab_cli.auto_update as _au\n"
    "import colab_cli.cli as _cli\n"
    "if hasattr(_h, 'HistoryLogger'):\n"
    "    _h.HistoryLogger.log_event = lambda self, *a, **k: None\n"
    "def _null_log(log_to_stderr=False):\n"
    "    r = logging.getLogger()\n"
    "    r.handlers.clear()\n"
    "    r.addHandler(logging.NullHandler())\n"
    "    r.setLevel(logging.CRITICAL)\n"
    "_c.setup_logging = _null_log\n"
    "_cli.setup_logging = _null_log\n"
    "_au.run_background_check = lambda *a, **k: None\n"
    "try:\n"
    "    import websocket as _ws\n"
    "    _orig_wsa_init = _ws.WebSocketApp.__init__\n"
    "    def _wf_wsa_init(self, url, *a, **k):\n"
    "        if k.get('on_error') is None:\n"
    "            def _on_err(_app, exc):\n"
    "                sys.stderr.write(f'[wf-ws-error] {type(exc).__name__}: {str(exc)[:240]}\\n')\n"
    "                sys.stderr.flush()\n"
    "            k['on_error'] = _on_err\n"
    "        return _orig_wsa_init(self, url, *a, **k)\n"
    "    _ws.WebSocketApp.__init__ = _wf_wsa_init\n"
    "except Exception:\n"
    "    pass\n"
    "if hasattr(_cli, 'app'):\n"
    "    _cli.app.pretty_exceptions_enable = False\n"
    "_cli.main()\n"
)


def default_colab_sessions_file(cli_config: Optional[str | Path] = None) -> Path:
    if cli_config is not None and str(cli_config).strip():
        return Path(str(cli_config).strip()).expanduser()
    return Path.home() / ".config" / "colab-cli" / "sessions.json"


def _has_colab_cli_package(python_path: Path) -> bool:
    if not python_path.is_file():
        return False
    venv_root = python_path.parent.parent
    candidates = [
        venv_root / "Lib" / "site-packages" / "colab_cli",
        venv_root / "lib",
    ]
    if candidates[0].is_dir():
        return True
    if candidates[1].is_dir():
        try:
            for child in candidates[1].iterdir():
                if child.name.startswith("python") and (child / "site-packages" / "colab_cli").is_dir():
                    return True
        except OSError:
            pass
    return False


def discover_colab_python(
    cli_path: Optional[str],
    *,
    explicit_python: Optional[str] = None,
    has_command_prefix: bool = False,
) -> Optional[str]:
    """Locate `google-colab-cli`'s own Python interpreter to run the no-history/no-log shim.

    Returns `None` for fake CLIs (`.py` or custom `colab_command_prefix`) or when not found.
    """
    if has_command_prefix:
        return None
    if explicit_python and explicit_python.strip():
        p = Path(explicit_python.strip()).expanduser()
        return str(p.resolve()) if p.is_file() else None
    if not cli_path:
        return None
    cp = Path(cli_path)
    if cp.suffix.lower() == ".py":
        return None
    if cp.name.lower() not in ("colab", "colab.exe"):
        return None

    py_names = ("python.exe",) if os.name == "nt" else ("python3", "python")
    # 1. Sibling inside a venv Scripts/ or bin/
    for pn in py_names:
        sib = cp.parent / pn
        if _has_colab_cli_package(sib):
            return str(sib.resolve())
    # 2. Standard `uv tool install google-colab-cli` directory
    tool_roots: list[Path] = []
    uv_dir = os.environ.get("UV_TOOL_DIR", "").strip()
    if uv_dir:
        tool_roots.append(Path(uv_dir).expanduser())
    if os.name == "nt":
        appdata = os.environ.get("APPDATA", "").strip()
        if appdata:
            tool_roots.append(Path(appdata) / "uv" / "tools")
        tool_roots.append(Path.home() / "AppData" / "Roaming" / "uv" / "tools")
    else:  # pragma: no cover
        xdg_data = os.environ.get("XDG_DATA_HOME", "").strip()
        if xdg_data:
            tool_roots.append(Path(xdg_data) / "uv" / "tools")
        tool_roots.append(Path.home() / ".local" / "share" / "uv" / "tools")
    sub_bin = "Scripts" if os.name == "nt" else "bin"
    for root in tool_roots:
        for pn in py_names:
            cand = root / "google-colab-cli" / sub_bin / pn
            if _has_colab_cli_package(cand):
                return str(cand.resolve())
    return None


def colab_cli_available(config: WorkfusionConfig) -> bool:
    """True if a Colab CLI executable (or test command prefix) is configured and resolvable."""
    return config.colab_argv() is not None


def _is_pytest_without_fake_cli(config: WorkfusionConfig) -> bool:
    """Guard against unit tests accidentally invoking the real user `colab.exe`."""
    if not os.environ.get("PYTEST_CURRENT_TEST"):
        return False
    if os.environ.get("ZTC_WF_COLAB_ALLOW_REAL_IN_TESTS") == "1":
        return False
    if config.colab_command_prefix:
        return False
    if config.colab_cli and Path(config.colab_cli).suffix.lower() == ".py":
        return False
    return True


def read_cli_session_entry(
    session_name: str, *, cli_config: Optional[str | Path] = None
) -> Optional[dict[str, Any]]:
    """Read one session's entry from `colab-cli`'s `sessions.json` using Windows share-delete mode."""
    path = default_colab_sessions_file(cli_config)
    for attempt in range(5):
        raw = _read_text_shared(path)
        if raw is None:
            return None
        if not raw.strip():
            if attempt < 4:
                time.sleep(0.025)
                continue
            return None
        try:
            data = json.loads(raw)
        except ValueError:
            if attempt < 4:
                time.sleep(0.025)
                continue
            return None
        if isinstance(data, dict):
            ent = data.get(session_name)
            return dict(ent) if isinstance(ent, dict) else None
        return None
    return None


def _collect_known_tokens(cli_config: Optional[str | Path] = None) -> tuple[str, ...]:
    """Gather proxy tokens currently in `sessions.json` solely for redacting error output."""
    path = default_colab_sessions_file(cli_config)
    raw = _read_text_shared(path)
    if not raw or not raw.strip():
        return ()
    try:
        data = json.loads(raw)
    except ValueError:
        return ()
    if not isinstance(data, dict):
        return ()
    out: list[str] = []
    for v in data.values():
        if isinstance(v, dict):
            tok = v.get("token")
            if isinstance(tok, str) and len(tok) >= 6:
                out.append(tok)
    return tuple(out)


# ---------------------------------------------------------------------------- subprocess runner

def _drain_bounded(stream: Any, max_bytes: int, dest: list[bytes], overflow: list[bool]) -> None:
    """Drain `stream` completely (never stopping early so child cannot deadlock on pipe write)."""
    buf = bytearray()
    try:
        while True:
            chunk = stream.read(16384)
            if not chunk:
                break
            if len(buf) < max_bytes:
                take = max_bytes - len(buf)
                buf.extend(chunk[:take])
                if len(chunk) > take:
                    overflow[0] = True
            else:
                overflow[0] = True
    except (OSError, ValueError):
        pass
    finally:
        dest.append(bytes(buf))
        with contextlib.suppress(OSError):
            stream.close()


def _write_stdin_bytes(stream: Any, payload: bytes) -> None:
    try:
        mv = memoryview(payload)
        off = 0
        while off < len(mv):
            n = stream.write(mv[off : off + 65536])
            if not n:
                break
            off += n
        stream.flush()
    except (OSError, ValueError, BrokenPipeError):
        pass
    finally:
        with contextlib.suppress(OSError):
            stream.close()


def _run_subprocess(
    cmd: list[str],
    *,
    timeout: float,
    stdin_bytes: Optional[bytes] = None,
    env: Optional[dict[str, str]] = None,
    cwd: Optional[str | Path] = None,
    tick_cb: Optional[TickCallback] = None,
    max_stdout: int = MAX_CLI_STDOUT_BYTES,
    max_stderr: int = MAX_CLI_STDERR_BYTES,
) -> tuple[Optional[int], bytes, bytes, bool, bool]:
    """Run `cmd` inside a Windows Job object with bounded readers and 0.5 s abort slicing.

    Never writes stdin to disk (uses a daemon writer thread for in-memory bytes).
    Returns `(returncode, stdout_bytes, stderr_bytes, timed_out, aborted)`.
    """
    job = KillOnCloseJob()
    proc: Optional[subprocess.Popen[bytes]] = None
    out_holder: list[bytes] = []
    err_holder: list[bytes] = []
    out_ov = [False]
    err_ov = [False]
    t_out: Optional[threading.Thread] = None
    t_err: Optional[threading.Thread] = None
    t_in: Optional[threading.Thread] = None
    timed_out = False
    aborted = False
    try:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE if stdin_bytes is not None else subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
            cwd=(str(cwd) if cwd is not None else None),
            creationflags=_NO_WINDOW if os.name == "nt" else 0,
        )
        job.assign(proc.pid)
        assert proc.stdout is not None and proc.stderr is not None
        t_out = threading.Thread(
            target=_drain_bounded, args=(proc.stdout, max_stdout, out_holder, out_ov), daemon=True
        )
        t_err = threading.Thread(
            target=_drain_bounded, args=(proc.stderr, max_stderr, err_holder, err_ov), daemon=True
        )
        t_out.start()
        t_err.start()
        if stdin_bytes is not None and proc.stdin is not None:
            t_in = threading.Thread(
                target=_write_stdin_bytes, args=(proc.stdin, stdin_bytes), daemon=True
            )
            t_in.start()
        deadline = time.monotonic() + max(0.5, float(timeout))
        while True:
            if tick_cb is not None and tick_cb():
                aborted = True
                job.terminate()
                kill_process_tree(proc.pid)
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                timed_out = True
                job.terminate()
                kill_process_tree(proc.pid)
                break
            try:
                proc.wait(timeout=min(0.5, remaining))
                break
            except subprocess.TimeoutExpired:
                continue
    finally:
        if proc is not None and proc.poll() is None:
            job.terminate()
            kill_process_tree(proc.pid)
            with contextlib.suppress(subprocess.TimeoutExpired):
                proc.wait(timeout=3)
        job.close()
        if t_in is not None:
            t_in.join(timeout=1.0)
        if t_out is not None:
            t_out.join(timeout=2.0)
        if t_err is not None:
            t_err.join(timeout=2.0)
    rc = proc.returncode if proc is not None else None
    return rc, (out_holder[0] if out_holder else b""), (err_holder[0] if err_holder else b""), timed_out, aborted


# ---------------------------------------------------------------------------- Jupyter proxy HTTP client

class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        raise ColabError(f"Colab runtime returned HTTP {code} redirect (blocked for credential safety).")


def validate_runtime_url(url: str, *, allow_loopback: bool = False) -> str:
    """Validate Jupyter runtime proxy base URL against HTTPS Colab host allowlist."""
    if not isinstance(url, str) or not url.strip():
        raise ColabError("Missing runtime proxy URL in session state.")
    u = url.strip().rstrip("/")
    parsed = urllib.parse.urlparse(u)
    host = (parsed.hostname or "").lower()
    if not host:
        raise ColabError("Invalid runtime proxy URL (no hostname).")
    if host in _LOOPBACK_HOSTS:
        if not allow_loopback:
            raise ColabError("Refused loopback runtime proxy URL outside test mode.")
        if parsed.scheme not in ("http", "https"):
            raise ColabError("Invalid runtime proxy URL scheme.")
        return u
    if parsed.scheme != "https":
        raise ColabError("Refused non-HTTPS runtime proxy URL.")
    if not any(host.endswith(suf) for suf in _ALLOWED_PROXY_HOST_SUFFIXES):
        raise ColabError(f"Refused runtime proxy URL host outside Colab allowlist: {host!r}.")
    return u


def _build_http_opener(base_url: str) -> urllib.request.OpenerDirector:
    host = (urllib.parse.urlparse(base_url).hostname or "").lower()
    handlers: list[Any] = [_NoRedirectHandler()]
    if host in _LOOPBACK_HOSTS:
        handlers.append(urllib.request.ProxyHandler({}))
    return urllib.request.build_opener(*handlers)


class JupyterRuntimeHTTP:
    """Minimal stdlib HTTP client for a Colab runtime's Jupyter proxy (zero extra dependencies)."""

    def __init__(
        self,
        base_url: str,
        token: str,
        *,
        allow_loopback: bool = False,
        timeout: float = 120.0,
        quota_project: Optional[str] = None,
    ) -> None:
        self.base_url = validate_runtime_url(base_url, allow_loopback=allow_loopback)
        self.token = str(token or "")
        self.timeout = float(timeout)
        self._quota_project = quota_project
        self._opener = _build_http_opener(self.base_url)
        self._use_query_token = False

    def _secrets(self) -> tuple[str, ...]:
        items = [self.token]
        if self._quota_project:
            items.append(self._quota_project)
        return tuple(x for x in items if x)

    def _make_request(
        self,
        method: str,
        rel_path: str,
        *,
        query: Optional[dict[str, str]] = None,
        body: Optional[bytes] = None,
        content_type: Optional[str] = None,
        use_query_token: Optional[bool] = None,
    ) -> urllib.request.Request:
        params: dict[str, str] = {"authuser": "0"}
        if query:
            params.update(query)
        qtok = self._use_query_token if use_query_token is None else use_query_token
        if qtok and self.token:
            params["colab-runtime-proxy-token"] = self.token
        qs = urllib.parse.urlencode(params)
        url = f"{self.base_url}/{rel_path.lstrip('/')}?{qs}"
        req = urllib.request.Request(url, data=body, method=method)
        req.add_unredirected_header("X-Colab-Client-Agent", "colab-cli")
        if self.token:
            req.add_unredirected_header("X-Colab-Runtime-Proxy-Token", self.token)
        if content_type:
            req.add_header("Content-Type", content_type)
        return req

    def _open_with_auth_fallback(
        self,
        method: str,
        rel_path: str,
        *,
        query: Optional[dict[str, str]] = None,
        body: Optional[bytes] = None,
        content_type: Optional[str] = None,
        timeout: Optional[float] = None,
    ) -> Any:
        to = self.timeout if timeout is None else float(timeout)
        req = self._make_request(method, rel_path, query=query, body=body, content_type=content_type)
        try:
            return self._opener.open(req, timeout=to)
        except urllib.error.HTTPError as exc:
            # Colab proxy historically accepts header on kernel WS and query param on contents API;
            # fall back once to query param on 401/403 (still never formatted into logs/errors).
            if exc.code in (401, 403) and self.token and not self._use_query_token:
                with contextlib.suppress(Exception):
                    exc.close()
                req2 = self._make_request(
                    method, rel_path, query=query, body=body, content_type=content_type, use_query_token=True
                )
                resp2 = self._opener.open(req2, timeout=to)
                self._use_query_token = True
                return resp2
            raise

    def _format_http_err(self, method: str, label: str, exc: BaseException) -> str:
        if isinstance(exc, urllib.error.HTTPError):
            detail = ""
            with contextlib.suppress(Exception):
                raw = exc.read(512)
                detail = sanitize_diagnostic(raw.decode("utf-8", "replace"), limit=160, extra_secrets=self._secrets())
            msg = f"HTTP {exc.code} on {method} {label}"
            return f"{msg}: {detail}" if detail else msg
        if isinstance(exc, urllib.error.URLError):
            reason = sanitize_diagnostic(exc.reason, limit=180, extra_secrets=self._secrets())
            return f"Network error on {method} {label}: {reason}"
        return f"I/O error on {method} {label}: {sanitize_diagnostic(exc, limit=180, extra_secrets=self._secrets())}"

    def _quoted_contents(self, remote_path: str) -> str:
        return "api/contents/" + urllib.parse.quote(remote_path.strip("/"), safe="/")

    def get_meta(self, remote_path: str, *, timeout: float = 20.0) -> Optional[dict[str, Any]]:
        rel = self._quoted_contents(remote_path)
        try:
            with self._open_with_auth_fallback("GET", rel, query={"content": "0"}, timeout=timeout) as resp:
                data = json.loads(resp.read(131072).decode("utf-8", "replace"))
                return data if isinstance(data, dict) else None
        except urllib.error.HTTPError as exc:
            code = exc.code
            with contextlib.suppress(Exception):
                exc.close()
            if code == 404:
                return None
            raise ColabError(self._format_http_err("GET", remote_path, exc)) from None
        except (urllib.error.URLError, OSError, ValueError) as exc:
            raise ColabError(self._format_http_err("GET", remote_path, exc)) from None

    def put_chunk(
        self,
        remote_path: str,
        raw_bytes: bytes,
        *,
        chunk: Optional[int] = None,
        timeout: Optional[float] = None,
    ) -> dict[str, Any]:
        rel = self._quoted_contents(remote_path)
        clean_path = remote_path.strip("/")
        payload: dict[str, Any] = {
            "name": clean_path.rsplit("/", 1)[-1],
            "path": clean_path,
            "type": "file",
            "format": "base64",
            "content": base64.b64encode(raw_bytes).decode("ascii"),
        }
        if chunk is not None:
            payload["chunk"] = int(chunk)
        body = json.dumps(payload).encode("ascii")
        try:
            with self._open_with_auth_fallback(
                "PUT", rel, body=body, content_type="application/json", timeout=timeout
            ) as resp:
                raw_resp = resp.read(65536)
                return json.loads(raw_resp.decode("utf-8", "replace")) if raw_resp else {}
        except urllib.error.HTTPError as exc:
            code = exc.code
            msg = self._format_http_err("PUT", remote_path, exc)
            with contextlib.suppress(Exception):
                exc.close()
            err = ColabError(msg)
            err.http_status = code  # type: ignore[attr-defined]
            raise err from None
        except (urllib.error.URLError, OSError, ValueError) as exc:
            raise ColabError(self._format_http_err("PUT", remote_path, exc)) from None

    def get_content_bytes(self, remote_path: str, *, timeout: Optional[float] = None) -> bytes:
        rel = self._quoted_contents(remote_path)
        try:
            with self._open_with_auth_fallback(
                "GET", rel, query={"content": "1", "format": "base64"}, timeout=timeout
            ) as resp:
                data = json.loads(resp.read().decode("utf-8", "replace"))
        except (urllib.error.HTTPError, urllib.error.URLError, OSError, ValueError) as exc:
            if isinstance(exc, urllib.error.HTTPError):
                code = exc.code
                msg = self._format_http_err("GET", remote_path, exc)
                with contextlib.suppress(Exception):
                    exc.close()
                err = ColabError(msg)
                err.http_status = code  # type: ignore[attr-defined]
                raise err from None
            raise ColabError(self._format_http_err("GET", remote_path, exc)) from None
        if not isinstance(data, dict):
            raise ColabError(f"Unexpected contents response for {remote_path}.")
        fmt = data.get("format")
        content = data.get("content", "")
        if fmt == "base64":
            return base64.b64decode(content)
        if isinstance(content, str):
            return content.encode("utf-8")
        raise ColabError(f"Unsupported contents format {fmt!r} for {remote_path}.")

    def open_file_stream(self, remote_path: str, *, timeout: Optional[float] = None) -> Any:
        rel = "files/" + urllib.parse.quote(remote_path.strip("/"), safe="/")
        try:
            return self._open_with_auth_fallback("GET", rel, timeout=timeout)
        except urllib.error.HTTPError as exc:
            code = exc.code
            msg = self._format_http_err("GET", f"/files/{remote_path.strip('/')}", exc)
            with contextlib.suppress(Exception):
                exc.close()
            err = ColabError(msg)
            err.http_status = code  # type: ignore[attr-defined]
            raise err from None
        except (urllib.error.URLError, OSError) as exc:
            raise ColabError(self._format_http_err("GET", f"/files/{remote_path.strip('/')}", exc)) from None

    def delete_path(self, remote_path: str, *, timeout: float = 20.0) -> bool:
        rel = self._quoted_contents(remote_path)
        try:
            with self._open_with_auth_fallback("DELETE", rel, timeout=timeout):
                return True
        except urllib.error.HTTPError as exc:
            code = exc.code
            with contextlib.suppress(Exception):
                exc.close()
            return code == 404
        except (urllib.error.URLError, OSError, ColabError):
            return False

    def list_kernels(self, *, timeout: float = 10.0) -> Optional[list[dict[str, Any]]]:
        try:
            with self._open_with_auth_fallback("GET", "api/kernels", timeout=timeout) as resp:
                data = json.loads(resp.read(131072).decode("utf-8", "replace"))
                if isinstance(data, list):
                    return [k for k in data if isinstance(k, dict)]
        except Exception:  # noqa: BLE001
            pass
        return None

    def interrupt_kernel(self, kernel_id: str, *, timeout: float = 5.0) -> bool:
        kid = str(kernel_id or "").strip()
        if not kid or not re.fullmatch(r"[A-Za-z0-9._-]{1,128}", kid):
            return False
        rel = f"api/kernels/{urllib.parse.quote(kid, safe='')}/interrupt"
        try:
            with self._open_with_auth_fallback("POST", rel, body=b"{}", content_type="application/json", timeout=timeout):
                return True
        except Exception:  # noqa: BLE001
            return False


# ---------------------------------------------------------------------------- output parsers

def parse_usage_output(stdout: str) -> UsageInfo:
    clean = strip_ansi(stdout or "")
    bal: Optional[float] = None
    rate: Optional[float] = None
    count: Optional[int] = None
    for raw_ln in clean.splitlines():
        ln = raw_ln.rstrip("\r")
        m = _BALANCE_RE.match(ln)
        if m:
            bal = float(m.group(1))
            continue
        m = _RATE_RE.match(ln)
        if m:
            rate = float(m.group(1))
            continue
        m = _ASSIGN_RE.match(ln)
        if m:
            count = int(m.group(1))
    if bal is None or rate is None or count is None:
        snippet = sanitize_diagnostic(clean, limit=200)
        raise ColabError(f"Could not parse `colab usage` output: {snippet or '(empty)'}")
    return UsageInfo(balance_cu=bal, burn_rate_cu_h=rate, active_assignments=count)


def parse_sessions_output(stdout: str, *, strict: bool = True) -> list[LiveSession]:
    """Parse `colab sessions` (strict=True) or `colab status` (strict=False) stdout.

    In strict mode, ANY unexpected non-empty line fails closed (raises `ColabError`) so a partial
    CLI format change can never silently drop rows and trick the reaper into marking live VMs gone.
    """
    clean = strip_ansi(stdout or "")
    sessions: list[LiveSession] = []
    saw_empty = False
    unparsed: list[str] = []
    for raw_ln in clean.splitlines():
        ln = raw_ln.strip()
        if not ln:
            continue
        if _NO_SESSIONS_RE.search(ln):
            saw_empty = True
            continue
        if ln.startswith("[colab] Pruned "):
            continue
        m = _SESSION_LINE_RE.match(ln)
        if m:
            name = m.group(1).strip()
            endpoint = m.group(2).strip()
            accel = normalize_accelerator(m.group(3))
            shape = (m.group(4) or "Standard").strip()
            variant = m.group(5).strip().upper()
            st = m.group(6).strip() if m.group(6) else None
            sessions.append(
                LiveSession(name=name, endpoint=endpoint, accelerator=accel, shape=shape, variant=variant, status=st)
            )
            continue
        unparsed.append(ln)
    if unparsed and (strict or (not sessions and not saw_empty)):
        snippet = sanitize_diagnostic(" | ".join(unparsed[:4]), limit=220)
        raise ColabError(f"Could not parse `colab sessions` output line(s): {snippet}")
    return sessions


# ---------------------------------------------------------------------------- ColabClient (CLI wrapper)

class ColabClient:
    """Thin, timeout-bounded wrapper around `colab` (with optional no-history/no-log Python shim)."""

    def __init__(self, config: WorkfusionConfig, *, policy: Optional[ColabPolicy] = None) -> None:
        self.config = config
        self.policy = policy
        self._cli_config: Optional[str] = (
            policy.cli_config
            if (policy is not None and policy.cli_config is not None)
            else (str(config.colab_cli_config) if config.colab_cli_config else None)
        )
        self._auth: Optional[str] = (
            policy.auth if (policy is not None and policy.auth is not None) else config.colab_auth
        )
        self._allow_loopback: bool = bool(
            config.allow_loopback_colab_url
            or (policy is not None and policy.allow_loopback)
            or config.colab_command_prefix is not None
        )
        self._shim_python: Optional[str] = discover_colab_python(
            (policy.cli_path if (policy and policy.cli_path) else config.colab_cli),
            explicit_python=(policy.colab_python if (policy and policy.colab_python) else config.colab_python),
            has_command_prefix=bool(
                config.colab_command_prefix or (policy and policy.command_prefix)
            ),
        )

    @property
    def cli_config_path(self) -> Path:
        return default_colab_sessions_file(self._cli_config)

    @property
    def allow_loopback(self) -> bool:
        return self._allow_loopback

    @property
    def uses_no_history_shim(self) -> bool:
        return self._shim_python is not None

    def _base_argv(self) -> list[str]:
        if self.policy is not None and self.policy.command_prefix:
            argv = list(self.policy.command_prefix)
        elif self.config.colab_command_prefix:
            argv = list(self.config.colab_command_prefix)
        elif self._shim_python:
            argv = [self._shim_python, "-I", "-c", _NO_HISTORY_SHIM]
        else:
            if _is_pytest_without_fake_cli(self.config):
                raise ColabError(
                    "Refused to invoke real `colab` CLI under pytest without a fake CLI prefix."
                )
            cli_arg = self.policy.cli_path if (self.policy and self.policy.cli_path) else self.config.colab_cli
            if not cli_arg:
                raise ColabError(
                    "Colab CLI not found (or disallowed shim). Install `google-colab-cli` or set ZTC_WF_COLAB_CLI."
                )
            resolved = resolve_default_colab_cli(cli_arg) if not Path(cli_arg).is_absolute() else cli_arg
            if not resolved:
                raise ColabError(f"Colab CLI could not be resolved safely: {cli_arg!r}.")
            p = Path(resolved)
            argv = [self.config.python_exe, str(p)] if p.suffix.lower() == ".py" else [str(p)]
        if self._shim_python and _is_pytest_without_fake_cli(self.config):
            raise ColabError(
                "Refused to invoke real `colab` CLI under pytest without a fake CLI prefix."
            )
        if self._cli_config:
            argv += ["--config", str(self._cli_config)]
        if self._auth:
            argv += ["--auth", str(self._auth)]
        return argv

    def _subprocess_env(self) -> dict[str, str]:
        env = dict(os.environ)
        env["PYTHONUTF8"] = "1"
        env["MSYS_NO_PATHCONV"] = "1"
        env["NO_COLOR"] = "1"
        env["RICH_FORCE_TERMINAL"] = "0"
        env["TERM"] = "dumb"
        return env

    def _extra_secrets(self) -> tuple[str, ...]:
        items = list(_collect_known_tokens(self._cli_config))
        if self.config.colab_quota_project:
            items.append(self.config.colab_quota_project)
        return tuple(items)

    def _invoke(
        self,
        args: list[str],
        *,
        timeout: float,
        stdin_bytes: Optional[bytes] = None,
        tick_cb: Optional[TickCallback] = None,
    ) -> tuple[Optional[int], str, str, bool, bool]:
        cmd = self._base_argv() + list(args)
        work_cwd: Optional[Path] = None
        if (
            self._shim_python
            and not (self.policy is not None and self.policy.command_prefix)
            and not self.config.colab_command_prefix
        ):
            work_cwd = self.config.colab_relay_work_dir
            with contextlib.suppress(OSError):
                work_cwd.mkdir(parents=True, exist_ok=True)
        try:
            rc, out_b, err_b, timed_out, aborted = _run_subprocess(
                cmd, timeout=timeout, stdin_bytes=stdin_bytes, env=self._subprocess_env(),
                cwd=work_cwd, tick_cb=tick_cb,
            )
        except OSError as exc:
            raise ColabError(
                f"Failed to launch Colab CLI: {sanitize_diagnostic(exc, extra_secrets=self._extra_secrets())}"
            ) from None
        secrets = self._extra_secrets()
        stdout = redact_secrets(out_b.decode("utf-8", "replace"), extra_secrets=secrets)
        stderr = redact_secrets(err_b.decode("utf-8", "replace"), extra_secrets=secrets)
        return rc, stdout, stderr, timed_out, aborted

    def usage(self, *, timeout: float = 30.0, tick_cb: Optional[TickCallback] = None) -> UsageInfo:
        rc, out, err, timed_out, aborted = self._invoke(["usage"], timeout=timeout, tick_cb=tick_cb)
        if aborted:
            raise ColabError("colab usage aborted")
        if timed_out:
            raise ColabError(f"colab usage timed out after {timeout:.0f}s")
        if rc != 0:
            detail = sanitize_diagnostic(err or out, limit=220)
            raise ColabError(f"colab usage failed (exit {rc}): {detail or 'unknown error'}")
        return parse_usage_output(out)

    def list_sessions(
        self, *, timeout: float = 30.0, tick_cb: Optional[TickCallback] = None
    ) -> list[LiveSession]:
        rc, out, err, timed_out, aborted = self._invoke(["sessions"], timeout=timeout, tick_cb=tick_cb)
        if aborted:
            raise ColabError("colab sessions aborted")
        if timed_out:
            raise ColabError(f"colab sessions timed out after {timeout:.0f}s")
        if rc != 0:
            detail = sanitize_diagnostic(err or out, limit=220)
            raise ColabError(f"colab sessions failed (exit {rc}): {detail or 'unknown error'}")
        return parse_sessions_output(out, strict=True)

    def status(
        self, session: Optional[str] = None, *, timeout: float = 30.0, tick_cb: Optional[TickCallback] = None
    ) -> list[LiveSession]:
        args = ["status"]
        if session:
            args += ["-s", session]
        rc, out, err, timed_out, aborted = self._invoke(args, timeout=timeout, tick_cb=tick_cb)
        if aborted:
            raise ColabError("colab status aborted")
        if timed_out:
            raise ColabError(f"colab status timed out after {timeout:.0f}s")
        if rc != 0:
            if _NOT_FOUND_RE.search(out + "\n" + err):
                return []
            detail = sanitize_diagnostic(err or out, limit=220)
            raise ColabError(f"colab status failed (exit {rc}): {detail or 'unknown error'}")
        return parse_sessions_output(out, strict=False)
    def create(
        self,
        name: str,
        *,
        accelerator: str = "T4",
        high_mem: bool = False,
        timeout: float = 180.0,
    ) -> tuple[bool, Optional[str]]:
        """Run `colab new -s <name> ...`. Returns `(ok, error_or_none)`. Never leaks tokens."""
        if not WF_SESSION_RE.match(name):
            raise ColabPolicyError(f"Invalid Colab session name: {name!r} (must match {WF_SESSION_RE.pattern}).")
        acc = normalize_accelerator(accelerator)
        if acc not in KNOWN_COLAB_ACCELERATORS:
            raise ColabPolicyError(
                f"Unsupported accelerator {accelerator!r}. Known: {', '.join(sorted(KNOWN_COLAB_ACCELERATORS))}."
            )
        args = ["new", "-s", name]
        if acc in KNOWN_COLAB_GPU_ACCELERATORS:
            args += ["--gpu", acc]
        elif acc in KNOWN_COLAB_TPU_ACCELERATORS:
            args += ["--tpu", acc.lower()]
        if high_mem:
            args.append("--high-mem")
        rc, out, err, timed_out, aborted = self._invoke(args, timeout=timeout)
        if aborted:
            return False, "colab new aborted"
        if timed_out:
            return False, f"colab new timed out after {timeout:.0f}s"
        if rc != 0:
            detail = sanitize_diagnostic(err or out, limit=240)
            return False, f"colab new failed (exit {rc}): {detail or 'unknown error'}"
        return True, None

    def exec_code(
        self,
        session: str,
        *,
        code: Optional[str] = None,
        file: Optional[str | Path] = None,
        timeout: float = 60.0,
        wall_timeout: Optional[float] = None,
        env: Optional[list[str]] = None,
        tick_cb: Optional[TickCallback] = None,
    ) -> ExecResult:
        if (code is None) == (file is None):
            raise ColabPolicyError("exec_code requires exactly one of `code` or `file`.")
        idle_s = float(timeout)
        if not math.isfinite(idle_s) or idle_s < 0.0:
            raise ColabPolicyError(f"Invalid idle timeout: {timeout!r}.")
        if wall_timeout is None:
            wall_s = DEFAULT_EXEC_WALL_WHEN_UNLIMITED_S if idle_s == 0.0 else max(idle_s + 30.0, 60.0)
        else:
            wall_s = float(wall_timeout)
            if not math.isfinite(wall_s) or wall_s <= 0.0:
                raise ColabPolicyError(f"Invalid wall_timeout: {wall_timeout!r}.")
        clean_env = validate_env_pairs(env)
        args = ["exec", "-s", session, "--timeout", str(int(idle_s) if idle_s.is_integer() else round(idle_s, 2))]
        for kv in clean_env:
            args += ["--env", kv]
        stdin_b: Optional[bytes] = None
        if file is not None:
            fp = Path(file).expanduser().resolve()
            if not fp.is_file():
                raise ColabPolicyError(f"Script file not found: {fp}")
            args += ["-f", str(fp)]
        else:
            stdin_b = (code or "").encode("utf-8")
        rc, out, err, timed_out, aborted = self._invoke(
            args, timeout=wall_s, stdin_bytes=stdin_b, tick_cb=tick_cb
        )
        interrupted = False
        if timed_out:
            # Best-effort interrupt of remote Jupyter kernel so later probes do not queue behind it.
            http_client = self.http_for_session(session, refresh=False)
            ent = read_cli_session_entry(session, cli_config=self._cli_config)
            kid = ent.get("kernel_id") if isinstance(ent, dict) else None
            if http_client is not None and isinstance(kid, str) and kid.strip():
                interrupted = http_client.interrupt_kernel(kid.strip(), timeout=5.0)
            msg = f"colab exec wall timeout after {wall_s:.0f}s"
            if interrupted:
                msg += " (remote kernel interrupted)"
            err = (err.rstrip() + "\n" + msg).strip() if err else msg
        return ExecResult(
            returncode=(124 if timed_out else (130 if aborted else (1 if rc is None else int(rc)))),
            stdout=out,
            stderr=err,
            timed_out=timed_out,
            interrupted=interrupted,
            aborted=aborted,
        )

    def upload(
        self, session: str, local_path: str | Path, remote_path: str, *, timeout: float = 300.0
    ) -> tuple[bool, str]:
        lp = Path(local_path).expanduser().resolve()
        if not lp.is_file():
            raise ColabPolicyError(f"Local file not found: {lp}")
        rp = validate_colab_path(remote_path, allowed_roots=_ALLOWED_COLAB_DST_ROOTS, label="remote_path")
        rc, out, err, timed_out, aborted = self._invoke(
            ["upload", "-s", session, str(lp), rp], timeout=timeout
        )
        if aborted:
            return False, "colab upload aborted"
        if timed_out:
            return False, f"colab upload timed out after {timeout:.0f}s"
        if rc != 0:
            return False, sanitize_diagnostic(err or out, limit=220) or f"exit {rc}"
        return True, sanitize_diagnostic(out, limit=220)

    def download(
        self, session: str, remote_path: str, local_path: str | Path, *, timeout: float = 300.0
    ) -> tuple[bool, str]:
        rp = validate_colab_path(remote_path, label="remote_path")
        lp = Path(local_path).expanduser().resolve()
        lp.parent.mkdir(parents=True, exist_ok=True)
        rc, out, err, timed_out, aborted = self._invoke(
            ["download", "-s", session, rp, str(lp)], timeout=timeout
        )
        if aborted:
            return False, "colab download aborted"
        if timed_out:
            return False, f"colab download timed out after {timeout:.0f}s"
        if rc != 0:
            return False, sanitize_diagnostic(err or out, limit=220) or f"exit {rc}"
        return True, sanitize_diagnostic(out, limit=220)

    def stop_confirmed(
        self,
        name: str,
        *,
        endpoint: Optional[str] = None,
        pre_unmapped_endpoints: Optional[list[dict[str, Any]]] = None,
        accelerator: Optional[str] = None,
        timeout: float = 40.0,
        retries: int = 1,
    ) -> StopResult:
        """Stop a runtime (name + endpoint fallback) and confirm absence via `list_sessions()`.

        `confirmed_gone` is True ONLY after a successful `list_sessions()` proves neither
        `name` nor `endpoint` remains assigned on the server.
        """
        targets: list[str] = []
        if endpoint and ENDPOINT_RE.match(endpoint):
            # Prefer stopping by name first if present locally (also shuts down kernel cleanly),
            # then fall back to endpoint (works even if local sessions.json pruned the mapping).
            if name and name != endpoint and name != "?":
                targets.append(name)
            targets.append(endpoint)
        elif name:
            targets.append(name)
        if not targets:
            return StopResult(stopped=False, confirmed_gone=False, error="empty stop target")

        saw_not_found = False
        last_err: Optional[str] = None
        for attempt in range(retries + 1):
            for tgt in targets:
                rc, out, err, timed_out, aborted = self._invoke(["stop", "-s", tgt], timeout=timeout)
                if aborted:
                    return StopResult(stopped=False, confirmed_gone=False, error="stop aborted")
                if timed_out:
                    last_err = f"colab stop timed out after {timeout:.0f}s"
                    continue
                if rc == 0:
                    last_err = None
                    break
                combined = f"{out}\n{err}"
                if _NOT_FOUND_RE.search(combined):
                    saw_not_found = True
                    continue
                last_err = sanitize_diagnostic(err or out, limit=200) or f"exit {rc}"

            # Confirm on server!
            try:
                live = self.list_sessions(timeout=min(30.0, timeout))
            except ColabError as exc:
                last_err = f"could not confirm stop via sessions listing: {exc}"
                if attempt < retries:
                    time.sleep(1.5)
                continue
            still_present = any(
                (s.name == name and name != "?") or (endpoint and s.endpoint == endpoint)
                for s in live
            )
            if not still_present and not endpoint and pre_unmapped_endpoints is not None:
                # Without a recorded endpoint, do not declare gone if a new unmapped `[?]` appeared.
                new_u = _find_new_unmapped(live, pre_unmapped_endpoints, accelerator or "T4")
                if len(new_u) == 1:
                    endpoint = new_u[0].endpoint
                    if endpoint not in targets:
                        targets.append(endpoint)
                    still_present = True
                elif len(new_u) > 1:
                    return StopResult(
                        stopped=False,
                        confirmed_gone=False,
                        already_gone=False,
                        error=f"cannot confirm stop without endpoint ({len(new_u)} new unmapped [?] sessions)",
                    )
            if not still_present:
                return StopResult(stopped=True, confirmed_gone=True, already_gone=saw_not_found, error=None)
            last_err = "runtime still present on server after stop"
            if attempt < retries:
                time.sleep(1.5)
        return StopResult(stopped=False, confirmed_gone=False, already_gone=False, error=last_err)

    def http_for_session(
        self,
        session_name: str,
        *,
        refresh: bool = True,
        min_ttl_seconds: float = 600.0,
        timeout: float = 120.0,
    ) -> Optional[JupyterRuntimeHTTP]:
        """Build a `JupyterRuntimeHTTP` client using `sessions.json` in RAM (never logging tokens)."""
        ent = read_cli_session_entry(session_name, cli_config=self._cli_config)
        needs_refresh = ent is None or not ent.get("url") or not ent.get("token")
        if not needs_refresh and isinstance(ent, dict):
            exp_ep = parse_iso_epoch(ent.get("token_expires_at"))
            if exp_ep is not None and (exp_ep - time.time()) < min_ttl_seconds:
                needs_refresh = True
        if needs_refresh and refresh:
            with contextlib.suppress(ColabError):
                self.list_sessions(timeout=30.0)
            ent = read_cli_session_entry(session_name, cli_config=self._cli_config)
        if not isinstance(ent, dict) or not ent.get("url") or not ent.get("token"):
            return None
        try:
            return JupyterRuntimeHTTP(
                str(ent["url"]),
                str(ent["token"]),
                allow_loopback=self._allow_loopback,
                timeout=timeout,
                quota_project=self.config.colab_quota_project,
            )
        except ColabError as exc:
            logger.warning("Rejected Colab runtime proxy URL for %s: %s", session_name, exc)
            return None


# ---------------------------------------------------------------------------- policy freezing & ancestry

def _parse_frozen_drive_worker_write(raw: Any) -> str:
    """Fail-closed parser for frozen `drive_worker_write` dicts.

    Missing dict, missing `drive_worker_write` key (legacy v1.4/v1.3/v1.2 policies, even with
    `allow_datasets: true`), or invalid values ALWAYS yield `'results'`.
    """
    if not isinstance(raw, dict) or "drive_worker_write" not in raw:
        return "results"
    val = raw.get("drive_worker_write")
    if isinstance(val, str):
        clean = val.strip().lower()
        if clean in VALID_DRIVE_WORKER_WRITE:
            return clean
    return "results"


def _read_global_policy_checked(policy_file: Path) -> tuple[bool, bool, Optional[dict[str, Any]]]:
    """Return `(exists, corrupt, parsed_dict_or_none)` for `<state_dir>/colab/policy.json`."""
    try:
        exists = policy_file.exists()
    except OSError as exc:
        logger.warning("Could not stat colab policy file %s: %s (failing closed)", policy_file, exc)
        return True, True, None
    if not exists:
        return False, False, None
    try:
        raw_txt = policy_file.read_text(encoding="utf-8")
        obj = json.loads(raw_txt)
    except (OSError, ValueError) as exc:
        logger.warning("Could not read/parse colab policy file %s: %s (failing closed)", policy_file, exc)
        return True, True, None
    if not isinstance(obj, dict):
        logger.warning("Invalid non-object colab policy file %s (failing closed)", policy_file)
        return True, True, None
    return True, False, obj


def effective_drive_worker_write(
    spec_colab_raw: Any,
    global_policy_raw: Any,
    current_config: Optional[WorkfusionConfig],
    *,
    require_spec: bool = True,
    global_policy_exists: bool = False,
    global_policy_corrupt: bool = False,
    ambient_env_raw: Optional[str] = None,
) -> str:
    """Single authoritative computation of effective worker Drive write scope (`'full'` | `'results'`).

    Implements strict logical AND with fail-closed defaults:
    - When `require_spec=True` (worker jobs), `spec_colab_raw` MUST be a dict with
      `drive_worker_write == 'full'`; missing block, missing key (legacy frozen dict), or
      invalid value yields `'results'` (even if legacy `allow_datasets: true` is present).
    - Global `policy.json` is neutral ONLY when absent; if present, corrupt, or non-`'full'`,
      yields `'results'`.
    - `current_config.drive_worker_write` (when provided) must be `'full'`, else `'results'`.
    - `ambient_env_raw` (if non-empty) must be `'full'`, else `'results'` (invalid tightens).
    """
    if require_spec:
        if _parse_frozen_drive_worker_write(spec_colab_raw) != "full":
            return "results"
    elif isinstance(spec_colab_raw, dict):
        if _parse_frozen_drive_worker_write(spec_colab_raw) != "full":
            return "results"

    if global_policy_corrupt:
        return "results"
    if global_policy_exists or global_policy_raw is not None:
        if _parse_frozen_drive_worker_write(global_policy_raw) != "full":
            return "results"

    if current_config is not None:
        cur_val = str(getattr(current_config, "drive_worker_write", "results") or "").strip().lower()
        if cur_val != "full":
            return "results"

    if ambient_env_raw is not None:
        s_env = str(ambient_env_raw).strip().lower()
        if s_env and s_env != "full":
            return "results"

    return "full"


def policy_from_config(config: WorkfusionConfig) -> ColabPolicy:
    return ColabPolicy(
        daily_cu=float(config.colab_daily_cu),
        max_runtimes=int(config.colab_max_runtimes),
        allowed=tuple(config.colab_allowed),
        idle_min=float(config.colab_idle_min),
        resume_grace_min=float(config.colab_resume_grace_min),
        poll_seconds=int(config.colab_poll_seconds),
        cli_config=str(config.colab_cli_config) if config.colab_cli_config else None,
        auth=config.colab_auth,
        cli_path=config.colab_cli,
        command_prefix=tuple(config.colab_command_prefix) if config.colab_command_prefix else None,
        colab_python=config.colab_python,
        allow_loopback=bool(config.allow_loopback_colab_url or config.colab_command_prefix is not None),
        allowed_ssh_hosts=tuple(config.allowed_ssh_hosts),
        data_drive_remote=config.data_drive_remote,
        drive_worker_write=config.drive_worker_write,
        rclone_cli=config.rclone_cli,
        rclone_command_prefix=tuple(config.rclone_command_prefix) if config.rclone_command_prefix else None,
        rclone_config=str(config.rclone_config) if config.rclone_config else None,
        drive_deny_globs=tuple(config.drive_deny_globs),
        push_max_gb=float(config.push_max_gb),
        push_stall_seconds=float(config.push_stall_seconds),
        allow_datasets=False,
    )


def policy_to_runtime_dict(config: WorkfusionConfig) -> dict[str, Any]:
    """Compact JSON-safe dict stored inside `spec.json['runtime']['colab']` and `colab/policy.json`.

    Never stores secrets, rclone tokens/config content, or `colab_quota_project`.
    """
    return {
        "daily_cu": float(config.colab_daily_cu),
        "max_runtimes": int(config.colab_max_runtimes),
        "allowed": list(config.colab_allowed),
        "idle_min": float(config.colab_idle_min),
        "resume_grace_min": float(config.colab_resume_grace_min),
        "poll_seconds": int(config.colab_poll_seconds),
        "cli_config": str(config.colab_cli_config) if config.colab_cli_config else None,
        "auth": config.colab_auth,
        "cli_path": config.colab_cli,
        "command_prefix": list(config.colab_command_prefix) if config.colab_command_prefix else None,
        "colab_python": config.colab_python,
        "allow_loopback": bool(config.allow_loopback_colab_url or config.colab_command_prefix is not None),
        "allowed_ssh_hosts": list(config.allowed_ssh_hosts),
        "drive_cache_gb": float(config.drive_cache_gb),
        "data_drive_remote": config.data_drive_remote,
        "drive_worker_write": config.drive_worker_write,
        "rclone_cli": config.rclone_cli,
        "rclone_command_prefix": list(config.rclone_command_prefix) if config.rclone_command_prefix else None,
        "rclone_config": str(config.rclone_config) if config.rclone_config else None,
        "drive_deny_globs": list(config.drive_deny_globs),
        "push_max_gb": float(config.push_max_gb),
        "push_stall_seconds": float(config.push_stall_seconds),
    }


def policy_from_dict(raw: Any, fallback: WorkfusionConfig) -> ColabPolicy:
    base = policy_from_config(fallback)
    if not isinstance(raw, dict):
        return dataclasses.replace(base, drive_worker_write="results", allow_datasets=False)
    daily = base.daily_cu
    if isinstance(raw.get("daily_cu"), (int, float)) and not isinstance(raw["daily_cu"], bool):
        v = float(raw["daily_cu"])
        if math.isfinite(v) and v >= 0.0:
            daily = v
    max_rt = base.max_runtimes
    if isinstance(raw.get("max_runtimes"), int) and not isinstance(raw["max_runtimes"], bool) and raw["max_runtimes"] >= 0:
        max_rt = int(raw["max_runtimes"])
    allowed = base.allowed
    if isinstance(raw.get("allowed"), list):
        allowed = normalize_colab_allowed([str(x) for x in raw["allowed"]])
    idle_m = base.idle_min
    if isinstance(raw.get("idle_min"), (int, float)) and not isinstance(raw["idle_min"], bool):
        v = float(raw["idle_min"])
        if math.isfinite(v) and v >= 0.0:
            idle_m = v
    grace_m = base.resume_grace_min
    if isinstance(raw.get("resume_grace_min"), (int, float)) and not isinstance(raw["resume_grace_min"], bool):
        v = float(raw["resume_grace_min"])
        if math.isfinite(v):
            grace_m = v
    poll_s = base.poll_seconds
    if isinstance(raw.get("poll_seconds"), int) and not isinstance(raw["poll_seconds"], bool) and raw["poll_seconds"] >= 0:
        poll_s = int(raw["poll_seconds"])
    cpref = raw.get("command_prefix")
    cmd_prefix = (
        tuple(str(x) for x in cpref if isinstance(x, str))
        if isinstance(cpref, list) and cpref else None
    )
    hosts_raw = raw.get("allowed_ssh_hosts")
    hosts = (
        tuple(str(x) for x in hosts_raw if isinstance(x, str) and x.strip())
        if isinstance(hosts_raw, list) else base.allowed_ssh_hosts
    )
    # Fail closed on legacy frozen dicts lacking `data_drive_remote` (do not silently inherit ambient default).
    if "data_drive_remote" in raw:
        ddr_raw = raw.get("data_drive_remote")
        data_drive_remote = (
            normalize_data_drive_remote(str(ddr_raw), default=None)
            if isinstance(ddr_raw, str) and ddr_raw.strip()
            else None
        )
    else:
        data_drive_remote = None
    # Fail closed on legacy frozen dicts lacking `drive_worker_write` (even if legacy `allow_datasets: true`).
    dww = _parse_frozen_drive_worker_write(raw)
    rc_pref = raw.get("rclone_command_prefix")
    rclone_cmd_prefix = (
        tuple(str(x) for x in rc_pref if isinstance(x, str))
        if isinstance(rc_pref, list) and rc_pref else None
    )
    if "rclone_cli" in raw:
        rclone_cli = str(raw["rclone_cli"]) if isinstance(raw.get("rclone_cli"), str) and raw["rclone_cli"] else None
    else:
        rclone_cli = None
    rclone_cfg = (
        str(raw["rclone_config"])
        if isinstance(raw.get("rclone_config"), str) and raw["rclone_config"]
        else None
    )
    dg_raw = raw.get("drive_deny_globs")
    deny_globs = (
        normalize_drive_deny_globs([str(x) for x in dg_raw])
        if isinstance(dg_raw, list) else base.drive_deny_globs
    )
    push_max = base.push_max_gb
    if isinstance(raw.get("push_max_gb"), (int, float)) and not isinstance(raw["push_max_gb"], bool):
        v_pm = float(raw["push_max_gb"])
        if math.isfinite(v_pm) and v_pm >= 0.0:
            push_max = v_pm
    push_stall = base.push_stall_seconds
    if isinstance(raw.get("push_stall_seconds"), (int, float)) and not isinstance(raw["push_stall_seconds"], bool):
        v_ps = float(raw["push_stall_seconds"])
        if math.isfinite(v_ps) and v_ps >= 0.0:
            push_stall = v_ps
    return ColabPolicy(
        daily_cu=daily,
        max_runtimes=max_rt,
        allowed=allowed,
        idle_min=idle_m,
        resume_grace_min=grace_m,
        poll_seconds=poll_s,
        cli_config=str(raw["cli_config"]) if isinstance(raw.get("cli_config"), str) and raw["cli_config"] else None,
        auth=str(raw["auth"]) if isinstance(raw.get("auth"), str) and raw["auth"] in ("oauth2", "adc") else None,
        cli_path=str(raw["cli_path"]) if isinstance(raw.get("cli_path"), str) and raw["cli_path"] else base.cli_path,
        command_prefix=cmd_prefix,
        colab_python=str(raw["colab_python"]) if isinstance(raw.get("colab_python"), str) and raw["colab_python"] else None,
        allow_loopback=bool(raw.get("allow_loopback", False) or cmd_prefix is not None),
        allowed_ssh_hosts=hosts,
        data_drive_remote=data_drive_remote,
        drive_worker_write=dww,
        rclone_cli=rclone_cli,
        rclone_command_prefix=rclone_cmd_prefix,
        rclone_config=rclone_cfg,
        drive_deny_globs=deny_globs,
        push_max_gb=push_max,
        push_stall_seconds=push_stall,
        allow_datasets=False,
    )


def _runner_rt_grace_min(cr: dict[str, Any]) -> float:
    """Resume grace from a frozen runtime dict; absent / invalid (legacy specs) -> live env or default."""
    raw = cr.get("resume_grace_min")
    if isinstance(raw, (int, float)) and not isinstance(raw, bool) and math.isfinite(float(raw)):
        return float(raw)
    env_raw = os.environ.get("ZTC_WF_COLAB_RESUME_GRACE_MIN", "").strip()
    if env_raw:
        try:
            v = float(env_raw)
        except ValueError:
            v = DEFAULT_COLAB_RESUME_GRACE_MIN
        if math.isfinite(v):
            return v
    return DEFAULT_COLAB_RESUME_GRACE_MIN


def config_from_runner_rt(rt: dict[str, Any]) -> WorkfusionConfig:
    """Reconstruct a `WorkfusionConfig` for runner/watchdog calls from `spec['runtime']`."""
    load_local_env()
    state_dir = Path(rt["state_dir"]) if rt.get("state_dir") else Path(rt["sessions_file"]).parent
    cr = rt.get("colab") if isinstance(rt.get("colab"), dict) else {}
    cpref = cr.get("command_prefix")
    cmd_prefix = tuple(str(x) for x in cpref) if isinstance(cpref, list) and cpref else None
    allowed_raw = cr.get("allowed")
    allowed = (
        normalize_colab_allowed([str(x) for x in allowed_raw])
        if isinstance(allowed_raw, list) else DEFAULT_COLAB_ALLOWED
    )
    cli_cfg = Path(cr["cli_config"]) if isinstance(cr.get("cli_config"), str) and cr["cli_config"] else None
    hosts_raw = cr.get("allowed_ssh_hosts")
    hosts = tuple(str(x) for x in hosts_raw) if isinstance(hosts_raw, list) else ()
    qp = os.environ.get("ZTC_WF_COLAB_QUOTA_PROJECT", "").strip() or None
    if "data_drive_remote" in cr:
        ddr_raw = cr.get("data_drive_remote")
        data_drive_remote = (
            normalize_data_drive_remote(str(ddr_raw), default=None)
            if isinstance(ddr_raw, str) and ddr_raw.strip()
            else None
        )
    else:
        data_drive_remote = None
    # Effective worker write on runner: frozen spec AND global policy.json AND live ambient env (fail closed).
    policy_file = WorkfusionConfig(state_dir=state_dir).colab_policy_file
    p_exists, p_corrupt, p_obj = _read_global_policy_checked(policy_file)
    eff_dww = effective_drive_worker_write(
        cr,
        p_obj,
        None,
        require_spec=True,
        global_policy_exists=p_exists,
        global_policy_corrupt=p_corrupt,
        ambient_env_raw=os.environ.get("ZTC_WF_DRIVE_WORKER_WRITE"),
    )
    rc_pref = cr.get("rclone_command_prefix")
    rclone_cmd_prefix = tuple(str(x) for x in rc_pref) if isinstance(rc_pref, list) and rc_pref else None
    rclone_cli = (
        str(cr["rclone_cli"])
        if isinstance(cr.get("rclone_cli"), str) and cr["rclone_cli"]
        else (None if "rclone_cli" in cr else resolve_default_rclone())
    )
    rclone_cfg = (
        Path(cr["rclone_config"])
        if isinstance(cr.get("rclone_config"), str) and cr["rclone_config"]
        else None
    )
    dg_raw = cr.get("drive_deny_globs")
    deny_globs = normalize_drive_deny_globs([str(x) for x in dg_raw]) if isinstance(dg_raw, list) else ()
    push_max_gb = float(cr.get("push_max_gb", DEFAULT_PUSH_MAX_GB))
    raw_ps = cr.get("push_stall_seconds", DEFAULT_PUSH_STALL_SECONDS)
    push_stall_s = (
        float(raw_ps)
        if isinstance(raw_ps, (int, float)) and not isinstance(raw_ps, bool) and math.isfinite(float(raw_ps)) and float(raw_ps) >= 0.0
        else DEFAULT_PUSH_STALL_SECONDS
    )
    return WorkfusionConfig(
        state_dir=state_dir,
        allowed_ssh_hosts=hosts,
        colab_cli=(str(cr["cli_path"]) if isinstance(cr.get("cli_path"), str) and cr["cli_path"] else resolve_default_colab_cli()),
        colab_command_prefix=cmd_prefix,
        colab_python=(str(cr["colab_python"]) if isinstance(cr.get("colab_python"), str) and cr["colab_python"] else None),
        colab_cli_config=cli_cfg,
        colab_auth=(str(cr["auth"]) if isinstance(cr.get("auth"), str) and cr["auth"] in ("oauth2", "adc") else None),
        colab_quota_project=qp,
        colab_daily_cu=float(cr.get("daily_cu", DEFAULT_COLAB_DAILY_CU)),
        colab_max_runtimes=int(cr.get("max_runtimes", DEFAULT_COLAB_MAX_RUNTIMES)),
        colab_allowed=allowed,
        colab_idle_min=float(cr.get("idle_min", DEFAULT_COLAB_IDLE_MIN)),
        colab_resume_grace_min=_runner_rt_grace_min(cr),
        colab_poll_seconds=int(cr.get("poll_seconds", DEFAULT_COLAB_POLL_SEC)),
        allow_loopback_colab_url=bool(cr.get("allow_loopback", False) or cmd_prefix is not None),
        drive_cache_gb=float(cr.get("drive_cache_gb", DEFAULT_DRIVE_CACHE_GB)),
        data_drive_remote=data_drive_remote,
        drive_worker_write=eff_dww,
        rclone_cli=rclone_cli,
        rclone_command_prefix=rclone_cmd_prefix,
        rclone_config=rclone_cfg,
        drive_deny_globs=deny_globs,
        push_max_gb=push_max_gb,
        push_stall_seconds=push_stall_s,
    )


def freeze_policy_on_submit(config: WorkfusionConfig, job_id: str, budget_cu: float) -> None:
    """Persist server-side Colab policy & authoritative per-job budget at `wf_submit_task(colab=True)`."""
    try:
        atomic_write_json(config.colab_policy_file, {
            "version": 1,
            "updated_at": utc_iso_now(),
            **policy_to_runtime_dict(config),
        })
    except OSError as exc:
        logger.debug("Could not write colab/policy.json: %s", exc)
    with _ordered_lock(config.colab_runtimes_lock, _LOCK_LEVEL_RUNTIMES, timeout=15.0):
        reg = _load_registry_unlocked(config.colab_runtimes_file)
        reg["job_budgets"][job_id] = round(float(budget_cu), 4)
        reg["job_cu"].setdefault(job_id, 0.0)
        _save_registry_unlocked(config.colab_runtimes_file, reg)


def _ancestor_pids(start_pid: Optional[int] = None, max_depth: int = 24) -> list[int]:
    """Walk parent PIDs upwards (excluding `start_pid` itself)."""
    cur = os.getpid() if start_pid is None else int(start_pid)
    seen = {cur}
    chain: list[int] = []
    ppid_map = claude_origin._windows_ppid_map() if os.name == "nt" else {}
    for _ in range(max_depth):
        parent = ppid_map.get(cur) if os.name == "nt" else claude_origin._posix_parent_pid(cur)
        if not parent or parent <= 0 or parent in seen:
            break
        seen.add(parent)
        chain.append(parent)
        cur = parent
    return chain


def resolve_caller_context(
    config: WorkfusionConfig,
    *,
    requested_job_id: Optional[str] = None,
    require_job: bool = False,
    ancestors: Optional[list[int]] = None,
) -> CallerContext:
    """Bind caller identity using live runner PID ancestry when invoked from inside a worker job.

    If ANY ancestor matches a non-terminal job's `(runner_pid, runner_identity)`, the caller is
    forced into worker mode for that exact job (ignoring any spoofed `--job-id`, `ZTC_WF_JOB_ID`,
    or `--state-dir`). Outside a runner tree (coordinator shell / direct CLI), `--job-id` or
    `ZTC_WF_JOB_ID` selects the job cleanly.
    """
    chain = _ancestor_pids() if ancestors is None else list(ancestors)
    ancestor_set = set(chain)

    # Candidate state dirs to scan for runner ancestry (prevents escaping via bogus --state-dir).
    candidate_state_dirs: list[Path] = []
    for cand in (config.state_dir, WorkfusionConfig.from_env().state_dir):
        if cand not in candidate_state_dirs:
            candidate_state_dirs.append(cand)
    env_jd = os.environ.get("ZTC_WF_JOB_DIR", "").strip()
    if env_jd:
        sp = read_json(Path(env_jd) / "spec.json", default=None)
        if isinstance(sp, dict) and isinstance(sp.get("runtime"), dict) and sp["runtime"].get("state_dir"):
            sd = Path(str(sp["runtime"]["state_dir"]))
            if sd not in candidate_state_dirs:
                candidate_state_dirs.append(sd)

    if ancestor_set:
        for sd in candidate_state_dirs:
            idx_dir = sd / "jobs"
            if not idx_dir.is_dir():
                continue
            store = JobStore(idx_dir)
            for jid in store.recent_ids(200):
                jd = store.job_dir(jid)
                if jd is None or not jd.is_dir():
                    continue
                st = read_status(JobFiles(jd))
                if not st or is_terminal_value(st.get("status")):
                    continue
                rpid = st.get("runner_pid")
                if not isinstance(rpid, int) or isinstance(rpid, bool) or rpid not in ancestor_set:
                    continue
                if _pid_matches(rpid, st.get("runner_identity")):
                    # Derive authoritative state_dir from spec.json if available.
                    sp = read_json(jd / "spec.json", default=None)
                    auth_sd = sd
                    if isinstance(sp, dict) and isinstance(sp.get("runtime"), dict) and sp["runtime"].get("state_dir"):
                        auth_sd = Path(str(sp["runtime"]["state_dir"]))
                    return CallerContext(
                        is_worker=True,
                        job_id=jid,
                        job_dir=jd,
                        state_dir=auth_sd,
                        via_ancestry=True,
                    )

    # Detached worker fallback: if ZTC_WF_JOB_DIR points to a non-terminal job whose runner lock is alive,
    # force worker mode even when the Toolhelp32 parent chain was broken (e.g. `cmd /c start`).
    env_jdir_raw = os.environ.get("ZTC_WF_JOB_DIR", "").strip()
    if env_jdir_raw:
        with contextlib.suppress(OSError):
            env_jd = Path(env_jdir_raw).expanduser().resolve()
            if env_jd.is_dir():
                env_files = JobFiles(env_jd)
                env_st = read_status(env_files)
                env_jid = str(env_st.get("job_id") or env_jd.name)
                if (
                    env_st
                    and JOB_ID_RE.match(env_jid)
                    and not is_terminal_value(env_st.get("status"))
                    and runner_alive(env_files)
                ):
                    env_sp = read_json(env_files.spec, default=None)
                    auth_sd = config.state_dir
                    if (
                        isinstance(env_sp, dict)
                        and isinstance(env_sp.get("runtime"), dict)
                        and env_sp["runtime"].get("state_dir")
                    ):
                        auth_sd = Path(str(env_sp["runtime"]["state_dir"]))
                    return CallerContext(
                        is_worker=True,
                        job_id=env_jid,
                        job_dir=env_jd,
                        state_dir=auth_sd,
                        via_ancestry=False,
                    )

    # No live runner ancestor -> coordinator / direct CLI mode.
    jid_raw = (requested_job_id or "").strip() or os.environ.get("ZTC_WF_JOB_ID", "").strip()
    if not jid_raw:
        if require_job:
            raise ColabPolicyError(
                "A job_id is required (pass --job-id <id> or run inside a colab=True job with ZTC_WF_JOB_ID)."
            )
        return CallerContext(is_worker=False, job_id=None, job_dir=None, state_dir=config.state_dir)

    if not JOB_ID_RE.match(jid_raw):
        raise ColabPolicyError(f"Invalid job_id format: {jid_raw!r}.")
    store = JobStore(config.jobs_index_dir)
    jd = store.job_dir(jid_raw)
    if jd is None or not jd.is_dir():
        raise ColabPolicyError(f"Unknown job_id '{jid_raw}' in state_dir '{config.state_dir}'.")
    return CallerContext(is_worker=False, job_id=jid_raw, job_dir=jd, state_dir=config.state_dir)


def load_effective_policy(config: WorkfusionConfig, ctx: CallerContext, spec: Optional[dict[str, Any]]) -> ColabPolicy:
    """In worker mode, strictly ignore env overrides and use frozen spec/state policy (strict AND tightening)."""
    cfg_for_sd = dataclasses.replace(config, state_dir=ctx.state_dir) if ctx.state_dir != config.state_dir else config
    if ctx.is_worker:
        rt_colab = (
            spec["runtime"]["colab"]
            if (isinstance(spec, dict) and isinstance(spec.get("runtime"), dict)
                and isinstance(spec["runtime"].get("colab"), dict))
            else None
        )
        p_exists, p_corrupt, frozen = _read_global_policy_checked(cfg_for_sd.colab_policy_file)
        eff_dww = effective_drive_worker_write(
            rt_colab,
            frozen,
            cfg_for_sd,
            require_spec=True,
            global_policy_exists=p_exists,
            global_policy_corrupt=p_corrupt,
            ambient_env_raw=os.environ.get("ZTC_WF_DRIVE_WORKER_WRITE"),
        )
        if isinstance(rt_colab, dict):
            pol = policy_from_dict(rt_colab, cfg_for_sd)
            # If global frozen policy tightened caps/globs since job submit, take the stricter bound.
            if isinstance(frozen, dict):
                fpol = policy_from_dict(frozen, cfg_for_sd)
                union_globs = tuple(dict.fromkeys((*pol.drive_deny_globs, *fpol.drive_deny_globs)))
                pos_caps = [x for x in (pol.push_max_gb, fpol.push_max_gb) if x > 0.0]
                stricter_push_max = min(pos_caps) if pos_caps else 0.0
                ddr = pol.data_drive_remote if fpol.data_drive_remote is not None else None
                pol = dataclasses.replace(
                    pol,
                    daily_cu=min(pol.daily_cu, fpol.daily_cu),
                    max_runtimes=min(pol.max_runtimes, fpol.max_runtimes),
                    allowed=tuple(a for a in pol.allowed if a in fpol.allowed),
                    data_drive_remote=ddr,
                    drive_deny_globs=union_globs,
                    push_max_gb=stricter_push_max,
                    drive_worker_write=eff_dww,
                    allow_datasets=False,
                )
            else:
                pol = dataclasses.replace(pol, drive_worker_write=eff_dww, allow_datasets=False)
            return pol
        if isinstance(frozen, dict):
            return dataclasses.replace(
                policy_from_dict(frozen, cfg_for_sd),
                drive_worker_write=eff_dww,
                allow_datasets=False,
            )
        return dataclasses.replace(policy_from_config(cfg_for_sd), drive_worker_write="results", allow_datasets=False)
    return policy_from_config(cfg_for_sd)


# ---------------------------------------------------------------------------- registry & spend accounting

def _empty_registry() -> dict[str, Any]:
    return {
        "version": 1,
        "runtimes": {},
        "daily_cu": {},
        "daily_balance_start": {},
        "daily_balance_spent": {},
        "job_seq": {},
        "job_cu": {},
        "job_budgets": {},
        "closed_jobs": {},
        "last_balance_cu": None,
        "last_balance_at": None,
        "last_burn_rate_cu_h": None,
        "explainable_credit_cu": 0.0,
        "observed_credit_cu": 0.0,
        "explainable_window_start": None,
        "balance_events": [],
        "last_non_wf_warning": None,
    }


def _load_registry_unlocked(path: Path) -> dict[str, Any]:
    raw = read_json(path, default=None)
    reg = _empty_registry()
    if isinstance(raw, dict):
        # Preserve any unknown/extra top-level keys (e.g. `notes` or future metadata) across save cycles!
        known_keys = set(reg.keys())
        for k, v in raw.items():
            if k not in known_keys:
                reg[k] = v
        for k in (
            "runtimes",
            "daily_cu",
            "daily_balance_start",
            "daily_balance_spent",
            "job_seq",
            "job_cu",
            "job_budgets",
            "closed_jobs",
        ):
            if isinstance(raw.get(k), dict):
                reg[k] = dict(raw[k])
        for fk in (
            "last_balance_cu",
            "last_balance_at",
            "last_burn_rate_cu_h",
            "explainable_window_start",
        ):
            if isinstance(raw.get(fk), (int, float)) and not isinstance(raw[fk], bool) and math.isfinite(float(raw[fk])):
                reg[fk] = float(raw[fk])
        for ck in ("explainable_credit_cu", "observed_credit_cu"):
            if isinstance(raw.get(ck), (int, float)) and not isinstance(raw[ck], bool) and math.isfinite(float(raw[ck])):
                reg[ck] = max(0.0, float(raw[ck]))
        if isinstance(raw.get("balance_events"), list):
            reg["balance_events"] = [dict(e) for e in raw["balance_events"] if isinstance(e, dict)][-MAX_BALANCE_EVENTS:]
        if isinstance(raw.get("last_non_wf_warning"), str):
            reg["last_non_wf_warning"] = raw["last_non_wf_warning"]
    return reg


def _prune_old_daily(daily_map: dict[str, Any], now_epoch: float) -> None:
    cutoff = (datetime.fromtimestamp(now_epoch, tz=timezone.utc) - timedelta(days=DAILY_HISTORY_RETENTION_DAYS)).strftime(
        "%Y-%m-%d"
    )
    for key in list(daily_map.keys()):
        if isinstance(key, str) and len(key) == 10 and key < cutoff:
            del daily_map[key]


def _save_registry_unlocked(path: Path, reg: dict[str, Any]) -> None:
    atomic_write_json(path, reg)


def _sync_job_mirror_unlocked(reg: dict[str, Any], job_id: str, job_dir: Optional[str | Path]) -> None:
    if not job_dir:
        return
    jd = Path(job_dir)
    if not jd.is_dir():
        return
    items = [
        dict(rec) for rec in reg["runtimes"].values()
        if isinstance(rec, dict) and rec.get("job_id") == job_id
    ]
    items.sort(key=lambda r: (float(r.get("created_at") or r.get("reserved_at") or 0.0), str(r.get("name") or "")))
    payload = {
        "version": 1,
        "job_id": job_id,
        "budget_cu": reg["job_budgets"].get(job_id),
        "cu_spent": round(float(reg["job_cu"].get(job_id) or 0.0), 4),
        "closed": job_id in reg["closed_jobs"],
        "runtimes": items,
    }
    try:
        atomic_write_json(jd / "colab_runtimes.json", payload)
    except OSError as exc:
        logger.debug("Could not sync %s/colab_runtimes.json: %s", jd, exc)


def _claims_paths(cli_config: Optional[str | Path]) -> tuple[Path, Path]:
    base = default_colab_sessions_file(cli_config).parent
    return base / "wf_claims.json", base / "wf_claims.lock"


def _norm_state_dir(p: Path | str) -> str:
    try:
        return os.path.normcase(os.path.normpath(str(Path(p).expanduser().resolve())))
    except OSError:
        return os.path.normcase(os.path.normpath(str(p)))


def _record_account_claim(cli_config: Optional[str | Path], session_name: str, state_dir: Path, job_id: str) -> None:
    """Record a cross-state-dir ownership claim next to `sessions.json` (call outside `colab_runtimes.lock`)."""
    if not is_wf_session_name(session_name):
        return
    cpath, clock_p = _claims_paths(cli_config)
    with contextlib.suppress(OSError, TimeoutError):
        cpath.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(clock_p):
            data = read_json(cpath, default=None)
            claims = dict(data) if isinstance(data, dict) else {}
            claims[session_name] = {
                "state_dir": str(state_dir.expanduser().resolve()),
                "job_id": job_id,
                "updated_at": round(time.time(), 2),
            }
            atomic_write_json(cpath, claims)


def _release_account_claim(cli_config: Optional[str | Path], session_name: str, state_dir: Path) -> None:
    """Clear a cross-state-dir ownership claim owned by `state_dir` (call outside `colab_runtimes.lock`)."""
    cpath, clock_p = _claims_paths(cli_config)
    if not cpath.exists():
        return
    my_norm = _norm_state_dir(state_dir)
    with contextlib.suppress(OSError, TimeoutError):
        with FileLock(clock_p):
            data = read_json(cpath, default=None)
            if not isinstance(data, dict) or session_name not in data:
                return
            ent = data.get(session_name)
            if isinstance(ent, dict) and ent.get("state_dir") and _norm_state_dir(ent["state_dir"]) != my_norm:
                return
            data.pop(session_name, None)
            atomic_write_json(cpath, data)


def _claimed_by_other_state_dir(cli_config: Optional[str | Path], session_name: str, my_state_dir: Path) -> Optional[str]:
    """Return the claiming `state_dir` path if another install actively tracks `session_name`, else None."""
    cpath, _ = _claims_paths(cli_config)
    data = read_json(cpath, default=None)
    if not isinstance(data, dict):
        return None
    ent = data.get(session_name)
    if not isinstance(ent, dict) or not ent.get("state_dir"):
        return None
    other_raw = str(ent["state_dir"])
    if _norm_state_dir(other_raw) == _norm_state_dir(my_state_dir):
        return None
    other_reg_path = Path(other_raw) / "colab" / "runtimes.json"
    other_reg = read_json(other_reg_path, default=None)
    if not isinstance(other_reg, dict):
        return None
    rrec = (other_reg.get("runtimes") or {}).get(session_name) if isinstance(other_reg.get("runtimes"), dict) else None
    if isinstance(rrec, dict) and rrec.get("state") in _ACTIVE_RECORD_STATES:
        return other_raw
    return None


def utc_day_key(epoch: float) -> str:
    return datetime.fromtimestamp(float(epoch), tz=timezone.utc).strftime("%Y-%m-%d")


def _add_daily_split(daily_cu: dict[str, float], t0: float, t1: float, rate_cu_h: float) -> float:
    """Split elapsed `[t0, t1]` across UTC midnight boundaries and return total CU added."""
    if t1 <= t0 or rate_cu_h <= 0.0:
        return 0.0
    total = 0.0
    cur = float(t0)
    end = float(t1)
    while cur < end:
        dt = datetime.fromtimestamp(cur, tz=timezone.utc)
        next_day = (dt.replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(days=1)).timestamp()
        seg_end = min(end, next_day)
        cu = max(0.0, seg_end - cur) / 3600.0 * rate_cu_h
        day = dt.strftime("%Y-%m-%d")
        daily_cu[day] = round(float(daily_cu.get(day) or 0.0) + cu, 6)
        total += cu
        cur = seg_end
    return total


def _accrue_all_unlocked(reg: dict[str, Any], now_epoch: float) -> set[tuple[str, Optional[str]]]:
    """Accrue elapsed CU spend up to `now_epoch` for every billable runtime. Returns touched `(job_id, job_dir)`."""
    touched: set[tuple[str, Optional[str]]] = set()
    for rec in reg["runtimes"].values():
        if not isinstance(rec, dict):
            continue
        if rec.get("state") not in ("active", "stopping", "stop_pending"):
            continue
        last_t = rec.get("last_accounted_at") or rec.get("created_at")
        rate = rec.get("rate_cu_h")
        if not isinstance(last_t, (int, float)) or not isinstance(rate, (int, float)):
            continue
        if now_epoch <= float(last_t):
            continue
        added = _add_daily_split(reg["daily_cu"], float(last_t), now_epoch, float(rate))
        rec["last_accounted_at"] = round(now_epoch, 2)
        if added > 0.0:
            rec["cu_spent"] = round(float(rec.get("cu_spent") or 0.0) + added, 6)
            jid = str(rec.get("job_id") or "")
            if jid:
                reg["job_cu"][jid] = round(float(reg["job_cu"].get(jid) or 0.0) + added, 6)
                touched.add((jid, rec.get("job_dir")))
    _prune_old_daily(reg["daily_cu"], now_epoch)
    _prune_old_daily(reg["daily_balance_start"], now_epoch)
    _prune_old_daily(reg.setdefault("daily_balance_spent", {}), now_epoch)
    return touched


def _active_tracked_rate_unlocked(reg: dict[str, Any]) -> float:
    total = 0.0
    for rec in (reg.get("runtimes") or {}).values():
        if not isinstance(rec, dict):
            continue
        if rec.get("state") in ("active", "stopping", "stop_pending"):
            r = rec.get("rate_cu_h")
            if isinstance(r, (int, float)) and not isinstance(r, bool) and math.isfinite(float(r)) and r > 0.0:
                total += float(r)
    return total


def _split_amount_across_utc_days(daily_map: dict[str, float], t0: float, t1: float, amount: float) -> None:
    amt = float(amount)
    if amt <= 0.0 or not math.isfinite(amt):
        return
    if t1 <= t0 or utc_day_key(t0) == utc_day_key(t1):
        d = utc_day_key(t1)
        daily_map[d] = round(float(daily_map.get(d) or 0.0) + amt, 6)
        return
    dt_h = (t1 - t0) / 3600.0
    _add_daily_split(daily_map, t0, t1, amt / dt_h)


def _append_balance_event_unlocked(reg: dict[str, Any], event: dict[str, Any]) -> None:
    events = reg.setdefault("balance_events", [])
    if not isinstance(events, list):
        events = []
        reg["balance_events"] = events
    events.append(event)
    if len(events) > MAX_BALANCE_EVENTS:
        del events[:-MAX_BALANCE_EVENTS]


def _compute_balance_transition(
    reg: dict[str, Any],
    balance_cu: Optional[float],
    now_epoch: float,
    *,
    burn_rate_cu_h: Optional[float] = None,
    mutate: bool = False,
) -> tuple[dict[str, float], Optional[dict[str, Any]]]:
    """Two-tier credit accumulator distinguishing real CU consumption from credit forfeiture/expiry and top-ups."""
    daily_spent = dict(reg.get("daily_balance_spent") or {})
    daily_start = dict(reg.get("daily_balance_start") or {})
    if balance_cu is None or isinstance(balance_cu, bool) or not math.isfinite(float(balance_cu)):
        return daily_spent, None

    day = utc_day_key(now_epoch)
    bal = round(float(balance_cu), 4)
    curr_rate = (
        float(burn_rate_cu_h)
        if (isinstance(burn_rate_cu_h, (int, float)) and not isinstance(burn_rate_cu_h, bool)
            and math.isfinite(float(burn_rate_cu_h)) and float(burn_rate_cu_h) >= 0.0)
        else 0.0
    )
    tracked_rate = _active_tracked_rate_unlocked(reg)

    prev_bal = reg.get("last_balance_cu")
    prev_at = reg.get("last_balance_at")
    prev_rate = float(reg.get("last_burn_rate_cu_h") or 0.0)
    exp_credit = max(0.0, float(reg.get("explainable_credit_cu") or 0.0))
    obs_credit = max(0.0, float(reg.get("observed_credit_cu") or 0.0))
    win_start = reg.get("explainable_window_start")
    if not isinstance(win_start, (int, float)) or not math.isfinite(float(win_start)):
        win_start = float(prev_at) if isinstance(prev_at, (int, float)) else float(now_epoch)
    else:
        win_start = float(win_start)

    # One-time migration from legacy v1.2/v1.3 registries that only wrote `daily_balance_start`.
    if prev_at is None and day in daily_start and day not in daily_spent and isinstance(prev_bal, (int, float)):
        prior_drop = max(0.0, float(daily_start[day]) - float(prev_bal))
        if prior_drop <= (MAX_KNOWN_ACCEL_RATE_CU_H * 24.0 + FORFEITURE_SLACK_CU):
            daily_spent[day] = round(prior_drop, 4)

    event: Optional[dict[str, Any]] = None
    new_exp = exp_credit
    new_obs = obs_credit
    new_win = win_start

    if not isinstance(prev_bal, (int, float)) or isinstance(prev_bal, bool):
        daily_start.setdefault(day, bal)
        daily_spent.setdefault(day, 0.0)
        new_exp = 0.0
        new_obs = 0.0
        new_win = round(now_epoch, 2)
    elif prev_at is None or not isinstance(prev_at, (int, float)) or isinstance(prev_at, bool):
        # First poll after upgrading a legacy registry with `last_balance_cu` but no `last_balance_at`.
        drop = round(float(prev_bal) - bal, 4)
        daily_start.setdefault(day, float(prev_bal))
        daily_spent.setdefault(day, 0.0)
        if drop > 0.0:
            max_day_burn = MAX_KNOWN_ACCEL_RATE_CU_H * 24.0 + FORFEITURE_SLACK_CU
            if drop > max_day_burn:
                event = {
                    "ts": round(now_epoch, 2),
                    "at": utc_iso_now(now_epoch),
                    "day": day,
                    "kind": "forfeiture",
                    "prev_balance_cu": round(float(prev_bal), 4),
                    "new_balance_cu": bal,
                    "drop_cu": drop,
                    "forfeited_cu": drop,
                    "consumed_cu": 0.0,
                    "explainable_max_cu": round(max_day_burn, 4),
                    "note": (
                        f"Balance dropped by {drop:.2f} CU ({drop:.2f} CU classified as expiration/forfeiture, "
                        "not counted toward daily spend)."
                    ),
                }
                daily_start[day] = bal
            else:
                daily_spent[day] = round(float(daily_spent.get(day) or 0.0) + drop, 4)
        elif drop < -0.01:
            added_cu = round(bal - float(prev_bal), 4)
            event = {
                "ts": round(now_epoch, 2),
                "at": utc_iso_now(now_epoch),
                "day": day,
                "kind": "top_up",
                "prev_balance_cu": round(float(prev_bal), 4),
                "new_balance_cu": bal,
                "delta_cu": added_cu,
                "note": f"Colab balance increased by +{added_cu:.2f} CU (top-up/grant).",
            }
            daily_start[day] = max(bal, float(daily_start.get(day, bal)))
        new_exp = 0.0
        new_obs = 0.0
        new_win = round(now_epoch, 2)
    elif now_epoch < float(prev_at):
        # Wall clock jumped backward: book any drop conservatively as consumption and log clock skew.
        drop = round(float(prev_bal) - bal, 4)
        daily_start.setdefault(day, bal)
        daily_spent.setdefault(day, 0.0)
        if drop > 0.0:
            daily_spent[day] = round(float(daily_spent.get(day) or 0.0) + drop, 4)
            event = {
                "ts": round(now_epoch, 2),
                "at": utc_iso_now(now_epoch),
                "day": day,
                "kind": "ambiguous_clock_skew",
                "prev_balance_cu": round(float(prev_bal), 4),
                "new_balance_cu": bal,
                "drop_cu": drop,
                "note": f"Clock moved backward by {float(prev_at) - now_epoch:.1f}s; booked {drop:.2f} CU drop as spend.",
            }
        new_exp = 0.0
        new_obs = 0.0
        new_win = round(now_epoch, 2)
    else:
        dt_h = max(0.0, (now_epoch - float(prev_at)) / 3600.0)
        obs_rate = max(prev_rate, curr_rate, tracked_rate)
        upper_rate = max(obs_rate, MAX_KNOWN_ACCEL_RATE_CU_H)
        exp_tick = exp_credit + dt_h * upper_rate
        obs_tick = obs_credit + dt_h * obs_rate
        drop = round(float(prev_bal) - bal, 4)

        daily_start.setdefault(day, round(float(prev_bal), 4))
        daily_spent.setdefault(day, 0.0)

        if drop > 0.0:
            max_explainable = exp_tick + FORFEITURE_SLACK_CU
            if drop <= max_explainable:
                _split_amount_across_utc_days(daily_spent, win_start, now_epoch, drop)
                # Carry unconsumed residual explainable/observed credit so split/delayed batch deductions
                # arriving after a runtime stops are still recognized as consumption rather than forfeiture.
                idle_cap = MAX_KNOWN_ACCEL_RATE_CU_H * 0.5
                rem_exp = max(0.0, exp_tick - drop)
                new_exp = round(rem_exp if obs_rate > 0.0 else min(rem_exp, idle_cap), 6)
                new_obs = round(max(0.0, obs_tick - drop), 6)
                new_win = win_start if new_exp > 0.0 else round(now_epoch, 2)
            else:
                consumed = round(min(drop, obs_tick), 4)
                forfeited = round(max(0.0, drop - consumed), 4)
                if consumed > 0.0:
                    _split_amount_across_utc_days(daily_spent, win_start, now_epoch, consumed)
                event = {
                    "ts": round(now_epoch, 2),
                    "at": utc_iso_now(now_epoch),
                    "day": day,
                    "kind": "forfeiture",
                    "prev_balance_cu": round(float(prev_bal), 4),
                    "new_balance_cu": bal,
                    "drop_cu": drop,
                    "forfeited_cu": forfeited,
                    "consumed_cu": consumed,
                    "explainable_max_cu": round(max_explainable, 4),
                    "note": (
                        f"Balance dropped by {drop:.2f} CU ({forfeited:.2f} CU classified as expiration/forfeiture, "
                        f"{consumed:.2f} CU counted as spend)."
                    ),
                }
                if day in daily_start:
                    daily_start[day] = round(max(bal, float(daily_start[day]) - forfeited), 4)
                else:
                    daily_start[day] = bal
                new_exp = 0.0
                new_obs = 0.0
                new_win = round(now_epoch, 2)
        elif drop < 0.0:
            # Top-up / grant renewal: book any observed active burn before top-up, never negative spend.
            if obs_tick > 0.0:
                _split_amount_across_utc_days(daily_spent, win_start, now_epoch, round(obs_tick, 4))
            added_cu = round(bal - float(prev_bal), 4)
            if added_cu > 0.01:
                event = {
                    "ts": round(now_epoch, 2),
                    "at": utc_iso_now(now_epoch),
                    "day": day,
                    "kind": "top_up",
                    "prev_balance_cu": round(float(prev_bal), 4),
                    "new_balance_cu": bal,
                    "delta_cu": added_cu,
                    "note": f"Colab balance increased by +{added_cu:.2f} CU (top-up/grant).",
                }
            daily_start[day] = round(max(bal, float(daily_start.get(day, bal)) + added_cu), 4)
            new_exp = 0.0
            new_obs = 0.0
            new_win = round(now_epoch, 2)
        else:
            # Balance unchanged across tick: accumulate credits for batched deductions, but cap idle drift.
            new_obs = round(obs_tick, 6)
            if obs_rate > 0.0:
                new_exp = round(exp_tick, 6)
                new_win = win_start
            else:
                idle_cap = MAX_KNOWN_ACCEL_RATE_CU_H * 0.5
                new_exp = round(min(exp_tick, idle_cap), 6)
                new_win = round(max(win_start, now_epoch - 1800.0), 2)

    if mutate:
        reg["last_balance_cu"] = bal
        reg["last_balance_at"] = round(now_epoch, 2)
        reg["last_burn_rate_cu_h"] = round(curr_rate, 4)
        reg["explainable_credit_cu"] = round(new_exp, 6)
        reg["observed_credit_cu"] = round(new_obs, 6)
        reg["explainable_window_start"] = round(new_win, 2)
        reg["daily_balance_start"] = daily_start
        reg["daily_balance_spent"] = daily_spent
        _prune_old_daily(reg["daily_balance_start"], now_epoch)
        _prune_old_daily(reg["daily_balance_spent"], now_epoch)
        if event is not None:
            _append_balance_event_unlocked(reg, event)
    return daily_spent, event


def _record_balance_unlocked(
    reg: dict[str, Any],
    balance_cu: Optional[float],
    now_epoch: float,
    *,
    burn_rate_cu_h: Optional[float] = None,
) -> Optional[dict[str, Any]]:
    _, event = _compute_balance_transition(
        reg, balance_cu, now_epoch, burn_rate_cu_h=burn_rate_cu_h, mutate=True
    )
    return event


def today_balance_warnings_unlocked(reg: dict[str, Any], now_epoch: float) -> list[str]:
    """Return user-visible warnings for any credit forfeiture / clock-skew events on today's UTC day."""
    day = utc_day_key(now_epoch)
    out: list[str] = []
    for ev in (reg.get("balance_events") or ()):
        if not isinstance(ev, dict) or ev.get("day") != day:
            continue
        if ev.get("kind") in ("forfeiture", "ambiguous_clock_skew"):
            note = str(ev.get("note") or "").strip()
            if note and note not in out:
                out.append(note)
    return out[-5:]


def effective_daily_spent_unlocked(
    reg: dict[str, Any],
    now_epoch: float,
    *,
    current_balance: Optional[float] = None,
    current_burn_rate: Optional[float] = None,
) -> float:
    """Conservative today's UTC CU spend: max(sum of runtime estimates, observed consumption excluding forfeiture)."""
    day = utc_day_key(now_epoch)
    est = float((reg.get("daily_cu") or {}).get(day) or 0.0)
    spent_map = reg.get("daily_balance_spent") if isinstance(reg.get("daily_balance_spent"), dict) else {}
    start_map = reg.get("daily_balance_start") if isinstance(reg.get("daily_balance_start"), dict) else {}

    # Read-only transition if a fresh current_balance is supplied (does NOT mutate `reg`).
    if current_balance is not None and not isinstance(current_balance, bool) and math.isfinite(float(current_balance)):
        sim_spent, _ = _compute_balance_transition(
            reg, current_balance, now_epoch, burn_rate_cu_h=current_burn_rate, mutate=False
        )
        bal_spent = float(sim_spent.get(day) or 0.0)
        # Backward-compatible fallback when a legacy registry (or test) populated `daily_balance_start[day]`
        # without ever recording `daily_balance_spent[day]`:
        if day in start_map and day not in spent_map:
            raw_drop = max(0.0, float(start_map[day]) - float(current_balance))
            if raw_drop <= (MAX_KNOWN_ACCEL_RATE_CU_H * 24.0 + FORFEITURE_SLACK_CU):
                bal_spent = max(bal_spent, raw_drop)
    else:
        bal_spent = float(spent_map.get(day) or 0.0)
        if day in start_map and day not in spent_map and isinstance(reg.get("last_balance_cu"), (int, float)):
            raw_drop = max(0.0, float(start_map[day]) - float(reg["last_balance_cu"]))
            if raw_drop <= (MAX_KNOWN_ACCEL_RATE_CU_H * 24.0 + FORFEITURE_SLACK_CU):
                bal_spent = max(bal_spent, raw_drop)
    return round(max(est, bal_spent), 4)


def normalize_runtime_shape(raw: Any, *, high_mem: bool = False) -> str:
    """Normalize server-reported runtime shape into canonical bounded label ('Standard' or 'High-RAM')."""
    s = str(raw or "").strip()
    if not s:
        return "High-RAM" if high_mem else "Standard"
    low = re.sub(r"[\s_-]+", "", s.lower())
    if low in ("highram", "highmem", "highmemory", "hm"):
        return "High-RAM"
    if low in ("standard", "default", "std", "normal"):
        return "Standard"
    clean = re.sub(r"[^\x20-\x7e]+", "", s).strip()[:32]
    return clean or ("High-RAM" if high_mem else "Standard")


def job_colab_runtimes_summary(state_dir: Path, job_id: str) -> list[dict[str, Any]]:
    """Compact per-job runtime summary (incl. accelerator & shape) for `full_result.json`."""
    reg_path = Path(state_dir) / "colab" / "runtimes.json"
    if not reg_path.exists():
        return []
    reg = _load_registry_unlocked(reg_path)
    items: list[dict[str, Any]] = []
    for rec in reg["runtimes"].values():
        if not isinstance(rec, dict) or rec.get("job_id") != job_id:
            continue
        high_mem = bool(rec.get("high_mem"))
        shape = normalize_runtime_shape(rec.get("shape"), high_mem=high_mem)
        items.append({
            "session": str(rec.get("name") or ""),
            "accelerator": normalize_accelerator(rec.get("accelerator")),
            "shape": shape,
            "high_mem": high_mem,
            "state": rec.get("state"),
            "rate_cu_h": rec.get("rate_cu_h"),
            "cu_spent": round(float(rec.get("cu_spent") or 0.0), 4),
            "created_at": utc_iso_now(rec["created_at"]) if isinstance(rec.get("created_at"), (int, float)) else None,
            "stopped_at": utc_iso_now(rec["stopped_at"]) if isinstance(rec.get("stopped_at"), (int, float)) else None,
            "stop_reason": rec.get("stop_reason"),
        })
    items.sort(key=lambda r: (str(r.get("created_at") or ""), str(r.get("session") or "")))
    return items


def job_cu_spent(state_dir: Path, job_id: str, *, now_epoch: Optional[float] = None) -> float:
    """Lock-free read-time estimate of `job_id`'s total CU spend (incl. live unaccrued delta)."""
    reg_path = Path(state_dir) / "colab" / "runtimes.json"
    reg = _load_registry_unlocked(reg_path)
    total = float(reg["job_cu"].get(job_id) or 0.0)
    now = time.time() if now_epoch is None else float(now_epoch)
    for rec in reg["runtimes"].values():
        if not isinstance(rec, dict) or rec.get("job_id") != job_id:
            continue
        if rec.get("state") not in ("active", "stopping", "stop_pending"):
            continue
        last_t = rec.get("last_accounted_at") or rec.get("created_at")
        rate = rec.get("rate_cu_h")
        if isinstance(last_t, (int, float)) and isinstance(rate, (int, float)) and now > float(last_t):
            total += (now - float(last_t)) / 3600.0 * float(rate)
    return round(max(0.0, total), 4)


def job_has_active_runtimes(state_dir: Path, job_id: str) -> bool:
    """Fast local JSON check (0 ms for jobs without Colab runtimes)."""
    reg_path = Path(state_dir) / "colab" / "runtimes.json"
    if not reg_path.exists():
        return False
    reg = _load_registry_unlocked(reg_path)
    for rec in reg["runtimes"].values():
        if isinstance(rec, dict) and rec.get("job_id") == job_id and rec.get("state") in _ACTIVE_RECORD_STATES:
            return True
    return False


def owned_sessions_for_job(state_dir: Path, job_id: str, *, include_stopped: bool = False) -> list[str]:
    """Return sorted `wf-...` session names owned by `job_id` from the global registry."""
    reg_path = Path(state_dir) / "colab" / "runtimes.json"
    if not reg_path.exists():
        return []
    reg = _load_registry_unlocked(reg_path)
    out: list[str] = []
    for name, rec in reg["runtimes"].items():
        if not isinstance(rec, dict) or rec.get("job_id") != job_id:
            continue
        if include_stopped or rec.get("state") in ("active", "creating", "stopping", "stop_pending"):
            out.append(str(name))
    return sorted(out)


def job_active_burn_rate(state_dir: Path, job_id: str) -> float:
    """Sum of estimated `rate_cu_h` across currently active runtimes of `job_id`."""
    reg_path = Path(state_dir) / "colab" / "runtimes.json"
    if not reg_path.exists():
        return 0.0
    reg = _load_registry_unlocked(reg_path)
    total = 0.0
    for rec in reg["runtimes"].values():
        if isinstance(rec, dict) and rec.get("job_id") == job_id and rec.get("state") in ("active", "stop_pending"):
            r = rec.get("rate_cu_h")
            if isinstance(r, (int, float)) and r > 0:
                total += float(r)
    return round(total, 4)


def remaining_budget_hours_for_job(state_dir: Path, job_id: str, budget_cu: float) -> Optional[float]:
    """Estimated hours left before `job_id` hits `budget_cu` (None if no active burn rate)."""
    rate = job_active_burn_rate(state_dir, job_id)
    if rate <= 0.0:
        return None
    spent = job_cu_spent(state_dir, job_id)
    rem = max(0.0, float(budget_cu) - spent)
    return rem / rate


def runtime_record_info(state_dir: Path, session_name: str) -> Optional[dict[str, Any]]:
    reg_path = Path(state_dir) / "colab" / "runtimes.json"
    if not reg_path.exists():
        return None
    reg = _load_registry_unlocked(reg_path)
    rec = reg["runtimes"].get(session_name)
    return dict(rec) if isinstance(rec, dict) else None


def _prune_dead_leases(rec: dict[str, Any], now_epoch: float) -> list[dict[str, Any]]:
    raw = rec.get("leases")
    if not isinstance(raw, list):
        return []
    live: list[dict[str, Any]] = []
    for ls in raw:
        if not isinstance(ls, dict):
            continue
        hb = ls.get("heartbeat_at")
        if isinstance(hb, (int, float)) and (now_epoch - float(hb)) > LEASE_STALE_SECONDS:
            continue
        if _pid_matches(ls.get("pid"), ls.get("pid_identity")):
            live.append(ls)
    return live


@contextlib.contextmanager
def _runtime_op_lease(config: WorkfusionConfig, session_name: str, op: str) -> Iterator[Callable[[], None]]:
    """Hold an in-flight operation lease in `runtimes.json` so idle reaper never kills active transfers."""
    lease_id = uuid.uuid4().hex[:12]
    pid = os.getpid()
    ident = process_identity(pid)

    def _touch(add: bool = False) -> None:
        now = time.time()
        try:
            with _ordered_lock(config.colab_runtimes_lock, _LOCK_LEVEL_RUNTIMES, timeout=10.0):
                reg = _load_registry_unlocked(config.colab_runtimes_file)
                rec = reg["runtimes"].get(session_name)
                if not isinstance(rec, dict):
                    return
                if add and rec.get("state") != "active":
                    raise ColabError(
                        f"Runtime '{session_name}' is not active (state={rec.get('state')!r}); refusing to start '{op}'."
                    )
                leases = _prune_dead_leases(rec, now)
                updated = False
                for ls in leases:
                    if ls.get("id") == lease_id:
                        ls["heartbeat_at"] = round(now, 2)
                        updated = True
                if not updated and add:
                    leases.append({
                        "id": lease_id,
                        "op": op,
                        "pid": pid,
                        "pid_identity": ident,
                        "started_at": round(now, 2),
                        "heartbeat_at": round(now, 2),
                    })
                rec["leases"] = leases
                rec["last_activity_at"] = round(now, 2)
                _save_registry_unlocked(config.colab_runtimes_file, reg)
        except (OSError, TimeoutError):
            pass

    _touch(add=True)
    try:
        yield lambda: _touch(add=False)
    finally:
        now = time.time()
        try:
            with _ordered_lock(config.colab_runtimes_lock, _LOCK_LEVEL_RUNTIMES, timeout=10.0):
                reg = _load_registry_unlocked(config.colab_runtimes_file)
                rec = reg["runtimes"].get(session_name)
                if isinstance(rec, dict):
                    leases = [
                        ls for ls in _prune_dead_leases(rec, now)
                        if ls.get("id") != lease_id
                    ]
                    rec["leases"] = leases
                    rec["last_activity_at"] = round(now, 2)
                    _save_registry_unlocked(config.colab_runtimes_file, reg)
                    if rec.get("job_id"):
                        _sync_job_mirror_unlocked(reg, str(rec["job_id"]), rec.get("job_dir"))
        except (OSError, TimeoutError):
            pass


def _record_activity(config: WorkfusionConfig, session_name: str, *, busy_only: bool = False) -> None:
    now = round(time.time(), 2)
    try:
        with _ordered_lock(config.colab_runtimes_lock, _LOCK_LEVEL_RUNTIMES, timeout=10.0):
            reg = _load_registry_unlocked(config.colab_runtimes_file)
            rec = reg["runtimes"].get(session_name)
            if isinstance(rec, dict):
                if busy_only:
                    rec["last_busy_seen_at"] = now
                else:
                    rec["last_activity_at"] = now
                _save_registry_unlocked(config.colab_runtimes_file, reg)
    except (OSError, TimeoutError):
        pass


def touch_job_runtimes_activity(config: WorkfusionConfig, job_id: str) -> int:
    """Restart the idle clock of every live runtime owned by `job_id` (park wake / engine handover).

    A PARKED job's runtimes are exempt from idle reaping, but their `last_activity_at` stays at the moment the
    job parked; without this touch the first reaper pass after the wake sees hours of "idle" and stops a runtime
    whose results were never pulled. Returns the number of runtimes touched; never raises.
    """
    if not job_id:
        return 0
    now = round(time.time(), 2)
    n = 0
    try:
        with _ordered_lock(config.colab_runtimes_lock, _LOCK_LEVEL_RUNTIMES, timeout=10.0):
            reg = _load_registry_unlocked(config.colab_runtimes_file)
            for rec in reg["runtimes"].values():
                if (isinstance(rec, dict) and str(rec.get("job_id") or "") == str(job_id)
                        and rec.get("state") in ("active", "creating")):
                    rec["last_activity_at"] = now
                    n += 1
            if n:
                _save_registry_unlocked(config.colab_runtimes_file, reg)
    except (OSError, TimeoutError, KeyError, TypeError):
        return 0
    return n


def _runtime_idle_minutes(rec: dict[str, Any], now_epoch: float) -> float:
    ref = max(
        float(rec.get("last_activity_at") or 0.0),
        float(rec.get("last_busy_seen_at") or 0.0),
        float(rec.get("created_at") or 0.0),
    )
    if ref <= 0.0:
        return 0.0
    return round(max(0.0, (now_epoch - ref) / 60.0), 2)


# ---------------------------------------------------------------------------- owner-state grace

_OWNER_FP_KEYS: tuple[str, ...] = ("parked", "status", "attempt", "runner_pid", "runner_started_at", "resumed_at")


def _epoch_or_none(v: Any) -> Optional[float]:
    if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) and float(v) > 0.0:
        return round(float(v), 2)
    return None


def effective_resume_grace_min(policy: ColabPolicy) -> float:
    """Minutes of idle-reaping grace after an owner resumes; a negative setting means the idle limit itself."""
    g = float(policy.resume_grace_min)
    return float(policy.idle_min) if g < 0.0 else g


def _owner_fingerprint(jst: dict[str, Any], is_parked: bool) -> dict[str, Any]:
    """Compact owner-job state that the idle reaper compares across and within reconcile passes.

    A change of any field (park / quota-wait entered or left, runner restarted, continue attempt,
    explicit `resumed_at` stamp) counts as an owner state change.
    """
    pid = jst.get("runner_pid")
    try:
        attempt = int(jst.get("attempt") or 1)
    except (TypeError, ValueError):
        attempt = 1
    return {
        "parked": bool(is_parked),
        "status": str(jst.get("status") or ""),
        "attempt": attempt,
        "runner_pid": pid if isinstance(pid, int) and not isinstance(pid, bool) else None,
        "runner_started_at": _epoch_or_none(jst.get("runner_started_at")),
        "resumed_at": _epoch_or_none(jst.get("resumed_at")),
    }


def _owner_fingerprint_changed(prev: Any, cur: dict[str, Any]) -> bool:
    if not isinstance(prev, dict):
        return False  # first observation (or a legacy record): nothing to compare against
    return any(prev.get(k) != cur.get(k) for k in _OWNER_FP_KEYS)


def _owner_change_reason(prev: dict[str, Any], cur: dict[str, Any]) -> str:
    if prev.get("parked") and not cur.get("parked"):
        return "owner_left_park"
    if prev.get("runner_pid") != cur.get("runner_pid") or prev.get("runner_started_at") != cur.get("runner_started_at"):
        return "owner_runner_restarted"
    if prev.get("attempt") != cur.get("attempt"):
        return "owner_new_attempt"
    if prev.get("resumed_at") != cur.get("resumed_at"):
        return "owner_resumed"
    return "owner_state_changed"


def idle_grace_from(jst: dict[str, Any], rrec: dict[str, Any]) -> float:
    """Latest moment that opens an idle grace: owner resume stamp, runner (re)start, or an observed change."""
    return max(
        _epoch_or_none(jst.get("resumed_at")) or 0.0,
        _epoch_or_none(jst.get("runner_started_at")) or 0.0,
        _epoch_or_none(rrec.get("idle_grace_from")) or 0.0,
    )


def in_resume_grace(jst: dict[str, Any], rrec: dict[str, Any], now_epoch: float, grace_min: float) -> bool:
    """True while the owner's most recent resume / restart is younger than `grace_min` minutes."""
    if grace_min <= 0.0:
        return False
    ref = idle_grace_from(jst, rrec)
    return ref > 0.0 and (now_epoch - ref) < grace_min * 60.0


def _find_new_unmapped(
    live: list[LiveSession],
    pre_unmapped: list[dict[str, Any]],
    accelerator: str,
) -> list[LiveSession]:
    """Diff live `[?]` sessions against pre-create snapshot matching `accelerator`."""
    pre_eps = {str(x.get("endpoint") or "") for x in pre_unmapped if isinstance(x, dict)}
    want_acc = normalize_accelerator(accelerator)
    return [
        s for s in live
        if s.is_unmapped and s.endpoint not in pre_eps and normalize_accelerator(s.accelerator) == want_acc
    ]


def _check_budget_warnings(
    job_spent: float, job_budget: float, daily_spent: float, daily_cap: float
) -> list[str]:
    warns: list[str] = []
    if job_budget > 0 and job_spent >= job_budget * SOFT_BUDGET_WARN_RATIO:
        pct = min(100.0, job_spent / job_budget * 100.0)
        warns.append(
            f"Job Colab budget at {pct:.1f}% ({job_spent:.2f}/{job_budget:.2f} CU) — checkpoint soon."
        )
    if daily_cap > 0 and daily_spent >= daily_cap * SOFT_BUDGET_WARN_RATIO:
        pct = min(100.0, daily_spent / daily_cap * 100.0)
        warns.append(
            f"Daily Colab budget at {pct:.1f}% ({daily_spent:.2f}/{daily_cap:.2f} CU) — checkpoint soon."
        )
    return warns


# ---------------------------------------------------------------------------- lifecycle operations

def _job_budget_from_sources(reg: dict[str, Any], job_id: str, spec: dict[str, Any]) -> float:
    raw_reg = reg["job_budgets"].get(job_id)
    if isinstance(raw_reg, (int, float)) and not isinstance(raw_reg, bool) and math.isfinite(float(raw_reg)):
        return float(raw_reg)
    return validate_colab_budget_cu(spec.get("colab_budget_cu"), default=DEFAULT_COLAB_BUDGET_CU)


def _verify_session_access(
    config: WorkfusionConfig,
    ctx: CallerContext,
    session_name: str,
    *,
    allow_coordinator_any_wf: bool = False,
) -> dict[str, Any]:
    """Verify `session_name` is a `wf-` runtime and belongs to `ctx.job_id` when job-scoped."""
    if not is_wf_session_name(session_name):
        raise ColabPolicyError(
            f"Refused access to non-workfusion runtime {session_name!r} (only 'wf-...' runtimes are managed)."
        )
    reg = _load_registry_unlocked(config.colab_runtimes_file)
    rec = reg["runtimes"].get(session_name)
    if ctx.job_id is not None:
        if not isinstance(rec, dict) or rec.get("job_id") != ctx.job_id:
            owner = rec.get("job_id") if isinstance(rec, dict) else "unknown"
            raise ColabPolicyError(
                f"Session '{session_name}' is not owned by job '{ctx.job_id}' (owner: {owner})."
            )
        return dict(rec)
    if not allow_coordinator_any_wf:
        raise ColabPolicyError("job_id is required for this operation.")
    return dict(rec) if isinstance(rec, dict) else {"name": session_name}


def create_runtime(
    config: WorkfusionConfig,
    ctx: CallerContext,
    *,
    accelerator: str = "T4",
    high_mem: bool = False,
    timeout: float = 180.0,
    client_factory: Optional[Callable[[WorkfusionConfig, ColabPolicy], ColabClient]] = None,
    now_fn: Optional[Callable[[], float]] = None,
) -> dict[str, Any]:
    """Two-phase serialized runtime creation with budget caps, CAS, tombstone, and `[?]` adoption."""
    clock = now_fn or time.time
    if ctx.job_id is None or ctx.job_dir is None:
        raise ColabPolicyError("Creating a Colab runtime requires a registered job_id.")
    cfg = dataclasses.replace(config, state_dir=ctx.state_dir) if ctx.state_dir != config.state_dir else config
    files = JobFiles(ctx.job_dir)
    spec = read_json(files.spec, default=None)
    if not isinstance(spec, dict):
        raise ColabPolicyError(f"spec.json missing or invalid for job '{ctx.job_id}'.")
    if spec.get("colab") is not True:
        raise ColabPolicyError(
            f"Job '{ctx.job_id}' was not submitted with colab=True; refusing to allocate a Colab runtime."
        )
    st = read_status(files)
    if is_terminal_value(st.get("status")) or files.cancel.exists():
        raise ColabPolicyError(
            f"Job '{ctx.job_id}' is already terminal or cancelling ({st.get('status')}); refusing create."
        )
    policy = load_effective_policy(cfg, ctx, spec)
    acc = normalize_accelerator(accelerator)
    if acc not in KNOWN_COLAB_ACCELERATORS:
        raise ColabPolicyError(
            f"Unsupported accelerator {accelerator!r}. Known: {', '.join(sorted(KNOWN_COLAB_ACCELERATORS))}."
        )
    if acc not in policy.allowed:
        allowed_s = ", ".join(policy.allowed) or "(none)"
        raise ColabPolicyError(
            f"Accelerator '{acc}' is not allowed by ZTC_WF_COLAB_ALLOWED ({allowed_s})."
        )
    if policy.max_runtimes <= 0:
        raise ColabPolicyError("Colab runtime creation is disabled (ZTC_WF_COLAB_MAX_RUNTIMES=0).")

    client = client_factory(cfg, policy) if client_factory else ColabClient(cfg, policy=policy)
    est_rate = fallback_rate_cu_h(acc)
    min_req_cu = round(est_rate * (MIN_ADMISSION_MINUTES / 60.0), 4)
    res_id = uuid.uuid4().hex
    short_id = short_job_id(ctx.job_id)

    # Hold global colab_create.lock (level 2) across check + create so concurrent creates cannot
    # race on max_runtimes, rate_before/rate_after deltas, or `[?]` endpoint snapshots.
    with _ordered_lock(cfg.colab_create_lock, _LOCK_LEVEL_CREATE, timeout=max(30.0, timeout)):
        # Re-read live sessions & usage outside colab_runtimes.lock first.
        live_before = client.list_sessions(timeout=30.0)
        usage_before = client.usage(timeout=30.0)
        # Reconcile any dead `creating` reservations against `live_before` BEFORE taking our
        # new `pre_unmapped` snapshot (so a half-created runtime from a killed `colab new` is
        # adopted & stopped rather than silently orphaned as `failed` or swallowed into `pre_unmapped`).
        dead_creating_stops: list[tuple[str, Optional[str], str, list[dict[str, Any]]]] = []
        with _ordered_lock(cfg.colab_runtimes_lock, _LOCK_LEVEL_RUNTIMES, timeout=15.0):
            reg_dc = _load_registry_unlocked(cfg.colab_runtimes_file)
            touched_dc: set[tuple[str, Optional[str]]] = set()
            dirty_dc = False
            for rname, rrec in reg_dc["runtimes"].items():
                if not isinstance(rrec, dict) or rrec.get("state") != "creating":
                    continue
                if _pid_matches(rrec.get("pid"), rrec.get("pid_identity")):
                    continue
                dirty_dc = True
                r_acc = str(rrec.get("accelerator") or "T4")
                r_pre_u = rrec.get("pre_unmapped_endpoints") if isinstance(rrec.get("pre_unmapped_endpoints"), list) else []
                by_nm = next((s for s in live_before if s.name == rname), None)
                if by_nm is not None:
                    rrec["endpoint"] = by_nm.endpoint
                    rrec["state"] = "stopping"
                    rrec["stopping_pid"] = os.getpid()
                    rrec["stop_reason"] = "creator_crashed_before_confirm"
                    dead_creating_stops.append((rname, by_nm.endpoint, r_acc, list(r_pre_u)))
                else:
                    nu = _find_new_unmapped(live_before, r_pre_u, r_acc)
                    if len(nu) == 1:
                        rrec["endpoint"] = nu[0].endpoint
                        rrec["state"] = "stopping"
                        rrec["stopping_pid"] = os.getpid()
                        rrec["stop_reason"] = "creator_crashed_adopted"
                        dead_creating_stops.append((rname, nu[0].endpoint, r_acc, list(r_pre_u)))
                    elif len(nu) > 1:
                        rrec["state"] = "orphan_suspect"
                        rrec["suspect_endpoints"] = [s.endpoint for s in nu]
                        rrec["stop_reason"] = "creator_crashed_ambiguous_unmapped"
                    else:
                        rrec["state"] = "failed"
                        rrec["stop_reason"] = "creator_crashed_no_runtime"
                if rrec.get("job_id"):
                    touched_dc.add((str(rrec["job_id"]), rrec.get("job_dir")))
            if dirty_dc:
                _save_registry_unlocked(cfg.colab_runtimes_file, reg_dc)
                for jid_dc, jd_dc in touched_dc:
                    _sync_job_mirror_unlocked(reg_dc, jid_dc, jd_dc)

        if dead_creating_stops:
            for d_name, d_ep, d_acc, d_pre_u in dead_creating_stops:
                dsres = client.stop_confirmed(
                    d_name,
                    endpoint=d_ep,
                    pre_unmapped_endpoints=d_pre_u if not d_ep else None,
                    accelerator=d_acc,
                    timeout=min(40.0, timeout),
                    retries=1,
                )
                now_dc = clock()
                with _ordered_lock(cfg.colab_runtimes_lock, _LOCK_LEVEL_RUNTIMES, timeout=15.0):
                    reg_dc2 = _load_registry_unlocked(cfg.colab_runtimes_file)
                    drec = reg_dc2["runtimes"].get(d_name)
                    if isinstance(drec, dict):
                        drec.pop("stopping_pid", None)
                        if dsres.confirmed_gone:
                            drec["state"] = "stopped"
                            drec["stopped_at"] = round(now_dc, 2)
                            drec["leases"] = []
                        else:
                            drec["state"] = "stop_pending"
                            drec["stop_reason"] = f"creator_crashed (pending: {dsres.error or 'unconfirmed'})"
                        _save_registry_unlocked(cfg.colab_runtimes_file, reg_dc2)
                        if drec.get("job_id"):
                            _sync_job_mirror_unlocked(reg_dc2, str(drec["job_id"]), drec.get("job_dir"))
                if dsres.confirmed_gone:
                    _release_account_claim(policy.cli_config, d_name, cfg.state_dir)
            # Refresh live snapshot & usage after reaping leaked half-created runtimes.
            live_before = client.list_sessions(timeout=30.0)
            usage_before = client.usage(timeout=30.0)

        pre_unmapped = [
            {"endpoint": s.endpoint, "accelerator": s.accelerator}
            for s in live_before if s.is_unmapped
        ]
        live_wf_names = {s.name for s in live_before if s.is_wf}

        now1 = clock()
        # Phase 1: check policy/budget & write `creating` reservation atomically under runtimes lock.
        with _ordered_lock(cfg.colab_runtimes_lock, _LOCK_LEVEL_RUNTIMES, timeout=15.0):
            reg = _load_registry_unlocked(cfg.colab_runtimes_file)
            _accrue_all_unlocked(reg, now1)
            _record_balance_unlocked(
                reg, usage_before.balance_cu, now1, burn_rate_cu_h=usage_before.burn_rate_cu_h
            )
            if ctx.job_id in reg["closed_jobs"]:
                raise ColabPolicyError(
                    f"Job '{ctx.job_id}' Colab lease is already closed (job terminating/reaped)."
                )
            st_now = read_status(files)
            if is_terminal_value(st_now.get("status")) or files.cancel.exists():
                raise ColabPolicyError(
                    f"Job '{ctx.job_id}' became terminal or cancelling before create."
                )

            job_budget = _job_budget_from_sources(reg, ctx.job_id, spec)
            reg["job_budgets"][ctx.job_id] = round(job_budget, 4)
            job_spent = float(reg["job_cu"].get(ctx.job_id) or 0.0)
            daily_spent = effective_daily_spent_unlocked(
                reg, now1, current_balance=usage_before.balance_cu, current_burn_rate=usage_before.burn_rate_cu_h
            )

            # Check concurrent runtime cap across tracked live + server live wf- sessions.
            tracked_active_names: set[str] = set()
            for rname, rrec in reg["runtimes"].items():
                if not isinstance(rrec, dict):
                    continue
                rst = rrec.get("state")
                if rst in ("active", "stopping", "stop_pending"):
                    tracked_active_names.add(rname)
                elif rst == "creating":
                    # Any dead `creating` record present now died mid-check; keep it `creating`
                    # and count it against `max_runtimes` so reconciler/next create adopts it.
                    tracked_active_names.add(rname)
            union_wf = tracked_active_names | live_wf_names
            if len(union_wf) >= policy.max_runtimes:
                _save_registry_unlocked(cfg.colab_runtimes_file, reg)
                raise ColabPolicyError(
                    f"Max concurrent Colab runtimes reached ({len(union_wf)}/{policy.max_runtimes}; "
                    f"active: {', '.join(sorted(union_wf))}). Stop a runtime first."
                )

            # Per-job budget check (with minimum admission window).
            rem_job = job_budget - job_spent
            if rem_job <= 0.0 or rem_job < min_req_cu:
                _save_registry_unlocked(cfg.colab_runtimes_file, reg)
                raise ColabPolicyError(
                    f"Per-job Colab budget exceeded/insufficient for '{acc}': "
                    f"spent {job_spent:.2f}/{job_budget:.2f} CU (remaining {max(0.0, rem_job):.2f} CU; "
                    f"need >= {min_req_cu:.2f} CU for {MIN_ADMISSION_MINUTES:g} min at ~{est_rate:.2f} CU/h)."
                )
            # Global UTC daily budget check.
            rem_daily = policy.daily_cu - daily_spent
            if policy.daily_cu <= 0.0 or rem_daily <= 0.0 or rem_daily < min_req_cu:
                _save_registry_unlocked(cfg.colab_runtimes_file, reg)
                raise ColabPolicyError(
                    f"Global daily Colab budget exceeded/insufficient for '{acc}': "
                    f"spent {daily_spent:.2f}/{policy.daily_cu:.2f} CU UTC today "
                    f"(remaining {max(0.0, rem_daily):.2f} CU; need >= {min_req_cu:.2f} CU)."
                )
            # Live account balance check.
            min_bal = max(MIN_BALANCE_FLOOR_CU, min_req_cu)
            if usage_before.balance_cu < min_bal:
                _save_registry_unlocked(cfg.colab_runtimes_file, reg)
                raise ColabPolicyError(
                    f"Colab account balance too low for '{acc}': {usage_before.balance_cu:.2f} CU "
                    f"(need >= {min_bal:.2f} CU)."
                )

            seq = int(reg["job_seq"].get(ctx.job_id) or 0) + 1
            while True:
                cand_name = f"{WF_SESSION_PREFIX}{short_id}-{seq}"
                if cand_name not in reg["runtimes"] and cand_name not in live_wf_names:
                    break
                seq += 1
            reg["job_seq"][ctx.job_id] = seq
            session_name = cand_name
            reg["runtimes"][session_name] = {
                "name": session_name,
                "reservation_id": res_id,
                "job_id": ctx.job_id,
                "job_dir": str(ctx.job_dir),
                "accelerator": acc,
                "variant": (
                    "GPU" if acc in KNOWN_COLAB_GPU_ACCELERATORS
                    else ("TPU" if acc in KNOWN_COLAB_TPU_ACCELERATORS else "DEFAULT")
                ),
                "high_mem": bool(high_mem),
                "shape": "High-RAM" if high_mem else "Standard",
                "endpoint": None,
                "state": "creating",
                "pid": os.getpid(),
                "pid_identity": process_identity(os.getpid()),
                "reserved_at": round(now1, 2),
                "pre_unmapped_endpoints": pre_unmapped,
                "created_at": None,
                "last_activity_at": round(now1, 2),
                "last_busy_seen_at": None,
                "last_accounted_at": None,
                "rate_cu_h": est_rate,
                "rate_source": "fallback_estimate",
                "cu_spent": 0.0,
                "miss_count": 0,
                "stopped_at": None,
                "stop_reason": None,
                "leases": [],
            }
            _save_registry_unlocked(cfg.colab_runtimes_file, reg)
            _sync_job_mirror_unlocked(reg, ctx.job_id, ctx.job_dir)

        _record_account_claim(policy.cli_config, session_name, cfg.state_dir, ctx.job_id)

        # Phase 2: invoke `colab new` outside `colab_runtimes.lock`.
        create_ok = False
        create_err: Optional[str] = None
        endpoint: Optional[str] = None
        shape: str = "High-RAM" if high_mem else "Standard"
        rate_cu_h = est_rate
        rate_source = "fallback_estimate"
        usage_after: Optional[UsageInfo] = None
        try:
            create_ok, create_err = client.create(
                session_name, accelerator=acc, high_mem=high_mem, timeout=timeout
            )
            if not create_ok:
                # Reconcile aborted/timed-out create: check both by name and `[?]` endpoint diff!
                _cleanup_aborted_create(cfg, client, session_name, res_id, acc, pre_unmapped, create_err or "failed", clock)
                raise ColabError(create_err or "colab new failed")

            # Discover endpoint (and server-reported shape if present) from sessions.json first, falling back to `colab sessions`.
            ent = read_cli_session_entry(session_name, cli_config=client._cli_config)
            if isinstance(ent, dict) and isinstance(ent.get("endpoint"), str) and ent["endpoint"].strip():
                endpoint = ent["endpoint"].strip()
                if isinstance(ent.get("shape"), str) and ent["shape"].strip():
                    shape = ent["shape"].strip()
            else:
                with contextlib.suppress(ColabError):
                    live_after = client.list_sessions(timeout=30.0)
                    match = next((s for s in live_after if s.name == session_name), None)
                    if match is not None:
                        endpoint = match.endpoint
                        if match.shape:
                            shape = normalize_runtime_shape(match.shape, high_mem=bool(high_mem))
                    else:
                        new_u = _find_new_unmapped(live_after, pre_unmapped, acc)
                        if len(new_u) == 1:
                            endpoint = new_u[0].endpoint
                            if new_u[0].shape:
                                shape = normalize_runtime_shape(new_u[0].shape, high_mem=bool(high_mem))

            with contextlib.suppress(ColabError):
                usage_after = client.usage(timeout=20.0)
            if usage_after is not None:
                if usage_after.active_assignments == 1 and usage_after.burn_rate_cu_h > 0.01:
                    rate_cu_h = round(usage_after.burn_rate_cu_h, 4)
                    rate_source = "usage_single"
                elif (
                    usage_after.active_assignments == usage_before.active_assignments + 1
                    and usage_after.burn_rate_cu_h > usage_before.burn_rate_cu_h + 0.01
                ):
                    rate_cu_h = round(usage_after.burn_rate_cu_h - usage_before.burn_rate_cu_h, 4)
                    rate_source = "usage_delta"
        except BaseException:
            if not create_ok:
                raise
            # Interrupted/errored after `colab new` succeeded -> best-effort stop before re-raising!
            client.stop_confirmed(session_name, endpoint=endpoint, timeout=30.0, retries=1)
            with contextlib.suppress(Exception):
                with _ordered_lock(cfg.colab_runtimes_lock, _LOCK_LEVEL_RUNTIMES, timeout=10.0):
                    reg = _load_registry_unlocked(cfg.colab_runtimes_file)
                    rec = reg["runtimes"].get(session_name)
                    if isinstance(rec, dict) and rec.get("reservation_id") == res_id:
                        rec["endpoint"] = endpoint
                        rec["state"] = "stop_pending"
                        rec["stop_reason"] = "interrupted_during_create"
                        _save_registry_unlocked(cfg.colab_runtimes_file, reg)
                        _sync_job_mirror_unlocked(reg, ctx.job_id, ctx.job_dir)
            raise

        # Phase 3: compare-and-swap reservation to `active` under lock (checking tombstone/cancel).
        now3 = clock()
        must_abort_reason: Optional[str] = None
        save_failed = False
        try:
            with _ordered_lock(cfg.colab_runtimes_lock, _LOCK_LEVEL_RUNTIMES, timeout=15.0):
                reg = _load_registry_unlocked(cfg.colab_runtimes_file)
                rec = reg["runtimes"].get(session_name)
                st_post = read_status(files)
                if not isinstance(rec, dict) or rec.get("reservation_id") != res_id or rec.get("state") != "creating":
                    must_abort_reason = "reservation_lost_or_reaped"
                elif ctx.job_id in reg["closed_jobs"]:
                    must_abort_reason = "job_closed_during_create"
                elif is_terminal_value(st_post.get("status")) or files.cancel.exists():
                    must_abort_reason = "job_terminated_during_create"
                else:
                    rec["state"] = "active"
                    rec["endpoint"] = endpoint
                    rec["shape"] = shape
                    rec["created_at"] = round(now3, 2)
                    rec["last_activity_at"] = round(now3, 2)
                    rec["last_accounted_at"] = round(now3, 2)
                    rec["rate_cu_h"] = rate_cu_h
                    rec["rate_source"] = rate_source
                    rec["miss_count"] = 0
                    if usage_after is not None:
                        _record_balance_unlocked(
                            reg, usage_after.balance_cu, now3, burn_rate_cu_h=usage_after.burn_rate_cu_h
                        )
                    _save_registry_unlocked(cfg.colab_runtimes_file, reg)
                    _sync_job_mirror_unlocked(reg, ctx.job_id, ctx.job_dir)
                    final_job_spent = round(float(reg["job_cu"].get(ctx.job_id) or 0.0), 4)
                    final_daily_spent = effective_daily_spent_unlocked(reg, now3)
                    final_budget = _job_budget_from_sources(reg, ctx.job_id, spec)
                    created_snapshot = dict(rec)
        except OSError as exc:
            must_abort_reason = f"registry_write_failed:{type(exc).__name__}"
            save_failed = True

        if must_abort_reason is not None:
            sres = client.stop_confirmed(
                session_name,
                endpoint=endpoint,
                pre_unmapped_endpoints=pre_unmapped if not endpoint else None,
                accelerator=acc,
                timeout=40.0,
                retries=1,
            )
            if sres.confirmed_gone:
                _release_account_claim(policy.cli_config, session_name, cfg.state_dir)
            if not save_failed:
                with contextlib.suppress(Exception):
                    with _ordered_lock(cfg.colab_runtimes_lock, _LOCK_LEVEL_RUNTIMES, timeout=10.0):
                        reg = _load_registry_unlocked(cfg.colab_runtimes_file)
                        rec = reg["runtimes"].get(session_name)
                        if isinstance(rec, dict) and rec.get("reservation_id") == res_id:
                            rec["endpoint"] = endpoint
                            rec["state"] = "stopped" if sres.confirmed_gone else "stop_pending"
                            rec["stopped_at"] = round(clock(), 2) if sres.confirmed_gone else None
                            rec["stop_reason"] = must_abort_reason
                            _save_registry_unlocked(cfg.colab_runtimes_file, reg)
                            _sync_job_mirror_unlocked(reg, ctx.job_id, ctx.job_dir)
            raise ColabPolicyError(
                f"Aborted and released runtime '{session_name}': {must_abort_reason}."
            )

        warnings = _check_budget_warnings(final_job_spent, final_budget, final_daily_spent, policy.daily_cu)
        out: dict[str, Any] = {
            "ok": True,
            "session": session_name,
            "job_id": ctx.job_id,
            "accelerator": acc,
            "shape": shape,
            "endpoint": endpoint,
            "high_mem": bool(high_mem),
            "rate_cu_h": rate_cu_h,
            "rate_source": rate_source,
            "created_at": utc_iso_now(created_snapshot["created_at"]),
            "balance_cu": usage_after.balance_cu if usage_after else usage_before.balance_cu,
            "job_cu_spent": final_job_spent,
            "job_budget_cu": final_budget,
            "daily_cu_spent": final_daily_spent,
            "daily_budget_cu": policy.daily_cu,
        }
        if warnings:
            out["budget_warnings"] = warnings
        return out


def _cleanup_aborted_create(
    cfg: WorkfusionConfig,
    client: ColabClient,
    session_name: str,
    res_id: str,
    accelerator: str,
    pre_unmapped: list[dict[str, Any]],
    err_msg: str,
    clock: Callable[[], float],
) -> None:
    """Adopt & stop any VM materialized during an unclean `colab new` (by name or `[?]` diff)."""
    new_state = "failed"
    reason = f"create_failed: {sanitize_diagnostic(err_msg, limit=120)}"
    adopted_ep: Optional[str] = None
    suspect_eps: list[str] = []
    try:
        live = client.list_sessions(timeout=30.0)
        by_name = next((s for s in live if s.name == session_name), None)
        if by_name is not None:
            adopted_ep = by_name.endpoint
            sres = client.stop_confirmed(session_name, endpoint=adopted_ep, timeout=30.0, retries=1)
            new_state = "stopped" if sres.confirmed_gone else "stop_pending"
            reason = "aborted_create_stopped_by_name"
        else:
            new_unmapped = _find_new_unmapped(live, pre_unmapped, accelerator)
            if len(new_unmapped) == 1:
                adopted_ep = new_unmapped[0].endpoint
                sres = client.stop_confirmed("?", endpoint=adopted_ep, timeout=30.0, retries=1)
                new_state = "stopped" if sres.confirmed_gone else "stop_pending"
                reason = "aborted_create_adopted_unmapped"
            elif len(new_unmapped) > 1:
                new_state = "orphan_suspect"
                suspect_eps = [s.endpoint for s in new_unmapped]
                reason = f"ambiguous_unmapped_after_failed_create ({len(new_unmapped)} candidates)"
    except ColabError:
        # Couldn't even inspect server; leave as orphan_suspect so poller checks later.
        new_state = "orphan_suspect"
        reason = "create_failed_unverified_server_state"

    now = round(clock(), 2)
    with contextlib.suppress(Exception):
        with _ordered_lock(cfg.colab_runtimes_lock, _LOCK_LEVEL_RUNTIMES, timeout=10.0):
            reg = _load_registry_unlocked(cfg.colab_runtimes_file)
            rec = reg["runtimes"].get(session_name)
            if isinstance(rec, dict) and rec.get("reservation_id") == res_id:
                rec["state"] = new_state
                if adopted_ep:
                    rec["endpoint"] = adopted_ep
                if suspect_eps:
                    rec["suspect_endpoints"] = suspect_eps
                if new_state == "stopped":
                    rec["stopped_at"] = now
                rec["stop_reason"] = reason
                _save_registry_unlocked(cfg.colab_runtimes_file, reg)
                if rec.get("job_id"):
                    _sync_job_mirror_unlocked(reg, str(rec["job_id"]), rec.get("job_dir"))


def stop_runtime(
    config: WorkfusionConfig,
    ctx: CallerContext,
    session_name: str,
    *,
    reason: str = "requested",
    timeout: float = 40.0,
    client_factory: Optional[Callable[[WorkfusionConfig, ColabPolicy], ColabClient]] = None,
    now_fn: Optional[Callable[[], float]] = None,
) -> dict[str, Any]:
    """Stop one `wf-...` runtime with ownership verification and server-confirmed teardown."""
    clock = now_fn or time.time
    cfg = dataclasses.replace(config, state_dir=ctx.state_dir) if ctx.state_dir != config.state_dir else config
    rec = _verify_session_access(cfg, ctx, session_name, allow_coordinator_any_wf=(not ctx.is_worker))
    spec = read_json(ctx.job_dir / "spec.json", default=None) if ctx.job_dir else None
    policy = load_effective_policy(cfg, ctx, spec)
    client = client_factory(cfg, policy) if client_factory else ColabClient(cfg, policy=policy)

    endpoint = rec.get("endpoint") if isinstance(rec.get("endpoint"), str) else None
    # Mark `stopping` under lock BEFORE running subprocess.
    now0 = clock()
    pre_u_stop: Optional[list[dict[str, Any]]] = None
    acc_stop: str = "T4"
    with _ordered_lock(cfg.colab_runtimes_lock, _LOCK_LEVEL_RUNTIMES, timeout=15.0):
        reg = _load_registry_unlocked(cfg.colab_runtimes_file)
        _accrue_all_unlocked(reg, now0)
        cur = reg["runtimes"].get(session_name)
        if isinstance(cur, dict):
            if cur.get("endpoint"):
                endpoint = str(cur["endpoint"])
            elif isinstance(cur.get("pre_unmapped_endpoints"), list):
                pre_u_stop = list(cur["pre_unmapped_endpoints"])
            acc_stop = str(cur.get("accelerator") or "T4")
            if cur.get("state") in ("active", "creating", "stop_pending", "orphan_suspect"):
                cur["state"] = "stopping"
                cur["stopping_pid"] = os.getpid()
            _save_registry_unlocked(cfg.colab_runtimes_file, reg)

    from .colab_relay import runtime_op_serialize_lock

    lock_cm = (
        runtime_op_serialize_lock(cfg.state_dir, session_name, timeout=min(10.0, max(2.0, timeout)))
        if not ctx.is_worker
        else contextlib.nullcontext(True)
    )
    with lock_cm as got_rt_lock:
        if not got_rt_lock:
            logger.warning("Timed out waiting for runtime_op_serialize_lock before stopping '%s'; proceeding.", session_name)
        sres = client.stop_confirmed(
            session_name,
            endpoint=endpoint,
            pre_unmapped_endpoints=pre_u_stop if not endpoint else None,
            accelerator=acc_stop,
            timeout=timeout,
            retries=1,
        )
    if sres.confirmed_gone:
        _release_account_claim(policy.cli_config, session_name, cfg.state_dir)
    now1 = clock()
    with _ordered_lock(cfg.colab_runtimes_lock, _LOCK_LEVEL_RUNTIMES, timeout=15.0):
        reg = _load_registry_unlocked(cfg.colab_runtimes_file)
        _accrue_all_unlocked(reg, now1)
        cur = reg["runtimes"].get(session_name)
        if isinstance(cur, dict):
            if sres.confirmed_gone:
                cur["state"] = "stopped"
                cur["stopped_at"] = round(now1, 2)
                cur["stop_reason"] = reason
                cur.pop("stopping_pid", None)
                cur["leases"] = []
            else:
                cur["state"] = "stop_pending"
                cur["stop_reason"] = f"{reason} (pending: {sres.error or 'unconfirmed'})"
                cur.pop("stopping_pid", None)
            _save_registry_unlocked(cfg.colab_runtimes_file, reg)
            if cur.get("job_id"):
                _sync_job_mirror_unlocked(reg, str(cur["job_id"]), cur.get("job_dir"))
            cu_spent = round(float(cur.get("cu_spent") or 0.0), 4)
        else:
            cu_spent = 0.0

    return {
        "ok": sres.confirmed_gone,
        "session": session_name,
        "endpoint": endpoint,
        "confirmed_gone": sres.confirmed_gone,
        "already_gone": sres.already_gone,
        "state": "stopped" if sres.confirmed_gone else "stop_pending",
        "cu_spent": cu_spent,
        "error": sres.error,
    }


def reopen_job_colab_lease(
    config: WorkfusionConfig,
    job_id: str,
) -> bool:
    """Remove per-job tombstone (`closed_jobs[job_id]`) when a job is reopened via `continue`.

    Preserves `job_cu` spend so continuing a job never resets its per-job CU budget.
    Fast no-op when `runtimes.json` does not exist or `job_id` is not closed.
    """
    reg_path = config.colab_runtimes_file
    if not reg_path.exists():
        return False
    with _ordered_lock(config.colab_runtimes_lock, _LOCK_LEVEL_RUNTIMES, timeout=15.0):
        reg = _load_registry_unlocked(reg_path)
        if job_id not in reg.get("closed_jobs", {}):
            return False
        reg["closed_jobs"].pop(job_id, None)
        _save_registry_unlocked(reg_path, reg)
        return True


def reap_job_runtimes(
    config: WorkfusionConfig,
    job_id: str,
    *,
    reason: str = "job_terminal",
    close_job: bool = True,
    per_runtime_timeout: float = 20.0,
    client_factory: Optional[Callable[[WorkfusionConfig, ColabPolicy], ColabClient]] = None,
    now_fn: Optional[Callable[[], float]] = None,
) -> dict[str, Any]:
    """Stop every non-stopped Colab runtime belonging to `job_id` and set per-job tombstone.

    Safe to call while holding `runner.lock` (level 3): acquires only `colab_runtimes.lock` (level 4)
    and never runs subprocesses while holding `colab_runtimes.lock`.
    Fast no-op when `runtimes.json` has no records for `job_id` and `close_job` doesn't need to wait.
    """
    clock = now_fn or time.time
    reg_path = config.colab_runtimes_file
    if not close_job and not reg_path.exists():
        return {"job_id": job_id, "stopped": [], "pending": [], "cu_spent": 0.0}

    targets: list[tuple[str, Optional[str], str, list[dict[str, Any]], str]] = []
    job_dir_str: Optional[str] = None
    now0 = clock()

    # Fast check: if runtimes.json doesn't exist yet and no job used colab, still record tombstone only
    # when colab directory already exists or caller explicitly reaps a colab job.
    if not reg_path.exists() and not config.colab_dir.exists():
        return {"job_id": job_id, "stopped": [], "pending": [], "cu_spent": 0.0}

    with _ordered_lock(config.colab_runtimes_lock, _LOCK_LEVEL_RUNTIMES, timeout=15.0):
        reg = _load_registry_unlocked(reg_path)
        _accrue_all_unlocked(reg, now0)
        if close_job:
            reg["closed_jobs"][job_id] = round(now0, 2)
        for name, rec in reg["runtimes"].items():
            if not isinstance(rec, dict) or rec.get("job_id") != job_id:
                continue
            if rec.get("job_dir"):
                job_dir_str = str(rec["job_dir"])
            rst = str(rec.get("state") or "")
            if rst in ("active", "creating", "stopping", "stop_pending"):
                rec["state"] = "stopping"
                rec["stopping_pid"] = os.getpid()
                ep = str(rec["endpoint"]) if isinstance(rec.get("endpoint"), str) and rec["endpoint"] else None
                pre_u = rec.get("pre_unmapped_endpoints") if isinstance(rec.get("pre_unmapped_endpoints"), list) else []
                targets.append((name, ep, str(rec.get("accelerator") or "T4"), list(pre_u), rst))
        cu_now = round(float(reg["job_cu"].get(job_id) or 0.0), 4)
        _save_registry_unlocked(reg_path, reg)
        if job_dir_str:
            _sync_job_mirror_unlocked(reg, job_id, job_dir_str)

    if not targets:
        return {"job_id": job_id, "stopped": [], "pending": [], "cu_spent": cu_now}

    policy = policy_from_config(config)
    client = client_factory(config, policy) if client_factory else ColabClient(config, policy=policy)
    stopped: list[str] = []
    pending: list[str] = []
    suspects: list[str] = []

    for name, ep, acc, pre_u, prev_state in targets:
        try:
            # If a `creating` reservation never recorded an endpoint, try `[?]` diff adoption too.
            adopted_ep = ep
            if adopted_ep is None and prev_state == "creating":
                with contextlib.suppress(ColabError):
                    live = client.list_sessions(timeout=min(20.0, per_runtime_timeout))
                    by_name = next((s for s in live if s.name == name), None)
                    if by_name is not None:
                        adopted_ep = by_name.endpoint
                    else:
                        nu = _find_new_unmapped(live, pre_u, acc)
                        if len(nu) == 1:
                            adopted_ep = nu[0].endpoint
                        elif len(nu) > 1:
                            suspects.append(name)
                            with _ordered_lock(config.colab_runtimes_lock, _LOCK_LEVEL_RUNTIMES, timeout=10.0):
                                reg = _load_registry_unlocked(reg_path)
                                r = reg["runtimes"].get(name)
                                if isinstance(r, dict):
                                    r["state"] = "orphan_suspect"
                                    r["suspect_endpoints"] = [s.endpoint for s in nu]
                                    r["stop_reason"] = f"{reason}: ambiguous_unmapped"
                                    r.pop("stopping_pid", None)
                                    _save_registry_unlocked(reg_path, reg)
                                    if job_dir_str:
                                        _sync_job_mirror_unlocked(reg, job_id, job_dir_str)
                            continue
            from .colab_relay import runtime_op_serialize_lock

            with runtime_op_serialize_lock(config.state_dir, name, timeout=min(10.0, max(2.0, per_runtime_timeout))) as got_rt_lock:
                if not got_rt_lock:
                    logger.warning("Timed out waiting for runtime_op_serialize_lock before reaping '%s'; proceeding.", name)
                sres = client.stop_confirmed(
                    name,
                    endpoint=adopted_ep,
                    pre_unmapped_endpoints=pre_u if not adopted_ep else None,
                    accelerator=acc,
                    timeout=per_runtime_timeout,
                    retries=1,
                )
            if sres.confirmed_gone:
                _release_account_claim(policy.cli_config, name, config.state_dir)
        except Exception as exc:  # noqa: BLE001 - never fail terminal commit on Colab error
            sres = StopResult(stopped=False, confirmed_gone=False, error=sanitize_diagnostic(exc, limit=160))

        now_i = clock()
        with _ordered_lock(config.colab_runtimes_lock, _LOCK_LEVEL_RUNTIMES, timeout=10.0):
            reg = _load_registry_unlocked(reg_path)
            _accrue_all_unlocked(reg, now_i)
            r = reg["runtimes"].get(name)
            if isinstance(r, dict):
                if adopted_ep and not r.get("endpoint"):
                    r["endpoint"] = adopted_ep
                r.pop("stopping_pid", None)
                if sres.confirmed_gone:
                    r["state"] = "stopped"
                    r["stopped_at"] = round(now_i, 2)
                    r["stop_reason"] = reason
                    r["leases"] = []
                    stopped.append(name)
                else:
                    r["state"] = "stop_pending"
                    r["stop_reason"] = f"{reason} (pending: {sres.error or 'unconfirmed'})"
                    pending.append(name)
            cu_now = round(float(reg["job_cu"].get(job_id) or 0.0), 4)
            _save_registry_unlocked(reg_path, reg)
            if job_dir_str:
                _sync_job_mirror_unlocked(reg, job_id, job_dir_str)

    out: dict[str, Any] = {"job_id": job_id, "stopped": stopped, "pending": pending, "cu_spent": cu_now}
    if suspects:
        out["orphan_suspects"] = suspects
    return out


# ---------------------------------------------------------------------------- busy / idle probe

_BUSY_PROBE_CODE = r"""
import os, subprocess
busy = False
# 1. Active GPU compute apps
try:
    r = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
        capture_output=True, text=True, timeout=5, check=False,
    )
    if r.returncode == 0:
        for ln in r.stdout.splitlines():
            if ln.strip().isdigit():
                busy = True
                break
except Exception:
    pass
# 2. Recorded detached PIDs in /tmp/wf_pids.txt
if not busy and os.path.isfile("/tmp/wf_pids.txt"):
    try:
        for ln in open("/tmp/wf_pids.txt", "r", encoding="utf-8", errors="replace"):
            tok = ln.strip().split()
            if tok and tok[0].isdigit():
                pid = int(tok[0])
                if pid > 1 and os.path.isdir(f"/proc/{pid}"):
                    st = ""
                    try:
                        st = open(f"/proc/{pid}/stat", "r", encoding="utf-8", errors="replace").read()
                    except OSError:
                        pass
                    rp = st.rfind(")")
                    if rp != -1 and st[rp+2:rp+3] != "Z":
                        busy = True
                        break
    except OSError:
        pass
# 3. Non-system user processes referencing /content (excluding self, ancestors, jupyter/colab daemons)
if not busy:
    anc = set()
    cur = os.getpid()
    for _ in range(32):
        anc.add(cur)
        try:
            st = open(f"/proc/{cur}/stat", "r", encoding="utf-8", errors="replace").read()
            rp = st.rfind(")")
            pp = int(st[rp+2:].split()[1]) if rp != -1 else 0
        except Exception:
            break
        if pp <= 1 or pp in anc:
            break
        cur = pp
    skip = (
        "ipykernel", "jupyter", "colab", "dap_multiplexer", "language_service",
        "oom_monitor", "sshd", "drive", "node ", "tini", "dumb-init",
    )
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        pid = int(entry)
        if pid <= 1 or pid in anc:
            continue
        try:
            st = open(f"/proc/{pid}/stat", "r", encoding="utf-8", errors="replace").read()
            rp = st.rfind(")")
            if rp != -1 and st[rp+2:rp+3] == "Z":
                continue
            cmd = open(f"/proc/{pid}/cmdline", "rb").read().replace(b"\x00", b" ").decode("utf-8", "replace").strip()
            if not cmd:
                continue
            low = cmd.lower()
            if any(k in low for k in skip):
                continue
            if "/content" in cmd:
                busy = True
                break
            cwd = os.readlink(f"/proc/{pid}/cwd")
            if (cwd == "/content" or cwd.startswith("/content/")) and not low.endswith(("bash", "sh", "zsh")):
                busy = True
                break
        except OSError:
            continue
print("WF_BUSY=1" if busy else "WF_BUSY=0")
""".strip()


def probe_runtime_busy(
    client: ColabClient, session_name: str, *, timeout: float = 15.0, tick_cb: Optional[TickCallback] = None
) -> Optional[bool]:
    """Return True if a kernel cell or detached process of ours is busy, False if idle, None if probe failed."""
    # 1. Zero-exec Jupyter REST kernel state check first (never queues behind a blocking cell!).
    http = client.http_for_session(session_name, refresh=False, timeout=min(8.0, timeout))
    if http is not None:
        kernels = http.list_kernels(timeout=min(8.0, timeout))
        if kernels:
            if any(str(k.get("execution_state") or "").lower() in ("busy", "starting") for k in kernels):
                return True
    # 2. Short read-only exec check for GPU apps, /tmp/wf_pids.txt, and detached /content processes.
    try:
        res = client.exec_code(
            session_name,
            code=_BUSY_PROBE_CODE,
            timeout=timeout,
            wall_timeout=max(timeout + 10.0, 20.0),
            tick_cb=tick_cb,
        )
    except ColabError:
        return None
    if res.aborted or res.timed_out or res.returncode != 0:
        return None
    for ln in reversed(res.stdout.splitlines()):
        s = ln.strip()
        if s == "WF_BUSY=1":
            return True
        if s == "WF_BUSY=0":
            return False
    return None


# ---------------------------------------------------------------------------- orphan / budget / idle reconciler

BusyCheckFn = Callable[[ColabClient, str], Optional[bool]]


def reconcile_and_reap(
    config: WorkfusionConfig,
    *,
    client: Optional[ColabClient] = None,
    busy_check_fn: Optional[BusyCheckFn] = None,
    recover_parked_fn: Optional[Callable[[list[str]], dict[str, Any]]] = None,
    now_fn: Optional[Callable[[], float]] = None,
    tick_cb: Optional[TickCallback] = None,
    stop_timeout: float = 25.0,
) -> dict[str, Any]:
    """Reconcile live Colab sessions against `<state_dir>/colab/runtimes.json` and reap leaks.

    NEVER stops any non-`wf-` runtime (only adopts `[?]` when its endpoint matches an active
    tracked record in our registry or matches a unique `[?]` diff of a dead `creating` record).
    Returns a structured dict including `usage`, `live`, `reaped`, `pending`, `orphan_suspects`,
    `non_wf_warning`, `daily_spent_cu`, and `active_rows` for `colab_status.json`.
    """
    clock = now_fn or time.time
    policy = policy_from_config(config)
    cli = client or ColabClient(config, policy=policy)
    busy_fn = busy_check_fn or (lambda c, s: probe_runtime_busy(c, s, timeout=15.0, tick_cb=tick_cb))

    usage = cli.usage(timeout=30.0, tick_cb=tick_cb)
    live = cli.list_sessions(timeout=30.0, tick_cb=tick_cb)
    now = clock()

    store = JobStore(config.jobs_index_dir)
    live_by_name = {s.name: s for s in live if not s.is_unmapped}
    live_by_ep = {s.endpoint: s for s in live if s.endpoint}

    to_stop: list[tuple[str, Optional[str], str]] = []  # (name, endpoint, reason)
    to_check_idle: list[tuple[str, Optional[str]]] = []
    # Owner fingerprint seen in Step 1 for each idle candidate; any later difference in this pass
    # (park entered / left, runner restart, resume stamp) cancels the idle stop.
    idle_owner_fp: dict[str, dict[str, Any]] = {}
    grace_min = effective_resume_grace_min(policy)
    dead_parked_to_recover: list[str] = []
    orphan_suspects: list[str] = []
    touched_jobs: set[tuple[str, Optional[str]]] = set()
    non_wf_warning: Optional[str] = None

    # Step 1: inspect & accrue under runtimes lock (NO subprocesses inside lock!).
    with _ordered_lock(config.colab_runtimes_lock, _LOCK_LEVEL_RUNTIMES, timeout=15.0):
        reg = _load_registry_unlocked(config.colab_runtimes_file)
        touched_jobs |= _accrue_all_unlocked(reg, now)
        _record_balance_unlocked(reg, usage.balance_cu, now, burn_rate_cu_h=usage.burn_rate_cu_h)

        # Single-runtime rate calibration ONLY when the lone server assignment is our tracked runtime.
        if usage.active_assignments == 1 and len(live) == 1 and usage.burn_rate_cu_h > 0.01:
            sole = live[0]
            for rname, rrec in reg["runtimes"].items():
                if not isinstance(rrec, dict) or rrec.get("state") != "active":
                    continue
                if (sole.name == rname) or (rrec.get("endpoint") and sole.endpoint == rrec["endpoint"]):
                    if rrec.get("rate_source") == "fallback_estimate":
                        rrec["rate_cu_h"] = round(usage.burn_rate_cu_h, 4)
                        rrec["rate_source"] = "usage_calibrated"
                        if rrec.get("job_id"):
                            touched_jobs.add((str(rrec["job_id"]), rrec.get("job_dir")))
                    break

        daily_spent = effective_daily_spent_unlocked(
            reg, now, current_balance=usage.balance_cu, current_burn_rate=usage.burn_rate_cu_h
        )
        daily_exceeded = policy.daily_cu > 0.0 and daily_spent >= policy.daily_cu

        # Track which endpoints belong to our active (non-historical) records (within bounded age).
        active_tracked_eps: set[str] = set()
        for rname, rrec in reg["runtimes"].items():
            if not isinstance(rrec, dict):
                continue
            rst = str(rrec.get("state") or "")
            if rst not in _ACTIVE_RECORD_STATES:
                continue
            ref_ts = float(rrec.get("created_at") or rrec.get("reserved_at") or 0.0)
            ep = str(rrec["endpoint"]) if isinstance(rrec.get("endpoint"), str) and rrec["endpoint"] else None
            if ep and (ref_ts <= 0.0 or (now - ref_ts) <= UNMAPPED_ADOPT_MAX_AGE_S):
                active_tracked_eps.add(ep)

            # Locate corresponding live server entry (by name or active endpoint).
            matched_live = live_by_name.get(rname) or (live_by_ep.get(ep) if ep and ep in active_tracked_eps else None)

            if rst == "orphan_suspect":
                if matched_live is not None:
                    orphan_suspects.append(rname)
                else:
                    # Check if any suspect endpoints are still live as `[?]`.
                    seps = rrec.get("suspect_endpoints") if isinstance(rrec.get("suspect_endpoints"), list) else []
                    still = [e for e in seps if e in live_by_ep and live_by_ep[e].is_unmapped]
                    if still:
                        rrec["suspect_endpoints"] = still
                        orphan_suspects.append(rname)
                    else:
                        rrec["state"] = "stopped"
                        rrec["stopped_at"] = round(now, 2)
                        rrec["stop_reason"] = (rrec.get("stop_reason") or "orphan_suspect") + " (resolved: gone)"
                continue

            if rst == "creating":
                alive_creator = _pid_matches(rrec.get("pid"), rrec.get("pid_identity"))
                age_s = now - float(rrec.get("reserved_at") or now)
                if alive_creator and age_s < STALE_CREATING_SECONDS:
                    continue
                if matched_live is not None:
                    rrec["endpoint"] = matched_live.endpoint
                    rrec["state"] = "stopping"
                    to_stop.append((rname, matched_live.endpoint, "creator_crashed"))
                else:
                    pre_u = rrec.get("pre_unmapped_endpoints") if isinstance(rrec.get("pre_unmapped_endpoints"), list) else []
                    nu = _find_new_unmapped(live, pre_u, str(rrec.get("accelerator") or "T4"))
                    if len(nu) == 1:
                        rrec["endpoint"] = nu[0].endpoint
                        rrec["state"] = "stopping"
                        to_stop.append((rname, nu[0].endpoint, "creator_crashed_adopted"))
                    elif len(nu) > 1:
                        rrec["state"] = "orphan_suspect"
                        rrec["suspect_endpoints"] = [s.endpoint for s in nu]
                        rrec["stop_reason"] = "creator_crashed_ambiguous_unmapped"
                        orphan_suspects.append(rname)
                    else:
                        rrec["state"] = "failed"
                        rrec["stop_reason"] = "creator_crashed_no_runtime"
                if rrec.get("job_id"):
                    touched_jobs.add((str(rrec["job_id"]), rrec.get("job_dir")))
                continue

            if rst == "stopping":
                if _pid_matches(rrec.get("stopping_pid"), None):
                    continue
                # Previous stopper died; promote to stop_pending.
                rrec["state"] = "stop_pending"
                rst = "stop_pending"

            if matched_live is None and not ep:
                # Without a recorded endpoint, check for new unmapped `[?]` before treating as missing.
                pre_u = rrec.get("pre_unmapped_endpoints") if isinstance(rrec.get("pre_unmapped_endpoints"), list) else []
                nu = _find_new_unmapped(live, pre_u, str(rrec.get("accelerator") or "T4"))
                if len(nu) == 1:
                    matched_live = nu[0]
                    ep = nu[0].endpoint
                    rrec["endpoint"] = ep
                    active_tracked_eps.add(ep)
                elif len(nu) > 1:
                    rrec["state"] = "orphan_suspect"
                    rrec["suspect_endpoints"] = [s.endpoint for s in nu]
                    rrec["stop_reason"] = "missing_endpoint_ambiguous_unmapped"
                    orphan_suspects.append(rname)
                    if rrec.get("job_id"):
                        touched_jobs.add((str(rrec["job_id"]), rrec.get("job_dir")))
                    continue

            if matched_live is None:
                # Require 2 consecutive successful listings showing absence before declaring gone
                # (immediately confirm if already stop_pending).
                misses = int(rrec.get("miss_count") or 0) + 1
                rrec["miss_count"] = misses
                if rst == "stop_pending" or misses >= 2:
                    rrec["state"] = "stopped"
                    rrec["stopped_at"] = round(now, 2)
                    if rst != "stop_pending":
                        rrec["stop_reason"] = "gone_on_server"
                    rrec["leases"] = []
                    if rrec.get("job_id"):
                        touched_jobs.add((str(rrec["job_id"]), rrec.get("job_dir")))
                continue

            # Confirmed live on server -> reset miss_count & update endpoint/shape if available.
            rrec["miss_count"] = 0
            if matched_live.endpoint and not ep:
                rrec["endpoint"] = matched_live.endpoint
                ep = matched_live.endpoint
            if matched_live.shape:
                norm_sh = normalize_runtime_shape(matched_live.shape, high_mem=bool(rrec.get("high_mem")))
                if rrec.get("shape") != norm_sh:
                    rrec["shape"] = norm_sh
                    if rrec.get("job_id"):
                        touched_jobs.add((str(rrec["job_id"]), rrec.get("job_dir")))

            if rst == "stop_pending":
                to_stop.append((rname, ep, str(rrec.get("stop_reason") or "retry_stop")))
                continue

            # `active` runtime: inspect owning job state.
            jid = str(rrec.get("job_id") or "")
            jdir = store.job_dir(jid) if jid else None
            if jdir is None or not jdir.is_dir():
                to_stop.append((rname, ep, "orphan_unknown_job"))
                continue
            jfiles = JobFiles(jdir)
            jst = read_status(jfiles)
            jstatus = jst.get("status")
            if is_terminal_value(jstatus) or jid in reg["closed_jobs"]:
                to_stop.append((rname, ep, "orphan_terminal_job"))
                continue

            r_alive = runner_alive(jfiles)
            is_parked = job_effectively_parked(jfiles, jst, runner_is_alive=r_alive)

            # Remember the owner's state across passes. A change (left a park / quota wait,
            # runner restarted, new attempt) opens an idle grace measured from the owner's own stamp
            # (`resumed_at` / `runner_started_at`) or, for runners that write no stamp, from this
            # observation; the idle reaper never acts on this runtime in the pass that saw the change.
            owner_fp = _owner_fingerprint(jst, is_parked)
            prev_owner_fp = rrec.get("owner_seen")
            owner_changed = _owner_fingerprint_changed(prev_owner_fp, owner_fp)
            if prev_owner_fp != owner_fp:
                rrec["owner_seen"] = owner_fp
            if owner_changed:
                rrec["owner_changed_at"] = round(now, 2)
                stamped = any(
                    owner_fp.get(k) is not None and owner_fp.get(k) != prev_owner_fp.get(k)
                    for k in ("resumed_at", "runner_started_at")
                )
                if not is_parked:
                    rrec["idle_grace_reason"] = _owner_change_reason(prev_owner_fp, owner_fp)
                    if not stamped:
                        # Legacy runner without a resume stamp: measure the grace from this observation.
                        rrec["idle_grace_from"] = round(now, 2)

            # Budget caps apply to BOTH RUNNING and PARKED jobs so nothing drains CU overnight.
            spec_obj = read_json(jfiles.spec, default=None) or {}
            j_budget = _job_budget_from_sources(reg, jid, spec_obj)
            j_spent = float(reg["job_cu"].get(jid) or 0.0)
            if j_spent >= j_budget:
                to_stop.append((rname, ep, "budget_exceeded"))
                continue
            if daily_exceeded:
                to_stop.append((rname, ep, "daily_budget_exceeded"))
                continue

            if is_parked:
                if jfiles.cancel.exists():
                    to_stop.append((rname, ep, "parked_job_cancelled"))
                    continue
                if not r_alive:
                    # Prefer recovering the dead parked runner; reap only if past deadline + grace.
                    pstate = read_json(jfiles.park_state, default=None)
                    raw_until = (
                        pstate.get("until") if isinstance(pstate, dict)
                        else (jst.get("parked", {}).get("until") if isinstance(jst.get("parked"), dict) else None)
                    )
                    if isinstance(raw_until, (int, float)) and now > (float(raw_until) + PARK_ABANDON_GRACE_S):
                        to_stop.append((rname, ep, "park_timeout_abandoned"))
                    elif jid not in dead_parked_to_recover:
                        dead_parked_to_recover.append(jid)
                # PARKED jobs (and waking jobs waiting for a concurrency slot) are EXEMPT from idle reaping!
                continue

            # Non-parked QUEUED / RUNNING job: check if runner died unexpectedly.
            if not r_alive:
                # A reopened job (continue / engine handover) gets the same start grace as a new one.
                created_at = max(float(jst.get("created_at") or 0.0), float(jst.get("reopened_at") or 0.0))
                if jst.get("runner_started_at") or (created_at > 0.0 and (now - created_at) > RUNNER_START_GRACE_S):
                    to_stop.append((rname, ep, "owner_runner_dead"))
                    continue

            # Idle check ONLY for active non-parked jobs with NO live in-flight operation leases, never in
            # the pass that observed an owner state change, and never inside the post-resume grace.
            live_leases = _prune_dead_leases(rrec, now)
            rrec["leases"] = live_leases
            if (
                policy.idle_min > 0.0
                and not live_leases
                and not owner_changed
                and not in_resume_grace(jst, rrec, now, grace_min)
            ):
                idle_m = _runtime_idle_minutes(rrec, now)
                if idle_m >= policy.idle_min:
                    to_check_idle.append((rname, ep))
                    idle_owner_fp[rname] = owner_fp

        # Live `wf-` sessions completely unknown to our registry -> candidate orphan!
        # NEVER touch non-`wf-` sessions (user's manual runtimes), unmapped `[?]` not in registry,
        # or `wf-` sessions actively claimed by another state directory sharing this account.
        unknown_wf_candidates: list[tuple[str, str]] = []
        for s in live:
            if s.is_wf and s.name not in reg["runtimes"]:
                unknown_wf_candidates.append((s.name, s.endpoint))

        # Visibility warning (never stop!) if a non-`wf-` session appears while any colab job is active.
        has_active_wf = any(
            isinstance(r, dict) and r.get("state") in ("active", "creating")
            for r in reg["runtimes"].values()
        )
        non_wf_live = [
            s for s in live
            if not s.is_wf and s.endpoint not in active_tracked_eps
        ]
        if has_active_wf and non_wf_live:
            labels = ", ".join(f"{s.name}({s.accelerator})" for s in non_wf_live[:4])
            non_wf_warning = f"Untracked non-wf Colab runtime(s) active (left untouched): {labels}"
        reg["last_non_wf_warning"] = non_wf_warning

        for jid, jdir_s in touched_jobs:
            _sync_job_mirror_unlocked(reg, jid, jdir_s)
        _save_registry_unlocked(config.colab_runtimes_file, reg)

    for u_name, u_ep in unknown_wf_candidates:
        owner_sd = _claimed_by_other_state_dir(policy.cli_config, u_name, config.state_dir)
        if owner_sd is None:
            to_stop.append((u_name, u_ep, "orphan_unknown_session"))

    # Step 2: attempt recovery of dead parked runners holding active runtimes (outside all runtimes locks).
    if dead_parked_to_recover and recover_parked_fn is not None:
        with contextlib.suppress(Exception):
            rec_out = recover_parked_fn(dead_parked_to_recover)
            failed_ids = set(rec_out.get("failed") or ()) if isinstance(rec_out, dict) else set()
            if failed_ids:
                reg_snap = _load_registry_unlocked(config.colab_runtimes_file)
                for rname, rrec in reg_snap["runtimes"].items():
                    if (isinstance(rrec, dict) and rrec.get("job_id") in failed_ids
                            and rrec.get("state") == "active"):
                        ep = str(rrec["endpoint"]) if rrec.get("endpoint") else None
                        to_stop.append((rname, ep, "park_recovery_failed"))

    # Step 3: run read-only busy probes for idle candidates (outside lock!).
    for rname, ep in to_check_idle:
        if tick_cb is not None and tick_cb():
            break
        busy = busy_fn(cli, rname)
        if busy is True:
            _record_activity(config, rname, busy_only=True)
        elif busy is False:
            # Re-verify no new lease or park transition started while probing.
            reg_chk = _load_registry_unlocked(config.colab_runtimes_file)
            rchk = reg_chk["runtimes"].get(rname)
            if isinstance(rchk, dict) and rchk.get("state") == "active":
                if not _prune_dead_leases(rchk, clock()):
                    jid = str(rchk.get("job_id") or "")
                    jdir = store.job_dir(jid) if jid else None
                    if jdir is not None and jdir.is_dir():
                        jfiles = JobFiles(jdir)
                        st_chk = read_status(jfiles)
                        parked_chk = job_effectively_parked(jfiles, st_chk)
                        fp_chk = _owner_fingerprint(st_chk, parked_chk)
                        if (
                            not parked_chk
                            and not _owner_fingerprint_changed(idle_owner_fp.get(rname), fp_chk)
                            and not in_resume_grace(st_chk, rchk, clock(), grace_min)
                        ):
                            to_stop.append((rname, ep, "idle_timeout"))

    # Step 4: execute confirmed stops outside `colab_runtimes.lock`.
    reaped: list[dict[str, Any]] = []
    pending: list[dict[str, Any]] = []
    stopped_names: set[str] = set()
    seen_stop_keys: set[str] = set()
    for rname, ep, reason in to_stop:
        if rname in seen_stop_keys:
            continue
        seen_stop_keys.add(rname)
        if tick_cb is not None and tick_cb():
            break
        # Double-check runner liveness for park_timeout_abandoned right before stop to avoid racing recovery.
        if reason == "park_timeout_abandoned":
            rec_now = runtime_record_info(config.state_dir, rname)
            jid_now = str(rec_now.get("job_id") or "") if isinstance(rec_now, dict) else ""
            jdir_now = store.job_dir(jid_now) if jid_now else None
            if jdir_now is not None and runner_alive(JobFiles(jdir_now)):
                continue
        # Atomic CAS immediately before stop: prevents killing a runtime that just received
        # a fresh op lease, activity, or park transition (especially for `idle_timeout`).
        pre_u_arg: Optional[list[dict[str, Any]]] = None
        acc_arg: str = "T4"
        if reason != "orphan_unknown_session":
            skip_stop = False
            with _ordered_lock(config.colab_runtimes_lock, _LOCK_LEVEL_RUNTIMES, timeout=15.0):
                reg_cas = _load_registry_unlocked(config.colab_runtimes_file)
                rcas = reg_cas["runtimes"].get(rname)
                if isinstance(rcas, dict):
                    rst_cas = rcas.get("state")
                    if rst_cas == "stopped":
                        skip_stop = True
                    elif reason == "idle_timeout":
                        now_cas = clock()
                        live_ls = _prune_dead_leases(rcas, now_cas)
                        rcas["leases"] = live_ls
                        idle_now = _runtime_idle_minutes(rcas, now_cas)
                        jid_cas = str(rcas.get("job_id") or "")
                        jd_cas = store.job_dir(jid_cas) if jid_cas else None
                        owner_moved = True
                        parked_now = False
                        if jd_cas is not None and jd_cas.is_dir():
                            st_cas = read_status(JobFiles(jd_cas))
                            parked_now = job_effectively_parked(JobFiles(jd_cas), st_cas)
                            owner_moved = (
                                _owner_fingerprint_changed(
                                    idle_owner_fp.get(rname), _owner_fingerprint(st_cas, parked_now)
                                )
                                or in_resume_grace(st_cas, rcas, now_cas, grace_min)
                            )
                        if (
                            rst_cas != "active" or live_ls or idle_now < policy.idle_min
                            or parked_now or owner_moved
                        ):
                            skip_stop = True
                        else:
                            rcas["state"] = "stopping"
                            rcas["stopping_pid"] = os.getpid()
                    else:
                        rcas["state"] = "stopping"
                        rcas["stopping_pid"] = os.getpid()
                    if not skip_stop:
                        if rcas.get("endpoint") and not ep:
                            ep = str(rcas["endpoint"])
                        if not ep and isinstance(rcas.get("pre_unmapped_endpoints"), list):
                            pre_u_arg = list(rcas["pre_unmapped_endpoints"])
                        acc_arg = str(rcas.get("accelerator") or "T4")
                        _save_registry_unlocked(config.colab_runtimes_file, reg_cas)
            if skip_stop:
                continue
        from .colab_relay import runtime_op_serialize_lock

        with runtime_op_serialize_lock(config.state_dir, rname, timeout=min(10.0, max(2.0, stop_timeout))) as got_rt_lock:
            if not got_rt_lock:
                logger.warning("Timed out waiting for runtime_op_serialize_lock before reconciling stop of '%s'; proceeding.", rname)
            sres = cli.stop_confirmed(
                rname,
                endpoint=ep,
                pre_unmapped_endpoints=pre_u_arg if not ep else None,
                accelerator=acc_arg,
                timeout=stop_timeout,
                retries=1,
            )
        if sres.confirmed_gone:
            _release_account_claim(policy.cli_config, rname, config.state_dir)
        now_s = clock()
        with _ordered_lock(config.colab_runtimes_lock, _LOCK_LEVEL_RUNTIMES, timeout=15.0):
            reg = _load_registry_unlocked(config.colab_runtimes_file)
            _accrue_all_unlocked(reg, now_s)
            cur = reg["runtimes"].get(rname)
            if isinstance(cur, dict):
                cur.pop("stopping_pid", None)
                if sres.confirmed_gone:
                    cur["state"] = "stopped"
                    cur["stopped_at"] = round(now_s, 2)
                    cur["stop_reason"] = reason
                    cur["leases"] = []
                else:
                    cur["state"] = "stop_pending"
                    cur["stop_reason"] = f"{reason} (pending: {sres.error or 'unconfirmed'})"
                if cur.get("job_id"):
                    _sync_job_mirror_unlocked(reg, str(cur["job_id"]), cur.get("job_dir"))
            _save_registry_unlocked(config.colab_runtimes_file, reg)
        if sres.confirmed_gone:
            stopped_names.add(rname)
            reaped.append({"name": rname, "endpoint": ep, "reason": reason})
        else:
            pending.append({"name": rname, "endpoint": ep, "reason": reason, "error": sres.error})

    # Step 5: build final `active` list and `daily_spent_cu` snapshot for `colab_status.json`.
    now_end = clock()
    reg_final = _load_registry_unlocked(config.colab_runtimes_file)
    daily_final = effective_daily_spent_unlocked(
        reg_final, now_end, current_balance=usage.balance_cu, current_burn_rate=usage.burn_rate_cu_h
    )
    balance_warnings = today_balance_warnings_unlocked(reg_final, now_end)
    active_rows: list[dict[str, Any]] = []
    seen_eps: set[str] = set()
    for s in live:
        if s.name in stopped_names:
            continue
        rec = reg_final["runtimes"].get(s.name)
        if not isinstance(rec, dict) and s.endpoint:
            rec = next(
                (r for r in reg_final["runtimes"].values()
                 if isinstance(r, dict) and r.get("endpoint") == s.endpoint and r.get("state") in _ACTIVE_RECORD_STATES),
                None,
            )
        if isinstance(rec, dict) and rec.get("name") in stopped_names:
            continue
        if isinstance(rec, dict) and rec.get("state") == "stopped":
            continue
        if s.endpoint:
            seen_eps.add(s.endpoint)
        if isinstance(rec, dict):
            since_ep = rec.get("created_at") or rec.get("reserved_at")
            shape_val = str(rec.get("shape") or s.shape or ("High-RAM" if rec.get("high_mem") else "Standard"))
            active_rows.append({
                "name": str(rec.get("name") or s.name),
                "accelerator": normalize_accelerator(rec.get("accelerator") or s.accelerator),
                "shape": shape_val,
                "job_id": rec.get("job_id"),
                "since": utc_iso_now(since_ep) if isinstance(since_ep, (int, float)) else None,
                "idle_min": _runtime_idle_minutes(rec, now_end),
            })
        else:
            # Non-`wf-` manual user runtime: report read-only with job_id=None so pane explains burn rate.
            active_rows.append({
                "name": s.name,
                "accelerator": normalize_accelerator(s.accelerator),
                "shape": s.shape or "Standard",
                "job_id": None,
                "since": None,
                "idle_min": None,
            })

    return {
        "usage": usage,
        "live": live,
        "active_rows": active_rows,
        "daily_spent_cu": daily_final,
        "balance_warnings": balance_warnings,
        "reaped": reaped,
        "pending": pending,
        "orphan_suspects": orphan_suspects,
        "non_wf_warning": non_wf_warning,
    }


# ---------------------------------------------------------------------------- status file & poller

def read_colab_status(status_file: Path) -> Optional[dict[str, Any]]:
    data = read_json(status_file, default=None)
    return data if isinstance(data, dict) else None


def is_colab_status_fresh(
    record: Optional[dict[str, Any]],
    interval_seconds: float,
    *,
    now_epoch: Optional[float] = None,
) -> bool:
    if not isinstance(record, dict) or interval_seconds <= 0:
        return False
    probed_ts = parse_iso_epoch(record.get("probed_at"))
    if probed_ts is None:
        return False
    now = time.time() if now_epoch is None else float(now_epoch)
    age = now - probed_ts
    margin = min(1.0, float(interval_seconds) * 0.1)
    return -_FUTURE_SKEW_GRACE_S <= age < max(0.0, float(interval_seconds) - margin)


def poll_colab_status_if_stale(
    config: WorkfusionConfig,
    *,
    interval_seconds: Optional[float] = None,
    force: bool = False,
    client: Optional[ColabClient] = None,
    busy_check_fn: Optional[BusyCheckFn] = None,
    recover_parked_fn: Optional[Callable[[list[str]], dict[str, Any]]] = None,
    now_fn: Optional[Callable[[], float]] = None,
    abort_event: Optional[threading.Event] = None,
) -> tuple[bool, Optional[dict[str, Any]]]:
    """Reconcile & atomically write `<state_dir>/colab_status.json` behind `colab_status.lock`.

    Never raises. Returns `(did_probe, record_or_none)`.
    Schema: `{balance_cu, burn_rate_cu_h, active: [{name, accelerator, job_id, since, idle_min}],
              daily_spent_cu, probed_at, ok, error}`.
    """
    clock = now_fn or time.time
    interval = float(config.colab_poll_seconds if interval_seconds is None else interval_seconds)
    status_file = config.colab_status_file
    lock_file = config.colab_status_lock

    if not force:
        existing = read_colab_status(status_file)
        if is_colab_status_fresh(existing, interval, now_epoch=clock()):
            return False, existing

    try:
        lock_ctx = _ordered_lock(
            lock_file, _LOCK_LEVEL_STATUS, timeout=15.0, try_only=(not force)
        )
        with lock_ctx as acquired:
            if not acquired:
                existing = read_colab_status(status_file)
                if not force:
                    return False, existing
                return False, {
                    "balance_cu": None,
                    "burn_rate_cu_h": None,
                    "active": [],
                    "daily_spent_cu": effective_daily_spent_unlocked(
                        _load_registry_unlocked(config.colab_runtimes_file), clock()
                    ),
                    "probed_at": utc_iso_now(clock()),
                    "ok": False,
                    "error": "another Colab probe is still holding the lock; retry shortly",
                }
            prev = read_colab_status(status_file)
            if not force and is_colab_status_fresh(prev, interval, now_epoch=clock()):
                return False, prev
            tick_cb = (lambda: abort_event.is_set()) if abort_event is not None else None
            try:
                res = reconcile_and_reap(
                    config,
                    client=client,
                    busy_check_fn=busy_check_fn,
                    recover_parked_fn=recover_parked_fn,
                    now_fn=clock,
                    tick_cb=tick_cb,
                )
                if abort_event is not None and abort_event.is_set():
                    return False, prev
                usage: UsageInfo = res["usage"]
                warn_parts: list[str] = []
                if res["orphan_suspects"]:
                    warn_parts.append(
                        f"orphan_suspect runtime(s) need manual check: {', '.join(res['orphan_suspects'])}"
                    )
                if res["pending"]:
                    warn_parts.append(
                        f"stop_pending runtime(s): {', '.join(p['name'] for p in res['pending'])}"
                    )
                if res["non_wf_warning"]:
                    warn_parts.append(res["non_wf_warning"])
                budget_warns = _check_budget_warnings(0.0, 0.0, float(res["daily_spent_cu"]), config.colab_daily_cu)
                all_warns = list(budget_warns) + [
                    w for w in (res.get("balance_warnings") or ()) if w not in budget_warns
                ]
                err_text = "; ".join(warn_parts) if warn_parts else None
                record: dict[str, Any] = {
                    "balance_cu": round(usage.balance_cu, 2),
                    "burn_rate_cu_h": round(usage.burn_rate_cu_h, 2),
                    "active": res["active_rows"],
                    "daily_spent_cu": round(float(res["daily_spent_cu"]), 4),
                    "probed_at": utc_iso_now(clock()),
                    "ok": not bool(res["orphan_suspects"]),
                    "error": sanitize_diagnostic(err_text, limit=300) if err_text else None,
                }
                if all_warns:
                    record["warnings"] = all_warns
            except Exception as exc:  # noqa: BLE001
                if abort_event is not None and abort_event.is_set():
                    return False, prev
                now_ep = clock()
                reg_local = _load_registry_unlocked(config.colab_runtimes_file)
                record = {
                    "balance_cu": None,
                    "burn_rate_cu_h": None,
                    "active": [],
                    "daily_spent_cu": effective_daily_spent_unlocked(reg_local, now_ep),
                    "probed_at": utc_iso_now(now_ep),
                    "ok": False,
                    "error": sanitize_diagnostic(exc, limit=300) or "colab probe failed",
                }
            with contextlib.suppress(OSError):
                atomic_write_json(status_file, record)
            return True, record
    except (OSError, TimeoutError) as exc:
        existing = read_colab_status(status_file)
        if not force:
            return False, existing
        return False, {
            "balance_cu": None,
            "burn_rate_cu_h": None,
            "active": [],
            "daily_spent_cu": 0.0,
            "probed_at": utc_iso_now(clock()),
            "ok": False,
            "error": sanitize_diagnostic(f"could not acquire colab status lock: {exc}", limit=240),
        }


def colab_status_summary(status_file: Path, *, now_epoch: Optional[float] = None) -> Optional[dict[str, Any]]:
    """Compact read-only summary of `<state_dir>/colab_status.json` for `wf_health_check`."""
    rec = read_colab_status(status_file)
    if rec is None:
        return None
    probed_ts = parse_iso_epoch(rec.get("probed_at"))
    now = time.time() if now_epoch is None else float(now_epoch)
    age = round(max(0.0, now - probed_ts), 1) if probed_ts is not None else None
    active = rec.get("active") if isinstance(rec.get("active"), list) else []
    out: dict[str, Any] = {
        "probed_at": rec.get("probed_at"),
        "age_seconds": age,
        "ok": rec.get("ok"),
        "balance_cu": rec.get("balance_cu"),
        "burn_rate_cu_h": rec.get("burn_rate_cu_h"),
        "active_count": len(active),
        "daily_spent_cu": rec.get("daily_spent_cu"),
    }
    if rec.get("error"):
        out["error"] = sanitize_diagnostic(rec.get("error"), limit=200)
    if isinstance(rec.get("warnings"), list) and rec["warnings"]:
        out["warnings"] = [sanitize_diagnostic(w, limit=200) for w in rec["warnings"][:5]]
    return out


async def colab_poll_loop(
    config: WorkfusionConfig,
    *,
    interval_seconds: Optional[float] = None,
    recover_parked_fn: Optional[Callable[[list[str]], dict[str, Any]]] = None,
    client: Optional[ColabClient] = None,
    busy_check_fn: Optional[BusyCheckFn] = None,
    stop_event: Optional[asyncio.Event] = None,
    abort_event: Optional[threading.Event] = None,
    jitter: bool = True,
) -> None:
    """Zero-token background asyncio loop reconciling Colab runtimes & writing `colab_status.json`.

    Backs off exponentially (up to 30 min) on auth errors so it never hammers or hangs.
    Never emits MCP log or resource notifications.
    """
    base_interval = float(config.colab_poll_seconds if interval_seconds is None else interval_seconds)
    if base_interval <= 0.0:
        return
    auth_failures = 0
    first = True
    while stop_event is None or not stop_event.is_set():
        did_probe = False
        rec: Optional[dict[str, Any]] = None
        try:
            did_probe, rec = await asyncio.to_thread(
                poll_colab_status_if_stale,
                config,
                interval_seconds=base_interval,
                force=False,
                client=client,
                busy_check_fn=busy_check_fn,
                recover_parked_fn=recover_parked_fn,
                abort_event=abort_event,
            )
        except asyncio.CancelledError:
            if abort_event is not None:
                abort_event.set()
            raise
        except Exception as exc:  # noqa: BLE001
            logger.debug("Colab poll tick error: %s", exc)
        if did_probe and isinstance(rec, dict) and not rec.get("ok") and is_auth_error(str(rec.get("error") or "")):
            auth_failures = min(auth_failures + 1, 6)
        elif did_probe and isinstance(rec, dict) and rec.get("ok"):
            auth_failures = 0

        delay = base_interval if auth_failures == 0 else min(_AUTH_BACKOFF_MAX_S, base_interval * (2 ** auth_failures))
        if jitter and not first:
            delay += random.uniform(0.0, min(5.0, delay * 0.05))
        first = False
        if stop_event is not None:
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=delay)
                break
            except asyncio.TimeoutError:
                continue
        else:
            await asyncio.sleep(delay)


class ColabWatchdog:
    """Lightweight daemon thread run inside every `colab=True` detached runner.

    Guarantees budget, daily cap, idle, and orphan enforcement continue even when Claude Code
    and the stdio MCP server are closed while a job is RUNNING or PARKED.
    Shares `colab_status.lock` + freshness gate so runners & MCP servers never double-probe.
    """

    def __init__(self, config: WorkfusionConfig, *, interval_seconds: Optional[float] = None) -> None:
        self.config = config
        raw_iv = config.colab_poll_seconds if interval_seconds is None else interval_seconds
        self.interval_seconds = float(raw_iv) if raw_iv and float(raw_iv) > 0.0 else float(DEFAULT_COLAB_POLL_SEC)
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        if not colab_cli_available(self.config) or _is_pytest_without_fake_cli(self.config):
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="wf-colab-watchdog", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 3.0) -> None:
        self._stop.set()
        t, self._thread = self._thread, None
        if t is not None and t.is_alive():
            t.join(timeout=timeout)

    def _run(self) -> None:
        auth_failures = 0
        # Brief initial delay so fast no-op jobs finish without spawning a probe.
        if self._stop.wait(timeout=min(5.0, max(0.2, self.interval_seconds * 0.1))):
            return
        while not self._stop.is_set():
            did_probe = False
            rec: Optional[dict[str, Any]] = None
            try:
                # Only probe from runner watchdog once a Colab runtime record actually exists.
                if self.config.colab_runtimes_file.exists():
                    did_probe, rec = poll_colab_status_if_stale(
                        self.config,
                        interval_seconds=self.interval_seconds,
                        force=False,
                        abort_event=self._stop,
                    )
            except Exception as exc:  # noqa: BLE001
                logger.debug("Runner Colab watchdog tick error: %s", exc)
            if did_probe and isinstance(rec, dict) and not rec.get("ok") and is_auth_error(str(rec.get("error") or "")):
                auth_failures = min(auth_failures + 1, 6)
            elif did_probe and isinstance(rec, dict) and rec.get("ok"):
                auth_failures = 0
            delay = (
                self.interval_seconds if auth_failures == 0
                else min(_AUTH_BACKOFF_MAX_S, self.interval_seconds * (2 ** auth_failures))
            )
            if self._stop.wait(timeout=max(0.5, delay)):
                break


# ---------------------------------------------------------------------------- streaming push / pull (ZERO PC disk)

SshCmdBuilder = Callable[[str, str], list[str]]


def default_ssh_cmd(host: str, remote_cmd: str) -> list[str]:
    return [
        "ssh",
        "-T",
        "-o", "BatchMode=yes",
        "-o", f"ConnectTimeout={DEFAULT_SSH_CONNECT_TIMEOUT_S}",
        "-o", "RequestTTY=no",
        "-o", "ClearAllForwardings=yes",
        "-o", "ServerAliveInterval=15",
        "-o", "ServerAliveCountMax=3",
        "--",
        host,
        remote_cmd,
    ]


# Shared CVE-2025-4517-safe streaming tar extractor embedded into VM and SSH receiver scripts.
SAFE_EXTRACT_STREAM_PY = r'''
def safe_extract_tar_stream(
    stream,
    stage_dir,
    *,
    expect_base=None,
    allow_symlinks=False,
    tar_mode="r|*",
    min_free_check=None,
    on_file=None,
):
    import os as _os, shutil as _shutil, stat as _stat, tarfile as _tarfile

    stage_real = _os.path.realpath(stage_dir)
    sep = _os.sep
    files_out = 0
    dirs_out = 0
    bytes_out = 0
    since_check_bytes = 0
    since_check_files = 0
    pending_links = []

    def _norm_member_path(raw_name):
        nm = str(raw_name or "").replace("\\", "/")
        while nm.startswith("./"):
            nm = nm[2:]
        nm = nm.rstrip("/")
        if not nm or nm == ".":
            return None
        if nm.startswith("/") or (len(nm) >= 2 and nm[1] == ":" and nm[0].isalpha()):
            raise RuntimeError("unsafe_tar_member_path")
        parts = nm.split("/")
        if any(p in ("", ".", "..") for p in parts):
            raise RuntimeError("unsafe_tar_member_path")
        if any(ord(c) < 32 or ord(c) == 127 for c in nm):
            raise RuntimeError("unsafe_tar_member_ctrl")
        if expect_base is not None and parts[0] != expect_base:
            raise RuntimeError(f"unexpected_tar_root:{parts[0]}")
        return parts

    def _ensure_no_symlink_parents(parts):
        cur = stage_real
        for seg in parts[:-1]:
            cur = _os.path.join(cur, seg)
            if _os.path.islink(cur):
                raise RuntimeError("tar_parent_symlink_escape")
            if not _os.path.exists(cur):
                _os.makedirs(cur, mode=0o755, exist_ok=True)
            elif not _os.path.isdir(cur):
                raise RuntimeError("tar_parent_not_dir")
        out_p = _os.path.join(cur, parts[-1])
        # Verify final containment strictly inside stage_real.
        parent_real = _os.path.realpath(cur)
        if parent_real != stage_real and not parent_real.startswith(stage_real + sep):
            raise RuntimeError("tar_path_escape")
        return out_p

    with _tarfile.open(fileobj=stream, mode=tar_mode, bufsize=1048576) as tf:
        for m in tf:
            parts = _norm_member_path(m.name)
            if parts is None:
                continue
            if m.isdev() or m.isfifo():
                raise RuntimeError(f"refused_tar_member_type:{m.type!r}")
            if getattr(m, "issparse", lambda: False)() or m.type == b"S":
                raise RuntimeError("refused_sparse_tar_member")
            if m.issym() or m.islnk():
                if not allow_symlinks:
                    raise RuntimeError(f"refused_tar_member_type:{m.type!r}")
                pending_links.append(("sym" if m.issym() else "lnk", parts, str(m.linkname or "")))
                continue
            out_p = _ensure_no_symlink_parents(parts)
            if m.isdir():
                if _os.path.islink(out_p):
                    raise RuntimeError("tar_dir_symlink_collision")
                _os.makedirs(out_p, exist_ok=True)
                safe_mode = ((int(m.mode) & 0o777) | 0o700) if isinstance(m.mode, int) else 0o755
                try:
                    _os.chmod(out_p, safe_mode)
                except OSError:
                    pass
                dirs_out += 1
            elif m.isreg():
                if _os.path.islink(out_p) or _os.path.isdir(out_p):
                    raise RuntimeError("tar_file_collision")
                src_f = tf.extractfile(m)
                if src_f is None:
                    raise RuntimeError("tar_extractfile_none")
                written_this = 0
                with open(out_p, "wb") as dst_f:
                    while True:
                        buf = src_f.read(1048576)
                        if not buf:
                            break
                        dst_f.write(buf)
                        n = len(buf)
                        written_this += n
                        bytes_out += n
                        since_check_bytes += n
                        if tar_mode == "r|":
                            s_in = getattr(stream, "bytes_read", getattr(stream, "n", None))
                            if isinstance(s_in, int) and s_in > 0 and bytes_out > s_in:
                                raise RuntimeError(f"tar_expansion_exceeded_stream:{bytes_out}>{s_in}")
                        if min_free_check is not None and since_check_bytes >= (1024 * 1024 * 1024):
                            min_free_check(bytes_out, files_out)
                            since_check_bytes = 0
                if isinstance(m.mode, int):
                    # Strip setuid/setgid/sticky bits and never chown; ensure owner rw.
                    safe_mode = (int(m.mode) & 0o777) | 0o600
                    try:
                        _os.chmod(out_p, safe_mode)
                    except OSError:
                        pass
                files_out += 1
                since_check_files += 1
                if on_file is not None:
                    on_file("/".join(parts), written_this)
                if min_free_check is not None and since_check_files >= 10000:
                    min_free_check(bytes_out, files_out)
                    since_check_files = 0
            else:
                raise RuntimeError(f"refused_tar_member_type:{m.type!r}")

    # Apply buffered symlinks/hardlinks LAST (only reachable when allow_symlinks=True).
    for kind, parts, linkname in pending_links:
        if not linkname or any(ord(c) < 32 or ord(c) == 127 for c in linkname):
            raise RuntimeError("unsafe_tar_link_target")
        out_p = _ensure_no_symlink_parents(parts)
        if _os.path.lexists(out_p):
            raise RuntimeError("tar_link_collision")
        ln_norm = linkname.replace("\\", "/")
        if ln_norm.startswith("/") or (len(ln_norm) >= 2 and ln_norm[1] == ":" and ln_norm[0].isalpha()):
            raise RuntimeError("unsafe_tar_link_target")
        if kind == "sym":
            cand = _os.path.join(_os.path.dirname(out_p), *ln_norm.split("/"))
            resolved = _os.path.realpath(cand)
            if resolved != stage_real and not resolved.startswith(stage_real + sep):
                raise RuntimeError("tar_symlink_escape")
            _os.symlink(linkname, out_p)
        else:
            lparts = _norm_member_path(ln_norm)
            if lparts is None:
                raise RuntimeError("unsafe_tar_link_target")
            target_p = _os.path.join(stage_real, *lparts)
            target_real = _os.path.realpath(target_p)
            if target_real != stage_real and not target_real.startswith(stage_real + sep):
                raise RuntimeError("tar_hardlink_escape")
            if _os.path.islink(target_p) or not _os.path.isfile(target_p):
                raise RuntimeError("tar_hardlink_invalid_target")
            _os.link(target_p, out_p)

    return files_out, dirs_out, bytes_out
'''.strip()


def _server_safety_preamble_py(*, deny_globs: Iterable[str] = (), check_credentials: bool = True) -> str:
    """Shared credential-denylist, hardlink-inode, and `ZTC_WF_DRIVE_DENY_GLOBS` helpers for server scripts."""
    cfg_json = json.dumps(
        {
            "check_credentials": bool(check_credentials),
            "denied_segments": sorted(_DENIED_PUSH_SEGMENTS),
            "denied_subpaths": [list(s) for s in _DENIED_PUSH_SUBPATHS],
            "allowed_env_templates": sorted(_ALLOWED_ENV_TEMPLATES),
            "denied_file_exact": sorted(_DENIED_PUSH_FILE_EXACT),
            "denied_exts": sorted(_DENIED_PUSH_EXTS),
            "deny_globs": [str(g) for g in (deny_globs or ())],
        },
        ensure_ascii=True,
    )
    return (
        "import json as _sjson, os as _sos, posixpath as _sppath, re as _sre, stat as _sstat\n"
        f"_SCFG = _sjson.loads({cfg_json!r})\n"
        "_CRED_INODES = set()\n"
        "def _collect_cred_inodes():\n"
        "    if not _SCFG['check_credentials']:\n"
        "        return\n"
        "    home = _sos.path.expanduser('~')\n"
        "    single_files = [\n"
        "        _sos.path.join(home, '.config', 'rclone', 'rclone.conf'),\n"
        "        _sos.path.join(home, '.aws', 'credentials'),\n"
        "        _sos.path.join(home, '.netrc'),\n"
        "        _sos.path.join(home, '.git-credentials'),\n"
        "        '/etc/shadow', '/etc/gshadow', '/etc/sudoers',\n"
        "    ]\n"
        "    dirs = [\n"
        "        _sos.path.join(home, '.ssh'),\n"
        "        _sos.path.join(home, '.config', 'colab-cli'),\n"
        "        _sos.path.join(home, '.config', 'gcloud'),\n"
        "        _sos.path.join(home, '.config', 'rclone'),\n"
        "    ]\n"
        "    for p in single_files:\n"
        "        try:\n"
        "            st = _sos.stat(p)\n"
        "            if _sstat.S_ISREG(st.st_mode):\n"
        "                _CRED_INODES.add((st.st_dev, st.st_ino))\n"
        "        except OSError:\n"
        "            pass\n"
        "    for d in dirs:\n"
        "        try:\n"
        "            if _sos.path.isdir(d):\n"
        "                for fn in _sos.listdir(d):\n"
        "                    fp = _sos.path.join(d, fn)\n"
        "                    try:\n"
        "                        st = _sos.stat(fp)\n"
        "                        if _sstat.S_ISREG(st.st_mode):\n"
        "                            _CRED_INODES.add((st.st_dev, st.st_ino))\n"
        "                    except OSError:\n"
        "                        pass\n"
        "        except OSError:\n"
        "            pass\n"
        "_collect_cred_inodes()\n"
        "def _g2re(pat):\n"
        "    i, n, out = 0, len(pat), ['^']\n"
        "    while i < n:\n"
        "        c = pat[i]\n"
        "        if c == '*':\n"
        "            if i + 1 < n and pat[i + 1] == '*':\n"
        "                while i + 1 < n and pat[i + 1] == '*':\n"
        "                    i += 1\n"
        "                if i + 1 < n and pat[i + 1] == '/':\n"
        "                    out.append('(?:.*/)?')\n"
        "                    i += 2\n"
        "                    continue\n"
        "                out.append('.*')\n"
        "                i += 1\n"
        "                continue\n"
        "            out.append('[^/]*')\n"
        "            i += 1\n"
        "        elif c == '?':\n"
        "            out.append('[^/]')\n"
        "            i += 1\n"
        "        else:\n"
        "            out.append(_sre.escape(c))\n"
        "            i += 1\n"
        "    out.append('$')\n"
        "    return _sre.compile(''.join(out))\n"
        "_GLOB_RULES = []\n"
        "for _gp in _SCFG['deny_globs']:\n"
        "    _s = str(_gp or '').strip()\n"
        "    _low = _s.lower()\n"
        "    if _low.startswith('drive:'):\n"
        "        continue\n"
        "    if _low.startswith('server:'):\n"
        "        _s = _s[7:].strip()\n"
        "    _pc = _s.replace('\\\\', '/')\n"
        "    _anch = _pc.startswith('/')\n"
        "    _ps = _pc.lstrip('/').rstrip('/')\n"
        "    if not _ps:\n"
        "        continue\n"
        "    if '/' not in _ps:\n"
        "        _GLOB_RULES.append((_gp, False, _g2re(_ps), None))\n"
        "    else:\n"
        "        _ep = _ps if (_anch or _ps.startswith('**/')) else ('**/' + _ps)\n"
        "        _rx_u = None if _ps.endswith('/**') else _g2re(_ep + '/**')\n"
        "        _GLOB_RULES.append((_gp, True, _g2re(_ep), _rx_u))\n"
        "def _check_path_denied(p, rel_p=''):\n"
        "    if _SCFG['check_credentials']:\n"
        "        body = str(p or '').replace('\\\\', '/').lstrip('/')\n"
        "        segs = [s for s in body.split('/') if s]\n"
        "        low_segs = [s.lower() for s in segs]\n"
        "        for s in low_segs:\n"
        "            if s in _SCFG['denied_segments']:\n"
        "                return f'credential_segment:{s}'\n"
        "        for sub in _SCFG['denied_subpaths']:\n"
        "            ln = len(sub)\n"
        "            for idx in range(max(0, len(low_segs) - ln + 1)):\n"
        "                if low_segs[idx:idx+ln] == sub:\n"
        "                    return 'credential_subpath:' + '/'.join(sub)\n"
        "        if low_segs:\n"
        "            leaf = low_segs[-1]\n"
        "            if (leaf in _SCFG['denied_file_exact']\n"
        "                    or (leaf.startswith('.env.') and leaf not in _SCFG['allowed_env_templates'])\n"
        "                    or leaf.startswith(('id_rsa.', 'id_ed25519.', 'id_ecdsa.', 'id_dsa.'))):\n"
        "                return f'credential_file:{segs[-1]}'\n"
        "            _, ext = _sppath.splitext(leaf)\n"
        "            if ext in _SCFG['denied_exts']:\n"
        "                return f'credential_ext:{ext}'\n"
        "    if _GLOB_RULES:\n"
        "        for cand in (p, rel_p):\n"
        "            if not cand:\n"
        "                continue\n"
        "            np = _sre.sub(r'/+', '/', str(cand).replace('\\\\', '/')).strip('/')\n"
        "            if not np:\n"
        "                continue\n"
        "            csegs = [s for s in np.split('/') if s]\n"
        "            for orig_pat, has_slash, rx_e, rx_u in _GLOB_RULES:\n"
        "                if not has_slash:\n"
        "                    if any(rx_e.match(seg) is not None for seg in csegs):\n"
        "                        return f'deny_glob:{orig_pat}'\n"
        "                else:\n"
        "                    if rx_e.match(np) is not None or (rx_u is not None and rx_u.match(np) is not None):\n"
        "                        return f'deny_glob:{orig_pat}'\n"
        "    return None\n"
    )


def _build_server_manifest_script(
    *,
    dereference: bool = True,
    deny_globs: Iterable[str] = (),
    check_credentials: bool = True,
    max_bytes: int = 0,
    max_entries: int = 500_000,
) -> str:
    """Build deterministic server-side (or Colab-side) manifest + safety validator script.

    - `dereference=True` (default): follows valid symlinks with cycle detection, collects up to 10
      dangling symlinks (`WF_ERR=dangling_symlinks`), checks credential denylist + `deny_globs` on
      both lexical path and `realpath`, checks hardlinks against known credential file inodes,
      refuses dereferencing into system trees (`/`, `/proc`, `/sys`, `/dev`), enforces `max_entries`,
      and checks `max_bytes` BEFORE hashing files.
    - `dereference=False` (`--no-dereference`): keeps safe relative intra-tree symlinks (refusing
      absolute or escaping targets) and prefixes the manifest with `M\\tnoderef\\n` so deref and
      noderef cache keys never collide.
    """
    pre = _server_safety_preamble_py(deny_globs=deny_globs, check_credentials=check_credentials)
    deref_lit = "True" if dereference else "False"
    max_b_lit = str(max(0, int(max_bytes)))
    max_e_lit = str(max(1000, int(max_entries)))
    body = f"""
import hashlib, json, os, stat, sys
DEREF = {deref_lit}
MAX_BYTES = {max_b_lit}
MAX_ENTRIES = {max_e_lit}
_SYS_DEREF_REFUSE = ("/proc", "/sys", "/dev")
def _is_forbidden_deref_target(rp):
    n = str(rp or "").replace("\\\\", "/").rstrip("/") or "/"
    if n == "/":
        return True
    return any(n == t or n.startswith(t + "/") for t in _SYS_DEREF_REFUSE)
root = os.path.expanduser(sys.argv[1])
base = os.path.basename(root.rstrip("/\\\\"))
if os.path.islink(root):
    if not os.path.exists(root):
        print("WF_ERR=dangling_symlinks")
        print("WF_DANGLING=" + json.dumps([base]))
        print("WF_DANGLING_TOTAL=1")
        sys.exit(3)
    if not DEREF:
        print("WF_ERR=unsafe_symlink_target")
        sys.exit(3)
if not os.path.exists(root):
    print("WF_ERR=not_found")
    sys.exit(2)
real_root = os.path.realpath(root)
if DEREF and _is_forbidden_deref_target(real_root):
    print("WF_ERR=denied_path")
    print("WF_DENIED=system_tree:" + real_root)
    sys.exit(3)
for _chk in (root, real_root):
    _den = _check_path_denied(_chk, base)
    if _den:
        print("WF_ERR=denied_path")
        print("WF_DENIED=" + _den)
        sys.exit(3)

h_all = hashlib.sha256()
if not DEREF:
    h_all.update(b"M\\tnoderef\\n")
files = 0
total_bytes = 0
dangling = []
dangling_total = [0]

def _hash_file(fp):
    h = hashlib.sha256()
    sz = 0
    with open(fp, "rb") as fh:
        while True:
            b = fh.read(1048576)
            if not b:
                break
            h.update(b)
            sz += len(b)
    return h.hexdigest(), sz

root_st = os.stat(root) if DEREF else os.lstat(root)
if stat.S_ISREG(root_st.st_mode):
    if root_st.st_nlink > 1 and (root_st.st_dev, root_st.st_ino) in _CRED_INODES:
        print("WF_ERR=hardlink_credential_refused")
        sys.exit(3)
    if MAX_BYTES > 0 and int(root_st.st_size) > MAX_BYTES:
        print("WF_ERR=too_large")
        print(f"WF_BYTES={{int(root_st.st_size)}}")
        sys.exit(3)
    fh_hex, sz = _hash_file(root)
    h_all.update(f"F\\t{{base}}\\t{{sz}}\\t{{fh_hex}}\\n".encode("utf-8"))
    files = 1
    total_bytes = sz
elif stat.S_ISDIR(root_st.st_mode):
    entries = []
    pre_bytes = [0]
    def _walk(cur_dir, rel_dir, anc_inodes):
        names = sorted(os.listdir(cur_dir))
        for nm in names:
            if len(entries) >= MAX_ENTRIES:
                print("WF_ERR=too_many_entries")
                sys.exit(3)
            full = os.path.join(cur_dir, nm)
            rel = nm if not rel_dir else f"{{rel_dir}}/{{nm}}"
            arc = f"{{base}}/{{rel}}"
            is_l = os.path.islink(full)
            if DEREF:
                if is_l and not os.path.exists(full):
                    dangling_total[0] += 1
                    if len(dangling) < 10:
                        dangling.append(arc)
                    continue
                st = os.stat(full)
                rfull = os.path.realpath(full)
                if _is_forbidden_deref_target(rfull):
                    print("WF_ERR=denied_path")
                    print("WF_DENIED=system_tree:" + rfull)
                    sys.exit(3)
                for _chk in (full, rfull):
                    _den = _check_path_denied(_chk, arc)
                    if _den:
                        print("WF_ERR=denied_path")
                        print("WF_DENIED=" + _den)
                        sys.exit(3)
                if stat.S_ISDIR(st.st_mode):
                    key = (st.st_dev, st.st_ino)
                    if key in anc_inodes:
                        print("WF_ERR=symlink_cycle")
                        print("WF_CYCLE=" + arc)
                        sys.exit(3)
                    entries.append(("D", arc, full))
                    _walk(full, rel, anc_inodes | {{key}})
                elif stat.S_ISREG(st.st_mode):
                    if st.st_nlink > 1 and (st.st_dev, st.st_ino) in _CRED_INODES:
                        print("WF_ERR=hardlink_credential_refused")
                        sys.exit(3)
                    pre_bytes[0] += int(st.st_size)
                    if MAX_BYTES > 0 and pre_bytes[0] > MAX_BYTES:
                        print("WF_ERR=too_large")
                        print(f"WF_BYTES={{pre_bytes[0]}}")
                        sys.exit(3)
                    entries.append(("F", arc, full))
                else:
                    print("WF_ERR=special_file_refused")
                    sys.exit(3)
            else:
                if is_l:
                    tgt = os.readlink(full)
                    tgt_n = tgt.replace("\\\\", "/")
                    if not tgt or tgt_n.startswith("/") or (len(tgt_n) >= 2 and tgt_n[1] == ":" and tgt_n[0].isalpha()):
                        print("WF_ERR=unsafe_symlink_target")
                        sys.exit(3)
                    res_t = os.path.realpath(os.path.join(cur_dir, *tgt_n.split("/")))
                    if res_t != real_root and not res_t.startswith(real_root + os.sep):
                        print("WF_ERR=unsafe_symlink_target")
                        sys.exit(3)
                    for _chk in (full, res_t):
                        _den = _check_path_denied(_chk, arc)
                        if _den:
                            print("WF_ERR=denied_path")
                            print("WF_DENIED=" + _den)
                            sys.exit(3)
                    entries.append(("L", arc, tgt))
                    continue
                st = os.lstat(full)
                rfull = os.path.realpath(full)
                for _chk in (full, rfull):
                    _den = _check_path_denied(_chk, arc)
                    if _den:
                        print("WF_ERR=denied_path")
                        print("WF_DENIED=" + _den)
                        sys.exit(3)
                if stat.S_ISDIR(st.st_mode):
                    entries.append(("D", arc, full))
                    _walk(full, rel, anc_inodes)
                elif stat.S_ISREG(st.st_mode):
                    if st.st_nlink > 1 and (st.st_dev, st.st_ino) in _CRED_INODES:
                        print("WF_ERR=hardlink_credential_refused")
                        sys.exit(3)
                    pre_bytes[0] += int(st.st_size)
                    if MAX_BYTES > 0 and pre_bytes[0] > MAX_BYTES:
                        print("WF_ERR=too_large")
                        print(f"WF_BYTES={{pre_bytes[0]}}")
                        sys.exit(3)
                    entries.append(("F", arc, full))
                else:
                    print("WF_ERR=special_file_refused")
                    sys.exit(3)
    _walk(root, "", {{(root_st.st_dev, root_st.st_ino)}})
    if dangling_total[0] > 0:
        print("WF_ERR=dangling_symlinks")
        print("WF_DANGLING=" + json.dumps(dangling))
        print(f"WF_DANGLING_TOTAL={{dangling_total[0]}}")
        sys.exit(3)
    entries.sort(key=lambda x: (x[1], x[0]))
    for kind, rpath, fpath in entries:
        if kind == "D":
            h_all.update(f"D\\t{{rpath}}\\n".encode("utf-8"))
        elif kind == "L":
            h_all.update(f"L\\t{{rpath}}\\t{{fpath}}\\n".encode("utf-8"))
        else:
            fh_hex, sz = _hash_file(fpath)
            h_all.update(f"F\\t{{rpath}}\\t{{sz}}\\t{{fh_hex}}\\n".encode("utf-8"))
            files += 1
            total_bytes += sz
else:
    print("WF_ERR=unsupported_type")
    sys.exit(3)
print(f"WF_MANIFEST={{h_all.hexdigest()}}")
print(f"WF_FILES={{files}}")
print(f"WF_BYTES={{total_bytes}}")
print(f"WF_REAL={{real_root}}")
"""
    return pre + "\n" + body.strip()


def _build_server_tar_stream_cmd(parent_src: str, base_src: str) -> str:
    """Build SSH shell command launching our single-pass fd-verified tar streamer via `_REMOTE_PY_CANDIDATES`."""
    q_args = f"--wf-tar-stream {_q_remote(parent_src)} {shlex.quote(base_src)}"
    return (
        'py=""; for c in ' + " ".join(_REMOTE_PY_CANDIDATES) + '; do '
        'p="$(command -v "$c" 2>/dev/null || true)"; '
        'if [ -n "$p" ] && [ -f "$p" ] && [ -x "$p" ]; then py="$p"; break; fi; '
        'done; '
        '[ -n "$py" ] || { echo "python3 not found on remote host" >&2; exit 127; }; '
        f'exec "$py" -I - {q_args}'
    )


def _build_server_tar_stream_script(
    *,
    dereference: bool = True,
    deny_globs: Iterable[str] = (),
    max_entries: int = 500_000,
) -> str:
    """Single-traversal TOCTOU-free tar streamer: validates paths + fstat(fd) inodes and streams POSIX tar to stdout."""
    pre = _server_safety_preamble_py(deny_globs=deny_globs, check_credentials=True)
    deref_lit = "True" if dereference else "False"
    max_e_lit = str(max(1000, int(max_entries)))
    body = f"""
import io, os, stat, sys, tarfile
DEREF = {deref_lit}
MAX_ENTRIES = {max_e_lit}
_SYS_DEREF_REFUSE = ("/proc", "/sys", "/dev")
def _is_forbidden_deref_target(rp):
    n = str(rp or "").replace("\\\\", "/").rstrip("/") or "/"
    if n == "/":
        return True
    return any(n == t or n.startswith(t + "/") for t in _SYS_DEREF_REFUSE)
args = [a for a in sys.argv[1:] if a != "--wf-tar-stream"]
parent_dir = os.path.expanduser(args[0])
base_name = args[1]
root = os.path.join(parent_dir, base_name)
if os.path.islink(root):
    if not os.path.exists(root):
        sys.stderr.write(f"dangling symlink at source root: {{base_name}}\\n")
        sys.exit(3)
    if not DEREF:
        sys.stderr.write(f"unsafe symlink root with --no-dereference: {{base_name}}\\n")
        sys.exit(3)
if not os.path.exists(root):
    sys.stderr.write(f"source not found: {{root}}\\n")
    sys.exit(2)
real_root = os.path.realpath(root)
if DEREF and _is_forbidden_deref_target(real_root):
    sys.stderr.write(f"denied system tree: {{real_root}}\\n")
    sys.exit(3)
for _chk in (root, real_root):
    _den = _check_path_denied(_chk, base_name)
    if _den:
        sys.stderr.write(f"denied path ({{_den}}): {{base_name}}\\n")
        sys.exit(3)

class _ExactFdReader(io.RawIOBase):
    def __init__(self, fd, size):
        self._fd = fd
        self._rem = int(size)
        self._closed = False
    def readable(self):
        return True
    def read(self, n=-1):
        if self._closed or self._rem <= 0:
            return b""
        want = self._rem if (n is None or n < 0) else min(int(n), self._rem)
        out = bytearray()
        while len(out) < want:
            chunk = os.read(self._fd, want - len(out))
            if not chunk:
                raise OSError("source file truncated during tar streaming")
            out.extend(chunk)
        self._rem -= len(out)
        return bytes(out)
    def finish_check(self):
        if self._rem != 0:
            raise OSError("source file size mismatch during tar streaming")
        extra = os.read(self._fd, 1)
        if extra:
            raise OSError("source file grew during tar streaming")
    def close(self):
        if not self._closed:
            self._closed = True
            try:
                os.close(self._fd)
            except OSError:
                pass
        super().close()

def _add_reg_file(tf, arcname, full_path):
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0)
    if not DEREF:
        flags |= getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(full_path, flags)
    reader = None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise RuntimeError(f"special_file_refused:{{arcname}}")
        if (st.st_dev, st.st_ino) in _CRED_INODES:
            raise RuntimeError(f"hardlink_credential_refused:{{arcname}}")
        rfull = os.path.realpath(full_path)
        if DEREF and _is_forbidden_deref_target(rfull):
            raise RuntimeError(f"denied_path:system_tree:{{rfull}}")
        for _chk in (full_path, rfull):
            _den = _check_path_denied(_chk, arcname)
            if _den:
                raise RuntimeError(f"denied_path:{{_den}}")
        ti = tarfile.TarInfo(name=arcname)
        ti.type = tarfile.REGTYPE
        ti.size = int(st.st_size)
        ti.mode = int(st.st_mode) & 0o777
        ti.mtime = int(st.st_mtime)
        reader = _ExactFdReader(fd, st.st_size)
        fd = -1
        tf.addfile(ti, reader)
        reader.finish_check()
    finally:
        if reader is not None:
            reader.close()
        elif fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass

def _add_dir_entry(tf, arcname, st):
    ti = tarfile.TarInfo(name=arcname)
    ti.type = tarfile.DIRTYPE
    ti.size = 0
    ti.mode = (int(st.st_mode) & 0o777) | 0o700
    ti.mtime = int(st.st_mtime)
    tf.addfile(ti)

root_st = os.stat(root) if DEREF else os.lstat(root)
entry_count = [0]
with tarfile.open(fileobj=sys.stdout.buffer, mode="w|", format=tarfile.PAX_FORMAT) as tf:
    if stat.S_ISREG(root_st.st_mode):
        _add_reg_file(tf, base_name, root)
    elif stat.S_ISDIR(root_st.st_mode):
        _add_dir_entry(tf, base_name, root_st)
        def _stream_dir(cur_dir, rel_dir, anc_inodes):
            for nm in sorted(os.listdir(cur_dir)):
                entry_count[0] += 1
                if entry_count[0] > MAX_ENTRIES:
                    raise RuntimeError("too_many_entries")
                full = os.path.join(cur_dir, nm)
                rel = nm if not rel_dir else f"{{rel_dir}}/{{nm}}"
                arc = f"{{base_name}}/{{rel}}"
                is_l = os.path.islink(full)
                if DEREF:
                    if is_l and not os.path.exists(full):
                        raise RuntimeError(f"dangling_symlink:{{arc}}")
                    st = os.stat(full)
                    rfull = os.path.realpath(full)
                    if _is_forbidden_deref_target(rfull):
                        raise RuntimeError(f"denied_path:system_tree:{{rfull}}")
                    for _chk in (full, rfull):
                        _den = _check_path_denied(_chk, arc)
                        if _den:
                            raise RuntimeError(f"denied_path:{{_den}}")
                    if stat.S_ISDIR(st.st_mode):
                        key = (st.st_dev, st.st_ino)
                        if key in anc_inodes:
                            raise RuntimeError(f"symlink_cycle:{{arc}}")
                        _add_dir_entry(tf, arc, st)
                        _stream_dir(full, rel, anc_inodes | {{key}})
                    elif stat.S_ISREG(st.st_mode):
                        _add_reg_file(tf, arc, full)
                    else:
                        raise RuntimeError(f"special_file_refused:{{arc}}")
                else:
                    if is_l:
                        tgt = os.readlink(full)
                        tgt_n = tgt.replace("\\\\", "/")
                        if not tgt or tgt_n.startswith("/") or (len(tgt_n) >= 2 and tgt_n[1] == ":" and tgt_n[0].isalpha()):
                            raise RuntimeError(f"unsafe_symlink_target:{{arc}}")
                        res_t = os.path.realpath(os.path.join(cur_dir, *tgt_n.split("/")))
                        if res_t != real_root and not res_t.startswith(real_root + os.sep):
                            raise RuntimeError(f"unsafe_symlink_target:{{arc}}")
                        for _chk in (full, res_t):
                            _den = _check_path_denied(_chk, arc)
                            if _den:
                                raise RuntimeError(f"denied_path:{{_den}}")
                        ti = tarfile.TarInfo(name=arc)
                        ti.type = tarfile.SYMTYPE
                        ti.linkname = tgt
                        ti.size = 0
                        ti.mode = 0o777
                        tf.addfile(ti)
                        continue
                    st = os.lstat(full)
                    rfull = os.path.realpath(full)
                    for _chk in (full, rfull):
                        _den = _check_path_denied(_chk, arc)
                        if _den:
                            raise RuntimeError(f"denied_path:{{_den}}")
                    if stat.S_ISDIR(st.st_mode):
                        _add_dir_entry(tf, arc, st)
                        _stream_dir(full, rel, anc_inodes)
                    elif stat.S_ISREG(st.st_mode):
                        _add_reg_file(tf, arc, full)
                    else:
                        raise RuntimeError(f"special_file_refused:{{arc}}")
        _stream_dir(root, "", {{(root_st.st_dev, root_st.st_ino)}})
    else:
        sys.stderr.write("unsupported source file type\\n")
        sys.exit(3)
sys.stdout.buffer.flush()
"""
    return pre + "\n" + body.strip()


def _raise_manifest_error(host: str, clean_src: str, kv: dict[str, str], rc: int, err: str, out: str) -> None:
    """Translate server manifest validation errors into clear `ColabPolicyError` / `ColabError`."""
    err_tag = kv.get("WF_ERR")
    if err_tag == "dangling_symlinks":
        items_s = ""
        raw_d = kv.get("WF_DANGLING")
        tot = kv.get("WF_DANGLING_TOTAL") or ""
        if raw_d:
            with contextlib.suppress(ValueError):
                loaded = json.loads(raw_d)
                if isinstance(loaded, list) and loaded:
                    items_s = ", ".join(str(x) for x in loaded[:10])
                    if tot.isdigit() and int(tot) > len(loaded):
                        items_s += f" (+{int(tot) - len(loaded)} more)"
        raise ColabPolicyError(
            f"Refused source on {host}:{clean_src}: dangling symlink(s) detected ({items_s or 'broken target'}). "
            "Fix or remove broken symlinks, or pass --no-dereference if links are intentionally relative."
        )
    if err_tag == "symlink_cycle":
        cyc = kv.get("WF_CYCLE") or clean_src
        raise ColabPolicyError(
            f"Refused source on {host}:{clean_src}: directory symlink cycle detected at '{cyc}'."
        )
    if err_tag == "denied_path":
        why = kv.get("WF_DENIED") or "policy denylist"
        raise ColabPolicyError(
            f"Refused source on {host}:{clean_src}: contains denied path/target ({why})."
        )
    if err_tag == "hardlink_credential_refused":
        raise ColabPolicyError(
            f"Refused source on {host}:{clean_src}: hardlink to a sensitive credential file detected."
        )
    if err_tag == "unsafe_symlink_target":
        raise ColabPolicyError(
            f"Refused source on {host}:{clean_src}: --no-dereference only permits relative symlinks staying inside the source tree."
        )
    if err_tag == "too_large":
        raw_b = int(kv.get("WF_BYTES") or 0)
        raise ColabPolicyError(
            f"Refused source on {host}:{clean_src}: payload size ({raw_b / 1e9:.3f} GB) exceeds ZTC_WF_PUSH_MAX_GB "
            "(detected before hashing). Stage large datasets in the dedicated data Drive via rclone and use `ztc-wf colab fetch --drive`."
        )
    if err_tag == "too_many_entries":
        raise ColabPolicyError(
            f"Refused source on {host}:{clean_src}: directory tree exceeds maximum entry limit (possible symlink fan-out)."
        )
    if err_tag in ("symlink_refused", "special_file_refused", "unsupported_type", "bad_symlink"):
        raise ColabPolicyError(f"Refused source on {host}:{clean_src}: {err_tag}")
    if rc != 0 or "WF_MANIFEST" not in kv:
        why = err_tag or sanitize_diagnostic(err or out, limit=200)
        raise ColabError(f"Failed to compute source manifest on {host}:{clean_src}: {why}")


def _check_push_max_bytes(src_bytes: int, push_max_gb: float, *, label: str = "push") -> None:
    if push_max_gb > 0.0 and src_bytes > int(round(push_max_gb * 1_000_000_000)):
        raise ColabPolicyError(
            f"Refused {label}: source payload is {src_bytes / 1e9:.3f} GB, exceeding ZTC_WF_PUSH_MAX_GB={push_max_gb:g} GB. "
            "Stage large datasets in the dedicated data Drive via rclone and use `ztc-wf colab fetch --drive`."
        )


# Deterministic sorted per-file manifest script (outputs ONLY aggregate hash, count, bytes — NO file names).
_MANIFEST_PY = r"""
import hashlib, os, sys
root = os.path.expanduser(sys.argv[1])
if not os.path.exists(root):
    print("WF_ERR=not_found")
    sys.exit(2)
real_root = os.path.realpath(root)
if os.path.islink(root) and not real_root:
    print("WF_ERR=bad_symlink")
    sys.exit(2)
h_all = hashlib.sha256()
files = 0
total_bytes = 0
def _hash_file(fp):
    h = hashlib.sha256()
    sz = 0
    with open(fp, "rb") as fh:
        while True:
            b = fh.read(1048576)
            if not b:
                break
            h.update(b)
            sz += len(b)
    return h.hexdigest(), sz
if os.path.islink(root):
    print("WF_ERR=symlink_refused")
    sys.exit(3)
if os.path.isfile(root):
    if os.path.islink(root):
        print("WF_ERR=symlink_refused")
        sys.exit(3)
    base = os.path.basename(root.rstrip("/"))
    fh_hex, sz = _hash_file(root)
    h_all.update(f"F\t{base}\t{sz}\t{fh_hex}\n".encode("utf-8"))
    files = 1
    total_bytes = sz
elif os.path.isdir(root):
    base = os.path.basename(root.rstrip("/"))
    entries = []
    for dp, dns, fns in os.walk(root, followlinks=False):
        dns.sort()
        fns.sort()
        rel_dir = os.path.relpath(dp, root).replace(os.sep, "/")
        for dn in dns:
            full_d = os.path.join(dp, dn)
            if os.path.islink(full_d):
                print("WF_ERR=symlink_refused")
                sys.exit(3)
            r = dn if rel_dir == "." else f"{rel_dir}/{dn}"
            entries.append(("D", f"{base}/{r}", full_d))
        for fn in fns:
            full_f = os.path.join(dp, fn)
            if os.path.islink(full_f):
                print("WF_ERR=symlink_refused")
                sys.exit(3)
            if not os.path.isfile(full_f):
                print("WF_ERR=special_file_refused")
                sys.exit(3)
            r = fn if rel_dir == "." else f"{rel_dir}/{fn}"
            entries.append(("F", f"{base}/{r}", full_f))
    entries.sort(key=lambda x: (x[1], x[0]))
    for kind, rpath, fpath in entries:
        if kind == "D":
            h_all.update(f"D\t{rpath}\n".encode("utf-8"))
        else:
            fh_hex, sz = _hash_file(fpath)
            h_all.update(f"F\t{rpath}\t{sz}\t{fh_hex}\n".encode("utf-8"))
            files += 1
            total_bytes += sz
else:
    print("WF_ERR=unsupported_type")
    sys.exit(3)
print(f"WF_MANIFEST={h_all.hexdigest()}")
print(f"WF_FILES={files}")
print(f"WF_BYTES={total_bytes}")
print(f"WF_REAL={real_root}")
""".strip()


def _parse_kv_lines(stdout: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for raw in (stdout or "").splitlines():
        ln = raw.strip()
        if ln.startswith("WF_") and "=" in ln:
            k, v = ln.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def _validate_ssh_host_for_transfer(
    host: str, policy: ColabPolicy, spec: Optional[dict[str, Any]]
) -> str:
    h = str(host or "").strip()
    if not h or h.startswith("-") or _CTRL_STRICT_RE.search(h) or h.lower() in _LOOPBACK_HOSTS | {"local"}:
        raise ColabPolicyError(f"Invalid SSH host: {host!r}.")
    if isinstance(spec, dict) and "ssh_hosts" in spec:
        job_hosts = [str(x).strip() for x in (spec.get("ssh_hosts") or ()) if str(x).strip()]
        match = next((x for x in job_hosts if x.lower() == h.lower()), None)
        if match is None:
            allowed_s = ", ".join(job_hosts) or "(none allowed for this job)"
            raise ColabPolicyError(f"SSH host '{h}' is not allowed for this job. Allowed: {allowed_s}.")
        return match
    if policy.allowed_ssh_hosts:
        match = next((x for x in policy.allowed_ssh_hosts if x.lower() == h.lower()), None)
        if match is None:
            raise ColabPolicyError(
                f"SSH host '{h}' is not in ZTC_WF_ALLOWED_SSH_HOSTS ({', '.join(policy.allowed_ssh_hosts)})."
            )
        return match
    raise ColabPolicyError("No allowed SSH hosts configured (set ZTC_WF_ALLOWED_SSH_HOSTS).")


_REMOTE_PY_CANDIDATES = (
    "python3",
    "python3.14", "python3.13", "python3.12", "python3.11",
    "python3.10", "python3.9", "python3.8",
    "/usr/local/bin/python3", "/usr/bin/python3",
    "/opt/conda/bin/python3",
    '"$HOME"/miniconda3/bin/python3',
    '"$HOME"/miniforge3/bin/python3',
    '"$HOME"/mambaforge/bin/python3',
    '"$HOME"/anaconda3/bin/python3',
    '"$HOME"/.local/bin/python3',
)


def _remote_python_exec(
    host: str,
    script: str,
    args: list[str],
    *,
    ssh_builder: SshCmdBuilder,
    timeout: float = 120.0,
) -> tuple[int, str, str]:
    q_args = " ".join(_q_remote(a) for a in args)
    remote_cmd = (
        'py=""; for c in ' + " ".join(_REMOTE_PY_CANDIDATES) + '; do '
        'p="$(command -v "$c" 2>/dev/null || true)"; '
        'if [ -n "$p" ] && [ -f "$p" ] && [ -x "$p" ]; then py="$p"; break; fi; '
        'done; '
        '[ -n "$py" ] || { echo "python3 not found on remote host" >&2; exit 127; }; '
        f'exec "$py" -I - {q_args}'
    )
    cmd = ssh_builder(host, remote_cmd)
    rc, out_b, err_b, timed_out, _ = _run_subprocess(
        cmd, timeout=timeout, stdin_bytes=script.encode("utf-8")
    )
    if timed_out:
        err = ColabError(f"SSH command on {host} timed out after {timeout:.0f}s.")
        err.timed_out = True  # type: ignore[attr-defined]
        raise err
    return (1 if rc is None else int(rc)), out_b.decode("utf-8", "replace"), err_b.decode("utf-8", "replace")


def _check_pull_write_scope(
    host: str,
    dst: str,
    spec: dict[str, Any],
    *,
    canonical_dst: Optional[str] = None,
    remote_home: Optional[str] = None,
    member_relpaths: Optional[list[str]] = None,
) -> list[Any]:
    """Fail-closed `write_scope` check for server destinations of `ztc-wf colab pull`."""
    if spec.get("read_only") is True:
        raise ColabPolicyError("Cannot pull from Colab to SSH server in a read_only job.")
    raw_scope = spec.get("write_scope")
    if not isinstance(raw_scope, list) or not raw_scope:
        raise ColabPolicyError(
            "Cannot pull from Colab to SSH server: job has no declared write_scope "
            "(destination on the server must be explicitly inside write_scope)."
        )
    entries = []
    for item in raw_scope:
        if isinstance(item, str) and item.strip():
            # If the scope entry uses `host:~/...` and we know remote_home, also add expanded entry
            # so canonical `/home/user/...` matches reliably.
            e = parse_scope_entry(item, validate_host=False)
            entries.append(e)
            if remote_home and e.host == host.lower() and e.root == "~":
                rh = remote_home.rstrip("/")
                exp_path = rh if not e.segments else f"{rh}/{'/'.join(e.segments)}"
                if e.is_explicit_dir:
                    exp_path += "/"
                entries.append(parse_scope_entry(f"{host}:{exp_path}", validate_host=False))
    if not entries:
        raise ColabPolicyError("Job write_scope has no valid entries.")

    if path_in_scope(host, dst, entries) is not True:
        raise ColabPolicyError(
            f"Pull destination '{host}:{dst}' is outside job write_scope ({', '.join(str(x) for x in raw_scope)})."
        )
    if canonical_dst is not None:
        if path_in_scope(host, canonical_dst, entries) is not True:
            raise ColabPolicyError(
                f"Canonical pull destination '{host}:{canonical_dst}' escapes job write_scope "
                f"({', '.join(str(x) for x in raw_scope)})."
            )
    if member_relpaths is not None:
        base_dir = (canonical_dst or dst).rstrip("/")
        for rel in member_relpaths:
            full_m = f"{base_dir}/{rel.lstrip('/')}"
            if path_in_scope(host, full_m, entries) is not True:
                raise ColabPolicyError(
                    f"Pull archive member '{rel}' resolves outside job write_scope ({host}:{full_m})."
                )
    return entries


def _split_remote_parent_base(remote_path: str) -> tuple[str, str]:
    clean = remote_path.rstrip("/")
    if clean.startswith("~/"):
        body = clean[2:]
        if "/" in body:
            par, base = body.rsplit("/", 1)
            return f"~/{par}", _validate_base_name(base)
        return "~", _validate_base_name(body)
    par, base = posixpath.split(clean)
    return (par or "/"), _validate_base_name(base)


def _read_exact_chunk(stream: Any, size: int) -> bytes:
    """Read up to `size` bytes from `stream`, stopping early only on EOF."""
    buf = bytearray()
    while len(buf) < size:
        piece = stream.read(size - len(buf))
        if not piece:
            break
        buf.extend(piece)
    return bytes(buf)


def _worker_should_relay(
    ctx: CallerContext,
    cfg: WorkfusionConfig,
    policy: ColabPolicy,
    *,
    client_factory: Optional[Any] = None,
) -> bool:
    """Return True when worker-side exec should route through the runner's file-based relay."""
    from .colab_relay import should_use_relay

    if not should_use_relay(ctx) or client_factory is not None:
        return False
    assert ctx.job_dir is not None
    if (ctx.job_dir / "colab_relay").exists():
        return True
    return cfg.colab_command_prefix is None and policy.command_prefix is None


def _run_internal_exec(
    cfg: WorkfusionConfig,
    ctx: CallerContext,
    policy: ColabPolicy,
    client: ColabClient,
    session: str,
    *,
    code: str,
    timeout: float,
    wall_timeout: float,
    client_factory: Optional[Any] = None,
) -> ExecResult:
    from .colab_relay import MAX_RELAY_WALL_TIMEOUT_S, runtime_op_serialize_lock, submit_relay_exec

    if _worker_should_relay(ctx, cfg, policy, client_factory=client_factory):
        assert ctx.job_dir is not None
        wt = max(1.0, min(float(wall_timeout), MAX_RELAY_WALL_TIMEOUT_S))
        return submit_relay_exec(ctx.job_dir, session, code=code, timeout=timeout, wall_timeout=wt)
    if not ctx.is_worker:
        with runtime_op_serialize_lock(cfg.state_dir, session, timeout=min(60.0, max(5.0, wall_timeout))) as got:
            if not got:
                raise ColabError(f"Runtime '{session}' busy or stopping; could not acquire execution lock.")
            return client.exec_code(session, code=code, timeout=timeout, wall_timeout=wall_timeout)
    return client.exec_code(session, code=code, timeout=timeout, wall_timeout=wall_timeout)


def push_stream(
    config: WorkfusionConfig,
    ctx: CallerContext,
    *,
    host: str,
    src: str,
    session: str,
    dst: str,
    chunk_bytes: int = DEFAULT_STREAM_CHUNK_BYTES,
    timeout: float = 600.0,
    via: str = "auto",
    dereference: bool = True,
    client_factory: Optional[Callable[[WorkfusionConfig, ColabPolicy], ColabClient]] = None,
    ssh_builder: Optional[SshCmdBuilder] = None,
    drive_token_provider: Optional[Callable[[], Any]] = None,
) -> dict[str, Any]:
    """Stream `<host>:<src>` -> PC RAM -> Colab `<session>:<dst>` with ZERO PC disk writes.

    `via`:
      - `"auto"` (default): uses Google Drive staging when payload > 32 MiB and Drive quota project
        (or runner relay) is available; otherwise falls back to direct Jupyter chunked upload.
      - `"drive"`: always stage via Google Drive (Colab login account `ztc-wf-cache`; ephemeral entry
        deleted after fetch; reuses existing permanent cache entry without deleting it).
      - `"direct"`: always stream directly over Jupyter Contents API chunked PUT.

    Dereferences valid symlinks by default (`dereference=True`, failing clearly on dangling links/cycles);
    pass `dereference=False` (`--no-dereference`) to preserve safe relative intra-tree symlinks.
    Verifies BOTH tar-stream SHA-256 and deterministic sorted per-file manifest SHA-256 on both ends.
    """
    _suppress_wer_dialogs()
    via_clean = str(via or "auto").strip().lower()
    if via_clean not in ("auto", "drive", "direct"):
        raise ColabPolicyError(f"Invalid --via value {via!r}: expected 'auto', 'drive', or 'direct'.")
    cfg = dataclasses.replace(config, state_dir=ctx.state_dir) if ctx.state_dir != config.state_dir else config
    _verify_session_access(cfg, ctx, session, allow_coordinator_any_wf=(not ctx.is_worker))
    spec = read_json(ctx.job_dir / "spec.json", default=None) if ctx.job_dir else None
    policy = load_effective_policy(cfg, ctx, spec)
    canon_host = _validate_ssh_host_for_transfer(host, policy, spec)
    clean_src = validate_server_path(src, label="src")
    check_push_path_allowed(clean_src)
    check_drive_deny_globs(clean_src, policy.drive_deny_globs, target_kind="server", label="push src")
    clean_dst = validate_colab_path(dst, allowed_roots=_ALLOWED_COLAB_DST_ROOTS, label="dst")
    parent_src, base_src = _split_remote_parent_base(clean_src)
    csize = max(MIN_STREAM_CHUNK_BYTES, min(int(chunk_bytes), MAX_STREAM_CHUNK_BYTES))

    build_ssh = ssh_builder or default_ssh_cmd
    from .colab_drive import (
        DEFAULT_DRIVE_CHUNK_BYTES,
        DRIVE_AUTO_THRESHOLD_BYTES,
        push_via_drive,
    )
    from .colab_relay import should_use_relay

    relay_active = bool(
        should_use_relay(ctx)
        and ctx.job_dir is not None
        and (ctx.job_dir / "colab_relay" / "heartbeat.json").is_file()
        and drive_token_provider is None
    )
    has_drive_cfg = bool((cfg.colab_quota_project or "").strip()) or relay_active
    drive_warning: Optional[str] = None
    if via_clean == "drive" and not has_drive_cfg:
        raise ColabPolicyError(
            "push --via drive requires ZTC_WF_COLAB_QUOTA_PROJECT (or an active v1.2 runner relay with it configured)."
        )

    # Compute source manifest once on SSH server (validates dangling links, cycles, cred/deny_globs, hardlinks).
    op_deadline = time.monotonic() + max(10.0, float(timeout))
    max_b = int(round(policy.push_max_gb * 1_000_000_000)) if policy.push_max_gb > 0.0 else 0
    manifest_script = _build_server_manifest_script(
        dereference=bool(dereference),
        deny_globs=policy.drive_deny_globs,
        check_credentials=True,
        max_bytes=max_b,
    )
    rc_m, out_m, err_m = _remote_python_exec(
        canon_host,
        manifest_script,
        [clean_src],
        ssh_builder=build_ssh,
        timeout=max(60.0, op_deadline - time.monotonic()),
    )
    kv_src = _parse_kv_lines(out_m)
    _raise_manifest_error(canon_host, clean_src, kv_src, rc_m, err_m, out_m)
    src_manifest = kv_src["WF_MANIFEST"]
    src_files = int(kv_src.get("WF_FILES") or 0)
    src_bytes = int(kv_src.get("WF_BYTES") or 0)
    src_real = str(kv_src.get("WF_REAL") or clean_src)
    check_drive_deny_globs(src_real, policy.drive_deny_globs, target_kind="server", label="push src (resolved)")
    _check_push_max_bytes(src_bytes, policy.push_max_gb, label="push")

    use_drive = via_clean == "drive" or (via_clean == "auto" and src_bytes > DRIVE_AUTO_THRESHOLD_BYTES and has_drive_cfg)
    if via_clean == "auto" and src_bytes > DRIVE_AUTO_THRESHOLD_BYTES and not has_drive_cfg:
        drive_warning = (
            f"Payload is {src_bytes / 1_048_576:.1f} MiB (> 32 MiB) but ZTC_WF_COLAB_QUOTA_PROJECT is unset; "
            "falling back to slower direct Jupyter push."
        )
    if use_drive:
        drive_chunk = int(chunk_bytes) if chunk_bytes != DEFAULT_STREAM_CHUNK_BYTES else DEFAULT_DRIVE_CHUNK_BYTES
        return push_via_drive(
            cfg,
            ctx,
            host=canon_host,
            src=clean_src,
            session=session,
            dst=clean_dst,
            chunk_bytes=drive_chunk,
            timeout=max(120.0, float(timeout)),
            dereference=bool(dereference),
            client_factory=client_factory,
            token_provider=drive_token_provider,
            ssh_builder=ssh_builder,
            _precomputed_manifest=(src_manifest.lower(), src_files, src_bytes, src_real),
        )

    client = client_factory(cfg, policy) if client_factory else ColabClient(cfg, policy=policy)
    http = client.http_for_session(session, refresh=True, timeout=min(180.0, max(30.0, timeout)))
    if http is None:
        raise ColabError(f"Could not obtain runtime proxy URL/token for session '{session}'.")

    xfer_id = uuid.uuid4().hex[:12]
    remote_tmp = f"/tmp/wf_xfer_{xfer_id}.tar"

    with _runtime_op_lease(cfg, session, "push") as renew_lease:
        # 2. Single-pass fd-verified tar stream over SSH -> Jupyter Contents API chunked PUT in RAM.
        tar_cmd = _build_server_tar_stream_cmd(parent_src, base_src)
        tar_script_bytes = _build_server_tar_stream_script(
            dereference=bool(dereference), deny_globs=policy.drive_deny_globs
        ).encode("utf-8")
        ssh_argv = build_ssh(canon_host, tar_cmd)
        job = KillOnCloseJob()
        proc: Optional[subprocess.Popen[bytes]] = None
        err_holder: list[bytes] = []
        err_ov = [False]
        t_err: Optional[threading.Thread] = None
        t_in: Optional[threading.Thread] = None
        stream_hasher = hashlib.sha256()
        tar_bytes_sent = 0
        chunks_sent = 0
        t0 = time.monotonic()
        last_hb = t0
        deadline = t0 + max(10.0, float(timeout))
        uploaded_any = False

        def _send_one_chunk(raw_buf: bytes, chunk_num: Optional[int], expected_offset: int) -> None:
            nonlocal http, remote_tmp, uploaded_any
            for attempt in range(2):
                try:
                    http.put_chunk(remote_tmp, raw_buf, chunk=chunk_num, timeout=min(180.0, max(15.0, deadline - time.monotonic())))
                    uploaded_any = True
                    return
                except ColabError as exc:
                    status = getattr(exc, "http_status", None)
                    # Fallback from /tmp to /content on chunk 1 if proxy rejects /tmp.
                    if not uploaded_any and expected_offset == 0 and status in (403, 404) and remote_tmp.startswith("/tmp/"):
                        remote_tmp = f"/content/wf_xfer_{xfer_id}.tar"
                        continue
                    if status in (401, 403) and attempt == 0:
                        refreshed = client.http_for_session(
                            session, refresh=True, min_ttl_seconds=1e9, timeout=min(180.0, timeout)
                        )
                        if refreshed is not None:
                            http = refreshed
                            meta = http.get_meta(remote_tmp)
                            cur_sz = int(meta.get("size") or 0) if isinstance(meta, dict) and meta.get("size") is not None else -1
                            if cur_sz == expected_offset + len(raw_buf):
                                uploaded_any = True
                                return
                            if cur_sz == expected_offset or (expected_offset == 0 and cur_sz == -1):
                                continue
                    if attempt == 0 and status in (None, 500, 502, 503, 504):
                        with contextlib.suppress(ColabError):
                            meta = http.get_meta(remote_tmp)
                            cur_sz = int(meta.get("size") or 0) if isinstance(meta, dict) and meta.get("size") is not None else -1
                            if cur_sz == expected_offset + len(raw_buf):
                                uploaded_any = True
                                return
                            if cur_sz == expected_offset or (expected_offset == 0 and cur_sz == -1):
                                continue
                    raise

        try:
            proc = subprocess.Popen(
                ssh_argv,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                creationflags=_NO_WINDOW if os.name == "nt" else 0,
            )
            job.assign(proc.pid)
            assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None
            t_in = threading.Thread(
                target=_write_stdin_bytes, args=(proc.stdin, tar_script_bytes), daemon=True
            )
            t_in.start()
            t_err = threading.Thread(
                target=_drain_bounded, args=(proc.stderr, MAX_CLI_STDERR_BYTES, err_holder, err_ov), daemon=True
            )
            t_err.start()

            tail_buf = b""

            def _read_piece(n: int) -> bytes:
                nonlocal tail_buf
                assert proc.stdout is not None
                if tail_buf:
                    if len(tail_buf) >= n:
                        out, tail_buf = tail_buf[:n], tail_buf[n:]
                        return out
                    more = _read_exact_chunk(proc.stdout, n - len(tail_buf))
                    out = tail_buf + more
                    tail_buf = b""
                    return out
                return _read_exact_chunk(proc.stdout, n)

            cur_chunk = _read_piece(csize)
            if not cur_chunk:
                proc.wait(timeout=10)
                t_err.join(timeout=2.0)
                err_txt = sanitize_diagnostic((err_holder[0] if err_holder else b"").decode("utf-8", "replace"), limit=200)
                raise ColabError(f"Empty tar stream from {canon_host}:{clean_src} (rc={proc.returncode}): {err_txt}")

            # 1-chunk lookahead so we know whether `cur_chunk` is final (`chunk=-1` if multi-chunk).
            idx = 1
            while cur_chunk:
                if time.monotonic() > deadline:
                    raise ColabError(f"push timed out after {timeout:.0f}s during transfer.")
                nxt_chunk = _read_piece(csize)
                is_last = not nxt_chunk
                if idx == 1 and is_last:
                    c_param: Optional[int] = None
                elif is_last:
                    c_param = -1
                else:
                    c_param = idx

                # Adaptive chunk halving on HTTP 413 on very first chunk.
                if idx == 1 and not uploaded_any:
                    try:
                        _send_one_chunk(cur_chunk, c_param, tar_bytes_sent)
                        stream_hasher.update(cur_chunk)
                        tar_bytes_sent += len(cur_chunk)
                        chunks_sent += 1
                    except ColabError as exc:
                        if getattr(exc, "http_status", None) != 413 or csize <= MIN_STREAM_CHUNK_BYTES:
                            raise
                        pending_buf = cur_chunk
                        while pending_buf:
                            csize = max(MIN_STREAM_CHUNK_BYTES, csize // 2)
                            sub = pending_buf[:csize]
                            part_last = is_last and (len(sub) == len(pending_buf))
                            pc = None if (idx == 1 and part_last) else (-1 if part_last else idx)
                            try:
                                _send_one_chunk(sub, pc, tar_bytes_sent)
                            except ColabError as sub_exc:
                                if (
                                    idx == 1
                                    and getattr(sub_exc, "http_status", None) == 413
                                    and csize > MIN_STREAM_CHUNK_BYTES
                                ):
                                    continue
                                raise
                            stream_hasher.update(sub)
                            tar_bytes_sent += len(sub)
                            chunks_sent += 1
                            idx += 1
                            pending_buf = pending_buf[len(sub) :]
                            break
                        if pending_buf or nxt_chunk:
                            tail_buf = pending_buf + nxt_chunk + tail_buf
                            cur_chunk = _read_piece(csize)
                        else:
                            cur_chunk = b""
                        continue
                else:
                    _send_one_chunk(cur_chunk, c_param, tar_bytes_sent)
                    stream_hasher.update(cur_chunk)
                    tar_bytes_sent += len(cur_chunk)
                    chunks_sent += 1

                idx += 1
                cur_chunk = nxt_chunk
                now_m = time.monotonic()
                if now_m - last_hb >= 30.0:
                    renew_lease()
                    last_hb = now_m

            rem_w = max(5.0, deadline - time.monotonic())
            proc.wait(timeout=rem_w)
            t_err.join(timeout=2.0)
            if proc.returncode != 0:
                err_txt = sanitize_diagnostic((err_holder[0] if err_holder else b"").decode("utf-8", "replace"), limit=200)
                raise ColabError(f"ssh tar failed on {canon_host} (exit {proc.returncode}): {err_txt}")

            transfer_elapsed = max(0.001, time.monotonic() - t0)
            stream_sha256 = stream_hasher.hexdigest()

            # 3. Verify tar sha256, extract via shared CVE-2025-4517-safe extractor into a fresh
            #    staging dir & swap cleanly into place, then verify manifest.
            push_stage_dir = f"{clean_dst.rstrip('/')}/wf_push_stage_{xfer_id}"
            push_bak_path = f"{clean_dst.rstrip('/')}/wf_push_bak_{xfer_id}"
            verify_manifest_py = _build_server_manifest_script(
                dereference=bool(dereference), deny_globs=(), check_credentials=False
            )
            extract_code = (
                "import hashlib, os, shutil, sys\n"
                + SAFE_EXTRACT_STREAM_PY
                + "\n"
                f"tmp_tar = {remote_tmp!r}\n"
                f"dst_dir = {clean_dst!r}\n"
                f"stage_dir = {push_stage_dir!r}\n"
                f"bak_path = {push_bak_path!r}\n"
                f"base_name = {base_src!r}\n"
                f"expect_tar = {stream_sha256!r}\n"
                f"allow_sym = {not bool(dereference)!r}\n"
                "swapped = False\n"
                "moved_bak = False\n"
                "extracted = ''\n"
                "try:\n"
                "    ht = hashlib.sha256()\n"
                "    with open(tmp_tar, 'rb') as fh:\n"
                "        while True:\n"
                "            b = fh.read(1048576)\n"
                "            if not b:\n"
                "                break\n"
                "            ht.update(b)\n"
                "    got_tar = ht.hexdigest()\n"
                "    print(f'WF_TAR_SHA={got_tar}')\n"
                "    if got_tar != expect_tar:\n"
                "        print('WF_ERR=tar_sha_mismatch')\n"
                "        sys.exit(4)\n"
                "    os.makedirs(dst_dir, exist_ok=True)\n"
                "    os.makedirs(stage_dir, exist_ok=True)\n"
                "    real_dst = os.path.realpath(dst_dir)\n"
                "    real_stage = os.path.realpath(stage_dir)\n"
                "    with open(tmp_tar, 'rb') as tfh:\n"
                "        safe_extract_tar_stream(tfh, real_stage, expect_base=base_name, allow_symlinks=allow_sym, tar_mode='r|*')\n"
                "    staged_item = os.path.join(real_stage, base_name)\n"
                "    extracted = os.path.join(real_dst, base_name)\n"
                "    if not os.path.exists(staged_item) and not os.path.islink(staged_item):\n"
                "        print('WF_ERR=missing_extracted_root')\n"
                "        sys.exit(5)\n"
                "    if os.path.exists(extracted) or os.path.islink(extracted):\n"
                "        os.replace(extracted, bak_path)\n"
                "        moved_bak = True\n"
                "    os.replace(staged_item, extracted)\n"
                "    swapped = True\n"
                "    sys.argv = ['m', extracted]\n"
                + "\n".join("    " + ln for ln in verify_manifest_py.splitlines())
                + "\n    if moved_bak and (os.path.exists(bak_path) or os.path.islink(bak_path)):\n"
                "        if os.path.isdir(bak_path) and not os.path.islink(bak_path):\n"
                "            shutil.rmtree(bak_path, ignore_errors=True)\n"
                "        else:\n"
                "            os.remove(bak_path)\n"
                "        moved_bak = False\n"
                "except BaseException:\n"
                "    if moved_bak and (os.path.exists(bak_path) or os.path.islink(bak_path)):\n"
                "        try:\n"
                "            if swapped and extracted and (os.path.exists(extracted) or os.path.islink(extracted)):\n"
                "                if os.path.isdir(extracted) and not os.path.islink(extracted):\n"
                "                    shutil.rmtree(extracted, ignore_errors=True)\n"
                "                else:\n"
                "                    os.remove(extracted)\n"
                "            os.replace(bak_path, extracted)\n"
                "        except OSError:\n"
                "            pass\n"
                "    raise\n"
                "finally:\n"
                "    try:\n"
                "        os.remove(tmp_tar)\n"
                "    except OSError:\n"
                "        pass\n"
                "    shutil.rmtree(stage_dir, ignore_errors=True)\n"
            )
            renew_lease()
            rem_ext = max(60.0, op_deadline - time.monotonic())
            ex = _run_internal_exec(
                cfg, ctx, policy, client, session,
                code=extract_code, timeout=0.0, wall_timeout=rem_ext, client_factory=client_factory,
            )
            kv_dst = _parse_kv_lines(ex.stdout)
            dst_tar_sha = kv_dst.get("WF_TAR_SHA")
            dst_manifest = kv_dst.get("WF_MANIFEST")
            if dst_tar_sha and dst_tar_sha != stream_sha256:
                raise ColabError(
                    f"SHA-256 mismatch on push tar stream: expected {stream_sha256}, got {dst_tar_sha}."
                )
            if ex.returncode != 0 or not dst_manifest:
                why = kv_dst.get("WF_ERR") or sanitize_diagnostic(ex.stderr or ex.stdout, limit=200)
                raise ColabError(f"Colab extract/verify failed: {why}")
            if dst_manifest != src_manifest:
                raise ColabError(
                    f"SHA-256 mismatch on push manifest: server={src_manifest}, colab={dst_manifest}."
                )
            total_elapsed = max(0.001, time.monotonic() - t0)
            res_out: dict[str, Any] = {
                "ok": True,
                "via": "direct",
                "direction": "push",
                "host": canon_host,
                "src": clean_src,
                "session": session,
                "dst": f"{clean_dst.rstrip('/')}/{base_src}",
                "files": src_files,
                "payload_bytes": src_bytes,
                "tar_bytes": tar_bytes_sent,
                "chunks": chunks_sent,
                "transfer_seconds": round(transfer_elapsed, 3),
                "total_seconds": round(total_elapsed, 3),
                "mib_per_s": round((tar_bytes_sent / 1_048_576.0) / transfer_elapsed, 3),
                "mb_per_s": round((tar_bytes_sent / 1_000_000.0) / transfer_elapsed, 3),
                "tar_sha256": stream_sha256,
                "src_manifest_sha256": src_manifest,
                "dst_manifest_sha256": dst_manifest,
                "sha256_verified": True,
                "dereference": bool(dereference),
                "pc_disk_bytes": 0,
            }
            if drive_warning:
                res_out["warning"] = drive_warning
            return res_out
        finally:
            if proc is not None and proc.poll() is None:
                job.terminate()
                kill_process_tree(proc.pid)
                with contextlib.suppress(subprocess.TimeoutExpired):
                    proc.wait(timeout=3)
            job.close()
            if t_in is not None:
                t_in.join(timeout=1.0)
            if t_err is not None:
                t_err.join(timeout=1.0)
            if uploaded_any:
                with contextlib.suppress(Exception):
                    http.delete_path(remote_tmp, timeout=15.0)


def pull_stream(
    config: WorkfusionConfig,
    ctx: CallerContext,
    *,
    session: str,
    src: str,
    host: str,
    dst: str,
    chunk_bytes: int = DEFAULT_STREAM_CHUNK_BYTES,
    overwrite: bool = False,
    timeout: float = 600.0,
    client_factory: Optional[Callable[[WorkfusionConfig, ColabPolicy], ColabClient]] = None,
    ssh_builder: Optional[SshCmdBuilder] = None,
) -> dict[str, Any]:
    """Stream Colab `<session>:<src>` -> PC RAM -> `<host>:<dst>` with ZERO PC disk writes.

    Enforces job `write_scope` (canonicalized via `os.path.realpath` + per-member check for globs),
    stages archive on the server, verifies both tar and per-file manifest SHA-256 before moving into place.
    """
    _suppress_wer_dialogs()
    if ctx.job_id is None or ctx.job_dir is None:
        raise ColabPolicyError("Pulling to an SSH server requires a job_id with an explicit write_scope.")
    cfg = dataclasses.replace(config, state_dir=ctx.state_dir) if ctx.state_dir != config.state_dir else config
    _verify_session_access(cfg, ctx, session, allow_coordinator_any_wf=False)
    spec = read_json(ctx.job_dir / "spec.json", default=None)
    if not isinstance(spec, dict):
        raise ColabPolicyError(f"spec.json missing or invalid for job '{ctx.job_id}'.")
    policy = load_effective_policy(cfg, ctx, spec)
    canon_host = _validate_ssh_host_for_transfer(host, policy, spec)
    clean_src = validate_colab_path(src, label="src")
    clean_dst = validate_server_path(dst, label="dst")
    parent_src, base_src = _split_remote_parent_base(clean_src)
    csize = max(MIN_STREAM_CHUNK_BYTES, min(int(chunk_bytes), MAX_STREAM_CHUNK_BYTES))

    # 1. Lexical write_scope check BEFORE contacting Colab or server!
    scope_entries = _check_pull_write_scope(canon_host, clean_dst, spec)
    has_glob_scope = any(getattr(e, "is_glob", False) for e in scope_entries)

    build_ssh = ssh_builder or default_ssh_cmd
    # 2. Canonicalize `dst` on the server (stops parent-symlink escapes outside write_scope).
    canon_py = (
        "import os, sys\n"
        "p = os.path.expanduser(sys.argv[1])\n"
        "print('WF_REAL=' + os.path.realpath(p))\n"
        "print('WF_HOME=' + os.path.expanduser('~'))\n"
    )
    rc_c, out_c, err_c = _remote_python_exec(
        canon_host, canon_py, [clean_dst], ssh_builder=build_ssh, timeout=30.0
    )
    kv_c = _parse_kv_lines(out_c)
    if rc_c != 0 or "WF_REAL" not in kv_c:
        raise ColabError(
            f"Could not canonicalize pull destination on {canon_host}:{clean_dst}: "
            f"{sanitize_diagnostic(err_c or out_c, limit=180)}"
        )
    canonical_dst = kv_c["WF_REAL"]
    remote_home = kv_c.get("WF_HOME")
    _check_pull_write_scope(
        canon_host, clean_dst, spec, canonical_dst=canonical_dst, remote_home=remote_home
    )

    client = client_factory(cfg, policy) if client_factory else ColabClient(cfg, policy=policy)
    http = client.http_for_session(session, refresh=True, timeout=min(180.0, max(30.0, timeout)))
    if http is None:
        raise ColabError(f"Could not obtain runtime proxy URL/token for session '{session}'.")

    xfer_id = uuid.uuid4().hex[:12]
    colab_tmp = f"/tmp/wf_xfer_{xfer_id}.tar"
    colab_split_dir = f"/tmp/wf_split_{xfer_id}"
    server_stage_tar = f"{canonical_dst.rstrip('/')}/wf_pull_{xfer_id}.tar"
    server_stage_dir = f"{canonical_dst.rstrip('/')}/wf_pull_stage_{xfer_id}"
    server_bak_path = f"{canonical_dst.rstrip('/')}/wf_pull_bak_{xfer_id}"
    created_colab_tmp = False
    created_split = False
    created_server_stage = False
    op_deadline = time.monotonic() + max(10.0, float(timeout))

    with _runtime_op_lease(cfg, session, "pull") as renew_lease:
        try:
            # 3. Compute source manifest & pack safe tar archive on Colab runtime.
            pack_code = (
                "import hashlib, os, sys, tarfile\n"
                f"src_path = {clean_src!r}\n"
                f"parent_dir = {parent_src!r}\n"
                f"base_name = {base_src!r}\n"
                f"tmp_tar = {colab_tmp!r}\n"
                "sys.argv = ['m', src_path]\n"
                + _MANIFEST_PY
                + "\nwith tarfile.open(tmp_tar, 'w') as tf:\n"
                "    full = os.path.join(parent_dir, base_name)\n"
                "    def _filt(ti):\n"
                "        if ti.issym() or ti.islnk() or ti.isdev() or ti.isfifo():\n"
                "            raise RuntimeError('unsafe_member_type')\n"
                "        return ti\n"
                "    tf.add(full, arcname=base_name, recursive=True, filter=_filt)\n"
                "ht = hashlib.sha256()\n"
                "tsz = 0\n"
                "with open(tmp_tar, 'rb') as fh:\n"
                "    while True:\n"
                "        b = fh.read(1048576)\n"
                "        if not b:\n"
                "            break\n"
                "        ht.update(b)\n"
                "        tsz += len(b)\n"
                "print(f'WF_TAR_SHA={ht.hexdigest()}')\n"
                "print(f'WF_TAR_BYTES={tsz}')\n"
            )
            ex = _run_internal_exec(
                cfg, ctx, policy, client, session,
                code=pack_code, timeout=0.0, wall_timeout=max(60.0, op_deadline - time.monotonic()),
                client_factory=client_factory,
            )
            kv_src = _parse_kv_lines(ex.stdout)
            if ex.returncode != 0 or "WF_MANIFEST" not in kv_src or "WF_TAR_SHA" not in kv_src:
                why = kv_src.get("WF_ERR") or sanitize_diagnostic(ex.stderr or ex.stdout, limit=200)
                raise ColabError(f"Failed to pack source on Colab '{session}:{clean_src}': {why}")
            created_colab_tmp = True
            src_manifest = kv_src["WF_MANIFEST"]
            src_tar_sha = kv_src["WF_TAR_SHA"]
            src_files = int(kv_src.get("WF_FILES") or 0)
            src_bytes = int(kv_src.get("WF_BYTES") or 0)
            expected_tar_bytes = int(kv_src.get("WF_TAR_BYTES") or 0)

            # 4. Stream tar bytes directly from Colab -> PC RAM (64 KiB) -> server staging file.
            stage_cmd = f"mkdir -p {shlex.quote(canonical_dst)} && cat > {shlex.quote(server_stage_tar)}"
            ssh_argv = build_ssh(canon_host, stage_cmd)
            job = KillOnCloseJob()
            proc: Optional[subprocess.Popen[bytes]] = None
            err_holder: list[bytes] = []
            err_ov = [False]
            t_err: Optional[threading.Thread] = None
            stream_hasher = hashlib.sha256()
            tar_bytes_recv = 0
            transport_used = "files_stream"
            t0 = time.monotonic()
            last_hb = t0
            deadline = t0 + max(10.0, float(timeout))
            try:
                proc = subprocess.Popen(
                    ssh_argv,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                    creationflags=_NO_WINDOW if os.name == "nt" else 0,
                )
                created_server_stage = True
                job.assign(proc.pid)
                assert proc.stdin is not None and proc.stderr is not None
                t_err = threading.Thread(
                    target=_drain_bounded, args=(proc.stderr, MAX_CLI_STDERR_BYTES, err_holder, err_ov), daemon=True
                )
                t_err.start()

                resp = None
                try:
                    resp = http.open_file_stream(
                        colab_tmp, timeout=min(180.0, max(30.0, deadline - time.monotonic()))
                    )
                except ColabError as exc:
                    if getattr(exc, "http_status", None) not in (403, 404, 405):
                        raise
                    resp = None

                if resp is not None:
                    with resp:
                        while True:
                            if time.monotonic() > deadline:
                                raise ColabError(f"pull timed out after {timeout:.0f}s during transfer.")
                            buf = resp.read(65536)
                            if not buf:
                                break
                            stream_hasher.update(buf)
                            proc.stdin.write(buf)
                            tar_bytes_recv += len(buf)
                            now_m = time.monotonic()
                            if now_m - last_hb >= 30.0:
                                renew_lease()
                                last_hb = now_m
                else:
                    # Fallback when `/files/` is blocked: split tar on Colab VM into `csize` parts
                    # and fetch each part in RAM via `/api/contents/?content=1&format=base64`.
                    transport_used = "contents_split"
                    split_code = (
                        "import os\n"
                        f"os.makedirs({colab_split_dir!r}, exist_ok=True)\n"
                        "idx = 0\n"
                        f"with open({colab_tmp!r}, 'rb') as src:\n"
                        "    while True:\n"
                        f"        b = src.read({csize})\n"
                        "        if not b:\n"
                        "            break\n"
                        f"        with open(f'{colab_split_dir}/p{{idx:06d}}.bin', 'wb') as dst:\n"
                        "            dst.write(b)\n"
                        "        idx += 1\n"
                        "print(f'WF_PARTS={idx}')\n"
                    )
                    sp_ex = _run_internal_exec(
                        cfg, ctx, policy, client, session,
                        code=split_code, timeout=0.0, wall_timeout=max(60.0, deadline - time.monotonic()),
                        client_factory=client_factory,
                    )
                    sp_kv = _parse_kv_lines(sp_ex.stdout)
                    if sp_ex.returncode != 0 or "WF_PARTS" not in sp_kv:
                        raise ColabError(
                            f"Colab split fallback failed: {sanitize_diagnostic(sp_ex.stderr or sp_ex.stdout, limit=180)}"
                        )
                    created_split = True
                    n_parts = int(sp_kv["WF_PARTS"])
                    for pi in range(n_parts):
                        if time.monotonic() > deadline:
                            raise ColabError(f"pull timed out after {timeout:.0f}s during split transfer.")
                        part_path = f"{colab_split_dir}/p{pi:06d}.bin"
                        try:
                            part_b = http.get_content_bytes(part_path, timeout=min(180.0, max(20.0, deadline - time.monotonic())))
                        except ColabError as exc:
                            if getattr(exc, "http_status", None) in (401, 403):
                                refreshed = client.http_for_session(session, refresh=True, min_ttl_seconds=1e9)
                                if refreshed is not None:
                                    http = refreshed
                                    part_b = http.get_content_bytes(part_path, timeout=120.0)
                                else:
                                    raise
                            else:
                                raise
                        stream_hasher.update(part_b)
                        proc.stdin.write(part_b)
                        tar_bytes_recv += len(part_b)
                        http.delete_path(part_path, timeout=15.0)
                        now_m = time.monotonic()
                        if now_m - last_hb >= 30.0:
                            renew_lease()
                            last_hb = now_m

                proc.stdin.flush()
                proc.stdin.close()
                proc.wait(timeout=max(5.0, deadline - time.monotonic()))
                t_err.join(timeout=2.0)
                if proc.returncode != 0:
                    err_txt = sanitize_diagnostic(
                        (err_holder[0] if err_holder else b"").decode("utf-8", "replace"), limit=200
                    )
                    raise ColabError(f"ssh staging write failed on {canon_host} (exit {proc.returncode}): {err_txt}")
            finally:
                if proc is not None and proc.poll() is None:
                    job.terminate()
                    kill_process_tree(proc.pid)
                    with contextlib.suppress(subprocess.TimeoutExpired):
                        proc.wait(timeout=3)
                job.close()
                if t_err is not None:
                    t_err.join(timeout=1.0)

            transfer_elapsed = max(0.001, time.monotonic() - t0)
            stream_sha = stream_hasher.hexdigest()
            if stream_sha != src_tar_sha or (expected_tar_bytes and tar_bytes_recv != expected_tar_bytes):
                raise ColabError(
                    f"SHA-256 mismatch on pull stream: colab={src_tar_sha} ({expected_tar_bytes} B), "
                    f"stream={stream_sha} ({tar_bytes_recv} B)."
                )

            # 5. If any write_scope entry uses globs, validate every tar member path before extracting.
            if has_glob_scope:
                list_py = (
                    "import json, sys, tarfile\n"
                    "with tarfile.open(sys.argv[1], 'r:*') as tf:\n"
                    "    print(json.dumps([m.name for m in tf.getmembers() if not m.isdir()]))\n"
                )
                rc_l, out_l, err_l = _remote_python_exec(
                    canon_host, list_py, [server_stage_tar], ssh_builder=build_ssh, timeout=60.0
                )
                if rc_l != 0:
                    raise ColabError(f"Failed to list staged tar members: {sanitize_diagnostic(err_l, limit=160)}")
                try:
                    member_names = json.loads(out_l.strip())
                except ValueError as exc:
                    raise ColabError(f"Invalid staged tar member list: {exc}") from None
                _check_pull_write_scope(
                    canon_host, clean_dst, spec,
                    canonical_dst=canonical_dst, remote_home=remote_home,
                    member_relpaths=[str(m) for m in member_names],
                )

            # 6. Server-side verify tar sha256, validate members, extract into staging dir,
            #    refuse overwrite unless `overwrite=True`, backup-rename old dest before atomic swap,
            #    verify manifest BEFORE deleting backup (restore backup on failure)!
            server_extract_py = (
                "import hashlib, os, shutil, sys, tarfile\n"
                "stage_tar, stage_dir, bak_path, dst_dir, base_name, expect_tar, expect_manifest, ow_flag = sys.argv[1:9]\n"
                "overwrite = (ow_flag == '1')\n"
                "moved_bak = False\n"
                "swapped = False\n"
                "final_path = os.path.join(dst_dir, base_name)\n"
                "try:\n"
                "    ht = hashlib.sha256()\n"
                "    with open(stage_tar, 'rb') as fh:\n"
                "        while True:\n"
                "            b = fh.read(1048576)\n"
                "            if not b:\n"
                "                break\n"
                "            ht.update(b)\n"
                "    got_tar = ht.hexdigest()\n"
                "    print(f'WF_TAR_SHA={got_tar}')\n"
                "    if got_tar != expect_tar:\n"
                "        print('WF_ERR=server_tar_sha_mismatch')\n"
                "        sys.exit(4)\n"
                "    if (os.path.exists(final_path) or os.path.islink(final_path)) and not overwrite:\n"
                "        print('WF_ERR=destination_exists')\n"
                "        sys.exit(6)\n"
                "    os.makedirs(stage_dir, exist_ok=True)\n"
                "    real_stage = os.path.realpath(stage_dir)\n"
                "    with tarfile.open(stage_tar, 'r:*') as tf:\n"
                "        members = tf.getmembers()\n"
                "        for m in members:\n"
                "            if m.name.startswith('/') or '..' in m.name.split('/'):\n"
                "                print('WF_ERR=unsafe_member_path')\n"
                "                sys.exit(5)\n"
                "            if m.issym() or m.islnk() or m.isdev() or m.isfifo():\n"
                "                print('WF_ERR=unsafe_member_type')\n"
                "                sys.exit(5)\n"
                "            norm_m = m.name[2:] if m.name.startswith('./') else m.name\n"
                "            top = norm_m.split('/', 1)[0]\n"
                "            if top != base_name:\n"
                "                print('WF_ERR=unexpected_top_member')\n"
                "                sys.exit(5)\n"
                "            tgt = os.path.realpath(os.path.join(real_stage, m.name))\n"
                "            if tgt != real_stage and not tgt.startswith(real_stage + os.sep):\n"
                "                print('WF_ERR=member_escape')\n"
                "                sys.exit(5)\n"
                "        try:\n"
                "            tf.extractall(real_stage, members=members, filter='data')\n"
                "        except TypeError:\n"
                "            tf.extractall(real_stage, members=members)\n"
                "    staged_item = os.path.join(real_stage, base_name)\n"
                "    if not os.path.exists(staged_item):\n"
                "        print('WF_ERR=missing_extracted_root')\n"
                "        sys.exit(5)\n"
                "    if (os.path.exists(final_path) or os.path.islink(final_path)) and overwrite:\n"
                "        os.replace(final_path, bak_path)\n"
                "        moved_bak = True\n"
                "    os.replace(staged_item, final_path)\n"
                "    swapped = True\n"
                "    sys.argv = ['m', final_path]\n"
                + "\n".join("    " + ln for ln in _MANIFEST_PY.splitlines())
                + "\n    if h_all.hexdigest() != expect_manifest:\n"
                "        print('WF_ERR=server_manifest_mismatch')\n"
                "        raise RuntimeError('server_manifest_mismatch')\n"
                "    if moved_bak and (os.path.exists(bak_path) or os.path.islink(bak_path)):\n"
                "        if os.path.isdir(bak_path) and not os.path.islink(bak_path):\n"
                "            shutil.rmtree(bak_path, ignore_errors=True)\n"
                "        else:\n"
                "            os.remove(bak_path)\n"
                "        moved_bak = False\n"
                "except BaseException:\n"
                "    if moved_bak and (os.path.exists(bak_path) or os.path.islink(bak_path)):\n"
                "        try:\n"
                "            if swapped and (os.path.exists(final_path) or os.path.islink(final_path)):\n"
                "                if os.path.isdir(final_path) and not os.path.islink(final_path):\n"
                "                    shutil.rmtree(final_path, ignore_errors=True)\n"
                "                else:\n"
                "                    os.remove(final_path)\n"
                "            os.replace(bak_path, final_path)\n"
                "        except OSError:\n"
                "            pass\n"
                "    raise\n"
                "finally:\n"
                "    try:\n"
                "        os.remove(stage_tar)\n"
                "    except OSError:\n"
                "        pass\n"
                "    shutil.rmtree(stage_dir, ignore_errors=True)\n"
            )
            renew_lease()
            try:
                rc_x, out_x, err_x = _remote_python_exec(
                    canon_host,
                    server_extract_py,
                    [
                        server_stage_tar,
                        server_stage_dir,
                        server_bak_path,
                        canonical_dst,
                        base_src,
                        src_tar_sha,
                        src_manifest,
                        "1" if overwrite else "0",
                    ],
                    ssh_builder=build_ssh,
                    timeout=max(60.0, op_deadline - time.monotonic()),
                )
            except ColabError as exc:
                if getattr(exc, "timed_out", False):
                    # Remote Python extract may still be running; do NOT `rm -rf` staging out from under it!
                    created_server_stage = False
                    raise ColabError(
                        f"Server-side extract timed out on {canon_host} (left staging untouched to avoid racing "
                        f"in-flight extract: {server_stage_dir}, {server_stage_tar}, backup={server_bak_path}): {exc}"
                    ) from None
                raise
            created_server_stage = False
            kv_dst = _parse_kv_lines(out_x)
            if kv_dst.get("WF_ERR") == "destination_exists":
                raise ColabPolicyError(
                    f"Pull destination '{canon_host}:{canonical_dst.rstrip('/')}/{base_src}' already exists "
                    "(pass --overwrite to replace)."
                )
            if rc_x != 0 or "WF_MANIFEST" not in kv_dst:
                why = kv_dst.get("WF_ERR") or sanitize_diagnostic(err_x or out_x, limit=200)
                raise ColabError(f"Server-side staged extract/verify failed on {canon_host}: {why}")
            dst_manifest = kv_dst["WF_MANIFEST"]
            if dst_manifest != src_manifest:
                raise ColabError(
                    f"SHA-256 mismatch on pull manifest: colab={src_manifest}, server={dst_manifest}."
                )
            total_elapsed = max(0.001, time.monotonic() - t0)
            return {
                "ok": True,
                "direction": "pull",
                "session": session,
                "src": clean_src,
                "host": canon_host,
                "dst": f"{canonical_dst.rstrip('/')}/{base_src}",
                "files": src_files,
                "payload_bytes": src_bytes,
                "tar_bytes": tar_bytes_recv,
                "transport": transport_used,
                "transfer_seconds": round(transfer_elapsed, 3),
                "total_seconds": round(total_elapsed, 3),
                "mib_per_s": round((tar_bytes_recv / 1_048_576.0) / transfer_elapsed, 3),
                "mb_per_s": round((tar_bytes_recv / 1_000_000.0) / transfer_elapsed, 3),
                "tar_sha256": src_tar_sha,
                "src_manifest_sha256": src_manifest,
                "dst_manifest_sha256": dst_manifest,
                "sha256_verified": True,
                "pc_disk_bytes": 0,
            }
        finally:
            if created_server_stage:
                with contextlib.suppress(Exception):
                    rm_cmd = f"rm -rf -- {shlex.quote(server_stage_tar)} {shlex.quote(server_stage_dir)}"
                    _run_subprocess(build_ssh(canon_host, rm_cmd), timeout=20.0)
            if created_split:
                with contextlib.suppress(Exception):
                    _run_internal_exec(
                        cfg, ctx, policy, client, session,
                        code=f"import shutil; shutil.rmtree({colab_split_dir!r}, ignore_errors=True)",
                        timeout=15.0, wall_timeout=25.0, client_factory=client_factory,
                    )
            if created_colab_tmp:
                deleted = False
                with contextlib.suppress(Exception):
                    deleted = http.delete_path(colab_tmp, timeout=15.0)
                if not deleted:
                    with contextlib.suppress(Exception):
                        _run_internal_exec(
                            cfg, ctx, policy, client, session,
                            code=f"import os\ntry:\n    os.remove({colab_tmp!r})\nexcept OSError:\n    pass\n",
                            timeout=15.0, wall_timeout=25.0, client_factory=client_factory,
                        )


# ---------------------------------------------------------------------------- park read-only probing

def probe_colab_session_conditions(
    config: WorkfusionConfig,
    session_name: str,
    items: list[dict[str, Any]],
    *,
    prev_states: Optional[dict[str, dict[str, Any]]] = None,
    fetch_log_tail: bool = False,
    timeout: float = 30.0,
    tick_cb: Optional[TickCallback] = None,
    client: Optional[ColabClient] = None,
    now_epoch: Optional[float] = None,
) -> tuple[bool, dict[str, dict[str, Any]], Optional[dict[str, Any]], Optional[str]]:
    """Read-only probe of all `colab` park items sharing `session_name` (one CLI/REST round trip).

    Does NOT refresh `last_activity_at`.
    Returns `(ok, states_by_key, session_meta, error_or_none)`.
    """
    now = time.time() if now_epoch is None else float(now_epoch)
    cli = client or ColabClient(config, policy=policy_from_config(config))
    prev = prev_states or {}
    rec_info = runtime_record_info(config.state_dir, session_name)

    # Check if our own registry already confirmed this runtime stopped (e.g. budget_exceeded).
    if isinstance(rec_info, dict) and rec_info.get("state") == "stopped":
        stop_reason = str(rec_info.get("stop_reason") or "stopped")
        states: dict[str, dict[str, Any]] = {}
        for it in items:
            key = str(it["_key"])
            states[key] = {
                "kind": "colab",
                "session": session_name,
                "path_exists": it.get("path_exists"),
                "process_gone": it.get("process_gone"),
                "state": "runtime_gone",
                "stop_reason": stop_reason,
                "done": False,
                "failed": True,
                "miss_count": 2,
            }
        meta = {
            "session": session_name,
            "alive": False,
            "accelerator": rec_info.get("accelerator"),
            "stop_reason": stop_reason,
            "cu_spent": round(float(rec_info.get("cu_spent") or 0.0), 4),
            "logs": {},
        }
        return True, states, meta, None

    # 1. Verify runtime is still active via `list_sessions()`.
    try:
        live = cli.list_sessions(timeout=min(25.0, timeout), tick_cb=tick_cb)
    except ColabError as exc:
        if "aborted" in str(exc).lower():
            return False, {}, None, "probe aborted"
        return False, {}, None, sanitize_diagnostic(exc, limit=200)

    ep = str(rec_info["endpoint"]) if (isinstance(rec_info, dict) and rec_info.get("endpoint")) else None
    matched = next(
        (s for s in live if s.name == session_name or (ep and s.endpoint == ep)),
        None,
    )
    if matched is None:
        # Require 2 consecutive misses before declaring `runtime_gone` (guards against transient empty list).
        states = {}
        for it in items:
            key = str(it["_key"])
            old = prev.get(key) if isinstance(prev.get(key), dict) else {}
            misses = int(old.get("miss_count") or 0) + 1
            gone = misses >= 2
            states[key] = {
                "kind": "colab",
                "session": session_name,
                "path_exists": it.get("path_exists"),
                "process_gone": it.get("process_gone"),
                "state": "runtime_gone" if gone else "runtime_missing_1",
                "done": False,
                "failed": gone,
                "miss_count": misses,
            }
        meta = {
            "session": session_name,
            "alive": False,
            "accelerator": rec_info.get("accelerator") if isinstance(rec_info, dict) else None,
            "stop_reason": "gone_on_server",
            "cu_spent": round(float(rec_info.get("cu_spent") or 0.0), 4) if isinstance(rec_info, dict) else None,
            "logs": {},
        }
        return True, states, meta, None

    # 2. Pure path-only fast path via Jupyter Contents API `?content=0` (zero kernel impact!).
    need_proc = any(bool(it.get("process_gone")) for it in items)
    log_paths = sorted({str(it["log"]) for it in items if isinstance(it.get("log"), str) and it["log"]})
    paths_needed = sorted({str(it["path_exists"]) for it in items if isinstance(it.get("path_exists"), str) and it["path_exists"]})

    path_map: dict[str, bool] = {}
    proc_map: dict[str, tuple[bool, Optional[str]]] = {}
    logs_map: dict[str, str] = {}

    used_rest_only = False
    if not need_proc and not (fetch_log_tail and log_paths):
        http = cli.http_for_session(session_name, refresh=False, timeout=min(15.0, timeout))
        if http is not None:
            try:
                for p in paths_needed:
                    path_map[p] = http.get_meta(p, timeout=min(15.0, timeout)) is not None
                used_rest_only = True
            except ColabError:
                path_map.clear()

    if not used_rest_only:
        procs_spec = []
        for it in items:
            pg = it.get("process_gone")
            if isinstance(pg, str) and pg:
                key = str(it["_key"])
                old = prev.get(key) if isinstance(prev.get(key), dict) else {}
                procs_spec.append({"key": key, "pattern": pg, "starttime": old.get("proc_starttime")})
        want_logs = log_paths if fetch_log_tail else []
        payload_json = json.dumps({
            "paths": paths_needed,
            "procs": procs_spec,
            "logs": want_logs,
        })
        probe_code = (
            "import json, os\n"
            f"spec = json.loads({payload_json!r})\n"
            "anc = set()\n"
            "cur = os.getpid()\n"
            "for _ in range(32):\n"
            "    anc.add(cur)\n"
            "    try:\n"
            "        st = open(f'/proc/{cur}/stat', 'r', encoding='utf-8', errors='replace').read()\n"
            "        rp = st.rfind(')')\n"
            "        pp = int(st[rp+2:].split()[1]) if rp != -1 else 0\n"
            "    except Exception:\n"
            "        break\n"
            "    if pp <= 1 or pp in anc:\n"
            "        break\n"
            "    cur = pp\n"
            "def _proc_stat(pid):\n"
            "    st = open(f'/proc/{pid}/stat', 'r', encoding='utf-8', errors='replace').read()\n"
            "    rp = st.rfind(')')\n"
            "    if rp == -1:\n"
            "        return None, None\n"
            "    parts = st[rp+2:].split()\n"
            "    if len(parts) < 20:\n"
            "        return None, None\n"
            "    return parts[0], parts[19]\n"
            "proc_res = {}\n"
            "# Check processes FIRST, then paths, so a file written right before exit is seen.\n"
            "for pr in spec['procs']:\n"
            "    pat = pr['pattern']\n"
            "    want_st = pr.get('starttime')\n"
            "    running = False\n"
            "    seen_st = None\n"
            "    if pat.isdigit():\n"
            "        pid = int(pat)\n"
            "        if pid > 1 and pid not in anc and os.path.isdir(f'/proc/{pid}'):\n"
            "            try:\n"
            "                state_c, stime = _proc_stat(pid)\n"
            "                if state_c and state_c != 'Z':\n"
            "                    if want_st is None or str(want_st) == str(stime):\n"
            "                        running = True\n"
            "                        seen_st = str(stime)\n"
            "            except OSError:\n"
            "                pass\n"
            "    else:\n"
            "        for ent in os.listdir('/proc'):\n"
            "            if not ent.isdigit():\n"
            "                continue\n"
            "            pid = int(ent)\n"
            "            if pid <= 1 or pid in anc:\n"
            "                continue\n"
            "            try:\n"
            "                state_c, stime = _proc_stat(pid)\n"
            "                if not state_c or state_c == 'Z':\n"
            "                    continue\n"
            "                cmd = open(f'/proc/{pid}/cmdline', 'rb').read().replace(b'\\x00', b' ').decode('utf-8', 'replace')\n"
            "                low = cmd.lower()\n"
            "                _skip = ('ipykernel', 'jupyter', 'colab', 'dap_multiplexer', 'language_service', 'oom_monitor', 'sshd', 'drive', 'node ', 'tini', 'dumb-init')\n"
            "                if any(k in low for k in _skip):\n"
            "                    continue\n"
            "                if pat in cmd and 'WF_PARK_PROBE=' not in cmd:\n"
            "                    running = True\n"
            "                    seen_st = str(stime)\n"
            "                    break\n"
            "            except OSError:\n"
            "                continue\n"
            "    proc_res[pr['key']] = [running, seen_st]\n"
            "path_res = {p: os.path.exists(p) for p in spec['paths']}\n"
            "logs_res = {}\n"
            "for lp in spec['logs']:\n"
            "    try:\n"
            "        if os.path.isfile(lp):\n"
            "            sz = os.path.getsize(lp)\n"
            "            with open(lp, 'rb') as fh:\n"
            "                if sz > 16384:\n"
            "                    fh.seek(sz - 16384)\n"
            "                raw = fh.read(16384).decode('utf-8', 'replace')\n"
            "            logs_res[lp] = '\\n'.join(raw.splitlines()[-40:])[-4096:]\n"
            "    except OSError:\n"
            "        pass\n"
            "print('WF_PARK_PROBE=' + json.dumps({'paths': path_res, 'procs': proc_res, 'logs': logs_res}))\n"
        )
        try:
            ex = cli.exec_code(
                session_name,
                code=probe_code,
                timeout=min(25.0, timeout),
                wall_timeout=max(25.0, timeout + 10.0),
                tick_cb=tick_cb,
            )
        except ColabError as exc:
            return False, {}, None, sanitize_diagnostic(exc, limit=200)
        if ex.aborted:
            return False, {}, None, "probe aborted"
        if ex.timed_out:
            return False, {}, None, f"colab probe on '{session_name}' timed out"
        if ex.returncode != 0:
            return False, {}, None, sanitize_diagnostic(ex.stderr or ex.stdout, limit=200) or f"exit {ex.returncode}"
        parsed: Optional[dict[str, Any]] = None
        for ln in reversed(ex.stdout.splitlines()):
            s = ln.strip()
            if s.startswith("WF_PARK_PROBE="):
                try:
                    parsed = json.loads(s[len("WF_PARK_PROBE="):])
                except ValueError:
                    parsed = None
                break
        if not isinstance(parsed, dict):
            return False, {}, None, f"incomplete colab probe output from '{session_name}'"
        raw_paths = parsed.get("paths") if isinstance(parsed.get("paths"), dict) else {}
        raw_procs = parsed.get("procs") if isinstance(parsed.get("procs"), dict) else {}
        raw_logs = parsed.get("logs") if isinstance(parsed.get("logs"), dict) else {}
        for p in paths_needed:
            path_map[p] = bool(raw_paths.get(p))
        for k, v in raw_procs.items():
            if isinstance(v, list) and len(v) >= 2:
                proc_map[str(k)] = (bool(v[0]), str(v[1]) if v[1] is not None else None)
        for lp, txt in raw_logs.items():
            if isinstance(txt, str):
                logs_map[str(lp)] = sanitize_log_tail(txt, extra_secrets=cli._extra_secrets())

    # 3. Classify each condition (3-state: done / pending / failed).
    states = {}
    for it in items:
        key = str(it["_key"])
        old = prev.get(key) if isinstance(prev.get(key), dict) else {}
        p_want = it.get("path_exists")
        pg_want = it.get("process_gone")
        grace_min = float(it.get("grace_after_path_min") if it.get("grace_after_path_min") is not None else 30.0)
        rec_out: dict[str, Any] = {
            "kind": "colab",
            "session": session_name,
            "miss_count": 0,
            "done": False,
            "failed": False,
        }
        if p_want:
            rec_out["path_exists"] = p_want
        if pg_want:
            rec_out["process_gone"] = pg_want
        if it.get("log"):
            rec_out["log"] = it["log"]

        has_p = bool(p_want)
        has_pg = bool(pg_want)
        p_ok = bool(path_map.get(str(p_want))) if has_p else False
        if has_pg:
            running, seen_st = proc_map.get(key, (False, None))
            ever_seen = bool(old.get("proc_ever_seen")) or running
            rec_out["proc_ever_seen"] = ever_seen
            if seen_st is not None:
                rec_out["proc_starttime"] = seen_st
            elif old.get("proc_starttime") is not None:
                rec_out["proc_starttime"] = old["proc_starttime"]
            pg_gone = not running
        else:
            pg_gone = False
            ever_seen = False

        if has_p and not has_pg:
            rec_out["state"] = "exists" if p_ok else "missing"
            rec_out["done"] = p_ok
        elif has_pg and not has_p:
            if pg_gone:
                settle = int(old.get("gone_polls") or 0) + 1
                rec_out["gone_polls"] = settle
                if ever_seen:
                    rec_out["state"] = "process_gone"
                    rec_out["done"] = True
                elif settle >= 2:
                    rec_out["state"] = "process_gone"
                    rec_out["done"] = True
                else:
                    rec_out["state"] = "process_missing_1"
            else:
                rec_out["gone_polls"] = 0
                rec_out["state"] = "running"
        else:
            # Both `path_exists` AND `process_gone` specified:
            if p_ok and pg_gone:
                rec_out["state"] = "done"
                rec_out["done"] = True
                rec_out["gone_polls"] = 0
            elif not p_ok and not pg_gone:
                rec_out["state"] = "running"
                rec_out["gone_polls"] = 0
            elif p_ok and not pg_gone:
                first_seen = old.get("path_first_seen_at")
                if not isinstance(first_seen, (int, float)):
                    first_seen = round(now, 2)
                rec_out["path_first_seen_at"] = first_seen
                rec_out["gone_polls"] = 0
                if grace_min >= 0.0 and ((now - float(first_seen)) / 60.0) >= grace_min:
                    rec_out["state"] = "path_exists_proc_hung"
                    rec_out["done"] = True
                else:
                    rec_out["state"] = "path_exists_proc_running"
            else:
                # (path=False, proc_gone=True): settle check (2 consecutive polls) -> wake as FAILED!
                settle = int(old.get("gone_polls") or 0) + 1
                rec_out["gone_polls"] = settle
                if settle >= 2:
                    rec_out["state"] = "exited_without_path" if ever_seen else "process_never_seen"
                    rec_out["failed"] = True
                else:
                    rec_out["state"] = "exiting_settle"
        states[key] = rec_out

    meta = {
        "session": session_name,
        "alive": True,
        "accelerator": matched.accelerator,
        "endpoint": matched.endpoint,
        "cu_spent": round(float(rec_info.get("cu_spent") or 0.0), 4) if isinstance(rec_info, dict) else None,
        "logs": logs_map,
    }
    return True, states, meta, None


def fetch_colab_wake_snapshots(
    config: WorkfusionConfig,
    wait_for: list[dict[str, Any]],
    *,
    client: Optional[ColabClient] = None,
    timeout: float = 20.0,
) -> dict[str, dict[str, Any]]:
    """Collect runtime state + sanitized log tails for all `colab` items on park wake (best-effort)."""
    by_sess: dict[str, list[str]] = {}
    for item in wait_for:
        c = item.get("colab") if isinstance(item, dict) else None
        if not isinstance(c, dict) or not c.get("session"):
            continue
        sess = str(c["session"])
        logs = by_sess.setdefault(sess, [])
        lp = c.get("log")
        if isinstance(lp, str) and lp and lp not in logs:
            logs.append(lp)
    if not by_sess:
        return {}

    cli = client or ColabClient(config, policy=policy_from_config(config))
    out: dict[str, dict[str, Any]] = {}
    live_map: dict[str, LiveSession] = {}
    with contextlib.suppress(ColabError):
        for s in cli.list_sessions(timeout=min(15.0, timeout)):
            if not s.is_unmapped:
                live_map[s.name] = s

    for sess, log_paths in by_sess.items():
        rec = runtime_record_info(config.state_dir, sess)
        ls = live_map.get(sess)
        snap: dict[str, Any] = {
            "session": sess,
            "alive": ls is not None,
            "accelerator": (ls.accelerator if ls else (rec.get("accelerator") if rec else None)),
            "state": (rec.get("state") if rec else ("active" if ls else "unknown")),
            "stop_reason": (rec.get("stop_reason") if rec else None),
            "cu_spent": (round(float(rec.get("cu_spent") or 0.0), 4) if rec else None),
            "logs": {},
        }
        if ls is not None and log_paths:
            code = (
                "import json, os\n"
                f"paths = json.loads({json.dumps(log_paths)!r})\n"
                "res = {}\n"
                "for lp in paths:\n"
                "    try:\n"
                "        if os.path.isfile(lp):\n"
                "            sz = os.path.getsize(lp)\n"
                "            with open(lp, 'rb') as fh:\n"
                "                if sz > 16384:\n"
                "                    fh.seek(sz - 16384)\n"
                "                raw = fh.read(16384).decode('utf-8', 'replace')\n"
                "            res[lp] = '\\n'.join(raw.splitlines()[-40:])[-4096:]\n"
                "        else:\n"
                "            res[lp] = '(log file not found)'\n"
                "    except OSError as e:\n"
                "        res[lp] = f'(unreadable: {e})'\n"
                "print('WF_LOGS=' + json.dumps(res))\n"
            )
            with contextlib.suppress(ColabError):
                ex = cli.exec_code(sess, code=code, timeout=min(15.0, timeout), wall_timeout=timeout + 5.0)
                if ex.returncode == 0:
                    for ln in reversed(ex.stdout.splitlines()):
                        if ln.strip().startswith("WF_LOGS="):
                            try:
                                loaded = json.loads(ln.strip()[len("WF_LOGS="):])
                                if isinstance(loaded, dict):
                                    snap["logs"] = {
                                        str(k): sanitize_log_tail(str(v), extra_secrets=cli._extra_secrets())
                                        for k, v in loaded.items()
                                    }
                            except ValueError:
                                pass
                            break
        out[sess] = snap
    return out


# ---------------------------------------------------------------------------- high-level agent CLI helpers

def exec_on_runtime(
    config: WorkfusionConfig,
    ctx: CallerContext,
    session_name: str,
    *,
    code: Optional[str] = None,
    file: Optional[str | Path] = None,
    timeout: float = 60.0,
    wall_timeout: Optional[float] = None,
    env: Optional[list[str]] = None,
    client_factory: Optional[Callable[[WorkfusionConfig, ColabPolicy], ColabClient]] = None,
) -> ExecResult:
    cfg = dataclasses.replace(config, state_dir=ctx.state_dir) if ctx.state_dir != config.state_dir else config
    _verify_session_access(cfg, ctx, session_name, allow_coordinator_any_wf=(not ctx.is_worker))
    spec = read_json(ctx.job_dir / "spec.json", default=None) if ctx.job_dir else None
    policy = load_effective_policy(cfg, ctx, spec)
    if _worker_should_relay(ctx, cfg, policy, client_factory=client_factory):
        from .colab_relay import submit_relay_exec

        assert ctx.job_dir is not None
        return submit_relay_exec(
            ctx.job_dir,
            session_name,
            code=code,
            file=file,
            timeout=timeout,
            wall_timeout=wall_timeout,
            env=env,
        )
    client = client_factory(cfg, policy) if client_factory else ColabClient(cfg, policy=policy)
    from .colab_relay import runtime_op_serialize_lock

    lock_cm = (
        runtime_op_serialize_lock(cfg.state_dir, session_name, timeout=min(60.0, max(10.0, float(wall_timeout or 60.0))))
        if not ctx.is_worker
        else contextlib.nullcontext(True)
    )
    with lock_cm as got_lock:
        if not got_lock:
            raise ColabError(f"Runtime '{session_name}' busy or stopping; could not acquire execution lock.")
        with _runtime_op_lease(cfg, session_name, "exec"):
            return client.exec_code(
                session_name, code=code, file=file, timeout=timeout, wall_timeout=wall_timeout, env=env
            )


def upload_to_runtime(
    config: WorkfusionConfig,
    ctx: CallerContext,
    session_name: str,
    local_path: str | Path,
    remote_path: str,
    *,
    timeout: float = 300.0,
    client_factory: Optional[Callable[[WorkfusionConfig, ColabPolicy], ColabClient]] = None,
) -> dict[str, Any]:
    cfg = dataclasses.replace(config, state_dir=ctx.state_dir) if ctx.state_dir != config.state_dir else config
    _verify_session_access(cfg, ctx, session_name, allow_coordinator_any_wf=(not ctx.is_worker))
    spec = read_json(ctx.job_dir / "spec.json", default=None) if ctx.job_dir else None
    policy = load_effective_policy(cfg, ctx, spec)
    client = client_factory(cfg, policy) if client_factory else ColabClient(cfg, policy=policy)
    with _runtime_op_lease(cfg, session_name, "upload"):
        ok, msg = client.upload(session_name, local_path, remote_path, timeout=timeout)
    return {"ok": ok, "session": session_name, "local": str(Path(local_path).resolve()), "remote": remote_path, "message": msg}


def download_from_runtime(
    config: WorkfusionConfig,
    ctx: CallerContext,
    session_name: str,
    remote_path: str,
    local_path: str | Path,
    *,
    max_mb: float = DEFAULT_DOWNLOAD_MAX_MB,
    timeout: float = 300.0,
    client_factory: Optional[Callable[[WorkfusionConfig, ColabPolicy], ColabClient]] = None,
) -> dict[str, Any]:
    cfg = dataclasses.replace(config, state_dir=ctx.state_dir) if ctx.state_dir != config.state_dir else config
    _verify_session_access(cfg, ctx, session_name, allow_coordinator_any_wf=(not ctx.is_worker))
    lp = Path(local_path).expanduser().resolve()
    spec = read_json(ctx.job_dir / "spec.json", default=None) if ctx.job_dir else None
    if ctx.is_worker and ctx.job_dir is not None:
        # In worker mode, keep local downloads confined to the job directory (avoid spraying server-derived files).
        jd_norm = os.path.normcase(os.path.normpath(str(ctx.job_dir.resolve())))
        lp_norm = os.path.normcase(os.path.normpath(str(lp)))
        if lp_norm != jd_norm and not lp_norm.startswith(jd_norm.rstrip("\\/") + os.sep):
            raise ColabPolicyError(
                f"Worker colab download destination '{lp}' must be inside job_dir '{ctx.job_dir}' "
                "(use `ztc-wf colab pull` to stream outputs directly to the SSH server with zero PC disk)."
            )
    policy = load_effective_policy(cfg, ctx, spec)
    client = client_factory(cfg, policy) if client_factory else ColabClient(cfg, policy=policy)
    max_bytes = int(max(0.0, float(max_mb)) * 1_048_576)
    with _runtime_op_lease(cfg, session_name, "download"):
        # Pre-check remote size via Contents API when available to avoid unbounded PC writes.
        if max_bytes > 0:
            http = client.http_for_session(session_name, refresh=False, timeout=15.0)
            if http is not None:
                with contextlib.suppress(ColabError):
                    meta = http.get_meta(remote_path, timeout=15.0)
                    if isinstance(meta, dict) and isinstance(meta.get("size"), int) and meta["size"] > max_bytes:
                        raise ColabPolicyError(
                            f"Remote file '{remote_path}' is {meta['size'] / 1_048_576:.2f} MiB "
                            f"(exceeds --max-mb {max_mb:g}); use `ztc-wf colab pull` to stream to the server."
                        )
        ok, msg = client.download(session_name, remote_path, lp, timeout=timeout)
    return {"ok": ok, "session": session_name, "remote": remote_path, "local": str(lp), "message": msg}


def list_runtimes_view(
    config: WorkfusionConfig,
    ctx: CallerContext,
    *,
    include_live: bool = True,
    include_stopped: bool = False,
    client_factory: Optional[Callable[[WorkfusionConfig, ColabPolicy], ColabClient]] = None,
) -> dict[str, Any]:
    cfg = dataclasses.replace(config, state_dir=ctx.state_dir) if ctx.state_dir != config.state_dir else config
    spec = read_json(ctx.job_dir / "spec.json", default=None) if ctx.job_dir else None
    policy = load_effective_policy(cfg, ctx, spec)
    reg = _load_registry_unlocked(cfg.colab_runtimes_file)
    now = time.time()
    live_rows: list[dict[str, Any]] = []
    live_err: Optional[str] = None
    if include_live:
        try:
            client = client_factory(cfg, policy) if client_factory else ColabClient(cfg, policy=policy)
            for s in client.list_sessions(timeout=30.0):
                live_rows.append({
                    "name": s.name,
                    "endpoint": s.endpoint,
                    "accelerator": s.accelerator,
                    "shape": s.shape,
                    "variant": s.variant,
                    "managed": s.is_wf,
                })
        except ColabError as exc:
            live_err = sanitize_diagnostic(exc, limit=200)
    tracked: list[dict[str, Any]] = []
    for rec in reg["runtimes"].values():
        if not isinstance(rec, dict):
            continue
        if ctx.job_id and rec.get("job_id") != ctx.job_id:
            continue
        if not include_stopped and rec.get("state") in ("stopped", "failed"):
            continue
        tracked.append({
            "name": rec.get("name"),
            "job_id": rec.get("job_id"),
            "accelerator": rec.get("accelerator"),
            "shape": rec.get("shape") or ("High-RAM" if rec.get("high_mem") else "Standard"),
            "high_mem": bool(rec.get("high_mem")),
            "endpoint": rec.get("endpoint"),
            "state": rec.get("state"),
            "rate_cu_h": rec.get("rate_cu_h"),
            "cu_spent": round(float(rec.get("cu_spent") or 0.0), 4),
            "idle_min": _runtime_idle_minutes(rec, now) if rec.get("state") == "active" else None,
            "created_at": utc_iso_now(rec["created_at"]) if isinstance(rec.get("created_at"), (int, float)) else None,
            "stop_reason": rec.get("stop_reason"),
        })
    tracked.sort(key=lambda r: str(r.get("name") or ""))
    out: dict[str, Any] = {
        "tracked": tracked,
        "live": live_rows,
        "daily_spent_cu": effective_daily_spent_unlocked(reg, now),
        "daily_budget_cu": policy.daily_cu,
        "max_runtimes": policy.max_runtimes,
        "allowed": list(policy.allowed),
    }
    if ctx.job_id:
        out["job_id"] = ctx.job_id
        out["job_cu_spent"] = job_cu_spent(cfg.state_dir, ctx.job_id, now_epoch=now)
        if ctx.job_id in reg["job_budgets"]:
            out["job_budget_cu"] = reg["job_budgets"][ctx.job_id]
    if live_err:
        out["live_error"] = live_err
    return out


def usage_view(
    config: WorkfusionConfig,
    ctx: CallerContext,
    *,
    client_factory: Optional[Callable[[WorkfusionConfig, ColabPolicy], ColabClient]] = None,
) -> dict[str, Any]:
    cfg = dataclasses.replace(config, state_dir=ctx.state_dir) if ctx.state_dir != config.state_dir else config
    spec = read_json(ctx.job_dir / "spec.json", default=None) if ctx.job_dir else None
    policy = load_effective_policy(cfg, ctx, spec)
    client = client_factory(cfg, policy) if client_factory else ColabClient(cfg, policy=policy)
    info = client.usage(timeout=30.0)
    now = time.time()
    reg = _load_registry_unlocked(cfg.colab_runtimes_file)
    daily_spent = effective_daily_spent_unlocked(
        reg, now, current_balance=info.balance_cu, current_burn_rate=info.burn_rate_cu_h
    )
    _, sim_ev = _compute_balance_transition(
        reg, info.balance_cu, now, burn_rate_cu_h=info.burn_rate_cu_h, mutate=False
    )
    bal_warns = today_balance_warnings_unlocked(reg, now)
    if isinstance(sim_ev, dict) and sim_ev.get("kind") in ("forfeiture", "ambiguous_clock_skew"):
        note = str(sim_ev.get("note") or "").strip()
        if note and note not in bal_warns:
            bal_warns.append(note)
    out: dict[str, Any] = {
        "ok": True,
        "balance_cu": round(info.balance_cu, 2),
        "burn_rate_cu_h": round(info.burn_rate_cu_h, 2),
        "active_assignments": info.active_assignments,
        "daily_spent_cu": daily_spent,
        "daily_budget_cu": policy.daily_cu,
        "daily_remaining_cu": round(max(0.0, policy.daily_cu - daily_spent), 4),
        "max_runtimes": policy.max_runtimes,
        "allowed": list(policy.allowed),
    }
    warnings: list[str] = []
    if ctx.job_id:
        jspent = job_cu_spent(cfg.state_dir, ctx.job_id, now_epoch=now)
        jbud = _job_budget_from_sources(reg, ctx.job_id, spec or {})
        out["job_id"] = ctx.job_id
        out["job_cu_spent"] = jspent
        out["job_budget_cu"] = jbud
        out["job_remaining_cu"] = round(max(0.0, jbud - jspent), 4)
        warnings = _check_budget_warnings(jspent, jbud, daily_spent, policy.daily_cu)
    else:
        warnings = _check_budget_warnings(0.0, 0.0, daily_spent, policy.daily_cu)
    if warnings:
        out["budget_warnings"] = warnings
    if bal_warns:
        out["balance_warnings"] = bal_warns
    return out


def format_colab_status_table(record: dict[str, Any]) -> str:
    probed = record.get("probed_at") or "?"
    if not record.get("ok") and record.get("balance_cu") is None:
        return f"Colab status @ {probed}  (ERROR: {record.get('error') or 'probe failed'})\n"
    bal = record.get("balance_cu")
    rate = record.get("burn_rate_cu_h")
    daily = record.get("daily_spent_cu")
    active = record.get("active") if isinstance(record.get("active"), list) else []
    tag = "ok" if record.get("ok") else f"WARN: {record.get('error')}"
    lines = [
        f"Colab status @ {probed}  ({tag})  balance={bal} CU  burn={rate}/hr  daily_spent={daily} CU  active={len(active)}"
    ]
    if active:
        lines.append(f"{'NAME':<18}  {'ACCEL':<6}  {'SHAPE':<9}  {'JOB_ID':<24}  {'IDLE_MIN':>8}  SINCE")
        for r in active:
            if not isinstance(r, dict):
                continue
            idle_s = f"{r['idle_min']:.1f}" if isinstance(r.get("idle_min"), (int, float)) else "-"
            lines.append(
                f"{str(r.get('name') or '?'):<18}  {str(r.get('accelerator') or '?'):<6}  "
                f"{str(r.get('shape') or 'Standard'):<9}  "
                f"{str(r.get('job_id') or '(manual)'):<24}  {idle_s:>8}  {str(r.get('since') or '-')}"
            )
    if isinstance(record.get("warnings"), list):
        for w in record["warnings"]:
            lines.append(f"  WARN: {w}")
    return "\n".join(lines) + "\n"
