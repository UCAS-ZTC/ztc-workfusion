"""Detect the Claude Code conversation (session id + title) that submitted a workfusion job.

Reads Claude Code's local runtime files under `claude_config_dir()`:
  - `<config_dir>/sessions/<pid>.json` (live ancestor process -> current sessionId)
  - `<config_dir>/projects/*/<session_id>.jsonl` (transcript -> custom-title / ai-title / first user prompt)

All helpers are strictly read-only, privacy-preserving (only titles/session ids are returned),
memory-bounded for 100+ MB transcripts, and non-fatal on missing or malformed files.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

DEFAULT_MAX_DEPTH: int = 12
TAIL_SCAN_WINDOWS: tuple[int, ...] = (4 * 1024 * 1024, 32 * 1024 * 1024)
MAX_SCAN_BYTES: int = 300 * 1024 * 1024
USER_TITLE_MAX_CHARS: int = 40

_CHUNK_BYTES: int = 256 * 1024
_MAX_LINE_BYTES: int = 4 * 1024 * 1024
_BACKFILL_MAX_LINE_BYTES: int = 2 * 1024 * 1024
_CACHE_MAX_PATHS: int = 512

_BAD_SESSION_ID_CHARS = frozenset("/\\*?[]\x00")
_CODEX_IMAGE_NAMES = frozenset({"codex", "codex.exe"})
_QUEUED_RE = re.compile(rb"\bQUEUED\b")
_TS_RE = re.compile(rb'"timestamp"\s*:\s*"([^"]{10,64})"')

# path_str -> (size_bytes, mtime_ns, title_or_none)
_TITLE_CACHE: dict[str, tuple[int, int, Optional[str]]] = {}
_TITLE_CACHE_LOCK = threading.Lock()


if os.name == "nt":
    import ctypes
    from ctypes import wintypes

    _TH32CS_SNAPPROCESS = 0x00000002
    _INVALID_HANDLE_VALUE = wintypes.HANDLE(-1).value

    class _PROCESSENTRY32W(ctypes.Structure):
        _fields_ = [
            ("dwSize", wintypes.DWORD),
            ("cntUsage", wintypes.DWORD),
            ("th32ProcessID", wintypes.DWORD),
            ("th32DefaultHeapID", ctypes.c_size_t),
            ("th32ModuleID", wintypes.DWORD),
            ("cntThreads", wintypes.DWORD),
            ("th32ParentProcessID", wintypes.DWORD),
            ("pcPriClassBase", wintypes.LONG),
            ("dwFlags", wintypes.DWORD),
            ("szExeFile", wintypes.WCHAR * 260),
        ]

    _k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _k32.CreateToolhelp32Snapshot.argtypes = (wintypes.DWORD, wintypes.DWORD)
    _k32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    _k32.Process32FirstW.argtypes = (wintypes.HANDLE, ctypes.POINTER(_PROCESSENTRY32W))
    _k32.Process32FirstW.restype = wintypes.BOOL
    _k32.Process32NextW.argtypes = (wintypes.HANDLE, ctypes.POINTER(_PROCESSENTRY32W))
    _k32.Process32NextW.restype = wintypes.BOOL
    _k32.CloseHandle.argtypes = (wintypes.HANDLE,)
    _k32.CloseHandle.restype = wintypes.BOOL


def claude_config_dir() -> Path:
    """Return the Claude Code config directory (`ZTC_WF_CLAUDE_CONFIG_DIR`, else `CLAUDE_CONFIG_DIR`, else `~/.claude`)."""
    for var in ("ZTC_WF_CLAUDE_CONFIG_DIR", "CLAUDE_CONFIG_DIR"):
        raw = os.environ.get(var, "").strip()
        if raw:
            return Path(raw).expanduser()
    return Path.home() / ".claude"


def _windows_process_snapshot() -> dict[int, tuple[int, str]]:
    """Snapshot `{pid: (parent_pid, exe_name)}` via Toolhelp32 on Windows. Empty dict on error."""
    if os.name != "nt":  # pragma: no cover
        return {}
    snap = _k32.CreateToolhelp32Snapshot(_TH32CS_SNAPPROCESS, 0)
    if snap in (None, 0, _INVALID_HANDLE_VALUE):
        return {}
    out: dict[int, tuple[int, str]] = {}
    try:
        entry = _PROCESSENTRY32W()
        entry.dwSize = ctypes.sizeof(_PROCESSENTRY32W)
        if not _k32.Process32FirstW(snap, ctypes.byref(entry)):
            return out
        while True:
            pid = int(entry.th32ProcessID)
            ppid = int(entry.th32ParentProcessID)
            exe = str(entry.szExeFile or "").strip()
            if pid > 0:
                out[pid] = (ppid, exe)
            if not _k32.Process32NextW(snap, ctypes.byref(entry)):
                break
    finally:
        _k32.CloseHandle(snap)
    return out


def _windows_ppid_map() -> dict[int, int]:
    """Snapshot `{pid: parent_pid}` via Toolhelp32 on Windows. Returns empty dict on error."""
    return {pid: ppid for pid, (ppid, _) in _windows_process_snapshot().items() if ppid > 0}


def _posix_process_name(pid: int) -> Optional[str]:  # pragma: no cover - exercised on POSIX
    """Read process executable/comm name from `/proc/<pid>/comm` or `ps -o comm= -p <pid>`."""
    try:
        comm = Path(f"/proc/{pid}/comm").read_text(encoding="utf-8", errors="replace").strip()
        if comm:
            return comm
    except OSError:
        pass
    try:
        stat_text = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
        lparen = stat_text.find("(")
        rparen = stat_text.rfind(")")
        if lparen != -1 and rparen > lparen:
            name = stat_text[lparen + 1:rparen].strip()
            if name:
                return name
    except OSError:
        pass
    try:
        res = subprocess.run(
            ["ps", "-o", "comm=", "-p", str(pid)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5.0,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return None


def _posix_parent_pid(pid: int) -> Optional[int]:  # pragma: no cover - exercised on POSIX
    """Read parent PID from `/proc/<pid>/stat`, falling back to `ps -o ppid= -p <pid>`."""
    try:
        stat_text = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
        rparen = stat_text.rfind(")")
        if rparen != -1:
            fields = stat_text[rparen + 1:].split()
            if len(fields) >= 2:
                ppid = int(fields[1])
                return ppid if ppid > 0 else None
    except (OSError, ValueError):
        pass
    try:
        res = subprocess.run(
            ["ps", "-o", "ppid=", "-p", str(pid)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5.0,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            ppid = int(res.stdout.strip())
            return ppid if ppid > 0 else None
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    return None


def get_parent_pid(pid: int) -> Optional[int]:
    """Return the parent PID of `pid`, or None if unavailable."""
    try:
        p = int(pid)
        if p <= 0:
            return None
        if os.name == "nt":
            return _windows_ppid_map().get(p)
        return _posix_parent_pid(p)
    except Exception:  # noqa: BLE001
        return None


def _read_session_file(path: Path) -> Optional[dict[str, Any]]:
    """Read `<config_dir>/sessions/<pid>.json` fresh with tiny retries for concurrent writes."""
    for attempt in range(3):
        try:
            raw = path.read_text(encoding="utf-8-sig")
            data = json.loads(raw)
            return data if isinstance(data, dict) else None
        except FileNotFoundError:
            return None
        except (PermissionError, json.JSONDecodeError, UnicodeDecodeError):
            if attempt < 2:
                time.sleep(0.02)
        except OSError:
            return None
    return None


def find_claude_session(
    start_pid: Optional[int] = None,
    *,
    config_dir: Optional[Path] = None,
    get_ppid: Optional[Callable[[int], Optional[int]]] = None,
    max_depth: int = DEFAULT_MAX_DEPTH,
) -> Optional[dict[str, Any]]:
    """Walk up the parent-process chain (max `max_depth` levels) looking for `<config_dir>/sessions/<pid>.json`.

    Reads the session file fresh on every call (a live Claude PID's `sessionId` changes after `/clear`).
    Never raises; returns `{"session_id", "pid", "cwd", "entrypoint", "name"}` or None.
    """
    try:
        cfg_dir = Path(config_dir) if config_dir is not None else claude_config_dir()
        sessions_dir = cfg_dir / "sessions"
        if not sessions_dir.is_dir():
            return None
        cur: Optional[int] = os.getpid() if start_pid is None else int(start_pid)
        if cur is None or cur <= 0:
            return None
        depth_cap = max(0, int(max_depth))
        ppid_fn: Optional[Callable[[int], Optional[int]]] = get_ppid
        visited: set[int] = set()
        for step in range(depth_cap + 1):
            if cur is None or cur <= 0 or cur in visited:
                break
            visited.add(cur)
            sess_path = sessions_dir / f"{cur}.json"
            if sess_path.is_file():
                data = _read_session_file(sess_path)
                if data is not None:
                    sid = data.get("sessionId")
                    if isinstance(sid, str) and sid.strip():
                        raw_pid = data.get("pid")
                        pid_val = (
                            raw_pid
                            if isinstance(raw_pid, int) and not isinstance(raw_pid, bool)
                            else cur
                        )
                        return {
                            "session_id": sid.strip(),
                            "pid": pid_val,
                            "cwd": data.get("cwd"),
                            "entrypoint": data.get("entrypoint"),
                            "name": data.get("name"),
                        }
            if step >= depth_cap:
                break
            if ppid_fn is None:
                if os.name == "nt":
                    ppid_fn = _windows_ppid_map().get
                else:  # pragma: no cover
                    ppid_fn = _posix_parent_pid
            nxt = ppid_fn(cur)
            if nxt is None or isinstance(nxt, bool):
                break
            cur = int(nxt)
        if start_pid is None and get_ppid is None:
            return _session_from_env(sessions_dir)
        return None
    except Exception:  # noqa: BLE001
        return None


def _session_from_env(sessions_dir: Path) -> Optional[dict[str, Any]]:
    """Fallback when the parent chain is broken (e.g. a shell utility that re-spawns itself, so a
    process's recorded parent has already exited): Claude Code passes `CLAUDE_PID` and
    `CLAUDE_CODE_SESSION_ID` to the processes it starts. The pid's session file is preferred (it is
    current after `/clear`); the session id variable is the value at spawn time."""
    raw_pid = os.environ.get("CLAUDE_PID", "").strip()
    if raw_pid.isdigit():
        data = _read_session_file(sessions_dir / f"{int(raw_pid)}.json")
        sid = data.get("sessionId") if isinstance(data, dict) else None
        if isinstance(sid, str) and sid.strip():
            return {"session_id": sid.strip(), "pid": int(raw_pid), "cwd": data.get("cwd"),
                    "entrypoint": data.get("entrypoint"), "name": data.get("name")}
    env_sid = os.environ.get("CLAUDE_CODE_SESSION_ID", "").strip()
    if env_sid and _is_safe_session_id(env_sid):
        return {"session_id": env_sid, "pid": int(raw_pid) if raw_pid.isdigit() else None,
                "cwd": None, "entrypoint": None, "name": None}
    return None


def _is_safe_session_id(session_id: str) -> bool:
    if not session_id or session_id in (".", "..") or ".." in session_id:
        return False
    return not any(ch in _BAD_SESSION_ID_CHARS for ch in session_id)


def _iter_transcript_files(cfg_dir: Path) -> Iterable[Path]:
    """Yield `<cfg_dir>/projects/*/*.jsonl` regular files without glob-escaping issues."""
    projects_dir = cfg_dir / "projects"
    try:
        if not projects_dir.is_dir():
            return
        proj_entries = sorted(projects_dir.iterdir(), key=lambda p: p.name)
    except OSError:
        return
    for proj in proj_entries:
        try:
            if not proj.is_dir():
                continue
            children = sorted(proj.iterdir(), key=lambda p: p.name)
        except OSError:
            continue
        for child in children:
            try:
                if child.name.endswith(".jsonl") and child.is_file():
                    yield child
            except OSError:
                continue


def _find_transcript_path(session_id: str, cfg_dir: Path) -> Optional[Path]:
    """Locate `<cfg_dir>/projects/*/<session_id>.jsonl` (most recently modified if duplicated)."""
    projects_dir = cfg_dir / "projects"
    if not projects_dir.is_dir():
        return None
    filename = f"{session_id}.jsonl"
    best: Optional[tuple[int, str, Path]] = None
    try:
        subdirs = list(projects_dir.iterdir())
    except OSError:
        return None
    for proj in subdirs:
        try:
            if not proj.is_dir():
                continue
            cand = proj / filename
            if not cand.is_file():
                continue
            mtime_ns = cand.stat().st_mtime_ns
            key = (mtime_ns, str(cand), cand)
            if best is None or key[:2] > best[:2]:
                best = key
        except OSError:
            continue
    return best[2] if best is not None else None


def _loads_line(line: bytes) -> Any:
    if line.startswith(b"\xef\xbb\xbf"):
        line = line[3:]
    try:
        return json.loads(line)
    except UnicodeDecodeError:
        try:
            return json.loads(line.decode("utf-8", errors="replace"))
        except ValueError:
            return None
    except ValueError:
        return None


def _extract_user_text(obj: dict[str, Any]) -> Optional[str]:
    if obj.get("isMeta") is True:
        return None
    msg = obj.get("message")
    if isinstance(msg, dict):
        content = msg.get("content")
    elif msg is None:
        content = obj.get("content")
    else:
        return None
    if isinstance(content, str):
        cleaned = " ".join(content.split())
        return cleaned[:USER_TITLE_MAX_CHARS] if cleaned else None
    if isinstance(content, list):
        parts: list[str] = []
        total_len = 0
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                txt = block.get("text")
                if isinstance(txt, str) and txt.strip():
                    parts.append(txt)
                    total_len += len(txt)
                    if total_len >= USER_TITLE_MAX_CHARS * 5:
                        break
        if parts:
            cleaned = " ".join(" ".join(parts).split())
            return cleaned[:USER_TITLE_MAX_CHARS] if cleaned else None
    return None


def _scan_range_for_title(
    fh: Any,
    start: int,
    end: int,
    *,
    budget_left: int,
    chunk_size: int = _CHUNK_BYTES,
    max_line_bytes: int = _MAX_LINE_BYTES,
) -> tuple[Optional[str], Optional[str], Optional[str], int, int]:
    """Stream complete lines in `[start, end)` up to `budget_left` bytes.

    Returns `(last_custom, last_ai, first_user, effective_start, bytes_consumed)`.
    When `start > 0`, seeks to `start - 1` and discards bytes through the first newline so a line
    beginning exactly at `start` is kept while any straddling line is left for the preceding window.
    """
    if start >= end or budget_left <= 0:
        return None, None, None, end, 0

    consumed = 0
    last_custom: Optional[str] = None
    last_ai: Optional[str] = None
    first_user: Optional[str] = None

    def _handle(line: bytes) -> None:
        nonlocal last_custom, last_ai, first_user
        if not line:
            return
        has_custom = b"custom-title" in line
        has_ai = b"ai-title" in line
        need_user = first_user is None and b'"user"' in line
        if not (has_custom or has_ai or need_user):
            return
        obj = _loads_line(line)
        if not isinstance(obj, dict):
            return
        rtype = obj.get("type")
        if rtype == "custom-title":
            val = obj.get("customTitle")
            if isinstance(val, str) and val.strip():
                last_custom = val.strip()
        elif rtype == "ai-title":
            val = obj.get("aiTitle")
            if isinstance(val, str) and val.strip():
                last_ai = val.strip()
        elif rtype == "user" and first_user is None:
            txt = _extract_user_text(obj)
            if txt:
                first_user = txt

    pending_tail = b""
    if start > 0:
        pos = start - 1
        fh.seek(pos)
        effective_start: Optional[int] = None
        while pos < end and consumed < budget_left:
            want = min(chunk_size, end - pos, budget_left - consumed)
            chunk = fh.read(want)
            if not chunk:
                break
            consumed += len(chunk)
            nl = chunk.find(b"\n")
            if nl != -1:
                effective_start = pos + nl + 1
                pending_tail = chunk[nl + 1:]
                pos += len(chunk)
                break
            pos += len(chunk)
        if effective_start is None:
            return None, None, None, end, consumed
    else:
        pos = 0
        fh.seek(0)
        effective_start = 0

    buf = b""
    dropping = False

    def _feed(data: bytes) -> None:
        nonlocal buf, dropping
        if not data:
            return
        parts = data.split(b"\n")
        if len(parts) == 1:
            if not dropping:
                if len(buf) + len(parts[0]) > max_line_bytes:
                    buf = b""
                    dropping = True
                else:
                    buf += parts[0]
            return
        if dropping:
            dropping = False
            buf = b""
        else:
            if len(buf) + len(parts[0]) <= max_line_bytes:
                _handle(buf + parts[0])
            buf = b""
        for mid in parts[1:-1]:
            if len(mid) <= max_line_bytes:
                _handle(mid)
        tail = parts[-1]
        if len(tail) > max_line_bytes:
            buf = b""
            dropping = True
        else:
            buf = tail

    if pending_tail:
        _feed(pending_tail)

    hit_eof = False
    while pos < end and consumed < budget_left:
        want = min(chunk_size, end - pos, budget_left - consumed)
        chunk = fh.read(want)
        if not chunk:
            hit_eof = True
            break
        consumed += len(chunk)
        pos += len(chunk)
        _feed(chunk)

    if (pos >= end or hit_eof) and buf and not dropping:
        _handle(buf)

    return last_custom, last_ai, first_user, effective_start, consumed


def _scan_transcript_title(
    fh: Any,
    file_size: int,
    *,
    tail_windows: tuple[int, ...] = TAIL_SCAN_WINDOWS,
    max_bytes: int = MAX_SCAN_BYTES,
    chunk_size: int = _CHUNK_BYTES,
    max_line_bytes: int = _MAX_LINE_BYTES,
) -> Optional[str]:
    """Scan tail windows first (e.g. 4 MB, then 32 MB) for title rows before streaming from byte 0.

    Returns the last `custom-title` in the matching window if any, else the last `ai-title`, else the
    first 40 characters of the earliest `user` message text, else None. Total bytes read are capped at
    `max_bytes`.
    """
    if file_size <= 0 or max_bytes <= 0:
        return None
    budget = max_bytes
    scanned_from = file_size
    earliest_user: Optional[str] = None

    for win in tail_windows:
        if scanned_from <= 0 or budget <= 0:
            break
        if win <= 0:
            continue
        win_start = max(0, file_size - win)
        if win_start >= scanned_from:
            continue
        lc, la, fu, eff_start, used = _scan_range_for_title(
            fh,
            win_start,
            scanned_from,
            budget_left=budget,
            chunk_size=chunk_size,
            max_line_bytes=max_line_bytes,
        )
        budget -= used
        if fu is not None:
            earliest_user = fu
        if lc is not None:
            return lc
        if la is not None:
            return la
        scanned_from = eff_start

    if scanned_from > 0 and budget > 0:
        lc, la, fu, _, _ = _scan_range_for_title(
            fh,
            0,
            scanned_from,
            budget_left=budget,
            chunk_size=chunk_size,
            max_line_bytes=max_line_bytes,
        )
        if fu is not None:
            earliest_user = fu
        if lc is not None:
            return lc
        if la is not None:
            return la

    return earliest_user


def clear_title_cache() -> None:
    """Clear the in-process transcript title cache (mainly for tests)."""
    with _TITLE_CACHE_LOCK:
        _TITLE_CACHE.clear()


def session_title(
    session_id: Optional[str],
    *,
    config_dir: Optional[Path] = None,
    tail_windows: tuple[int, ...] = TAIL_SCAN_WINDOWS,
    max_bytes: int = MAX_SCAN_BYTES,
) -> Optional[str]:
    """Return the title for `session_id` from `<config_dir>/projects/*/<session_id>.jsonl`, or None.

    Precedence: last `custom-title` -> last `ai-title` -> first 40 chars of first `user` message text.
    Scans the tail first (4 MB, then 32 MB by default) before falling back to a full streaming scan,
    caps total work at `max_bytes` (300 MB by default), and caches results by `(path, size, mtime)`.
    Never raises.
    """
    try:
        if not isinstance(session_id, str):
            return None
        sid = session_id.strip()
        if not _is_safe_session_id(sid):
            return None
        cfg_dir = Path(config_dir) if config_dir is not None else claude_config_dir()
        path = _find_transcript_path(sid, cfg_dir)
        if path is None:
            return None
        path_key = str(path)
        use_cache = tail_windows == TAIL_SCAN_WINDOWS and max_bytes == MAX_SCAN_BYTES
        try:
            st = path.stat()
        except OSError:
            return None
        if use_cache:
            with _TITLE_CACHE_LOCK:
                cached = _TITLE_CACHE.get(path_key)
                if cached is not None and cached[0] == st.st_size and cached[1] == st.st_mtime_ns:
                    return cached[2]
        with open(path, "rb") as fh:
            st_open = os.fstat(fh.fileno())
            title = _scan_transcript_title(
                fh,
                st_open.st_size,
                tail_windows=tail_windows,
                max_bytes=max_bytes,
            )
            st_after = os.fstat(fh.fileno())
        if use_cache and st_after.st_size == st_open.st_size and st_after.st_mtime_ns == st_open.st_mtime_ns:
            with _TITLE_CACHE_LOCK:
                if path_key not in _TITLE_CACHE and len(_TITLE_CACHE) >= _CACHE_MAX_PATHS:
                    oldest_key = next(iter(_TITLE_CACHE))
                    del _TITLE_CACHE[oldest_key]
                _TITLE_CACHE[path_key] = (st_open.st_size, st_open.st_mtime_ns, title)
        return title
    except Exception:  # noqa: BLE001
        return None


def _parse_ts_value(val: Any) -> Optional[float]:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, (int, float)):
        fval = float(val)
        return fval / 1000.0 if fval > 1e12 else fval
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return None
        try:
            dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.timestamp()
        except ValueError:
            return None
    return None


def _parse_line_timestamp(line: bytes) -> Optional[float]:
    obj = _loads_line(line)
    if isinstance(obj, dict):
        ts = _parse_ts_value(obj.get("timestamp"))
        if ts is not None:
            return ts
        snap = obj.get("snapshot")
        if isinstance(snap, dict):
            ts = _parse_ts_value(snap.get("timestamp"))
            if ts is not None:
                return ts
    m = _TS_RE.search(line)
    if m:
        return _parse_ts_value(m.group(1).decode("ascii", errors="ignore"))
    return None


def _iter_line_job_hits(
    fh: Any,
    job_re: re.Pattern[bytes],
    *,
    fast_prefix: Optional[bytes] = b"wf_",
    chunk_size: int = _CHUNK_BYTES,
    max_line_bytes: int = _BACKFILL_MAX_LINE_BYTES,
) -> Iterable[tuple[int, set[str], bool, Optional[float]]]:
    """Stream `fh` line by line (bounded memory even on multi-MB single lines) yielding hits:
    `(line_no, matched_job_ids, has_queued_word, timestamp_epoch_or_none)`."""
    line_no = 0
    buf = b""
    long_mode = False
    long_overlap = b""
    long_trimmed_left = False
    long_hits: set[str] = set()
    long_queued = False
    long_ts: Optional[float] = None
    overlap_len = 96

    def _scan_normal(line: bytes, idx: int) -> Optional[tuple[int, set[str], bool, Optional[float]]]:
        if fast_prefix is not None and fast_prefix not in line:
            return None
        hits = {m.group(0).decode("ascii") for m in job_re.finditer(line)}
        if not hits:
            return None
        return (idx, hits, bool(_QUEUED_RE.search(line)), _parse_line_timestamp(line))

    def _scan_long_piece(piece: bytes, *, is_final: bool) -> None:
        nonlocal long_overlap, long_trimmed_left, long_queued, long_ts
        window = long_overlap + piece
        wlen = len(window)
        if fast_prefix is None or fast_prefix in window:
            for m in job_re.finditer(window):
                if long_trimmed_left and m.start() == 0:
                    continue
                if not is_final and m.end() == wlen:
                    continue
                long_hits.add(m.group(0).decode("ascii"))
        if not long_queued and b"QUEUED" in window:
            for m in _QUEUED_RE.finditer(window):
                if long_trimmed_left and m.start() == 0:
                    continue
                if not is_final and m.end() == wlen:
                    continue
                long_queued = True
                break
        if long_ts is None and b"timestamp" in window:
            mt = _TS_RE.search(window)
            if mt:
                long_ts = _parse_ts_value(mt.group(1).decode("ascii", errors="ignore"))
        if is_final:
            long_overlap = b""
            long_trimmed_left = False
        elif wlen > overlap_len:
            long_overlap = window[-overlap_len:]
            long_trimmed_left = True
        else:
            long_overlap = window

    def _finish_long(idx: int) -> Optional[tuple[int, set[str], bool, Optional[float]]]:
        nonlocal long_mode, long_overlap, long_trimmed_left, long_hits, long_queued, long_ts
        res = (idx, long_hits, long_queued, long_ts) if long_hits else None
        long_mode = False
        long_overlap = b""
        long_trimmed_left = False
        long_hits = set()
        long_queued = False
        long_ts = None
        return res

    while True:
        chunk = fh.read(chunk_size)
        if not chunk:
            break
        parts = chunk.split(b"\n")
        if len(parts) == 1:
            part = parts[0]
            if long_mode:
                _scan_long_piece(part, is_final=False)
            elif len(buf) + len(part) > max_line_bytes:
                long_mode = True
                _scan_long_piece(buf, is_final=False)
                buf = b""
                _scan_long_piece(part, is_final=False)
            else:
                buf += part
            continue

        # Finish line 0 (continuation of previous `buf` / `long_mode`)
        line_no += 1
        first = parts[0]
        if long_mode:
            _scan_long_piece(first, is_final=True)
            hit = _finish_long(line_no)
            if hit is not None:
                yield hit
        elif len(buf) + len(first) > max_line_bytes:
            long_mode = True
            _scan_long_piece(buf, is_final=False)
            buf = b""
            _scan_long_piece(first, is_final=True)
            hit = _finish_long(line_no)
            if hit is not None:
                yield hit
        else:
            hit = _scan_normal(buf + first, line_no)
            buf = b""
            if hit is not None:
                yield hit

        # Complete middle lines within this chunk
        for mid in parts[1:-1]:
            line_no += 1
            hit = _scan_normal(mid, line_no)
            if hit is not None:
                yield hit

        # Start trailing fragment
        tail = parts[-1]
        if len(tail) > max_line_bytes:
            long_mode = True
            _scan_long_piece(tail, is_final=False)
            buf = b""
        else:
            buf = tail

    if long_mode:
        _scan_long_piece(b"", is_final=True)
        line_no += 1
        hit = _finish_long(line_no)
        if hit is not None:
            yield hit
    elif buf:
        line_no += 1
        hit = _scan_normal(buf, line_no)
        if hit is not None:
            yield hit


def find_job_origins_in_transcripts(
    job_ids: Iterable[str],
    *,
    config_dir: Optional[Path] = None,
) -> dict[str, str]:
    """Map each matched `job_id` to its originating `session_id` by streaming `<config_dir>/projects/*/*.jsonl`.

    Selection rule per job:
      1. The transcript where `job_id` first appears in the same JSONL line as the word `QUEUED`
         (earliest line timestamp; falls back to file mtime when a line has no timestamp).
      2. Otherwise, the transcript with the earliest timestamp of any line mentioning `job_id`.
    """
    targets = sorted({str(j).strip() for j in job_ids if isinstance(j, str) and str(j).strip()})
    if not targets:
        return {}
    cfg_dir = Path(config_dir) if config_dir is not None else claude_config_dir()
    alts = b"|".join(re.escape(j.encode("ascii", errors="ignore")) for j in targets if j.isascii())
    if not alts:
        return {}
    job_re = re.compile(rb"(?<![A-Za-z0-9_])(?:" + alts + rb")(?![A-Za-z0-9_])")

    # jid -> (has_no_ts, timestamp_or_mtime, line_no, session_id)
    queued_best: dict[str, tuple[int, float, int, str]] = {}
    mention_best: dict[str, tuple[int, float, int, str]] = {}

    fast_prefix: Optional[bytes] = b"wf_" if all(t.startswith("wf_") for t in targets) else None

    for path in _iter_transcript_files(cfg_dir):
        sid = path.stem
        if not _is_safe_session_id(sid):
            continue
        try:
            file_mtime = path.stat().st_mtime
            with open(path, "rb") as fh:
                for line_no, hits, is_queued, ts in _iter_line_job_hits(fh, job_re, fast_prefix=fast_prefix):
                    rank = (0 if ts is not None else 1, ts if ts is not None else file_mtime, line_no, sid)
                    for jid in hits:
                        prev_m = mention_best.get(jid)
                        if prev_m is None or rank < prev_m:
                            mention_best[jid] = rank
                        if is_queued:
                            prev_q = queued_best.get(jid)
                            if prev_q is None or rank < prev_q:
                                queued_best[jid] = rank
        except OSError:
            continue

    result: dict[str, str] = {}
    for jid in targets:
        winner = queued_best.get(jid) or mention_best.get(jid)
        if winner is not None:
            result[jid] = winner[3]
    return result


# ------------------------------------------------------------------------------ Dual-host (Codex / Claude) origin


def _positive_int_or_none(value: Any) -> Optional[int]:
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return int(value)
    return None


def _is_codex_image_name(name: Optional[str]) -> bool:
    if not isinstance(name, str):
        return False
    cleaned = name.strip()
    if not cleaned:
        return False
    base = cleaned.replace("\\", "/").rsplit("/", 1)[-1].lower()
    return base in _CODEX_IMAGE_NAMES


def _codex_thread_id_from_env() -> Optional[str]:
    raw = os.environ.get("CODEX_THREAD_ID", "").strip()
    if raw and _is_safe_session_id(raw):
        return raw
    return None


def _normalize_host_client(host_client: Optional[str]) -> str:
    raw = str(host_client or "auto").strip().lower()
    if raw == "gpt":
        return "codex"
    if raw in ("claude", "codex", "auto"):
        return raw
    return "auto"


def find_codex_host_pid(
    start_pid: Optional[int] = None,
    *,
    get_ppid: Optional[Callable[[int], Optional[int]]] = None,
    get_image_name: Optional[Callable[[int], Optional[str]]] = None,
    max_depth: int = DEFAULT_MAX_DEPTH,
) -> Optional[int]:
    """Walk up the parent-process chain (max `max_depth` levels) looking for `codex.exe` / `codex`.

    Reuses a single Windows Toolhelp32 snapshot when default probes are used; safe fallback on POSIX.
    Never raises; returns matching ancestor PID or None.
    """
    try:
        cur: Optional[int] = os.getpid() if start_pid is None else _positive_int_or_none(start_pid)
        if cur is None or cur <= 0:
            return None
        depth_cap = max(0, int(max_depth))
        ppid_fn = get_ppid
        img_fn = get_image_name
        if ppid_fn is None or img_fn is None:
            if os.name == "nt":
                snap = _windows_process_snapshot()
                if ppid_fn is None:
                    ppid_fn = lambda p, _s=snap: (_s[p][0] if p in _s and _s[p][0] > 0 else None)
                if img_fn is None:
                    img_fn = lambda p, _s=snap: (_s[p][1] if p in _s else None)
            else:  # pragma: no cover
                if ppid_fn is None:
                    ppid_fn = _posix_parent_pid
                if img_fn is None:
                    img_fn = _posix_process_name
        visited: set[int] = set()
        for step in range(depth_cap + 1):
            if cur is None or cur <= 0 or cur in visited:
                break
            visited.add(cur)
            if _is_codex_image_name(img_fn(cur)):
                return cur
            if step >= depth_cap:
                break
            nxt = ppid_fn(cur)
            if nxt is None or isinstance(nxt, bool):
                break
            cur = int(nxt)
        return None
    except Exception:  # noqa: BLE001
        return None


def find_codex_session(
    start_pid: Optional[int] = None,
    *,
    codex_pid: Optional[int] = None,
    server_pid: Optional[int] = None,
    get_ppid: Optional[Callable[[int], Optional[int]]] = None,
    get_image_name: Optional[Callable[[int], Optional[str]]] = None,
    max_depth: int = DEFAULT_MAX_DEPTH,
) -> Optional[dict[str, Any]]:
    """Detect Codex host origin without ever reading `auth.json` or any secret file.

    Checks `CODEX_THREAD_ID` (sanitized via `_is_safe_session_id`) if present; otherwise looks up
    `codex_pid` via `find_codex_host_pid(start_pid)`. Returns a Codex origin dict when either
    `CODEX_THREAD_ID`, `codex_pid`, or an explicit `server_pid` is present, else None.
    Never raises.
    """
    try:
        env_tid = _codex_thread_id_from_env()
        explicit_server_pid = _positive_int_or_none(server_pid)
        resolved_codex_pid = _positive_int_or_none(codex_pid)
        if resolved_codex_pid is None and env_tid is None:
            resolved_codex_pid = find_codex_host_pid(
                start_pid=start_pid,
                get_ppid=get_ppid,
                get_image_name=get_image_name,
                max_depth=max_depth,
            )
        if env_tid is None and resolved_codex_pid is None and explicit_server_pid is None:
            return None
        eff_server_pid = explicit_server_pid if explicit_server_pid is not None else os.getpid()
        sid = env_tid if env_tid is not None else f"codex-srv-{eff_server_pid}"
        title = f"Codex (pid {resolved_codex_pid})" if resolved_codex_pid is not None else "Codex"
        return {
            "host": "codex",
            "session_id": sid,
            "pid": resolved_codex_pid,
            "server_pid": eff_server_pid,
            "thread_id": env_tid,
            "cwd": None,
            "title": title,
        }
    except Exception:  # noqa: BLE001
        return None


def find_host_origin(
    *,
    host_client: str = "auto",
    start_pid: Optional[int] = None,
    server_pid: Optional[int] = None,
    config_dir: Optional[Path] = None,
    get_ppid: Optional[Callable[[int], Optional[int]]] = None,
    get_image_name: Optional[Callable[[int], Optional[str]]] = None,
    max_depth: int = DEFAULT_MAX_DEPTH,
) -> Optional[dict[str, Any]]:
    """Detect the calling host origin (Claude Code or Codex) safely and read-only.

    - `host_client="codex"`: returns `find_codex_session(start_pid=start_pid, server_pid=server_pid or os.getpid())`
      (guaranteed non-None with a stable `codex-srv-<pid>` session_id when `CODEX_THREAD_ID` is absent).
    - `host_client="claude"`: returns `{"host": "claude", **info, "title": ...}` or None.
    - `host_client="auto"`: checks Claude first; if none, checks `CODEX_THREAD_ID` / `find_codex_host_pid()`;
      returns Codex origin dict if detected, else None.
    Never raises.
    """
    try:
        mode = _normalize_host_client(host_client)
        if mode == "codex":
            eff_server_pid = _positive_int_or_none(server_pid) or os.getpid()
            return find_codex_session(
                start_pid=start_pid,
                server_pid=eff_server_pid,
                get_ppid=get_ppid,
                get_image_name=get_image_name,
                max_depth=max_depth,
            )

        claude_info = find_claude_session(
            start_pid=start_pid,
            config_dir=config_dir,
            get_ppid=get_ppid,
            max_depth=max_depth,
        )
        if isinstance(claude_info, dict):
            sid = claude_info.get("session_id")
            if isinstance(sid, str) and sid.strip():
                try:
                    title = session_title(sid.strip(), config_dir=config_dir)
                except Exception:  # noqa: BLE001
                    title = None
                return {"host": "claude", **claude_info, "title": title}

        if mode == "claude":
            return None

        env_tid = _codex_thread_id_from_env()
        codex_pid = (
            None
            if env_tid is not None
            else find_codex_host_pid(
                start_pid=start_pid,
                get_ppid=get_ppid,
                get_image_name=get_image_name,
                max_depth=max_depth,
            )
        )
        if env_tid is None and codex_pid is None:
            return None
        eff_server_pid = _positive_int_or_none(server_pid) or os.getpid()
        return find_codex_session(
            start_pid=start_pid,
            codex_pid=codex_pid,
            server_pid=eff_server_pid,
        )
    except Exception:  # noqa: BLE001
        return None
