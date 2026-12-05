"""Process-tree control (Job objects, identity-checked kills), liveness checks, bounded JSON payloads."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import threading
from pathlib import Path
from typing import Any, Iterable, Optional

if os.name == "nt":
    import ctypes
    from ctypes import wintypes

    _k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _k32.OpenProcess.restype = wintypes.HANDLE
    _k32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    _k32.CloseHandle.argtypes = (wintypes.HANDLE,)
    _k32.GetExitCodeProcess.argtypes = (wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD))
    _k32.GetProcessTimes.argtypes = (wintypes.HANDLE,) + (ctypes.POINTER(wintypes.FILETIME),) * 4
    _k32.QueryFullProcessImageNameW.argtypes = (wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR,
                                                ctypes.POINTER(wintypes.DWORD))
    _k32.CreateJobObjectW.restype = wintypes.HANDLE
    _k32.CreateJobObjectW.argtypes = (wintypes.LPVOID, wintypes.LPCWSTR)
    _k32.SetInformationJobObject.argtypes = (wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD)
    _k32.AssignProcessToJobObject.argtypes = (wintypes.HANDLE, wintypes.HANDLE)
    _k32.TerminateJobObject.argtypes = (wintypes.HANDLE, wintypes.UINT)

    _QUERY_LIMITED = 0x1000
    _SET_QUOTA_TERMINATE = 0x0100 | 0x0001
    _STILL_ACTIVE = 259


CREATE_SUSPENDED = 0x00000004


def resume_process(proc: "subprocess.Popen") -> bool:
    """Resume a Popen started with CREATE_SUSPENDED (NtResumeProcess on its process handle)."""
    if os.name != "nt":
        return True
    handle = getattr(proc, "_handle", None)
    if handle is None:
        return False
    ntdll = ctypes.WinDLL("ntdll")
    ntdll.NtResumeProcess.argtypes = (wintypes.HANDLE,)
    ntdll.NtResumeProcess.restype = ctypes.c_long
    return ntdll.NtResumeProcess(int(handle)) == 0


def kill_process_tree(pid: Optional[int]) -> None:
    """Terminate a process and all its descendants (agy.exe -> pwsh.exe -> ssh.exe). Use only on PIDs you own
    right now (a live Popen); for PIDs read back from disk use kill_if_same()."""
    if not pid:
        return
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(int(pid)), "/T", "/F"], stdin=subprocess.DEVNULL,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), check=False)
        else:  # pragma: no cover
            os.killpg(os.getpgid(int(pid)), signal.SIGKILL)
    except Exception:
        pass


def pid_alive(pid: Optional[int]) -> bool:
    if not pid:
        return False
    if os.name == "nt":
        h = _k32.OpenProcess(_QUERY_LIMITED, False, int(pid))
        if not h:
            return False
        try:
            code = wintypes.DWORD()
            return bool(_k32.GetExitCodeProcess(h, ctypes.byref(code))) and code.value == _STILL_ACTIVE
        finally:
            _k32.CloseHandle(h)
    try:  # pragma: no cover
        os.kill(int(pid), 0)
        return True
    except OSError:
        return False


def process_identity(pid: Optional[int]) -> Optional[list[Any]]:
    """[image file name (lower case), creation time] of a live process; guards against PID reuse."""
    if not pid or os.name != "nt":
        return None
    h = _k32.OpenProcess(_QUERY_LIMITED, False, int(pid))
    if not h:
        return None
    try:
        ft = [wintypes.FILETIME() for _ in range(4)]
        if not _k32.GetProcessTimes(h, *(ctypes.byref(f) for f in ft)):
            return None
        created = (ft[0].dwHighDateTime << 32) | ft[0].dwLowDateTime
        buf = ctypes.create_unicode_buffer(1024)
        size = wintypes.DWORD(1024)
        name = Path(buf.value).name.lower() if _k32.QueryFullProcessImageNameW(h, 0, buf, ctypes.byref(size)) else ""
        return [name, created]
    finally:
        _k32.CloseHandle(h)


def kill_if_same(pid: Optional[int], identity: Optional[list[Any]]) -> bool:
    """Kill pid's tree only if it is still the very process recorded earlier (same image and start time)."""
    if not pid or not identity:
        return False
    current = process_identity(pid)
    if current is None or list(current) != list(identity):
        return False
    kill_process_tree(pid)
    return True


class KillOnCloseJob:
    """Windows Job object with KILL_ON_JOB_CLOSE: every process assigned to it (and every descendant it
    creates afterwards) dies when this handle is closed or the owning process exits. No-op elsewhere."""

    def __init__(self) -> None:
        self._h = None
        self._lock = threading.Lock()
        if os.name != "nt":
            return
        h = _k32.CreateJobObjectW(None, None)
        if not h:
            return

        class _BASIC(ctypes.Structure):
            _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                        ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                        ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                        ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
                        ("SchedulingClass", wintypes.DWORD)]

        class _IO(ctypes.Structure):
            _fields_ = [(n, ctypes.c_uint64) for n in ("r", "w", "o", "rb", "wb", "ob")]

        class _EXT(ctypes.Structure):
            _fields_ = [("Basic", _BASIC), ("Io", _IO), ("ProcessMemoryLimit", ctypes.c_size_t),
                        ("JobMemoryLimit", ctypes.c_size_t), ("PeakProcessMemoryUsed", ctypes.c_size_t),
                        ("PeakJobMemoryUsed", ctypes.c_size_t)]

        info = _EXT()
        info.Basic.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if _k32.SetInformationJobObject(h, 9, ctypes.byref(info), ctypes.sizeof(info)):
            self._h = h
        else:
            _k32.CloseHandle(h)

    @property
    def active(self) -> bool:
        with self._lock:
            return self._h is not None

    def assign(self, pid: int) -> bool:
        with self._lock:
            if self._h is None:
                return False
            ph = _k32.OpenProcess(_SET_QUOTA_TERMINATE, False, int(pid))
            if not ph:
                return False
            try:
                return bool(_k32.AssignProcessToJobObject(self._h, ph))
            finally:
                _k32.CloseHandle(ph)

    def terminate(self) -> None:
        with self._lock:
            if self._h is not None:
                _k32.TerminateJobObject(self._h, 1)

    def close(self) -> None:
        with self._lock:
            h, self._h = self._h, None
            if h is not None:
                _k32.CloseHandle(h)  # KILL_ON_JOB_CLOSE: leftover pwsh/ssh children die here


# ------------------------------------------------------------------------------- bounded payloads

def utf8_size(obj: Any) -> int:
    return len(json.dumps(obj, ensure_ascii=False).encode("utf-8"))


def _cut(text: str, max_bytes: int) -> str:
    raw = text.encode("utf-8")
    if len(raw) <= max_bytes:
        return text
    return raw[:max_bytes].decode("utf-8", errors="ignore") + "…[cut]"


def _shrink(obj: Any, max_bytes: int, max_list: int) -> Any:
    if isinstance(obj, str):
        return _cut(obj, max_bytes)
    if isinstance(obj, list):
        out = [_shrink(x, max_bytes, max_list) for x in obj[:max_list]]
        if len(obj) > max_list:
            out.append(f"…[+{len(obj) - max_list} more in full_result_file]")
        return out
    if isinstance(obj, dict):
        return {k: _shrink(v, max_bytes, max_list) for k, v in obj.items()}
    return obj


_SHRINK_STEPS = ((1200, 12), (800, 10), (500, 8), (320, 6), (200, 4), (120, 3), (70, 2))
_DROP_FIRST = ("tool_history", "usage", "resumed_conversation_id", "tool_errors", "last_agent_text",
               "stderr_tail", "recent_trace")


def truncate_json_payload(payload: dict[str, Any], max_bytes: int,
                          protected: Iterable[str] = ("job_id", "status", "verification", "full_result_file",
                                                      "job_dir")
                          ) -> dict[str, Any]:
    """Return payload if it fits in max_bytes (UTF-8), else a shrunk copy that does. Top-level `protected`
    keys and report.outcome survive every step."""
    if utf8_size(payload) <= max_bytes:
        return payload
    keep = {k: payload[k] for k in protected if k in payload}
    rest = {k: v for k, v in payload.items() if k not in keep}
    for k in _DROP_FIRST:
        rest.pop(k, None)
        candidate = {**keep, **rest, "truncated": True}
        if utf8_size(candidate) <= max_bytes:
            return candidate
    for max_str, max_list in _SHRINK_STEPS:
        shrunk = {**keep, **_shrink(rest, max_str, max_list), "truncated": True}
        if utf8_size(shrunk) <= max_bytes:
            return shrunk
    report = payload.get("report") if isinstance(payload.get("report"), dict) else {}
    jobs = report.get("server_jobs") if isinstance(report.get("server_jobs"), list) else []
    fallback: dict[str, Any] = {**keep, "truncated": True}
    res_info = payload.get("resolution")
    if isinstance(res_info, dict) and "resolution" not in fallback:
        fallback["resolution"] = {
            k: (_cut(v, 120) if isinstance(v, str) else v) for k, v in res_info.items()
        }
    if report.get("outcome"):
        fallback["report_outcome"] = _cut(str(report["outcome"]), 20)
    if payload.get("launch_commands"):
        fallback["launch_commands_count"] = len(payload["launch_commands"])
    if report.get("needs_decision"):
        fallback["needs_decision_count"] = len(report["needs_decision"])
    if jobs:
        fallback["server_job_ids"] = [_cut(str(j.get("id")), 60) for j in jobs if isinstance(j, dict)][:10]
    preview = str(report.get("summary") or payload.get("error") or "")
    for budget in (900, 600, 300, 120, 0):
        fallback["summary_preview"] = _cut(preview, budget) if budget else ""
        if utf8_size(fallback) <= max_bytes:
            return fallback
    for optional in ("summary_preview", "server_job_ids", "resolution", "job_dir"):
        fallback.pop(optional, None)
        if utf8_size(fallback) <= max_bytes:
            return fallback
    ver = fallback.get("verification")
    if isinstance(ver, dict):
        flags = [str(f) for f in (ver.get("flags") or [])]
        fallback["verification"] = {"ok": ver.get("ok"), "flags": [_cut(f, 150) for f in flags]}
        if utf8_size(fallback) <= max_bytes:
            return fallback
        # last resort: keep only the verdict and the number of flags
        fallback["verification"] = {"ok": ver.get("ok"), "flag_count": len(flags)}
        if utf8_size(fallback) <= max_bytes:
            return fallback
    return {k: _cut(str(v), 200) if isinstance(v, str) else v for k, v in fallback.items()}
