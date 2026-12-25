"""Process-tree control (Job objects, identity-checked kills), liveness checks, bounded JSON payloads."""

from __future__ import annotations

import json
import os
import signal
import struct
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
    _k32.GetProcessTimes.restype = wintypes.BOOL
    _k32.QueryFullProcessImageNameW.argtypes = (wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR,
                                                ctypes.POINTER(wintypes.DWORD))
    _k32.QueryFullProcessImageNameW.restype = wintypes.BOOL
    _k32.CreateJobObjectW.restype = wintypes.HANDLE
    _k32.CreateJobObjectW.argtypes = (wintypes.LPVOID, wintypes.LPCWSTR)
    _k32.SetInformationJobObject.argtypes = (wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD)
    _k32.SetInformationJobObject.restype = wintypes.BOOL
    _k32.QueryInformationJobObject.argtypes = (
        wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD),
    )
    _k32.QueryInformationJobObject.restype = wintypes.BOOL
    _k32.AssignProcessToJobObject.argtypes = (wintypes.HANDLE, wintypes.HANDLE)
    _k32.AssignProcessToJobObject.restype = wintypes.BOOL
    _k32.IsProcessInJob.argtypes = (wintypes.HANDLE, wintypes.HANDLE, ctypes.POINTER(wintypes.BOOL))
    _k32.IsProcessInJob.restype = wintypes.BOOL
    _k32.TerminateJobObject.argtypes = (wintypes.HANDLE, wintypes.UINT)
    _k32.TerminateJobObject.restype = wintypes.BOOL

    class _IO_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("ReadOperationCount", ctypes.c_uint64),
            ("WriteOperationCount", ctypes.c_uint64),
            ("OtherOperationCount", ctypes.c_uint64),
            ("ReadTransferCount", ctypes.c_uint64),
            ("WriteTransferCount", ctypes.c_uint64),
            ("OtherTransferCount", ctypes.c_uint64),
        ]

    class _JOB_BASIC_ACCOUNTING(ctypes.Structure):
        _fields_ = [
            ("TotalUserTime", ctypes.c_int64),
            ("TotalKernelTime", ctypes.c_int64),
            ("ThisPeriodTotalUserTime", ctypes.c_int64),
            ("ThisPeriodTotalKernelTime", ctypes.c_int64),
            ("TotalPageFaultCount", wintypes.DWORD),
            ("TotalProcesses", wintypes.DWORD),
            ("ActiveProcesses", wintypes.DWORD),
            ("TotalTerminatedProcesses", wintypes.DWORD),
        ]

    _k32.GetProcessIoCounters.argtypes = (wintypes.HANDLE, ctypes.POINTER(_IO_COUNTERS))
    _k32.GetProcessIoCounters.restype = wintypes.BOOL

    _QUERY_LIMITED = 0x1000
    _SET_QUOTA_TERMINATE = 0x0100 | 0x0001
    _STILL_ACTIVE = 259
    _JOB_BASIC_ACCOUNTING_INFO = 1
    _JOB_BASIC_PROCESS_ID_LIST = 3
    _ERROR_ACCESS_DENIED = 5
    _ERROR_MORE_DATA = 234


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
    if pid is None or isinstance(pid, bool):
        return False
    try:
        p = int(pid)
    except (TypeError, ValueError, OverflowError):
        return False
    if p <= 0:
        return False
    if os.name == "nt":
        if p > 0xFFFFFFFF:
            return False
        ctypes.set_last_error(0)
        h = _k32.OpenProcess(_QUERY_LIMITED, False, p)
        if not h:
            return ctypes.get_last_error() == _ERROR_ACCESS_DENIED
        try:
            code = wintypes.DWORD()
            return bool(_k32.GetExitCodeProcess(h, ctypes.byref(code))) and code.value == _STILL_ACTIVE
        finally:
            _k32.CloseHandle(h)
    try:  # pragma: no cover
        os.kill(p, 0)
        return True
    except PermissionError:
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


def _process_stats_checked(
    pid: Optional[int], *, job_handle: Any = None
) -> tuple[Optional[dict[str, Any]], bool]:
    """Return `(stats_or_none, access_denied)`. When `job_handle` is provided, verifies membership via
    `IsProcessInJob` to guard against PID reuse between listing PIDs and opening the handle."""
    if not pid or os.name != "nt":
        return None, False
    ctypes.set_last_error(0)
    h = _k32.OpenProcess(_QUERY_LIMITED, False, int(pid))
    if not h:
        return None, ctypes.get_last_error() == _ERROR_ACCESS_DENIED
    try:
        if job_handle is not None:
            in_job = wintypes.BOOL(0)
            if not _k32.IsProcessInJob(h, job_handle, ctypes.byref(in_job)) or not in_job.value:
                return None, False
        ft = [wintypes.FILETIME() for _ in range(4)]
        ctypes.set_last_error(0)
        if not _k32.GetProcessTimes(h, *(ctypes.byref(f) for f in ft)):
            return None, ctypes.get_last_error() == _ERROR_ACCESS_DENIED
        created = (ft[0].dwHighDateTime << 32) | ft[0].dwLowDateTime
        kernel = (ft[2].dwHighDateTime << 32) | ft[2].dwLowDateTime
        user = (ft[3].dwHighDateTime << 32) | ft[3].dwLowDateTime
        buf = ctypes.create_unicode_buffer(4096)
        size = wintypes.DWORD(4096)
        name = Path(buf.value).name.lower() if _k32.QueryFullProcessImageNameW(h, 0, buf, ctypes.byref(size)) else ""
        io_bytes: Optional[int] = None
        ioc = _IO_COUNTERS()
        if _k32.GetProcessIoCounters(h, ctypes.byref(ioc)):
            io_bytes = int(ioc.ReadTransferCount + ioc.WriteTransferCount + ioc.OtherTransferCount)
        return {
            "pid": int(pid),
            "name": name,
            "created": int(created),
            "cpu_seconds": round((kernel + user) / 1e7, 4),
            "io_bytes": io_bytes,
        }, False
    except Exception:  # noqa: BLE001
        return None, False
    finally:
        _k32.CloseHandle(h)


def process_stats(pid: Optional[int]) -> Optional[dict[str, Any]]:
    """Return {pid, name, created, cpu_seconds, io_bytes} for a live Windows process, or None on
    non-Windows / access errors / exited processes. Uses PROCESS_QUERY_LIMITED_INFORMATION."""
    info, _ = _process_stats_checked(pid)
    return info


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

    def _process_ids_locked(self) -> Optional[list[int]]:
        if self._h is None:
            return None
        ptr_size = ctypes.sizeof(ctypes.c_size_t)
        ptr_fmt = "<Q" if ptr_size == 8 else "<I"
        cap = 64
        for _ in range(4):
            buf = ctypes.create_string_buffer(8 + cap * ptr_size)
            ret_len = wintypes.DWORD(0)
            ctypes.set_last_error(0)
            ok = _k32.QueryInformationJobObject(
                self._h, _JOB_BASIC_PROCESS_ID_LIST, buf,
                len(buf), ctypes.byref(ret_len),
            )
            num_assigned, num_in_list = struct.unpack_from("<II", buf, 0)
            if ok:
                count = min(int(num_in_list), cap)
                pids = [
                    int(struct.unpack_from(ptr_fmt, buf, 8 + i * ptr_size)[0])
                    for i in range(count)
                ]
                return [p for p in pids if p]
            err = ctypes.get_last_error()
            if err == _ERROR_MORE_DATA and cap < 4096:
                needed = max(cap * 2, int(num_assigned) + 16)
                cap = min(needed, 4096)
                continue
            return None
        return None

    def process_ids(self) -> Optional[list[int]]:
        """PIDs currently assigned to this Job object (JobObjectBasicProcessIdList), or None if unavailable."""
        if os.name != "nt":
            return None
        with self._lock:
            return self._process_ids_locked()

    def total_cpu_seconds(self) -> Optional[float]:
        """Cumulative user+kernel CPU seconds for ALL active and terminated processes in this Job object
        (JobObjectBasicAccountingInformation), or None if unavailable."""
        if os.name != "nt":
            return None
        with self._lock:
            if self._h is None:
                return None
            acct = _JOB_BASIC_ACCOUNTING()
            ret_len = wintypes.DWORD(0)
            if not _k32.QueryInformationJobObject(
                self._h, _JOB_BASIC_ACCOUNTING_INFO, ctypes.byref(acct),
                ctypes.sizeof(acct), ctypes.byref(ret_len),
            ):
                return None
            return round((int(acct.TotalUserTime) + int(acct.TotalKernelTime)) / 1e7, 4)

    def sample_processes(self) -> Optional[list[dict[str, Any]]]:
        """Query stats for every live process in this job (verified via `IsProcessInJob`).
        Returns None when job inspection fails, is empty, or hits ACCESS_DENIED on a live member."""
        if os.name != "nt":
            return None
        with self._lock:
            pids = self._process_ids_locked()
            if not pids:
                return None
            out: list[dict[str, Any]] = []
            for pid in pids:
                info, denied = _process_stats_checked(pid, job_handle=self._h)
                if denied:
                    return None
                if info is not None:
                    out.append(info)
            return out if out else None

    def terminate(self) -> None:
        with self._lock:
            if self._h is not None:
                _k32.TerminateJobObject(self._h, 1)

    def close(self) -> None:
        with self._lock:
            h, self._h = self._h, None
            if h is not None:
                _k32.CloseHandle(h)  # KILL_ON_JOB_CLOSE: leftover pwsh/ssh children die here


def sample_job_processes(job: KillOnCloseJob) -> Optional[list[dict[str, Any]]]:
    """Query stats for every live process in `job`. Returns None when job inspection is unavailable."""
    return job.sample_processes()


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
_DROP_FIRST = ("tool_history", "attempts", "usage", "resumed_conversation_id", "tool_errors", "last_agent_text",
               "stderr_tail", "recent_trace")


_DROP_VER_VERBOSE = ("flag_details", "numbers_on_source", "changes_md5")
_TRUNCATED_HINT = "Use wf_read_artifact(job_id, target='full_result') to inspect complete untruncated output."


def _with_trunc_hint(obj: dict[str, Any], max_bytes: int) -> dict[str, Any]:
    with_hint = {**obj, "truncated_hint": _TRUNCATED_HINT}
    return with_hint if utf8_size(with_hint) <= max_bytes else obj


def truncate_json_payload(payload: dict[str, Any], max_bytes: int,
                          protected: Iterable[str] = ("job_id", "status", "attempt", "verification",
                                                      "full_result_file", "job_dir")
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
            return _with_trunc_hint(candidate, max_bytes)
    if isinstance(rest.get("report"), dict) and "details" in rest["report"]:
        # Full engineering narrative stays intact in full_result.json (read via wf_read_artifact).
        rep_no_details = {k: v for k, v in rest["report"].items() if k != "details"}
        rest = {**rest, "report": rep_no_details}
        candidate = {**keep, **rest, "truncated": True}
        if utf8_size(candidate) <= max_bytes:
            return _with_trunc_hint(candidate, max_bytes)
    if isinstance(keep.get("verification"), dict) and any(k in keep["verification"] for k in _DROP_VER_VERBOSE):
        # Full detail lists stay in full_result.json; drop them before shrinking report content.
        keep = dict(keep)
        keep["verification"] = {k: v for k, v in keep["verification"].items() if k not in _DROP_VER_VERBOSE}
        candidate = {**keep, **rest, "truncated": True}
        if utf8_size(candidate) <= max_bytes:
            return _with_trunc_hint(candidate, max_bytes)
    for max_str, max_list in _SHRINK_STEPS:
        shrunk = {**keep, **_shrink(rest, max_str, max_list), "truncated": True}
        if utf8_size(shrunk) <= max_bytes:
            return _with_trunc_hint(shrunk, max_bytes)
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
            return _with_trunc_hint(fallback, max_bytes)
    for optional in ("summary_preview", "server_job_ids", "resolution", "job_dir"):
        fallback.pop(optional, None)
        if utf8_size(fallback) <= max_bytes:
            return _with_trunc_hint(fallback, max_bytes)
    ver = fallback.get("verification")
    if isinstance(ver, dict):
        counts = {k: ver[k] for k in ("flags_blocking", "flags_info") if k in ver}
        if any(k in ver for k in _DROP_VER_VERBOSE):
            compact_ver = {k: v for k, v in ver.items() if k not in _DROP_VER_VERBOSE}
            fallback["verification"] = compact_ver
            if utf8_size(fallback) <= max_bytes:
                return _with_trunc_hint(fallback, max_bytes)
        flags = [str(f) for f in (ver.get("flags") or [])]
        fallback["verification"] = {"ok": ver.get("ok"), "flags": [_cut(f, 150) for f in flags], **counts}
        if utf8_size(fallback) <= max_bytes:
            return _with_trunc_hint(fallback, max_bytes)
        # last resort: keep only the verdict and the number of flags
        fallback["verification"] = {"ok": ver.get("ok"), "flag_count": len(flags), **counts}
        if utf8_size(fallback) <= max_bytes:
            return _with_trunc_hint(fallback, max_bytes)
    return {k: _cut(str(v), 200) if isinstance(v, str) else v for k, v in fallback.items()}
