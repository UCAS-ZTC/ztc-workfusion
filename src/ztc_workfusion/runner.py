"""Detached per-job runner: `python -m ztc_workfusion.runner <job_dir>`.

Runs independently of the MCP server process, so a job survives MCP restarts (new Claude Code
session, reconnect) and its result stays readable from disk. Steps:
  1. hold <job_dir>/runner.lock for the whole lifetime (liveness signal);
  2. wait for the session lock (same session_key = one turn at a time) and a concurrency slot;
  3. resolve the conversation to resume *now* (so a queued follow-up resumes its predecessor);
  4. run agy, parse stream-json, enforce cancel / tool-call / failure limits, raise zero-token stall
     alerts (no automatic stop at the stall limit), apply supervisor decisions from supervisor.json
     (wait / set_stall / nudge / cancel), and enforce the optional unattended backstop;
  5. verify the final report once, update known-good version / supersede earlier session failures,
     write full_result.json and the terminal status, and update the session map.
"""

from __future__ import annotations

import json
import math
import os
import queue
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any, Iterable, Optional

from . import claude_origin
from .agy_runner import (StreamTracker, build_agy_command, build_clean_worker_env,
                         build_stall_resume_prompt, classify_failure, extract_report,
                         probe_agy_version)
from .config import (AGY_DEFAULT_MCP_TIMEOUT_S, BACKSTOP_CPU_THRESHOLD_S, BACKSTOP_CPU_WINDOW_S,
                     BACKSTOP_MAX_NUDGES, DEFAULT_AGY_MCP_CONFIG, DEFAULT_STALL_SECONDS,
                     DEFAULT_UNATTENDED_SECONDS, MAX_CONCURRENT_CAP, MAX_STALL_MINUTES,
                     MCP_STALL_GRACE_S, effective_unattended_seconds, mcp_timeout_from_servers,
                     read_mcp_servers)
from .diagnostics import ProcessActivityTracker, collect_diagnostics
from .fsutil import FileLock, atomic_write_json, read_json
from .jobstore import (SUCCEEDED_REPORT_OUTCOMES, SUPERVISOR_ACTIONS, JobFiles, JobStore,
                       append_supervisor_decision, is_failed_terminal_job, pending_predecessor,
                       read_status, read_supervisor_decisions, session_queue_entry, session_slug,
                       utc_timestamp, write_resolution, write_status)
from .models import JobStatus, is_terminal_value
from .process_utils import (CREATE_SUSPENDED, KillOnCloseJob, kill_process_tree, process_identity,
                            resume_process, sample_job_processes)
from .session_store import SessionStore
from .verify import load_evidence, script_launches, verify_report

_VERSION_CACHE: dict[tuple[str, ...], Optional[str]] = {}
_VERSION_LOCK = threading.Lock()
# Cap how long agy_cli.log `:streamGenerateContent` lines alone (with zero stdout) can extend progress,
# preventing an infinite HTTP 429/503 retry loop from masking a hang forever (3 * 30 min = 90 min default).
_LOG_ONLY_PROGRESS_MULT: float = 3.0
# Seconds to wait after agy exits if an escaped descendant keeps stdout open.
_ORPHAN_PIPE_GRACE_S: float = 30.0
# Refresh interval for rolling process samples and open/acked stall-alert diagnostics.
_PROC_SAMPLE_S: float = 60.0
_DIAG_REFRESH_S: float = 60.0
_BACKSTOP_LOG_INTERVAL_S: float = 300.0
_TITLE_REFRESH_S: float = 300.0
_SUPERVISOR_LOG_LIMIT: int = 10
# Indirection so tests can monkeypatch process CPU sampling without patching ctypes directly.
_sample_job_processes = sample_job_processes


def _now() -> float:
    return round(time.time(), 2)


def _cached_agy_version(agy_argv: list[str]) -> Optional[str]:
    """Read `<agy> --version` once per runner start (keyed by argv)."""
    key = tuple(agy_argv)
    with _VERSION_LOCK:
        if key in _VERSION_CACHE:
            return _VERSION_CACHE[key]
    ok, ver, _ = probe_agy_version(agy_argv, timeout=15.0)
    result = ver if ok else None
    with _VERSION_LOCK:
        _VERSION_CACHE[key] = result
    return result


def _append_runner_log(files: JobFiles, message: str) -> None:
    try:
        with open(files.runner_log, "a", encoding="utf-8") as fh:
            fh.write(f"{utc_timestamp()} {message}\n")
    except OSError:
        pass


def is_model_call_log_line(line: bytes) -> bool:
    """True for an informational agy glog line recording a `:streamGenerateContent` model call.

    Background polling lines (`fetchAvailableModels`, `loadCodeAssist`, `token refreshed`) and
    warning/error/fatal lines (`W`/`E`/`F`) do not count as progress.
    """
    s = line.lstrip()
    if s.startswith((b"E", b"W", b"F")):
        return False
    return b":streamGenerateContent" in s


class AgyLogTailer:
    """Incrementally tails `agy_cli.log` for new `:streamGenerateContent` model-call lines."""

    _HEAD_LEN = 128
    _CHUNK = 65536
    _MAX_PARTIAL = 16384

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._offset = 0
        self._head = b""
        self._buf = b""
        self.sync_to_end()

    def sync_to_end(self) -> None:
        """Advance past bytes written by earlier attempts; later truncation/overwrite resets to 0."""
        self._buf = b""
        try:
            with open(self.path, "rb") as fh:
                self._head = fh.read(self._HEAD_LEN)
                fh.seek(0, os.SEEK_END)
                self._offset = fh.tell()
        except OSError:
            self._offset = 0
            self._head = b""

    def poll_progress(self) -> bool:
        """Read only newly appended bytes; return True if any completed line is a model call."""
        try:
            with open(self.path, "rb") as fh:
                fh.seek(0, os.SEEK_END)
                size = fh.tell()
                if size < self._offset:
                    self._offset = 0
                    self._head = b""
                    self._buf = b""
                elif self._offset > 0 and self._head:
                    fh.seek(0)
                    if fh.read(len(self._head)) != self._head:
                        self._offset = 0
                        self._head = b""
                        self._buf = b""
                if size == self._offset:
                    return False
                if self._offset == 0:
                    fh.seek(0)
                    self._head = fh.read(self._HEAD_LEN)
                fh.seek(self._offset)
                found = False
                while True:
                    chunk = fh.read(self._CHUNK)
                    if not chunk:
                        break
                    self._offset += len(chunk)
                    data = self._buf + chunk
                    lines = data.split(b"\n")
                    self._buf = lines.pop()
                    for ln in lines:
                        if is_model_call_log_line(ln):
                            found = True
                    if len(self._buf) > self._MAX_PARTIAL:
                        if is_model_call_log_line(self._buf):
                            found = True
                        self._buf = self._buf[-256:]
                if len(self._head) < self._HEAD_LEN and self._offset > len(self._head):
                    fh.seek(0)
                    self._head = fh.read(self._HEAD_LEN)
                return found
        except OSError:
            return False


def stall_deadline(last_progress_mono: float, stall_seconds: float,
                   mcp_deadlines: Iterable[float]) -> float:
    """Monotonic deadline after which silence counts as a stall.

    Active MCP tool calls suppress stall expiry until each call's `started + timeoutSeconds + 120 s`.
    """
    deadline = last_progress_mono + stall_seconds
    for mcp_end in mcp_deadlines:
        if mcp_end > deadline:
            deadline = mcp_end
    return deadline


def result_brief(report: Optional[dict[str, Any]], verification: Optional[dict[str, Any]]) -> Optional[dict[str, Any]]:
    """A few hundred bytes for status.json, so status views (the Claude Code pane) never read full_result.json."""
    if not isinstance(report, dict):
        return None
    flags = list((verification or {}).get("flags") or []) if isinstance(verification, dict) else []
    brief: dict[str, Any] = {
        "outcome": report.get("outcome"),
        "summary": str(report.get("summary") or "")[:240],
        "verification_ok": verification.get("ok") if isinstance(verification, dict) else None,
        "flags": len(flags),
        "first_flag": str(flags[0])[:200] if flags else None,
        "needs_decision": len(report.get("needs_decision") or []),
        "open_issues": len(report.get("open_issues") or []),
        "server_jobs": [str(j.get("id")) for j in (report.get("server_jobs") or []) if isinstance(j, dict)][:6],
    }
    if isinstance(verification, dict):
        if "flags_blocking" in verification:
            brief["flags_blocking"] = int(verification.get("flags_blocking") or 0)
        if "flags_info" in verification:
            brief["flags_info"] = int(verification.get("flags_info") or 0)
    return brief


class StatusWriter:
    """Thread-safe status.json writer (stdout loop + watchdog). Progress writes are throttled and
    best-effort; `commit` writes full_result.json first and the terminal status last (the commit point)."""

    def __init__(self, files: JobFiles, base: dict[str, Any]) -> None:
        self._files = files
        self._data = dict(base)
        self._lock = threading.Lock()
        self._last_write = 0.0

    def update(self, force: bool = False, **fields: Any) -> None:
        with self._lock:
            self._data.update(fields)
            now = time.monotonic()
            if force or now - self._last_write >= 1.0:
                self._data["heartbeat_at"] = _now()
                try:
                    write_status(self._files, self._data)
                    self._last_write = now
                except OSError:
                    if force:
                        raise

    def commit(self, spec: dict[str, Any], tracker: Optional[StreamTracker], report: Optional[dict[str, Any]],
               stderr_text: str = "", verification: Optional[dict[str, Any]] = None, **fields: Any) -> None:
        with self._lock:
            self._data.update(fields)
            self._data.update(finished_at=_now(), waiting_for=None, active_tool=None)
            write_full_result(self._files, spec, self._data, tracker, report, stderr_text, verification)
            write_status(self._files, self._data)

    @property
    def data(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._data)


def _jobs_index_dir_from_rt(rt: dict[str, Any]) -> Path:
    state_dir = Path(rt["state_dir"]) if rt.get("state_dir") else Path(rt["sessions_file"]).parent
    return Path(rt["jobs_index_dir"]) if rt.get("jobs_index_dir") else (state_dir / "jobs")


def _refresh_claude_session_title(
    sw: StatusWriter,
    spec: dict[str, Any],
    jobs_index_dir: Optional[Path] = None,
) -> Optional[dict[str, Any]]:
    """Re-check the submitting Claude Code conversation's title (cached by path/size/mtime).

    Returns an updated `claude_session` dict only when a non-empty title differs from the stored
    one; never raises and never clears an existing title on transient read failures.
    """
    raw_cs = sw.data.get("claude_session")
    if not isinstance(raw_cs, dict) or not raw_cs.get("session_id"):
        raw_cs = spec.get("claude_session")
    if not isinstance(raw_cs, dict):
        return None
    sid = raw_cs.get("session_id")
    if not isinstance(sid, str) or not sid.strip():
        return None
    try:
        new_title = claude_origin.session_title(sid.strip())
    except Exception:  # noqa: BLE001
        return None
    if not new_title or new_title == raw_cs.get("title"):
        return None
    updated = dict(raw_cs)
    updated["title"] = new_title
    if jobs_index_dir is not None and spec.get("job_id"):
        try:
            JobStore(jobs_index_dir).update_claude_session(str(spec["job_id"]), updated)
        except OSError:
            pass
    return updated


def _queue_entry(spec: dict[str, Any]) -> Optional[Path]:
    if not spec.get("session_key"):
        return None
    return session_queue_entry(Path(spec["runtime"]["locks_dir"]), spec["session_key"],
                               int(spec["created_ns"]), spec["job_id"])


def _wait_for_locks(spec: dict[str, Any], files: JobFiles, sw: StatusWriter
                    ) -> tuple[Optional[FileLock], Optional[FileLock], bool]:
    """Wait for our turn in the session (FIFO), then the session lock, then a concurrency slot.

    Returns cancelled=True if a cancel arrived while waiting.
    """
    rt = spec["runtime"]
    locks_dir = Path(rt["locks_dir"])
    session_lock: Optional[FileLock] = None
    jobs_index_dir = _jobs_index_dir_from_rt(rt)
    last_title_refresh = time.monotonic()

    def _maybe_refresh_title() -> None:
        nonlocal last_title_refresh
        now_m = time.monotonic()
        if now_m - last_title_refresh < _TITLE_REFRESH_S:
            return
        last_title_refresh = now_m
        updated_cs = _refresh_claude_session_title(sw, spec, jobs_index_dir)
        if updated_cs is not None:
            try:
                sw.update(force=True, claude_session=updated_cs)
            except OSError:
                pass

    entry = _queue_entry(spec)
    if entry is not None:
        key = spec["session_key"]
        while True:
            if files.cancel.exists():
                return None, None, True
            before = pending_predecessor(entry)
            if before is None:
                break
            _maybe_refresh_title()
            sw.update(waiting_for=f"session '{key}': earlier turn {before} not finished")
            time.sleep(0.5)
        session_lock = FileLock(locks_dir / f"session_{session_slug(key)}.lock")
        while not session_lock.try_acquire():
            if files.cancel.exists():
                return None, None, True
            _maybe_refresh_title()
            sw.update(waiting_for=f"session '{key}' lock")
            time.sleep(0.5)
    cap = max(1, min(int(rt.get("max_concurrent_jobs") or MAX_CONCURRENT_CAP), MAX_CONCURRENT_CAP))
    slots = [FileLock(locks_dir / f"slot_{i}.lock") for i in range(cap)]
    while True:
        for slot in slots:
            if slot.try_acquire():
                return session_lock, slot, False
        if files.cancel.exists():
            if session_lock:
                session_lock.release()
            return None, None, True
        _maybe_refresh_title()
        sw.update(waiting_for=f"a free slot (max {cap} concurrent agy jobs)")
        time.sleep(0.5)


def _spawn_agy(cmd: list[str], cwd: str, stderr_fh: Any) -> subprocess.Popen:
    kwargs: dict[str, Any] = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.PIPE,
        "stderr": stderr_fh,
        "cwd": cwd,
        "env": build_clean_worker_env(),
    }
    if os.name == "nt":  # suspended until it is inside the kill-on-close job (see _run_attempt)
        kwargs["creationflags"] = (subprocess.CREATE_NEW_PROCESS_GROUP | getattr(subprocess, "CREATE_NO_WINDOW", 0)
                                   | CREATE_SUSPENDED)
    else:  # pragma: no cover
        kwargs["start_new_session"] = True
    return subprocess.Popen(cmd, **kwargs)


def run_job(job_dir: Path) -> None:
    files = JobFiles(job_dir)
    spec = read_json(files.spec)
    if not isinstance(spec, dict):
        raise RuntimeError(f"spec.json missing or invalid in {job_dir}")
    rt = spec["runtime"]
    base = read_status(files) or {"job_id": spec["job_id"]}
    sw = StatusWriter(files, base)
    sw.update(force=True, runner_pid=os.getpid(), runner_identity=process_identity(os.getpid()),
              runner_started_at=_now())

    session_lock, slot_lock, cancelled = _wait_for_locks(spec, files, sw)
    try:
        if cancelled:
            queued_sup: dict[str, Any] = {"applied_ids": set(), "supervisor_log": []}
            _drain_cancel_decisions(files, queued_sup)
            extra: dict[str, Any] = {}
            if queued_sup["supervisor_log"]:
                extra["supervisor_log"] = queued_sup["supervisor_log"]
            updated_cs = _refresh_claude_session_title(sw, spec, _jobs_index_dir_from_rt(rt))
            if updated_cs is not None:
                extra["claude_session"] = updated_cs
            sw.commit(spec, None, None, status=JobStatus.CANCELLED.value,
                      error=_cancel_reason(files) or "Cancelled before start.", **extra)
            return
        _execute(spec, files, sw, rt)
    finally:
        if slot_lock:
            slot_lock.release()
        if session_lock:
            session_lock.release()
        entry = _queue_entry(spec)
        if entry is not None:
            try:
                entry.unlink()
            except OSError:
                pass


def _cancel_reason(files: JobFiles) -> Optional[str]:
    try:
        text = files.cancel.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    return f"Cancelled: {text}" if text else "Cancelled."


def _compact_last_stall(alert: dict[str, Any]) -> dict[str, Any]:
    """Compact summary of the last alert for status.json/full_result.json (without duplicating diagnostics)."""
    return {
        "id": alert.get("id"),
        "state": alert.get("state"),
        "at": alert.get("raised_at"),
        "idle_seconds": alert.get("idle_seconds"),
        "activity": alert.get("activity"),
    }


def _record_supervisor_log(
    sup_state: dict[str, Any],
    *,
    decision_id: Any,
    action: str,
    by: str,
    note: str,
    at: float,
    minutes: Optional[float] = None,
) -> list[dict[str, Any]]:
    log: list[dict[str, Any]] = sup_state["supervisor_log"]
    entry: dict[str, Any] = {
        "id": decision_id,
        "action": action,
        "by": by,
        "note": note,
        "at": at,
    }
    if minutes is not None:
        entry["minutes"] = minutes
    log.append(entry)
    if len(log) > _SUPERVISOR_LOG_LIMIT:
        del log[:-_SUPERVISOR_LOG_LIMIT]
    return list(log)


def _drain_pending_decisions(
    files: JobFiles, sup_state: dict[str, Any], *, include_non_cancel: bool = False
) -> Optional[str]:
    """Record unapplied `cancel` decisions (and, when `include_non_cancel=True` at job end, any leftover
    `wait`/`nudge` decisions tagged `[ignored: job ending]`) into `sup_state['supervisor_log']`."""
    applied: set[str] = sup_state["applied_ids"]
    note_out: Optional[str] = None
    for d in read_supervisor_decisions(files):
        did = d.get("id")
        if did is None or isinstance(did, bool):
            continue
        key = str(did)
        if key in applied:
            continue
        act = str(d.get("action") or "").strip().lower()
        if act not in SUPERVISOR_ACTIONS:
            continue
        if act != "cancel" and not include_non_cancel:
            continue
        applied.add(key)
        note = str(d.get("note") or "").strip()
        by = str(d.get("by") or "coordinator")
        if act != "cancel":
            note = f"{note} [ignored: job ending]".strip()
        _record_supervisor_log(sup_state, decision_id=did, action=act, by=by, note=note, at=_now())
        if act == "cancel" and note:
            note_out = note
    return note_out


def _drain_cancel_decisions(files: JobFiles, sup_state: dict[str, Any]) -> Optional[str]:
    return _drain_pending_decisions(files, sup_state, include_non_cancel=False)


def _has_unapplied_decision(files: JobFiles, applied_ids: set[str]) -> bool:
    for d in read_supervisor_decisions(files):
        did = d.get("id")
        if did is None or isinstance(did, bool):
            continue
        if str(did) in applied_ids:
            continue
        if str(d.get("action") or "").strip().lower() in SUPERVISOR_ACTIONS:
            return True
    return False


def _active_tool_snapshot(meta: Optional[dict[str, Any]], now_mono: float) -> Optional[dict[str, Any]]:
    if not meta:
        return None
    raw_started = meta.get("started_mono")
    try:
        started = float(raw_started) if raw_started is not None else now_mono
    except (TypeError, ValueError):
        started = now_mono
    return {
        "label": meta.get("label"),
        "name": meta.get("name"),
        "command": meta.get("command"),
        "active_seconds": round(max(0.0, now_mono - started), 1),
    }


def _safe_collect_diagnostics(
    *,
    job: KillOnCloseJob,
    proc_tracker: ProcessActivityTracker,
    now_mono: float,
    agy_pid: Optional[int],
    agy_log_path: Path,
    tool_meta: Optional[dict[str, Any]],
) -> dict[str, Any]:
    """Never let a diagnostics exception prevent raising or refreshing a stall alert."""
    try:
        return collect_diagnostics(
            job=job,
            proc_tracker=proc_tracker,
            now_mono=now_mono,
            agy_pid=agy_pid,
            agy_log_path=agy_log_path,
            active_tool_info=_active_tool_snapshot(tool_meta, now_mono),
        )
    except Exception as exc:  # noqa: BLE001
        return {"diagnostics_error": type(exc).__name__}


def _parse_wait_minutes(raw: Any) -> float:
    if raw is None or isinstance(raw, bool):
        return 30.0
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return 30.0
    if not math.isfinite(val) or val <= 0:
        return 30.0
    return min(val, 1440.0)


def _seconds_to_stall_minutes(seconds: float) -> float:
    mins = float(seconds) / 60.0
    return round(mins, 2) if mins >= 1.0 else round(mins, 4)


def _parse_stall_minutes(raw: Any) -> Optional[float]:
    """Parse a positive finite `minutes` value for `set_stall` (capped at MAX_STALL_MINUTES; returns None if invalid)."""
    if raw is None or isinstance(raw, bool):
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(val) or val <= 0:
        return None
    return min(val, float(MAX_STALL_MINUTES))


def _apply_queued_set_stall(files: JobFiles, sup_state: dict[str, Any]) -> None:
    """Apply any `set_stall` decisions recorded while the job was QUEUED before attempt #0 begins."""
    applied: set[str] = sup_state["applied_ids"]
    for d in read_supervisor_decisions(files):
        did = d.get("id")
        if did is None or isinstance(did, bool):
            continue
        key = str(did)
        if key in applied:
            continue
        if str(d.get("action") or "").strip().lower() != "set_stall":
            continue
        applied.add(key)
        by = str(d.get("by") or "coordinator")
        note = str(d.get("note") or "").strip()
        now_ep = _now()
        new_mins = _parse_stall_minutes(d.get("minutes"))
        if new_mins is None:
            tagged = f"{note} [ignored: invalid minutes]".strip()
            _record_supervisor_log(sup_state, decision_id=did, action="set_stall", by=by, note=tagged, at=now_ep)
            _append_runner_log(files, f"supervisor decision #{did} action=set_stall by={by} ignored (invalid minutes)")
            continue
        old_mins = float(sup_state["stall_minutes"])
        new_secs = new_mins * 60.0
        disp_mins = _seconds_to_stall_minutes(new_secs)
        sup_state["stall_seconds"] = new_secs
        sup_state["stall_minutes"] = disp_mins
        sup_state["stall_minutes_changed_at"] = now_ep
        _record_supervisor_log(
            sup_state, decision_id=did, action="set_stall", by=by, note=note, at=now_ep, minutes=disp_mins,
        )
        suffix = f" note={note!r}" if note else ""
        _append_runner_log(
            files,
            f"supervisor decision #{did} action=set_stall stall_minutes={old_mins:g}->{disp_mins:g} by={by}{suffix}",
        )


def _build_no_conv_nudge_prompt(
    prompt_file: Path,
    *,
    idle_seconds: float,
    by: str,
    supervisor_message: Optional[str],
) -> Optional[str]:
    """When nudged before `init` on a brand-new conversation, keep the original brief prompt and quote any message."""
    if not supervisor_message or not str(supervisor_message).strip():
        return None
    clean_msg = " ".join(str(supervisor_message).split())[:1000]
    actor = "The unattended backstop" if by == "backstop" else "The supervisor"
    return (
        f"Read the complete task brief in the local UTF-8 file `{prompt_file.as_posix()}` and carry it out. "
        "Follow its hard rules and the project rules in GEMINI.md. "
        f"{actor} interrupted the previous startup attempt after {int(round(idle_seconds))} s without progress. "
        f'Supervisor message: "{clean_msg}". '
        "Check the current state of files and processes before redoing work. "
        "Your final answer must match the enforced JSON schema."
    )


def _run_attempt(
    *,
    cmd: list[str],
    workspace: Path,
    files: JobFiles,
    sw: StatusWriter,
    tracker: StreamTracker,
    stall_seconds: float,
    unattended_seconds: float,
    agy_mcp_config: Path,
    attempt_index: int,
    initial_resume_id: Optional[str],
    agy_version: Optional[str],
    sup_state: dict[str, Any],
    spec: Optional[dict[str, Any]] = None,
    jobs_index_dir: Optional[Path] = None,
) -> tuple[dict[str, Any], Optional[int], Optional[str]]:
    """Run one agy process invocation inside its own Windows Job object with stall alerting,
    supervisor decision polling, and optional unattended backstop.

    Returns (stop_dict, returncode, spawn_error_or_none).
    """
    job = KillOnCloseJob()  # agy and everything it spawns die with this attempt / runner
    state_lock = threading.Lock()
    pub_lock = threading.Lock()
    kill_lock = threading.Lock()
    stop: dict[str, Any] = {"kind": None, "reason": None, "nudge": None}
    proc: Optional[subprocess.Popen] = None
    done = threading.Event()
    wd_thread: Optional[threading.Thread] = None
    reader_thread: Optional[threading.Thread] = None
    eof_seen = False

    tracker.begin_attempt()
    # Per-attempt tailer, process tracker, and MCP config snapshot.
    tailer = AgyLogTailer(files.agy_log)
    use_job_acct = _sample_job_processes is sample_job_processes
    proc_tracker = ProcessActivityTracker(
        sampler=lambda j: _sample_job_processes(j),
        job_cpu_sampler=(lambda j: j.total_cpu_seconds()) if use_job_acct else None,
    )
    mcp_servers = read_mcp_servers(agy_mcp_config)
    if "stall_seconds" not in sup_state:
        sup_state["stall_seconds"] = float(stall_seconds)
    if "stall_minutes" not in sup_state:
        sup_state["stall_minutes"] = _seconds_to_stall_minutes(float(sup_state["stall_seconds"]))
    sup_state.setdefault("stall_minutes_changed_at", None)

    try:
        with open(files.stderr, "ab") as stderr_fh:
            try:
                proc = _spawn_agy(cmd, str(workspace), stderr_fh)
            except OSError as exc:
                return stop, None, f"Could not start agy ({cmd[0]}): {exc}"
            in_job = job.assign(proc.pid)
            if os.name == "nt" and not resume_process(proc):
                job.terminate()
                kill_process_tree(proc.pid)
                proc.wait()
                return stop, None, "Could not resume the suspended agy process."

            start_mono = time.monotonic()
            start_epoch = _now()
            proc_tracker.sample(job, start_mono, agy_pid=proc.pid)
            sup_state["alert_opened_mono"] = None
            sup_state["wait_until_mono"] = None
            prog: dict[str, Any] = {
                "mono": start_mono,
                "stdout_mono": start_mono,
                "epoch": start_epoch,
                "saw_log": False,
                "has_tool_or_trace": bool(tracker.trace),
                "activity": tracker.last_activity(saw_log_progress=False),
                "active_tool_meta": None,
            }
            # akey -> (server_name, call_start_mono, deadline_mono)
            mcp_starts: dict[Any, tuple[str, float, float]] = {}
            known_mcp_keys: dict[Any, str] = {}

            start_fields: dict[str, Any] = {
                "status": JobStatus.RUNNING.value,
                "waiting_for": None,
                "agy_pid": proc.pid,
                "agy_identity": process_identity(proc.pid),
                "agy_in_job_object": in_job,
                "resumed_conversation_id": initial_resume_id,
                "last_progress_at": start_epoch,
                "resumes": attempt_index,
                "agy_version": agy_version,
                "stall_minutes": sup_state["stall_minutes"],
            }
            if sup_state.get("stall_minutes_changed_at") is not None:
                start_fields["stall_minutes_changed_at"] = sup_state["stall_minutes_changed_at"]
            if sup_state["stall_alert"] is not None:
                start_fields["stall_alert"] = dict(sup_state["stall_alert"])
            if sup_state["last_stall"] is not None:
                start_fields["last_stall"] = dict(sup_state["last_stall"])
            if sup_state["supervisor_log"]:
                start_fields["supervisor_log"] = list(sup_state["supervisor_log"])
            if attempt_index == 0:
                start_fields["started_at"] = start_epoch
            sw.update(force=True, **start_fields)

            running = proc

            def kill_all() -> None:
                if not kill_lock.acquire(blocking=False):
                    return
                try:
                    job.terminate()
                    kill_process_tree(running.pid)
                finally:
                    kill_lock.release()

            def request_stop(kind: str, reason: str) -> None:
                should_kill = False
                with state_lock:
                    if stop["kind"] is None:
                        stop["kind"] = kind
                        stop["reason"] = reason
                        should_kill = True
                if should_kill:
                    kill_all()

            def publish_sup_state(**extra: Any) -> None:
                """Serialize alert/log status.json writes using the latest in-memory snapshot so an older
                watchdog `open` write can never overwrite a newer stdout `cleared` write."""
                if done.is_set():
                    return
                with pub_lock:
                    if done.is_set():
                        return
                    with state_lock:
                        fields: dict[str, Any] = dict(extra)
                        fields["stall_minutes"] = sup_state["stall_minutes"]
                        if sup_state.get("stall_minutes_changed_at") is not None:
                            fields["stall_minutes_changed_at"] = sup_state["stall_minutes_changed_at"]
                        if sup_state["stall_alert"] is not None:
                            fields["stall_alert"] = dict(sup_state["stall_alert"])
                        if sup_state["last_stall"] is not None:
                            fields["last_stall"] = dict(sup_state["last_stall"])
                        if sup_state["supervisor_log"]:
                            fields["supervisor_log"] = list(sup_state["supervisor_log"])
                    if fields:
                        try:
                            sw.update(force=True, **fields)
                        except OSError:
                            pass

            def _compute_tick(cur_stall_s: float) -> tuple[float, float]:
                eff_u = effective_unattended_seconds(unattended_seconds, cur_stall_s)
                base_iv = min(cur_stall_s, eff_u) if eff_u > 0 else cur_stall_s
                t_val = min(1.0, max(0.05, base_iv / 4.0))
                bs_iv = min(_PROC_SAMPLE_S, max(t_val, eff_u)) if eff_u > 0 else _PROC_SAMPLE_S
                return t_val, bs_iv

            def _apply_supervisor_batch(decisions: list[dict[str, Any]]) -> tuple[bool, bool, list[str]]:
                """Apply any unapplied supervisor decisions under `state_lock`.
                Returns `(need_kill, changed, log_lines)`."""
                log_lines: list[str] = []
                need_kill = False
                applied: set[str] = sup_state["applied_ids"]
                saw_cancel = False
                cancel_note: Optional[str] = None
                pending_nudge: Optional[dict[str, Any]] = None
                changed = False
                now_m = time.monotonic()
                now_ep = _now()
                with state_lock:
                    if stop["kind"] is not None:
                        return False, False, []
                    for d in decisions:
                        if not isinstance(d, dict):
                            continue
                        did = d.get("id")
                        if did is None or isinstance(did, bool):
                            continue
                        key = str(did)
                        if key in applied:
                            continue
                        act = str(d.get("action") or "").strip().lower()
                        if act not in SUPERVISOR_ACTIONS:
                            continue
                        applied.add(key)
                        changed = True
                        by = str(d.get("by") or "coordinator")
                        note = str(d.get("note") or "").strip()
                        if act == "cancel":
                            _record_supervisor_log(
                                sup_state, decision_id=did, action=act, by=by, note=note, at=now_ep
                            )
                            saw_cancel = True
                            if note:
                                cancel_note = note
                            suffix = f" note={note!r}" if note else ""
                            log_lines.append(f"supervisor decision #{did} action=cancel by={by}{suffix}")
                            continue

                        if act == "set_stall":
                            if saw_cancel:
                                tagged_note = f"{note} [ignored: superseded by cancel]".strip()
                                _record_supervisor_log(
                                    sup_state, decision_id=did, action=act, by=by, note=tagged_note, at=now_ep,
                                )
                                log_lines.append(
                                    f"supervisor decision #{did} action=set_stall by={by} ignored (superseded by cancel)"
                                )
                                continue
                            new_mins = _parse_stall_minutes(d.get("minutes"))
                            if new_mins is None:
                                tagged_note = f"{note} [ignored: invalid minutes]".strip()
                                _record_supervisor_log(
                                    sup_state, decision_id=did, action=act, by=by, note=tagged_note, at=now_ep,
                                )
                                log_lines.append(
                                    f"supervisor decision #{did} action=set_stall by={by} ignored (invalid minutes)"
                                )
                                continue
                            old_mins = float(sup_state["stall_minutes"])
                            new_secs = new_mins * 60.0
                            disp_mins = _seconds_to_stall_minutes(new_secs)
                            sup_state["stall_seconds"] = new_secs
                            sup_state["stall_minutes"] = disp_mins
                            sup_state["stall_minutes_changed_at"] = now_ep
                            if by != "backstop":
                                sup_state["backstop_nudges"] = 0
                            closed_msg = ""
                            cur_al = sup_state["stall_alert"]
                            if isinstance(cur_al, dict) and cur_al.get("state") in ("open", "acked"):
                                new_dl = stall_deadline(
                                    prog["mono"], new_secs,
                                    (entry[2] for entry in mcp_starts.values()),
                                )
                                if cur_al.get("state") == "open" and now_m < new_dl:
                                    new_al = dict(cur_al)
                                    new_al["state"] = "acked"
                                    new_al["until"] = round(now_ep + max(0.0, new_dl - now_m), 2)
                                    new_al["acked_at"] = now_ep
                                    new_al["acked_by"] = by
                                    new_al["ack_note"] = note or f"stall_minutes set to {disp_mins:g}"
                                    sup_state["stall_alert"] = new_al
                                    sup_state["last_stall"] = _compact_last_stall(new_al)
                                    sup_state["alert_opened_mono"] = None
                                    sup_state["wait_until_mono"] = None
                                    closed_msg = f" (acknowledged open alert #{new_al.get('id')})"
                                elif cur_al.get("state") == "acked":
                                    wu = sup_state["wait_until_mono"]
                                    if wu is None or new_dl > wu:
                                        new_al = dict(cur_al)
                                        new_al["until"] = round(now_ep + max(0.0, new_dl - now_m), 2)
                                        sup_state["stall_alert"] = new_al
                                        sup_state["wait_until_mono"] = None
                            _record_supervisor_log(
                                sup_state, decision_id=did, action=act, by=by, note=note, at=now_ep, minutes=disp_mins,
                            )
                            suffix = f" note={note!r}" if note else ""
                            log_lines.append(
                                f"supervisor decision #{did} action=set_stall "
                                f"stall_minutes={old_mins:g}->{disp_mins:g} by={by}{closed_msg}{suffix}"
                            )
                            continue

                        # Guard against late wait/nudge decisions targeting a cleared/nudged alert or prior attempt.
                        stale_reason: Optional[str] = None
                        if saw_cancel:
                            stale_reason = "superseded by cancel"
                        elif pending_nudge is not None:
                            stale_reason = "superseded by earlier nudge"
                        else:
                            raw_aid = d.get("alert_id")
                            raw_att = d.get("attempt_resumes")
                            cur_al = sup_state["stall_alert"]
                            cur_id = cur_al.get("id") if isinstance(cur_al, dict) else None
                            cur_st = cur_al.get("state") if isinstance(cur_al, dict) else None
                            if raw_aid is not None and not isinstance(raw_aid, bool):
                                try:
                                    req_aid = int(raw_aid)
                                except (TypeError, ValueError):
                                    req_aid = -1
                                if cur_id != req_aid or cur_st not in ("open", "acked"):
                                    stale_reason = f"stale alert #{req_aid} (current: #{cur_id} {cur_st})"
                            elif raw_att is not None and not isinstance(raw_att, bool):
                                try:
                                    req_att = int(raw_att)
                                except (TypeError, ValueError):
                                    req_att = -1
                                if req_att != attempt_index:
                                    stale_reason = f"stale attempt #{req_att} (current: #{attempt_index})"
                        if stale_reason is not None:
                            tagged_note = f"{note} [ignored: {stale_reason}]".strip()
                            _record_supervisor_log(
                                sup_state, decision_id=did, action=act, by=by, note=tagged_note, at=now_ep
                            )
                            log_lines.append(
                                f"supervisor decision #{did} action={act} by={by} ignored ({stale_reason})"
                            )
                            continue

                        _record_supervisor_log(sup_state, decision_id=did, action=act, by=by, note=note, at=now_ep)
                        if act == "wait":
                            mins = _parse_wait_minutes(d.get("minutes"))
                            until_ep = round(now_ep + mins * 60.0, 2)
                            sup_state["wait_until_mono"] = now_m + mins * 60.0
                            sup_state["alert_opened_mono"] = None
                            if by != "backstop":
                                sup_state["backstop_nudges"] = 0
                            cur_al = sup_state["stall_alert"]
                            if isinstance(cur_al, dict) and cur_al.get("state") in ("open", "acked"):
                                new_al = dict(cur_al)
                                new_al["state"] = "acked"
                                new_al["until"] = until_ep
                                new_al["acked_at"] = now_ep
                                new_al["acked_by"] = by
                                if note:
                                    new_al["ack_note"] = note
                                sup_state["stall_alert"] = new_al
                                sup_state["last_stall"] = _compact_last_stall(new_al)
                            suffix = f" note={note!r}" if note else ""
                            log_lines.append(
                                f"supervisor decision #{did} action=wait minutes={mins:g} by={by}{suffix}"
                            )
                        elif act == "nudge":
                            msg = str(d.get("message") or "").strip() or None
                            if by != "backstop":
                                sup_state["backstop_nudges"] = 0
                            pending_nudge = {
                                "id": did,
                                "by": by,
                                "note": note,
                                "message": msg,
                                "at": now_ep,
                                "idle_seconds": round(max(0.0, now_m - prog["mono"]), 1),
                                "activity": str(prog["activity"]),
                            }
                            suffix = f" note={note!r}" if note else ""
                            log_lines.append(f"supervisor decision #{did} action=nudge by={by}{suffix}")
                    if not changed:
                        return False, False, []
                    if saw_cancel:
                        cur_al = sup_state["stall_alert"]
                        if isinstance(cur_al, dict) and cur_al.get("state") in ("open", "acked"):
                            new_al = dict(cur_al)
                            new_al["state"] = "cancelled"
                            new_al["cancelled_at"] = now_ep
                            sup_state["stall_alert"] = new_al
                            sup_state["last_stall"] = _compact_last_stall(new_al)
                        sup_state["wait_until_mono"] = None
                        sup_state["alert_opened_mono"] = None
                        stop["kind"] = "cancel"
                        stop["reason"] = (
                            _cancel_reason(files)
                            or (f"Cancelled: {cancel_note}" if cancel_note else "Cancelled by supervisor.")
                        )
                        need_kill = True
                    elif pending_nudge is not None:
                        cur_al = sup_state["stall_alert"]
                        if isinstance(cur_al, dict) and cur_al.get("state") in ("open", "acked"):
                            new_al = dict(cur_al)
                            new_al["state"] = "nudged"
                            new_al["nudged_at"] = pending_nudge["at"]
                            new_al["nudged_by"] = pending_nudge["by"]
                            sup_state["stall_alert"] = new_al
                            sup_state["last_stall"] = _compact_last_stall(new_al)
                        sup_state["wait_until_mono"] = None
                        sup_state["alert_opened_mono"] = None
                        stop["kind"] = "nudge"
                        stop["reason"] = (
                            f"Nudged by {pending_nudge['by']} after "
                            f"{pending_nudge['idle_seconds']:.1f}s without progress."
                        )
                        stop["nudge"] = pending_nudge
                        need_kill = True
                return need_kill, changed, log_lines

            def watchdog() -> None:
                last_hb = time.monotonic()
                last_kill = 0.0
                last_proc_sample = start_mono
                last_diag_refresh = start_mono
                last_title_refresh = float(sup_state.get("last_title_refresh_mono") or start_mono)
                last_bs_check = 0.0
                last_bs_log = 0.0
                while True:
                    with state_lock:
                        cur_tick, bs_check_interval = _compute_tick(float(sup_state["stall_seconds"]))
                    if done.wait(cur_tick):
                        break
                    try:
                        now = time.monotonic()
                        with state_lock:
                            cur_kind = stop["kind"]
                        if cur_kind is not None:
                            if running.poll() is None and now - last_kill >= 10.0:
                                last_kill = now
                                kill_all()  # the first kill did not take: retry
                        else:
                            # 1. Poll supervisor.json first so explicit cancel decisions are always logged once.
                            decisions = read_supervisor_decisions(files)
                            if decisions:
                                sup_kill, sup_changed, sup_logs = _apply_supervisor_batch(decisions)
                                for line_msg in sup_logs:
                                    _append_runner_log(files, line_msg)
                                if sup_changed:
                                    publish_sup_state()
                                if sup_kill:
                                    last_kill = time.monotonic()
                                    kill_all()
                                    continue

                            # 2. Check direct cancel flag (e.g. wf_cancel_task / ztc-wf cancel).
                            if files.cancel.exists():
                                drained_any = False
                                with state_lock:
                                    if stop["kind"] is None:
                                        _drain_cancel_decisions(files, sup_state)
                                        cur_al = sup_state["stall_alert"]
                                        if isinstance(cur_al, dict) and cur_al.get("state") in ("open", "acked"):
                                            new_al = dict(cur_al)
                                            new_al["state"] = "cancelled"
                                            new_al["cancelled_at"] = _now()
                                            sup_state["stall_alert"] = new_al
                                            sup_state["last_stall"] = _compact_last_stall(new_al)
                                            drained_any = True
                                        if sup_state["supervisor_log"]:
                                            drained_any = True
                                if drained_any:
                                    publish_sup_state()
                                last_kill = now
                                request_stop("cancel", _cancel_reason(files) or "Cancelled.")
                                continue

                            # 3. Keep rolling process CPU/IO history fresh even before an alert opens.
                            if now - last_proc_sample >= _PROC_SAMPLE_S:
                                proc_tracker.sample(job, now, agy_pid=running.pid)
                                last_proc_sample = now

                            # 4. Poll agy_cli.log progress (honoring 3x stdout-silence cap).
                            log_prog = tailer.poll_progress()
                            now_after = time.monotonic()
                            log_epoch: Optional[float] = None
                            cleared_alert: Optional[dict[str, Any]] = None
                            cleared_last: Optional[dict[str, Any]] = None
                            raise_snap: Optional[tuple[float, Optional[float], Optional[dict[str, Any]]]] = None
                            refresh_snap: Optional[tuple[Any, Optional[dict[str, Any]]]] = None
                            check_backstop_id: Optional[Any] = None

                            with state_lock:
                                if stop["kind"] is None:
                                    cur_stall_s = float(sup_state["stall_seconds"])
                                    eff_unatt_s = effective_unattended_seconds(unattended_seconds, cur_stall_s)
                                    log_only_cap = cur_stall_s * _LOG_ONLY_PROGRESS_MULT
                                    honored_log = (
                                        log_prog and (now_after - prog["stdout_mono"]) < log_only_cap
                                    )
                                    if honored_log:
                                        prog["mono"] = now_after
                                        prog["epoch"] = _now()
                                        prog["saw_log"] = True
                                        if not prog["has_tool_or_trace"]:
                                            prog["activity"] = (
                                                "model call (:streamGenerateContent) with no tool events yet"
                                            )
                                        log_epoch = prog["epoch"]
                                        if sup_state["backstop_nudges"] > 0 and (now_after - start_mono) >= cur_stall_s:
                                            sup_state["backstop_nudges"] = 0
                                        cur_al = sup_state["stall_alert"]
                                        if isinstance(cur_al, dict) and cur_al.get("state") in ("open", "acked"):
                                            new_al = dict(cur_al)
                                            new_al["state"] = "cleared"
                                            new_al["cleared_at"] = log_epoch
                                            sup_state["stall_alert"] = new_al
                                            sup_state["last_stall"] = _compact_last_stall(new_al)
                                            sup_state["alert_opened_mono"] = None
                                            sup_state["wait_until_mono"] = None
                                            sup_state["backstop_nudges"] = 0
                                            cleared_alert = dict(new_al)
                                            cleared_last = dict(sup_state["last_stall"])
                                        elif sup_state["wait_until_mono"] is not None:
                                            sup_state["wait_until_mono"] = None
                                    else:
                                        cur_al = sup_state["stall_alert"]
                                        cur_state = cur_al.get("state") if isinstance(cur_al, dict) else None
                                        wait_until = sup_state["wait_until_mono"]
                                        if cur_state != "open":
                                            if cur_state == "acked" and wait_until is not None:
                                                should_raise = now_after >= wait_until
                                            else:
                                                deadline = stall_deadline(
                                                    prog["mono"], cur_stall_s,
                                                    (entry[2] for entry in mcp_starts.values()),
                                                )
                                                if wait_until is not None and wait_until > deadline:
                                                    deadline = wait_until
                                                should_raise = now_after >= deadline
                                            if should_raise:
                                                tool_meta = (
                                                    dict(prog["active_tool_meta"])
                                                    if prog["active_tool_meta"] else None
                                                )
                                                raise_snap = (prog["mono"], wait_until, tool_meta)
                                            elif cur_state == "acked" and (now_after - last_diag_refresh) >= _DIAG_REFRESH_S:
                                                tool_meta = (
                                                    dict(prog["active_tool_meta"])
                                                    if prog["active_tool_meta"] else None
                                                )
                                                refresh_snap = (cur_al.get("id"), tool_meta)
                                        else:
                                            if (now_after - last_diag_refresh) >= _DIAG_REFRESH_S:
                                                tool_meta = (
                                                    dict(prog["active_tool_meta"])
                                                    if prog["active_tool_meta"] else None
                                                )
                                                refresh_snap = (cur_al.get("id"), tool_meta)
                                            opened_m = sup_state["alert_opened_mono"]
                                            if (eff_unatt_s > 0
                                                    and opened_m is not None
                                                    and (now_after - opened_m) >= eff_unatt_s
                                                    and (last_bs_check == 0.0 or (now_after - last_bs_check) >= bs_check_interval)):
                                                check_backstop_id = cur_al.get("id")

                            if cleared_alert is not None and not done.is_set():
                                _append_runner_log(
                                    files, f"stall alert #{cleared_alert['id']} cleared by agy_cli.log model call"
                                )
                                publish_sup_state(last_progress_at=log_epoch)
                            elif log_epoch is not None and not done.is_set():
                                try:
                                    sw.update(last_progress_at=log_epoch)
                                except OSError:
                                    pass

                            # 5. Raise a new OPEN stall alert (do NOT stop agy).
                            if raise_snap is not None:
                                snap_prog_mono, snap_wait_until, snap_tool_meta = raise_snap
                                diag_now = time.monotonic()
                                diag = _safe_collect_diagnostics(
                                    job=job,
                                    proc_tracker=proc_tracker,
                                    now_mono=diag_now,
                                    agy_pid=running.pid,
                                    agy_log_path=files.agy_log,
                                    tool_meta=snap_tool_meta,
                                )
                                last_proc_sample = diag_now
                                last_diag_refresh = diag_now
                                raised_log: Optional[str] = None
                                with state_lock:
                                    cur_al = sup_state["stall_alert"]
                                    cur_state = cur_al.get("state") if isinstance(cur_al, dict) else None
                                    if (stop["kind"] is None
                                            and cur_state != "open"
                                            and prog["mono"] == snap_prog_mono
                                            and sup_state["wait_until_mono"] == snap_wait_until):
                                        aid = int(sup_state["next_alert_id"])
                                        sup_state["next_alert_id"] = aid + 1
                                        raised_ep = _now()
                                        idle_s = round(max(0.0, diag_now - prog["mono"]), 1)
                                        activity = str(prog["activity"])
                                        new_al = {
                                            "id": aid,
                                            "state": "open",
                                            "last_progress_at": prog["epoch"],
                                            "raised_at": raised_ep,
                                            "idle_seconds": idle_s,
                                            "activity": activity,
                                            "diagnostics": diag,
                                        }
                                        sup_state["stall_alert"] = new_al
                                        sup_state["last_stall"] = _compact_last_stall(new_al)
                                        sup_state["wait_until_mono"] = None
                                        sup_state["alert_opened_mono"] = diag_now
                                        last_bs_check = 0.0
                                        raised_log = (
                                            f"stall alert #{aid} open idle={idle_s}s "
                                            f"activity={activity!r} "
                                            f"non_agy_cpu_30m={diag.get('non_agy_cpu_30m')} (agy kept running)"
                                        )
                                if raised_log is not None and not done.is_set():
                                    _append_runner_log(files, raised_log)
                                    publish_sup_state()
                            elif refresh_snap is not None:
                                snap_aid, snap_tool_meta = refresh_snap
                                diag_now = time.monotonic()
                                diag = _safe_collect_diagnostics(
                                    job=job,
                                    proc_tracker=proc_tracker,
                                    now_mono=diag_now,
                                    agy_pid=running.pid,
                                    agy_log_path=files.agy_log,
                                    tool_meta=snap_tool_meta,
                                )
                                last_proc_sample = diag_now
                                last_diag_refresh = diag_now
                                refreshed = False
                                with state_lock:
                                    cur_al = sup_state["stall_alert"]
                                    if (stop["kind"] is None
                                            and isinstance(cur_al, dict)
                                            and cur_al.get("id") == snap_aid
                                            and cur_al.get("state") in ("open", "acked")):
                                        new_al = dict(cur_al)
                                        new_al["idle_seconds"] = round(max(0.0, diag_now - prog["mono"]), 1)
                                        new_al["activity"] = str(prog["activity"])
                                        new_al["refreshed_at"] = _now()
                                        new_al["diagnostics"] = diag
                                        sup_state["stall_alert"] = new_al
                                        sup_state["last_stall"] = _compact_last_stall(new_al)
                                        refreshed = True
                                if refreshed and not done.is_set():
                                    publish_sup_state()

                            # 6. Unattended backstop (only when alert stayed OPEN with no decision and
                            #    non-agy child processes used < 1 CPU-second in the last 30 minutes).
                            if check_backstop_id is not None:
                                bs_now = time.monotonic()
                                last_bs_check = bs_now
                                fresh_rows = proc_tracker.sample(job, bs_now, agy_pid=running.pid)
                                last_proc_sample = bs_now
                                child_cpu = (
                                    proc_tracker.non_agy_cpu_delta(
                                        BACKSTOP_CPU_WINDOW_S,
                                        bs_now,
                                        require_two_samples=True,
                                        attempt_age_s=(bs_now - start_mono),
                                    )
                                    if fresh_rows is not None
                                    else None
                                )
                                if child_cpu is None or child_cpu >= BACKSTOP_CPU_THRESHOLD_S:
                                    if last_bs_log == 0.0 or (bs_now - last_bs_log) >= _BACKSTOP_LOG_INTERVAL_S:
                                        last_bs_log = bs_now
                                        if child_cpu is None:
                                            detail = "unavailable"
                                        else:
                                            top = proc_tracker.top_non_agy(bs_now, agy_pid=running.pid)
                                            top_s = f" top=[{', '.join(top)}]" if top else ""
                                            detail = f"{child_cpu:.3f}s >= {BACKSTOP_CPU_THRESHOLD_S:g}s{top_s}"
                                        _append_runner_log(
                                            files,
                                            f"unattended backstop deferred for alert #{check_backstop_id}: "
                                            f"non_agy_cpu_30m {detail}",
                                        )
                                else:
                                    with state_lock:
                                        cur_al = sup_state["stall_alert"]
                                        still_open = (
                                            stop["kind"] is None
                                            and isinstance(cur_al, dict)
                                            and cur_al.get("id") == check_backstop_id
                                            and cur_al.get("state") == "open"
                                        )
                                        applied_copy = set(sup_state["applied_ids"])
                                        cur_bs_nudges = int(sup_state["backstop_nudges"])
                                        bs_idle = round(max(0.0, bs_now - prog["mono"]), 1)
                                        bs_act = str(prog["activity"])
                                    if still_open and cur_bs_nudges < BACKSTOP_MAX_NUDGES:
                                        bs_now_ep = _now()
                                        n_idx = cur_bs_nudges + 1
                                        bs_note = (
                                            f"unattended backstop nudge {n_idx}/{BACKSTOP_MAX_NUDGES} "
                                            f"(non_agy_cpu_30m={child_cpu:.3f}s)"
                                        )
                                        # Atomic check-and-append under supervisor.lock so a concurrent
                                        # coordinator decision (`wait`/`nudge`/`cancel`) always wins.
                                        rec: Optional[dict[str, Any]] = None
                                        append_failed = False
                                        try:
                                            rec = append_supervisor_decision(
                                                files,
                                                action="nudge",
                                                by="backstop",
                                                note=bs_note,
                                                alert_id=int(check_backstop_id),
                                                attempt_resumes=attempt_index,
                                                only_if_all_applied=applied_copy,
                                                created_at=bs_now_ep,
                                            )
                                        except (OSError, TimeoutError) as exc:
                                            append_failed = True
                                            _append_runner_log(
                                                files, f"could not append backstop decision: {exc}"
                                            )
                                        if rec is None and not append_failed:
                                            # A coordinator decision arrived in supervisor.json: defer to next tick.
                                            last_bs_check = 0.0
                                        else:
                                            rec_id = rec.get("id") if rec is not None else None
                                            do_kill = False
                                            with state_lock:
                                                if rec_id is not None:
                                                    sup_state["applied_ids"].add(str(rec_id))
                                                cur_al = sup_state["stall_alert"]
                                                if (stop["kind"] is None
                                                        and isinstance(cur_al, dict)
                                                        and cur_al.get("id") == check_backstop_id
                                                        and cur_al.get("state") == "open"):
                                                    new_al = dict(cur_al)
                                                    new_al["state"] = "nudged"
                                                    new_al["nudged_at"] = bs_now_ep
                                                    new_al["nudged_by"] = "backstop"
                                                    new_al["idle_seconds"] = bs_idle
                                                    sup_state["stall_alert"] = new_al
                                                    sup_state["last_stall"] = _compact_last_stall(new_al)
                                                    sup_state["alert_opened_mono"] = None
                                                    sup_state["wait_until_mono"] = None
                                                    stop["kind"] = "nudge"
                                                    stop["reason"] = (
                                                        f"Unattended backstop nudge after {bs_idle:.1f}s without progress."
                                                    )
                                                    stop["nudge"] = {
                                                        "id": rec_id,
                                                        "by": "backstop",
                                                        "note": bs_note,
                                                        "message": None,
                                                        "at": bs_now_ep,
                                                        "idle_seconds": bs_idle,
                                                        "activity": bs_act,
                                                    }
                                                    _record_supervisor_log(
                                                        sup_state, decision_id=rec_id, action="nudge",
                                                        by="backstop", note=bs_note, at=bs_now_ep,
                                                    )
                                                    do_kill = True
                                                else:
                                                    _record_supervisor_log(
                                                        sup_state, decision_id=rec_id, action="nudge",
                                                        by="backstop",
                                                        note=f"{bs_note} [ignored: alert cleared before kill]",
                                                        at=bs_now_ep,
                                                    )
                                            if do_kill:
                                                _append_runner_log(
                                                    files,
                                                    f"unattended backstop applied nudge (decision #{rec_id}) "
                                                    f"for alert #{check_backstop_id}: {bs_note}",
                                                )
                                                publish_sup_state()
                                                last_kill = bs_now
                                                kill_all()
                                            else:
                                                publish_sup_state()
                                    elif still_open:
                                        # Exhausted BACKSTOP_MAX_NUDGES; check supervisor.lock once more before STALLED.
                                        has_pending = False
                                        try:
                                            with FileLock(files.supervisor_lock):
                                                has_pending = _has_unapplied_decision(files, applied_copy)
                                        except (OSError, TimeoutError):
                                            has_pending = _has_unapplied_decision(files, applied_copy)
                                        if has_pending:
                                            last_bs_check = 0.0
                                        else:
                                            bs_now_ep = _now()
                                            do_stall = False
                                            with state_lock:
                                                cur_al = sup_state["stall_alert"]
                                                if (stop["kind"] is None
                                                        and isinstance(cur_al, dict)
                                                        and cur_al.get("id") == check_backstop_id
                                                        and cur_al.get("state") == "open"):
                                                    new_al = dict(cur_al)
                                                    new_al["state"] = "stalled"
                                                    new_al["stalled_at"] = bs_now_ep
                                                    new_al["idle_seconds"] = bs_idle
                                                    new_al["activity"] = bs_act
                                                    sup_state["stall_alert"] = new_al
                                                    sup_state["last_stall"] = _compact_last_stall(new_al)
                                                    sup_state["alert_opened_mono"] = None
                                                    sup_state["wait_until_mono"] = None
                                                    stop["kind"] = "stall"
                                                    stop["reason"] = (
                                                        f"Stalled after {BACKSTOP_MAX_NUDGES} unattended backstop nudges "
                                                        f"with no progress in between; alert #{check_backstop_id} idle "
                                                        f"{bs_idle:.1f}s (non_agy_cpu_30m={child_cpu:.3f}s). "
                                                        f"Last activity: {bs_act}. See {files.stream.as_posix()}."
                                                    )
                                                    do_stall = True
                                            if do_stall:
                                                _append_runner_log(
                                                    files,
                                                    f"unattended backstop marking job STALLED on alert #{check_backstop_id} "
                                                    f"after {BACKSTOP_MAX_NUDGES} backstop nudges without progress "
                                                    f"(idle={bs_idle}s activity={bs_act!r})",
                                                )
                                                publish_sup_state()
                                                last_kill = bs_now
                                                kill_all()

                        if spec is not None and (now - last_title_refresh) >= _TITLE_REFRESH_S and not done.is_set():
                            last_title_refresh = now
                            sup_state["last_title_refresh_mono"] = now
                            updated_cs = _refresh_claude_session_title(sw, spec, jobs_index_dir)
                            if updated_cs is not None and not done.is_set():
                                try:
                                    sw.update(force=True, claude_session=updated_cs)
                                except OSError:
                                    pass

                        if now - last_hb >= 10.0 and not done.is_set():
                            last_hb = now
                            try:
                                sw.update(force=True)  # heartbeat (does not alter last_progress_at)
                            except OSError:
                                pass
                    except Exception as exc:  # noqa: BLE001 - watchdog must never die silently
                        _append_runner_log(files, f"watchdog tick error: {type(exc).__name__}: {exc}")

            wd_thread = threading.Thread(target=watchdog, name=f"watchdog-{attempt_index}", daemon=True)
            wd_thread.start()
            assert proc.stdout is not None
            stdout_pipe = proc.stdout
            line_q: queue.Queue[Optional[bytes]] = queue.Queue()

            def _read_stdout() -> None:
                try:
                    for raw_line in iter(stdout_pipe.readline, b""):
                        line_q.put(raw_line)
                except (OSError, ValueError):
                    pass
                finally:
                    line_q.put(None)

            reader_thread = threading.Thread(target=_read_stdout, name=f"stdout-{attempt_index}", daemon=True)
            reader_thread.start()
            exited_quiet_since: Optional[float] = None
            with open(files.stream, "a", encoding="utf-8", newline="\n") as stream_fh:
                while True:
                    try:
                        raw = line_q.get(timeout=0.5)
                    except queue.Empty:
                        if proc.poll() is not None:
                            now_q = time.monotonic()
                            if exited_quiet_since is None:
                                exited_quiet_since = now_q
                            elif now_q - exited_quiet_since >= _ORPHAN_PIPE_GRACE_S:
                                _append_runner_log(
                                    files,
                                    f"attempt {attempt_index}: stdout stayed open {_ORPHAN_PIPE_GRACE_S:g}s "
                                    f"after agy exited (rc={proc.returncode}); breaking out cleanly",
                                )
                                break
                        else:
                            exited_quiet_since = None
                        continue
                    exited_quiet_since = None
                    if raw is None:
                        eof_seen = True
                        break
                    line = raw.decode("utf-8", errors="replace").strip()
                    if not line:
                        continue
                    stream_fh.write(line + "\n")
                    stream_fh.flush()
                    now_mono = time.monotonic()
                    now_epoch = _now()
                    cleared_aid: Optional[Any] = None
                    with state_lock:
                        cur_stop = stop["kind"]
                        if cur_stop is None:
                            prog["mono"] = now_mono
                            prog["stdout_mono"] = now_mono
                            prog["epoch"] = now_epoch
                            if sup_state["backstop_nudges"] > 0 and (now_mono - start_mono) >= float(sup_state["stall_seconds"]):
                                sup_state["backstop_nudges"] = 0
                            cur_al = sup_state["stall_alert"]
                            if isinstance(cur_al, dict) and cur_al.get("state") in ("open", "acked"):
                                new_al = dict(cur_al)
                                new_al["state"] = "cleared"
                                new_al["cleared_at"] = now_epoch
                                sup_state["stall_alert"] = new_al
                                sup_state["last_stall"] = _compact_last_stall(new_al)
                                sup_state["alert_opened_mono"] = None
                                sup_state["wait_until_mono"] = None
                                sup_state["backstop_nudges"] = 0
                                cleared_aid = new_al.get("id")
                            elif sup_state["wait_until_mono"] is not None:
                                sup_state["wait_until_mono"] = None
                    if cleared_aid is not None:
                        _append_runner_log(files, f"stall alert #{cleared_aid} cleared by stdout progress")
                        publish_sup_state(last_progress_at=now_epoch)
                    if cur_stop is not None:
                        # Stopping: keep raw stream, stop counting tools (preserves breaker threshold);
                        # still salvage a late `result` event after a nudge/stall/cancel stop.
                        if cur_stop in ("nudge", "stall", "cancel") and tracker.result is None:
                            try:
                                late_ev = json.loads(line)
                            except json.JSONDecodeError:
                                late_ev = None
                            if isinstance(late_ev, dict) and late_ev.get("event") == "result":
                                tracker.feed(late_ev)
                        continue
                    try:
                        ev = json.loads(line)
                    except json.JSONDecodeError:
                        sw.update(last_progress_at=now_epoch)
                        continue
                    if not isinstance(ev, dict):
                        sw.update(last_progress_at=now_epoch)
                        continue
                    breaker = tracker.feed(ev)
                    active_mcp_now = tracker.active_mcp
                    new_timeouts: dict[Any, tuple[str, float]] = {}
                    for akey, srv in active_mcp_now.items():
                        prev_srv = known_mcp_keys.get(akey)
                        if prev_srv is None or (prev_srv == "__default__" and srv != "__default__"):
                            srv_timeout = (
                                mcp_timeout_from_servers(mcp_servers, srv) if srv != "__default__" else None
                            )
                            allowance = float(
                                srv_timeout if srv_timeout is not None else AGY_DEFAULT_MCP_TIMEOUT_S
                            ) + MCP_STALL_GRACE_S
                            new_timeouts[akey] = (srv, allowance)
                            known_mcp_keys[akey] = srv
                    for akey in list(known_mcp_keys):
                        if akey not in active_mcp_now:
                            del known_mcp_keys[akey]
                    has_tt = bool(tracker.active_tool or tracker.trace)
                    tool_meta_now = tracker.active_tool_details(now_mono=now_mono)
                    with state_lock:
                        for akey in list(mcp_starts):
                            if akey not in active_mcp_now:
                                del mcp_starts[akey]
                        for akey, (srv, allowance) in new_timeouts.items():
                            old = mcp_starts.get(akey)
                            call_start = old[1] if old is not None else now_mono
                            mcp_starts[akey] = (srv, call_start, call_start + allowance)
                        prog["has_tool_or_trace"] = has_tt
                        prog["activity"] = tracker.last_activity(saw_log_progress=prog["saw_log"])
                        prog["active_tool_meta"] = tool_meta_now
                    sw.update(conversation_id=tracker.conversation_id, tool_calls=tracker.tool_calls,
                              tool_errors=tracker.tool_errors, active_tool=tracker.active_tool,
                              recent_trace=list(tracker.trace), launch_commands=tracker.launches[-10:],
                              tokens=tracker.tokens, last_progress_at=now_epoch)
                    if breaker:
                        request_stop("config" if tracker.config_problem else "breaker", breaker)
            if proc.poll() is None:
                proc.wait()
            with state_lock:
                final_stop = dict(stop)
            return final_stop, proc.returncode, None
    finally:
        done.set()
        if wd_thread is not None:
            wd_thread.join(timeout=5.0)
        if proc is not None and proc.poll() is None:
            job.terminate()
            kill_process_tree(proc.pid)
            try:
                proc.wait(timeout=10.0)
            except subprocess.TimeoutExpired:
                pass
        job.close()  # KILL_ON_JOB_CLOSE removes leftover pwsh/ssh children so stdout closes too
        if reader_thread is not None:
            reader_thread.join(timeout=1.0)
        if proc is not None and proc.stdout is not None and (
                eof_seen or (reader_thread is not None and not reader_thread.is_alive())):
            try:
                proc.stdout.close()
            except OSError:
                pass


def _read_stderr_slice(path: Path, offset: int) -> tuple[str, str]:
    """Return (full_stderr_text, attempt_stderr_text)."""
    if not path.exists():
        return "", ""
    try:
        raw = path.read_bytes()
    except OSError:
        return "", ""
    full = raw.decode("utf-8", errors="replace")
    part = raw[offset:].decode("utf-8", errors="replace") if offset < len(raw) else ""
    return full, part


def _execute(spec: dict[str, Any], files: JobFiles, sw: StatusWriter, rt: dict[str, Any]) -> None:
    sessions = SessionStore(Path(rt["sessions_file"]), Path(rt["locks_dir"]) / "sessions.lock")
    initial_resume_id = sessions.get_conversation_id(spec.get("session_key"))
    workspace = Path(spec["workspace_dir"])
    agy_argv = list(rt["agy_argv"])
    agy_version = _cached_agy_version(agy_argv)
    agy_mcp_config = Path(rt["agy_mcp_config"]) if rt.get("agy_mcp_config") else DEFAULT_AGY_MCP_CONFIG
    raw_stall = rt.get("stall_seconds")
    rt_stall: Optional[float] = None
    try:
        if raw_stall is not None and not isinstance(raw_stall, bool):
            cand = float(raw_stall)
            if math.isfinite(cand) and cand > 0:
                rt_stall = cand
    except (TypeError, ValueError):
        rt_stall = None
    spec_stall_min = _parse_stall_minutes(spec.get("stall_minutes"))
    if rt_stall is not None:
        if spec_stall_min is not None and abs(spec_stall_min * 60.0 - rt_stall) > 0.5:
            stall_seconds = spec_stall_min * 60.0
        else:
            stall_seconds = rt_stall
    elif spec_stall_min is not None:
        stall_seconds = spec_stall_min * 60.0
    else:
        stall_seconds = float(DEFAULT_STALL_SECONDS)
    raw_unatt = rt.get("unattended_seconds")
    try:
        unattended_seconds = float(raw_unatt) if raw_unatt is not None else float(DEFAULT_UNATTENDED_SECONDS)
    except (TypeError, ValueError):
        unattended_seconds = float(DEFAULT_UNATTENDED_SECONDS)
    if not math.isfinite(unattended_seconds) or unattended_seconds < 0:
        unattended_seconds = float(DEFAULT_UNATTENDED_SECONDS)
    state_dir = Path(rt["state_dir"]) if rt.get("state_dir") else Path(rt["sessions_file"]).parent
    jobs_index_dir = _jobs_index_dir_from_rt(rt)
    known_good_file = Path(rt["known_good_file"]) if rt.get("known_good_file") else (state_dir / "agy_known_good.json")
    servers = read_mcp_servers(agy_mcp_config) or {}

    tracker = StreamTracker(
        int(rt["max_tool_calls"]),
        int(rt["max_consecutive_failures"]),
        fuse_name=str(rt.get("fuse_mcp_name") or "ztc-fuse"),
        known_mcp_servers=servers.keys(),
    )

    sup_state: dict[str, Any] = {
        "next_alert_id": 1,
        "applied_ids": set(),
        "supervisor_log": [],
        "stall_alert": None,
        "last_stall": None,
        "backstop_nudges": 0,
        "wait_until_mono": None,
        "alert_opened_mono": None,
        "last_title_refresh_mono": time.monotonic(),
        "stall_seconds": stall_seconds,
        "stall_minutes": _seconds_to_stall_minutes(stall_seconds),
        "stall_minutes_changed_at": None,
    }
    _apply_queued_set_stall(files, sup_state)
    resumes = 0
    prompt_override: Optional[str] = None
    stop: dict[str, Any] = {"kind": None, "reason": None, "nudge": None}
    returncode: Optional[int] = None
    spawn_error: Optional[str] = None
    stderr_offset = 0

    while True:
        conv_to_resume = tracker.conversation_id or initial_resume_id
        cmd = build_agy_command(
            agy_argv=agy_argv,
            prompt_file=files.prompt,
            model=spec["model"],
            workspace_dir=workspace,
            job_dir=files.dir,
            schema_path=Path(rt["schema_path"]) if rt.get("schema_path") else None,
            settings_path=Path(rt["settings_path"]) if rt.get("settings_path") else None,
            disable_slash_commands=bool(rt["disable_slash_commands"]),
            skip_permissions=bool(rt["skip_permissions"]),
            resume_conversation_id=conv_to_resume,
            prompt_text=prompt_override,
        )
        stderr_offset = files.stderr.stat().st_size if files.stderr.exists() else 0
        stop, returncode, spawn_error = _run_attempt(
            cmd=cmd,
            workspace=workspace,
            files=files,
            sw=sw,
            tracker=tracker,
            stall_seconds=stall_seconds,
            unattended_seconds=unattended_seconds,
            agy_mcp_config=agy_mcp_config,
            attempt_index=resumes,
            initial_resume_id=initial_resume_id,
            agy_version=agy_version,
            sup_state=sup_state,
            spec=spec,
            jobs_index_dir=jobs_index_dir,
        )
        if spawn_error is not None:
            break
        if stop.get("kind") != "nudge":
            break
        res_status = str((tracker.result or {}).get("status", "")).upper()
        if res_status == "SUCCESS":
            break  # final result arrived just before the nudge kill landed
        drained_note = _drain_cancel_decisions(files, sup_state)
        if files.cancel.exists() or drained_note is not None:
            stop = {
                "kind": "cancel",
                "reason": _cancel_reason(files) or (f"Cancelled: {drained_note}" if drained_note else "Cancelled."),
                "nudge": None,
            }
            break
        nudge_info = stop.get("nudge") or {}
        nudge_by = str(nudge_info.get("by") or "coordinator")
        raw_idle = nudge_info.get("idle_seconds")
        nudge_idle = float(raw_idle) if raw_idle is not None else float(sup_state["stall_seconds"])
        nudge_act = str(nudge_info.get("activity") or tracker.last_activity())
        nudge_msg = nudge_info.get("message")
        resumes += 1
        if nudge_by == "backstop":
            sup_state["backstop_nudges"] += 1
        else:
            sup_state["backstop_nudges"] = 0
        next_conv = tracker.conversation_id or initial_resume_id
        if next_conv is not None:
            prompt_override = build_stall_resume_prompt(
                idle_seconds=nudge_idle,
                activity=nudge_act,
                prompt_file=files.prompt,
                by=nudge_by,
                supervisor_message=nudge_msg,
            )
        else:
            prompt_override = _build_no_conv_nudge_prompt(
                files.prompt,
                idle_seconds=nudge_idle,
                by=nudge_by,
                supervisor_message=nudge_msg,
            )
        _append_runner_log(
            files,
            f"resuming attempt #{resumes} after nudge by={nudge_by} idle={nudge_idle}s "
            f"conv={next_conv or 'none'} backstop_nudges={sup_state['backstop_nudges']}",
        )
        upd_fields: dict[str, Any] = {
            "resumes": resumes,
            "active_tool": None,
            "waiting_for": f"resuming after {nudge_by} nudge (resume #{resumes})",
        }
        if sup_state["stall_alert"] is not None:
            upd_fields["stall_alert"] = dict(sup_state["stall_alert"])
        if sup_state["last_stall"] is not None:
            upd_fields["last_stall"] = dict(sup_state["last_stall"])
        if sup_state["supervisor_log"]:
            upd_fields["supervisor_log"] = list(sup_state["supervisor_log"])
        try:
            sw.update(force=True, **upd_fields)
        except OSError:
            pass

    _drain_pending_decisions(files, sup_state, include_non_cancel=True)
    full_stderr, attempt_stderr = _read_stderr_slice(files.stderr, stderr_offset)
    if spawn_error is not None:
        prefix = f"Resume #{resumes}: " if resumes else ""
        status, error = JobStatus.FAILED, f"{prefix}{spawn_error}"
    else:
        status, error = _final_status(stop, tracker, attempt_stderr, returncode, files)

    report = extract_report(tracker.result) if status == JobStatus.SUCCESS and tracker.result else None
    verification = None
    if report is not None:
        try:
            sw.update(force=True, waiting_for="cross-checking the report (verification)")
        except OSError:
            pass
        verification = _verify(spec, rt, files, tracker, report)

    # Record known-good agy version and supersede earlier failed turns of this session before writing
    # the terminal status so any reader woken by `status == SUCCESS` immediately sees them on disk.
    if (status == JobStatus.SUCCESS
            and isinstance(verification, dict)
            and verification.get("ok") is True
            and agy_version):
        try:
            atomic_write_json(known_good_file, {
                "version": agy_version,
                "job_id": spec["job_id"],
                "at": _now(),
            })
        except OSError as exc:
            _append_runner_log(files, f"could not write {known_good_file}: {exc}")

    outcome = str(report.get("outcome") or "").strip().lower() if isinstance(report, dict) else ""
    if status == JobStatus.SUCCESS and outcome in SUCCEEDED_REPORT_OUTCOMES:
        try:
            superseded = _supersede_earlier_failures(spec, sw.data, jobs_index_dir)
            if superseded:
                _append_runner_log(files, f"auto-superseded {superseded} earlier failed job(s)")
        except Exception as exc:  # noqa: BLE001
            _append_runner_log(files, f"auto-supersede error: {type(exc).__name__}: {exc}")

    if (isinstance(sup_state["stall_alert"], dict)
            and sup_state["stall_alert"].get("state") in ("open", "acked")):
        final_al = dict(sup_state["stall_alert"])
        term_ep = _now()
        if status == JobStatus.SUCCESS:
            final_al["state"] = "cleared"
            final_al["cleared_at"] = term_ep
        elif status == JobStatus.CANCELLED:
            final_al["state"] = "cancelled"
            final_al["cancelled_at"] = term_ep
        elif status == JobStatus.STALLED:
            final_al["state"] = "stalled"
            final_al["stalled_at"] = term_ep
        else:
            final_al["state"] = "closed"
            final_al["closed_at"] = term_ep
        sup_state["stall_alert"] = final_al
        sup_state["last_stall"] = _compact_last_stall(final_al)

    commit_fields: dict[str, Any] = {
        "status": status.value,
        "error": error,
        "conversation_id": tracker.conversation_id,
        "tool_calls": tracker.tool_calls,
        "tool_errors": tracker.tool_errors,
        "recent_trace": list(tracker.trace),
        "launch_commands": tracker.launches[-10:],
        "returncode": returncode,
        "tokens": tracker.tokens,
        "brief": result_brief(report, verification),
        "resumes": resumes,
        "agy_version": agy_version,
        "stall_minutes": sup_state["stall_minutes"],
    }
    if sup_state.get("stall_minutes_changed_at") is not None:
        commit_fields["stall_minutes_changed_at"] = sup_state["stall_minutes_changed_at"]
    if sup_state["stall_alert"] is not None:
        commit_fields["stall_alert"] = dict(sup_state["stall_alert"])
    if sup_state["last_stall"] is not None:
        commit_fields["last_stall"] = dict(sup_state["last_stall"])
    if sup_state["supervisor_log"]:
        commit_fields["supervisor_log"] = list(sup_state["supervisor_log"])
    updated_cs = _refresh_claude_session_title(sw, spec, jobs_index_dir)
    if updated_cs is not None:
        commit_fields["claude_session"] = updated_cs
    sw.commit(spec, tracker, report, full_stderr, verification=verification, **commit_fields)

    if spec.get("session_key") and tracker.conversation_id:
        sessions.upsert(spec["session_key"], tracker.conversation_id, spec["model"], spec["workspace_dir"],
                        spec["job_id"], status.value, expected_conversation_id=initial_resume_id)


def _is_earlier_job(
    other_id: str,
    other_files: JobFiles,
    other_st: dict[str, Any],
    this_job_id: str,
    this_created_ns: Optional[int],
    this_created_at: float,
    this_started_at: float,
    other_spec: Optional[dict[str, Any]] = None,
) -> bool:
    if other_id == this_job_id:
        return False
    if this_created_ns is not None:
        spec_obj = other_spec if other_spec is not None else read_json(other_files.spec, default=None)
        if isinstance(spec_obj, dict) and spec_obj.get("created_ns") is not None:
            try:
                return int(spec_obj["created_ns"]) < this_created_ns
            except (TypeError, ValueError):
                pass
    other_created = float(other_st.get("created_at") or 0)
    if other_created and this_created_at and other_created != this_created_at:
        return other_created < this_created_at
    other_finished = float(other_st.get("finished_at") or 0)
    if other_finished and this_started_at and other_finished != this_started_at:
        return other_finished <= this_started_at
    return other_id < this_job_id


def _supersede_earlier_failures(spec: dict[str, Any], status_data: dict[str, Any],
                                jobs_index_dir: Path) -> int:
    """Write resolution.json (by='auto') to every earlier unresolved failed job with the same session_key."""
    session_key = spec.get("session_key")
    if not isinstance(session_key, str) or not session_key.strip():
        return 0
    this_id = str(spec["job_id"])
    raw_ns = spec.get("created_ns")
    try:
        this_created_ns: Optional[int] = int(raw_ns) if raw_ns is not None else None
    except (TypeError, ValueError):
        this_created_ns = None
    this_created_at = float(spec.get("created_at") or status_data.get("created_at") or 0)
    this_started_at = float(status_data.get("started_at") or 0)
    store = JobStore(jobs_index_dir)
    count = 0
    for other_id in store.all_ids():
        if other_id == this_id:
            continue
        try:
            other_dir = store.job_dir(other_id)
            if other_dir is None or not other_dir.is_dir():
                continue
            other_files = JobFiles(other_dir)
            if other_files.resolution.exists():
                continue
            other_st = read_status(other_files)
            other_spec: Optional[dict[str, Any]] = None
            other_key = other_st.get("session_key")
            if other_key is None and "session_key" not in other_st:
                loaded_spec = read_json(other_files.spec, default=None)
                if isinstance(loaded_spec, dict):
                    other_spec = loaded_spec
                    other_key = other_spec.get("session_key")
            if other_key != session_key:
                continue
            if not is_terminal_value(other_st.get("status")):
                continue  # never touch running or queued jobs
            if not is_failed_terminal_job(other_files, other_st):
                continue
            if not _is_earlier_job(other_id, other_files, other_st, this_id,
                                   this_created_ns, this_created_at, this_started_at,
                                   other_spec=other_spec):
                continue
            created = write_resolution(
                other_files,
                by="auto",
                superseded_by=this_id,
                note="superseded by a later successful turn of the same session",
                overwrite=False,
            )
            if created is not None:
                count += 1
        except OSError:
            continue
    return count


def _verify(spec: dict[str, Any], rt: dict[str, Any], files: JobFiles, tracker: StreamTracker,
            report: dict[str, Any]) -> dict[str, Any]:
    """Cross-check the report against the job's own stream and the servers; never raises. Launches found in
    scripts the agent wrote and ran are added to tracker.launches (they keep running after the job)."""
    try:
        ev = load_evidence(files.stream, fuse_name=str(rt.get("fuse_mcp_name") or "ztc-fuse"))
        for item in script_launches(ev):
            if item not in tracker.launches:
                tracker.launches.append(item)
        brief_text = files.prompt.read_text(encoding="utf-8", errors="replace") if files.prompt.exists() else ""
        return verify_report(
            report=report, ev=ev, job_id=spec["job_id"], read_only=bool(spec.get("read_only")),
            fuse_mode=str(spec.get("fuse_review") or ("required" if spec.get("require_fuse_review") else "off")),
            artifacts_dir=str(files.dir / "artifacts"), ssh_hosts=spec.get("ssh_hosts") or [],
            launches=[x for x in tracker.launches if not x.startswith("[script ")], gq_root=rt.get("gq_root"),
            remote=bool(rt.get("verify_remote", True)),
            workspace_dir=spec.get("workspace_dir"),
            rules_file=rt.get("rules_file"),
            brief_text=brief_text,
            write_scope=spec.get("write_scope"))
    except Exception as exc:  # noqa: BLE001
        msg = f"verification itself failed: {type(exc).__name__}: {str(exc)[:150]}"
        return {
            "ok": None,
            "flags": [msg],
            "flag_details": [{"code": "verification_error", "severity": "blocking", "text": msg}],
            "flags_blocking": 1,
            "flags_info": 0,
            "checked": {},
        }


_STOP_STATUS = {
    "cancel": JobStatus.CANCELLED,
    "stall": JobStatus.STALLED,
    "timeout": JobStatus.TIMEOUT,
    "breaker": JobStatus.CIRCUIT_BROKEN,
    "config": JobStatus.FAILED,
}


def _final_status(stop: dict[str, Any], tracker: StreamTracker, stderr_text: str,
                  returncode: Optional[int], files: JobFiles) -> tuple[JobStatus, Optional[str]]:
    kind, reason = stop.get("kind"), stop.get("reason")
    result = tracker.result or {}
    result_status = str(result.get("status", "")).upper()
    if result_status == "SUCCESS" and kind in (None, "cancel", "nudge", "stall", "timeout"):
        return JobStatus.SUCCESS, None  # the work finished before the stop landed: keep the report
    if kind == "cancel":
        return JobStatus.CANCELLED, reason
    if kind == "config":
        return JobStatus.FAILED, f"Configuration problem: {reason}"
    if kind == "breaker":
        return JobStatus.CIRCUIT_BROKEN, (f"Circuit breaker: {reason}. agy was stopped; see "
                                          f"{files.stream.as_posix()}. Resume the session with a corrected "
                                          "brief or diagnose first.")
    if kind == "stall":
        return JobStatus.STALLED, reason
    if kind == "timeout":
        return JobStatus.TIMEOUT, reason
    # classify on error channels only: the agent's own text may discuss quotas or OAuth
    err_text = " ".join(str(x) for x in (result.get("error"), stderr_text, " ".join(tracker.step_errors)) if x)
    classified = classify_failure(err_text)
    if classified:
        return classified
    if "TIMEOUT" in result_status or "DEADLINE" in result_status:
        return JobStatus.TIMEOUT, f"agy reported timeout status ({result_status})."
    detail = (str(result.get("error") or "").strip() or (tracker.step_errors[-1] if tracker.step_errors else "")
              or stderr_text[-500:].strip() or f"agy exited with code {returncode} without a SUCCESS result.")
    return JobStatus.FAILED, f"agy failed: {detail}"


def write_full_result(files: JobFiles, spec: dict[str, Any], status: dict[str, Any],
                      tracker: Optional[StreamTracker], report: Optional[dict[str, Any]],
                      stderr_text: str = "", verification: Optional[dict[str, Any]] = None) -> None:
    """Final payload. Top-level keys are ordered by importance for the coordinator (truncation keeps
    job_id/status/full_result_file/job_dir and drops low-value keys first)."""
    result = (tracker.result if tracker else None) or {}
    launches = (tracker.launches if tracker else None) or status.get("launch_commands") or []
    payload: dict[str, Any] = {
        "job_id": spec.get("job_id") or status.get("job_id"),
        "status": status.get("status"),
        "title": spec.get("task_title") or status.get("title"),
        "model": spec.get("model") or status.get("model"),
        "session_key": spec.get("session_key"),
        "conversation_id": status.get("conversation_id"),
    }
    if isinstance(spec.get("write_scope"), list):
        payload["write_scope"] = list(spec["write_scope"])
    sm = status.get("stall_minutes") if status.get("stall_minutes") is not None else spec.get("stall_minutes")
    if isinstance(sm, (int, float)) and not isinstance(sm, bool) and math.isfinite(float(sm)):
        payload["stall_minutes"] = float(sm)
    if status.get("stall_minutes_changed_at") is not None:
        payload["stall_minutes_changed_at"] = status["stall_minutes_changed_at"]
    cs = status.get("claude_session")
    if not (isinstance(cs, dict) and cs.get("session_id")):
        cs = spec.get("claude_session")
    if isinstance(cs, dict) and cs.get("session_id"):
        payload["claude_session"] = cs
    if verification is not None:
        payload["verification"] = verification  # supervisor's cross-checks: read flags before the report
    if report is not None:
        payload["report"] = report
    else:
        payload["error"] = status.get("error")
    if launches:
        payload["launch_commands"] = launches  # long-lived work started by the agent: check it even on failure
    payload["elapsed_seconds"] = _elapsed(status)
    payload["tool_calls"] = status.get("tool_calls", 0)
    if "resumes" in status:
        payload["resumes"] = int(status.get("resumes") or 0)
    if status.get("last_stall") is not None:
        payload["last_stall"] = status["last_stall"]
    if status.get("supervisor_log"):
        payload["supervisor_log"] = status["supervisor_log"]
    if status.get("agy_version") is not None:
        payload["agy_version"] = status["agy_version"]
    if report is None:
        payload["recent_trace"] = status.get("recent_trace") or []
        if tracker and tracker.last_text:
            payload["last_agent_text"] = tracker.last_text[-800:]
        if stderr_text.strip():
            payload["stderr_tail"] = stderr_text[-800:]
    payload["tool_errors"] = status.get("tool_errors", 0)
    payload["resumed_conversation_id"] = status.get("resumed_conversation_id")
    payload["usage"] = result.get("usage")
    if tracker and tracker.history:
        payload["tool_history"] = tracker.history  # full list; dropped from the compact view first
    payload["job_dir"] = str(files.dir)
    payload["full_result_file"] = str(files.full_result)
    atomic_write_json(files.full_result, payload)


def _elapsed(status: dict[str, Any]) -> Optional[float]:
    start = status.get("started_at") or status.get("created_at")
    end = status.get("finished_at") or time.time()
    return round(end - start, 1) if start else None


def main(argv: Optional[list[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) != 1:
        print("usage: python -m ztc_workfusion.runner <job_dir>", file=sys.stderr)
        return 2
    files = JobFiles(Path(argv[0]))
    lock = FileLock(files.runner_lock)
    if not lock.acquire(timeout=10.0):
        return 3  # another runner owns this job
    log_fh = open(files.runner_log, "a", encoding="utf-8")
    try:
        log_fh.write(f"{utc_timestamp()} runner pid={os.getpid()} start\n")
        log_fh.flush()
        run_job(files.dir)
        return 0
    except BaseException as exc:  # always leave a terminal status behind
        log_fh.write(traceback.format_exc())
        st = read_status(files)
        if not is_terminal_value(st.get("status")):
            st.update(status=JobStatus.FAILED.value, finished_at=_now(),
                      error=f"Runner crashed: {type(exc).__name__}: {exc}")
            spec = read_json(files.spec) or {"job_id": st.get("job_id")}
            try:
                write_full_result(files, spec, st, None, None)
            except Exception:
                pass
            write_status(files, st)
        return 1
    finally:
        log_fh.write(f"{utc_timestamp()} runner exit\n")
        log_fh.close()
        lock.release()


if __name__ == "__main__":
    raise SystemExit(main())
