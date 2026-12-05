"""Detached per-job runner: `python -m ztc_workfusion.runner <job_dir>`.

Runs independently of the MCP server process, so a job survives MCP restarts (new Claude Code
session, reconnect) and its result stays readable from disk. Steps:
  1. hold <job_dir>/runner.lock for the whole lifetime (liveness signal);
  2. wait for the session lock (same session_key = one turn at a time) and a concurrency slot;
  3. resolve the conversation to resume *now* (so a queued follow-up resumes its predecessor);
  4. run agy, parse stream-json, enforce cancel / tool-call / failure / stall watchdog limits
     (auto-resuming the same conversation up to MAX_STALL_AUTO_RESUMES times on stall);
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

from .agy_runner import (StreamTracker, build_agy_command, build_clean_worker_env,
                         build_stall_resume_prompt, classify_failure, extract_report,
                         probe_agy_version)
from .config import (AGY_DEFAULT_MCP_TIMEOUT_S, DEFAULT_AGY_MCP_CONFIG, DEFAULT_STALL_SECONDS,
                     MAX_CONCURRENT_CAP, MAX_STALL_AUTO_RESUMES, MCP_STALL_GRACE_S,
                     mcp_timeout_from_servers, read_mcp_servers)
from .fsutil import FileLock, atomic_write_json, read_json
from .jobstore import (SUCCEEDED_REPORT_OUTCOMES, JobFiles, JobStore, is_failed_terminal_job,
                       pending_predecessor, read_status, session_queue_entry, session_slug,
                       utc_timestamp, write_resolution, write_status)
from .models import JobStatus, is_terminal_value
from .process_utils import (CREATE_SUSPENDED, KillOnCloseJob, kill_process_tree, process_identity,
                            resume_process)
from .session_store import SessionStore
from .verify import load_evidence, script_launches, verify_report

_VERSION_CACHE: dict[tuple[str, ...], Optional[str]] = {}
_VERSION_LOCK = threading.Lock()
# Cap how long agy_cli.log `:streamGenerateContent` lines alone (with zero stdout) can extend progress,
# preventing an infinite HTTP 429/503 retry loop from masking a hang forever (3 * 10 min = 30 min default).
_LOG_ONLY_PROGRESS_MULT: float = 3.0
# Seconds to wait after agy exits if an escaped descendant keeps stdout open.
_ORPHAN_PIPE_GRACE_S: float = 30.0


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
    return {
        "outcome": report.get("outcome"),
        "summary": str(report.get("summary") or "")[:240],
        "verification_ok": verification.get("ok") if isinstance(verification, dict) else None,
        "flags": len(flags),
        "first_flag": str(flags[0])[:200] if flags else None,
        "needs_decision": len(report.get("needs_decision") or []),
        "open_issues": len(report.get("open_issues") or []),
        "server_jobs": [str(j.get("id")) for j in (report.get("server_jobs") or []) if isinstance(j, dict)][:6],
    }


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
    entry = _queue_entry(spec)
    if entry is not None:
        key = spec["session_key"]
        while True:
            if files.cancel.exists():
                return None, None, True
            before = pending_predecessor(entry)
            if before is None:
                break
            sw.update(waiting_for=f"session '{key}': earlier turn {before} not finished")
            time.sleep(0.5)
        session_lock = FileLock(locks_dir / f"session_{session_slug(key)}.lock")
        while not session_lock.try_acquire():
            if files.cancel.exists():
                return None, None, True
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
            sw.commit(spec, None, None, status=JobStatus.CANCELLED.value,
                      error=_cancel_reason(files) or "Cancelled before start.")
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


def _run_attempt(
    *,
    cmd: list[str],
    workspace: Path,
    files: JobFiles,
    sw: StatusWriter,
    tracker: StreamTracker,
    stall_seconds: float,
    agy_mcp_config: Path,
    attempt_index: int,
    initial_resume_id: Optional[str],
    agy_version: Optional[str],
) -> tuple[dict[str, Any], Optional[int], Optional[str]]:
    """Run one agy process invocation inside its own Windows Job object with a stall watchdog.

    Returns (stop_dict, returncode, spawn_error_or_none).
    """
    job = KillOnCloseJob()  # agy and everything it spawns die with this attempt / runner
    state_lock = threading.Lock()
    kill_lock = threading.Lock()
    stop: dict[str, Any] = {"kind": None, "reason": None, "stall": None}
    proc: Optional[subprocess.Popen] = None
    done = threading.Event()
    wd_thread: Optional[threading.Thread] = None
    reader_thread: Optional[threading.Thread] = None
    eof_seen = False

    tracker.begin_attempt()
    # Per-attempt tailer and MCP config snapshot: avoids sharing mutable tailer state with an
    # earlier watchdog thread and matches the registry agy loaded at launch.
    tailer = AgyLogTailer(files.agy_log)
    mcp_servers = read_mcp_servers(agy_mcp_config)
    log_only_cap = stall_seconds * _LOG_ONLY_PROGRESS_MULT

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
            prog: dict[str, Any] = {
                "mono": start_mono,
                "stdout_mono": start_mono,
                "epoch": start_epoch,
                "saw_log": False,
                "has_tool_or_trace": bool(tracker.trace),
                "activity": tracker.last_activity(saw_log_progress=False),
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
            }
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

            tick = min(1.0, max(0.1, stall_seconds / 4.0))

            def watchdog() -> None:
                last_hb = time.monotonic()
                last_kill = 0.0
                while not done.wait(tick):
                    try:
                        now = time.monotonic()
                        with state_lock:
                            cur_kind = stop["kind"]
                        if cur_kind is not None:
                            if running.poll() is None and now - last_kill >= 10.0:
                                last_kill = now
                                kill_all()  # the first kill did not take: retry
                        elif files.cancel.exists():
                            last_kill = now
                            request_stop("cancel", _cancel_reason(files) or "Cancelled.")
                        else:
                            log_prog = tailer.poll_progress()
                            log_epoch: Optional[float] = None
                            stall_to_publish: Optional[dict[str, Any]] = None
                            need_kill = False
                            now_after = time.monotonic()
                            with state_lock:
                                if stop["kind"] is None:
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
                                    else:
                                        deadline = stall_deadline(
                                            prog["mono"], stall_seconds,
                                            (entry[2] for entry in mcp_starts.values()),
                                        )
                                        if now_after >= deadline:
                                            idle_s = round(now_after - prog["mono"], 1)
                                            activity = str(prog["activity"])
                                            stall_info = {
                                                "at": _now(),
                                                "idle_seconds": idle_s,
                                                "activity": activity,
                                            }
                                            stop["kind"] = "stall"
                                            stop["reason"] = (
                                                f"No progress for {idle_s:.1f}s (stall limit {stall_seconds:g}s). "
                                                f"Last activity: {activity}"
                                            )
                                            stop["stall"] = stall_info
                                            stall_to_publish = stall_info
                                            need_kill = True
                            if log_epoch is not None and not done.is_set():
                                try:
                                    sw.update(last_progress_at=log_epoch)
                                except OSError:
                                    pass
                            if stall_to_publish is not None and not done.is_set():
                                try:
                                    sw.update(force=True, last_stall=stall_to_publish)
                                except OSError:
                                    pass
                            if need_kill:
                                last_kill = now_after
                                kill_all()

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
                    with state_lock:
                        cur_stop = stop["kind"]
                        if cur_stop is None:
                            prog["mono"] = now_mono
                            prog["stdout_mono"] = now_mono
                            prog["epoch"] = now_epoch
                    if cur_stop is not None:
                        # Stopping: keep raw stream, stop counting tools (preserves breaker threshold);
                        # still salvage a late `result` event after a stall/cancel stop.
                        if cur_stop in ("stall", "cancel") and tracker.result is None:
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
    try:
        stall_seconds = float(raw_stall) if raw_stall is not None else float(DEFAULT_STALL_SECONDS)
    except (TypeError, ValueError):
        stall_seconds = float(DEFAULT_STALL_SECONDS)
    if not math.isfinite(stall_seconds) or stall_seconds <= 0:
        stall_seconds = float(DEFAULT_STALL_SECONDS)
    state_dir = Path(rt["state_dir"]) if rt.get("state_dir") else Path(rt["sessions_file"]).parent
    jobs_index_dir = Path(rt["jobs_index_dir"]) if rt.get("jobs_index_dir") else (state_dir / "jobs")
    known_good_file = Path(rt["known_good_file"]) if rt.get("known_good_file") else (state_dir / "agy_known_good.json")
    servers = read_mcp_servers(agy_mcp_config) or {}

    tracker = StreamTracker(
        int(rt["max_tool_calls"]),
        int(rt["max_consecutive_failures"]),
        fuse_name=str(rt.get("fuse_mcp_name") or "ztc-fuse"),
        known_mcp_servers=servers.keys(),
    )

    resumes = 0
    stalls = 0
    last_stall: Optional[dict[str, Any]] = None
    prompt_override: Optional[str] = None
    stop: dict[str, Any] = {"kind": None, "reason": None, "stall": None}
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
            agy_mcp_config=agy_mcp_config,
            attempt_index=resumes,
            initial_resume_id=initial_resume_id,
            agy_version=agy_version,
        )
        if spawn_error is not None:
            break
        if stop.get("kind") != "stall":
            break
        res_status = str((tracker.result or {}).get("status", "")).upper()
        if res_status == "SUCCESS":
            break  # final result arrived just before the stall kill landed
        if files.cancel.exists():
            stop = {"kind": "cancel", "reason": _cancel_reason(files) or "Cancelled.", "stall": stop.get("stall")}
            break
        stalls += 1
        last_stall = stop.get("stall") or {
            "at": _now(),
            "idle_seconds": round(stall_seconds, 1),
            "activity": tracker.last_activity(),
        }
        _append_runner_log(
            files,
            f"stall #{stalls} idle={last_stall['idle_seconds']}s activity={last_stall['activity']!r} "
            f"conv={tracker.conversation_id or initial_resume_id or 'none'}",
        )
        if resumes >= MAX_STALL_AUTO_RESUMES:
            stop["reason"] = (
                f"Stalled {stalls} times (max {MAX_STALL_AUTO_RESUMES} auto-resumes exhausted); "
                f"last stall after {last_stall['idle_seconds']}s without progress. "
                f"Last activity: {last_stall['activity']}. See {files.stream.as_posix()}."
            )
            break
        resumes += 1
        next_conv = tracker.conversation_id or initial_resume_id
        # If agy stalled before `init` on a brand-new conversation, resend the original prompt.
        prompt_override = (
            build_stall_resume_prompt(
                idle_seconds=float(last_stall["idle_seconds"]),
                activity=str(last_stall["activity"]),
                prompt_file=files.prompt,
                resume_index=resumes,
                max_resumes=MAX_STALL_AUTO_RESUMES,
            )
            if next_conv is not None
            else None
        )
        _append_runner_log(files, f"auto-resume {resumes}/{MAX_STALL_AUTO_RESUMES}")
        try:
            sw.update(force=True, resumes=resumes, last_stall=last_stall, active_tool=None,
                      waiting_for=f"auto-resuming after stall ({resumes}/{MAX_STALL_AUTO_RESUMES})")
        except OSError:
            pass

    full_stderr, attempt_stderr = _read_stderr_slice(files.stderr, stderr_offset)
    if spawn_error is not None:
        prefix = f"Auto-resume {resumes}/{MAX_STALL_AUTO_RESUMES}: " if resumes else ""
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
    }
    if last_stall is not None:
        commit_fields["last_stall"] = last_stall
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
            brief_text=brief_text)
    except Exception as exc:  # noqa: BLE001
        return {"ok": None, "flags": [f"verification itself failed: {type(exc).__name__}: {str(exc)[:150]}"],
                "checked": {}}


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
    if result_status == "SUCCESS" and kind in (None, "cancel", "stall", "timeout"):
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
