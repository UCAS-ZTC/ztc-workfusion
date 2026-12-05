"""Detached per-job runner: `python -m ztc_workfusion.runner <job_dir>`.

Runs independently of the MCP server process, so a job survives MCP restarts (new Claude Code
session, reconnect) and its result stays readable from disk. Steps:
  1. hold <job_dir>/runner.lock for the whole lifetime (liveness signal);
  2. wait for the session lock (same session_key = one turn at a time) and a concurrency slot;
  3. resolve the conversation to resume *now* (so a queued follow-up resumes its predecessor);
  4. run agy, parse stream-json, enforce cancel / tool-call / failure / wall-clock limits;
  5. write full_result.json and the terminal status, update the session map.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any, Optional

from .agy_runner import (StreamTracker, build_agy_command, build_clean_worker_env, classify_failure,
                         extract_report)
from .fsutil import FileLock, atomic_write_json, read_json
from .jobstore import (JobFiles, pending_predecessor, read_status, session_queue_entry, session_slug,
                       write_status)
from .models import JobStatus, is_terminal_value
from .process_utils import (CREATE_SUSPENDED, KillOnCloseJob, kill_process_tree, process_identity,
                            resume_process)
from .session_store import SessionStore
from .verify import load_evidence, script_launches, verify_report


def _now() -> float:
    return round(time.time(), 2)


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
    slots = [FileLock(locks_dir / f"slot_{i}.lock") for i in range(int(rt["max_concurrent_jobs"]))]
    while True:
        for slot in slots:
            if slot.try_acquire():
                return session_lock, slot, False
        if files.cancel.exists():
            if session_lock:
                session_lock.release()
            return None, None, True
        sw.update(waiting_for=f"a free slot (max {rt['max_concurrent_jobs']} concurrent agy jobs)")
        time.sleep(0.5)


def _spawn_agy(cmd: list[str], cwd: str, stderr_fh: Any) -> subprocess.Popen:
    kwargs: dict[str, Any] = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.PIPE,
        "stderr": stderr_fh,
        "cwd": cwd,
        "env": build_clean_worker_env(),
    }
    if os.name == "nt":  # suspended until it is inside the kill-on-close job (see _execute)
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


def _execute(spec: dict[str, Any], files: JobFiles, sw: StatusWriter, rt: dict[str, Any]) -> None:
    sessions = SessionStore(Path(rt["sessions_file"]), Path(rt["locks_dir"]) / "sessions.lock")
    resume_id = sessions.get_conversation_id(spec.get("session_key"))
    workspace = Path(spec["workspace_dir"])
    cmd = build_agy_command(
        agy_argv=list(rt["agy_argv"]), prompt_file=files.prompt, model=spec["model"],
        workspace_dir=workspace, job_dir=files.dir, timeout_minutes=int(spec["timeout_minutes"]),
        schema_path=Path(rt["schema_path"]), settings_path=Path(rt["settings_path"]),
        disable_slash_commands=bool(rt["disable_slash_commands"]), skip_permissions=bool(rt["skip_permissions"]),
        resume_conversation_id=resume_id,
    )
    tracker = StreamTracker(int(rt["max_tool_calls"]), int(rt["max_consecutive_failures"]),
                            fuse_name=str(rt.get("fuse_mcp_name") or "ztc-fuse"))
    job = KillOnCloseJob()  # agy and everything it spawns die with this runner, whatever happens
    stop: dict[str, Optional[str]] = {"kind": None, "reason": None}
    proc: Optional[subprocess.Popen] = None
    done = threading.Event()
    try:
        with open(files.stderr, "wb") as stderr_fh:
            try:
                proc = _spawn_agy(cmd, str(workspace), stderr_fh)
            except OSError as exc:
                sw.commit(spec, tracker, None, status=JobStatus.FAILED.value,
                          error=f"Could not start agy ({cmd[0]}): {exc}")
                return
            in_job = job.assign(proc.pid)
            if os.name == "nt" and not resume_process(proc):
                kill_process_tree(proc.pid)
                proc.wait()
                sw.commit(spec, tracker, None, status=JobStatus.FAILED.value,
                          error="Could not resume the suspended agy process.")
                return
            sw.update(force=True, status=JobStatus.RUNNING.value, started_at=_now(), waiting_for=None,
                      agy_pid=proc.pid, agy_identity=process_identity(proc.pid), agy_in_job_object=in_job,
                      resumed_conversation_id=resume_id)
            wall_limit = int(spec["timeout_minutes"]) * 60 + 120
            t0 = time.monotonic()
            running = proc

            def kill_all() -> None:
                job.terminate()
                kill_process_tree(running.pid)

            def request_stop(kind: str, reason: str) -> None:
                if stop["kind"] is None:
                    stop["kind"], stop["reason"] = kind, reason
                    kill_all()

            stop_t: dict[str, float] = {}

            def watchdog() -> None:
                ticks = 0
                while not done.wait(1.0):
                    ticks += 1
                    if stop["kind"] is not None:
                        stop_t.setdefault("t", time.monotonic())
                        if running.poll() is not None and time.monotonic() - stop_t["t"] > 30:
                            # agy is gone but stdout never closed (an escaped holder): finish from here
                            try:
                                sw.commit(spec, tracker, None, status=_STOP_STATUS[stop["kind"]].value,
                                          error=f"{stop['reason']} (stdout stayed open after agy exited)")
                            finally:
                                job.close()
                                os._exit(1)
                    if stop["kind"] is None:
                        if files.cancel.exists():
                            request_stop("cancel", _cancel_reason(files) or "Cancelled.")
                        elif time.monotonic() - t0 > wall_limit:
                            request_stop("timeout", f"Wall-clock limit {wall_limit}s exceeded.")
                    elif ticks % 10 == 0 and running.poll() is None:
                        kill_all()  # the first kill did not take: retry
                    if ticks % 10 == 0:
                        try:
                            sw.update(force=True)  # heartbeat
                        except OSError:
                            pass

            threading.Thread(target=watchdog, name="watchdog", daemon=True).start()
            assert proc.stdout is not None
            with open(files.stream, "w", encoding="utf-8", newline="\n") as stream_fh:
                for raw in iter(proc.stdout.readline, b""):
                    line = raw.decode("utf-8", errors="replace").strip()
                    if not line:
                        continue
                    stream_fh.write(line + "\n")
                    stream_fh.flush()
                    if stop["kind"] is not None:
                        continue  # stopping: keep the raw log, stop counting
                    try:
                        ev = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(ev, dict):
                        continue
                    breaker = tracker.feed(ev)
                    sw.update(conversation_id=tracker.conversation_id, tool_calls=tracker.tool_calls,
                              tool_errors=tracker.tool_errors, active_tool=tracker.active_tool,
                              recent_trace=list(tracker.trace), launch_commands=tracker.launches[-10:],
                              tokens=tracker.tokens)
                    if breaker:
                        request_stop("config" if tracker.config_problem else "breaker", breaker)
            proc.wait()
    finally:
        done.set()
        if proc is not None and proc.poll() is None:
            job.terminate()
            kill_process_tree(proc.pid)
        job.close()  # KILL_ON_JOB_CLOSE also removes pwsh/ssh children left behind by a finished agy

    stderr_text = files.stderr.read_text(encoding="utf-8", errors="replace") if files.stderr.exists() else ""
    status, error = _final_status(stop, tracker, stderr_text, proc.returncode, files)
    report = extract_report(tracker.result) if status == JobStatus.SUCCESS and tracker.result else None
    verification = None
    if report is not None:
        try:
            sw.update(force=True, waiting_for="cross-checking the report (verification)")
        except OSError:
            pass
        verification = _verify(spec, rt, files, tracker, report)
    sw.commit(spec, tracker, report, stderr_text, verification=verification, status=status.value, error=error,
              conversation_id=tracker.conversation_id, tool_calls=tracker.tool_calls,
              tool_errors=tracker.tool_errors, recent_trace=list(tracker.trace),
              launch_commands=tracker.launches[-10:], returncode=proc.returncode, tokens=tracker.tokens,
              brief=result_brief(report, verification))

    if spec.get("session_key") and tracker.conversation_id:
        sessions.upsert(spec["session_key"], tracker.conversation_id, spec["model"], spec["workspace_dir"],
                        spec["job_id"], status.value, expected_conversation_id=resume_id)


def _verify(spec: dict[str, Any], rt: dict[str, Any], files: JobFiles, tracker: StreamTracker,
            report: dict[str, Any]) -> dict[str, Any]:
    """Cross-check the report against the job's own stream and the servers; never raises. Launches found in
    scripts the agent wrote and ran are added to tracker.launches (they keep running after the job)."""
    try:
        ev = load_evidence(files.stream, fuse_name=str(rt.get("fuse_mcp_name") or "ztc-fuse"))
        for item in script_launches(ev):
            if item not in tracker.launches:
                tracker.launches.append(item)
        return verify_report(
            report=report, ev=ev, job_id=spec["job_id"], read_only=bool(spec.get("read_only")),
            fuse_mode=str(spec.get("fuse_review") or ("required" if spec.get("require_fuse_review") else "off")),
            artifacts_dir=str(files.dir / "artifacts"), ssh_hosts=spec.get("ssh_hosts") or [],
            launches=[x for x in tracker.launches if not x.startswith("[script ")], gq_root=rt.get("gq_root"),
            remote=bool(rt.get("verify_remote", True)))
    except Exception as exc:  # noqa: BLE001
        return {"ok": None, "flags": [f"verification itself failed: {type(exc).__name__}: {str(exc)[:150]}"],
                "checked": {}}


_STOP_STATUS = {"cancel": JobStatus.CANCELLED, "timeout": JobStatus.TIMEOUT, "breaker": JobStatus.CIRCUIT_BROKEN,
                "config": JobStatus.FAILED}


def _final_status(stop: dict[str, Optional[str]], tracker: StreamTracker, stderr_text: str,
                  returncode: Optional[int], files: JobFiles) -> tuple[JobStatus, Optional[str]]:
    kind, reason = stop["kind"], stop["reason"]
    result = tracker.result or {}
    result_status = str(result.get("status", "")).upper()
    if result_status == "SUCCESS" and kind in (None, "cancel", "timeout"):
        return JobStatus.SUCCESS, None  # the work finished before the stop landed: keep the report
    if kind == "cancel":
        return JobStatus.CANCELLED, reason
    if kind == "config":
        return JobStatus.FAILED, f"Configuration problem: {reason}"
    if kind == "breaker":
        return JobStatus.CIRCUIT_BROKEN, (f"Circuit breaker: {reason}. agy was stopped; see "
                                          f"{files.stream.as_posix()}. Resume the session with a corrected "
                                          "brief or diagnose first.")
    if kind == "timeout":
        return JobStatus.TIMEOUT, reason
    # classify on error channels only: the agent's own text may discuss quotas or OAuth
    err_text = " ".join(str(x) for x in (result.get("error"), stderr_text, " ".join(tracker.step_errors)) if x)
    classified = classify_failure(err_text)
    if classified:
        return classified
    if "TIMEOUT" in result_status or "DEADLINE" in result_status:
        return JobStatus.TIMEOUT, f"agy print-timeout reached (status {result_status})."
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
        log_fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} runner pid={os.getpid()} start\n")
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
        log_fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} runner exit\n")
        log_fh.close()
        lock.release()


if __name__ == "__main__":
    raise SystemExit(main())
