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
import random
import re
import shutil
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any, Iterable, Optional

import ztc_workfusion
from . import claude_origin
from .agy_runner import (AGY_404_RETRY_NOTE, StreamTracker, build_agy_command, build_clean_worker_env,
                         build_effective_agy_settings, build_stall_resume_prompt, classify_failure,
                         default_agy_prompt, extract_report, is_agy_404_not_found, probe_agy_version)
from .codex_exec import account_lock_path, describe_lock_owner, try_account_lock
from .codex_runner import (CODEX_SCRUBBED_ENV_NAMES, CodexEventTranslator, build_codex_command,
                           build_fuse_overrides, build_handover_document, codex_extra_env,
                           compose_codex_input, extract_hard_rules, is_codex_thread_id,
                           probe_codex_version)
from .colab import (ColabWatchdog, config_from_runner_rt, fetch_colab_wake_snapshots,
                    job_colab_runtimes_summary, job_cu_spent, job_has_active_runtimes,
                    owned_sessions_for_job, probe_colab_session_conditions, reap_job_runtimes,
                    remaining_budget_hours_for_job, touch_job_runtimes_activity)
from .config import (AGY_DEFAULT_MCP_TIMEOUT_S, ALLOWED_MODELS, BACKSTOP_CPU_THRESHOLD_S,
                     BACKSTOP_CPU_WINDOW_S, BACKSTOP_MAX_NUDGES, COLAB_WORKER_STRIP_PREFIXES,
                     DEFAULT_AGY_404_RETRIES, DEFAULT_AGY_404_RETRY_DELAY_S, DEFAULT_AGY_MCP_CONFIG,
                     DEFAULT_MAX_CONTINUES, DEFAULT_QUOTA_MAX_HOURS, DEFAULT_QUOTA_POLL_SEC,
                     DEFAULT_QUOTA_RESUME_GAP_SEC, DEFAULT_STALL_SECONDS,
                     DEFAULT_UNATTENDED_SECONDS, MAX_AGY_404_RETRIES, MAX_CONCURRENT_CAP,
                     MAX_CONTINUES_CAP, MAX_QUOTA_MAX_HOURS,
                     MAX_STALL_MINUTES, MCP_STALL_GRACE_S, allowed_slot_indices,
                     effective_reserved_slots, effective_unattended_seconds,
                     mcp_timeout_from_servers, normalize_priority_safe, read_mcp_servers)
from .diagnostics import ProcessActivityTracker, collect_diagnostics
from .engines import (DEFAULT_CODEX_MAX_CONCURRENT, DEFAULT_GEMINI_WEB_MAX_CONCURRENT, ENGINE_AGY, ENGINE_CODEX,
                      ENGINE_GEMINI_WEB, MAX_CODEX_CONCURRENT_CAP, MAX_GEMINI_WEB_CONCURRENT_CAP,
                      RECOMMENDED_CODEX_MODEL, codex_model_allowed, engine_for_runtime, gemini_web_model_allowed,
                      normalize_attempts, parse_codex_models, uses_codex_protocol)
from .gemini_web_runner import (DEFAULT_GWB_BASE_URL, build_gemini_web_command, gemini_web_env)
from .fsutil import FileLock, atomic_write_json, read_json
from .jobstore import (FAILED_REPORT_OUTCOMES, SUCCEEDED_REPORT_OUTCOMES, SUPERVISOR_ACTIONS,
                       JobFiles, JobStore, append_supervisor_decision, has_active_park_state,
                       is_clean_success, is_failed_terminal_job, job_effectively_parked,
                       pending_predecessor, read_status, read_supervisor_decisions,
                       resolve_job_conversation_id, session_queue_entry, session_slug,
                       utc_timestamp, write_resolution, write_status)
from .models import JobStatus, is_terminal_value
from .notes_inbox import append_notes_suggestions
from .park import (MIN_POLL_SECONDS, build_park_resume_document, build_park_resume_pointer_prompt,
                   poll_wait_for, probe_host_conditions, summarize_wait_for, validate_park_request)
from .process_utils import (CREATE_SUSPENDED, KillOnCloseJob, kill_process_tree, process_identity,
                            resume_process, sample_job_processes)
from .quota import (MAX_QUOTA_BACKOFF_S, MAX_QUOTA_CONTRADICTIONS, MAX_QUOTA_RESUMES_PER_ATTEMPT,
                    QUOTA_CONTRADICTION_WINDOW_S, QUOTA_PROGRESS_RESET_S,
                    build_continue_pointer_prompt, build_conv_lost_recovery_document,
                    build_quota_resume_document, build_quota_resume_pointer_prompt,
                    cached_probe_agy_usage, codex_backoff_seconds, format_quota_summary,
                    model_usage_group, parse_codex_reset_epoch, parse_quota_reset_epoch, probe_agy_usage,
                    quota_gate_remaining, read_codex_quota_state, record_codex_quota_event, redact_emails,
                    try_claim_quota_resume_gate)
from .server_registry import is_version_older
from .session_store import SessionStore, session_conversations, session_engine
from .verify import load_evidence, script_launches, verify_report
from .workstreams import update_workstream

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
# Indirection so tests can monkeypatch process CPU sampling / remote park / quota probing cleanly.
_sample_job_processes = sample_job_processes
_probe_park_host = probe_host_conditions
_probe_park_colab = probe_colab_session_conditions
_probe_agy_usage = probe_agy_usage
_probe_codex_version = probe_codex_version
_SAFE_PROMPT_FILENAME_RE = re.compile(
    r"^(?:prompt\.md|continue_\d+\.md|park_resume_\d+\.md|quota_resume_\d+\.md|conv_lost_recovery\.md|handover_\d+\.md)$"
)
# Pause before automatic in-place retry on agy's transient 404 NOT_FOUND transport error (monkeypatchable in tests).
_AGY_404_RETRY_DELAY_S: float = DEFAULT_AGY_404_RETRY_DELAY_S
# A codex turn that fails with an auth error is retried once after this jittered delay (a ChatGPT token refresh
# by another codex process on the shared login can briefly invalidate the token this process read).
_CODEX_AUTH_RETRY_DELAY_S: tuple[float, float] = (30.0, 90.0)
_CODEX_INPUT_FILE = "codex_input.md"
_CODEX_EVENTS_FILE = "codex_events.ndjson"
_MAX_ENGINE_SWITCH_LOG = 20
_PARK_TICK_SLICE_S: float = 0.5
_PARK_MAX_CONSEC_TICK_ERRORS: int = 20
_PARK_MAX_ERROR_WINDOW_S: float = 300.0
_CONV_LOST_RE = re.compile(
    r"conversation\s+(?:not\s+found|missing|expired|does\s+not\s+exist)|"
    r"(?:unknown|invalid|no\s+such)\s+conversation|"
    r"thread[\s_]+not[\s_]+found|no\s+(?:saved\s+)?(?:session|thread|rollout)s?\s+(?:file\s+)?found|"
    r"session\s+(?:id\s+)?not\s+found",
    re.IGNORECASE,
)
_MODEL_SWITCH_ERR_RE = re.compile(
    r"(?:cannot|can't|unable\s+to|unsupported|not\s+allowed|refus\w*|disallowed).{0,50}"
    r"(?:switch|chang\w*|overrid\w*|different).{0,25}model"
    r"|model.{0,40}(?:cannot\s+be\s+changed|must\s+match|incompatible\s+with|locked\s+to|fixed\s+for).{0,40}"
    r"(?:conversation|session|resume)"
    r"|(?:cannot|unable\s+to)\s+resume.{0,40}different\s+model",
    re.IGNORECASE,
)


def _park_sleep_seconds(poll_seconds: int) -> float:
    """Sleep duration between remote park polls with bounded +-10% (max +-15 s) jitter, floored at MIN_POLL_SECONDS."""
    base = float(poll_seconds)
    spread = min(15.0, base * 0.10)
    return max(float(MIN_POLL_SECONDS), base + random.uniform(-spread, spread))


def _park_deadline_epoch(since: float, max_hours: float) -> float:
    """Compute park deadline epoch `until` from `since` and `max_hours`."""
    return round(float(since) + float(max_hours) * 3600.0, 2)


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


def _cached_codex_version(codex_argv: list[str]) -> Optional[str]:
    """Read `<codex> --version` once per runner start (keyed by argv)."""
    key = ("codex",) + tuple(codex_argv)
    with _VERSION_LOCK:
        if key in _VERSION_CACHE:
            return _VERSION_CACHE[key]
    ok, ver, _ = _probe_codex_version(list(codex_argv), 15.0)
    with _VERSION_LOCK:
        _VERSION_CACHE[key] = ver if ok else None
    return _VERSION_CACHE[key]


def _codex_auth_retry_range() -> tuple[float, float]:
    """Jitter range of the single codex auth retry (env ZTC_WF_CODEX_AUTH_RETRY_S=<seconds> pins it, for tests)."""
    raw = os.environ.get("ZTC_WF_CODEX_AUTH_RETRY_S")
    if raw:
        try:
            v = max(0.0, min(600.0, float(raw)))
            return v, v
        except ValueError:
            pass
    return _CODEX_AUTH_RETRY_DELAY_S


def _current_codex_models(spec: dict[str, Any], rt: dict[str, Any]) -> tuple[str, ...]:
    """Current allowed codex model ids for this job.

    Specs written or refreshed by v1.6.3+ carry the current `codex_models` list from `WorkfusionConfig`
    in `rt["codex_models"]`. Older specs (pre-v1.6.3 `server_version` without a v1.6.3+ refresh, or
    specs missing `rt["codex_models"]`) fall back to `parse_codex_models(os.environ.get("ZTC_WF_CODEX_MODELS"))`
    so an old codex job resuming under v1.6.3 never keeps using a deprecated default.
    """
    ver_tag = rt.get("codex_models_version") or spec.get("server_version")
    stale_spec = (ver_tag is None) or (is_version_older(str(ver_tag), "1.6.3") is True)
    raw_cdx = rt.get("codex_models")
    if not stale_spec and isinstance(raw_cdx, list):
        return parse_codex_models(",".join(str(m) for m in raw_cdx if isinstance(m, str)), default=())
    return parse_codex_models(os.environ.get("ZTC_WF_CODEX_MODELS"))


def _rt_engine_models(rt: dict[str, Any], *, codex_models_override: Optional[Iterable[str]] = None) -> set[str]:
    """Every model id a job may run: the Gemini whitelist plus the active codex whitelist."""
    out: set[str] = set()
    raw_allowed = rt.get("allowed_models")
    if isinstance(raw_allowed, list) and raw_allowed:
        out |= {str(m).strip() for m in raw_allowed if isinstance(m, str) and m.strip()}
    else:
        out |= set(ALLOWED_MODELS)
    if codex_models_override is not None:
        out |= {str(m).strip() for m in codex_models_override if isinstance(m, str) and codex_model_allowed(m)}
    else:
        raw_cdx = rt.get("codex_models")
        if isinstance(raw_cdx, list):  # the model floor also applies to whitelists frozen by older versions
            out |= {str(m).strip() for m in raw_cdx if isinstance(m, str) and codex_model_allowed(m)}
    raw_gwb = rt.get("gemini_web_models")
    if isinstance(raw_gwb, list):
        out |= {str(m).strip() for m in raw_gwb if isinstance(m, str) and gemini_web_model_allowed(m)}
    return out


def _gwb_cap(rt: dict[str, Any]) -> int:
    raw = rt.get("gemini_web_max_concurrent")
    try:
        cap = int(raw) if raw is not None and not isinstance(raw, bool) else DEFAULT_GEMINI_WEB_MAX_CONCURRENT
    except (TypeError, ValueError):
        cap = DEFAULT_GEMINI_WEB_MAX_CONCURRENT
    return max(1, min(cap, MAX_GEMINI_WEB_CONCURRENT_CAP))


def _slot_pool_of(slot: Any) -> str:
    if isinstance(slot, _CodexSlot):
        return ENGINE_CODEX
    if slot is None:
        return ""
    name = getattr(getattr(slot, "path", None), "name", "")
    if str(name).startswith("gemini_web_slot_"):
        return ENGINE_GEMINI_WEB
    return ENGINE_AGY


def _codex_cap(rt: dict[str, Any]) -> int:
    raw = rt.get("codex_max_concurrent")
    try:
        cap = int(raw) if raw is not None and not isinstance(raw, bool) else DEFAULT_CODEX_MAX_CONCURRENT
    except (TypeError, ValueError):
        cap = DEFAULT_CODEX_MAX_CONCURRENT
    return max(1, min(cap, MAX_CODEX_CONCURRENT_CAP))


def _touch_colab_quiet(spec: dict[str, Any], rt: dict[str, Any], files: JobFiles, reason: str) -> None:
    """Restart the idle clock of the job's live Colab runtimes at a wake / engine handover (never raises)."""
    if spec.get("colab") is not True:
        return
    try:
        n = touch_job_runtimes_activity(config_from_runner_rt(rt), str(spec.get("job_id") or ""))
        if n:
            _append_runner_log(files, f"colab idle clock restarted for {n} runtime(s) ({reason})")
    except Exception as exc:  # noqa: BLE001
        _append_runner_log(files, f"colab activity touch skipped ({reason}): {exc}")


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
    best-effort; `commit` writes full_result.json first and the terminal status last (the commit point).

    Terminal statuses are sticky: if an external process already committed a terminal status on disk,
    subsequent writes are refused and `externally_terminated` becomes True.
    """

    def __init__(self, files: JobFiles, base: dict[str, Any]) -> None:
        self._files = files
        self._data = dict(base)
        self._lock = threading.Lock()
        self._last_write = 0.0
        self._externally_terminated = is_terminal_value(base.get("status"))

    @property
    def externally_terminated(self) -> bool:
        with self._lock:
            return self._externally_terminated

    def _disk_is_terminal(self) -> bool:
        try:
            cur = read_status(self._files)
        except OSError:
            return False
        if is_terminal_value(cur.get("status")):
            self._externally_terminated = True
            return True
        return False

    def update(self, force: bool = False, **fields: Any) -> bool:
        with self._lock:
            if self._externally_terminated:
                return False
            self._data.update(fields)
            if isinstance(self._data.get("error"), str) and self._data["error"]:
                self._data["error"] = redact_emails(self._data["error"])
            if isinstance(self._data.get("waiting_for"), str) and self._data["waiting_for"]:
                self._data["waiting_for"] = redact_emails(self._data["waiting_for"])
            if isinstance(self._data.get("recent_trace"), list) and self._data["recent_trace"]:
                self._data["recent_trace"] = [redact_emails(x) for x in self._data["recent_trace"]]
            now = time.monotonic()
            if force or now - self._last_write >= 1.0:
                if self._disk_is_terminal():
                    return False
                self._data["heartbeat_at"] = _now()
                try:
                    write_status(self._files, self._data)
                    self._last_write = now
                except OSError:
                    if force:
                        raise
            return True

    def commit(self, spec: dict[str, Any], tracker: Optional[StreamTracker], report: Optional[dict[str, Any]],
               stderr_text: str = "", verification: Optional[dict[str, Any]] = None,
               resolution_kwargs: Optional[dict[str, Any]] = None, **fields: Any) -> bool:
        with self._lock:
            if self._externally_terminated or self._disk_is_terminal():
                return False
            self._data.update(fields)
            if isinstance(self._data.get("error"), str) and self._data["error"]:
                self._data["error"] = redact_emails(self._data["error"])
            if isinstance(self._data.get("recent_trace"), list) and self._data["recent_trace"]:
                self._data["recent_trace"] = [redact_emails(x) for x in self._data["recent_trace"]]
            self._data.update(
                finished_at=_now(), waiting_for=None, waiting=None, slot=None, active_tool=None, parked=None,
            )
            write_full_result(self._files, spec, self._data, tracker, report, stderr_text, verification)
            write_status(self._files, self._data)
            if isinstance(resolution_kwargs, dict):
                try:
                    write_resolution(self._files, **resolution_kwargs)
                except OSError:
                    pass
            return True

    @property
    def data(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._data)


def _jobs_index_dir_from_rt(rt: dict[str, Any]) -> Path:
    state_dir = Path(rt["state_dir"]) if rt.get("state_dir") else Path(rt["sessions_file"]).parent
    return Path(rt["jobs_index_dir"]) if rt.get("jobs_index_dir") else (state_dir / "jobs")


def _refresh_workstream_quiet(spec: dict[str, Any], rt: dict[str, Any], files: JobFiles) -> None:
    """Best-effort atomic rewrite of `<state_dir>/workstreams/<slug>.{json,md}` (skips keyless jobs)."""
    skey = spec.get("session_key")
    if not isinstance(skey, str) or not skey.strip():
        return
    try:
        state_dir = Path(rt["state_dir"]) if rt.get("state_dir") else Path(rt["sessions_file"]).parent
        locks_dir = Path(rt["locks_dir"]) if rt.get("locks_dir") else (state_dir / "locks")
        update_workstream(
            state_dir=state_dir,
            locks_dir=locks_dir,
            jobs_index_dir=_jobs_index_dir_from_rt(rt),
            session_key=skey,
            extra_job_dirs=(files.dir,),
        )
    except Exception as exc:  # noqa: BLE001
        _append_runner_log(files, f"workstream update skipped: {exc}")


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


def _queue_entry(spec: dict[str, Any], st: Optional[dict[str, Any]] = None) -> Optional[Path]:
    if not spec.get("session_key"):
        return None
    qns = None
    if isinstance(st, dict) and st.get("queue_created_ns") is not None:
        try:
            qns = int(st["queue_created_ns"])
        except (TypeError, ValueError):
            qns = None
    if qns is None:
        qns = int(spec["created_ns"])
    return session_queue_entry(Path(spec["runtime"]["locks_dir"]), spec["session_key"], qns, spec["job_id"])


def _all_queue_entries(spec: dict[str, Any], st: Optional[dict[str, Any]] = None) -> list[Path]:
    if not spec.get("session_key"):
        return []
    locks_dir = Path(spec["runtime"]["locks_dir"])
    key = spec["session_key"]
    jid = spec["job_id"]
    out: list[Path] = []
    seen: set[str] = set()
    for raw_ns in (
        st.get("queue_created_ns") if isinstance(st, dict) else None,
        spec.get("created_ns"),
    ):
        if raw_ns is None or isinstance(raw_ns, bool):
            continue
        try:
            p = session_queue_entry(locks_dir, key, int(raw_ns), jid)
        except (TypeError, ValueError):
            continue
        if str(p) not in seen:
            seen.add(str(p))
            out.append(p)
    return out


def _remove_continue_state(files: JobFiles) -> bool:
    """Clear `continue_state.json` safely on Windows (mark inactive first if unlink hits sharing lock)."""
    p = files.continue_state
    if not p.exists():
        return True
    for _ in range(10):
        try:
            p.unlink()
            return True
        except FileNotFoundError:
            return True
        except PermissionError:
            time.sleep(0.025)
        except OSError:
            break
    try:
        atomic_write_json(p, {"version": 1, "active": False})
    except OSError:
        pass
    _unlink_quiet(p)
    cur = read_json(p, default=None)
    return not (isinstance(cur, dict) and cur.get("active") is True)


def _valid_continue_state(data: Any, *, expected_attempt: int) -> bool:
    if not isinstance(data, dict) or data.get("active") is not True:
        return False
    raw_att = data.get("attempt")
    if not isinstance(raw_att, int) or isinstance(raw_att, bool) or raw_att != int(expected_attempt):
        return False
    conv = data.get("conversation_id")
    if not isinstance(conv, str) or not conv.strip():
        # v1.6: a continue that switches engine may start a fresh session (the job never got a conversation).
        if not (conv is None and isinstance(data.get("handover"), dict)):
            return False
    cf = data.get("continue_file")
    if not isinstance(cf, str) or not re.fullmatch(r"continue_\d+\.md", cf.strip()):
        return False
    return True


def _finalize_attempts_list(
    raw_attempts: Any,
    attempt_num: int,
    *,
    status: str,
    outcome: Optional[str] = None,
    error: Optional[str] = None,
    tool_calls: Optional[int] = None,
    tokens: Optional[int] = None,
    actual_model: Optional[str] = None,
    model_fallback: bool = False,
    executed: Optional[bool] = None,
    conversation_lost: bool = False,
    conversation_forked: bool = False,
    ended_at: Optional[float] = None,
) -> list[dict[str, Any]]:
    """Update the matching `attempt == attempt_num` entry in `status.attempts` cleanly."""
    if not isinstance(raw_attempts, list) or not raw_attempts:
        return []
    out = [dict(a) for a in raw_attempts if isinstance(a, dict)]
    if not out:
        return []
    target = next((a for a in reversed(out) if a.get("attempt") == int(attempt_num)), None)
    if target is None:
        return out
    target["status"] = status
    target["ended_at"] = _now() if ended_at is None else ended_at
    if outcome is not None:
        target["outcome"] = outcome
    if error:
        target["error"] = redact_emails(error)[:300]
    else:
        target["error"] = None
    if tool_calls is not None:
        target["tool_calls"] = int(tool_calls)
    if tokens is not None:
        target["tokens"] = int(tokens)
    if actual_model:
        target["actual_model"] = str(actual_model)
    if model_fallback:
        target["model_fallback"] = True
    if executed is not None:
        target["executed"] = bool(executed)
    if conversation_lost:
        target["conversation_lost"] = True
    if conversation_forked:
        target["conversation_forked"] = True
    return out


class _CodexSlot:
    """A codex pool slot plus the machine-wide ChatGPT account lock, held and released together."""

    def __init__(self, slot: FileLock, account: FileLock, account_path: Path) -> None:
        self.slot = slot
        self.account = account
        self.account_path = account_path
        self.engine = ENGINE_CODEX

    def release(self) -> None:
        try:
            (self.account_path.with_name(self.account_path.name + ".owner")).unlink()
        except OSError:
            pass
        self.account.release()
        self.slot.release()


def _codex_account_path(rt: dict[str, Any]) -> Path:
    raw = rt.get("codex_account_lock")
    return Path(raw) if isinstance(raw, str) and raw.strip() else account_lock_path()


class _LockHolder:
    """Idempotent owner of a job's session lock and concurrency slot lock."""

    def __init__(
        self,
        session: Optional[FileLock] = None,
        slot: Optional[FileLock] = None,
        sw: Optional[StatusWriter] = None,
    ) -> None:
        self.session = session
        self.slot = slot
        self.sw = sw

    def release_slot(self) -> None:
        sl, self.slot = self.slot, None
        if sl is not None:
            try:
                if self.sw is not None:
                    _safe_sw_update(self.sw, force=True, slot=None)
            except Exception:  # noqa: BLE001 - never skip lock release on status write error
                pass
            finally:
                sl.release()

    def release_session(self) -> None:
        se, self.session = self.session, None
        if se is not None:
            se.release()

    def release_all(self) -> None:
        try:
            self.release_slot()
        finally:
            self.release_session()


def _unlink_quiet(path: Path) -> None:
    try:
        path.unlink()
    except OSError:
        pass


def _remove_park_state(files: JobFiles) -> bool:
    """Clear `park_state.json` safely on Windows (mark inactive first if unlink hits transient sharing lock).

    Returns True iff `park_state.json` is no longer active on disk.
    """
    p = files.park_state
    if not p.exists():
        return True
    for _ in range(10):
        try:
            p.unlink()
            return True
        except FileNotFoundError:
            return True
        except PermissionError:
            time.sleep(0.025)
        except OSError:
            break
    try:
        atomic_write_json(p, {"version": 1, "active": False})
    except OSError:
        pass
    _unlink_quiet(p)
    return not has_active_park_state(files)


def _clear_recover_stamp(files: JobFiles) -> None:
    _unlink_quiet(files.recover_stamp)


def _safe_sw_update(sw: StatusWriter, *, force: bool = False, **fields: Any) -> bool:
    try:
        return sw.update(force=force, **fields)
    except OSError:
        return False


def _acquire_session_lock(
    spec: dict[str, Any],
    files: JobFiles,
    sw: StatusWriter,
    *,
    recreate_queue_entry: bool = False,
) -> tuple[Optional[FileLock], bool, bool]:
    """Wait for our turn in the session (FIFO) and acquire `session_<slug>.lock`.

    Returns `(session_lock, cancelled, externally_terminated)`.
    """
    entry = _queue_entry(spec, sw.data)
    if entry is None:
        return None, files.cancel.exists(), sw.externally_terminated
    if recreate_queue_entry and not entry.exists():
        try:
            atomic_write_json(entry, {"job_id": spec["job_id"], "job_dir": str(files.dir)})
        except OSError:
            pass
    rt = spec["runtime"]
    locks_dir = Path(rt["locks_dir"])
    jobs_index_dir = _jobs_index_dir_from_rt(rt)
    key = spec["session_key"]
    last_title_refresh = time.monotonic()
    last_hb = time.monotonic()

    def _tick_housekeeping(wait_msg: str) -> bool:
        nonlocal last_title_refresh, last_hb
        now_m = time.monotonic()
        if now_m - last_title_refresh >= _TITLE_REFRESH_S:
            last_title_refresh = now_m
            updated_cs = _refresh_claude_session_title(sw, spec, jobs_index_dir)
            if updated_cs is not None:
                _safe_sw_update(sw, force=True, claude_session=updated_cs)
        need_force = (now_m - last_hb) >= 10.0
        _safe_sw_update(sw, force=need_force, waiting_for=wait_msg)
        if need_force:
            last_hb = now_m
        return not sw.externally_terminated

    while True:
        if files.cancel.exists():
            return None, True, False
        if sw.externally_terminated or is_terminal_value(read_status(files).get("status")):
            return None, False, True
        before = pending_predecessor(entry)
        if before is None:
            break
        if not _tick_housekeeping(f"session '{key}': earlier turn {before} not finished"):
            return None, False, True
        time.sleep(0.5)

    session_lock = FileLock(locks_dir / f"session_{session_slug(key)}.lock")
    while not session_lock.try_acquire():
        if files.cancel.exists():
            return None, True, False
        if sw.externally_terminated or is_terminal_value(read_status(files).get("status")):
            return None, False, True
        if not _tick_housekeeping(f"session '{key}' lock"):
            return None, False, True
        time.sleep(0.5)

    if is_terminal_value(read_status(files).get("status")):
        session_lock.release()
        return None, False, True
    if files.cancel.exists():
        session_lock.release()
        return None, True, False
    return session_lock, False, False


def _slot_wait_message(cap: int, reserved: int, priority: str, *, suffix: str = "") -> str:
    """Format human-readable `waiting_for` text for additive normal + reserved high-priority slots."""
    if reserved > 0:
        total = cap + reserved
        elig = len(allowed_slot_indices(cap, reserved, priority))
        base = (
            f"a free {priority} slot ({elig}/{total} eligible; "
            f"{cap} normal + {reserved} extra reserved for high)"
        )
    else:
        base = f"a free slot (max {cap} concurrent agy jobs)"
    return f"{base} {suffix}" if suffix else base


def _acquire_slot_lock(
    spec: dict[str, Any],
    files: JobFiles,
    sw: StatusWriter,
    *,
    wait_label: Optional[str] = None,
    sup_state: Optional[dict[str, Any]] = None,
    park_state: Optional[dict[str, Any]] = None,
    engine: str = ENGINE_AGY,
) -> tuple[Optional[FileLock], bool, bool, Optional[str]]:
    """Acquire any free `slot_<i>.lock` (agy pool) or `codex_slot_<i>.lock` (codex pool, `engine='codex'`)
    in 0.5 s slices, keeping heartbeats fresh. The two pools are independent.

    When `park_state` and `sup_state` are supplied (slot re-acquisition after park wake), also processes
    `cancel` / `set_stall` and drains stale `wait` / `nudge` / `unpark` decisions.
    Returns `(slot_lock, cancelled, externally_terminated, cancel_note)`.
    """
    rt = spec["runtime"]
    locks_dir = Path(rt["locks_dir"])
    jobs_index_dir = _jobs_index_dir_from_rt(rt)
    cap = max(1, min(int(rt.get("max_concurrent_jobs") or MAX_CONCURRENT_CAP), MAX_CONCURRENT_CAP))
    # `reserved_slots` is additive on top of `cap` (v1.0.1+). Back-compat: every spec written before
    # v1.0.1 has `reserved_slots` absent or 0, which means the same (0 extra slots) under both semantics;
    # keep defaulting an omitted key to 0 so legacy specs (even priority='high') cannot use slot_4.
    reserved = effective_reserved_slots(rt.get("reserved_slots", 0))
    priority = normalize_priority_safe(spec.get("priority"))
    acct_path: Optional[Path] = None
    if engine == ENGINE_CODEX:
        pool_name = "codex"
        c_cap = _codex_cap(rt)
        slots: list[tuple[int, bool, FileLock]] = [
            (i, False, FileLock(locks_dir / f"codex_slot_{i}.lock")) for i in range(c_cap)
        ]
        msg = wait_label or f"a free codex slot (max {c_cap} concurrent codex jobs)"
        acct_path = _codex_account_path(rt)
    elif engine == ENGINE_GEMINI_WEB:
        pool_name = "gemini_web"
        g_cap = _gwb_cap(rt)
        slots = [
            (i, False, FileLock(locks_dir / f"gemini_web_slot_{i}.lock")) for i in range(g_cap)
        ]
        msg = wait_label or f"a free gemini_web slot (max {g_cap} concurrent Gemini Web jobs)"
    else:
        pool_name = "agy"
        slot_indices = allowed_slot_indices(cap, reserved, priority)
        slots = [
            (i, i >= cap, FileLock(locks_dir / f"slot_{i}.lock")) for i in slot_indices
        ]
        msg = wait_label or _slot_wait_message(cap, reserved, priority)
    base_msg = msg
    last_title_refresh = time.monotonic()
    last_hb = 0.0
    announced_wait = False
    last_wait_kind: Optional[str] = None
    pending_wait_flip = False

    while True:
        if sw.externally_terminated or is_terminal_value(read_status(files).get("status")):
            return None, False, True, None
        if sup_state is not None and park_state is not None:
            saw_c, c_note, _, changed, logs = _apply_park_supervisor_decisions(
                files, sup_state, int(park_state.get("park_count") or 0), allow_unpark=False,
            )
            for lm in logs:
                _append_runner_log(files, lm)
            if changed:
                park_state["sup_state"] = _serialize_sup_state(sup_state)
                try:
                    atomic_write_json(files.park_state, park_state)
                except OSError:
                    pass
                extra_f: dict[str, Any] = {
                    "stall_minutes": sup_state["stall_minutes"],
                    "supervisor_log": list(sup_state["supervisor_log"]),
                }
                if sup_state.get("stall_minutes_changed_at") is not None:
                    extra_f["stall_minutes_changed_at"] = sup_state["stall_minutes_changed_at"]
                _safe_sw_update(sw, force=True, **extra_f)
            if saw_c:
                return None, True, False, c_note
        if files.cancel.exists():
            return None, True, False, None
        acct_wait: Optional[str] = None
        for slot_idx, is_extra, slot in slots:
            if slot.try_acquire():
                slot_fact: dict[str, Any] = {"pool": pool_name, "index": slot_idx, "extra": is_extra}
                if acct_path is None:
                    upd_ok = _safe_sw_update(sw, force=True, slot=slot_fact, waiting=None)
                    if not upd_ok and sw.externally_terminated:
                        slot.release()
                        return None, False, True, None
                    if not upd_ok:
                        _append_runner_log(files, f"warning: status.json write failed after acquiring slot {slot_fact}")
                    return slot, False, False, None
                acct = try_account_lock(acct_path, {"tool": "ztc-workfusion", "job_id": spec.get("job_id")})
                if acct is not None:
                    codex_slot = _CodexSlot(slot, acct, acct_path)
                    upd_ok = _safe_sw_update(sw, force=True, slot=slot_fact, waiting=None)
                    if not upd_ok and sw.externally_terminated:
                        codex_slot.release()
                        return None, False, True, None
                    if not upd_ok:
                        _append_runner_log(files, f"warning: status.json write failed after acquiring slot {slot_fact}")
                    return codex_slot, False, False, None  # type: ignore[return-value]
                slot.release()  # the ChatGPT account is busy (another tool or instance): keep waiting
                acct_wait = (f"the ChatGPT account lock (held by {describe_lock_owner(acct_path)}; codex never "
                             "runs concurrently)")
                break
        new_msg = acct_wait or base_msg
        wait_obj: dict[str, Any] = (
            {"kind": "account_lock"} if acct_wait is not None else {"kind": "slot", "pool": pool_name}
        )
        wait_kind = str(wait_obj["kind"])
        if new_msg != msg or wait_kind != last_wait_kind:
            msg = new_msg
            if announced_wait:
                pending_wait_flip = True
        now_m = time.monotonic()
        if now_m - last_title_refresh >= _TITLE_REFRESH_S:
            last_title_refresh = now_m
            updated_cs = _refresh_claude_session_title(sw, spec, jobs_index_dir)
            if updated_cs is not None:
                _safe_sw_update(sw, force=True, claude_session=updated_cs)
        # First wait writes immediately; subsequent kind flips rate-limited to >= 5s; heartbeat every 10s.
        need_force = (
            (not announced_wait)
            or (pending_wait_flip and (now_m - last_hb) >= 5.0)
            or ((now_m - last_hb) >= 10.0)
        )
        if need_force:
            _safe_sw_update(sw, force=True, waiting_for=msg, waiting=wait_obj)
            announced_wait = True
            last_wait_kind = wait_kind
            pending_wait_flip = False
            last_hb = now_m
        time.sleep(0.5)


def _wait_for_locks(spec: dict[str, Any], files: JobFiles, sw: StatusWriter, *, engine: str = ENGINE_AGY
                    ) -> tuple[Optional[FileLock], Optional[FileLock], bool, bool]:
    """Wait for our turn in the session (FIFO), then the session lock, then a concurrency slot of `engine`'s pool.

    Returns `(session_lock, slot_lock, cancelled, externally_terminated)`.
    """
    session_lock, cancelled, ext_term = _acquire_session_lock(spec, files, sw)
    if cancelled or ext_term:
        return None, None, cancelled, ext_term
    slot_lock, s_cancelled, s_ext_term, _ = _acquire_slot_lock(spec, files, sw, engine=engine)
    if s_cancelled or s_ext_term:
        if session_lock is not None:
            session_lock.release()
        return None, None, s_cancelled, s_ext_term
    return session_lock, slot_lock, False, False


def _reap_colab_quiet(
    spec: dict[str, Any], rt: dict[str, Any], files: JobFiles, reason: str
) -> Optional[float]:
    """Best-effort, idempotent stop of all Colab runtimes owned by `spec['job_id']`.

    Never raises. Returns rounded `colab_cu_spent` if the job had `colab=True` or any Colab runtime,
    else `None` (instant no-op for non-Colab jobs).
    """
    jid = str(spec.get("job_id") or "")
    if not jid:
        return None
    state_dir = Path(rt["state_dir"]) if rt.get("state_dir") else Path(rt["sessions_file"]).parent
    is_colab_job = spec.get("colab") is True
    if not is_colab_job and not job_has_active_runtimes(state_dir, jid):
        return None
    try:
        cfg = config_from_runner_rt(rt)
        res = reap_job_runtimes(cfg, jid, reason=reason, close_job=True, per_runtime_timeout=25.0)
        if res.get("stopped") or res.get("pending") or res.get("orphan_suspects"):
            _append_runner_log(
                files,
                f"colab reap ({reason}): stopped={res.get('stopped')} pending={res.get('pending')} "
                f"suspects={res.get('orphan_suspects', [])} cu_spent={res.get('cu_spent')}",
            )
        return round(float(res.get("cu_spent") or 0.0), 4)
    except Exception as exc:  # noqa: BLE001
        _append_runner_log(files, f"colab reap error ({reason}): {type(exc).__name__}: {exc}")
        try:
            return job_cu_spent(state_dir, jid)
        except Exception:  # noqa: BLE001
            return 0.0 if is_colab_job else None


def _spawn_agy(
    cmd: list[str],
    cwd: str,
    stderr_fh: Any,
    *,
    extra_env: Optional[dict[str, str]] = None,
    strip_prefixes: tuple[str, ...] = (),
    drop_names: Iterable[str] = (),
    stdin_fh: Any = None,
    engine: Optional[str] = None,
) -> subprocess.Popen:
    """Start the engine CLI (agy, or codex with `stdin_fh` = the turn input file) with the scrubbed worker env."""
    env = build_clean_worker_env(engine=engine)
    if strip_prefixes:
        ups = tuple(p.upper() for p in strip_prefixes)
        env = {k: v for k, v in env.items() if not k.upper().startswith(ups)}
    drop_up = {str(n).upper() for n in drop_names}
    if drop_up:
        env = {k: v for k, v in env.items() if k.upper() not in drop_up}
    if extra_env:
        env.update(extra_env)
    kwargs: dict[str, Any] = {
        "stdin": stdin_fh if stdin_fh is not None else subprocess.DEVNULL,
        "stdout": subprocess.PIPE,
        "stderr": stderr_fh,
        "cwd": cwd,
        "env": env,
    }
    if os.name == "nt":  # suspended until it is inside the kill-on-close job (see _run_attempt)
        kwargs["creationflags"] = (subprocess.CREATE_NEW_PROCESS_GROUP | getattr(subprocess, "CREATE_NO_WINDOW", 0)
                                   | CREATE_SUSPENDED)
    else:  # pragma: no cover
        kwargs["start_new_session"] = True
    return subprocess.Popen(cmd, **kwargs)


def _commit_cancelled_park_without_run(
    spec: dict[str, Any],
    files: JobFiles,
    sw: StatusWriter,
    rt: dict[str, Any],
    pstate: Optional[dict[str, Any]] = None,
) -> None:
    """Commit CANCELLED cleanly when recovering a PARKED job that already has cancel.request."""
    sup_raw = pstate.get("sup_state") if isinstance(pstate, dict) else None
    sup_state = _restore_sup_state(sup_raw, float(rt.get("stall_seconds") or DEFAULT_STALL_SECONDS))
    drained_note = _drain_pending_decisions(files, sup_state, include_non_cancel=True)
    extra: dict[str, Any] = {}
    if sup_state["supervisor_log"]:
        extra["supervisor_log"] = list(sup_state["supervisor_log"])
    if isinstance(pstate, dict):
        if pstate.get("park_count"):
            extra["park_count"] = int(pstate["park_count"])
        if pstate.get("park_resumes"):
            extra["park_resumes"] = int(pstate["park_resumes"])
        if isinstance(pstate.get("park_resume_models"), list) and pstate["park_resume_models"]:
            extra["park_resume_models"] = [dict(x) for x in pstate["park_resume_models"] if isinstance(x, dict)]
        total_ps = float(pstate.get("parked_seconds_total") or 0.0)
        raw_since = pstate.get("since")
        if isinstance(raw_since, (int, float)) and not isinstance(raw_since, bool) and math.isfinite(float(raw_since)):
            total_ps += max(0.0, _now() - float(raw_since))
        if total_ps > 0:
            extra["parked_seconds_total"] = round(total_ps, 1)
        if pstate.get("resumes") is not None:
            extra["resumes"] = int(pstate["resumes"])
        if pstate.get("quota_resumes"):
            extra["quota_resumes"] = int(pstate["quota_resumes"])
        if pstate.get("kind") == "quota":
            total_qs = float(pstate.get("quota_seconds_total") or 0.0)
            raw_since = pstate.get("since")
            if isinstance(raw_since, (int, float)) and not isinstance(raw_since, bool) and math.isfinite(float(raw_since)):
                total_qs += max(0.0, _now() - float(raw_since))
            if total_qs > 0:
                extra["quota_seconds_total"] = round(total_qs, 1)
        if pstate.get("conversation_id"):
            extra["conversation_id"] = str(pstate["conversation_id"])
    updated_cs = _refresh_claude_session_title(sw, spec, _jobs_index_dir_from_rt(rt))
    if updated_cs is not None:
        extra["claude_session"] = updated_cs
    _remove_park_state(files)
    _clear_recover_stamp(files)
    cu = _reap_colab_quiet(spec, rt, files, "job_terminal:CANCELLED_PARKED")
    if cu is not None:
        extra["colab_cu_spent"] = cu
    reason = _cancel_reason(files) or (f"Cancelled: {drained_note}" if drained_note else "Cancelled while parked.")
    cur_att = int(sw.data.get("attempt") or 1)
    raw_atts = pstate.get("attempts") if (isinstance(pstate, dict) and isinstance(pstate.get("attempts"), list)) else sw.data.get("attempts")
    fin_att = _finalize_attempts_list(raw_atts, cur_att, status=JobStatus.CANCELLED.value, error=reason)
    if fin_att:
        extra["attempts"] = fin_att
    committed = sw.commit(spec, None, None, status=JobStatus.CANCELLED.value, error=reason, **extra)
    if (committed and isinstance(pstate, dict) and pstate.get("session_upserted")
            and spec.get("session_key") and pstate.get("conversation_id")):
        try:
            sessions = SessionStore(Path(rt["sessions_file"]), Path(rt["locks_dir"]) / "sessions.lock")
            sessions.upsert(
                spec["session_key"],
                str(pstate["conversation_id"]),
                spec["model"],
                spec["workspace_dir"],
                spec["job_id"],
                JobStatus.CANCELLED.value,
                expected_conversation_id=pstate.get("expected_conv") or pstate.get("conversation_id"),
                increment_turn=False,
                expected_last_job_id=spec["job_id"],
                engine=str(pstate.get("engine") or ENGINE_AGY),
                conversations=_clean_conversations(pstate.get("conversations")),
            )
        except (OSError, TimeoutError) as exc:
            _append_runner_log(files, f"could not update sessions.json on parked cancel: {exc}")
    if committed:
        _refresh_workstream_quiet(spec, rt, files)


def _clean_conversations(raw: Any) -> dict[str, str]:
    out: dict[str, str] = {}
    if isinstance(raw, dict):
        for k, v in raw.items():
            if isinstance(k, str) and isinstance(v, str) and v.strip():
                out[k] = v.strip()
    return out


def _extract_coordinator_message(text: str) -> str:
    """The coordinator's own text from a continue document (between its two fixed headings)."""
    m = re.search(r"^## Coordinator instructions\s*\n(.*?)(?=^## Report reminder|\Z)", text or "", flags=re.S | re.M)
    return (m.group(1) if m else (text or "")).strip()


def _read_text_quiet(path: Path, limit: int = 200_000) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")[:limit]
    except OSError:
        return ""


def _collect_handover_facts(
    *,
    files: JobFiles,
    spec: dict[str, Any],
    rt: dict[str, Any],
    tracker: StreamTracker,
    attempts: list[dict[str, Any]],
    park_info: Optional[dict[str, Any]],
    catch_up_job: Optional[str],
    undelivered_file: Optional[str],
) -> dict[str, Any]:
    """Bounded facts for an engine handover, taken from the job's own records (stream, status, results)."""
    facts: dict[str, Any] = {}
    fuse_name = str(rt.get("fuse_mcp_name") or "ztc-fuse")
    try:
        ev = load_evidence(files.stream, fuse_name=fuse_name)
        facts["commands"] = [{"cmd": s.get("arg"), "exit": s.get("exit")} for s in ev.steps if s.get("tool") == "run_command"][-15:]
        facts["writes"] = list(dict.fromkeys(str(w) for w in ev.writes))[-25:]
    except Exception:  # noqa: BLE001
        pass
    facts["launches"] = list(tracker.launches[-15:])
    if tracker.last_text:
        facts["last_text"] = redact_emails(tracker.last_text)[-1200:]
    prev: list[dict[str, Any]] = []
    for a in attempts[-4:]:
        if not isinstance(a, dict):
            continue
        ent = {k: a.get(k) for k in ("attempt", "status", "outcome", "error") if a.get(k) is not None}
        eng = a.get("engines") or a.get("engine")
        ent["engine"] = ",".join(eng) if isinstance(eng, list) else eng
        att_n = a.get("attempt")
        full = read_json(files.attempts_dir / str(att_n) / "full_result.json", default=None) if att_n else None
        rep = full.get("report") if isinstance(full, dict) and isinstance(full.get("report"), dict) else None
        if rep:
            ent["summary"] = rep.get("summary")
            ent["open_issues"] = [x for x in (rep.get("open_issues") or []) if isinstance(x, str)][:6]
            ent["needs_decision"] = [x for x in (rep.get("needs_decision") or []) if isinstance(x, str)][:6]
            sj = rep.get("server_jobs")
            if isinstance(sj, list) and sj:
                facts.setdefault("server_jobs", []).extend(sj[:10])
        prev.append(ent)
    if prev:
        facts["previous"] = prev
    if isinstance(park_info, dict) and park_info:
        facts["park"] = {k: v for k, v in park_info.items() if v not in (None, "", [], {})}
    if catch_up_job:
        jdir = _jobs_index_dir_from_rt(rt)
        idx = read_json(jdir / f"{catch_up_job}.json", default=None) if jdir else None
        other_dir = Path(str(idx.get("job_dir"))) if isinstance(idx, dict) and idx.get("job_dir") else None
        if other_dir is None:
            cand = Path(spec["workspace_dir"]) / ".workfusion" / "jobs" / str(catch_up_job)
            other_dir = cand if cand.is_dir() else None
        if other_dir is not None:
            ofull = read_json(other_dir / "full_result.json", default=None)
            orep = ofull.get("report") if isinstance(ofull, dict) and isinstance(ofull.get("report"), dict) else {}
            facts["previous"] = (facts.get("previous") or []) + [{
                "attempt": f"job {catch_up_job}",
                "engine": (ofull or {}).get("engine") or "agy",
                "status": (ofull or {}).get("status"),
                "outcome": orep.get("outcome"),
                "summary": orep.get("summary"),
                "open_issues": [x for x in (orep.get("open_issues") or []) if isinstance(x, str)][:6],
            }]
            if isinstance(orep.get("server_jobs"), list):
                facts.setdefault("server_jobs", []).extend(orep["server_jobs"][:10])
            facts["catch_up_result_file"] = str(other_dir / "full_result.json")
    if spec.get("colab") is True:
        try:
            sd = Path(rt["state_dir"]) if rt.get("state_dir") else Path(rt["sessions_file"]).parent
            facts["colab_runtimes"] = [
                {k: r.get(k) for k in ("session", "accelerator", "state", "created_at")}
                for r in job_colab_runtimes_summary(sd, str(spec["job_id"])) if r.get("state") in ("active", "creating")
            ]
        except Exception:  # noqa: BLE001
            pass
    if undelivered_file:
        txt = _read_text_quiet(files.dir / undelivered_file, 12000)
        if txt.strip():
            facts["undelivered"] = {"file": undelivered_file, "text": txt}
    return facts


def _first_turn_engine(spec: dict[str, Any], rt: dict[str, Any], continue_state: Optional[dict[str, Any]]) -> str:
    """Engine of the first turn of this runner (decides which slot pool to wait on)."""
    model = spec.get("model")
    if isinstance(continue_state, dict):
        cm = continue_state.get("model")
        if isinstance(cm, str):
            cm_s = cm.strip()
            if cm_s in _rt_engine_models(rt) or codex_model_allowed(cm_s):
                model = cm_s
    return engine_for_runtime(model, rt)


def _engine_policy_error(engine: str, spec: dict[str, Any], rt: dict[str, Any]) -> Optional[str]:
    """Fail-closed engine authorization check enforced before lock acquisition and before every turn."""
    eng = str(engine or "").strip().lower()
    for raw_host in (spec.get("host_client"), rt.get("host_client"), os.environ.get("ZTC_WF_HOST_CLIENT")):
        norm_h = str(raw_host or "").strip().lower()
        if norm_h in ("codex", "gpt") and eng == ENGINE_CODEX:
            return "Engine 'codex' is disabled for host_client='codex' (anti-recursion)."
        if norm_h in ("agy", "antigravity") and eng == ENGINE_AGY:
            return "Engine 'agy' is disabled for host_client='agy' (anti-recursion)."
    if "allowed_engines" in rt and rt["allowed_engines"] is not None:
        rt_allowed = rt["allowed_engines"]
        if not isinstance(rt_allowed, list):
            return "Invalid runtime.allowed_engines (must be a list); refusing execution."
        allowed_list = [str(x).strip().lower() for x in rt_allowed if str(x).strip()]
        if eng not in allowed_list:
            return (
                f"Engine '{eng}' is not permitted by runtime.allowed_engines "
                f"({', '.join(allowed_list) or '<empty>'})."
            )
    env_allowed = os.environ.get("ZTC_WF_ALLOWED_ENGINES")
    if env_allowed is not None:
        env_list = [p.strip().lower() for p in env_allowed.split(",") if p.strip()]
        if eng not in env_list:
            return (
                f"Engine '{eng}' is not permitted by ZTC_WF_ALLOWED_ENGINES "
                f"({', '.join(env_list) or '<empty>'})."
            )
    return None


def run_job(job_dir: Path, *, expected_attempt: Optional[int] = None) -> None:
    files = JobFiles(job_dir)
    spec = read_json(files.spec)
    if not isinstance(spec, dict):
        raise RuntimeError(f"spec.json missing or invalid in {job_dir}")
    rt = spec["runtime"]
    base = read_status(files) or {"job_id": spec["job_id"]}
    cur_attempt = int(base.get("attempt") or 1)
    if expected_attempt is not None and cur_attempt != int(expected_attempt):
        _append_runner_log(
            files,
            f"attempt mismatch (expected={expected_attempt}, on_disk={cur_attempt}); exiting cleanly",
        )
        return
    if is_terminal_value(base.get("status")):
        _append_runner_log(files, f"status already terminal ({base.get('status')}); exiting cleanly")
        return

    # At start of run_job, WE just acquired runner.lock, so any pre-existing RUNNING + active park_state
    # means the *previous* runner died in the 2-write crash window (`runner_is_alive=False`).
    is_park_recovery = job_effectively_parked(files, base, runner_is_alive=False)
    cstate_raw = read_json(files.continue_state, default=None) if not is_park_recovery else None
    continue_state = cstate_raw if _valid_continue_state(cstate_raw, expected_attempt=cur_attempt) else None
    sw = StatusWriter(files, base)
    init_fields: dict[str, Any] = {
        "runner_pid": os.getpid(),
        "runner_identity": process_identity(os.getpid()),
        "runner_started_at": _now(),
        "tool_version": ztc_workfusion.__version__,
    }
    if is_park_recovery and base.get("status") != JobStatus.PARKED.value:
        init_fields["status"] = JobStatus.PARKED.value
        init_fields["active_tool"] = None
        init_fields["agy_pid"] = None
        init_fields["agy_identity"] = None
        init_fields["slot"] = None
        init_fields["waiting"] = None
    _safe_sw_update(sw, force=True, **init_fields)
    if sw.externally_terminated:
        for qe in _all_queue_entries(spec, base):
            _unlink_quiet(qe)
        return

    locks = _LockHolder(sw=sw)
    colab_watchdog: Optional[ColabWatchdog] = None
    if spec.get("colab") is True:
        try:
            colab_watchdog = ColabWatchdog(config_from_runner_rt(rt))
            colab_watchdog.start()
        except Exception as exc:  # noqa: BLE001
            _append_runner_log(files, f"colab watchdog start skipped: {exc}")
            colab_watchdog = None
    try:
        if is_park_recovery:
            pstate = read_json(files.park_state, default=None)
            if files.cancel.exists():
                _commit_cancelled_park_without_run(
                    spec, files, sw, rt, pstate if isinstance(pstate, dict) else None,
                )
                return
            if not _valid_park_state_snapshot(pstate, spec=spec, expected_attempt=cur_attempt):
                _remove_park_state(files)
                _clear_recover_stamp(files)
                cu_fail = _reap_colab_quiet(spec, rt, files, "job_terminal:FAILED_PARK_RECOVERY")
                fail_extra: dict[str, Any] = {"colab_cu_spent": cu_fail} if cu_fail is not None else {}
                fail_err = (
                    "Cannot recover PARKED job: runner died during PARKED->RUNNING transition or "
                    "park_state.json is missing/invalid (at-most-once resume guard)."
                )
                fin_att = _finalize_attempts_list(
                    sw.data.get("attempts"), cur_attempt, status=JobStatus.FAILED.value, error=fail_err,
                )
                if fin_att:
                    fail_extra["attempts"] = fin_att
                if sw.commit(
                    spec, None, None,
                    status=JobStatus.FAILED.value,
                    error=fail_err,
                    **fail_extra,
                ):
                    _refresh_workstream_quiet(spec, rt, files)
                return
            assert isinstance(pstate, dict)
            # Re-acquire ONLY session_lock while recovering a PARKED job (do NOT consume a slot until wake!).
            sess_lock, cancelled, ext_term = _acquire_session_lock(
                spec, files, sw, recreate_queue_entry=True,
            )
            locks.session = sess_lock
            if ext_term:
                return
            if cancelled:
                _commit_cancelled_park_without_run(spec, files, sw, rt, pstate)
                return
            _append_runner_log(
                files,
                f"recovered PARKED job (kind={pstate.get('kind', 'remote')} park_count={pstate.get('park_count')} "
                f"park_resumes={pstate.get('park_resumes')} quota_resumes={pstate.get('quota_resumes', 0)} "
                f"conv={pstate.get('conversation_id')})",
            )
            _execute(spec, files, sw, rt, locks, recovered_park_state=pstate)
            return

        first_engine = _first_turn_engine(spec, rt, continue_state)
        pre_lock_err = _engine_policy_error(first_engine, spec, rt)
        if pre_lock_err is not None:
            _append_runner_log(files, f"refused before lock acquisition: {pre_lock_err}")
            if continue_state is not None:
                _remove_continue_state(files)
            cu_ref = _reap_colab_quiet(spec, rt, files, "job_terminal:FAILED_ENGINE_POLICY")
            ref_extra: dict[str, Any] = {"colab_cu_spent": cu_ref} if cu_ref is not None else {}
            fin_att = _finalize_attempts_list(
                sw.data.get("attempts"), cur_attempt,
                status=JobStatus.FAILED.value, error=pre_lock_err, executed=False,
            )
            if fin_att:
                ref_extra["attempts"] = fin_att
            if sw.commit(
                spec, None, None,
                status=JobStatus.FAILED.value,
                error=pre_lock_err,
                **ref_extra,
            ):
                _refresh_workstream_quiet(spec, rt, files)
            return
        session_lock, slot_lock, cancelled, ext_term = _wait_for_locks(spec, files, sw, engine=first_engine)
        locks.session = session_lock
        locks.slot = slot_lock
        if ext_term:
            return
        if cancelled:
            queued_sup: dict[str, Any] = {"applied_ids": set(), "supervisor_log": list(base.get("supervisor_log") or [])}
            _drain_cancel_decisions(files, queued_sup)
            extra: dict[str, Any] = {}
            if queued_sup["supervisor_log"]:
                extra["supervisor_log"] = queued_sup["supervisor_log"]
            updated_cs = _refresh_claude_session_title(sw, spec, _jobs_index_dir_from_rt(rt))
            if updated_cs is not None:
                extra["claude_session"] = updated_cs
            cu_qc = _reap_colab_quiet(spec, rt, files, "job_terminal:CANCELLED_QUEUED")
            if cu_qc is not None:
                extra["colab_cu_spent"] = cu_qc
            cancel_err = _cancel_reason(files) or "Cancelled before start."
            fin_att = _finalize_attempts_list(
                sw.data.get("attempts"), cur_attempt,
                status=JobStatus.CANCELLED.value, error=cancel_err, executed=False,
            )
            if fin_att:
                extra["attempts"] = fin_att
            if continue_state is not None:
                extra["continues"] = max(0, int(sw.data.get("continues") or 1) - 1)
                _remove_continue_state(files)
            if sw.commit(spec, None, None, status=JobStatus.CANCELLED.value,
                         error=cancel_err, **extra):
                _refresh_workstream_quiet(spec, rt, files)
            return
        _execute(spec, files, sw, rt, locks, continue_state=continue_state)
    finally:
        if colab_watchdog is not None:
            colab_watchdog.stop(timeout=3.0)
        st_final = read_status(files)
        is_term_final = is_terminal_value(st_final.get("status"))
        if is_term_final:
            _remove_park_state(files)
            _remove_continue_state(files)
            _clear_recover_stamp(files)
            for qe in _all_queue_entries(spec, st_final):
                _unlink_quiet(qe)
        locks.release_all()
        if is_term_final:
            # Release slot/session/runner locks first so queued jobs do not wait on pending Colab stops.
            _reap_colab_quiet(spec, rt, files, "runner_finally")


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
    files: JobFiles,
    sup_state: dict[str, Any],
    *,
    include_non_cancel: bool = False,
    ignore_tag: str = "job ending",
) -> Optional[str]:
    """Record unapplied `cancel` decisions (and, when `include_non_cancel=True`, any leftover
    non-cancel decisions tagged `[ignored: <ignore_tag>]`) into `sup_state['supervisor_log']`."""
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
        if act not in SUPERVISOR_ACTIONS or act == "continue":
            if act == "continue":
                applied.add(str(did))
            continue
        if act != "cancel" and not include_non_cancel:
            continue
        applied.add(key)
        note = str(d.get("note") or "").strip()
        by = str(d.get("by") or "coordinator")
        if act != "cancel":
            note = f"{note} [ignored: {ignore_tag}]".strip()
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
        act_h = str(d.get("action") or "").strip().lower()
        if act_h in SUPERVISOR_ACTIONS and act_h != "continue":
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
    park_count: int = 0,
    park_resumes: int = 0,
    parked_seconds_total: float = 0.0,
    active_model: Optional[str] = None,
    job_attempt: int = 1,
    write_attempt_marker: bool = False,
    engine: str = ENGINE_AGY,
    translator: Optional[CodexEventTranslator] = None,
    stdin_path: Optional[Path] = None,
    usage_sink: Optional[dict[str, Any]] = None,
    extra_status: Optional[dict[str, Any]] = None,
) -> tuple[dict[str, Any], Optional[int], Optional[str]]:
    """Run one engine process invocation (agy, or codex with `translator`) inside its own Windows Job object
    with stall alerting, supervisor decision polling, and optional unattended backstop.

    For codex the raw JSONL goes to `codex_events.ndjson` and the translated agy-shaped events to stream.ndjson,
    so tracking, verification and diagnostics are engine-independent.

    Returns (stop_dict, returncode, spawn_error_or_none).
    """
    job = KillOnCloseJob()  # agy and everything it spawns die with this attempt / runner
    state_lock = threading.Lock()
    colab_relay: Optional[Any] = None
    pub_lock = threading.Lock()
    kill_lock = threading.Lock()
    stop: dict[str, Any] = {"kind": None, "reason": None, "nudge": None}
    proc: Optional[subprocess.Popen] = None
    done = threading.Event()
    wd_thread: Optional[threading.Thread] = None
    reader_thread: Optional[threading.Thread] = None
    eof_seen = False

    tracker.begin_attempt()
    # Per-attempt tailer, process tracker, and MCP config snapshot. codex writes no agy_cli.log: its stall
    # diagnostics tail the job's stderr file (codex prints its own warnings/errors there in --json mode).
    tailer = AgyLogTailer(files.agy_log)
    diag_log_path = files.stderr if uses_codex_protocol(engine) else files.agy_log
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
            worker_extra_env: Optional[dict[str, str]] = None
            # Always scrub Colab/Drive/rclone prefixes and cross-engine secrets across ALL engines,
            # not only when colab=True or engine==codex (defense in depth on top of build_clean_worker_env).
            worker_strip: tuple[str, ...] = COLAB_WORKER_STRIP_PREFIXES
            if isinstance(spec, dict) and spec.get("colab") is True:
                rt_s = spec.get("runtime") if isinstance(spec.get("runtime"), dict) else {}
                sd_str = str(rt_s.get("state_dir") or (Path(rt_s["sessions_file"]).parent if rt_s.get("sessions_file") else ""))
                worker_extra_env = {
                    "ZTC_WF_JOB_ID": str(spec.get("job_id") or ""),
                    "ZTC_WF_JOB_DIR": str(files.dir),
                }
                if sd_str:
                    worker_extra_env["ZTC_WF_STATE_DIR"] = sd_str
                try:
                    from .colab_relay import ColabExecRelay

                    colab_relay = ColabExecRelay(
                        config_from_runner_rt(rt_s),
                        str(spec.get("job_id") or ""),
                        files.dir,
                        spec,
                    )
                    colab_relay.start()
                except Exception as exc:  # noqa: BLE001
                    _append_runner_log(files, f"colab exec relay start failed: {exc}")
                    colab_relay = None
            drop_names: tuple[str, ...] = tuple(CODEX_SCRUBBED_ENV_NAMES)
            if engine == ENGINE_CODEX:
                worker_extra_env = dict(worker_extra_env or {})
                worker_extra_env.update(codex_extra_env(cmd))
            elif engine == ENGINE_GEMINI_WEB:
                rt_g = spec.get("runtime") if isinstance(spec, dict) and isinstance(spec.get("runtime"), dict) else {}
                worker_extra_env = dict(worker_extra_env or {})
                worker_extra_env.update(gemini_web_env(
                    bridge_dir=str(rt_g.get("gemini_web_bridge_dir") or ""),
                    base_url=str(rt_g.get("gemini_web_base_url") or DEFAULT_GWB_BASE_URL),
                    model=str(active_model or ""),
                ))
            eng_label = (
                "codex" if engine == ENGINE_CODEX
                else ("gemini_web" if engine == ENGINE_GEMINI_WEB else "agy")
            )
            try:
                if stdin_path is not None:
                    with open(stdin_path, "rb") as in_fh:
                        proc = _spawn_agy(
                            cmd, str(workspace), stderr_fh,
                            extra_env=worker_extra_env, strip_prefixes=worker_strip,
                            drop_names=drop_names, stdin_fh=in_fh, engine=engine,
                        )
                else:
                    proc = _spawn_agy(
                        cmd, str(workspace), stderr_fh,
                        extra_env=worker_extra_env, strip_prefixes=worker_strip, drop_names=drop_names,
                        engine=engine,
                    )
            except OSError as exc:
                return stop, None, f"Could not start {eng_label} ({cmd[0]}): {exc}"
            in_job = job.assign(proc.pid)
            if os.name == "nt" and not resume_process(proc):
                job.terminate()
                kill_process_tree(proc.pid)
                proc.wait()
                return stop, None, f"Could not resume the suspended {eng_label} process."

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
                "waiting": None,
                "parked": None,
                "agy_pid": proc.pid,
                "agy_identity": process_identity(proc.pid),
                "agy_in_job_object": in_job,
                "resumed_conversation_id": initial_resume_id,
                "last_progress_at": start_epoch,
                "resumes": attempt_index,
                "agy_version": agy_version,
                "engine": engine,
                "stall_minutes": sup_state["stall_minutes"],
                "next_alert_id": int(sup_state.get("next_alert_id") or 1),
            }
            if park_count > 0:
                start_fields["park_count"] = park_count
            if park_resumes > 0:
                start_fields["park_resumes"] = park_resumes
            if parked_seconds_total > 0:
                start_fields["parked_seconds_total"] = round(parked_seconds_total, 1)
            if active_model:
                start_fields["current_model"] = active_model
            if sup_state.get("stall_minutes_changed_at") is not None:
                start_fields["stall_minutes_changed_at"] = sup_state["stall_minutes_changed_at"]
            if sup_state["stall_alert"] is not None:
                start_fields["stall_alert"] = dict(sup_state["stall_alert"])
            if sup_state["last_stall"] is not None:
                start_fields["last_stall"] = dict(sup_state["last_stall"])
            if sup_state["supervisor_log"]:
                start_fields["supervisor_log"] = list(sup_state["supervisor_log"])
            if sw.data.get("started_at") is None:
                start_fields["started_at"] = start_epoch
            if extra_status:
                start_fields.update(extra_status)
            sw.update(force=True, **start_fields)
            _refresh_workstream_quiet(spec, spec.get("runtime") or {}, files)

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
                    if colab_relay is not None and kind in ("cancelled", "cancel"):
                        try:
                            colab_relay.mark_cancelled()
                        except Exception:  # noqa: BLE001
                            pass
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
                        fields["next_alert_id"] = int(sup_state.get("next_alert_id") or 1)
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
                        if act not in SUPERVISOR_ACTIONS or act == "continue":
                            if act == "continue":
                                applied.add(key)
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

                        if act == "unpark":
                            tagged_note = f"{note} [ignored: job is RUNNING (not PARKED)]".strip()
                            _record_supervisor_log(
                                sup_state, decision_id=did, action=act, by=by, note=tagged_note, at=now_ep,
                            )
                            log_lines.append(
                                f"supervisor decision #{did} action=unpark by={by} ignored (job is RUNNING)"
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
                            raw_ja = d.get("attempt")
                            raw_att = d.get("attempt_resumes")
                            raw_pr = d.get("attempt_park_resumes")
                            cur_al = sup_state["stall_alert"]
                            cur_id = cur_al.get("id") if isinstance(cur_al, dict) else None
                            cur_st = cur_al.get("state") if isinstance(cur_al, dict) else None
                            if raw_ja is not None and not isinstance(raw_ja, bool):
                                try:
                                    req_ja = int(raw_ja)
                                except (TypeError, ValueError):
                                    req_ja = -1
                                if req_ja != int(job_attempt):
                                    stale_reason = f"stale job attempt #{req_ja} (current: #{job_attempt})"
                            if stale_reason is None and raw_aid is not None and not isinstance(raw_aid, bool):
                                try:
                                    req_aid = int(raw_aid)
                                except (TypeError, ValueError):
                                    req_aid = -1
                                if cur_id != req_aid or cur_st not in ("open", "acked"):
                                    stale_reason = f"stale alert #{req_aid} (current: #{cur_id} {cur_st})"
                            elif stale_reason is None and raw_pr is not None and not isinstance(raw_pr, bool):
                                try:
                                    req_pr = int(raw_pr)
                                except (TypeError, ValueError):
                                    req_pr = -1
                                if req_pr != park_resumes:
                                    stale_reason = f"stale park turn #{req_pr} (current: #{park_resumes})"
                            if stale_reason is None and raw_aid is None and raw_att is not None and not isinstance(raw_att, bool):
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
                                    agy_log_path=diag_log_path,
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
                                    agy_log_path=diag_log_path,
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
                                if not sw.update(force=True):  # heartbeat (does not alter last_progress_at)
                                    request_stop("cancel", "Terminated externally.")
                            except OSError:
                                pass
                    except Exception as exc:  # noqa: BLE001 - watchdog must never die silently
                        _append_runner_log(files, f"watchdog tick error: {type(exc).__name__}: {exc}")

            thread_seq = attempt_index + park_resumes
            wd_thread = threading.Thread(target=watchdog, name=f"watchdog-{thread_seq}", daemon=True)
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

            reader_thread = threading.Thread(target=_read_stdout, name=f"stdout-{thread_seq}", daemon=True)
            reader_thread.start()
            exited_quiet_since: Optional[float] = None
            need_leading_nl = False
            try:
                if files.stream.exists() and files.stream.stat().st_size > 0:
                    with open(files.stream, "rb") as chk_fh:
                        chk_fh.seek(-1, os.SEEK_END)
                        need_leading_nl = chk_fh.read(1) != b"\n"
            except OSError:
                need_leading_nl = False
            def _feed_one_event(ev: dict[str, Any], now_mono: float, now_epoch: float) -> bool:
                """Feed one normalized event to the tracker and publish progress; True when the breaker tripped."""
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
                return bool(breaker)

            raw_fh: Any = None
            if translator is not None:
                try:
                    raw_fh = open(files.dir / _CODEX_EVENTS_FILE, "a", encoding="utf-8", newline="\n")
                except OSError:
                    raw_fh = None

            def _translate(line_s: str) -> list[dict[str, Any]]:
                """codex: raw line -> agy-shaped events (also appended to stream.ndjson); agy: the line itself."""
                if translator is None:
                    stream_fh.write(line_s + "\n")
                    stream_fh.flush()
                    try:
                        one = json.loads(line_s)
                    except json.JSONDecodeError:
                        return []
                    return [one] if isinstance(one, dict) else []
                if raw_fh is not None:
                    try:
                        raw_fh.write(line_s + "\n")
                        raw_fh.flush()
                    except OSError:
                        pass
                try:
                    raw_ev = json.loads(line_s)
                except json.JSONDecodeError:
                    return []
                if not isinstance(raw_ev, dict):
                    return []
                evs = translator.feed(raw_ev)
                for t_ev in evs:
                    stream_fh.write(json.dumps(t_ev, ensure_ascii=False) + "\n")
                stream_fh.flush()
                return evs

            def _absorb_usage(t_ev: dict[str, Any]) -> None:
                if usage_sink is None or t_ev.get("event") != "wf_usage":
                    return
                turn_u = t_ev.get("turn") if isinstance(t_ev.get("turn"), dict) else {}
                for uk in ("input", "cached_input", "cache_write_input", "output", "reasoning_output"):
                    usage_sink[uk] = int(usage_sink.get(uk) or 0) + int(turn_u.get(uk) or 0)
                usage_sink["turns"] = int(usage_sink.get("turns") or 0) + 1
                usage_sink["last_turn"] = dict(turn_u)

            with open(files.stream, "a", encoding="utf-8", newline="\n") as stream_fh:
                if need_leading_nl:
                    stream_fh.write("\n")
                    stream_fh.flush()
                if write_attempt_marker:
                    marker = {"event": "wf_attempt", "attempt": int(job_attempt), "ts": _now()}
                    stream_fh.write(json.dumps(marker, ensure_ascii=False) + "\n")
                    stream_fh.flush()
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
                    line_events = _translate(line)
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
                            for late_ev in line_events:
                                if isinstance(late_ev, dict) and late_ev.get("event") == "result":
                                    tracker.feed(late_ev)
                        continue
                    if not line_events:
                        sw.update(last_progress_at=now_epoch)
                        continue
                    for ev in line_events:
                        _absorb_usage(ev)
                        if _feed_one_event(ev, now_mono, now_epoch):
                            break
                if translator is not None:
                    # codex ended without turn.completed / turn.failed: synthetic ERROR result (never SUCCESS).
                    for fin_ev in translator.finish():
                        stream_fh.write(json.dumps(fin_ev, ensure_ascii=False) + "\n")
                        stream_fh.flush()
                        tracker.feed(fin_ev)
                if usage_sink is not None and usage_sink.get("turns"):
                    try:
                        sw.update(force=True, token_usage=dict(usage_sink))
                    except OSError:
                        pass
            if raw_fh is not None:
                try:
                    raw_fh.close()
                except OSError:
                    pass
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
        if colab_relay is not None:
            try:
                colab_relay.stop(timeout=10.0)
            except Exception as exc:  # noqa: BLE001
                _append_runner_log(files, f"colab exec relay stop error: {exc}")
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


def _serialize_sup_state(sup_state: dict[str, Any]) -> dict[str, Any]:
    return {
        "version": 1,
        "next_alert_id": int(sup_state.get("next_alert_id") or 1),
        "applied_ids": sorted(str(x) for x in (sup_state.get("applied_ids") or ())),
        "supervisor_log": list(sup_state.get("supervisor_log") or [])[-_SUPERVISOR_LOG_LIMIT:],
        "stall_alert": dict(sup_state["stall_alert"]) if isinstance(sup_state.get("stall_alert"), dict) else None,
        "last_stall": dict(sup_state["last_stall"]) if isinstance(sup_state.get("last_stall"), dict) else None,
        "backstop_nudges": int(sup_state.get("backstop_nudges") or 0),
        "stall_seconds": float(sup_state.get("stall_seconds") or DEFAULT_STALL_SECONDS),
        "stall_minutes": float(
            sup_state.get("stall_minutes")
            or _seconds_to_stall_minutes(float(sup_state.get("stall_seconds") or DEFAULT_STALL_SECONDS))
        ),
        "stall_minutes_changed_at": sup_state.get("stall_minutes_changed_at"),
    }


def _restore_sup_state(raw: Any, fallback_stall_seconds: float) -> dict[str, Any]:
    stall_s = float(fallback_stall_seconds)
    if isinstance(raw, dict):
        rs = raw.get("stall_seconds")
        if isinstance(rs, (int, float)) and not isinstance(rs, bool) and math.isfinite(float(rs)) and float(rs) > 0:
            stall_s = float(rs)
    base: dict[str, Any] = {
        "next_alert_id": 1,
        "applied_ids": set(),
        "supervisor_log": [],
        "stall_alert": None,
        "last_stall": None,
        "backstop_nudges": 0,
        "wait_until_mono": None,
        "alert_opened_mono": None,
        "last_title_refresh_mono": time.monotonic(),
        "stall_seconds": stall_s,
        "stall_minutes": _seconds_to_stall_minutes(stall_s),
        "stall_minutes_changed_at": None,
    }
    if not isinstance(raw, dict):
        return base
    naid = raw.get("next_alert_id")
    if isinstance(naid, int) and not isinstance(naid, bool) and naid >= 1:
        base["next_alert_id"] = naid
    aids = raw.get("applied_ids")
    if isinstance(aids, list):
        base["applied_ids"] = {str(x) for x in aids if x is not None and not isinstance(x, bool)}
    slog = raw.get("supervisor_log")
    if isinstance(slog, list):
        base["supervisor_log"] = [dict(x) for x in slog if isinstance(x, dict)][-_SUPERVISOR_LOG_LIMIT:]
    if isinstance(raw.get("stall_alert"), dict):
        base["stall_alert"] = dict(raw["stall_alert"])
    if isinstance(raw.get("last_stall"), dict):
        base["last_stall"] = dict(raw["last_stall"])
    bn = raw.get("backstop_nudges")
    if isinstance(bn, int) and not isinstance(bn, bool) and bn >= 0:
        base["backstop_nudges"] = bn
    sm = raw.get("stall_minutes")
    if isinstance(sm, (int, float)) and not isinstance(sm, bool) and math.isfinite(float(sm)) and float(sm) > 0:
        base["stall_minutes"] = float(sm)
    base["stall_minutes_changed_at"] = raw.get("stall_minutes_changed_at")
    return base


def _valid_park_state_snapshot(
    data: Any,
    *,
    spec: Optional[dict[str, Any]] = None,
    expected_attempt: Optional[int] = None,
) -> bool:
    if not isinstance(data, dict) or data.get("active") is not True:
        return False
    if expected_attempt is not None:
        raw_att = data.get("attempt")
        if isinstance(raw_att, int) and not isinstance(raw_att, bool) and raw_att != int(expected_attempt):
            return False
    kind = str(data.get("kind") or "remote").strip().lower()
    if kind == "quota":
        wf = data.get("wait_for")
        if not isinstance(wf, list) or len(wf) != 1 or not isinstance(wf[0], dict) or not isinstance(wf[0].get("quota"), dict):
            return False
        for num_k in ("since", "until", "poll_seconds", "quota_started_at", "quota_deadline", "quota_max_hours"):
            v = data.get(num_k)
            if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(float(v)):
                return False
        if float(data["poll_seconds"]) <= 0 or float(data["quota_max_hours"]) <= 0 or float(data["quota_max_hours"]) > MAX_QUOTA_MAX_HOURS:
            return False
        cap_h = float(data["quota_max_hours"])
        if str(data.get("quota_group") or "") == "codex":
            cap_h = float(MAX_QUOTA_MAX_HOURS)  # deadline extended to a reset time parsed from the codex error
        if float(data["quota_deadline"]) > float(data["quota_started_at"]) + cap_h * 3600.0 + 120.0:
            return False
        orig_pf = data.get("orig_prompt_file")
        if orig_pf is not None:
            if not isinstance(orig_pf, str) or not _SAFE_PROMPT_FILENAME_RE.match(orig_pf.strip()):
                return False
        return True

    conv = data.get("conversation_id")
    if not isinstance(conv, str) or not conv.strip():
        return False
    wf = data.get("wait_for")
    if not isinstance(wf, list) or not wf or not all(
        isinstance(x, dict) and (x.get("host") or isinstance(x.get("colab"), dict)) for x in wf
    ):
        return False
    rp = data.get("resume_prompt")
    if not isinstance(rp, str) or not rp.strip():
        return False
    for num_k in ("since", "until", "poll_seconds", "park_count"):
        v = data.get(num_k)
        if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(float(v)):
            return False
    if int(data["park_count"]) < 1 or float(data["poll_seconds"]) <= 0:
        return False
    if isinstance(spec, dict) and "ssh_hosts" in spec:
        rt = spec.get("runtime") if isinstance(spec.get("runtime"), dict) else {}
        cand: dict[str, Any] = {
            "wait_for": wf,
            "resume_prompt": rp,
            "poll_seconds": int(data["poll_seconds"]) if float(data["poll_seconds"]).is_integer() else data["poll_seconds"],
        }
        if data.get("max_hours") is not None:
            cand["max_hours"] = data["max_hours"]
        colab_en = spec.get("colab") is True
        owned_c: Optional[list[str]] = None
        if colab_en and spec.get("job_id"):
            sd_raw = rt.get("state_dir") or (str(Path(rt["sessions_file"]).parent) if rt.get("sessions_file") else None)
            if sd_raw:
                owned_c = owned_sessions_for_job(Path(sd_raw), str(spec["job_id"]), include_stopped=True)
        norm, rej = validate_park_request(
            cand,
            ssh_hosts=spec.get("ssh_hosts") or (),
            gq_root=rt.get("gq_root"),
            park_policy="auto",
            park_count=0,
            conversation_id=conv,
            colab_enabled=colab_en,
            owned_colab_sessions=owned_c,
        )
        if rej is not None or norm is None:
            return False
    return True


def _build_status_parked(pstate: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "since": pstate["since"],
        "until": pstate["until"],
        "wait_for": pstate["wait_for"],
        "poll_seconds": int(pstate["poll_seconds"]) if float(pstate["poll_seconds"]).is_integer() else float(pstate["poll_seconds"]),
        "last_check": pstate.get("last_check"),
        "states": dict(pstate.get("states") or {}),
        "park_count": int(pstate.get("park_count") or 0),
    }
    if pstate.get("kind") == "quota":
        out["kind"] = "quota"
        out["reason"] = "quota"
        raw_qg = pstate.get("quota_group")
        if not (isinstance(raw_qg, str) and raw_qg.strip()):
            q_obj = pstate.get("quota")
            if isinstance(q_obj, dict) and isinstance(q_obj.get("group"), str) and q_obj["group"].strip():
                raw_qg = q_obj["group"]
        if isinstance(raw_qg, str) and raw_qg.strip():
            out["quota_group"] = raw_qg.strip().lower()
        elif pstate.get("engine") == ENGINE_CODEX:
            out["quota_group"] = "codex"
        elif pstate.get("engine") == ENGINE_AGY:
            out["quota_group"] = "gemini"
        if isinstance(pstate.get("quota"), dict):
            out["quota"] = dict(pstate["quota"])
        if pstate.get("quota_error_reset_at") is not None:
            out["quota_reset_at"] = pstate["quota_error_reset_at"]
        if pstate.get("quota_resumes"):
            out["quota_resumes"] = int(pstate["quota_resumes"])
    pe = int(pstate.get("poll_errors") or 0)
    if pe > 0:
        out["poll_errors"] = pe
    he = pstate.get("host_errors")
    if isinstance(he, dict) and he:
        out["host_errors"] = dict(he)
    hes = pstate.get("host_error_since")
    if isinstance(hes, dict) and hes:
        out["host_error_since"] = dict(hes)
    mp = pstate.get("missing_polls")
    if isinstance(mp, dict) and mp:
        out["missing_polls"] = {str(k): int(v) for k, v in mp.items() if isinstance(v, int) and v > 0}
    if pstate.get("wake_reason"):
        out["wake_reason"] = str(pstate["wake_reason"])
    if pstate.get("summary"):
        out["summary"] = redact_emails(str(pstate["summary"]))[:240]
    return out


def _apply_park_supervisor_decisions(
    files: JobFiles,
    sup_state: dict[str, Any],
    park_count: int,
    *,
    allow_unpark: bool = True,
) -> tuple[bool, Optional[str], Optional[dict[str, Any]], bool, list[str]]:
    """Apply unapplied supervisor decisions while PARKED (`cancel` always takes precedence over `unpark`).

    Returns `(saw_cancel, cancel_note, unpark_info, changed, log_lines)`.
    """
    decisions = read_supervisor_decisions(files)
    if not decisions:
        return False, None, None, False, []
    applied: set[str] = sup_state["applied_ids"]
    pending: list[dict[str, Any]] = []
    for d in decisions:
        if not isinstance(d, dict):
            continue
        did = d.get("id")
        if did is None or isinstance(did, bool):
            continue
        if str(did) in applied:
            continue
        act = str(d.get("action") or "").strip().lower()
        if act not in SUPERVISOR_ACTIONS or act == "continue":
            if act == "continue":
                applied.add(str(did))
            continue
        pending.append(d)
    if not pending:
        return False, None, None, False, []

    now_ep = _now()
    log_lines: list[str] = []
    saw_cancel = any(str(d.get("action") or "").strip().lower() == "cancel" for d in pending)
    cancel_note: Optional[str] = None
    unpark_info: Optional[dict[str, Any]] = None

    for d in pending:
        did = d["id"]
        applied.add(str(did))
        act = str(d.get("action") or "").strip().lower()
        by = str(d.get("by") or "coordinator")
        note = str(d.get("note") or "").strip()
        if act == "cancel":
            _record_supervisor_log(sup_state, decision_id=did, action=act, by=by, note=note, at=now_ep)
            if note:
                cancel_note = note
            suffix = f" note={note!r}" if note else ""
            log_lines.append(f"supervisor decision #{did} action=cancel while PARKED by={by}{suffix}")
        elif saw_cancel:
            tagged = f"{note} [ignored: superseded by cancel]".strip()
            _record_supervisor_log(sup_state, decision_id=did, action=act, by=by, note=tagged, at=now_ep)
            log_lines.append(f"supervisor decision #{did} action={act} while PARKED ignored (superseded by cancel)")
        elif act == "set_stall":
            new_mins = _parse_stall_minutes(d.get("minutes"))
            if new_mins is None:
                tagged = f"{note} [ignored: invalid minutes]".strip()
                _record_supervisor_log(sup_state, decision_id=did, action=act, by=by, note=tagged, at=now_ep)
                log_lines.append(f"supervisor decision #{did} action=set_stall while PARKED ignored (invalid minutes)")
                continue
            old_mins = float(sup_state["stall_minutes"])
            new_secs = new_mins * 60.0
            disp_mins = _seconds_to_stall_minutes(new_secs)
            sup_state["stall_seconds"] = new_secs
            sup_state["stall_minutes"] = disp_mins
            sup_state["stall_minutes_changed_at"] = now_ep
            _record_supervisor_log(
                sup_state, decision_id=did, action=act, by=by, note=note, at=now_ep, minutes=disp_mins,
            )
            log_lines.append(
                f"supervisor decision #{did} action=set_stall while PARKED stall_minutes={old_mins:g}->{disp_mins:g} by={by}"
            )
        elif act == "unpark":
            if not allow_unpark:
                tagged = f"{note} [ignored: already unparking]".strip()
                _record_supervisor_log(sup_state, decision_id=did, action=act, by=by, note=tagged, at=now_ep)
                log_lines.append(f"supervisor decision #{did} action=unpark ignored (already unparking)")
                continue
            raw_pc = d.get("attempt_park_count")
            stale_reason: Optional[str] = None
            if raw_pc is not None and not isinstance(raw_pc, bool):
                try:
                    req_pc = int(raw_pc)
                except (TypeError, ValueError):
                    req_pc = -1
                if req_pc != park_count:
                    stale_reason = f"stale park #{req_pc} (current: #{park_count})"
            if stale_reason is None and unpark_info is not None:
                stale_reason = "superseded by earlier unpark"
            if stale_reason is not None:
                tagged = f"{note} [ignored: {stale_reason}]".strip()
                _record_supervisor_log(sup_state, decision_id=did, action=act, by=by, note=tagged, at=now_ep)
                log_lines.append(f"supervisor decision #{did} action=unpark by={by} ignored ({stale_reason})")
                continue
            msg = str(d.get("message") or "").strip() or None
            _record_supervisor_log(sup_state, decision_id=did, action=act, by=by, note=note, at=now_ep)
            unpark_info = {"id": did, "by": by, "note": note, "message": msg, "at": now_ep}
            suffix = f" note={note!r}" if note else ""
            log_lines.append(f"supervisor decision #{did} action=unpark by={by}{suffix}")
        else:
            tagged = f"{note} [ignored: job is PARKED; use unpark or cancel]".strip()
            _record_supervisor_log(sup_state, decision_id=did, action=act, by=by, note=tagged, at=now_ep)
            log_lines.append(f"supervisor decision #{did} action={act} by={by} ignored (job is PARKED)")
    return saw_cancel, cancel_note, unpark_info, True, log_lines


def _has_pending_park_interrupt(files: JobFiles, applied_ids: set[str], park_count: int) -> bool:
    """Non-consuming peek used during in-flight SSH probe slices to abort promptly on cancel/unpark."""
    if files.cancel.exists():
        return True
    for d in read_supervisor_decisions(files):
        if not isinstance(d, dict):
            continue
        did = d.get("id")
        if did is None or isinstance(did, bool) or str(did) in applied_ids:
            continue
        act = str(d.get("action") or "").strip().lower()
        if act == "cancel":
            return True
        if act == "unpark":
            raw_pc = d.get("attempt_park_count")
            if raw_pc is None or isinstance(raw_pc, bool):
                return True
            try:
                if int(raw_pc) == park_count:
                    return True
            except (TypeError, ValueError):
                continue
    return False


def _poll_while_parked(
    *,
    spec: dict[str, Any],
    files: JobFiles,
    sw: StatusWriter,
    rt: dict[str, Any],
    sup_state: dict[str, Any],
    pstate: dict[str, Any],
    jobs_index_dir: Path,
) -> tuple[str, Optional[str]]:
    """Shared poll loop for both newly parked and recovered PARKED jobs (runs on runner main thread).

    Returns `("wake", wake_reason)`, `("cancel", cancel_reason)`, or `("external", None)`.
    """
    if pstate.get("wake_reason"):
        _clear_recover_stamp(files)
        return "wake", str(pstate["wake_reason"])

    park_count = int(pstate["park_count"])
    wait_for = list(pstate["wait_for"])
    poll_seconds = int(pstate["poll_seconds"])
    until_ep = float(pstate["until"])
    gq_root = rt.get("gq_root")
    last_hb = time.monotonic()
    last_title = float(sup_state.get("last_title_refresh_mono") or time.monotonic())
    loop_started_mono = time.monotonic()
    stamp_cleared = False
    consec_errors = 0
    first_error_mono: Optional[float] = None
    next_poll_mono = 0.0  # immediate initial check (live and post-recovery)

    def _persist_park(*, force_status: bool = False) -> bool:
        pstate["sup_state"] = _serialize_sup_state(sup_state)
        try:
            atomic_write_json(files.park_state, pstate)
        except OSError as exc:
            _append_runner_log(files, f"park_state.json write error (will retry): {exc}")
        parked_view = _build_status_parked(pstate)
        wf_desc = summarize_wait_for(wait_for, pstate.get("states"))
        fields: dict[str, Any] = {
            "status": JobStatus.PARKED.value,
            "active_tool": None,
            "agy_pid": None,
            "agy_identity": None,
            "waiting_for": f"parked: waiting on {wf_desc}",
            "parked": parked_view,
            "park_count": park_count,
            "park_resumes": int(pstate.get("park_resumes") or 0),
            "stall_minutes": sup_state["stall_minutes"],
        }
        if sup_state.get("stall_minutes_changed_at") is not None:
            fields["stall_minutes_changed_at"] = sup_state["stall_minutes_changed_at"]
        if sup_state["supervisor_log"]:
            fields["supervisor_log"] = list(sup_state["supervisor_log"])
        if sup_state["stall_alert"] is not None:
            fields["stall_alert"] = dict(sup_state["stall_alert"])
        if sup_state["last_stall"] is not None:
            fields["last_stall"] = dict(sup_state["last_stall"])
        return _safe_sw_update(sw, force=force_status, **fields)

    def _probe_tick() -> bool:
        nonlocal last_hb
        now_m = time.monotonic()
        if now_m - last_hb >= 10.0:
            last_hb = now_m
            if not _safe_sw_update(sw, force=True) and sw.externally_terminated:
                return True
        if sw.externally_terminated:
            return True
        return _has_pending_park_interrupt(files, sup_state["applied_ids"], park_count)

    def _check_controls() -> Optional[tuple[str, Optional[str]]]:
        if sw.externally_terminated or is_terminal_value(read_status(files).get("status")):
            return "external", None
        saw_c, c_note, unpark_info, changed, logs = _apply_park_supervisor_decisions(
            files, sup_state, park_count, allow_unpark=True,
        )
        for lm in logs:
            _append_runner_log(files, lm)
        if saw_c:
            reason = _cancel_reason(files) or (f"Cancelled: {c_note}" if c_note else "Cancelled while parked.")
            return "cancel", reason
        if files.cancel.exists():
            return "cancel", _cancel_reason(files) or "Cancelled while parked."
        if unpark_info is not None:
            pstate["wake_reason"] = "unpark"
            pstate["wake_by"] = unpark_info.get("by")
            pstate["wake_note"] = unpark_info.get("note")
            pstate["wake_message"] = unpark_info.get("message")
            _persist_park(force_status=True)
            return "wake", "unpark"
        if changed:
            _persist_park(force_status=True)
        return None

    def _run_one_probe() -> tuple[bool, bool, bool]:
        """Run one remote poll across hosts & Colab sessions. Returns `(aborted, all_met, any_failed)`."""
        nonlocal stamp_cleared
        has_colab_items = any(isinstance(x, dict) and isinstance(x.get("colab"), dict) for x in wait_for)
        colab_fn = None
        if has_colab_items:
            colab_cfg = config_from_runner_rt(rt)
            colab_fn = lambda sess, c_items, prev_st, to, tcb: _probe_park_colab(  # noqa: E731
                colab_cfg, sess, c_items, prev_states=prev_st, timeout=to, tick_cb=tcb
            )
        res = poll_wait_for(
            wait_for,
            gq_root=gq_root,
            prev_states=pstate.get("states"),
            prev_host_errors=pstate.get("host_errors"),
            prev_host_error_since=pstate.get("host_error_since"),
            prev_missing_polls=pstate.get("missing_polls"),
            prev_colab_errors=pstate.get("colab_errors"),
            probe_fn=_probe_park_host,
            colab_probe_fn=colab_fn,
            tick_cb=_probe_tick,
        )
        if res["aborted"]:
            return True, False, False
        pstate["last_check"] = _now()
        pstate["states"] = res["states"]
        pstate["host_errors"] = res["host_errors"]
        pstate["host_error_since"] = res["host_error_since"]
        pstate["missing_polls"] = res["missing_polls"]
        if res.get("colab_errors"):
            pstate["colab_errors"] = res["colab_errors"]
        else:
            pstate.pop("colab_errors", None)
        pstate["poll_errors"] = int(pstate.get("poll_errors") or 0) + int(res["errors_this_poll"])
        if not stamp_cleared:
            _clear_recover_stamp(files)
            stamp_cleared = True
        if res["errors_this_poll"] > 0:
            _append_runner_log(files, f"park #{park_count} probe error(s): {res['host_errors']}")
        any_failed = bool(res.get("any_failed"))
        if any_failed:
            pstate["wake_reason"] = "colab_failed"
        elif res["all_met"]:
            pstate["wake_reason"] = "all_met"
        _persist_park(force_status=True)
        return False, bool(res["all_met"]), any_failed

    while True:
        try:
            ctrl = _check_controls()
            if ctrl is not None:
                return ctrl

            now_ep = time.time()
            now_m = time.monotonic()

            if not stamp_cleared and (now_m - loop_started_mono) >= 30.0:
                _clear_recover_stamp(files)
                stamp_cleared = True

            if now_ep >= until_ep:
                last_chk = pstate.get("last_check")
                stale = last_chk is None or (now_ep - float(last_chk)) >= float(poll_seconds)
                if stale:
                    aborted, all_met, any_failed = _run_one_probe()
                    if aborted:
                        continue
                    if any_failed:
                        _append_runner_log(files, f"park #{park_count} colab condition failed at deadline")
                        return "wake", "colab_failed"
                    if all_met:
                        _append_runner_log(files, f"park #{park_count} all conditions met at deadline")
                        return "wake", "all_met"
                pstate["wake_reason"] = "timeout"
                _persist_park(force_status=True)
                _append_runner_log(files, f"park #{park_count} timed out (until={until_ep})")
                return "wake", "timeout"

            if now_m >= next_poll_mono:
                aborted, all_met, any_failed = _run_one_probe()
                last_hb = time.monotonic()
                if aborted:
                    continue
                if any_failed:
                    _append_runner_log(files, f"park #{park_count} waking early: colab condition failed")
                    return "wake", "colab_failed"
                if all_met:
                    _append_runner_log(files, f"park #{park_count} all waited-on conditions met")
                    return "wake", "all_met"
                next_poll_mono = time.monotonic() + _park_sleep_seconds(poll_seconds)

            if now_m - last_title >= _TITLE_REFRESH_S:
                last_title = now_m
                sup_state["last_title_refresh_mono"] = now_m
                updated_cs = _refresh_claude_session_title(sw, spec, jobs_index_dir)
                if updated_cs is not None:
                    _safe_sw_update(sw, force=True, claude_session=updated_cs)

            if now_m - last_hb >= 10.0:
                last_hb = now_m
                if not _safe_sw_update(sw, force=True) and sw.externally_terminated:
                    return "external", None

            consec_errors = 0
            first_error_mono = None
        except Exception as exc:  # noqa: BLE001 - transient I/O errors must not kill a multi-day park
            consec_errors += 1
            now_err = time.monotonic()
            if first_error_mono is None:
                first_error_mono = now_err
            _append_runner_log(
                files,
                f"park #{park_count} tick error #{consec_errors}: {type(exc).__name__}: {exc}",
            )
            if (consec_errors >= _PARK_MAX_CONSEC_TICK_ERRORS
                    and (now_err - first_error_mono) >= _PARK_MAX_ERROR_WINDOW_S):
                raise RuntimeError(
                    f"Parked poll loop failed {consec_errors} consecutive times: {type(exc).__name__}: {exc}"
                ) from exc

        sleep_for = _PARK_TICK_SLICE_S
        rem_until = until_ep - time.time()
        if 0 < rem_until < sleep_for:
            sleep_for = max(0.05, rem_until)
        rem_poll = next_poll_mono - time.monotonic()
        if 0 < rem_poll < sleep_for:
            sleep_for = max(0.05, rem_poll)
        time.sleep(sleep_for)


def _quota_sleep_seconds(poll_seconds: float) -> float:
    """Sleep duration between `agy usage` quota probes (small jitter in prod, deterministic when < 5s)."""
    base = max(0.05, float(poll_seconds))
    if base < 5.0:
        return base
    spread = min(15.0, base * 0.10)
    return max(1.0, base + random.uniform(-spread, spread))


def _poll_while_quota_parked(
    *,
    spec: dict[str, Any],
    files: JobFiles,
    sw: StatusWriter,
    rt: dict[str, Any],
    sup_state: dict[str, Any],
    pstate: dict[str, Any],
    jobs_index_dir: Path,
    just_entered: bool = False,
) -> tuple[str, Optional[str]]:
    """Read-only `agy usage` poll loop for automatic quota recovery (runs on runner main thread).

    Returns `("wake", wake_reason)`, `("quota_timeout", reason)`, `("cancel", reason)`, or `("external", None)`.
    """
    if pstate.get("wake_reason"):
        _clear_recover_stamp(files)
        return "wake", str(pstate["wake_reason"])

    park_count = int(pstate.get("park_count") or 0)
    poll_seconds = max(0.05, float(pstate["poll_seconds"]))
    deadline_ep = float(pstate["quota_deadline"])
    reset_at_raw = pstate.get("quota_error_reset_at")
    reset_at: Optional[float] = (
        float(reset_at_raw)
        if isinstance(reset_at_raw, (int, float)) and not isinstance(reset_at_raw, bool) and math.isfinite(float(reset_at_raw))
        else None
    )
    backoff_raw = pstate.get("quota_backoff_until")
    backoff_until: Optional[float] = (
        float(backoff_raw)
        if isinstance(backoff_raw, (int, float)) and not isinstance(backoff_raw, bool) and math.isfinite(float(backoff_raw))
        else None
    )
    group = str(pstate.get("quota_group") or "gemini")
    # codex has no usage command: wake at the parsed (or shared) reset time, else when the backoff elapses.
    is_codex = group == "codex"
    if is_codex and not (isinstance(pstate.get("quota"), dict) and pstate["quota"]):
        pstate["quota"] = {"group": "codex"}
    last_shared_read = 0.0
    shared_reset: Optional[float] = None
    agy_argv = list(rt["agy_argv"])
    state_dir = Path(rt["state_dir"]) if rt.get("state_dir") else Path(rt["sessions_file"]).parent
    locks_dir = Path(rt["locks_dir"])
    cache_ttl = min(60.0, poll_seconds * 0.5) if poll_seconds >= 2.0 else 0.0

    last_hb = time.monotonic()
    last_title = float(sup_state.get("last_title_refresh_mono") or time.monotonic())
    loop_started_mono = time.monotonic()
    stamp_cleared = False
    consec_errors = 0
    first_error_mono: Optional[float] = None

    def _persist_quota(*, force_status: bool = False) -> bool:
        pstate["sup_state"] = _serialize_sup_state(sup_state)
        try:
            atomic_write_json(files.park_state, pstate)
        except OSError as exc:
            _append_runner_log(files, f"quota park_state.json write error (will retry): {exc}")
        parked_view = _build_status_parked(pstate)
        q_desc = format_quota_summary(
            pstate.get("quota"),
            reset_at=(max(x for x in (reset_at, shared_reset) if x is not None)
                      if (reset_at is not None or shared_reset is not None) else backoff_until),
        )
        fields: dict[str, Any] = {
            "status": JobStatus.PARKED.value,
            "active_tool": None,
            "agy_pid": None,
            "agy_identity": None,
            "waiting_for": f"parked: waiting on {q_desc}",
            "parked": parked_view,
            "stall_minutes": sup_state["stall_minutes"],
        }
        if park_count > 0:
            fields["park_count"] = park_count
        if pstate.get("quota_resumes"):
            fields["quota_resumes"] = int(pstate["quota_resumes"])
        if pstate.get("quota_seconds_total"):
            fields["quota_seconds_total"] = round(float(pstate["quota_seconds_total"]), 1)
        if sup_state.get("stall_minutes_changed_at") is not None:
            fields["stall_minutes_changed_at"] = sup_state["stall_minutes_changed_at"]
        if sup_state["supervisor_log"]:
            fields["supervisor_log"] = list(sup_state["supervisor_log"])
        if sup_state["stall_alert"] is not None:
            fields["stall_alert"] = dict(sup_state["stall_alert"])
        if sup_state["last_stall"] is not None:
            fields["last_stall"] = dict(sup_state["last_stall"])
        return _safe_sw_update(sw, force=force_status, **fields)

    def _check_controls() -> Optional[tuple[str, Optional[str]]]:
        if sw.externally_terminated or is_terminal_value(read_status(files).get("status")):
            return "external", None
        saw_c, c_note, unpark_info, changed, logs = _apply_park_supervisor_decisions(
            files, sup_state, park_count, allow_unpark=True,
        )
        for lm in logs:
            _append_runner_log(files, lm)
        if saw_c:
            reason = _cancel_reason(files) or (f"Cancelled: {c_note}" if c_note else "Cancelled while quota-parked.")
            return "cancel", reason
        if files.cancel.exists():
            return "cancel", _cancel_reason(files) or "Cancelled while quota-parked."
        if unpark_info is not None:
            pstate["wake_reason"] = "unpark"
            pstate["wake_by"] = unpark_info.get("by")
            pstate["wake_note"] = unpark_info.get("note")
            pstate["wake_message"] = unpark_info.get("message")
            _persist_quota(force_status=True)
            return "wake", "unpark"
        if changed:
            _persist_quota(force_status=True)
        return None

    def _run_one_quota_probe(*, force: bool = False) -> dict[str, Any]:
        nonlocal stamp_cleared
        res = cached_probe_agy_usage(
            agy_argv,
            state_dir=state_dir,
            locks_dir=locks_dir,
            group=group,
            max_age_seconds=cache_ttl,
            force=force,
            probe_fn=_probe_agy_usage,
        )
        sanitized: dict[str, Any] = {
            "group": str(res.get("group") or group),
            "five_hour_pct": res.get("five_hour_pct"),
            "weekly_pct": res.get("weekly_pct"),
            "five_hour_reset": res.get("five_hour_reset"),
            "weekly_reset": res.get("weekly_reset"),
            "ok": bool(res.get("ok")),
            "available": bool(res.get("available")),
            "probed_at": res.get("probed_at"),
        }
        for dis_k in ("five_hour_disabled", "weekly_disabled"):
            if res.get(dis_k) is True:
                sanitized[dis_k] = True
        if res.get("error"):
            sanitized["error"] = redact_emails(res.get("error"))[:200]
        pstate["quota"] = sanitized
        pstate["last_check"] = _now()
        pstate["states"] = {
            "quota": "available" if sanitized["available"] else ("error" if not sanitized["ok"] else "exhausted")
        }
        if not sanitized["ok"]:
            pstate["poll_errors"] = int(pstate.get("poll_errors") or 0) + 1
            _append_runner_log(
                files,
                f"quota probe error ({group}): {sanitized.get('error') or 'unavailable'}",
            )
        if not stamp_cleared:
            _clear_recover_stamp(files)
            stamp_cleared = True
        _persist_quota(force_status=True)
        return sanitized

    # On fresh 429 entry, run one immediate probe ONLY to populate visible quota % in status.json,
    # then wait one poll interval (or until parsed reset_at) before waking so stale usage caches
    # cannot cause an immediate 429 tight loop. On crash recovery (`just_entered=False`), probe and
    # wake immediately if quota is already available.
    if just_entered and not is_codex:
        try:
            _run_one_quota_probe(force=False)
        except Exception as exc:  # noqa: BLE001
            _append_runner_log(files, f"initial quota probe error: {type(exc).__name__}: {redact_emails(exc)}")
        next_poll_mono = time.monotonic() + _quota_sleep_seconds(poll_seconds)
    else:
        next_poll_mono = 0.0

    while True:
        try:
            ctrl = _check_controls()
            if ctrl is not None:
                return ctrl

            now_ep = time.time()
            now_m = time.monotonic()

            if not stamp_cleared and (now_m - loop_started_mono) >= 30.0:
                _clear_recover_stamp(files)
                stamp_cleared = True

            in_backoff = backoff_until is not None and now_ep < backoff_until

            if is_codex:
                if now_m - last_shared_read >= 30.0 or last_shared_read == 0.0:
                    last_shared_read = now_m
                    sh = read_codex_quota_state(state_dir).get("reset_at")
                    shared_reset = float(sh) if isinstance(sh, (int, float)) and not isinstance(sh, bool) and sh > now_ep else None
                    if not stamp_cleared:
                        _clear_recover_stamp(files)
                        stamp_cleared = True
                eff_reset = max(x for x in (reset_at, shared_reset) if x is not None) if (
                    reset_at is not None or shared_reset is not None) else None
                c_wake: Optional[str] = None
                if eff_reset is not None:
                    if now_ep >= eff_reset:
                        c_wake = "reset_time"
                elif backoff_until is None or now_ep >= backoff_until:
                    c_wake = "backoff_elapsed"
                if c_wake is not None:
                    pstate["wake_reason"] = c_wake
                    pstate["last_check"] = _now()
                    _persist_quota(force_status=True)
                    _append_runner_log(files, f"codex quota-wait waking ({c_wake})")
                    return "wake", c_wake
                if now_ep >= deadline_ep:
                    waited_h = round(max(0.0, now_ep - float(pstate["quota_started_at"])) / 3600.0, 2)
                    msg = (f"codex/ChatGPT usage limit still in force after waiting {waited_h}h "
                           f"(reset {eff_reset or 'unknown'}).")
                    _append_runner_log(files, f"quota-wait expired: {msg}")
                    return "quota_timeout", msg
                if now_m - last_hb >= 10.0:
                    last_hb = now_m
                    if not _safe_sw_update(sw, force=True) and sw.externally_terminated:
                        return "external", None
                if now_m - last_title >= _TITLE_REFRESH_S:
                    last_title = now_m
                    sup_state["last_title_refresh_mono"] = now_m
                    updated_cs = _refresh_claude_session_title(sw, spec, jobs_index_dir)
                    if updated_cs is not None:
                        _safe_sw_update(sw, force=True, claude_session=updated_cs)
                consec_errors = 0
                first_error_mono = None
                time.sleep(_PARK_TICK_SLICE_S)
                continue

            if reset_at is not None and now_ep >= reset_at and not in_backoff:
                pstate["wake_reason"] = "reset_time"
                _persist_quota(force_status=True)
                _append_runner_log(files, f"quota-wait waking at parsed reset time ({reset_at})")
                return "wake", "reset_time"

            if now_ep >= deadline_ep:
                final_res = _run_one_quota_probe(force=True)
                ctrl_after = _check_controls()
                if ctrl_after is not None:
                    return ctrl_after
                if final_res.get("available") and not in_backoff:
                    pstate["wake_reason"] = "quota_available"
                    _persist_quota(force_status=True)
                    _append_runner_log(
                        files,
                        f"quota-wait final probe at deadline showed available ({format_quota_summary(final_res)}); waking",
                    )
                    return "wake", "quota_available"
                waited_h = round(max(0.0, now_ep - float(pstate["quota_started_at"])) / 3600.0, 2)
                max_h = float(pstate.get("quota_max_hours") or DEFAULT_QUOTA_MAX_HOURS)
                msg = (
                    f"Quota remained exhausted after waiting {waited_h}h (max {max_h:g}h); "
                    f"last {format_quota_summary(pstate.get('quota'))}."
                )
                _append_runner_log(files, f"quota-wait expired: {msg}")
                return "quota_timeout", msg

            if now_m >= next_poll_mono:
                res = _run_one_quota_probe(force=False)
                last_hb = time.monotonic()
                ctrl_after = _check_controls()
                if ctrl_after is not None:
                    return ctrl_after
                if res.get("available"):
                    if not in_backoff:
                        pstate["wake_reason"] = "quota_available"
                        _persist_quota(force_status=True)
                        _append_runner_log(
                            files,
                            f"quota-wait waking: {format_quota_summary(res)}",
                        )
                        return "wake", "quota_available"
                    _append_runner_log(
                        files,
                        f"quota probe available ({format_quota_summary(res)}) but in contradiction backoff "
                        f"until {backoff_until}",
                    )
                next_poll_mono = time.monotonic() + _quota_sleep_seconds(poll_seconds)

            if now_m - last_title >= _TITLE_REFRESH_S:
                last_title = now_m
                sup_state["last_title_refresh_mono"] = now_m
                updated_cs = _refresh_claude_session_title(sw, spec, jobs_index_dir)
                if updated_cs is not None:
                    _safe_sw_update(sw, force=True, claude_session=updated_cs)

            if now_m - last_hb >= 10.0:
                last_hb = now_m
                if not _safe_sw_update(sw, force=True) and sw.externally_terminated:
                    return "external", None

            consec_errors = 0
            first_error_mono = None
        except Exception as exc:  # noqa: BLE001 - transient I/O errors must not kill a long quota wait
            consec_errors += 1
            now_err = time.monotonic()
            if first_error_mono is None:
                first_error_mono = now_err
            _append_runner_log(
                files,
                f"quota-wait tick error #{consec_errors}: {type(exc).__name__}: {redact_emails(exc)}",
            )
            if (consec_errors >= _PARK_MAX_CONSEC_TICK_ERRORS
                    and (now_err - first_error_mono) >= _PARK_MAX_ERROR_WINDOW_S):
                raise RuntimeError(
                    f"Quota-wait poll loop failed {consec_errors} consecutive times: {type(exc).__name__}: {redact_emails(exc)}"
                ) from exc

        sleep_for = _PARK_TICK_SLICE_S
        now_s = time.time()
        for target_ep in (deadline_ep, reset_at, backoff_until):
            if target_ep is not None:
                rem = target_ep - now_s
                if 0 < rem < sleep_for:
                    sleep_for = max(0.05, rem)
        rem_poll = next_poll_mono - time.monotonic()
        if 0 < rem_poll < sleep_for:
            sleep_for = max(0.05, rem_poll)
        time.sleep(sleep_for)


def _parse_nonneg_int_clamped(raw: Any, default: int, maximum: int) -> int:
    if raw is None or isinstance(raw, bool):
        return default
    try:
        val = int(raw)
    except (TypeError, ValueError, OverflowError):
        return default
    return max(0, min(val, maximum))


def _archive_failed_attempt_for_retry(
    files: JobFiles,
    spec: dict[str, Any],
    sw: StatusWriter,
    tracker: StreamTracker,
    *,
    prev_attempt: int,
    err_text: str,
    stderr_text: str,
    engine_now: str,
    failed_at: float,
) -> bool:
    """Archive a failed attempt into `<job_dir>/attempts/<prev_attempt>/` before an in-place auto-retry.

    Matches the manual `continue` archive layout (`status.json`, `full_result.json`, `result_summary.json`).
    Returns False on filesystem error after cleaning any `.tmp` directory so the caller never mutates state.
    """
    att_dir = files.attempts_dir / str(prev_attempt)
    tmp_att_dir = files.attempts_dir / f"{prev_attempt}.tmp"
    old_att_dir = files.attempts_dir / f"{prev_attempt}.old"
    clean_err = redact_emails(err_text)
    moved_old = False
    try:
        if tmp_att_dir.exists():
            shutil.rmtree(tmp_att_dir, ignore_errors=True)
        if old_att_dir.exists():
            shutil.rmtree(old_att_dir, ignore_errors=True)
        tmp_att_dir.mkdir(parents=True, exist_ok=True)
        if files.status.is_file():
            shutil.copy2(files.status, tmp_att_dir / "status.json")
        snap_status = dict(sw.data)
        snap_status.update(
            status=JobStatus.FAILED.value,
            attempt=prev_attempt,
            error=clean_err,
            finished_at=failed_at,
            tool_calls=tracker.tool_calls,
            tool_errors=tracker.tool_errors,
            tokens=tracker.tokens,
            recent_trace=list(tracker.trace),
            launch_commands=tracker.launches[-10:],
            active_tool=None,
            waiting_for=None,
            waiting=None,
            slot=None,
        )
        write_full_result(
            files, spec, snap_status, tracker, None, stderr_text,
            output_path=tmp_att_dir / "full_result.json",
        )
        res_summary: dict[str, Any] = {
            "job_id": spec.get("job_id") or snap_status.get("job_id"),
            "attempt": prev_attempt,
            "status": JobStatus.FAILED.value,
            "outcome": None,
            "summary": None,
            "error": clean_err[:300] if clean_err else None,
            "tool_calls": int(tracker.tool_calls),
            "tokens": int(tracker.tokens),
            "finished_at": failed_at,
            "engine": engine_now,
            "auto_retry": True,
        }
        atomic_write_json(tmp_att_dir / "result_summary.json", res_summary)
        if att_dir.exists():
            att_dir.rename(old_att_dir)
            moved_old = True
        tmp_att_dir.rename(att_dir)
        if moved_old:
            shutil.rmtree(old_att_dir, ignore_errors=True)
        return True
    except OSError as exc:
        if moved_old and old_att_dir.exists() and not att_dir.exists():
            try:
                old_att_dir.rename(att_dir)
            except OSError:
                pass
        shutil.rmtree(tmp_att_dir, ignore_errors=True)
        _append_runner_log(files, f"agy 404 auto-retry aborted: could not archive attempt {prev_attempt}: {exc}")
        return False


def _sleep_agy_404_retry_pause(
    files: JobFiles,
    sw: StatusWriter,
    sup_state: dict[str, Any],
    *,
    delay_s: float,
    turn_retry_num: int,
    max_retries: int,
    err_404_text: str,
) -> tuple[str, Optional[str]]:
    """Interruptible pause before an agy 404 auto-retry (keeps heartbeats fresh and processes supervisor.json).

    Returns `("proceed", nudge_msg_or_none)`, `("cancel", reason)`, or `("external", None)`.
    """
    delay = max(0.0, float(delay_s))
    short_404 = redact_emails(" ".join(err_404_text.split()))[:160]
    _safe_sw_update(
        sw,
        force=True,
        active_tool=None,
        agy_pid=None,
        agy_identity=None,
        waiting=None,
        waiting_for=(
            f"agy 404 NOT_FOUND; auto-retrying in {int(round(delay))}s "
            f"(retry {turn_retry_num}/{max_retries})"
        ),
    )
    if sw.externally_terminated:
        return "external", None

    wait_end = time.monotonic() + delay
    last_hb = time.monotonic()
    applied: set[str] = sup_state["applied_ids"]

    while True:
        if sw.externally_terminated or is_terminal_value(read_status(files).get("status")):
            return "external", None
        # Check supervisor.json decisions (cancel > set_stall / nudge; ignore wait / unpark).
        decisions = read_supervisor_decisions(files)
        cancel_note: Optional[str] = None
        nudge_msg: Optional[str] = None
        saw_nudge = False
        sup_changed = False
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
            if act == "continue":
                applied.add(key)
                continue
            applied.add(key)
            by = str(d.get("by") or "coordinator")
            note = str(d.get("note") or "").strip()
            now_ep = _now()
            if act == "cancel":
                _record_supervisor_log(sup_state, decision_id=did, action="cancel", by=by, note=note, at=now_ep)
                cancel_note = note or cancel_note
                sup_changed = True
            elif act == "set_stall":
                raw_m = d.get("minutes")
                try:
                    m_val = float(raw_m) if raw_m is not None and not isinstance(raw_m, bool) else None
                except (TypeError, ValueError):
                    m_val = None
                if m_val is not None and math.isfinite(m_val) and m_val > 0:
                    m_clamped = min(m_val, float(MAX_STALL_MINUTES))
                    sup_state["stall_minutes"] = round(m_clamped, 2)
                    sup_state["stall_seconds"] = m_clamped * 60.0
                    sup_state["stall_minutes_changed_at"] = now_ep
                    _record_supervisor_log(
                        sup_state, decision_id=did, action="set_stall", by=by,
                        note=note, at=now_ep, minutes=sup_state["stall_minutes"],
                    )
                    sup_changed = True
            elif act == "nudge":
                saw_nudge = True
                raw_msg = d.get("message")
                if isinstance(raw_msg, str) and raw_msg.strip():
                    nudge_msg = raw_msg.strip()
                _record_supervisor_log(sup_state, decision_id=did, action="nudge", by=by, note=note, at=now_ep)
                sup_changed = True
            else:
                ig_note = f"{note} [ignored: agy 404 retry pause]".strip()
                _record_supervisor_log(sup_state, decision_id=did, action=act, by=by, note=ig_note, at=now_ep)
                sup_changed = True

        if cancel_note is not None or files.cancel.exists():
            base_c = _cancel_reason(files) or (f"Cancelled: {cancel_note}" if cancel_note else "Cancelled.")
            return "cancel", f"{base_c} (during agy 404 retry pause; prior error: {short_404})"
        if sup_changed:
            upd_s: dict[str, Any] = {
                "stall_minutes": sup_state["stall_minutes"],
                "supervisor_log": list(sup_state["supervisor_log"]),
            }
            if sup_state.get("stall_minutes_changed_at") is not None:
                upd_s["stall_minutes_changed_at"] = sup_state["stall_minutes_changed_at"]
            _safe_sw_update(sw, force=True, **upd_s)
        if saw_nudge:
            _append_runner_log(files, "agy 404 retry pause woken early by supervisor nudge")
            return "proceed", nudge_msg

        now_m = time.monotonic()
        rem = wait_end - now_m
        if rem <= 0.0:
            return "proceed", None
        if now_m - last_hb >= 10.0:
            last_hb = now_m
            ok_hb = _safe_sw_update(
                sw,
                force=True,
                waiting_for=(
                    f"agy 404 NOT_FOUND; auto-retrying in {int(max(0, round(rem)))}s "
                    f"(retry {turn_retry_num}/{max_retries})"
                ),
            )
            if not ok_hb and sw.externally_terminated:
                return "external", None
        time.sleep(min(0.5, max(0.01, rem)))


def _execute(
    spec: dict[str, Any],
    files: JobFiles,
    sw: StatusWriter,
    rt: dict[str, Any],
    locks: _LockHolder,
    *,
    recovered_park_state: Optional[dict[str, Any]] = None,
    continue_state: Optional[dict[str, Any]] = None,
) -> None:
    sessions = SessionStore(Path(rt["sessions_file"]), Path(rt["locks_dir"]) / "sessions.lock")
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

    # Treat a missing `park_policy` in spec.json as "off" so specs written by older v0.7.0 servers
    # cannot unexpectedly park under a newly upgraded runner.
    raw_policy = spec.get("park_policy")
    park_policy = str(raw_policy).strip().lower() if isinstance(raw_policy, str) and raw_policy.strip() else "off"

    current_codex_models = _current_codex_models(spec, rt)
    allowed_model_set = _rt_engine_models(rt, codex_models_override=current_codex_models)
    codex_upgraded_logged: set[tuple[str, str]] = set()

    def _resolve_codex_model(model_id: str, *, context: str = "") -> str:
        """When a codex job resumes/continues/wakes on a model not in the current allowed codex list,
        run it on RECOMMENDED_CODEX_MODEL instead, log once, and do not fail."""
        if engine_for_runtime(model_id, rt) != ENGINE_CODEX:
            return model_id
        if model_id in current_codex_models:
            return model_id
        target = RECOMMENDED_CODEX_MODEL
        key = (model_id, target)
        if key not in codex_upgraded_logged:
            codex_upgraded_logged.add(key)
            allowed_desc = ", ".join(current_codex_models) if current_codex_models else "(none)"
            ctx = f" ({context})" if context else ""
            _append_runner_log(
                files,
                f"codex model {model_id!r} is not in current allowed codex models [{allowed_desc}]; "
                f"running on {target!r} instead{ctx}",
            )
        return target

    spec_engine = engine_for_runtime(spec["model"], rt)
    codex_argv = [str(x) for x in (rt.get("codex_argv") or []) if isinstance(x, str)]
    codex_version: Optional[str] = None
    raw_prm = spec.get("park_resume_model")
    configured_park_resume_model: Optional[str] = None
    if isinstance(raw_prm, str) and raw_prm.strip():
        cand_prm = raw_prm.strip()
        if cand_prm in allowed_model_set:
            configured_park_resume_model = cand_prm
        elif engine_for_runtime(cand_prm, rt) == ENGINE_CODEX:
            configured_park_resume_model = _resolve_codex_model(cand_prm, context="park_resume_model")
        else:
            _append_runner_log(
                files,
                f"ignoring unsupported park_resume_model={cand_prm!r} in spec.json; keeping {spec['model']!r}",
            )

    tracker = StreamTracker(
        int(rt["max_tool_calls"]),
        int(rt["max_consecutive_failures"]),
        fuse_name=str(rt.get("fuse_mcp_name") or "ztc-fuse"),
        known_mcp_servers=servers.keys(),
    )

    sw_init = sw.data
    job_attempt = int(sw_init.get("attempt") or 1)
    continues = int(sw_init.get("continues") or 0)
    auto_retries = int(sw_init.get("auto_retries") or 0)
    reopened_via_continue = (continue_state is not None)
    agy_404_max_retries = _parse_nonneg_int_clamped(
        rt.get("agy_404_retries"), DEFAULT_AGY_404_RETRIES, MAX_AGY_404_RETRIES,
    )
    max_continues_limit = _parse_nonneg_int_clamped(
        rt.get("max_continues"), DEFAULT_MAX_CONTINUES, MAX_CONTINUES_CAP,
    )
    attempts_list: list[dict[str, Any]] = [
        dict(a) for a in (sw_init.get("attempts") or []) if isinstance(a, dict)
    ]

    pending_park: Optional[dict[str, Any]] = None
    pending_park_just_entered = False
    base_conversation_id: Optional[str] = None
    continue_file_name: Optional[str] = None
    continue_requested_model: Optional[str] = None
    continue_model_fallback = False
    continue_actual_model: Optional[str] = None
    continue_model_recorded = False
    executed_agy = False
    wrote_attempt_marker = (job_attempt <= 1)
    conv_lost_retried = False
    conv_lost_occurred = False
    conv_forked_occurred = False
    skip_session_upsert = False
    active_prompt_file = "prompt.md"

    quota_started_at: Optional[float] = None
    quota_deadline: Optional[float] = None
    quota_resumes = 0
    quota_seconds_total = 0.0
    quota_contradictions = 0
    quota_last_resume_at: Optional[float] = None
    quota_terminal_error: Optional[str] = None
    prompt_override: Optional[str] = None
    pending_nudge_prompt: Optional[str] = None
    turn_404_retries = 0
    is_404_retry_turn = False
    agy_404_exhausted = False
    base_turn_prompt: str = default_agy_prompt(files.prompt)

    # Engine state (v1.6): `engine_now` = engine of the conversation in `tracker.conversation_id`;
    # `conversations` = {engine: conversation id} of this job (an engine switch keeps the other engine's id).
    engine_now: str = spec_engine
    conversations: dict[str, str] = {}
    raw_esw = sw_init.get("engine_switches")
    engine_switches: list[dict[str, Any]] = (
        [dict(x) for x in raw_esw if isinstance(x, dict)][-_MAX_ENGINE_SWITCH_LOG:] if isinstance(raw_esw, list) else []
    )
    handover_count = int(sw_init.get("handovers") or 0)
    pending_handover: Optional[dict[str, Any]] = None
    switch_restore: Optional[dict[str, Any]] = None
    raw_tu = sw_init.get("token_usage")
    token_usage: dict[str, Any] = dict(raw_tu) if isinstance(raw_tu, dict) else {}
    # Per-thread cumulative-usage baselines (only used if codex reports cumulative usage; see CODEX_USAGE_PER_TURN).
    codex_usage_baselines: dict[str, dict[str, int]] = {}
    codex_backoff_level = 0
    codex_repair_done = False
    codex_auth_retried = False
    raw_ae = sw_init.get("attempt_engines")
    attempt_engines: list[str] = (
        [str(x) for x in raw_ae if isinstance(x, str)]
        if isinstance(raw_ae, list) and int(sw_init.get("attempt_engines_of") or 0) == job_attempt else []
    )
    forced_quota: Optional[tuple[JobStatus, str]] = None
    forced_reset_at: Optional[float] = None

    if recovered_park_state is not None:
        pending_park = dict(recovered_park_state)
        tracker.restore_snapshot(pending_park.get("tracker") or {})
        if not tracker.conversation_id and isinstance(pending_park.get("conversation_id"), str):
            tracker.conversation_id = pending_park["conversation_id"]
        base_conversation_id = (
            str(pending_park.get("base_conversation_id")).strip()
            if isinstance(pending_park.get("base_conversation_id"), str) and str(pending_park.get("base_conversation_id")).strip()
            else tracker.conversation_id
        )
        sup_state = _restore_sup_state(pending_park.get("sup_state"), stall_seconds)
        initial_resume_id = pending_park.get("initial_resume_id")
        expected_conv = pending_park.get("expected_conv", initial_resume_id)
        session_upserted = bool(pending_park.get("session_upserted"))
        skip_session_upsert = bool(pending_park.get("skip_session_upsert"))
        resumes = int(pending_park.get("resumes") or 0)
        park_count = int(pending_park.get("park_count") or 0)
        park_resumes = int(pending_park.get("park_resumes") or 0)
        parked_seconds_total = float(pending_park.get("parked_seconds_total") or 0.0)
        raw_prms = pending_park.get("park_resume_models")
        park_resume_models: list[dict[str, Any]] = (
            [dict(x) for x in raw_prms if isinstance(x, dict)] if isinstance(raw_prms, list) else []
        )
        model_switch_disabled = bool(pending_park.get("model_switch_disabled"))
        if isinstance(pending_park.get("attempt"), int) and not isinstance(pending_park.get("attempt"), bool):
            job_attempt = int(pending_park["attempt"])
        if isinstance(pending_park.get("continues"), int) and not isinstance(pending_park.get("continues"), bool):
            continues = int(pending_park["continues"])
        if isinstance(pending_park.get("auto_retries"), int) and not isinstance(pending_park.get("auto_retries"), bool):
            auto_retries = int(pending_park["auto_retries"])
        if "reopened_via_continue" in pending_park:
            reopened_via_continue = bool(pending_park.get("reopened_via_continue"))
        else:
            reopened_via_continue = bool(sw_init.get("reopened_at") is not None)
        if isinstance(pending_park.get("attempts"), list) and pending_park["attempts"]:
            attempts_list = [dict(a) for a in pending_park["attempts"] if isinstance(a, dict)]
        if isinstance(pending_park.get("quota_started_at"), (int, float)):
            quota_started_at = float(pending_park["quota_started_at"])
        if isinstance(pending_park.get("quota_deadline"), (int, float)):
            quota_deadline = float(pending_park["quota_deadline"])
        quota_resumes = int(pending_park.get("quota_resumes") or 0)
        quota_seconds_total = float(pending_park.get("quota_seconds_total") or 0.0)
        quota_contradictions = int(pending_park.get("quota_contradictions") or 0)
        if isinstance(pending_park.get("quota_last_resume_at"), (int, float)):
            quota_last_resume_at = float(pending_park["quota_last_resume_at"])
        raw_crm = pending_park.get("continue_requested_model")
        if isinstance(raw_crm, str) and raw_crm.strip():
            cand_crm = raw_crm.strip()
            if cand_crm in allowed_model_set:
                continue_requested_model = cand_crm
            elif engine_for_runtime(cand_crm, rt) == ENGINE_CODEX:
                continue_requested_model = _resolve_codex_model(cand_crm, context="park resume")
        if isinstance(pending_park.get("continue_file"), str) and pending_park["continue_file"].strip():
            continue_file_name = pending_park["continue_file"].strip()
        continue_model_recorded = bool(pending_park.get("continue_model_recorded"))
        continue_model_fallback = bool(pending_park.get("continue_model_fallback"))
        if isinstance(pending_park.get("continue_actual_model"), str):
            continue_actual_model = pending_park["continue_actual_model"]
        executed_agy = bool(pending_park.get("executed_agy", True))
        conv_lost_retried = bool(pending_park.get("conv_lost_retried"))
        conv_lost_occurred = bool(pending_park.get("conv_lost_occurred"))
        conv_forked_occurred = bool(pending_park.get("conv_forked_occurred"))
        if isinstance(pending_park.get("orig_prompt_file"), str) and pending_park["orig_prompt_file"].strip():
            active_prompt_file = pending_park["orig_prompt_file"].strip()
        wrote_attempt_marker = True
        # park_state.json written before v1.6 has no engine: it belongs to an agy conversation.
        engine_now = str(pending_park.get("engine") or ENGINE_AGY)
        conversations = _clean_conversations(pending_park.get("conversations"))
        if tracker.conversation_id:
            conversations[engine_now] = tracker.conversation_id
        codex_backoff_level = int(pending_park.get("codex_backoff_level") or 0)
        if isinstance(pending_park.get("engine_switches"), list):
            engine_switches = [dict(x) for x in pending_park["engine_switches"] if isinstance(x, dict)][-_MAX_ENGINE_SWITCH_LOG:]
        handover_count = max(handover_count, int(pending_park.get("handovers") or 0))
        if isinstance(pending_park.get("attempt_engines"), list):
            attempt_engines = [str(x) for x in pending_park["attempt_engines"] if isinstance(x, str)]
        if isinstance(pending_park.get("switch_restore"), dict):
            switch_restore = dict(pending_park["switch_restore"])
    elif continue_state is not None:
        base_conversation_id = str(continue_state.get("conversation_id") or "").strip() or None
        initial_resume_id = base_conversation_id
        expected_conv = (
            str(continue_state["expected_conv"]).strip() or None
            if isinstance(continue_state.get("expected_conv"), str) else base_conversation_id
        )
        tracker.conversation_id = base_conversation_id
        # continue_state.json written before v1.6 has no engine: it continues an agy conversation.
        engine_now = str(continue_state.get("engine") or sw_init.get("engine") or ENGINE_AGY)
        conversations = _clean_conversations(continue_state.get("conversations"))
        if base_conversation_id:
            conversations[engine_now] = base_conversation_id
        raw_ho = continue_state.get("handover")
        if isinstance(raw_ho, dict):
            pending_handover = dict(raw_ho)
            if isinstance(raw_ho.get("restore"), dict):
                switch_restore = dict(raw_ho["restore"])
        session_upserted = bool(continue_state.get("session_upserted"))
        skip_session_upsert = bool(continue_state.get("session_advanced_by_other"))
        sup_state = _restore_sup_state(continue_state.get("sup_state"), stall_seconds)
        # Ensure stall alert IDs strictly increase across attempts.
        max_naid = int(sup_state.get("next_alert_id") or 1)
        for cand_naid in (continue_state.get("next_alert_id"), sw_init.get("next_alert_id")):
            if isinstance(cand_naid, int) and not isinstance(cand_naid, bool) and cand_naid > max_naid:
                max_naid = cand_naid
        sup_state["next_alert_id"] = max_naid
        # Mark pre-existing decisions from earlier attempts (including legacy v1.2 decisions lacking
        # `attempt` whose timestamp is <= `reopened_at`, and `continue` records) as already applied so
        # they never replay on the new attempt, while preserving any `set_stall` queued for THIS attempt.
        reopened_ep_raw = sw_init.get("reopened_at")
        reopened_ep: Optional[float] = (
            float(reopened_ep_raw)
            if isinstance(reopened_ep_raw, (int, float)) and not isinstance(reopened_ep_raw, bool)
            else None
        )
        for d in read_supervisor_decisions(files):
            did = d.get("id")
            if did is None or isinstance(did, bool):
                continue
            act_d = str(d.get("action") or "").strip().lower()
            d_att = d.get("attempt")
            if act_d == "continue":
                sup_state["applied_ids"].add(str(did))
            elif isinstance(d_att, int) and not isinstance(d_att, bool):
                if d_att < job_attempt:
                    sup_state["applied_ids"].add(str(did))
            else:
                # Legacy decision with no `attempt` field: treat as belonging to an earlier attempt
                # unless it was clearly written after this attempt reopened.
                d_at = d.get("at")
                if reopened_ep is None or not isinstance(d_at, (int, float)) or float(d_at) <= reopened_ep:
                    sup_state["applied_ids"].add(str(did))
        _apply_queued_set_stall(files, sup_state)
        resumes = 0
        park_count = int(continue_state.get("park_count") or 0)
        park_resumes = int(continue_state.get("park_resumes") or 0)
        parked_seconds_total = float(continue_state.get("parked_seconds_total") or 0.0)
        raw_prms = continue_state.get("park_resume_models")
        park_resume_models = (
            [dict(x) for x in raw_prms if isinstance(x, dict)] if isinstance(raw_prms, list) else []
        )
        model_switch_disabled = bool(continue_state.get("model_switch_disabled"))
        continue_file_name = str(continue_state["continue_file"]).strip()
        active_prompt_file = continue_file_name
        prompt_override = build_continue_pointer_prompt(files.dir / continue_file_name, attempt=job_attempt)
        raw_cm = continue_state.get("model")
        raw_up = continue_state.get("upgraded_codex_model_from")
        if isinstance(raw_cm, str) and raw_cm.strip():
            cand_cm = raw_cm.strip()
            if cand_cm in allowed_model_set:
                continue_requested_model = cand_cm
            elif engine_for_runtime(cand_cm, rt) == ENGINE_CODEX:
                continue_requested_model = _resolve_codex_model(cand_cm, context="continue")
            else:
                _append_runner_log(
                    files,
                    f"ignoring unsupported continue model={cand_cm!r}; keeping {spec['model']!r}",
                )
        if isinstance(raw_up, str) and raw_up.strip() and continue_requested_model:
            old_up = raw_up.strip()
            if old_up != continue_requested_model and (old_up, continue_requested_model) not in codex_upgraded_logged:
                codex_upgraded_logged.add((old_up, continue_requested_model))
                allowed_desc = ", ".join(current_codex_models) if current_codex_models else "(none)"
                _append_runner_log(
                    files,
                    f"codex model {old_up!r} is not in current allowed codex models [{allowed_desc}]; "
                    f"running on {continue_requested_model!r} instead (continue)",
                )
        wrote_attempt_marker = False
    else:
        # `expected_conv` (CAS anchor) = the session's last executed conversation; the conversation resumed is
        # the one of THIS job's engine (a session can hold one agy and one codex conversation).
        sess_entry = sessions.get(spec.get("session_key"))
        expected_conv = sessions.get_conversation_id(spec.get("session_key"))
        conversations = session_conversations(sess_entry)
        initial_resume_id = conversations.get(spec_engine)
        if uses_codex_protocol(spec_engine) and initial_resume_id and not is_codex_thread_id(initial_resume_id):
            initial_resume_id = None
        s_eng = session_engine(sess_entry)
        if s_eng is not None and s_eng != spec_engine and isinstance(sess_entry, dict):
            pending_handover = {
                "reason": (f"session '{spec.get('session_key')}' last ran on engine {s_eng} "
                           f"(job {sess_entry.get('last_job_id')}); this job runs on {spec_engine}"),
                "catch_up_job": sess_entry.get("last_job_id"),
                "from_engine": s_eng,
            }
        session_upserted = False
        sup_state = _restore_sup_state(None, stall_seconds)
        _apply_queued_set_stall(files, sup_state)
        resumes = 0
        park_count = 0
        park_resumes = 0
        parked_seconds_total = 0.0
        park_resume_models = []
        model_switch_disabled = False

    pending_park_resume_record = False
    last_fallback_reason: Optional[str] = None

    stop: dict[str, Any] = {"kind": None, "reason": None, "nudge": None}
    returncode: Optional[int] = None
    spawn_error: Optional[str] = None
    stderr_offset = 0
    park_rejection: Optional[dict[str, Any]] = None
    coerced_report: Optional[dict[str, Any]] = None
    last_park_context: Optional[dict[str, Any]] = None
    park_abort_error: Optional[str] = None
    externally_terminated = False

    def _handle_park_cycle(pstate: dict[str, Any]) -> bool:
        """Poll until wake/cancel, re-acquire slot, write continuation brief, transition PARKED->RUNNING.

        Returns True to proceed to the resumed `_run_attempt`, or False to break to terminal commit/exit.
        """
        nonlocal park_resumes, parked_seconds_total, prompt_override, active_prompt_file, stop, last_park_context
        nonlocal park_abort_error, externally_terminated, pending_park_resume_record, last_fallback_reason

        outcome_kind, detail = _poll_while_parked(
            spec=spec,
            files=files,
            sw=sw,
            rt=rt,
            sup_state=sup_state,
            pstate=pstate,
            jobs_index_dir=jobs_index_dir,
        )
        if outcome_kind == "external":
            externally_terminated = True
            return False
        if outcome_kind == "cancel":
            parked_seconds_total = round(parked_seconds_total + max(0.0, _now() - float(pstate["since"])), 1)
            tracker.result = None
            stop = {"kind": "cancel", "reason": detail or "Cancelled while parked.", "nudge": None}
            return False

        wake_reason = str(detail or pstate.get("wake_reason") or "all_met")
        pstate["wake_reason"] = wake_reason
        pstate["sup_state"] = _serialize_sup_state(sup_state)
        try:
            atomic_write_json(files.park_state, pstate)
        except OSError:
            pass

        cap = max(1, min(int(rt.get("max_concurrent_jobs") or MAX_CONCURRENT_CAP), MAX_CONCURRENT_CAP))
        reserved = effective_reserved_slots(rt.get("reserved_slots", 0))
        priority = normalize_priority_safe(spec.get("priority"))
        wake_engine = engine_for_runtime(_select_attempt_model(), rt)
        wait_msg = (
            f"a free codex slot (max {_codex_cap(rt)} concurrent codex jobs) to resume from park ({wake_reason})"
            if wake_engine == ENGINE_CODEX
            else (
                f"a free gemini_web slot (max {_gwb_cap(rt)} concurrent Gemini Web jobs) to resume from park ({wake_reason})"
                if wake_engine == ENGINE_GEMINI_WEB
                else _slot_wait_message(cap, reserved, priority, suffix=f"to resume from park ({wake_reason})")
            )
        )
        _safe_sw_update(
            sw, force=True, status=JobStatus.PARKED.value,
            parked=_build_status_parked(pstate), waiting_for=wait_msg,
        )

        slot_lock, s_cancel, s_ext, s_cnote = _acquire_slot_lock(
            spec, files, sw, wait_label=wait_msg, sup_state=sup_state, park_state=pstate, engine=wake_engine,
        )
        if s_ext:
            externally_terminated = True
            return False
        if s_cancel:
            parked_seconds_total = round(parked_seconds_total + max(0.0, _now() - float(pstate["since"])), 1)
            tracker.result = None
            reason = _cancel_reason(files) or (f"Cancelled: {s_cnote}" if s_cnote else "Cancelled while unparking.")
            stop = {"kind": "cancel", "reason": reason, "nudge": None}
            return False
        locks.slot = slot_lock

        # Guard against mixed-version post-reboot interleaving on the same session_key.
        skey = spec.get("session_key")
        if skey and session_upserted:
            cur_sess = sessions.get(skey)
            if isinstance(cur_sess, dict):
                other_jid = cur_sess.get("last_job_id")
                if other_jid and other_jid != spec["job_id"]:
                    tracker.result = None
                    park_abort_error = (
                        f"Cannot resume PARKED job: session '{skey}' was advanced by another job "
                        f"({other_jid}) while the parked runner was down."
                    )
                    _remove_park_state(files)
                    _clear_recover_stamp(files)
                    return False

        # Apply any late `set_stall` decisions before draining stale wait/nudge/duplicate-unpark decisions.
        _apply_queued_set_stall(files, sup_state)
        c_drain = _drain_pending_decisions(files, sup_state, include_non_cancel=True, ignore_tag="parked")
        if files.cancel.exists() or c_drain is not None:
            parked_seconds_total = round(parked_seconds_total + max(0.0, _now() - float(pstate["since"])), 1)
            tracker.result = None
            reason = _cancel_reason(files) or (f"Cancelled: {c_drain}" if c_drain else "Cancelled while unparking.")
            stop = {"kind": "cancel", "reason": reason, "nudge": None}
            return False

        woke_at = _now()
        parked_seconds_total = round(parked_seconds_total + max(0.0, woke_at - float(pstate["since"])), 1)
        park_resumes += 1

        colab_snaps: Optional[dict[str, dict[str, Any]]] = None
        if any(isinstance(x, dict) and isinstance(x.get("colab"), dict) for x in pstate["wait_for"]):
            try:
                colab_snaps = fetch_colab_wake_snapshots(config_from_runner_rt(rt), list(pstate["wait_for"]))
            except Exception as exc:  # noqa: BLE001
                _append_runner_log(files, f"colab wake snapshot skipped: {exc}")
        resume_file = files.dir / f"park_resume_{park_resumes}.md"
        resume_doc = build_park_resume_document(
            job_id=spec["job_id"],
            park_count=park_count,
            park_resumes=park_resumes,
            since=float(pstate["since"]),
            until=float(pstate["until"]),
            woke_at=woke_at,
            wake_reason=wake_reason,
            wait_for=list(pstate["wait_for"]),
            states=dict(pstate.get("states") or {}),
            host_errors=pstate.get("host_errors") if isinstance(pstate.get("host_errors"), dict) else None,
            resume_prompt=str(pstate["resume_prompt"]),
            prompt_file=files.prompt,
            wake_by=pstate.get("wake_by"),
            wake_note=pstate.get("wake_note"),
            wake_message=pstate.get("wake_message"),
            colab_snapshots=colab_snaps,
        )
        write_err: Optional[OSError] = None
        for _w_try in range(5):
            try:
                resume_file.write_text(resume_doc, encoding="utf-8", newline="\n")
                write_err = None
                break
            except OSError as exc:
                write_err = exc
                time.sleep(0.1)
        if write_err is not None:
            tracker.result = None
            park_abort_error = f"Could not write {resume_file.name} before park resume: {write_err}"
            return False
        # Fixed, model-free pointer prompt (never pass model-authored text in argv).
        prompt_override = build_park_resume_pointer_prompt(resume_file, files.prompt)
        active_prompt_file = resume_file.name
        last_park_context = {
            "park_count": park_count,
            "park_resumes": park_resumes,
            "wake_reason": wake_reason,
            "conversation_id": tracker.conversation_id,
            "resume_file": str(resume_file),
            "resume_prompt": str(pstate["resume_prompt"])[:1000],
            "summary": str(pstate.get("summary") or "")[:240],
        }
        pending_park_resume_record = True
        last_fallback_reason = None
        next_resume_model = _select_attempt_model()
        _touch_colab_quiet(spec, rt, files, f"park #{park_count} wake")
        _append_runner_log(
            files,
            f"resuming conversation={tracker.conversation_id} from park #{park_count} "
            f"(park_resume #{park_resumes}, reason={wake_reason}, model={next_resume_model}, brief={resume_file.name})",
        )
        # Commit point for at-most-once resume: MUST verify park_state.json is cleared BEFORE writing RUNNING / spawning agy.
        if not _remove_park_state(files):
            tracker.result = None
            park_abort_error = (
                "Could not clear park_state.json before resuming from park "
                "(at-most-once resume guard aborted spawn)."
            )
            return False
        _clear_recover_stamp(files)
        # `resumed_at` is written in the SAME status write as RUNNING so the Colab idle reaper can
        # never observe a resumed owner without its post-resume grace stamp.
        upd_ok = _safe_sw_update(
            sw,
            force=True,
            status=JobStatus.RUNNING.value,
            parked=None,
            resumed_at=round(_now(), 2),
            park_count=park_count,
            park_resumes=park_resumes,
            parked_seconds_total=parked_seconds_total,
            current_model=next_resume_model,
            active_tool=None,
            waiting_for=f"starting resumed {engine_now} after park #{park_count} ({wake_reason})",
            supervisor_log=list(sup_state["supervisor_log"]) if sup_state["supervisor_log"] else [],
        )
        if not upd_ok and sw.externally_terminated:
            externally_terminated = True
            return False
        _refresh_workstream_quiet(spec, rt, files)
        return True

    def _handle_quota_park_cycle(pstate: dict[str, Any], *, just_entered: bool = False) -> bool:
        """Poll `agy usage` until quota > 0 or reset time, gate <= 1 resume/min, acquire slot, resume."""
        nonlocal quota_resumes, quota_seconds_total, quota_last_resume_at, quota_terminal_error
        nonlocal prompt_override, active_prompt_file, stop, park_abort_error, externally_terminated

        outcome_kind, detail = _poll_while_quota_parked(
            spec=spec,
            files=files,
            sw=sw,
            rt=rt,
            sup_state=sup_state,
            pstate=pstate,
            jobs_index_dir=jobs_index_dir,
            just_entered=just_entered,
        )
        if outcome_kind == "external":
            externally_terminated = True
            return False
        if outcome_kind == "cancel":
            quota_seconds_total = round(quota_seconds_total + max(0.0, _now() - float(pstate["since"])), 1)
            tracker.result = None
            stop = {"kind": "cancel", "reason": detail or "Cancelled while quota-parked.", "nudge": None}
            return False
        if outcome_kind == "quota_timeout":
            quota_seconds_total = round(quota_seconds_total + max(0.0, _now() - float(pstate["since"])), 1)
            tracker.result = None
            quota_terminal_error = redact_emails(detail or "Quota wait cap exceeded.")
            return False

        wake_reason = str(detail or pstate.get("wake_reason") or "quota_available")
        pstate["wake_reason"] = wake_reason
        pstate["sup_state"] = _serialize_sup_state(sup_state)
        try:
            atomic_write_json(files.park_state, pstate)
        except OSError:
            pass

        cap = max(1, min(int(rt.get("max_concurrent_jobs") or MAX_CONCURRENT_CAP), MAX_CONCURRENT_CAP))
        reserved = effective_reserved_slots(rt.get("reserved_slots", 0))
        priority = normalize_priority_safe(spec.get("priority"))
        raw_gap = rt.get("quota_resume_gap_seconds")
        try:
            gap = float(raw_gap) if raw_gap is not None and not isinstance(raw_gap, bool) else float(DEFAULT_QUOTA_RESUME_GAP_SEC)
        except (TypeError, ValueError):
            gap = float(DEFAULT_QUOTA_RESUME_GAP_SEC)
        if not math.isfinite(gap) or gap < 0:
            gap = float(DEFAULT_QUOTA_RESUME_GAP_SEC)

        locks_dir = Path(rt["locks_dir"])
        # Gate-then-slot-then-CAS-gate ordering: NEVER hold a concurrency slot while sleeping on the 1/min gate.
        while True:
            last_gate_hb = 0.0
            while True:
                if sw.externally_terminated or is_terminal_value(read_status(files).get("status")):
                    externally_terminated = True
                    return False
                saw_c, c_note, _, changed, logs = _apply_park_supervisor_decisions(
                    files, sup_state, park_count, allow_unpark=False,
                )
                for lm in logs:
                    _append_runner_log(files, lm)
                if saw_c or files.cancel.exists():
                    quota_seconds_total = round(quota_seconds_total + max(0.0, _now() - float(pstate["since"])), 1)
                    tracker.result = None
                    reason = _cancel_reason(files) or (f"Cancelled: {c_note}" if c_note else "Cancelled while waiting on quota resume gate.")
                    stop = {"kind": "cancel", "reason": reason, "nudge": None}
                    return False
                rem_gate = quota_gate_remaining(state_dir, min_gap_seconds=gap)
                if rem_gate <= 0.0:
                    break
                now_gm = time.monotonic()
                if changed or (now_gm - last_gate_hb) >= 5.0:
                    last_gate_hb = now_gm
                    gate_msg = f"parked: quota ready ({wake_reason}); waiting {rem_gate:.0f}s for global resume gate (<=1/min)"
                    _safe_sw_update(
                        sw, force=True, status=JobStatus.PARKED.value,
                        parked=_build_status_parked(pstate), waiting_for=gate_msg, waiting=None,
                    )
                time.sleep(min(_PARK_TICK_SLICE_S, max(0.05, rem_gate)))

            q_engine = engine_for_runtime(_select_attempt_model(), rt)
            wait_msg = (
                f"a free codex slot (max {_codex_cap(rt)} concurrent codex jobs) to resume after quota wait ({wake_reason})"
                if q_engine == ENGINE_CODEX
                else (
                    f"a free gemini_web slot (max {_gwb_cap(rt)} concurrent Gemini Web jobs) to resume after quota wait ({wake_reason})"
                    if q_engine == ENGINE_GEMINI_WEB
                    else _slot_wait_message(cap, reserved, priority, suffix=f"to resume after quota wait ({wake_reason})")
                )
            )
            _safe_sw_update(
                sw, force=True, status=JobStatus.PARKED.value,
                parked=_build_status_parked(pstate), waiting_for=wait_msg,
            )
            slot_lock, s_cancel, s_ext, s_cnote = _acquire_slot_lock(
                spec, files, sw, wait_label=wait_msg, sup_state=sup_state, park_state=pstate, engine=q_engine,
            )
            if s_ext:
                externally_terminated = True
                return False
            if s_cancel:
                quota_seconds_total = round(quota_seconds_total + max(0.0, _now() - float(pstate["since"])), 1)
                tracker.result = None
                reason = _cancel_reason(files) or (f"Cancelled: {s_cnote}" if s_cnote else "Cancelled while unparking from quota wait.")
                stop = {"kind": "cancel", "reason": reason, "nudge": None}
                return False
            locks.slot = slot_lock

            claimed, rem_wait = try_claim_quota_resume_gate(
                state_dir, locks_dir, str(spec["job_id"]), min_gap_seconds=gap,
            )
            if claimed:
                break
            locks.release_slot()
            _append_runner_log(
                files,
                f"quota resume gate claimed by another job ({rem_wait:.1f}s remaining); released slot and retrying",
            )
            _safe_sw_update(
                sw, force=True, status=JobStatus.PARKED.value,
                parked=_build_status_parked(pstate),
                waiting_for=f"parked: quota ready ({wake_reason}); waiting {rem_wait:.0f}s for global resume gate (<=1/min)",
                waiting=None,
            )
            time.sleep(min(_PARK_TICK_SLICE_S, max(0.05, rem_wait)))

        # Guard against mixed-version post-reboot interleaving on the same session_key.
        skey = spec.get("session_key")
        if skey and session_upserted and not skip_session_upsert:
            cur_sess = sessions.get(skey)
            if isinstance(cur_sess, dict):
                other_jid = cur_sess.get("last_job_id")
                if other_jid and other_jid != spec["job_id"]:
                    tracker.result = None
                    park_abort_error = (
                        f"Cannot resume quota-parked job: session '{skey}' was advanced by another job "
                        f"({other_jid}) while the parked runner was down."
                    )
                    _remove_park_state(files)
                    _clear_recover_stamp(files)
                    return False

        _apply_queued_set_stall(files, sup_state)
        c_drain = _drain_pending_decisions(files, sup_state, include_non_cancel=True, ignore_tag="quota-parked")
        if files.cancel.exists() or c_drain is not None:
            quota_seconds_total = round(quota_seconds_total + max(0.0, _now() - float(pstate["since"])), 1)
            tracker.result = None
            reason = _cancel_reason(files) or (f"Cancelled: {c_drain}" if c_drain else "Cancelled while resuming from quota wait.")
            stop = {"kind": "cancel", "reason": reason, "nudge": None}
            return False

        woke_at = _now()
        waited_s = max(0.0, woke_at - float(pstate["since"]))
        quota_seconds_total = round(quota_seconds_total + waited_s, 1)
        quota_resumes += 1
        quota_last_resume_at = woke_at

        eff_conv = tracker.conversation_id if conv_lost_retried else (tracker.conversation_id or base_conversation_id)
        had_turn_init = bool(pstate.get("had_turn_init", pstate.get("had_conversation")))
        has_conv = bool(had_turn_init and eff_conv)
        if has_conv:
            q_resume_file = files.dir / f"quota_resume_{quota_resumes}.md"
            q_doc = build_quota_resume_document(
                job_id=spec["job_id"],
                quota_resume_num=quota_resumes,
                waited_seconds=waited_s,
                wake_reason=wake_reason,
                quota_info=pstate.get("quota") if isinstance(pstate.get("quota"), dict) else None,
                prompt_file=files.prompt,
                recent_trace=list(tracker.trace),
                wake_note=pstate.get("wake_note"),
                wake_message=pstate.get("wake_message"),
            )
            write_err: Optional[OSError] = None
            for _w_try in range(5):
                try:
                    q_resume_file.write_text(q_doc, encoding="utf-8", newline="\n")
                    write_err = None
                    break
                except OSError as exc:
                    write_err = exc
                    time.sleep(0.1)
            if write_err is not None:
                tracker.result = None
                park_abort_error = f"Could not write {q_resume_file.name} before quota resume: {write_err}"
                return False
            prompt_override = build_quota_resume_pointer_prompt(q_resume_file)
            active_prompt_file = q_resume_file.name
        else:
            # 429 occurred before `init`: replay the undelivered turn prompt (continue doc, nudge prompt,
            # conv_lost_recovery.md, or original brief) so instructions are never lost.
            orig_override = pstate.get("orig_prompt_override")
            orig_pf = str(pstate.get("orig_prompt_file") or "prompt.md").strip()
            active_prompt_file = orig_pf
            if isinstance(orig_override, str) and orig_override.strip():
                prompt_override = orig_override
            elif orig_pf == "prompt.md":
                prompt_override = None
            elif orig_pf.startswith("continue_"):
                prompt_override = build_continue_pointer_prompt(files.dir / orig_pf, attempt=job_attempt)
            elif orig_pf.startswith("park_resume_"):
                prompt_override = build_park_resume_pointer_prompt(files.dir / orig_pf, files.prompt)
            elif orig_pf == "conv_lost_recovery.md":
                prompt_override = (
                    f"The previous conversation was unavailable. Read the recovery instructions in the local "
                    f"UTF-8 file `{(files.dir / orig_pf).as_posix()}` and finish this job. Return a final JSON report "
                    f"matching the enforced schema."
                )
            else:
                prompt_override = build_quota_resume_pointer_prompt(files.dir / orig_pf)

        _touch_colab_quiet(spec, rt, files, f"quota wait wake #{quota_resumes}")
        _append_runner_log(
            files,
            f"resuming conversation={eff_conv or 'none'} "
            f"from quota-wait (quota_resume #{quota_resumes}, reason={wake_reason}, "
            f"waited={waited_s:.1f}s, prompt={active_prompt_file}, replay={not has_conv})",
        )
        if not _remove_park_state(files):
            tracker.result = None
            park_abort_error = (
                "Could not clear park_state.json before resuming from quota wait "
                "(at-most-once resume guard aborted spawn)."
            )
            return False
        _clear_recover_stamp(files)
        upd_ok = _safe_sw_update(
            sw,
            force=True,
            status=JobStatus.RUNNING.value,
            parked=None,
            resumed_at=round(_now(), 2),
            quota_resumes=quota_resumes,
            quota_seconds_total=quota_seconds_total,
            active_tool=None,
            waiting_for=f"starting resumed {engine_now} after quota wait ({wake_reason})",
            supervisor_log=list(sup_state["supervisor_log"]) if sup_state["supervisor_log"] else [],
        )
        if not upd_ok and sw.externally_terminated:
            externally_terminated = True
            return False
        _refresh_workstream_quiet(spec, rt, files)
        return True

    def _attempt_base_model() -> str:
        """Model of the current attempt (submitted model, or the continue/handover model). Per-turn
        park_resume_model switches are NOT included (they are recorded in park_resume_models)."""
        cross = bool(continue_requested_model) and engine_for_runtime(continue_requested_model, rt) != spec_engine
        if continue_requested_model and (cross or not model_switch_disabled):
            return _resolve_codex_model(continue_requested_model)
        return _resolve_codex_model(spec["model"])

    def _select_attempt_model() -> str:
        """Model of the next turn. A cross-engine continue/handover model sticks for the whole attempt; the
        spec's park_resume_model only applies when it runs on the same engine as that model."""
        base_m = _attempt_base_model()
        if (park_resumes > 0 and configured_park_resume_model and not model_switch_disabled
                and engine_for_runtime(configured_park_resume_model, rt) == engine_for_runtime(base_m, rt)):
            return _resolve_codex_model(configured_park_resume_model, context="park resume")
        return base_m

    def _engine_status_fields(model_now: Optional[str]) -> dict[str, Any]:
        convs = dict(conversations)
        if tracker.conversation_id:
            convs[engine_now] = tracker.conversation_id
        out: dict[str, Any] = {
            # top-level `model` = model of the current attempt (continue/handover model, not a per-turn
            # park_resume_model switch); the submitted one stays in `submitted_model`
            "model": (model_now if model_now and engine_for_runtime(model_now, rt)
                      != engine_for_runtime(_attempt_base_model(), rt) else _attempt_base_model()),
            "submitted_model": spec["model"],
            "engine": engine_now,
            "engine_model": (model_now if model_now and engine_for_runtime(model_now, rt) != spec_engine else None),
            "conversations": convs,
            "attempt_engines": list(attempt_engines),
            "attempt_engines_of": job_attempt,
        }
        if engine_switches:
            out["engine_switches"] = list(engine_switches)
        if handover_count:
            out["handovers"] = handover_count
        if token_usage.get("turns"):
            out["token_usage"] = dict(token_usage)
        if engine_now == ENGINE_CODEX and codex_version:
            out["engine_version"] = codex_version
        return out

    def _engine_park_fields() -> dict[str, Any]:
        convs = dict(conversations)
        if tracker.conversation_id:
            convs[engine_now] = tracker.conversation_id
        return {
            "engine": engine_now,
            "conversations": convs,
            "codex_backoff_level": codex_backoff_level,
            "engine_switches": list(engine_switches),
            "handovers": handover_count,
            "attempt_engines": list(attempt_engines),
            "switch_restore": dict(switch_restore) if isinstance(switch_restore, dict) else None,
        }

    def _codex_turn_input(head: Optional[str], *, fresh: bool) -> str:
        """stdin of a codex turn: the pointer prompt plus every job-dir document it names, inlined; the full
        brief when the conversation is new; the brief's hard rules again on every resumed turn."""
        brief_text = _read_text_quiet(files.prompt)
        if head is None:
            head_txt = (f"Carry out the task brief below (also saved at `{files.prompt.as_posix()}`). Follow its hard "
                        "rules and the project rules in GEMINI.md.")
        else:
            head_txt = head
        docs: list[tuple[str, Path]] = []
        seen: set[str] = set()
        for ref in re.findall(r"`([^`]+?\.md)`", head_txt):
            try:
                rp = Path(ref)
                if rp.parent.resolve() != files.dir.resolve() or not rp.is_file() or rp.name == files.prompt.name:
                    continue
            except OSError:
                continue
            if rp.name not in seen:
                seen.add(rp.name)
                docs.append((rp.stem.upper().replace("_", " "), rp))
        if fresh:
            docs.append(("TASK BRIEF", files.prompt))
        return compose_codex_input(
            head_txt, docs,
            schema_path=Path(rt["schema_path"]) if rt.get("schema_path") else None,
            hard_rules="" if fresh else extract_hard_rules(brief_text),
        )

    def _sess_kw() -> dict[str, Any]:
        convs = dict(conversations)
        if tracker.conversation_id:
            convs[engine_now] = tracker.conversation_id
        return {"engine": engine_now, "conversations": convs}

    def _codex_quota_ok() -> None:
        """A codex turn completed: clear the shared codex limit record if one is set."""
        try:
            cur_q = read_codex_quota_state(state_dir)
            if cur_q.get("reset_at") or int(cur_q.get("backoff_level") or 0) > 0:
                record_codex_quota_event(state_dir, Path(rt["locks_dir"]), kind="ok")
        except Exception:  # noqa: BLE001
            pass

    def _engine_handover(to_engine: str, to_model: str) -> bool:
        """Switch this job to `to_engine` before the next turn (same job id/dir, locks, Colab runtimes): keep the
        old engine's conversation id, resume `to_engine`'s own conversation when this job has one, else start a
        fresh session; both get a bounded handover document. Returns False on a write error (job aborts)."""
        nonlocal engine_now, initial_resume_id, base_conversation_id, prompt_override, active_prompt_file
        nonlocal pending_handover, handover_count, quota_started_at, quota_deadline, quota_contradictions
        nonlocal quota_last_resume_at, park_abort_error, codex_backoff_level, codex_repair_done, codex_auth_retried
        from_engine = engine_now
        ho = dict(pending_handover or {})
        if tracker.conversation_id:
            conversations[from_engine] = tracker.conversation_id
        if to_engine != from_engine:
            new_conv = conversations.get(to_engine)
        else:  # catch-up note after the session ran on the other engine: resume this engine's own conversation
            new_conv = tracker.conversation_id or initial_resume_id or conversations.get(to_engine)
        if uses_codex_protocol(to_engine) and new_conv and not is_codex_thread_id(new_conv):
            new_conv = None
        handover_count += 1
        coord_msg: Optional[str] = None
        cont_ref: Optional[str] = None
        if continue_file_name and not executed_agy and active_prompt_file == continue_file_name:
            cont_ref = continue_file_name
            coord_msg = _extract_coordinator_message(_read_text_quiet(files.dir / continue_file_name, 40000))
        if isinstance(ho.get("message"), str) and ho["message"].strip():
            coord_msg = (coord_msg + "\n\n" if coord_msg else "") + ho["message"].strip()
        park_info = ho.get("park") if isinstance(ho.get("park"), dict) else None
        undelivered = ho.get("undelivered_file") if isinstance(ho.get("undelivered_file"), str) else None
        if undelivered and not _SAFE_PROMPT_FILENAME_RE.match(undelivered):
            undelivered = None
        if pending_nudge_prompt and not tracker.turn_init_seen and prompt_override == pending_nudge_prompt:
            coord_msg = (coord_msg + "\n\n" if coord_msg else "") + f"(Undelivered supervisor prompt) {pending_nudge_prompt}"
        facts = _collect_handover_facts(
            files=files, spec=spec, rt=rt, tracker=tracker, attempts=attempts_list,
            park_info=park_info, catch_up_job=ho.get("catch_up_job") if isinstance(ho.get("catch_up_job"), str) else None,
            undelivered_file=undelivered,
        )
        reason = str(ho.get("reason") or f"coordinator switched the job to model '{to_model}'")
        ho_file = files.dir / f"handover_{handover_count}.md"
        doc_from = str(ho.get("from_engine") or from_engine)
        doc = build_handover_document(
            job_id=str(spec["job_id"]), handover_num=handover_count, from_engine=doc_from, to_engine=to_engine,
            to_model=to_model, prompt_file=files.prompt, resumed=bool(new_conv), reason=reason,
            coordinator_message=coord_msg, facts=facts,
        )
        try:
            ho_file.write_text(redact_emails(doc), encoding="utf-8", newline="\n")
        except OSError as exc:
            tracker.result = None
            park_abort_error = f"Could not write {ho_file.name} for the engine handover: {exc}"
            return False
        if uses_codex_protocol(to_engine):
            prompt_override = (f"Engine handover #{handover_count}: read the handover note `{ho_file.as_posix()}` "
                               "(included below) and continue this job.")
        else:
            reads = [f"`{ho_file.as_posix()}`"]
            if not new_conv:
                reads.append(f"the complete task brief in `{files.prompt.as_posix()}`")
            prompt_override = (
                f"Engine handover #{handover_count}: another engine worked on this job. Read the local UTF-8 file(s) "
                f"{' and '.join(reads)}, follow the brief's hard rules and GEMINI.md, and continue the job. "
                "Your final answer must match the enforced JSON schema."
            )
        active_prompt_file = ho_file.name
        tracker.conversation_id = new_conv
        initial_resume_id = new_conv
        base_conversation_id = new_conv
        engine_now = to_engine
        pending_handover = None
        quota_started_at = None
        quota_deadline = None
        quota_contradictions = 0
        quota_last_resume_at = None
        codex_backoff_level = 0
        codex_repair_done = False
        codex_auth_retried = False
        engine_switches.append({
            "n": handover_count, "at": _now(), "attempt": job_attempt, "from": doc_from, "to": to_engine,
            "model": to_model, "resumed_conversation": new_conv, "file": ho_file.name, "reason": reason[:200],
        })
        del engine_switches[:-_MAX_ENGINE_SWITCH_LOG]
        _append_runner_log(
            files,
            f"engine handover #{handover_count}: {doc_from} -> {to_engine} (model={to_model}, "
            f"resume={'conversation ' + new_conv if new_conv else 'new session'}, doc={ho_file.name})",
        )
        _touch_colab_quiet(spec, rt, files, f"engine handover #{handover_count}")
        _safe_sw_update(sw, force=True, waiting_for=f"starting {to_engine} after engine handover #{handover_count}",
                        **_engine_status_fields(to_model))
        return True

    def _restore_failed_switch(err_text: str) -> bool:
        """The first turn after a quota-park handover failed before doing any work: go back to the quota wait of
        the previous engine (the job stays PARKED and keeps its Colab runtimes) instead of ending the job."""
        nonlocal switch_restore, engine_now, continue_requested_model, base_conversation_id, initial_resume_id
        nonlocal forced_quota, forced_reset_at, active_prompt_file, quota_started_at, quota_deadline
        nonlocal codex_backoff_level
        rs = switch_restore
        switch_restore = None
        if not isinstance(rs, dict) or park_policy == "off":
            return False
        failed_model = continue_requested_model or spec["model"]
        old_engine = str(rs.get("engine") or ENGINE_AGY)
        raw_om = rs.get("model") if isinstance(rs.get("model"), str) and rs.get("model").strip() else None
        if raw_om and raw_om in allowed_model_set:
            old_model = raw_om
        elif old_engine == ENGINE_CODEX:
            old_model = _resolve_codex_model(raw_om or RECOMMENDED_CODEX_MODEL, context="restore")
        else:
            old_model = spec["model"]
        if tracker.conversation_id:
            conversations[engine_now] = tracker.conversation_id
        engine_now = old_engine
        continue_requested_model = old_model if old_model != spec["model"] else None
        old_conv = rs.get("conversation_id") if isinstance(rs.get("conversation_id"), str) else conversations.get(old_engine)
        tracker.conversation_id = old_conv or None
        base_conversation_id = old_conv or None
        initial_resume_id = old_conv or None
        tracker.turn_init_seen = bool(rs.get("had_turn_init", bool(old_conv)))
        if isinstance(rs.get("orig_prompt_file"), str) and _SAFE_PROMPT_FILENAME_RE.match(rs["orig_prompt_file"]):
            active_prompt_file = rs["orig_prompt_file"]
        rst = rs.get("reset_at")
        forced_reset_at = float(rst) if isinstance(rst, (int, float)) and not isinstance(rst, bool) else None

        def _num(key: str) -> Optional[float]:
            v = rs.get(key)
            return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) else None

        # The restored wait keeps the old wait's clock (deadline) and codex backoff step.
        r_started, r_deadline = _num("quota_started_at"), _num("quota_deadline")
        if r_started is not None and r_deadline is not None and r_deadline >= r_started:
            quota_started_at, quota_deadline = r_started, r_deadline
        r_level = rs.get("codex_backoff_level")
        if isinstance(r_level, int) and not isinstance(r_level, bool) and r_level >= 0:
            codex_backoff_level = r_level
        r_bo = _num("quota_backoff_until")
        msg = redact_emails(" ".join(str(err_text or "").split()))[:300]
        fail_rec = {"at": _now(), "model": failed_model, "error": msg, "back_to": old_engine}
        _safe_sw_update(sw, force=True, engine_switch_failed=fail_rec)
        _append_runner_log(files, f"engine switch failed before any work ({msg}); back to the {old_engine} quota wait")
        res = _enter_quota_park(
            (JobStatus.QUOTA_EXCEEDED, f"engine switch failed ({msg}); waiting for {old_engine} quota again"),
            "", old_model, time.monotonic() - QUOTA_PROGRESS_RESET_S,
            restoring=True, restore_backoff_until=r_bo,
        )
        return res == "parked"

    def _enter_quota_park(classified_q: tuple[JobStatus, str], err_blob: str, attempt_model: str,
                          turn_started_mono: float, *, restoring: bool = False,
                          restore_backoff_until: Optional[float] = None) -> str:
        """Enter a PARKED quota-wait after a QUOTA_EXCEEDED turn (agy: `agy usage` polling; codex: reset time
        parsed from the error, else capped backoff). Returns "parked", "break" (terminal), or "none"."""
        nonlocal quota_contradictions, quota_started_at, quota_deadline, quota_terminal_error, stop
        nonlocal session_upserted, expected_conv, externally_terminated, pending_park, pending_park_just_entered
        nonlocal codex_backoff_level, forced_reset_at
        raw_qmax = rt.get("quota_max_hours")
        try:
            q_max_h = float(raw_qmax) if raw_qmax is not None and not isinstance(raw_qmax, bool) else float(DEFAULT_QUOTA_MAX_HOURS)
        except (TypeError, ValueError):
            q_max_h = float(DEFAULT_QUOTA_MAX_HOURS)
        if not math.isfinite(q_max_h) or q_max_h < 0:
            q_max_h = float(DEFAULT_QUOTA_MAX_HOURS)
        raw_qpoll = rt.get("quota_poll_seconds")
        try:
            q_poll_s = float(raw_qpoll) if raw_qpoll is not None and not isinstance(raw_qpoll, bool) else float(DEFAULT_QUOTA_POLL_SEC)
        except (TypeError, ValueError):
            q_poll_s = float(DEFAULT_QUOTA_POLL_SEC)
        if not math.isfinite(q_poll_s) or q_poll_s <= 0:
            q_poll_s = float(DEFAULT_QUOTA_POLL_SEC)

        if park_policy != "off" and q_max_h > 0:
            drained_note = _drain_cancel_decisions(files, sup_state)
            if files.cancel.exists() or drained_note is not None:
                tracker.result = None
                stop = {
                    "kind": "cancel",
                    "reason": _cancel_reason(files) or (f"Cancelled: {drained_note}" if drained_note else "Cancelled."),
                    "nudge": None,
                }
                return "break"

            now_ep = _now()
            turn_dur = time.monotonic() - turn_started_mono
            is_codex_q = uses_codex_protocol(engine_now)
            if is_codex_q:
                quota_contradictions = 0  # codex has no usage probe that could contradict the error
            elif turn_dur >= QUOTA_PROGRESS_RESET_S:
                quota_contradictions = 0
            elif quota_last_resume_at is not None and (now_ep - quota_last_resume_at) <= QUOTA_CONTRADICTION_WINDOW_S:
                quota_contradictions += 1
            else:
                quota_contradictions = 0

            if quota_started_at is None or quota_deadline is None:
                quota_started_at = now_ep
                quota_deadline = round(quota_started_at + q_max_h * 3600.0, 2)
                if spec.get("colab") is True:
                    rem_h = remaining_budget_hours_for_job(
                        state_dir, str(spec["job_id"]), float(spec.get("colab_budget_cu") or 20.0)
                    )
                    if rem_h is not None:
                        b_until = round(now_ep + max(0.0, rem_h) * 3600.0, 2)
                        if b_until < quota_deadline:
                            quota_deadline = b_until

            if quota_contradictions >= MAX_QUOTA_CONTRADICTIONS:
                quota_terminal_error = redact_emails(
                    f"Quota exhausted: agy returned QUOTA_EXCEEDED {quota_contradictions} times "
                    f"shortly after quota-wait resume; stopping automatic retries. {classified_q[1]}"
                )
                return "break"
            if quota_resumes >= MAX_QUOTA_RESUMES_PER_ATTEMPT:
                quota_terminal_error = redact_emails(
                    f"Quota exhausted: reached max {MAX_QUOTA_RESUMES_PER_ATTEMPT} automatic "
                    f"quota resumes in this attempt. {classified_q[1]}"
                )
                return "break"
            if now_ep >= quota_deadline:
                quota_terminal_error = redact_emails(
                    f"Quota exhausted: cumulative quota wait cap ({q_max_h:g}h) reached. {classified_q[1]}"
                )
                return "break"

            # Clear any open/acked stall alert before entering quota-wait PARKED.
            if (isinstance(sup_state["stall_alert"], dict)
                    and sup_state["stall_alert"].get("state") in ("open", "acked")):
                cl_al = dict(sup_state["stall_alert"])
                cl_al["state"] = "cleared"
                cl_al["cleared_at"] = now_ep
                sup_state["stall_alert"] = cl_al
                sup_state["last_stall"] = _compact_last_stall(cl_al)
            sup_state["backstop_nudges"] = 0
            sup_state["wait_until_mono"] = None
            sup_state["alert_opened_mono"] = None
            _apply_queued_set_stall(files, sup_state)
            _drain_pending_decisions(
                files, sup_state, include_non_cancel=True, ignore_tag="quota cutoff (entering PARKED)",
            )

            backoff_until: Optional[float] = None
            reset_beyond_cap = False
            if is_codex_q:
                error_reset_at = parse_codex_reset_epoch(err_blob, now_epoch=now_ep)
                if forced_reset_at is not None:
                    error_reset_at = forced_reset_at if forced_reset_at > now_ep else None
                    forced_reset_at = None
                try:
                    if restoring:  # back to an existing wait: no new limit event for the shared account state
                        shared_q = read_codex_quota_state(state_dir)
                    else:
                        shared_q = record_codex_quota_event(state_dir, Path(rt["locks_dir"]), kind="limit",
                                                            reset_at=error_reset_at, now_epoch=now_ep)
                except Exception:  # noqa: BLE001
                    shared_q = {}
                sh_reset = shared_q.get("reset_at") if isinstance(shared_q, dict) else None
                if isinstance(sh_reset, (int, float)) and sh_reset > now_ep and (error_reset_at is None or sh_reset > error_reset_at):
                    error_reset_at = float(sh_reset)
                if error_reset_at is None and restoring and restore_backoff_until is not None and restore_backoff_until > now_ep:
                    backoff_until = round(restore_backoff_until, 2)
                elif error_reset_at is None:
                    codex_backoff_level += 1
                    backoff_until = round(now_ep + codex_backoff_seconds(codex_backoff_level), 2)
                else:
                    cap_until = round(float(quota_started_at) + MAX_QUOTA_MAX_HOURS * 3600.0, 2)
                    if error_reset_at + 600.0 > quota_deadline:
                        quota_deadline = round(min(cap_until, error_reset_at + 600.0), 2)
                        reset_beyond_cap = error_reset_at + 600.0 > cap_until
            else:
                error_reset_at = parse_quota_reset_epoch(err_blob, now_epoch=now_ep)
                if quota_contradictions > 0:
                    base_bo = 60.0 if q_poll_s >= 5.0 else max(0.1, q_poll_s)
                    bo_s = min(MAX_QUOTA_BACKOFF_S, max(q_poll_s, base_bo * (2 ** (quota_contradictions - 1))))
                    backoff_until = round(now_ep + bo_s, 2)
            if forced_reset_at is not None:
                error_reset_at = forced_reset_at
                forced_reset_at = None

            q_group = "codex" if is_codex_q else (model_usage_group(attempt_model) or "gemini")
            q_conv = tracker.conversation_id if conv_lost_retried else (tracker.conversation_id or base_conversation_id)
            q_got_init = bool(tracker.turn_init_seen)
            q_wait_for = [{"quota": {"group": q_group, "model": attempt_model}}]
            q_summary = redact_emails(classified_q[1])[:240]
            q_pstate: dict[str, Any] = {
                "version": 1,
                "active": True,
                "kind": "quota",
                "reason": "quota",
                "attempt": job_attempt,
                "continues": continues,
                "auto_retries": auto_retries,
                "reopened_via_continue": reopened_via_continue,
                "attempts": list(attempts_list),
                "conversation_id": q_conv,
                "base_conversation_id": None if conv_lost_retried else (base_conversation_id or q_conv),
                "had_conversation": bool(q_conv and q_got_init),
                "had_turn_init": q_got_init,
                "orig_prompt_file": active_prompt_file,
                "orig_prompt_override": (pending_nudge_prompt if (not q_got_init and pending_nudge_prompt) else None),
                "initial_resume_id": initial_resume_id,
                "expected_conv": expected_conv,
                "session_upserted": session_upserted,
                "skip_session_upsert": skip_session_upsert,
                "since": now_ep,
                "until": quota_deadline,
                "poll_seconds": q_poll_s,
                "wait_for": q_wait_for,
                "summary": q_summary,
                "quota_started_at": quota_started_at,
                "quota_deadline": quota_deadline,
                "quota_max_hours": q_max_h,
                "quota_error_reset_at": error_reset_at,
                "quota_backoff_until": backoff_until,
                "quota_group": q_group,
                "quota_model": attempt_model,
                "quota_reset_beyond_cap": reset_beyond_cap,
                "quota": {},
                "quota_resumes": quota_resumes,
                "quota_seconds_total": quota_seconds_total,
                "quota_contradictions": quota_contradictions,
                "quota_last_resume_at": quota_last_resume_at,
                "park_count": park_count,
                "park_resumes": park_resumes,
                "parked_seconds_total": parked_seconds_total,
                "park_resume_models": list(park_resume_models),
                "model_switch_disabled": bool(model_switch_disabled),
                "resumes": resumes,
                "continue_requested_model": continue_requested_model,
                "continue_file": continue_file_name,
                "continue_model_recorded": continue_model_recorded,
                "continue_model_fallback": continue_model_fallback,
                "continue_actual_model": continue_actual_model,
                "executed_agy": executed_agy,
                "conv_lost_retried": conv_lost_retried,
                "conv_lost_occurred": conv_lost_occurred,
                "conv_forked_occurred": conv_forked_occurred,
                "last_check": None,
                "states": {"quota": "exhausted"},
                "poll_errors": 0,
                "wake_reason": None,
                "wake_by": None,
                "wake_note": None,
                "wake_message": None,
                "tracker": tracker.to_snapshot(),
                "sup_state": _serialize_sup_state(sup_state),
            }
            q_pstate.update(_engine_park_fields())
            try:
                atomic_write_json(files.park_state, q_pstate)
            except OSError as exc:
                _append_runner_log(files, f"quota park aborted on park_state write error: {exc}")
                return "break"

            if spec.get("session_key") and q_conv and not skip_session_upsert:
                try:
                    if not session_upserted:
                        srec = sessions.upsert(
                            spec["session_key"], q_conv, spec["model"],
                            spec["workspace_dir"], spec["job_id"], JobStatus.PARKED.value,
                            expected_conversation_id=expected_conv, increment_turn=True,
                            **_sess_kw(),
                        )
                        if srec is not None:
                            session_upserted = True
                            expected_conv = q_conv
                    else:
                        srec = sessions.upsert(
                            spec["session_key"], q_conv, spec["model"],
                            spec["workspace_dir"], spec["job_id"], JobStatus.PARKED.value,
                            expected_conversation_id=expected_conv, increment_turn=False,
                            expected_last_job_id=spec["job_id"],
                            **_sess_kw(),
                        )
                        if srec is not None:
                            expected_conv = q_conv  # the conversation may change inside a job (engine handover)
                    q_pstate["session_upserted"] = session_upserted
                    q_pstate["expected_conv"] = expected_conv
                    atomic_write_json(files.park_state, q_pstate)
                except (OSError, TimeoutError) as exc:
                    _append_runner_log(files, f"sessions.json upsert at quota-park entry skipped: {exc}")

            tracker.begin_attempt()
            q_status_fields: dict[str, Any] = {
                "status": JobStatus.PARKED.value,
                "waiting_for": (
                    f"parked: waiting on "
                    f"{format_quota_summary({'group': q_group} if is_codex_q else None, reset_at=error_reset_at or backoff_until)}"
                ),
                "waiting": None,
                "slot": None,
                "active_tool": None,
                "current_model": None,
                "agy_pid": None,
                "agy_identity": None,
                "conversation_id": q_conv,
                "session_upserted": session_upserted,
                "expected_conv": expected_conv,
                "tool_calls": tracker.tool_calls,
                "tool_errors": tracker.tool_errors,
                "recent_trace": list(tracker.trace),
                "launch_commands": tracker.launches[-10:],
                "tokens": tracker.tokens,
                "resumes": resumes,
                "quota_resumes": quota_resumes,
                "quota_seconds_total": round(quota_seconds_total, 1),
                "parked": _build_status_parked(q_pstate),
                "stall_minutes": sup_state["stall_minutes"],
            }
            if park_count > 0:
                q_status_fields["park_count"] = park_count
            if park_resumes > 0:
                q_status_fields["park_resumes"] = park_resumes
            if parked_seconds_total > 0:
                q_status_fields["parked_seconds_total"] = round(parked_seconds_total, 1)
            if sup_state["stall_alert"] is not None:
                q_status_fields["stall_alert"] = dict(sup_state["stall_alert"])
            if sup_state["last_stall"] is not None:
                q_status_fields["last_stall"] = dict(sup_state["last_stall"])
            if sup_state["supervisor_log"]:
                q_status_fields["supervisor_log"] = list(sup_state["supervisor_log"])
            q_status_fields.update(_engine_status_fields(attempt_model))
            _safe_sw_update(sw, force=True, **q_status_fields)
            if sw.externally_terminated:
                externally_terminated = True
                _remove_park_state(files)
                return "break"

            # Release ONLY the concurrency slot; KEEP session_lock, queue_entry, and runner.lock.
            locks.release_slot()
            _refresh_workstream_quiet(spec, rt, files)
            _append_runner_log(
                files,
                f"entered PARKED (quota-wait, group={q_group}, poll={q_poll_s}s, "
                f"deadline={quota_deadline}, reset_at={error_reset_at}, slot released, session lock kept)",
            )
            pending_park = q_pstate
            pending_park_just_entered = True
            return "parked"
        return "none"

    while True:
        if pending_park is not None:
            cur_park = pending_park
            just_ent = pending_park_just_entered
            pending_park = None
            pending_park_just_entered = False
            if cur_park.get("kind") == "quota":
                if not _handle_quota_park_cycle(cur_park, just_entered=just_ent):
                    break
            else:
                if not _handle_park_cycle(cur_park):
                    break

        attempt_model = _select_attempt_model()
        turn_engine = engine_for_runtime(attempt_model, rt)
        eng_err = _engine_policy_error(turn_engine, spec, rt)
        if eng_err is not None:
            spawn_error = eng_err
            break
        if turn_engine != engine_now or pending_handover is not None:
            if not _engine_handover(turn_engine, attempt_model):
                break
        # The slot must belong to the pool of the engine that runs this turn (a codex turn also needs the
        # machine-wide ChatGPT account lock): swap it when the engine changed inside this runner.
        if _slot_pool_of(locks.slot) != engine_now:
            locks.release_slot()
            sw_slot, sw_cancel, sw_ext, sw_note = _acquire_slot_lock(spec, files, sw, engine=engine_now)
            if sw_ext:
                externally_terminated = True
                break
            if sw_cancel:
                tracker.result = None
                stop = {"kind": "cancel", "reason": _cancel_reason(files) or sw_note or "Cancelled.", "nudge": None}
                break
            locks.slot = sw_slot
        conv_to_resume = tracker.conversation_id or initial_resume_id
        if uses_codex_protocol(engine_now) and conv_to_resume and not is_codex_thread_id(conv_to_resume):
            _append_runner_log(files, f"ignoring non-codex conversation id {conv_to_resume!r} for a codex turn")
            conv_to_resume = None
            tracker.conversation_id = None
            initial_resume_id = None

        if continue_state is not None and not executed_agy:
            if not _remove_continue_state(files):
                _append_runner_log(files, "warning: could not unlink continue_state.json before spawn")

        if is_404_retry_turn:
            is_404_retry_turn = False
        else:
            turn_404_retries = 0
            agy_404_exhausted = False
            base_turn_prompt = prompt_override or default_agy_prompt(files.prompt)

        pre_attempt_tool_calls = tracker.tool_calls
        pre_attempt_step_err_n = len(tracker.step_errors)
        turn_started_mono = time.monotonic()
        should_write_marker = (job_attempt > 1 and not wrote_attempt_marker)
        translator: Optional[CodexEventTranslator] = None
        stdin_path: Optional[Path] = None
        if engine_now == ENGINE_CODEX:
            if not codex_argv:
                spawn_error = ("codex CLI not found (install the OpenAI Codex CLI or set ZTC_WF_CODEX); "
                               "cannot run a GPT model turn")
                if _restore_failed_switch(spawn_error):
                    spawn_error = None
                    continue
                break
            if codex_version is None:
                codex_version = _cached_codex_version(codex_argv)
            stdin_path = files.dir / _CODEX_INPUT_FILE
            try:
                stdin_path.write_text(
                    _codex_turn_input(prompt_override, fresh=not conv_to_resume), encoding="utf-8", newline="\n",
                )
            except OSError as exc:
                spawn_error = f"Could not write {stdin_path.name}: {exc}"
                break
            fuse_ovr = (
                build_fuse_overrides(agy_mcp_config, str(rt.get("fuse_mcp_name") or "ztc-fuse"))
                if str(spec.get("fuse_review") or "auto").lower() != "off" else []
            )
            try:
                cmd = build_codex_command(
                    codex_argv=codex_argv, model=attempt_model, workspace_dir=workspace,
                    resume_thread_id=conv_to_resume, fuse_overrides=fuse_ovr,
                    read_only=bool(spec.get("read_only")),
                    bypass_sandbox=bool(rt.get("codex_bypass_sandbox", True)),
                )
            except ValueError as exc:
                spawn_error = str(exc)
                break
            translator = CodexEventTranslator(
                requested_model=attempt_model, workspace_dir=workspace, resume_thread_id=conv_to_resume,
                usage_baselines=codex_usage_baselines,
            )
        elif engine_now == ENGINE_GEMINI_WEB:
            gwb_node = str(rt.get("gemini_web_node") or "").strip()
            gwb_dir = str(rt.get("gemini_web_bridge_dir") or "").strip()
            gwb_codex = str(rt.get("gemini_web_codex_bin") or "").strip()
            if not gwb_node or not gwb_dir or not gwb_codex:
                spawn_error = (
                    "gemini_web engine is missing node24, gemini-web-bridge directory, or native codex.exe; "
                    "check ZTC_WF_GWB_NODE / ZTC_WF_GWB_DIR / ZTC_WF_CODEX"
                )
                if _restore_failed_switch(spawn_error):
                    spawn_error = None
                    continue
                break
            stdin_path = files.dir / _CODEX_INPUT_FILE
            try:
                stdin_path.write_text(
                    _codex_turn_input(prompt_override, fresh=not conv_to_resume), encoding="utf-8", newline="\n",
                )
            except OSError as exc:
                spawn_error = f"Could not write {stdin_path.name}: {exc}"
                break
            try:
                cmd = build_gemini_web_command(
                    node_exe=gwb_node,
                    codex_exe=gwb_codex,
                    workspace_dir=workspace,
                    resume_thread_id=conv_to_resume,
                    fuse_overrides=[],
                    read_only=bool(spec.get("read_only")),
                    bypass_sandbox=bool(rt.get("codex_bypass_sandbox", True)),
                )
            except ValueError as exc:
                spawn_error = str(exc)
                break
            translator = CodexEventTranslator(
                requested_model=attempt_model, workspace_dir=workspace, resume_thread_id=conv_to_resume,
                usage_baselines=codex_usage_baselines,
            )
        else:
            base_settings = Path(rt["settings_path"]) if rt.get("settings_path") else None
            eff_settings = build_effective_agy_settings(
                base_settings,
                files.dir,
                fuse_mode=str(spec.get("fuse_review") or "auto"),
                fuse_mcp_name=str(rt.get("fuse_mcp_name") or "ztc-fuse"),
            )
            cmd = build_agy_command(
                agy_argv=agy_argv,
                prompt_file=files.prompt,
                model=attempt_model,
                workspace_dir=workspace,
                job_dir=files.dir,
                schema_path=Path(rt["schema_path"]) if rt.get("schema_path") else None,
                settings_path=eff_settings,
                disable_slash_commands=bool(rt["disable_slash_commands"]),
                skip_permissions=bool(rt["skip_permissions"]),
                resume_conversation_id=conv_to_resume,
                prompt_text=prompt_override,
                read_only=bool(spec.get("read_only")),
                sandbox_read_only=bool(rt.get("agy_sandbox_read_only", False)),
                effort=rt.get("agy_effort") if isinstance(rt.get("agy_effort"), str) else None,
                no_server=bool(rt.get("agy_no_server", False)),
                print_timeout=rt.get("agy_print_timeout") if isinstance(rt.get("agy_print_timeout"), str) else None,
            )
        if engine_now not in attempt_engines:
            attempt_engines.append(engine_now)
            for a_ent in reversed(attempts_list):
                if a_ent.get("attempt") == job_attempt:
                    a_ent["engines"] = list(attempt_engines)
                    a_ent["engine"] = engine_now  # engine of the attempt's latest turn
                    if not a_ent.get("model") or engine_for_runtime(a_ent.get("model"), rt) != engine_now:
                        a_ent["model"] = _attempt_base_model()
                    break
        for a_ent in reversed(attempts_list):
            if a_ent.get("attempt") == job_attempt:
                base_m = _attempt_base_model()
                if engine_now == ENGINE_CODEX and a_ent.get("model") != base_m and (
                    not a_ent.get("model") or a_ent.get("model") not in current_codex_models
                ):
                    a_ent["model"] = base_m
                    a_ent["actual_model"] = attempt_model
                break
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
            park_count=park_count,
            park_resumes=park_resumes,
            parked_seconds_total=parked_seconds_total,
            active_model=attempt_model,
            job_attempt=job_attempt,
            write_attempt_marker=should_write_marker,
            engine=engine_now,
            translator=translator,
            stdin_path=stdin_path,
            usage_sink=token_usage if uses_codex_protocol(engine_now) else None,
            extra_status=_engine_status_fields(attempt_model),
        )
        if sw.externally_terminated:
            externally_terminated = True
            break
        if spawn_error is not None:
            if _restore_failed_switch(spawn_error):
                spawn_error = None
                continue
            break
        wrote_attempt_marker = True
        if tracker.turn_init_seen:
            pending_nudge_prompt = None
        if not executed_agy:
            executed_agy = True
            for a_ent in reversed(attempts_list):
                if a_ent.get("attempt") == job_attempt:
                    a_ent["executed"] = True
                    break

        if (conv_to_resume and tracker.conversation_id
                and tracker.conversation_id != conv_to_resume
                and not conv_lost_retried):
            conv_forked_occurred = True
            _append_runner_log(
                files,
                f"WARNING: conversation forked on resume (requested={conv_to_resume}, got={tracker.conversation_id})",
            )

        res_status = str((tracker.result or {}).get("status", "")).upper()
        stop_kind = stop.get("kind")

        # Read attempt error channels once for switch-fallback, conv-lost recovery, and quota interception.
        _, part_err = _read_stderr_slice(files.stderr, stderr_offset)
        new_step_errs = " ".join(tracker.step_errors[pre_attempt_step_err_n:])
        err_blob = " ".join(
            str(x) for x in ((tracker.result or {}).get("error"), part_err, new_step_errs) if x
        )

        if engine_now == ENGINE_CODEX and res_status == "SUCCESS":
            codex_backoff_level = 0
            _codex_quota_ok()
        if engine_now == ENGINE_CODEX and res_status != "SUCCESS" and stop_kind is None and not codex_auth_retried:
            cls_auth = classify_failure(err_blob, ENGINE_CODEX)
            if cls_auth is not None and cls_auth[0] == JobStatus.AUTH_REQUIRED:
                codex_auth_retried = True
                delay_s = random.uniform(*_codex_auth_retry_range())
                _append_runner_log(files, f"codex sign-in error; retrying once in {delay_s:.0f}s")
                _safe_sw_update(sw, force=True, waiting_for=f"codex sign-in error; retrying once in {delay_s:.0f}s")
                wait_end = time.monotonic() + delay_s
                cancelled_wait = False
                while time.monotonic() < wait_end:
                    if files.cancel.exists() or sw.externally_terminated:
                        cancelled_wait = True
                        break
                    time.sleep(min(0.5, max(0.01, wait_end - time.monotonic())))
                if sw.externally_terminated:
                    externally_terminated = True
                    break
                if not cancelled_wait:
                    del tracker.step_errors[pre_attempt_step_err_n:]
                    if tracker.turn_init_seen and tracker.conversation_id:
                        prompt_override = (
                            "The previous turn stopped on a sign-in error that has since been retried. Check the "
                            "current state of files and processes, then continue the task where you stopped "
                            f"(brief at `{files.prompt.as_posix()}`) and finish with the required JSON report."
                        )
                    continue
        if switch_restore is not None:
            if res_status == "SUCCESS" or stop_kind is not None or tracker.tool_calls > pre_attempt_tool_calls:
                switch_restore = None  # the new engine got to work: no way back
            else:
                cls_sw = classify_failure(err_blob, engine_now)
                if cls_sw is not None and cls_sw[0] == JobStatus.QUOTA_EXCEEDED:
                    switch_restore = None  # the new engine is out of quota too: its own quota wait follows
                elif _restore_failed_switch(err_blob or f"exit={returncode}"):
                    continue

        # Automatic in-place retry on agy's transient `NOT_FOUND (code 404): Requested entity was not found.`
        # Checked strictly on `result.error` (falling back to attempt stderr when `result` is absent or
        # `result.error` is empty), never on recovered mid-turn step_errors, never on agent text, never on
        # non-404 errors, and never on cancelled jobs.
        res_err_404 = (
            str(tracker.result.get("error") or "").strip()
            if isinstance(tracker.result, dict) else ""
        )
        err_404_src = res_err_404 or part_err
        if (
            engine_now == ENGINE_AGY
            and res_status != "SUCCESS"
            and stop_kind is None
            and is_agy_404_not_found(err_404_src)
        ):
            drained_c404 = _drain_cancel_decisions(files, sup_state)
            if files.cancel.exists() or drained_c404 is not None:
                tracker.result = None
                stop = {
                    "kind": "cancel",
                    "reason": _cancel_reason(files) or (f"Cancelled: {drained_c404}" if drained_c404 else "Cancelled."),
                    "nudge": None,
                }
                break
            if (
                agy_404_max_retries > 0
                and turn_404_retries < agy_404_max_retries
                and continues < max_continues_limit
            ):
                failed_at = _now()
                delay_404 = float(_AGY_404_RETRY_DELAY_S)
                _append_runner_log(
                    files,
                    f"agy 404 NOT_FOUND on attempt {job_attempt}; pausing {delay_404:.0f}s before auto-retry "
                    f"({turn_404_retries + 1}/{agy_404_max_retries}, continues={continues}/{max_continues_limit})",
                )
                pause_kind, pause_detail = _sleep_agy_404_retry_pause(
                    files,
                    sw,
                    sup_state,
                    delay_s=delay_404,
                    turn_retry_num=turn_404_retries + 1,
                    max_retries=agy_404_max_retries,
                    err_404_text=err_404_src,
                )
                if pause_kind == "external":
                    externally_terminated = True
                    break
                if pause_kind == "cancel":
                    tracker.result = None
                    stop = {"kind": "cancel", "reason": pause_detail or "Cancelled.", "nudge": None}
                    break
                prev_attempt = job_attempt
                archived_ok = _archive_failed_attempt_for_retry(
                    files,
                    spec,
                    sw,
                    tracker,
                    prev_attempt=prev_attempt,
                    err_text=err_404_src,
                    stderr_text=part_err,
                    engine_now=engine_now,
                    failed_at=failed_at,
                )
                if archived_ok:
                    new_attempt = prev_attempt + 1
                    continues += 1
                    auto_retries += 1
                    turn_404_retries += 1
                    if not attempts_list:
                        attempts_list.append({
                            "attempt": 1,
                            "started_at": sw.data.get("started_at") or sw.data.get("created_at") or failed_at,
                            "ended_at": failed_at,
                            "status": JobStatus.FAILED.value,
                            "outcome": None,
                            "error": redact_emails(err_404_src)[:300],
                            "tool_calls": int(tracker.tool_calls),
                            "tokens": int(tracker.tokens),
                            "executed": True,
                            "engines": list(attempt_engines) or [engine_now],
                            "engine": engine_now,
                            "model": attempt_model,
                            "auto_retry_reason": "agy_404_not_found",
                        })
                    else:
                        prev_ent = next((a for a in reversed(attempts_list) if a.get("attempt") == prev_attempt), None)
                        if prev_ent is not None:
                            prev_ent["status"] = JobStatus.FAILED.value
                            prev_ent["ended_at"] = failed_at
                            prev_ent["error"] = redact_emails(err_404_src)[:300]
                            prev_ent["tool_calls"] = int(tracker.tool_calls)
                            prev_ent["tokens"] = int(tracker.tokens)
                            prev_ent["executed"] = True
                            prev_ent["auto_retry_reason"] = "agy_404_not_found"
                    cont_file = files.dir / f"continue_{new_attempt}.md"
                    retry_body = f"{AGY_404_RETRY_NOTE}\n\n{base_turn_prompt}"
                    if pause_detail:
                        clean_nm = " ".join(pause_detail.split())[:1000]
                        retry_body = f'{retry_body}\n\nSupervisor message: "{clean_nm}"'
                    cont_file_written = False
                    try:
                        cont_file.write_text(retry_body + "\n", encoding="utf-8", newline="\n")
                        cont_file_written = True
                    except OSError as exc:
                        _append_runner_log(files, f"agy 404 auto-retry: could not write {cont_file.name}: {exc}")
                    attempts_list.append({
                        "attempt": new_attempt,
                        "started_at": _now(),
                        "ended_at": None,
                        "status": JobStatus.RUNNING.value,
                        "outcome": None,
                        "error": None,
                        "by": "auto",
                        "note": "auto-retry after agy 404 NOT_FOUND",
                        "auto_retry": True,
                        "continue_file": cont_file.name if cont_file_written else None,
                        "model": attempt_model,
                        "engine": engine_now,
                        "executed": False,
                    })
                    retry_conv = conv_to_resume or tracker.conversation_id
                    if conv_to_resume and tracker.conversation_id and tracker.conversation_id != conv_to_resume:
                        _append_runner_log(
                            files,
                            f"agy 404 auto-retry keeping targeted conversation {conv_to_resume} "
                            f"(ignoring differing result conversation {tracker.conversation_id})",
                        )
                    tracker.conversation_id = retry_conv
                    initial_resume_id = retry_conv
                    tracker.reset_for_new_attempt()
                    job_attempt = new_attempt
                    wrote_attempt_marker = False
                    executed_agy = False
                    attempt_engines = []
                    if cont_file_written:
                        active_prompt_file = cont_file.name
                    if len(retry_body) <= 2500 or not cont_file_written:
                        prompt_override = retry_body[:2500]
                    else:
                        prompt_override = (
                            f"{AGY_404_RETRY_NOTE} "
                            f"{build_continue_pointer_prompt(cont_file, attempt=new_attempt)}"
                        )
                    sup_state["backstop_nudges"] = 0
                    is_404_retry_turn = True
                    agy_404_exhausted = False
                    _append_runner_log(
                        files,
                        f"agy 404 auto-retry #{auto_retries} (turn retry {turn_404_retries}/{agy_404_max_retries}): "
                        f"archived attempt {prev_attempt}, starting attempt {new_attempt} "
                        f"(conv={retry_conv or 'new'})",
                    )
                    _safe_sw_update(
                        sw,
                        force=True,
                        attempt=job_attempt,
                        continues=continues,
                        auto_retries=auto_retries,
                        attempts=list(attempts_list),
                        tool_calls=0,
                        tool_errors=0,
                        tokens=0,
                        recent_trace=[],
                        active_tool=None,
                        waiting=None,
                        waiting_for=(
                            f"retrying after agy 404 NOT_FOUND "
                            f"(attempt {job_attempt}, auto-retry #{auto_retries})"
                        ),
                        supervisor_log=list(sup_state["supervisor_log"]) if sup_state["supervisor_log"] else [],
                    )
                    continue
            else:
                if turn_404_retries > 0:
                    agy_404_exhausted = True
                elif agy_404_max_retries > 0 and continues >= max_continues_limit:
                    _append_runner_log(
                        files,
                        f"agy 404 auto-retry skipped: max_continues reached ({continues}/{max_continues_limit})",
                    )

        # If a switched-model park/continue resume fails without SUCCESS and without running any tools (excluding
        # auth/quota/conversation-lost errors where retrying on the original model cannot help), fall back
        # once to the job's original model regardless of exact refusal wording and disable further switches.
        if (
            (park_resumes > 0 or continue_requested_model is not None)
            and attempt_model != spec["model"]
            and spec["model"] in allowed_model_set
            and engine_for_runtime(attempt_model, rt) == spec_engine
            and res_status != "SUCCESS"
            and stop_kind is None
            and tracker.tool_calls == pre_attempt_tool_calls
        ):
            cls_ns = classify_failure(err_blob, engine_now)
            # an unavailable model (FAILED class) is exactly the case where the original model should be retried
            is_known_non_switch = bool(
                (cls_ns is not None and cls_ns[0] != JobStatus.FAILED) or _CONV_LOST_RE.search(err_blob)
            )
            if not is_known_non_switch:
                model_switch_disabled = True
                if continue_requested_model is not None and park_resumes == 0:
                    continue_model_fallback = True
                snippet = redact_emails(" ".join(err_blob.split()))[:220]
                if _MODEL_SWITCH_ERR_RE.search(err_blob):
                    last_fallback_reason = snippet or f"model switch to '{attempt_model}' rejected"
                elif tracker.init_model is None:
                    detail = snippet or f"exit={returncode}"
                    last_fallback_reason = (
                        f"resume with '{attempt_model}' failed before init ({detail}); "
                        f"retried with original model '{spec['model']}'"
                    )[:240]
                else:
                    detail = snippet or f"exit={returncode}"
                    last_fallback_reason = (
                        f"resume with '{attempt_model}' failed with zero tool calls ({detail}); "
                        f"retried with original model '{spec['model']}'"
                    )[:240]
                del tracker.step_errors[pre_attempt_step_err_n:]
                label_ctx = f"park_resume #{park_resumes}" if park_resumes > 0 else f"continue attempt #{job_attempt}"
                _append_runner_log(
                    files,
                    f"{label_ctx} with '{attempt_model}' failed without tool calls; "
                    f"falling back to original model '{spec['model']}' ({last_fallback_reason})",
                )
                _safe_sw_update(
                    sw, force=True, current_model=spec["model"],
                    waiting_for=f"retrying {label_ctx} with original model '{spec['model']}'",
                )
                continue

        if continue_requested_model is not None and not continue_model_recorded:
            observed_cm = tracker.init_model
            orig_m = str(spec["model"])
            continue_actual_model = observed_cm or attempt_model
            if (attempt_model.casefold() != orig_m.casefold()
                    and observed_cm is not None
                    and observed_cm.casefold() == orig_m.casefold()):
                model_switch_disabled = True
                continue_model_fallback = True
                _append_runner_log(
                    files,
                    f"agy init reported original model '{observed_cm}' instead of requested '{attempt_model}' "
                    f"on continue attempt #{job_attempt}; keeping original model",
                )
            continue_model_recorded = True

        # One-time fresh-conversation recovery if `--conversation <id>` is lost (e.g. after account switch).
        if (
            conv_to_resume
            and not conv_lost_retried
            and res_status != "SUCCESS"
            and stop_kind is None
            and tracker.tool_calls == pre_attempt_tool_calls
            and _CONV_LOST_RE.search(err_blob)
        ):
            conv_lost_retried = True
            conv_lost_occurred = True
            ev_prev = load_evidence(files.stream, fuse_name=str(rt.get("fuse_mcp_name") or "ztc-fuse"))
            prev_cmds = [str(s.get("command") or "") for s in ev_prev.steps if s.get("command")]
            extra_f = (files.dir / active_prompt_file) if active_prompt_file != "prompt.md" else None
            rec_file = files.dir / "conv_lost_recovery.md"
            rec_doc = build_conv_lost_recovery_document(
                job_id=spec["job_id"],
                prompt_file=files.prompt,
                extra_file=extra_f,
                writes=ev_prev.writes,
                commands=prev_cmds,
                reason=redact_emails(err_blob)[:220],
            )
            try:
                rec_file.write_text(rec_doc, encoding="utf-8", newline="\n")
                tracker.conversation_id = None
                initial_resume_id = None
                prompt_override = (
                    f"The previous conversation was unavailable. Read the recovery instructions in the local "
                    f"UTF-8 file `{rec_file.as_posix()}` and finish this job. Return a final JSON report "
                    f"matching the enforced schema."
                )
                active_prompt_file = rec_file.name
                del tracker.step_errors[pre_attempt_step_err_n:]
                _append_runner_log(
                    files,
                    f"conversation {conv_to_resume} unavailable; retrying once in a fresh conversation ({rec_file.name})",
                )
                _safe_sw_update(
                    sw, force=True,
                    waiting_for="previous conversation unavailable; retrying once in a fresh conversation",
                )
                continue
            except OSError as exc:
                _append_runner_log(files, f"could not write {rec_file.name} for conversation-lost recovery: {exc}")

        if park_resumes > 0 and pending_park_resume_record:
            requested_m = configured_park_resume_model or spec["model"]
            observed_m = tracker.init_model
            orig_m = str(spec["model"])
            verified_m = observed_m is not None
            switched_m = bool(
                observed_m is not None
                and observed_m.casefold() == attempt_model.casefold()
                and observed_m.casefold() != orig_m.casefold()
            )
            silent_kept = bool(
                attempt_model.casefold() != orig_m.casefold()
                and observed_m is not None
                and observed_m.casefold() == orig_m.casefold()
            )
            unexpected_model = bool(
                observed_m is not None
                and observed_m.casefold() != attempt_model.casefold()
                and not silent_kept
            )
            if silent_kept:
                model_switch_disabled = True
                _append_runner_log(
                    files,
                    f"agy init reported original model '{observed_m}' instead of requested '{attempt_model}' "
                    f"on park_resume #{park_resumes}; keeping original model for subsequent resumes",
                )
            elif unexpected_model:
                _append_runner_log(
                    files,
                    f"agy init reported unexpected model label '{observed_m}' for requested '{attempt_model}' "
                    f"on park_resume #{park_resumes}",
                )
            rec_m: dict[str, Any] = {
                "park_resume": park_resumes,
                "park_count": park_count,
                "requested_model": requested_m,
                "actual_model": observed_m,
                "verified": verified_m,
                "switched": switched_m,
            }
            if last_fallback_reason:
                rec_m["fallback"] = True
                rec_m["fallback_reason"] = last_fallback_reason
            elif silent_kept:
                rec_m["fallback"] = True
                rec_m["fallback_reason"] = (
                    f"agy init reported model '{observed_m}' instead of requested '{attempt_model}'"
                )
            elif (
                model_switch_disabled
                and configured_park_resume_model
                and configured_park_resume_model.casefold() != orig_m.casefold()
            ):
                rec_m["fallback"] = True
                rec_m["fallback_reason"] = "model switch disabled after earlier resume fallback"
            park_resume_models.append(rec_m)
            pending_park_resume_record = False
            last_fallback_reason = None
            _safe_sw_update(
                sw, force=True, park_resume_models=list(park_resume_models),
                current_model=observed_m or attempt_model,
            )

        # codex has no enforced output schema: one repair turn when its final message is not the JSON report.
        if (uses_codex_protocol(engine_now) and res_status == "SUCCESS" and stop_kind is None and not codex_repair_done
                and tracker.conversation_id
                and not isinstance((tracker.result or {}).get("structured_output"), dict)):
            codex_repair_done = True
            prompt_override = (
                "Your last message was not the required final JSON report. Reply now with ONLY that JSON object "
                "(no prose, no code fences), describing the work already done in this job."
            )
            _append_runner_log(files, "codex final message had no JSON report; asking once for the report")
            continue

        # Check for `outcome: "parked"` on any SUCCESS turn (before treating as terminal or nudge).
        if res_status == "SUCCESS" and stop_kind not in ("breaker", "config"):
            cand_report = extract_report(tracker.result or {})
            if str(cand_report.get("outcome") or "").strip().lower() == "parked":
                drained_note = _drain_cancel_decisions(files, sup_state)
                if stop_kind == "cancel" or files.cancel.exists() or drained_note is not None:
                    tracker.result = None
                    reason = (
                        _cancel_reason(files)
                        or (f"Cancelled: {drained_note}" if drained_note else None)
                        or stop.get("reason")
                        or "Cancelled."
                    )
                    stop = {"kind": "cancel", "reason": reason, "nudge": None}
                    break

                colab_en = spec.get("colab") is True
                owned_c = owned_sessions_for_job(state_dir, str(spec["job_id"]), include_stopped=False) if colab_en else None
                norm_park, rej = validate_park_request(
                    cand_report.get("park"),
                    ssh_hosts=spec.get("ssh_hosts") or (),
                    gq_root=rt.get("gq_root"),
                    park_policy=park_policy,
                    park_count=park_count,
                    conversation_id=tracker.conversation_id,
                    colab_enabled=colab_en,
                    owned_colab_sessions=owned_c,
                )
                if rej is not None:
                    rej_code, rej_text = rej
                    coerced_report = dict(cand_report)
                    coerced_report["outcome"] = "partial"
                    park_rejection = {
                        "code": rej_code,
                        "text": rej_text,
                        "original_outcome": "parked",
                    }
                    _append_runner_log(files, f"park rejected ({rej_code}): {rej_text}")
                    break

                assert norm_park is not None
                # Clear any open/acked stall alert from the turn that just completed cleanly.
                if (isinstance(sup_state["stall_alert"], dict)
                        and sup_state["stall_alert"].get("state") in ("open", "acked")):
                    cl_al = dict(sup_state["stall_alert"])
                    cl_al["state"] = "cleared"
                    cl_al["cleared_at"] = _now()
                    sup_state["stall_alert"] = cl_al
                    sup_state["last_stall"] = _compact_last_stall(cl_al)
                sup_state["backstop_nudges"] = 0
                sup_state["wait_until_mono"] = None
                sup_state["alert_opened_mono"] = None
                # Apply any late `set_stall` decisions before draining stale wait/nudge/unpark decisions.
                _apply_queued_set_stall(files, sup_state)
                _drain_pending_decisions(
                    files, sup_state, include_non_cancel=True, ignore_tag="turn ended (entering PARKED)",
                )

                next_park_count = park_count + 1
                since_ep = _now()
                until_ep = _park_deadline_epoch(since_ep, float(norm_park["max_hours"]))
                if colab_en:
                    rem_h = remaining_budget_hours_for_job(
                        state_dir, str(spec["job_id"]), float(spec.get("colab_budget_cu") or 20.0)
                    )
                    if rem_h is not None:
                        budget_until = round(since_ep + max(0.0, rem_h) * 3600.0, 2)
                        if budget_until < until_ep:
                            _append_runner_log(
                                files,
                                f"park #{next_park_count} deadline capped by remaining Colab budget "
                                f"({rem_h:.2f}h remaining; requested max_hours={norm_park['max_hours']})",
                            )
                            until_ep = budget_until
                turn_summary = str(cand_report.get("summary") or "")[:240]

                # Build and write park_state.json FIRST (before mutating sessions.json or clearing tracker.result)
                # so a transient disk error falls back to outcome="partial" instead of losing the turn report.
                tracker_snap = tracker.to_snapshot()
                pstate_obj: dict[str, Any] = {
                    "version": 1,
                    "active": True,
                    "kind": "remote",
                    "attempt": job_attempt,
                    "continues": continues,
                    "auto_retries": auto_retries,
                    "reopened_via_continue": reopened_via_continue,
                    "attempts": list(attempts_list),
                    "conversation_id": tracker.conversation_id,
                    "base_conversation_id": base_conversation_id or tracker.conversation_id,
                    "initial_resume_id": initial_resume_id,
                    "expected_conv": expected_conv,
                    "session_upserted": session_upserted,
                    "skip_session_upsert": skip_session_upsert,
                    "since": since_ep,
                    "until": until_ep,
                    "max_hours": norm_park["max_hours"],
                    "poll_seconds": norm_park["poll_seconds"],
                    "wait_for": norm_park["wait_for"],
                    "resume_prompt": norm_park["resume_prompt"],
                    "summary": turn_summary,
                    "open_issues": (
                        [
                            str(x).strip()[:300]
                            for x in cand_report["open_issues"][:20]
                            if isinstance(x, str) and x.strip()
                        ]
                        if isinstance(cand_report.get("open_issues"), list) else []
                    ),
                    "needs_decision": (
                        [
                            str(x).strip()[:300]
                            for x in cand_report["needs_decision"][:20]
                            if isinstance(x, str) and x.strip()
                        ]
                        if isinstance(cand_report.get("needs_decision"), list) else []
                    ),
                    "numbers": (
                        [
                            {"name": str(n.get("name") or "?")[:40], "value": str(n.get("value") if n.get("value") is not None else "")[:32]}
                            for n in cand_report["numbers"][:12]
                            if isinstance(n, dict)
                        ]
                        if isinstance(cand_report.get("numbers"), list) else []
                    ),
                    "park_count": next_park_count,
                    "park_resumes": park_resumes,
                    "parked_seconds_total": parked_seconds_total,
                    "park_resume_models": list(park_resume_models),
                    "model_switch_disabled": bool(model_switch_disabled),
                    "resumes": resumes,
                    "quota_started_at": quota_started_at,
                    "quota_deadline": quota_deadline,
                    "quota_resumes": quota_resumes,
                    "quota_seconds_total": quota_seconds_total,
                    "quota_contradictions": quota_contradictions,
                    "quota_last_resume_at": quota_last_resume_at,
                    "continue_requested_model": continue_requested_model,
                    "continue_file": continue_file_name,
                    "continue_model_recorded": continue_model_recorded,
                    "continue_model_fallback": continue_model_fallback,
                    "continue_actual_model": continue_actual_model,
                    "executed_agy": executed_agy,
                    "conv_lost_retried": conv_lost_retried,
                    "conv_lost_occurred": conv_lost_occurred,
                    "conv_forked_occurred": conv_forked_occurred,
                    "orig_prompt_file": active_prompt_file,
                    "last_check": None,
                    "states": {},
                    "host_errors": {},
                    "host_error_since": {},
                    "missing_polls": {},
                    "poll_errors": 0,
                    "wake_reason": None,
                    "wake_by": None,
                    "wake_note": None,
                    "wake_message": None,
                    "tracker": tracker_snap,
                    "sup_state": _serialize_sup_state(sup_state),
                }
                pstate_obj.update(_engine_park_fields())
                try:
                    atomic_write_json(files.park_state, pstate_obj)
                except OSError as exc:
                    rej_text = f"invalid park request: could not persist park_state.json ({exc})"
                    coerced_report = dict(cand_report)
                    coerced_report["outcome"] = "partial"
                    park_rejection = {
                        "code": "park_invalid",
                        "text": rej_text[:220],
                        "original_outcome": "parked",
                    }
                    _append_runner_log(files, f"park aborted on park_state write error: {exc}")
                    break

                park_count = next_park_count
                # Upsert sessions.json (best-effort) once on first park for multi-day durability.
                if spec.get("session_key") and tracker.conversation_id and not skip_session_upsert:
                    try:
                        if not session_upserted:
                            srec = sessions.upsert(
                                spec["session_key"], tracker.conversation_id, spec["model"],
                                spec["workspace_dir"], spec["job_id"], JobStatus.PARKED.value,
                                expected_conversation_id=expected_conv, increment_turn=True,
                                **_sess_kw(),
                            )
                            if srec is not None:
                                session_upserted = True
                                expected_conv = tracker.conversation_id
                        else:
                            srec = sessions.upsert(
                                spec["session_key"], tracker.conversation_id, spec["model"],
                                spec["workspace_dir"], spec["job_id"], JobStatus.PARKED.value,
                                expected_conversation_id=expected_conv, increment_turn=False,
                                expected_last_job_id=spec["job_id"],
                                **_sess_kw(),
                            )
                            if srec is not None:
                                expected_conv = tracker.conversation_id
                        pstate_obj["session_upserted"] = session_upserted
                        pstate_obj["expected_conv"] = expected_conv
                        atomic_write_json(files.park_state, pstate_obj)
                    except (OSError, TimeoutError) as exc:
                        _append_runner_log(files, f"sessions.json upsert at park entry skipped: {exc}")

                # Reset per-turn result before entering park loop so cancelling never looks like SUCCESS.
                tracker.begin_attempt()

                # Reload from disk (exercises recovery serialization on every park).
                reloaded = read_json(files.park_state, default=None)
                if _valid_park_state_snapshot(reloaded, spec=spec, expected_attempt=job_attempt):
                    pstate_obj = dict(reloaded)

                park_status_fields: dict[str, Any] = {
                    "status": JobStatus.PARKED.value,
                    "waiting_for": f"parked: waiting on {summarize_wait_for(norm_park['wait_for'], {})}",
                    "waiting": None,
                    "slot": None,
                    "active_tool": None,
                    "current_model": None,
                    "agy_pid": None,
                    "agy_identity": None,
                    "conversation_id": tracker.conversation_id,
                    "session_upserted": session_upserted,
                    "expected_conv": expected_conv,
                    "tool_calls": tracker.tool_calls,
                    "tool_errors": tracker.tool_errors,
                    "recent_trace": list(tracker.trace),
                    "launch_commands": tracker.launches[-10:],
                    "tokens": tracker.tokens,
                    "resumes": resumes,
                    "park_count": park_count,
                    "park_resumes": park_resumes,
                    "parked_seconds_total": round(parked_seconds_total, 1),
                    "parked": _build_status_parked(pstate_obj),
                    "stall_minutes": sup_state["stall_minutes"],
                }
                if park_resume_models:
                    park_status_fields["park_resume_models"] = list(park_resume_models)
                park_status_fields.update(_engine_status_fields(attempt_model))
                if sup_state["stall_alert"] is not None:
                    park_status_fields["stall_alert"] = dict(sup_state["stall_alert"])
                if sup_state["last_stall"] is not None:
                    park_status_fields["last_stall"] = dict(sup_state["last_stall"])
                if sup_state["supervisor_log"]:
                    park_status_fields["supervisor_log"] = list(sup_state["supervisor_log"])
                _safe_sw_update(sw, force=True, **park_status_fields)
                if sw.externally_terminated:
                    externally_terminated = True
                    _remove_park_state(files)
                    ext_st = str(read_status(files).get("status") or JobStatus.CANCELLED.value)
                    if session_upserted and spec.get("session_key") and tracker.conversation_id:
                        try:
                            sessions.upsert(
                                spec["session_key"], tracker.conversation_id, spec["model"],
                                spec["workspace_dir"], spec["job_id"], ext_st,
                                expected_conversation_id=expected_conv, increment_turn=False,
                                expected_last_job_id=spec["job_id"],
                                **_sess_kw(),
                            )
                        except (OSError, TimeoutError):
                            pass
                    break

                # Release ONLY the concurrency slot; KEEP session_lock, queue_entry, and runner.lock.
                locks.release_slot()
                _refresh_workstream_quiet(spec, rt, files)
                if cand_report.get("notes_suggestions"):
                    try:
                        added_notes = append_notes_suggestions(
                            workspace, cand_report.get("notes_suggestions"), job_id=str(spec["job_id"]),
                        )
                        if added_notes:
                            _append_runner_log(files, f"appended {len(added_notes)} note suggestion(s) to notes_inbox.md")
                    except Exception as exc:  # noqa: BLE001
                        _append_runner_log(files, f"notes_inbox append failed (park turn): {exc}")
                _append_runner_log(
                    files,
                    f"entered PARKED #{park_count} (until={until_ep}, poll={norm_park['poll_seconds']}s, "
                    f"slot released, session lock kept): {summarize_wait_for(norm_park['wait_for'], {})}",
                )
                pending_park = pstate_obj
                pending_park_just_entered = False
                continue

        # Automatic quota recovery: when a turn ends in QUOTA_EXCEEDED and `park_policy != "off"`,
        # enter a PARKED quota-wait (slot released, session lock kept), poll `agy usage` read-only
        # every `quota_poll_seconds` (default 5 min), and resume when quota > 0 or at parsed reset time.
        if stop_kind is None and res_status != "SUCCESS":
            classified_q = forced_quota or classify_failure(err_blob, engine_now)
            forced_quota = None
            if classified_q is not None and classified_q[0] == JobStatus.QUOTA_EXCEEDED:
                q_res = _enter_quota_park(classified_q, err_blob, attempt_model, turn_started_mono)
                if q_res == "break":
                    break
                if q_res == "parked":
                    continue

        if stop_kind != "nudge":
            break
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
        pending_nudge_prompt = prompt_override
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
        _safe_sw_update(sw, force=True, **upd_fields)

    if externally_terminated:
        _append_runner_log(files, "exiting without overwriting externally committed terminal status")
        return

    _drain_pending_decisions(files, sup_state, include_non_cancel=True)
    full_stderr, attempt_stderr = _read_stderr_slice(files.stderr, stderr_offset)
    full_stderr = redact_emails(full_stderr)
    attempt_stderr = redact_emails(attempt_stderr)
    if park_abort_error is not None:
        status, error = JobStatus.FAILED, redact_emails(park_abort_error)
    elif quota_terminal_error is not None:
        status, error = JobStatus.QUOTA_EXCEEDED, redact_emails(quota_terminal_error)
    elif spawn_error is not None:
        prefix = f"Resume #{resumes}: " if resumes else (f"Park resume #{park_resumes}: " if park_resumes else "")
        status, error = JobStatus.FAILED, redact_emails(f"{prefix}{spawn_error}")
    else:
        status, error = _final_status(stop, tracker, attempt_stderr, returncode, files, engine_now)
        if error:
            error = redact_emails(error)
    if status == JobStatus.FAILED and agy_404_exhausted:
        hint_404 = (
            "repeated 404 on this conversation — submit the brief under a new session_key "
            "pointing at the earlier report"
        )
        error = f"{error} ({hint_404})" if error else hint_404
    if status == JobStatus.FAILED and last_park_context is not None and error and _CONV_LOST_RE.search(error):
        error = f"[park_resume_lost] {error}"

    if coerced_report is not None and status == JobStatus.SUCCESS:
        report: Optional[dict[str, Any]] = coerced_report
    else:
        report = extract_report(tracker.result) if status == JobStatus.SUCCESS and tracker.result else None

    verification = None
    if report is not None:
        _safe_sw_update(sw, force=True, waiting_for="cross-checking the report (verification)")
        extra_vflags = [(park_rejection["code"], park_rejection["text"])] if park_rejection else None
        verification = _verify(spec, rt, files, tracker, report, extra_flags=extra_vflags, job_attempt=job_attempt)

    # Record known-good agy version and supersede earlier failed turns only if not already externally terminated.
    disk_terminal = is_terminal_value(read_status(files).get("status"))
    if (not disk_terminal
            and status == JobStatus.SUCCESS
            and isinstance(verification, dict)
            and verification.get("ok") is True
            and engine_now == ENGINE_AGY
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
    if not disk_terminal and status == JobStatus.SUCCESS and outcome in SUCCEEDED_REPORT_OUTCOMES:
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

    if job_attempt > 1 and not executed_agy:
        continues = max(0, continues - 1)
    attempts_final = _finalize_attempts_list(
        attempts_list,
        job_attempt,
        status=status.value,
        outcome=outcome or None,
        error=error,
        tool_calls=tracker.tool_calls,
        tokens=tracker.tokens,
        actual_model=continue_actual_model,
        model_fallback=continue_model_fallback,
        executed=executed_agy,
        conversation_lost=conv_lost_occurred,
        conversation_forked=conv_forked_occurred,
    )
    final_conv_id = tracker.conversation_id or base_conversation_id

    resolution_kwargs: Optional[dict[str, Any]] = None
    if reopened_via_continue and not disk_terminal and status == JobStatus.SUCCESS:
        cand_st = dict(sw.data, status=status.value, attempt=job_attempt, continues=continues)
        cand_full = {"status": status.value, "attempt": job_attempt, "report": report, "verification": verification}
        if is_clean_success(files, cand_st, cand_full):
            prior_non_clean = [
                int(a["attempt"])
                for a in attempts_final[:-1]
                if isinstance(a.get("attempt"), int)
                and (str(a.get("status") or "").upper() != JobStatus.SUCCESS.value
                     or str(a.get("outcome") or "").strip().lower() != "success")
            ]
            if prior_non_clean or continues > 0:
                resolved_nums = [
                    int(a["attempt"]) for a in attempts_final[:-1] if isinstance(a.get("attempt"), int)
                ]
                resolution_kwargs = {
                    "by": "auto",
                    "resolved_by": "continue",
                    "superseded_by": None,
                    "attempt": job_attempt,
                    "resolves_attempts": resolved_nums or list(range(1, job_attempt)),
                    "note": f"resolved by continue attempt {job_attempt}",
                    "overwrite": True,
                }

    commit_fields: dict[str, Any] = {
        "status": status.value,
        "attempt": job_attempt,
        "continues": continues,
        "error": error,
        "conversation_id": final_conv_id,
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
        "next_alert_id": int(sup_state.get("next_alert_id") or 1),
        "current_model": None,
        "parked": None,
    }
    if tracker.thinking_tokens > 0:
        commit_fields["thinking_tokens"] = int(tracker.thinking_tokens)
    if tracker.result_usage:
        commit_fields["result_usage"] = dict(tracker.result_usage)
    commit_fields.update(_engine_status_fields(_select_attempt_model()))
    if attempts_final:
        commit_fields["attempts"] = normalize_attempts(
            attempts_final, submitted_model=spec["model"], current_model=commit_fields.get("model"), rt=rt)
    if auto_retries > 0:
        commit_fields["auto_retries"] = auto_retries
    if quota_resumes > 0:
        commit_fields["quota_resumes"] = quota_resumes
    if quota_seconds_total > 0:
        commit_fields["quota_seconds_total"] = round(quota_seconds_total, 1)
    if park_count > 0:
        commit_fields["park_count"] = park_count
    if park_resumes > 0:
        commit_fields["park_resumes"] = park_resumes
    if park_resume_models:
        commit_fields["park_resume_models"] = list(park_resume_models)
    if parked_seconds_total > 0:
        commit_fields["parked_seconds_total"] = round(parked_seconds_total, 1)
    if park_rejection is not None:
        commit_fields["park_rejection"] = dict(park_rejection)
    if report is None and last_park_context is not None:
        commit_fields["park_resume_context"] = dict(last_park_context)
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
    _remove_park_state(files)
    _remove_continue_state(files)
    _clear_recover_stamp(files)
    # Reap all Colab runtimes owned by this job BEFORE committing terminal status (worker KillOnCloseJob
    # is already terminated). Sets per-job tombstone so late creates cannot sneak through.
    final_cu = _reap_colab_quiet(spec, rt, files, f"job_terminal:{status.value}")
    if final_cu is not None:
        commit_fields["colab_cu_spent"] = final_cu
    # Append idempotent notes_suggestions before terminal commit so a coordinator woken by `wait`
    # immediately sees the updated inbox count in `wf_digest`.
    if (not disk_terminal and not sw.externally_terminated
            and isinstance(report, dict) and report.get("notes_suggestions")):
        try:
            added_notes = append_notes_suggestions(
                workspace, report.get("notes_suggestions"), job_id=str(spec["job_id"]),
            )
            if added_notes:
                _append_runner_log(files, f"appended {len(added_notes)} note suggestion(s) to notes_inbox.md")
        except Exception as exc:  # noqa: BLE001
            _append_runner_log(files, f"notes_inbox append failed: {exc}")
    committed = sw.commit(
        spec, tracker, report, full_stderr, verification=verification,
        resolution_kwargs=resolution_kwargs, **commit_fields,
    )
    # Run best-effort sessions.upsert AFTER commit (while session_lock is still held) so a transient
    # sessions.lock timeout can never drop a finished SUCCESS report, and externally terminated jobs
    # do not write a mismatched SUCCESS last_status.
    if committed and spec.get("session_key") and final_conv_id and park_abort_error is None and not skip_session_upsert:
        try:
            if session_upserted:
                sessions.upsert(
                    spec["session_key"], final_conv_id, spec["model"], spec["workspace_dir"],
                    spec["job_id"], status.value, expected_conversation_id=expected_conv,
                    increment_turn=False, expected_last_job_id=spec["job_id"],
                    **_sess_kw(),
                )
            else:
                cur_s = sessions.get(spec["session_key"])
                other_s = cur_s.get("last_job_id") if isinstance(cur_s, dict) else None
                if reopened_via_continue and other_s and other_s != spec["job_id"]:
                    _append_runner_log(
                        files,
                        f"sessions.json upsert skipped after continue: session already advanced by {other_s}",
                    )
                else:
                    sessions.upsert(
                        spec["session_key"], final_conv_id, spec["model"], spec["workspace_dir"],
                        spec["job_id"], status.value, expected_conversation_id=expected_conv,
                        increment_turn=(not reopened_via_continue),
                        **_sess_kw(),
                    )
        except (OSError, TimeoutError) as exc:
            _append_runner_log(files, f"sessions.json upsert after commit failed: {exc}")
    if committed:
        _refresh_workstream_quiet(spec, rt, files)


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
            report: dict[str, Any], *,
            extra_flags: Optional[Iterable[tuple[str, str]]] = None,
            job_attempt: int = 1) -> dict[str, Any]:
    """Cross-check the report against the job's own stream and the servers; never raises. Launches found in
    scripts the agent wrote and ran are added to tracker.launches (they keep running after the job)."""
    try:
        fuse_name = str(rt.get("fuse_mcp_name") or "ztc-fuse")
        ev = load_evidence(files.stream, fuse_name=fuse_name)
        ev_cur = load_evidence(files.stream, fuse_name=fuse_name, min_attempt=job_attempt) if job_attempt > 1 else None
        for item in script_launches(ev):
            if item not in tracker.launches:
                tracker.launches.append(item)
        brief_text = files.prompt.read_text(encoding="utf-8", errors="replace") if files.prompt.exists() else ""
        # Leave job_end_epoch=None for live end-of-job checks so remote mtime compares directly against
        # remote NOW on the same clock without RTT skew; audit(reverify=True) passes saved finished_at.
        return verify_report(
            report=report, ev=ev, current_ev=ev_cur, job_id=spec["job_id"], read_only=bool(spec.get("read_only")),
            fuse_mode=str(spec.get("fuse_review") or ("required" if spec.get("require_fuse_review") else "off")),
            artifacts_dir=str(files.dir / "artifacts"), ssh_hosts=spec.get("ssh_hosts") or [],
            launches=[x for x in tracker.launches if not x.startswith("[script ")], gq_root=rt.get("gq_root"),
            remote=bool(rt.get("verify_remote", True)),
            workspace_dir=spec.get("workspace_dir"),
            rules_file=rt.get("rules_file"),
            brief_text=brief_text,
            write_scope=spec.get("write_scope"),
            extra_flags=extra_flags)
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
                  returncode: Optional[int], files: JobFiles, engine: str = ENGINE_AGY
                  ) -> tuple[JobStatus, Optional[str]]:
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
        return JobStatus.CIRCUIT_BROKEN, (f"Circuit breaker: {reason}. {engine} was stopped; see "
                                          f"{files.stream.as_posix()}. Resume the session with a corrected "
                                          "brief or diagnose first.")
    if kind == "stall":
        return JobStatus.STALLED, reason
    if kind == "timeout":
        return JobStatus.TIMEOUT, reason
    # classify on error channels only: the agent's own text may discuss quotas or OAuth
    err_text = " ".join(str(x) for x in (result.get("error"), stderr_text, " ".join(tracker.step_errors)) if x)
    classified = classify_failure(err_text, engine)
    if classified:
        return classified
    if "TIMEOUT" in result_status or "DEADLINE" in result_status:
        return JobStatus.TIMEOUT, f"{engine} reported timeout status ({result_status})."
    detail = (str(result.get("error") or "").strip() or (tracker.step_errors[-1] if tracker.step_errors else "")
              or stderr_text[-500:].strip() or f"{engine} exited with code {returncode} without a SUCCESS result.")
    return JobStatus.FAILED, f"{engine} failed: {detail}"


def write_full_result(files: JobFiles, spec: dict[str, Any], status: dict[str, Any],
                      tracker: Optional[StreamTracker], report: Optional[dict[str, Any]],
                      stderr_text: str = "", verification: Optional[dict[str, Any]] = None,
                      *, output_path: Optional[Path] = None) -> None:
    """Final payload. Top-level keys are ordered by importance for the coordinator (truncation keeps
    job_id/status/full_result_file/job_dir and drops low-value keys first)."""
    result = (tracker.result if tracker else None) or {}
    launches = (tracker.launches if tracker else None) or status.get("launch_commands") or []
    payload: dict[str, Any] = {
        "job_id": spec.get("job_id") or status.get("job_id"),
        "status": status.get("status"),
        "attempt": int(status.get("attempt") or 1),
        "title": spec.get("task_title") or status.get("title"),
        "model": status.get("model") or spec.get("model"),
        "submitted_model": status.get("submitted_model") or spec.get("model"),
        "priority": normalize_priority_safe(spec.get("priority") or status.get("priority")),
        "session_key": spec.get("session_key"),
        "conversation_id": status.get("conversation_id"),
        "engine": status.get("engine") or spec.get("engine") or ENGINE_AGY,
    }
    if status.get("engine_model"):
        payload["engine_model"] = status["engine_model"]
    if isinstance(status.get("conversations"), dict) and len(status["conversations"]) > 1:
        payload["conversations"] = dict(status["conversations"])
    if isinstance(status.get("engine_switches"), list) and status["engine_switches"]:
        payload["engine_switches"] = [dict(x) for x in status["engine_switches"][-5:] if isinstance(x, dict)]
    if isinstance(status.get("token_usage"), dict) and status["token_usage"]:
        payload["token_usage"] = dict(status["token_usage"])
    if status.get("continues"):
        payload["continues"] = int(status["continues"])
    if status.get("auto_retries"):
        payload["auto_retries"] = int(status["auto_retries"])
    if isinstance(status.get("attempts"), list) and status["attempts"]:
        payload["attempts"] = normalize_attempts(
            status["attempts"], submitted_model=spec.get("model"), current_model=status.get("model"),
            rt=spec.get("runtime") if isinstance(spec.get("runtime"), dict) else None)
    if isinstance(spec.get("write_scope"), list):
        payload["write_scope"] = list(spec["write_scope"])
    bt = spec.get("brief_template") or status.get("brief_template")
    if isinstance(bt, str) and bt.strip():
        payload["brief_template"] = bt.strip()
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
    orig_s = status.get("origin_session")
    if not (isinstance(orig_s, dict) and orig_s.get("session_id")):
        orig_s = spec.get("origin_session")
    if isinstance(orig_s, dict) and orig_s.get("session_id"):
        payload["origin_session"] = orig_s
    hc_val = status.get("host_client") or spec.get("host_client")
    if isinstance(hc_val, str) and hc_val.strip():
        payload["host_client"] = hc_val.strip()
    if verification is not None:
        payload["verification"] = verification  # supervisor's cross-checks: read flags before the report
    if report is not None:
        payload["report"] = report
    else:
        raw_err = status.get("error")
        payload["error"] = redact_emails(raw_err) if isinstance(raw_err, str) and raw_err else raw_err
    if launches:
        payload["launch_commands"] = launches  # long-lived work started by the agent: check it even on failure
    payload["elapsed_seconds"] = _elapsed(status)
    payload["tool_calls"] = status.get("tool_calls", 0)
    if "resumes" in status:
        payload["resumes"] = int(status.get("resumes") or 0)
    if status.get("quota_resumes"):
        payload["quota_resumes"] = int(status["quota_resumes"])
    if status.get("quota_seconds_total"):
        payload["quota_seconds_total"] = round(float(status["quota_seconds_total"]), 1)
    if status.get("park_count"):
        payload["park_count"] = int(status["park_count"])
    if status.get("park_resumes"):
        payload["park_resumes"] = int(status["park_resumes"])
    prm = spec.get("park_resume_model") or status.get("park_resume_model")
    if isinstance(prm, str) and prm.strip():
        payload["park_resume_model"] = prm.strip()
    if isinstance(status.get("park_resume_models"), list) and status["park_resume_models"]:
        payload["park_resume_models"] = [dict(x) for x in status["park_resume_models"] if isinstance(x, dict)]
    if status.get("parked_seconds_total"):
        payload["parked_seconds_total"] = round(float(status["parked_seconds_total"]), 1)
    if isinstance(status.get("park_rejection"), dict):
        payload["park_rejection"] = dict(status["park_rejection"])
    if report is None and isinstance(status.get("park_resume_context"), dict):
        payload["park_resume_context"] = dict(status["park_resume_context"])
    if status.get("last_stall") is not None:
        payload["last_stall"] = status["last_stall"]
    if status.get("supervisor_log"):
        payload["supervisor_log"] = status["supervisor_log"]
    if spec.get("colab") is True:
        payload["colab"] = True
        if spec.get("colab_budget_cu") is not None:
            payload["colab_budget_cu"] = spec["colab_budget_cu"]
        rt_spec = spec.get("runtime") if isinstance(spec.get("runtime"), dict) else {}
        sd_raw = rt_spec.get("state_dir") or (
            str(Path(rt_spec["sessions_file"]).parent) if rt_spec.get("sessions_file") else None
        )
        jid_cur = str(spec.get("job_id") or status.get("job_id") or "")
        if sd_raw and jid_cur:
            rts = job_colab_runtimes_summary(Path(sd_raw), jid_cur)
            if rts:
                payload["colab_runtimes"] = rts
    if status.get("colab_cu_spent") is not None:
        payload["colab_cu_spent"] = status["colab_cu_spent"]
    if spec.get("gpu_build") is True:
        payload["gpu_build"] = True
        if spec.get("gpu_build_host"):
            payload["gpu_build_host"] = spec["gpu_build_host"]
        if spec.get("gpu_build_root"):
            payload["gpu_build_root"] = spec["gpu_build_root"]
    sv = spec.get("server_version") or status.get("server_version")
    if isinstance(sv, str) and sv.strip():
        payload["server_version"] = sv.strip()
    tv = status.get("tool_version")
    if isinstance(tv, str) and tv.strip():
        payload["tool_version"] = tv.strip()
    if status.get("agy_version") is not None:
        payload["agy_version"] = status["agy_version"]
    if report is None:
        payload["recent_trace"] = status.get("recent_trace") or []
        if tracker and tracker.last_text:
            payload["last_agent_text"] = redact_emails(tracker.last_text)[-800:]
        if stderr_text.strip():
            payload["stderr_tail"] = redact_emails(stderr_text)[-800:]
    payload["tool_errors"] = status.get("tool_errors", 0)
    payload["resumed_conversation_id"] = status.get("resumed_conversation_id")
    usage_val = result.get("usage") or status.get("result_usage")
    if usage_val is None and tracker and tracker.result_usage:
        usage_val = dict(tracker.result_usage)
    payload["usage"] = usage_val
    think_tok = (tracker.thinking_tokens if tracker and tracker.thinking_tokens else status.get("thinking_tokens"))
    if isinstance(think_tok, int) and think_tok > 0:
        payload["thinking_tokens"] = think_tok
    if tracker and tracker.history:
        payload["tool_history"] = tracker.history  # full list; dropped from the compact view first
    payload["job_dir"] = str(files.dir)
    dest = output_path if output_path is not None else files.full_result
    payload["full_result_file"] = str(dest)
    atomic_write_json(dest, payload)


def _elapsed(status: dict[str, Any]) -> Optional[float]:
    start = status.get("started_at") or status.get("created_at")
    end = status.get("finished_at") or time.time()
    return round(end - start, 1) if start else None


def main(argv: Optional[list[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    expected_attempt: Optional[int] = None
    if len(argv) == 1:
        job_dir_arg = argv[0]
    elif len(argv) == 3 and argv[1] == "--attempt":
        job_dir_arg = argv[0]
        try:
            expected_attempt = int(argv[2])
        except ValueError:
            print("usage: python -m ztc_workfusion.runner <job_dir> [--attempt N]", file=sys.stderr)
            return 2
        if expected_attempt < 1:
            print("usage: python -m ztc_workfusion.runner <job_dir> [--attempt N]", file=sys.stderr)
            return 2
    else:
        print("usage: python -m ztc_workfusion.runner <job_dir> [--attempt N]", file=sys.stderr)
        return 2
    files = JobFiles(Path(job_dir_arg))
    lock = FileLock(files.runner_lock)
    if not lock.acquire(timeout=10.0):
        return 3  # another runner owns this job
    log_fh = open(files.runner_log, "a", encoding="utf-8")
    try:
        att_s = f" expected_attempt={expected_attempt}" if expected_attempt is not None else ""
        log_fh.write(f"{utc_timestamp()} runner pid={os.getpid()} version={ztc_workfusion.__version__}{att_s} start\n")
        log_fh.flush()
        run_job(files.dir, expected_attempt=expected_attempt)
        return 0
    except (KeyboardInterrupt, SystemExit) as exc:
        st = read_status(files)
        if st.get("status") == JobStatus.PARKED.value or has_active_park_state(files):
            log_fh.write(f"{utc_timestamp()} runner interrupted while PARKED ({type(exc).__name__}); preserving PARKED for recovery\n")
            return 130
        log_fh.write(traceback.format_exc())
        if not is_terminal_value(st.get("status")):
            cur_att = int(st.get("attempt") or 1)
            c_active = _valid_continue_state(read_json(files.continue_state, default=None), expected_attempt=cur_att)
            _remove_continue_state(files)
            err_msg = redact_emails(f"Runner interrupted: {type(exc).__name__}: {exc}")
            st.setdefault("tool_version", ztc_workfusion.__version__)
            st.update(
                status=JobStatus.FAILED.value, finished_at=_now(), parked=None, slot=None, waiting=None, error=err_msg,
            )
            if c_active:
                st["continues"] = max(0, int(st.get("continues") or 1) - 1)
            fin_att = _finalize_attempts_list(
                st.get("attempts"), cur_att, status=JobStatus.FAILED.value, error=err_msg,
                executed=(False if c_active else None),
            )
            if fin_att:
                st["attempts"] = fin_att
            spec = read_json(files.spec) or {"job_id": st.get("job_id")}
            try:
                write_full_result(files, spec, st, None, None)
            except Exception:
                pass
            write_status(files, st)
            if isinstance(spec, dict) and spec.get("runtime"):
                for qe in _all_queue_entries(spec, st):
                    _unlink_quiet(qe)
                _refresh_workstream_quiet(spec, spec.get("runtime") or {}, files)
        return 1
    except Exception as exc:  # always leave a terminal status behind on unexpected bugs (avoids crash-respawn loops)
        log_fh.write(traceback.format_exc())
        st = read_status(files)
        if not is_terminal_value(st.get("status")):
            cur_att = int(st.get("attempt") or 1)
            c_active = _valid_continue_state(read_json(files.continue_state, default=None), expected_attempt=cur_att)
            _remove_park_state(files)
            _remove_continue_state(files)
            _clear_recover_stamp(files)
            err_msg = redact_emails(f"Runner crashed: {type(exc).__name__}: {exc}")
            st.setdefault("tool_version", ztc_workfusion.__version__)
            st.update(
                status=JobStatus.FAILED.value, finished_at=_now(), parked=None, slot=None, waiting=None, error=err_msg,
            )
            if c_active:
                st["continues"] = max(0, int(st.get("continues") or 1) - 1)
            fin_att = _finalize_attempts_list(
                st.get("attempts"), cur_att, status=JobStatus.FAILED.value, error=err_msg,
                executed=(False if c_active else None),
            )
            if fin_att:
                st["attempts"] = fin_att
            spec = read_json(files.spec) or {"job_id": st.get("job_id")}
            try:
                write_full_result(files, spec, st, None, None)
            except Exception:
                pass
            write_status(files, st)
            if isinstance(spec, dict) and spec.get("runtime"):
                for qe in _all_queue_entries(spec, st):
                    _unlink_quiet(qe)
                if st.get("session_upserted") and spec.get("session_key") and st.get("conversation_id"):
                    try:
                        rt_c = spec["runtime"]
                        SessionStore(Path(rt_c["sessions_file"]), Path(rt_c["locks_dir"]) / "sessions.lock").upsert(
                            spec["session_key"], str(st["conversation_id"]), str(spec.get("model") or ""),
                            str(spec.get("workspace_dir") or ""), str(spec["job_id"]), JobStatus.FAILED.value,
                            expected_conversation_id=st.get("expected_conv") or str(st["conversation_id"]),
                            increment_turn=False, expected_last_job_id=str(spec["job_id"]),
                            engine=str(st.get("engine")) if st.get("engine") else None,
                        )
                    except Exception:
                        pass
                _refresh_workstream_quiet(spec, spec.get("runtime") or {}, files)
        return 1
    finally:
        log_fh.write(f"{utc_timestamp()} runner exit\n")
        log_fh.close()
        lock.release()


if __name__ == "__main__":
    raise SystemExit(main())
