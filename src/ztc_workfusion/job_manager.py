"""Server-side job API: submit (spawn a detached runner), poll/wait, cancel, list, sessions, health.

All job state is on disk (see jobstore.py), so this class is stateless apart from caches; a restarted
MCP server or the CLI sees exactly the same jobs.
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import subprocess
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

import ztc_workfusion
from . import claude_origin
from .agy_runner import build_prompt_document, normalize_fuse_mode, probe_agy_version
from .brief_templates import expand_brief_template
from .colab import (colab_cli_available, colab_status_summary, freeze_policy_on_submit,
                    job_cu_spent, job_has_active_runtimes, policy_to_runtime_dict,
                    reap_job_runtimes)
from .config import (DEFAULT_COLAB_BUDGET_CU, DEFAULT_PRIORITY, FUSE_MIN_TIMEOUT_S, LOCAL_ENV_STATE,
                     MAX_STALL_MINUTES, MIN_STALL_MINUTES, PACKAGE_ROOT, WorkfusionConfig,
                     clamp_stall_minutes, normalize_priority, normalize_priority_safe,
                     read_mcp_timeout, validate_colab_budget_cu)
from .diagnostics import DEFAULT_DIAG_MAX_BYTES, bound_diagnostics
from .digest import (ALL_SCOPE_KEY, DEFAULT_DIGEST_MAX_BYTES, build_active_item,
                     build_finished_item, build_parked_item, is_job_seen, mark_digest_seen,
                     read_digest_seen, read_digest_watermarks, render_digest)
from .fsutil import FileLock, atomic_write_json, read_json
from .gpu_status import gpu_status_summary, poll_once_if_stale
from .guardrails import load_rules
from .scope import find_scope_overlaps, normalize_write_scope, parse_scope_entry
from .jobstore import (RUNNER_START_GRACE_S, SUPERVISOR_ACTIONS, JobFiles, JobStore,
                       agy_version_warning, append_supervisor_decision, is_failed_terminal_job,
                       job_effectively_parked, new_job_id, pending_predecessor, read_flag_verdicts,
                       read_resolution, read_status, record_flag_verdict, report_outcome_for,
                       runner_alive, session_queue_entry, utc_timestamp, write_resolution,
                       write_status)
from .models import JobStatus, is_terminal_value
from .notes_inbox import (accept_inbox_notes, count_inbox_notes, inbox_path, list_inbox_notes,
                          reject_inbox_notes)
from .park import (MAX_RECOVER_ATTEMPTS, RECOVER_THROTTLE_S, compact_parked_row,
                   count_park_progress, normalize_park_policy, summarize_wait_for)
from .process_utils import kill_if_same, kill_process_tree, truncate_json_payload, utf8_size
from .runner import _build_status_parked, _remove_park_state, _valid_park_state_snapshot, write_full_result
from .server_registry import (OUTDATED_SERVER_HINT, is_version_older,
                              list_servers as list_server_heartbeats)
from .session_store import SessionStore
from .verify import (FLAG_SEVERITIES, KNOWN_FLAG_CODES, extract_flag_details, load_evidence,
                     number_evidence, verify_report)
from .workstreams import (DEFAULT_WORKSTREAMS_MAX_BYTES, DEFAULT_WORKSTREAMS_SINCE_DAYS,
                          filter_workstreams_by_age, format_workstreams_overview,
                          load_all_workstreams, read_workstream_detail, rebuild_all_workstreams,
                          update_workstream)

_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def _detect_claude_session_record() -> Optional[dict[str, Any]]:
    """Best-effort snapshot of the calling Claude Code session for job records. Never raises."""
    try:
        info = claude_origin.find_claude_session()
        if not isinstance(info, dict):
            return None
        sid = info.get("session_id")
        if not isinstance(sid, str) or not sid.strip():
            return None
        sid = sid.strip()
        try:
            title = claude_origin.session_title(sid)
        except Exception:  # noqa: BLE001
            title = None
        return {
            "session_id": sid,
            "title": title,
            "pid": info.get("pid"),
            "detected_at": utc_timestamp(),
        }
    except Exception:  # noqa: BLE001
        return None


def _probe_claude_session_health() -> Optional[dict[str, Any]]:
    """Best-effort session probe for health_check: `find_claude_session()` fields plus `title`."""
    try:
        info = claude_origin.find_claude_session()
        if not isinstance(info, dict):
            return None
        sid = info.get("session_id")
        if not isinstance(sid, str) or not sid.strip():
            return None
        out = dict(info)
        try:
            out["title"] = claude_origin.session_title(sid.strip())
        except Exception:  # noqa: BLE001
            out["title"] = None
        return out
    except Exception:  # noqa: BLE001
        return None


def _valid_claude_session(value: Any) -> Optional[dict[str, Any]]:
    if isinstance(value, dict):
        sid = value.get("session_id")
        if isinstance(sid, str) and sid.strip():
            return value
    return None


def _clean_version(value: Any) -> Optional[str]:
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


class JobManager:
    def __init__(self, config: WorkfusionConfig) -> None:
        self.config = config
        self.store = JobStore(config.jobs_index_dir)
        self.sessions = SessionStore(config.sessions_file, config.locks_dir / "sessions.lock")
        self._children: list[subprocess.Popen] = []
        self._fuse_cache: tuple[float, Optional[bool]] = (0.0, None)

    # ------------------------------------------------------------------ helpers
    def _resolve_workspace(self, workspace_dir: Optional[str]) -> Path:
        raw = (workspace_dir or "").strip() or (self.config.default_workspace or "")
        if not raw:
            raise ValueError("workspace_dir is required (no ZTC_WF_DEFAULT_WORKSPACE configured).")
        ws = Path(raw).expanduser().resolve()
        if not ws.is_dir():
            raise ValueError(f"workspace_dir does not exist or is not a directory: '{ws}'")
        return ws

    def _files(self, job_id: str) -> Optional[JobFiles]:
        job_dir = self.store.job_dir(job_id)
        return JobFiles(job_dir) if job_dir and job_dir.is_dir() else None

    def _claude_session_for(self, job_id: str, st: dict[str, Any]) -> Optional[dict[str, Any]]:
        cs = _valid_claude_session(st.get("claude_session"))
        if cs is not None:
            return cs
        idx = self.store.read_entry(job_id)
        return _valid_claude_session(idx.get("claude_session")) if idx is not None else None

    def _write_scope_for(self, job_id: str, st: dict[str, Any]) -> Optional[list[str]]:
        ws_val = st.get("write_scope")
        if isinstance(ws_val, list):
            return list(ws_val)
        idx = self.store.read_entry(job_id)
        if idx is not None and isinstance(idx.get("write_scope"), list):
            return list(idx["write_scope"])
        return None

    def _server_version_for(
        self,
        files: JobFiles,
        st: dict[str, Any],
        full: Optional[dict[str, Any]] = None,
    ) -> Optional[str]:
        for src in (full, st):
            if isinstance(src, dict):
                v = _clean_version(src.get("server_version"))
                if v is not None:
                    return v
        sp = read_json(files.spec, default=None)
        if isinstance(sp, dict):
            return _clean_version(sp.get("server_version"))
        return None

    def _find_active_scope_conflicts(
        self, new_scope: list[str], workspace_dir: Path
    ) -> list[tuple[str, str, str, list[tuple[str, str]]]]:
        """Scan all indexed jobs (across all workspaces) for active QUEUED/RUNNING/PARKED scope overlaps."""
        new_entries = [
            parse_scope_entry(
                s,
                workspace_dir=workspace_dir,
                allowed_hosts=self.config.allowed_ssh_hosts,
                validate_host=False,
            )
            for s in new_scope
        ]
        conflicts: list[tuple[str, str, str, list[tuple[str, str]]]] = []
        for jid in self.store.all_ids():
            idx = self.store.read_entry(jid)
            if idx is None or not idx.get("job_dir"):
                continue
            other_raw = idx.get("write_scope")
            if not isinstance(other_raw, list) or not other_raw:
                continue
            other_dir = Path(idx["job_dir"])
            if not other_dir.is_dir():
                continue
            other_files = JobFiles(other_dir)
            st = read_status(other_files)
            status_val = st.get("status")
            if is_terminal_value(status_val):
                continue
            if not runner_alive(other_files):
                self.snapshot(jid)  # convert dead orphan runner to terminal (preserves recoverable PARKED)
                st = read_status(other_files)
                status_val = st.get("status")
                if is_terminal_value(status_val):
                    continue
            if job_effectively_parked(other_files, st):
                status_val = JobStatus.PARKED.value
            if status_val not in (JobStatus.QUEUED.value, JobStatus.RUNNING.value, JobStatus.PARKED.value):
                continue
            other_entries = []
            for item in other_raw:
                if not isinstance(item, str) or not item.strip():
                    continue
                try:
                    other_entries.append(
                        parse_scope_entry(
                            item,
                            allowed_hosts=self.config.allowed_ssh_hosts,
                            validate_host=False,
                        )
                    )
                except ValueError:
                    continue
            if not other_entries:
                continue
            pairs = find_scope_overlaps(new_entries, other_entries)
            if pairs:
                title = str(st.get("title") or idx.get("title") or "")[:80]
                conflicts.append((jid, str(status_val), title, pairs))
        return conflicts

    def _find_parked_jobs_for_session(self, session_key: str) -> list[tuple[str, str]]:
        """Return `[(job_id, title)]` for any non-terminal PARKED job with matching `session_key`."""
        hits: list[tuple[str, str]] = []
        for jid in self.store.all_ids():
            files = self._files(jid)
            if files is None:
                continue
            st = read_status(files)
            if is_terminal_value(st.get("status")):
                continue
            skey = st.get("session_key")
            if skey is None and "session_key" not in st:
                sp = read_json(files.spec, default=None)
                skey = sp.get("session_key") if isinstance(sp, dict) else None
            if skey != session_key:
                continue
            if job_effectively_parked(files, st):
                if not runner_alive(files) and files.cancel.exists():
                    self.snapshot(jid)
                    if is_terminal_value(read_status(files).get("status")):
                        continue
                hits.append((jid, str(st.get("title") or "")[:80]))
        return hits

    def _cleanup_job_runtime_files(self, files: JobFiles, spec: Optional[dict[str, Any]] = None) -> None:
        _remove_park_state(files)
        try:
            files.recover_stamp.unlink()
        except OSError:
            pass
        sp = spec if isinstance(spec, dict) else read_json(files.spec, default=None)
        if isinstance(sp, dict) and sp.get("session_key") and sp.get("created_ns") is not None and sp.get("job_id"):
            rt = sp.get("runtime") if isinstance(sp.get("runtime"), dict) else {}
            locks_dir = Path(rt["locks_dir"]) if rt.get("locks_dir") else self.config.locks_dir
            try:
                qentry = session_queue_entry(locks_dir, str(sp["session_key"]), int(sp["created_ns"]), str(sp["job_id"]))
                qentry.unlink()
            except (OSError, TypeError, ValueError):
                pass

    def _update_session_on_external_terminal(
        self,
        files: JobFiles,
        job_id: str,
        new_status: str,
        spec: Optional[dict[str, Any]] = None,
        st: Optional[dict[str, Any]] = None,
    ) -> None:
        """If a parked job already registered itself in sessions.json, update last_status guarded by last_job_id.

        Falls back to `status.json` (`session_upserted` / `conversation_id`) when `park_state.json` was
        already removed (e.g. crash during a resumed turn after parking).
        """
        pstate = read_json(files.park_state, default=None)
        st_data = st if isinstance(st, dict) else read_status(files)
        upserted = (isinstance(pstate, dict) and bool(pstate.get("session_upserted"))) or bool(
            st_data.get("session_upserted")
        )
        if not upserted:
            return
        sp = spec if isinstance(spec, dict) else read_json(files.spec, default=None)
        if not isinstance(sp, dict) or not sp.get("session_key"):
            return
        conv = (
            pstate.get("conversation_id") if isinstance(pstate, dict) and pstate.get("conversation_id")
            else st_data.get("conversation_id")
        )
        if not isinstance(conv, str) or not conv.strip():
            return
        exp_conv = (
            pstate.get("expected_conv") if isinstance(pstate, dict) and pstate.get("expected_conv")
            else st_data.get("expected_conv")
        ) or conv.strip()
        try:
            self.sessions.upsert(
                str(sp["session_key"]),
                conv.strip(),
                str(sp.get("model") or ""),
                str(sp.get("workspace_dir") or ""),
                job_id,
                new_status,
                expected_conversation_id=exp_conv,
                increment_turn=False,
                expected_last_job_id=job_id,
            )
        except (OSError, TimeoutError):
            pass

    def _commit_terminal_locked(
        self,
        files: JobFiles,
        job_id: str,
        build_update: Callable[[dict[str, Any]], Optional[dict[str, Any]]],
    ) -> bool:
        """Out-of-runner terminal status commit guarded by a non-blocking try-lock on `runner.lock`
        and sticky terminal semantics (never overwrites an already terminal job or races a live runner)."""
        rlock = FileLock(files.runner_lock)
        if not rlock.try_acquire():
            return False
        try:
            st = read_status(files)
            if not st or is_terminal_value(st.get("status")):
                return False
            updated = build_update(dict(st))
            if updated is None:
                return False
            updated["parked"] = None
            spec = read_json(files.spec, default=None)
            new_status = str(updated.get("status") or JobStatus.FAILED.value)
            self._update_session_on_external_terminal(
                files, job_id, new_status, spec if isinstance(spec, dict) else None, st=st,
            )
            self._commit_terminal(files, job_id, updated)
            self._cleanup_job_runtime_files(files, spec if isinstance(spec, dict) else None)
            return True
        finally:
            rlock.release()

    def _parked_dict_for(self, files: JobFiles, st: dict[str, Any]) -> Optional[dict[str, Any]]:
        raw = st.get("parked")
        if isinstance(raw, dict):
            return dict(raw)
        pstate = read_json(files.park_state, default=None)
        if _valid_park_state_snapshot(pstate):
            assert isinstance(pstate, dict)
            return _build_status_parked(pstate)
        return None

    def _bound_parked_for_payload(self, parked: dict[str, Any], budget: int) -> dict[str, Any]:
        """Shrink `parked.states` / `wait_for` first when many conditions would overflow `max_return_bytes`."""
        copy = dict(parked)
        if utf8_size(copy) <= budget:
            return copy
        done, total = count_park_progress(copy)
        states = copy.get("states") if isinstance(copy.get("states"), dict) else {}
        for cap in (12, 6, 3, 0):
            cand = dict(copy)
            if cap == 0:
                cand["states"] = {}
                cand["states_omitted"] = len(states)
            elif len(states) > cap:
                # Prioritize unmet conditions so the coordinator sees what is still blocking.
                items = sorted(
                    states.items(),
                    key=lambda kv: (1 if isinstance(kv[1], dict) and kv[1].get("done") else 0, kv[0]),
                )
                cand["states"] = dict(items[:cap])
                cand["states_omitted"] = len(states) - cap
            if utf8_size(cand) <= budget:
                return cand
        compact: dict[str, Any] = {
            "since": copy.get("since"),
            "until": copy.get("until"),
            "poll_seconds": copy.get("poll_seconds"),
            "last_check": copy.get("last_check"),
            "park_count": copy.get("park_count"),
            "done": done,
            "total": total,
            "waiting_for": summarize_wait_for(copy.get("wait_for"), states, max_items=4, max_chars=180),
        }
        if copy.get("wake_reason"):
            compact["wake_reason"] = copy["wake_reason"]
        if copy.get("host_errors"):
            compact["host_errors"] = {str(k): str(v)[:100] for k, v in list(copy["host_errors"].items())[:4]}
        return compact

    def _cli_prefix(self) -> str:
        py = Path(self.config.python_exe).as_posix()
        src = (PACKAGE_ROOT / "src").as_posix()
        return f'PYTHONPATH="{src}" "{py}" -m ztc_workfusion.cli'

    def wait_command(self, job_id: str, seen_alert: int = 0, return_on_park: bool = False) -> str:
        cmd = (f'{self._cli_prefix()} wait {job_id} '
               f'--state-dir "{self.config.state_dir.as_posix()}"')
        if seen_alert > 0:
            cmd += f" --seen-alert {int(seen_alert)}"
        if return_on_park:
            cmd += " --return-on-park"
        return cmd

    def park_hold_until(self, job_id: str) -> Optional[float]:
        """Return the park deadline epoch `until` directly from disk when `job_id` is actively polling
        while PARKED (alive runner, no `wake_reason` latched). Immune to payload truncation in `wait`."""
        files = self._files(job_id)
        if files is None:
            return None
        st = read_status(files)
        if not st or is_terminal_value(st.get("status")):
            return None
        if st.get("status") != JobStatus.PARKED.value or not runner_alive(files):
            return None
        parked = self._parked_dict_for(files, st)
        if not isinstance(parked, dict) or parked.get("wake_reason"):
            return None
        raw_until = parked.get("until")
        if isinstance(raw_until, (int, float)) and not isinstance(raw_until, bool) and math.isfinite(float(raw_until)):
            return float(raw_until)
        return None

    def parked_event_payload(self, job_id: str) -> Optional[dict[str, Any]]:
        """Compact summary payload printed by `ztc-wf wait --return-on-park` (exit code 5)."""
        files = self._files(job_id)
        if files is None:
            return None
        st = read_status(files)
        if not st or not job_effectively_parked(files, st):
            return None
        parked = self._parked_dict_for(files, st) or {}
        alive = runner_alive(files)
        until = parked.get("until")
        remaining_s: Optional[float] = None
        if isinstance(until, (int, float)) and not isinstance(until, bool) and math.isfinite(float(until)):
            remaining_s = round(max(0.0, float(until) - time.time()), 1)
        prefix = self._cli_prefix()
        sd = self.config.state_dir.as_posix()
        done, total = count_park_progress(parked)
        payload: dict[str, Any] = {
            "job_id": job_id,
            "title": st.get("title"),
            "event": "parked",
            "status": JobStatus.PARKED.value,
            "park_count": int(parked.get("park_count") or st.get("park_count") or 1),
            "park_resumes": int(st.get("park_resumes") or 0),
            "done": done,
            "total": total,
            "park_summary": summarize_wait_for(parked.get("wait_for"), parked.get("states")),
            "remaining_seconds": remaining_s,
            "parked": {},
            "unpark_command": (
                f"{prefix} supervise {job_id} --action unpark --note '<reason>' --state-dir \"{sd}\""
            ),
            "cancel_command": f"{prefix} cancel {job_id} --reason '<reason>' --state-dir \"{sd}\"",
            "then_wait": self.wait_command(job_id),
        }
        if not alive:
            payload["runner_alive"] = False
            payload["recovery_needed"] = True
            payload["recover_command"] = f'{prefix} recover --state-dir "{sd}"'
        budget = self.config.max_return_bytes
        park_budget = max(256, budget - utf8_size(payload) - 32)
        payload["parked"] = self._bound_parked_for_payload(parked, park_budget)
        if utf8_size(payload) > budget:
            return truncate_json_payload(
                payload, budget,
                protected=("job_id", "event", "status", "park_count", "then_wait", "unpark_command", "cancel_command"),
            )
        return payload

    def supervise_commands(self, job_id: str, alert_id: Optional[int] = None) -> list[str]:
        prefix = self._cli_prefix()
        sd = self.config.state_dir.as_posix()
        a_flag = f" --alert {int(alert_id)}" if alert_id is not None and alert_id > 0 else ""
        return [
            f"{prefix} supervise {job_id} --action wait{a_flag} --minutes 30 --note '<reason>' --state-dir \"{sd}\"",
            f"{prefix} supervise {job_id} --action set_stall --minutes 60 --note '<reason>' --state-dir \"{sd}\"",
            f"{prefix} supervise {job_id} --action nudge{a_flag} --message '<hint>' --note '<reason>' --state-dir \"{sd}\"",
            f"{prefix} supervise {job_id} --action cancel --note '<reason>' --state-dir \"{sd}\"",
        ]

    def open_alert_payload(self, job_id: str, seen_alert: int = 0) -> Optional[dict[str, Any]]:
        """Compact alert payload if `job_id` is active and has an OPEN stall_alert with id > seen_alert."""
        files = self._files(job_id)
        if files is None:
            return None
        st = read_status(files)
        if not st or is_terminal_value(st.get("status")) or job_effectively_parked(files, st):
            return None
        alert = st.get("stall_alert")
        if not isinstance(alert, dict) or alert.get("state") != "open":
            return None
        raw_id = alert.get("id")
        if isinstance(raw_id, bool):
            return None
        try:
            aid = int(raw_id)
        except (TypeError, ValueError):
            return None
        if aid <= int(seen_alert):
            return None
        decide_with = self.supervise_commands(job_id, alert_id=aid)
        then_wait = self.wait_command(job_id, seen_alert=aid)
        raw_diag = alert.get("diagnostics") if isinstance(alert.get("diagnostics"), dict) else {}
        payload: dict[str, Any] = {
            "job_id": job_id,
            "title": st.get("title"),
            "event": "stall_alert",
            "alert": {
                "id": aid,
                "state": "open",
                "raised_at": alert.get("raised_at"),
                "last_progress_at": alert.get("last_progress_at"),
                "idle_seconds": alert.get("idle_seconds"),
                "activity": alert.get("activity"),
                "diagnostics": {},
            },
            "decide_with": decide_with,
            "then_wait": then_wait,
        }
        raw_sm = st.get("stall_minutes")
        if isinstance(raw_sm, (int, float)) and not isinstance(raw_sm, bool) and math.isfinite(float(raw_sm)):
            payload["alert"]["stall_minutes"] = float(raw_sm)
        budget = self.config.max_return_bytes
        diag_budget = budget - utf8_size(payload) - 32
        if diag_budget >= 64 and raw_diag:
            payload["alert"]["diagnostics"] = bound_diagnostics(
                raw_diag, max_bytes=min(DEFAULT_DIAG_MAX_BYTES, diag_budget)
            )
        if utf8_size(payload) > budget:
            payload["alert"]["diagnostics"] = {}
        # Trim free-text title/activity before falling back so decide_with/then_wait are never sliced mid-quote.
        for t_cap, a_cap in ((120, 160), (60, 80)):
            if utf8_size(payload) <= budget:
                return payload
            if isinstance(payload.get("title"), str):
                raw_t = payload["title"].encode("utf-8", errors="replace")
                if len(raw_t) > t_cap:
                    payload["title"] = raw_t[:t_cap].decode("utf-8", errors="ignore") + "…"
            act_s = payload["alert"].get("activity")
            if isinstance(act_s, str):
                raw_a = act_s.encode("utf-8", errors="replace")
                if len(raw_a) > a_cap:
                    payload["alert"]["activity"] = raw_a[:a_cap].decode("utf-8", errors="ignore") + "…"
        if utf8_size(payload) > budget:
            return truncate_json_payload(
                payload, budget, protected=("job_id", "event", "alert", "decide_with", "then_wait"),
            )
        return payload

    def _runtime(self) -> dict[str, Any]:
        c = self.config
        return {
            "agy_argv": c.agy_argv(),
            "allowed_models": list(c.allowed_models),
            "schema_path": str(c.schema_path) if c.schema_path else None,
            "settings_path": str(c.agy_settings_path) if c.agy_settings_path else None,
            "sessions_file": str(c.sessions_file),
            "locks_dir": str(c.locks_dir),
            "state_dir": str(c.state_dir),
            "jobs_index_dir": str(c.jobs_index_dir),
            "known_good_file": str(c.known_good_file),
            "agy_mcp_config": str(c.agy_mcp_config),
            "stall_seconds": c.stall_seconds,
            "unattended_seconds": c.unattended_seconds,
            "max_tool_calls": c.max_tool_calls,
            "max_consecutive_failures": c.max_consecutive_failures,
            "max_concurrent_jobs": c.max_concurrent_jobs,
            # Additive extra slots for priority='high' on top of max_concurrent_jobs (v1.0.1+).
            # Back-compat: all specs written prior to v1.0.1 had reserved_slots absent or 0,
            # which has identical meaning (no extra slots) under both semantics.
            "reserved_slots": c.reserved_slots,
            "disable_slash_commands": c.disable_slash_commands,
            "skip_permissions": c.skip_permissions,
            "gq_root": c.gq_root,
            "verify_remote": c.verify_remote,
            "rules_file": str(c.rules_file) if c.rules_file else None,
            "fuse_mcp_name": c.fuse_mcp_name,
        }

    def _spawn_runner(self, job_dir: Path) -> bool:
        """Start the detached runner; returns False if it could not break away from the host's job object
        (then it dies together with this MCP server process)."""
        env = dict(os.environ)
        env["PYTHONUTF8"] = "1"
        src = str(PACKAGE_ROOT / "src")
        env["PYTHONPATH"] = src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        cmd = [self.config.python_exe, "-m", "ztc_workfusion.runner", str(job_dir)]
        detached = True
        with open(job_dir / "runner_stderr.log", "ab") as err_fh:
            kwargs: dict[str, Any] = {"stdin": subprocess.DEVNULL, "stdout": subprocess.DEVNULL,
                                      "stderr": err_fh, "cwd": str(PACKAGE_ROOT), "env": env, "close_fds": True}
            if os.name == "nt":
                base = subprocess.CREATE_NEW_PROCESS_GROUP | _NO_WINDOW
                # Break away from the MCP host's job object so the runner outlives a server restart.
                try:
                    proc = subprocess.Popen(
                        cmd, creationflags=base | getattr(subprocess, "CREATE_BREAKAWAY_FROM_JOB", 0), **kwargs)
                except OSError:
                    proc = subprocess.Popen(cmd, creationflags=base, **kwargs)
                    detached = False
            else:  # pragma: no cover
                proc = subprocess.Popen(cmd, start_new_session=True, **kwargs)
        self._children = [p for p in self._children if p.poll() is None] + [proc]
        return detached

    # ------------------------------------------------------------------ submit
    async def submit_task(
        self,
        task_title: str,
        task_spec: str,
        workspace_dir: Optional[str] = None,
        model: Optional[str] = None,
        session_key: Optional[str] = None,
        read_only: bool = False,
        ssh_hosts: Optional[list[str]] = None,
        fuse_review: str = "auto",
        fuse_review_focus: Optional[str] = None,
        write_scope: Optional[list[str]] = None,
        allow_scope_overlap: bool = False,
        stall_minutes: Optional[float] = None,
        park_policy: str = "auto",
        replace_parked: bool = False,
        brief_template: Optional[str] = None,
        priority: str = DEFAULT_PRIORITY,
        park_resume_model: Optional[str] = None,
        colab: bool = False,
        colab_budget_cu: float = DEFAULT_COLAB_BUDGET_CU,
    ) -> dict[str, Any]:
        if not (task_title or "").strip() or not (task_spec or "").strip():
            raise ValueError("task_title and task_spec must be non-empty.")
        chosen_model = self.config.validate_model(model)
        chosen_park_resume_model: Optional[str] = None
        if park_resume_model is not None:
            if isinstance(park_resume_model, bool) or not isinstance(park_resume_model, str) or not park_resume_model.strip():
                raise ValueError(
                    f"Unsupported park_resume_model {park_resume_model!r}. ztc-workfusion strictly allows only: "
                    f"{', '.join(self.config.allowed_models)}."
                )
            chosen_park_resume_model = self.config.validate_model(park_resume_model)
        chosen_priority = normalize_priority(priority, default=DEFAULT_PRIORITY)
        if not isinstance(colab, bool):
            raise ValueError(f"colab must be a boolean, got {colab!r}.")
        colab_enabled = colab
        chosen_colab_budget = (
            validate_colab_budget_cu(colab_budget_cu, default=DEFAULT_COLAB_BUDGET_CU)
            if colab_enabled else None
        )
        fuse_mode = normalize_fuse_mode(fuse_review)
        policy = normalize_park_policy(park_policy, default="auto")
        hosts = self.config.validate_ssh_hosts(ssh_hosts)
        ws = self._resolve_workspace(workspace_dir)
        resolved_tmpl = (
            expand_brief_template(
                brief_template,
                task_spec,
                workspace_dir=ws,
                builtin_dir=self.config.briefs_dir,
            )
            if brief_template is not None else None
        )
        tmpl_name = resolved_tmpl.name if resolved_tmpl is not None else None
        key = session_key.strip() if session_key and session_key.strip() else None
        stall_clamp_warn: Optional[str] = None
        if stall_minutes is not None:
            job_stall_minutes = clamp_stall_minutes(stall_minutes)
            raw_sm = float(stall_minutes)
            if raw_sm < float(MIN_STALL_MINUTES) or raw_sm > float(MAX_STALL_MINUTES):
                stall_clamp_warn = (
                    f"stall_minutes={raw_sm:g} clamped to {job_stall_minutes:g} "
                    f"(allowed range: {MIN_STALL_MINUTES}-{MAX_STALL_MINUTES} min)."
                )
            job_stall_seconds = round(job_stall_minutes * 60.0, 3)
        else:
            job_stall_seconds = float(self.config.stall_seconds)
            raw_m = job_stall_seconds / 60.0
            job_stall_minutes = round(raw_m, 2) if raw_m >= 1.0 else round(raw_m, 4)
        norm_scope = normalize_write_scope(
            write_scope,
            read_only=bool(read_only),
            workspace_dir=ws,
            allowed_hosts=self.config.allowed_ssh_hosts,
            job_hosts=hosts,
        )
        for label, path in (("report schema", self.config.schema_path), ("agy settings", self.config.agy_settings_path)):
            if not path.is_file():
                raise ValueError(f"{label} file missing: {path}")
        problem = self._settings_problem()
        if problem:
            raise ValueError(f"agy settings file {self.config.agy_settings_path}: {problem}")

        rules_res = load_rules(self.config.rules_file, ws)
        claude_session = await asyncio.to_thread(_detect_claude_session_record)

        replaced_parked_ids: list[str] = []

        def _format_parked_err(parked_hits: list[tuple[str, str]]) -> str:
            desc = ", ".join(f'{pid} ("{ptitle}")' if ptitle else pid for pid, ptitle in parked_hits[:4])
            if len(parked_hits) > 4:
                desc += f" (+{len(parked_hits) - 4} more)"
            return (
                f"session_key '{key}' currently has PARKED job(s): {desc}. "
                "Wait for auto-resume, call wf_supervise_task(action='unpark'), cancel the parked job, "
                "or resubmit with replace_parked=True to cancel the park first."
            )

        def _reserve_and_register() -> tuple[Optional[list[tuple[str, str]]], Optional[tuple[str, JobFiles, dict[str, Any], Optional[Path]]]]:
            with FileLock(self.config.locks_dir / "submit_scope.lock"):
                parked_hits = self._find_parked_jobs_for_session(key) if key else []
                if parked_hits and not replace_parked:
                    raise ValueError(_format_parked_err(parked_hits))
                parked_hit_ids = {pid for pid, _ in parked_hits}
                if norm_scope and not allow_scope_overlap:
                    conflicts = [
                        c for c in self._find_active_scope_conflicts(norm_scope, ws)
                        if c[0] not in parked_hit_ids
                    ]
                    if conflicts:
                        parts: list[str] = []
                        for cjid, cst, ctitle, cpairs in conflicts[:5]:
                            pstr = ", ".join(f"{a} <-> {b}" for a, b in cpairs[:4])
                            if len(cpairs) > 4:
                                pstr += f" (+{len(cpairs) - 4} more)"
                            parts.append(f'{cjid} ({cst}, "{ctitle}"): [{pstr}]')
                        extra_c = f" (+{len(conflicts) - 5} more job(s))" if len(conflicts) > 5 else ""
                        raise ValueError(
                            f"write_scope overlaps with active job(s): {'; '.join(parts)}{extra_c}. "
                            "Wait for them to finish, narrow write_scope, or pass allow_scope_overlap=True."
                        )
                if parked_hits:
                    return parked_hits, None
                jid = new_job_id()
                jfiles = JobFiles(ws / ".workfusion" / "jobs" / jid)
                jfiles.dir.mkdir(parents=True, exist_ok=False)
                (jfiles.dir / "artifacts").mkdir()
                prompt_kwargs: dict[str, Any] = dict(
                    job_id=jid, task_title=task_title, task_spec=task_spec, model=chosen_model,
                    job_dir=jfiles.dir, ssh_hosts=hosts, read_only=read_only,
                    fuse_review=fuse_mode, fuse_review_focus=fuse_review_focus,
                    fuse_mcp_name=self.config.fuse_mcp_name, max_fuse_review_calls=self.config.max_fuse_review_calls,
                    active_guardrails=rules_res.active_names,
                    write_scope=norm_scope,
                    park_policy=policy,
                    gq_enabled=bool(self.config.gq_root),
                    brief_template=tmpl_name,
                    brief_template_override=bool(resolved_tmpl and resolved_tmpl.is_override),
                    task_body_override=resolved_tmpl.expanded if resolved_tmpl is not None else None,
                )
                if colab_enabled:
                    prompt_kwargs.update(
                        colab=True,
                        colab_budget_cu=chosen_colab_budget,
                        colab_daily_cu=self.config.colab_daily_cu,
                        colab_max_runtimes=self.config.colab_max_runtimes,
                        colab_allowed=self.config.colab_allowed,
                        colab_idle_min=self.config.colab_idle_min,
                        colab_cli_prefix=self._cli_prefix(),
                        state_dir=self.config.state_dir,
                    )
                jfiles.prompt.write_text(
                    build_prompt_document(**prompt_kwargs),
                    encoding="utf-8", newline="\n",
                )
                created_ns = time.time_ns()
                now = round(created_ns / 1e9, 2)
                rt_dict = self._runtime()
                rt_dict["stall_seconds"] = job_stall_seconds
                if colab_enabled:
                    rt_dict["colab"] = policy_to_runtime_dict(self.config)
                jspec: dict[str, Any] = {
                    "job_id": jid, "task_title": task_title.strip(), "model": chosen_model,
                    "priority": chosen_priority,
                    "server_version": ztc_workfusion.__version__,
                    "workspace_dir": str(ws), "session_key": key, "read_only": bool(read_only),
                    "ssh_hosts": list(hosts), "fuse_review": fuse_mode,
                    "fuse_review_focus": fuse_review_focus, "created_at": now,
                    "created_ns": created_ns, "claude_session": claude_session,
                    "write_scope": norm_scope, "stall_minutes": job_stall_minutes,
                    "park_policy": policy,
                    "park_resume_model": chosen_park_resume_model,
                    "brief_template": tmpl_name,
                    "runtime": rt_dict,
                }
                if colab_enabled:
                    jspec["colab"] = True
                    jspec["colab_budget_cu"] = chosen_colab_budget
                atomic_write_json(jfiles.spec, jspec)
                st_init: dict[str, Any] = {
                    "job_id": jid, "status": JobStatus.QUEUED.value, "title": jspec["task_title"],
                    "model": chosen_model, "priority": chosen_priority,
                    "session_key": key, "read_only": bool(read_only),
                    "created_at": now, "resumes": 0, "claude_session": claude_session,
                    "stall_minutes": job_stall_minutes,
                    "park_policy": policy,
                    "job_dir": str(jfiles.dir),
                }
                if colab_enabled:
                    st_init["colab"] = True
                    st_init["colab_budget_cu"] = chosen_colab_budget
                    st_init["colab_cu_spent"] = 0.0
                if tmpl_name is not None:
                    st_init["brief_template"] = tmpl_name
                if chosen_park_resume_model is not None:
                    st_init["park_resume_model"] = chosen_park_resume_model
                if norm_scope is not None:
                    st_init["write_scope"] = list(norm_scope)
                write_status(jfiles, st_init)
                if colab_enabled and chosen_colab_budget is not None:
                    freeze_policy_on_submit(self.config, jid, chosen_colab_budget)
                self.store.register(
                    jid, jfiles.dir, jspec["task_title"],
                    claude_session=claude_session, write_scope=norm_scope, session_key=key,
                )
                qentry = session_queue_entry(self.config.locks_dir, key, created_ns, jid) if key else None
                if qentry is not None:  # FIFO position among this session's turns
                    atomic_write_json(qentry, {"job_id": jid, "job_dir": str(jfiles.dir)})
                return None, (jid, jfiles, jspec, qentry)

        # Cancel parked job(s) outside `submit_scope.lock` when replace_parked=True, then re-verify under lock.
        reserved: Optional[tuple[str, JobFiles, dict[str, Any], Optional[Path]]] = None
        for _attempt in range(3):
            to_cancel, reserved = await asyncio.to_thread(_reserve_and_register)
            if reserved is not None:
                break
            assert to_cancel is not None
            for pjid, _ in to_cancel:
                await self.cancel_task(pjid, reason=f"replaced_by_new_turn_on_session:{key}")
                if pjid not in replaced_parked_ids:
                    replaced_parked_ids.append(pjid)
        if reserved is None:
            remaining = await asyncio.to_thread(self._find_parked_jobs_for_session, key or "")
            raise ValueError(
                f"Could not replace parked job(s) for session_key '{key}': "
                f"{_format_parked_err(remaining) if remaining else 'concurrent park persisted'}."
            )
        job_id, files, spec, entry = reserved
        detached = self._spawn_runner(files.dir)

        warnings: list[str] = []
        if stall_clamp_warn:
            warnings.append(stall_clamp_warn)
        if not read_only and norm_scope is None:
            warnings.append(
                "No write_scope declared for this write job; concurrent overlap checks and scope verification are skipped."
            )
        if rules_res.error:
            warnings.append(f"Research guardrails file invalid ({rules_res.path}): {rules_res.error}")
        if not detached:
            warnings.append("Runner could not break away from the MCP host's job object: this job dies if the "
                            "MCP server restarts.")
        if fuse_mode != "off":
            registered = await self._fuse_registered()
            if registered is False:
                warnings.append(f"'{self.config.fuse_mcp_name}' is not registered in agy (`agy mcp list`); "
                                "the agent cannot get an independent review in this job.")
            elif registered:
                limit = self._fuse_timeout()
                if limit is not None and limit < FUSE_MIN_TIMEOUT_S:
                    warnings.append(
                        f"agy cuts '{self.config.fuse_mcp_name}' calls off after {limit} s "
                        f"(timeoutSeconds in {self.config.agy_mcp_config}); an Opus xhigh review takes 5-6 min. "
                        "Run setup/register_ztc_fuse_to_agy.ps1 (sets 960).")
        if self.config.known_good_file.exists():
            ver_ok, cur_ver, _ = await asyncio.to_thread(probe_agy_version, self.config.agy_argv(), 15.0)
            if ver_ok:
                ver_warn = agy_version_warning(self.config.known_good_file, cur_ver)
                if ver_warn:
                    warnings.append(ver_warn)
        res: dict[str, Any] = {
            "job_id": job_id,
            "status": JobStatus.QUEUED.value,
            "model": chosen_model,
            "priority": chosen_priority,
            "server_version": spec.get("server_version"),
            "read_only": bool(read_only),
            "ssh_hosts": list(hosts),
            "session_key": key,
            "stall_minutes": job_stall_minutes,
            "park_policy": policy,
            "resumes_previous_turn": bool(key) and (self.sessions.get_conversation_id(key) is not None
                                                    or pending_predecessor(entry) is not None),
            "job_dir": str(files.dir),
            "wait_command": self.wait_command(job_id),
            "next_step": ("Run wait_command with Bash run_in_background=true; you are notified with the "
                          "compact result when the job ends. Do not poll in a loop."),
        }
        if replaced_parked_ids:
            res["replaced_parked_jobs"] = replaced_parked_ids
        if tmpl_name is not None:
            res["brief_template"] = tmpl_name
        if chosen_park_resume_model is not None:
            res["park_resume_model"] = chosen_park_resume_model
        if norm_scope is not None:
            res["write_scope"] = list(norm_scope)
        if claude_session is not None:
            res["claude_session"] = claude_session
        if colab_enabled:
            res["colab"] = True
            res["colab_budget_cu"] = chosen_colab_budget
            if not colab_cli_available(self.config):
                warnings.append(
                    "Colab CLI (`colab`) was not found on PATH (or is a disallowed shim). "
                    "Install `google-colab-cli` or set ZTC_WF_COLAB_CLI."
                )
        if warnings:
            res["warnings"] = warnings
        return res

    # ------------------------------------------------------------------ status
    def snapshot(self, job_id: str) -> tuple[bool, dict[str, Any]]:
        """(terminal, payload) for a job; detects runners that died without a terminal status.

        PARKED jobs whose runner died are NOT marked FAILED here (they await MCP startup /
        `ztc-wf recover`), unless `cancel.request` is present, in which case they commit CANCELLED.
        """
        files = self._files(job_id)
        if files is None:
            return True, {"job_id": job_id, "error": f"Unknown job_id '{job_id}'."}
        st = read_status(files)
        alive = True
        if st and not is_terminal_value(st.get("status")):
            alive = runner_alive(files)
            if not alive:
                st = read_status(files)  # the runner may have finished between the two reads
                if st and not is_terminal_value(st.get("status")):
                    if job_effectively_parked(files, st):
                        if files.cancel.exists():
                            def _cancel_dead_park(cur: dict[str, Any]) -> Optional[dict[str, Any]]:
                                if not files.cancel.exists():
                                    return None
                                cur.update(
                                    status=JobStatus.CANCELLED.value,
                                    finished_at=round(time.time(), 2),
                                    active_tool=None,
                                    error="Cancelled while PARKED (runner already gone).",
                                )
                                return cur
                            self._commit_terminal_locked(files, job_id, _cancel_dead_park)
                            st = read_status(files)
                    else:
                        created = float(st.get("created_at") or 0)
                        if st.get("created_at") and (
                                st.get("runner_started_at") or time.time() - created > RUNNER_START_GRACE_S):
                            def _fail_dead_runner(cur: dict[str, Any]) -> Optional[dict[str, Any]]:
                                if job_effectively_parked(files, cur):
                                    return None
                                kill_if_same(cur.get("agy_pid"), cur.get("agy_identity"))
                                cancelled = files.cancel.exists()
                                cur.update(
                                    status=(JobStatus.CANCELLED if cancelled else JobStatus.FAILED).value,
                                    finished_at=round(time.time(), 2),
                                    active_tool=None,
                                    error=("Cancelled (runner already gone)." if cancelled else
                                           "Runner process disappeared without a final status (killed or crashed). "
                                           f"See {files.runner_log.as_posix()}, "
                                           f"{(files.dir / 'runner_stderr.log').as_posix()} "
                                           f"and {files.stream.as_posix()}."),
                                )
                                return cur
                            self._commit_terminal_locked(files, job_id, _fail_dead_runner)
                            st = read_status(files)
        if is_terminal_value(st.get("status")):
            full = read_json(files.full_result)
            if not isinstance(full, dict):
                full = {"job_id": job_id, "status": st.get("status"), "error": st.get("error"),
                        "job_dir": str(files.dir)}
            else:
                full = dict(full)
            ws_scope = self._write_scope_for(job_id, st)
            if ws_scope is not None:
                full["write_scope"] = ws_scope
            if "stall_minutes" not in full and st.get("stall_minutes") is not None:
                full["stall_minutes"] = st["stall_minutes"]
            if "stall_minutes_changed_at" not in full and st.get("stall_minutes_changed_at") is not None:
                full["stall_minutes_changed_at"] = st["stall_minutes_changed_at"]
            if "brief_template" not in full and st.get("brief_template"):
                full["brief_template"] = st["brief_template"]
            if "priority" not in full:
                full["priority"] = normalize_priority_safe(st.get("priority"))
            sv = self._server_version_for(files, st, full)
            if sv is not None:
                full["server_version"] = sv
            if not _clean_version(full.get("tool_version")):
                tv = _clean_version(st.get("tool_version"))
                if tv is not None:
                    full["tool_version"] = tv
            for pk in ("park_count", "park_resumes", "parked_seconds_total", "park_rejection",
                       "park_resume_model", "park_resume_models", "colab", "colab_budget_cu", "colab_cu_spent"):
                if pk not in full and st.get(pk) is not None:
                    full[pk] = st[pk]
            if st.get("colab") is True or full.get("colab") is True:
                live_cu = job_cu_spent(self.config.state_dir, job_id)
                stored_cu = float(full.get("colab_cu_spent") or 0.0)
                full["colab_cu_spent"] = round(max(stored_cu, live_cu), 4)
            cs = self._claude_session_for(job_id, st)
            if cs is not None:
                full["claude_session"] = cs
            res_info = read_resolution(files)
            if res_info is not None:
                full["resolution"] = res_info
            return True, truncate_json_payload(full, self.config.max_return_bytes)

        eff_parked = job_effectively_parked(files, st)
        disp_status = JobStatus.PARKED.value if eff_parked else st.get("status")
        progress: dict[str, Any] = {
            "job_id": job_id,
            "status": disp_status,
            "title": st.get("title"),
            "model": st.get("model"),
            "current_model": st.get("current_model") if st.get("current_model") and st.get("current_model") != st.get("model") else None,
            "park_resume_model": st.get("park_resume_model"),
            "park_resume_models": st.get("park_resume_models") or None,
            "priority": normalize_priority_safe(st.get("priority")),
            "server_version": self._server_version_for(files, st),
            "tool_version": _clean_version(st.get("tool_version")),
            "brief_template": st.get("brief_template"),
            "claude_session": self._claude_session_for(job_id, st),
            "elapsed_seconds": round(time.time() - float(st.get("started_at") or st.get("created_at") or time.time()), 1),
            "last_progress_at": st.get("last_progress_at"),
            "stall_minutes": st.get("stall_minutes"),
            "stall_minutes_changed_at": st.get("stall_minutes_changed_at"),
            "resumes": st.get("resumes"),
            "park_count": st.get("park_count") if st.get("park_count") else None,
            "park_resumes": st.get("park_resumes") if st.get("park_resumes") else None,
            "parked_seconds_total": st.get("parked_seconds_total") if st.get("parked_seconds_total") else None,
            "last_stall": st.get("last_stall"),
            "waiting_for": st.get("waiting_for"),
            "tool_calls": st.get("tool_calls", 0),
            "tool_errors": st.get("tool_errors", 0),
            "active_tool": None if eff_parked else st.get("active_tool"),
            "recent_trace": st.get("recent_trace") or [],
            "launch_commands": st.get("launch_commands") or [],
            "supervisor_log": st.get("supervisor_log") or [],
        }
        compact = {k: v for k, v in progress.items() if v not in (None, [])}
        ws_scope = self._write_scope_for(job_id, st)
        if ws_scope is not None:
            compact["write_scope"] = ws_scope
        if st.get("colab") is True:
            compact["colab"] = True
            if st.get("colab_budget_cu") is not None:
                compact["colab_budget_cu"] = st["colab_budget_cu"]
            compact["colab_cu_spent"] = job_cu_spent(self.config.state_dir, job_id)
        if eff_parked:
            parked_obj = self._parked_dict_for(files, st)
            if parked_obj is not None:
                compact["park_count"] = int(parked_obj.get("park_count") or compact.get("park_count") or 1)
                compact["park_summary"] = summarize_wait_for(parked_obj.get("wait_for"), parked_obj.get("states"))
                park_budget = max(256, self.config.max_return_bytes - utf8_size(compact) - 64)
                compact["parked"] = self._bound_parked_for_payload(parked_obj, park_budget)
            if not alive:
                compact["runner_alive"] = False
                compact["recovery_needed"] = True
                compact["waiting_for"] = (
                    "runner not alive while PARKED; run 'ztc-wf recover' or restart MCP server to respawn"
                )
        alert = st.get("stall_alert")
        if isinstance(alert, dict):
            alert_copy = dict(alert)
            raw_diag = alert_copy.get("diagnostics")
            if isinstance(raw_diag, dict):
                alert_copy["diagnostics"] = {}
                probe = dict(compact, stall_alert=alert_copy)
                diag_budget = self.config.max_return_bytes - utf8_size(probe) - 32
                if diag_budget >= 64:
                    alert_copy["diagnostics"] = bound_diagnostics(
                        raw_diag, max_bytes=min(DEFAULT_DIAG_MAX_BYTES, diag_budget)
                    )
            compact["stall_alert"] = alert_copy
        protected = ("job_id", "status", "park_count", "park_summary", "runner_alive", "recovery_needed") if eff_parked else (
            "job_id", "status", "verification", "full_result_file", "job_dir"
        )
        return False, truncate_json_payload(compact, self.config.max_return_bytes, protected=protected)

    async def poll_task(self, job_id: str, wait_seconds: Optional[int] = None) -> dict[str, Any]:
        deadline = time.monotonic() + self.config.clamp_poll_wait_seconds(wait_seconds)
        while True:
            terminal, payload = self.snapshot(job_id)
            remaining = deadline - time.monotonic()
            if terminal or remaining <= 0:
                return payload
            await asyncio.sleep(min(1.0, remaining))

    async def cancel_task(self, job_id: str, reason: str = "cancelled_by_coordinator") -> dict[str, Any]:
        files = self._files(job_id)
        if files is None:
            return {"job_id": job_id, "error": f"Unknown job_id '{job_id}'."}
        st = read_status(files)
        if is_terminal_value(st.get("status")):
            return {"job_id": job_id, "status": st.get("status"), "note": "Job already finished."}
        files.cancel.write_text(reason or "cancelled", encoding="utf-8")
        for _ in range(40):  # the runner checks the flag every 0.5-1 s and kills agy itself
            await asyncio.sleep(0.5)
            terminal, _ = self.snapshot(job_id)
            if terminal:
                break
        st = read_status(files)
        if st and not is_terminal_value(st.get("status")):  # unresponsive runner: force it
            kill_if_same(st.get("runner_pid"), st.get("runner_identity"))  # job object takes agy with it
            kill_if_same(st.get("agy_pid"), st.get("agy_identity"))
            committed = False
            for _ in range(10):
                def _force_cancel(cur: dict[str, Any]) -> Optional[dict[str, Any]]:
                    cur.update(
                        status=JobStatus.CANCELLED.value,
                        finished_at=round(time.time(), 2),
                        active_tool=None,
                        parked=None,
                        error=f"Cancelled: {reason} (forced; runner did not respond).",
                    )
                    return cur
                if self._commit_terminal_locked(files, job_id, _force_cancel):
                    committed = True
                    break
                if is_terminal_value(read_status(files).get("status")):
                    committed = True
                    break
                await asyncio.sleep(0.1)
            if not committed:
                st = read_status(files)
                if st and not is_terminal_value(st.get("status")):
                    st.update(
                        status=JobStatus.CANCELLED.value, finished_at=round(time.time(), 2),
                        active_tool=None, parked=None,
                        error=f"Cancelled: {reason} (forced; runner did not respond).",
                    )
                    self._update_session_on_external_terminal(files, job_id, JobStatus.CANCELLED.value)
                    self._commit_terminal(files, job_id, st)
                    self._cleanup_job_runtime_files(files)
            st = read_status(files)
        res = {"job_id": job_id, "status": st.get("status"), "reason": reason}
        if st.get("launch_commands"):
            res["note"] = ("Remote work started by the agent keeps running (cancel only stops the local agy). "
                           "Check launch_commands.")
            res["launch_commands"] = st["launch_commands"]
        return res

    def recover_parked_jobs(self, job_ids: Optional[Iterable[str]] = None) -> dict[str, Any]:
        """Respawn detached runners for PARKED jobs whose `runner.lock` is free (e.g. after reboot/kill).

        Guarded by `recover_parked.lock`, a short spawn throttle (`recover.stamp`), and a cap of
        `MAX_RECOVER_ATTEMPTS` consecutive respawns without completing a poll. Never re-runs a finished turn.
        """
        recovered: list[str] = []
        cancelled: list[str] = []
        failed: list[str] = []
        throttled: list[str] = []
        already_alive = 0
        target_ids = list(job_ids) if job_ids is not None else self.store.all_ids()
        lock = FileLock(self.config.locks_dir / "recover_parked.lock")
        if not lock.acquire(timeout=10.0):
            return {
                "recovered": recovered, "cancelled": cancelled, "failed": failed,
                "throttled": throttled, "already_alive": already_alive,
                "error": "Could not acquire recover_parked.lock (another recovery is in progress).",
            }
        try:
            now = time.time()
            for jid in target_ids:
                files = self._files(jid)
                if files is None:
                    continue
                st = read_status(files)
                if not st or not job_effectively_parked(files, st):
                    continue
                if runner_alive(files):
                    already_alive += 1
                    continue
                st = read_status(files)  # double-check after lock probe
                if not st or not job_effectively_parked(files, st):
                    continue
                if files.cancel.exists():
                    def _cancel_fn(cur: dict[str, Any]) -> Optional[dict[str, Any]]:
                        if not files.cancel.exists():
                            return None
                        cur.update(
                            status=JobStatus.CANCELLED.value,
                            finished_at=round(time.time(), 2),
                            active_tool=None,
                            error="Cancelled while PARKED (detected during recovery).",
                        )
                        return cur
                    if self._commit_terminal_locked(files, jid, _cancel_fn):
                        cancelled.append(jid)
                    continue
                pstate = read_json(files.park_state, default=None)
                sp_obj = read_json(files.spec, default=None)
                if not _valid_park_state_snapshot(pstate, spec=sp_obj if isinstance(sp_obj, dict) else None):
                    def _fail_missing(cur: dict[str, Any]) -> Optional[dict[str, Any]]:
                        cur_p = read_json(files.park_state, default=None)
                        cur_sp = read_json(files.spec, default=None)
                        if _valid_park_state_snapshot(cur_p, spec=cur_sp if isinstance(cur_sp, dict) else None):
                            return None
                        cur.update(
                            status=JobStatus.FAILED.value,
                            finished_at=round(time.time(), 2),
                            active_tool=None,
                            error=(
                                "Cannot recover PARKED job: runner died during PARKED->RUNNING transition "
                                "or park_state.json is missing/invalid (at-most-once resume guard)."
                            ),
                        )
                        return cur
                    if self._commit_terminal_locked(files, jid, _fail_missing):
                        failed.append(jid)
                    continue
                stamp = read_json(files.recover_stamp, default=None)
                prev_attempts = 0
                prev_spawn = 0.0
                if isinstance(stamp, dict):
                    ra = stamp.get("attempts")
                    if isinstance(ra, int) and not isinstance(ra, bool) and ra >= 0:
                        prev_attempts = ra
                    rs = stamp.get("spawned_at")
                    if isinstance(rs, (int, float)) and not isinstance(rs, bool) and math.isfinite(float(rs)):
                        prev_spawn = float(rs)
                if prev_spawn > 0 and 0 <= (now - prev_spawn) < RECOVER_THROTTLE_S:
                    throttled.append(jid)
                    continue
                if prev_attempts >= MAX_RECOVER_ATTEMPTS:
                    def _fail_loop(cur: dict[str, Any]) -> Optional[dict[str, Any]]:
                        cur.update(
                            status=JobStatus.FAILED.value,
                            finished_at=round(time.time(), 2),
                            active_tool=None,
                            error=(
                                f"PARKED runner failed after {prev_attempts} recovery attempts without "
                                "completing a remote poll."
                            ),
                        )
                        return cur
                    if self._commit_terminal_locked(files, jid, _fail_loop):
                        failed.append(jid)
                    continue
                try:
                    atomic_write_json(files.recover_stamp, {
                        "spawned_at": round(now, 2),
                        "attempts": prev_attempts + 1,
                    })
                except OSError:
                    pass
                self._spawn_runner(files.dir)
                recovered.append(jid)
        finally:
            lock.release()
        return {
            "recovered": recovered,
            "cancelled": cancelled,
            "failed": failed,
            "throttled": throttled,
            "already_alive": already_alive,
        }

    async def supervise_task(
        self,
        job_id: str,
        action: str,
        minutes: float = 30.0,
        note: Optional[str] = None,
        message: Optional[str] = None,
        by: str = "coordinator",
        alert_id: Optional[int] = None,
    ) -> tuple[bool, dict[str, Any]]:
        """Append a supervisor decision (`wait` / `set_stall` / `nudge` / `cancel` / `unpark`) for an active job. Returns (ok, payload)."""
        act = (action or "").strip().lower()
        if act not in SUPERVISOR_ACTIONS:
            return False, {
                "job_id": job_id,
                "error": f"Invalid action {action!r}; expected one of: wait, set_stall, nudge, cancel, unpark.",
            }
        wait_minutes: Optional[float] = None
        clamp_warning: Optional[str] = None
        if act == "wait":
            if isinstance(minutes, bool):
                return False, {"job_id": job_id, "error": "minutes must be a positive number (<= 1440)."}
            try:
                wait_minutes = float(minutes)
            except (TypeError, ValueError):
                return False, {"job_id": job_id, "error": f"Invalid minutes value: {minutes!r}."}
            if not math.isfinite(wait_minutes) or wait_minutes <= 0 or wait_minutes > 1440.0:
                return False, {
                    "job_id": job_id,
                    "error": f"minutes must be finite and in (0, 1440], got {minutes!r}.",
                }
        elif act == "set_stall":
            if isinstance(minutes, bool):
                return False, {
                    "job_id": job_id,
                    "error": f"minutes must be a positive number ({MIN_STALL_MINUTES}-{MAX_STALL_MINUTES}).",
                }
            try:
                raw_sm = float(minutes)
            except (TypeError, ValueError):
                return False, {"job_id": job_id, "error": f"Invalid minutes value: {minutes!r}."}
            if not math.isfinite(raw_sm) or raw_sm <= 0:
                return False, {
                    "job_id": job_id,
                    "error": f"minutes must be finite and positive ({MIN_STALL_MINUTES}-{MAX_STALL_MINUTES}), got {minutes!r}.",
                }
            wait_minutes = clamp_stall_minutes(raw_sm)
            if raw_sm < float(MIN_STALL_MINUTES) or raw_sm > float(MAX_STALL_MINUTES):
                clamp_warning = (
                    f"minutes={raw_sm:g} clamped to {wait_minutes:g} "
                    f"(allowed range: {MIN_STALL_MINUTES}-{MAX_STALL_MINUTES} min)."
                )
        explicit_alert: Optional[int] = None
        if alert_id is not None:
            if isinstance(alert_id, bool):
                return False, {"job_id": job_id, "error": "alert_id must be a positive integer."}
            try:
                explicit_alert = int(alert_id)
            except (TypeError, ValueError):
                return False, {"job_id": job_id, "error": f"Invalid alert_id value: {alert_id!r}."}
            if explicit_alert <= 0:
                return False, {"job_id": job_id, "error": f"alert_id must be >= 1, got {alert_id!r}."}
        files = self._files(job_id)
        if files is None:
            return False, {"job_id": job_id, "error": f"Unknown job_id '{job_id}'."}
        st = read_status(files)
        if not is_terminal_value(st.get("status")):
            self.snapshot(job_id)  # convert dead orphan runner to terminal without touching a live one
            st = read_status(files)
        status = st.get("status")
        if is_terminal_value(status):
            return False, {
                "job_id": job_id,
                "status": status,
                "error": f"Cannot supervise job '{job_id}': job already ended with terminal status '{status}'.",
            }
        eff_parked = job_effectively_parked(files, st)
        disp_status = JobStatus.PARKED.value if eff_parked else status
        if act == "unpark" and not eff_parked:
            return False, {
                "job_id": job_id,
                "status": disp_status,
                "error": f"Cannot unpark job '{job_id}': status is '{disp_status}' (only PARKED jobs can be unparked).",
            }
        if act in ("wait", "nudge") and eff_parked:
            return False, {
                "job_id": job_id,
                "status": disp_status,
                "error": f"Cannot {act} job '{job_id}': status is 'PARKED' (use 'unpark', 'set_stall', or 'cancel').",
            }
        if act == "nudge" and status == JobStatus.QUEUED.value:
            return False, {
                "job_id": job_id,
                "status": status,
                "error": f"Cannot nudge job '{job_id}': status is 'QUEUED' (not running yet).",
            }
        cur_alert = st.get("stall_alert") if isinstance(st.get("stall_alert"), dict) else None
        cur_alert_state = cur_alert.get("state") if cur_alert else None
        cur_alert_id = cur_alert.get("id") if (cur_alert and isinstance(cur_alert.get("id"), int)
                                               and not isinstance(cur_alert.get("id"), bool)) else None
        target_alert_id: Optional[int] = None
        warning: Optional[str] = clamp_warning
        if act in ("wait", "nudge"):
            if explicit_alert is not None:
                target_alert_id = explicit_alert
                if cur_alert_id != explicit_alert or cur_alert_state not in ("open", "acked"):
                    warning = (
                        f"Alert #{explicit_alert} is no longer open/acked "
                        f"(current: #{cur_alert_id} state={cur_alert_state!r}); runner will ignore it as stale."
                    )
            elif cur_alert_id is not None and cur_alert_state in ("open", "acked"):
                target_alert_id = cur_alert_id
            else:
                warning = "No stall alert is currently open or acked; decision will apply immediately to this attempt."
        raw_resumes = st.get("resumes")
        attempt_res = int(raw_resumes) if isinstance(raw_resumes, int) and not isinstance(raw_resumes, bool) else 0
        raw_pr = st.get("park_resumes")
        attempt_pr = int(raw_pr) if isinstance(raw_pr, int) and not isinstance(raw_pr, bool) else 0
        attempt_pc: Optional[int] = None
        if act == "unpark":
            parked_obj = self._parked_dict_for(files, st)
            raw_pc = (parked_obj.get("park_count") if parked_obj else None) or st.get("park_count")
            if isinstance(raw_pc, int) and not isinstance(raw_pc, bool) and raw_pc >= 1:
                attempt_pc = raw_pc
        try:
            record = append_supervisor_decision(
                files,
                action=act,
                by=by,
                minutes=wait_minutes,
                note=note,
                message=message,
                alert_id=target_alert_id,
                attempt_resumes=attempt_res if act in ("wait", "nudge") else None,
                attempt_park_resumes=attempt_pr if act in ("wait", "nudge") else None,
                attempt_park_count=attempt_pc,
            )
        except (OSError, TimeoutError) as exc:
            return False, {
                "job_id": job_id,
                "status": disp_status,
                "error": f"Could not write supervisor.json for '{job_id}': {exc}",
            }
        assert record is not None
        if act == "cancel":
            reason = (str(note).strip() if note else "") or (str(message).strip() if message else "")
            cancel_res = await self.cancel_task(job_id, reason=reason or "cancelled_by_supervisor")
            if cancel_res.get("error"):
                return False, {"job_id": job_id, "decision": record, **cancel_res}
            return True, {"job_id": job_id, "decision": record, **cancel_res}
        respawned = False
        if act == "unpark" and not runner_alive(files):
            rec_out = await asyncio.to_thread(self.recover_parked_jobs, [job_id])
            respawned = job_id in (rec_out.get("recovered") or [])
            if job_id in (rec_out.get("failed") or []):
                return False, {
                    "job_id": job_id,
                    "status": read_status(files).get("status"),
                    "decision": record,
                    "error": read_status(files).get("error") or "Parked runner could not be recovered for unpark.",
                }
        out: dict[str, Any] = {
            "job_id": job_id,
            "status": disp_status,
            "decision": record,
            "note": (
                f"Recorded 'unpark' decision #{record['id']} and respawned the dead parked runner; "
                "it will resume shortly."
                if respawned else
                f"Recorded '{act}' decision #{record['id']} in supervisor.json; runner applies it on its next tick."
            ),
        }
        if respawned:
            out["recovered"] = True
        if warning:
            out["warning"] = warning
        return True, out

    def _commit_terminal(self, files: JobFiles, job_id: str, st: dict[str, Any]) -> None:
        """full_result.json first, then status.json (a reader that sees the terminal status finds the result).
        If the runner already wrote a terminal full_result (and died before status.json), adopt it."""
        spec_obj = read_json(files.spec, default=None)
        if (isinstance(spec_obj, dict) and spec_obj.get("colab") is True) or job_has_active_runtimes(
            self.config.state_dir, job_id
        ):
            try:
                reap_res = reap_job_runtimes(
                    self.config,
                    job_id,
                    reason=f"external_terminal:{st.get('status')}",
                    close_job=True,
                    per_runtime_timeout=20.0,
                )
                st["colab_cu_spent"] = round(float(reap_res.get("cu_spent") or 0.0), 4)
            except Exception:  # noqa: BLE001 - never block terminal status commit
                st.setdefault("colab_cu_spent", job_cu_spent(self.config.state_dir, job_id))
        existing = read_json(files.full_result)
        if isinstance(existing, dict) and is_terminal_value(existing.get("status")):
            st.update(status=existing["status"], error=existing.get("error"))
        else:
            write_full_result(files, spec_obj if isinstance(spec_obj, dict) else {"job_id": job_id}, st, None, None)
        write_status(files, st)
        skey = st.get("session_key") or (spec_obj.get("session_key") if isinstance(spec_obj, dict) else None)
        if isinstance(skey, str) and skey.strip():
            try:
                update_workstream(
                    state_dir=self.config.state_dir,
                    locks_dir=self.config.locks_dir,
                    jobs_index_dir=self.config.jobs_index_dir,
                    session_key=skey,
                    extra_job_dirs=(files.dir,),
                )
            except Exception:  # noqa: BLE001
                pass

    def audit(self, job_id: str, reverify: bool = False) -> dict[str, Any]:
        """Evidence for the supervisor's spot check, taken from the job's own stream (not from the report):
        every tool call with its full command, files written, where each reported number occurs in the raw
        tool outputs, observed ztc-fuse calls. reverify=True re-runs the cross-checks now (servers included)."""
        files = self._files(job_id)
        if files is None:
            return {"job_id": job_id, "error": f"Unknown job_id '{job_id}'."}
        full = read_json(files.full_result)
        full = full if isinstance(full, dict) else {}
        spec = read_json(files.spec) or {}
        st = read_status(files)
        ev = load_evidence(files.stream, fuse_name=self.config.fuse_mcp_name)
        report = full.get("report") if isinstance(full.get("report"), dict) else {}
        ver = full.get("verification")
        rt = spec.get("runtime") if isinstance(spec.get("runtime"), dict) else {}
        if reverify and report:  # same inputs as the runner's own check
            brief_text = files.prompt.read_text(encoding="utf-8", errors="replace") if files.prompt.exists() else ""
            rules_cfg = (
                rt["rules_file"] if "rules_file" in rt
                else (str(self.config.rules_file) if self.config.rules_file else None)
            )
            park_rej = full.get("park_rejection") if isinstance(full.get("park_rejection"), dict) else (
                st.get("park_rejection") if isinstance(st.get("park_rejection"), dict) else None
            )
            extra_vflags = (
                [(str(park_rej["code"]), str(park_rej["text"]))]
                if park_rej and park_rej.get("code") and park_rej.get("text") else None
            )
            job_end_epoch = st.get("finished_at") if st.get("finished_at") is not None else full.get("finished_at")
            ver = verify_report(
                report=report, ev=ev, job_id=job_id, read_only=bool(spec.get("read_only")),
                fuse_mode=str(spec.get("fuse_review") or ("required" if spec.get("require_fuse_review") else "off")),
                artifacts_dir=str(files.dir / "artifacts"), ssh_hosts=spec.get("ssh_hosts") or [],
                launches=[x for x in (full.get("launch_commands") or []) if not str(x).startswith("[script ")],
                gq_root=self.config.gq_root, remote=self.config.verify_remote,
                workspace_dir=spec.get("workspace_dir"), rules_file=rules_cfg, brief_text=brief_text,
                write_scope=spec.get("write_scope"),
                extra_flags=extra_vflags,
                job_end_epoch=job_end_epoch)
        gq_root = rt["gq_root"] if "gq_root" in rt else self.config.gq_root
        return {
            "job_id": job_id, "status": st.get("status"), "title": st.get("title"),
            "fuse_review_mode": spec.get("fuse_review"), "read_only": spec.get("read_only"),
            "write_scope": spec.get("write_scope"),
            "verification": ver, "outcome": report.get("outcome"), "summary": report.get("summary"),
            "numbers": number_evidence(report, ev, ssh_hosts=spec.get("ssh_hosts") or [], gq_root=gq_root),
            "needs_decision": report.get("needs_decision") or [],
            "open_issues": report.get("open_issues") or [], "fuse_review": report.get("fuse_review"),
            "fuse_calls_observed": ev.fuse_calls, "files_written": ev.writes, "steps": ev.steps,
            "stream_file": str(files.stream), "full_result_file": str(files.full_result),
        }

    def list_jobs(self, limit: int = 10, active_only: bool = False) -> dict[str, Any]:
        limit = max(1, min(int(limit), 50))
        rows: list[dict[str, Any]] = []
        for jid in self.store.recent_ids(200 if active_only else limit):
            files = self._files(jid)
            if files is None:
                continue
            if not is_terminal_value(read_status(files).get("status")):
                self.snapshot(jid)  # converts dead runners to a terminal state
            st = read_status(files)
            if active_only and is_terminal_value(st.get("status")):
                continue
            eff_parked = job_effectively_parked(files, st)
            start = st.get("started_at") or st.get("created_at")
            end = st.get("finished_at") or time.time()
            row: dict[str, Any] = {
                "job_id": jid,
                "status": JobStatus.PARKED.value if eff_parked else st.get("status"),
                "title": str(st.get("title") or "")[:70],
                "model": st.get("model"), "priority": normalize_priority_safe(st.get("priority")),
                "session_key": st.get("session_key"),
                "minutes": round((end - start) / 60, 1) if start else None,
                "tool_calls": st.get("tool_calls", 0),
            }
            if st.get("stall_minutes") is not None:
                row["stall_minutes"] = st["stall_minutes"]
            sv = self._server_version_for(files, st)
            if sv is not None:
                row["server_version"] = sv
            tv = _clean_version(st.get("tool_version"))
            if tv is not None:
                row["tool_version"] = tv
            if st.get("brief_template"):
                row["brief_template"] = st["brief_template"]
            if st.get("park_count"):
                row["park_count"] = int(st["park_count"])
            if st.get("park_resumes"):
                row["park_resumes"] = int(st["park_resumes"])
            if st.get("park_resume_model"):
                row["park_resume_model"] = st["park_resume_model"]
            if eff_parked:
                parked_obj = self._parked_dict_for(files, st)
                crow = compact_parked_row(parked_obj, runner_is_alive=runner_alive(files))
                if crow is not None:
                    row["parked"] = crow
                    if crow.get("park_count"):
                        row["park_count"] = int(crow["park_count"])
            if st.get("colab") is True:
                row["colab"] = True
                row["colab_cu_spent"] = round(
                    max(float(st.get("colab_cu_spent") or 0.0), job_cu_spent(self.config.state_dir, jid)), 4
                )
            ws_scope = self._write_scope_for(jid, st)
            if ws_scope is not None:
                row["write_scope"] = ws_scope
            cs = self._claude_session_for(jid, st)
            if cs is not None:
                row["claude_session"] = cs
            alert = st.get("stall_alert")
            if (not is_terminal_value(st.get("status"))
                    and not eff_parked
                    and isinstance(alert, dict)
                    and alert.get("state") in ("open", "acked")):
                row["stall_alert"] = {"id": alert.get("id"), "state": alert.get("state")}
            res_info = read_resolution(files)
            if res_info is not None:
                row["resolution"] = res_info
            rows.append(row)
            if len(rows) >= limit:
                break
        return {"jobs": rows}

    def list_origins(self, *, backfill: bool = False) -> list[dict[str, Any]]:
        """Return `[{"job_id", "session_id", "title"}]` newest first; optionally backfill missing origins
        from Claude Code transcripts under `<claude_config_dir>/projects/*/*.jsonl`."""
        ids = list(reversed(self.store.all_ids()))
        if not ids:
            return []
        records: dict[str, tuple[Optional[JobFiles], Optional[dict[str, Any]], Optional[dict[str, Any]]]] = {}
        missing: list[str] = []
        for jid in ids:
            idx = self.store.read_entry(jid)
            files = self._files(jid)
            st = read_status(files) if files is not None else {}
            st_cs = _valid_claude_session(st.get("claude_session"))
            idx_cs = _valid_claude_session(idx.get("claude_session")) if idx is not None else None
            cs = st_cs or idx_cs
            records[jid] = (files, st_cs, cs)
            if cs is None:
                missing.append(jid)
            elif backfill and st_cs is None and idx_cs is not None and files is not None and not runner_alive(files):
                try:
                    st_now = read_status(files)
                    if st_now and _valid_claude_session(st_now.get("claude_session")) is None:
                        st_now["claude_session"] = dict(idx_cs)
                        write_status(files, st_now)
                except OSError:
                    pass
        if backfill and missing:
            matched = claude_origin.find_job_origins_in_transcripts(missing)
            now_iso = utc_timestamp()
            for jid, sid in matched.items():
                title = claude_origin.session_title(sid)
                rec = {
                    "session_id": sid,
                    "title": title,
                    "pid": None,
                    "detected_at": now_iso,
                }
                try:
                    self.store.update_claude_session(jid, rec)
                except OSError:
                    pass
                files, _, _ = records[jid]
                if files is not None and not runner_alive(files):
                    try:
                        st_now = read_status(files)
                        if st_now and _valid_claude_session(st_now.get("claude_session")) is None:
                            st_now["claude_session"] = dict(rec)
                            write_status(files, st_now)
                    except OSError:
                        pass
                records[jid] = (files, rec, rec)
        out: list[dict[str, Any]] = []
        for jid in ids:
            _, _, cs = records[jid]
            out.append({
                "job_id": jid,
                "session_id": cs.get("session_id") if cs is not None else None,
                "title": cs.get("title") if cs is not None else None,
            })
        return out

    def resolve_job(self, job_id: str, note: str = "", by: str = "coordinator") -> tuple[bool, dict[str, Any]]:
        """Mark a failed terminal job as resolved (<job_dir>/resolution.json). Returns (ok, payload)."""
        files = self._files(job_id)
        if files is None:
            return False, {"job_id": job_id, "error": f"Unknown job_id '{job_id}'."}
        st = read_status(files)
        if not is_terminal_value(st.get("status")):
            self.snapshot(job_id)  # convert dead orphan runner to FAILED without touching a live one
            st = read_status(files)
        status = st.get("status")
        if not is_terminal_value(status):
            return False, {
                "job_id": job_id,
                "status": status,
                "error": (f"Cannot resolve job '{job_id}': status is '{status}' "
                          "(job is still active; wait for completion or cancel it first)."),
            }
        if not is_failed_terminal_job(files, st):
            outcome = report_outcome_for(files, st)
            return False, {
                "job_id": job_id,
                "status": status,
                "outcome": outcome,
                "error": (f"Cannot resolve job '{job_id}': status is SUCCESS with outcome '{outcome}' "
                          "(only non-SUCCESS terminal jobs or SUCCESS with report.outcome failed/blocked "
                          "can be resolved)."),
            }
        record = write_resolution(files, by=by, note=note, superseded_by=None)
        spec_obj = read_json(files.spec, default=None)
        skey = st.get("session_key") or (spec_obj.get("session_key") if isinstance(spec_obj, dict) else None)
        if isinstance(skey, str) and skey.strip():
            try:
                update_workstream(
                    state_dir=self.config.state_dir,
                    locks_dir=self.config.locks_dir,
                    jobs_index_dir=self.config.jobs_index_dir,
                    session_key=skey,
                    extra_job_dirs=(files.dir,),
                )
            except Exception:  # noqa: BLE001
                pass
        return True, {"job_id": job_id, "status": status, "resolution": record}

    def record_flag_fp(
        self, job_id: str, code: str, note: str = "", by: str = "coordinator"
    ) -> tuple[bool, dict[str, Any]]:
        """Record a coordinator false-positive verdict for verification flag `code` on `job_id`."""
        files = self._files(job_id)
        if files is None:
            return False, {"job_id": job_id, "error": f"Unknown job_id '{job_id}'."}
        clean_code = str(code or "").strip().lower()
        full = read_json(files.full_result, default=None)
        ver = full.get("verification") if isinstance(full, dict) else None
        job_codes = {d["code"] for d in extract_flag_details(ver)}
        if clean_code not in KNOWN_FLAG_CODES and clean_code not in job_codes:
            return False, {
                "job_id": job_id,
                "error": (f"Unknown flag code {code!r}. Known codes: {', '.join(sorted(KNOWN_FLAG_CODES))}."),
            }
        try:
            record = record_flag_verdict(files, code=clean_code, verdict="fp", note=note, by=by)
        except (ValueError, OSError, TimeoutError) as exc:
            return False, {"job_id": job_id, "error": str(exc)}
        out: dict[str, Any] = {
            "job_id": job_id,
            "verdict": record,
            "file": str(files.flag_verdicts),
        }
        if clean_code not in job_codes:
            out["warning"] = f"Flag code '{clean_code}' was not present in this job's recorded verification flags."
        return True, out

    def flag_stats(self) -> dict[str, Any]:
        """Aggregate verification flag counts and marked false positives across all indexed jobs."""
        counts: dict[str, int] = {}
        jobs_seen: dict[str, set[str]] = {}
        fp_jobs: dict[str, set[str]] = {}
        severities: dict[str, str] = {}
        jobs_scanned = 0
        for jid in self.store.all_ids():
            files = self._files(jid)
            if files is None:
                continue
            jobs_scanned += 1
            full = read_json(files.full_result, default=None)
            ver = full.get("verification") if isinstance(full, dict) else None
            details = extract_flag_details(ver)
            present_codes: set[str] = set()
            for d in details:
                code = d["code"]
                counts[code] = counts.get(code, 0) + 1
                jobs_seen.setdefault(code, set()).add(jid)
                severities.setdefault(code, d["severity"])
                present_codes.add(code)
            verdicts = read_flag_verdicts(files)
            for vcode, vrec in verdicts.items():
                if str(vrec.get("verdict") or "").lower() == "fp":
                    fp_jobs.setdefault(vcode, set()).add(jid)
                    severities.setdefault(vcode, FLAG_SEVERITIES.get(vcode, "blocking"))
        all_codes = sorted(
            set(counts) | set(fp_jobs),
            key=lambda c: (-counts.get(c, 0), -len(fp_jobs.get(c, set())), c),
        )
        rows: list[dict[str, Any]] = []
        for code in all_codes:
            jset = jobs_seen.get(code, set())
            fset = fp_jobs.get(code, set())
            job_n = len(jset)
            fp_n = len(fset & jset) if jset else len(fset)
            fp_rate: Optional[float] = round(fp_n / job_n, 4) if job_n > 0 else None
            rows.append({
                "code": code,
                "severity": severities.get(code, FLAG_SEVERITIES.get(code, "blocking")),
                "count": counts.get(code, 0),
                "jobs": job_n,
                "fp": fp_n,
                "fp_total_marked": len(fset),
                "fp_rate": fp_rate,
            })
        return {"jobs_scanned": jobs_scanned, "codes": rows}

    def digest(
        self,
        *,
        scope: str = "this_session",
        include_running: bool = True,
        mark_seen: bool = True,
        max_bytes: int = DEFAULT_DIGEST_MAX_BYTES,
        session_id: Optional[str] = None,
    ) -> str:
        """Render a compact digest of unseen finished jobs and (optionally) active jobs."""
        sc = str(scope or "this_session").strip().lower()
        if sc not in ("this_session", "all"):
            raise ValueError(f"scope must be 'this_session' or 'all', got {scope!r}.")
        note: Optional[str] = None
        filter_sid: Optional[str] = None
        if sc == "all":
            bucket_key = ALL_SCOPE_KEY
            scope_label = "all"
        else:
            det_sid = session_id.strip() if isinstance(session_id, str) and session_id.strip() else None
            if det_sid is None:
                cs_rec = _detect_claude_session_record()
                det_sid = str(cs_rec["session_id"]).strip() if cs_rec and cs_rec.get("session_id") else None
            if det_sid:
                bucket_key = det_sid
                filter_sid = det_sid
                scope_label = f"session:{det_sid[:12]}"
            else:
                bucket_key = ALL_SCOPE_KEY
                scope_label = "all"
                note = "no Claude session detected"

        seen_map = read_digest_seen(self.config.digest_seen_file)
        seen_ids = set(seen_map.get(bucket_key, []))
        watermark = read_digest_watermarks(self.config.digest_seen_file).get(bucket_key)
        finished: list[dict[str, Any]] = []
        active: list[dict[str, Any]] = []
        parked: list[dict[str, Any]] = []
        ws_candidates: list[Path] = []
        if self.config.default_workspace:
            ws_candidates.append(Path(self.config.default_workspace))
        now = time.time()

        for jid in reversed(self.store.all_ids()):
            try:
                files = self._files(jid)
                if files is None:
                    continue
                st = read_status(files)
                if not is_terminal_value(st.get("status")):
                    self.snapshot(jid)  # convert dead orphan runners to terminal (keeps recoverable PARKED)
                    st = read_status(files)
                if filter_sid is not None:
                    cs = self._claude_session_for(jid, st)
                    job_sid = cs.get("session_id") if isinstance(cs, dict) else None
                    if job_sid != filter_sid:
                        continue
                if files.dir.parent.name == "jobs" and files.dir.parent.parent.name == ".workfusion":
                    ws_candidates.append(files.dir.parent.parent.parent)
                status_val = st.get("status")
                if is_terminal_value(status_val):
                    if is_job_seen(jid, seen_ids, watermark):
                        continue
                    full = read_json(files.full_result, default=None)
                    full_dict = full if isinstance(full, dict) else None
                    finished.append(build_finished_item(
                        jid, st, full_dict, str(files.full_result),
                        resolved=files.resolution.exists(), now_epoch=now,
                        server_version=self._server_version_for(files, st, full_dict),
                    ))
                elif include_running:
                    sv = self._server_version_for(files, st)
                    if job_effectively_parked(files, st):
                        st_view = dict(st)
                        if not isinstance(st_view.get("parked"), dict):
                            pobj = self._parked_dict_for(files, st)
                            if pobj is not None:
                                st_view["parked"] = pobj
                        parked.append(build_parked_item(
                            jid, st_view, now_epoch=now, runner_is_alive=runner_alive(files),
                            server_version=sv,
                        ))
                    else:
                        active.append(build_active_item(jid, st, now_epoch=now, server_version=sv))
            except Exception:  # noqa: BLE001 - one corrupt job must never break the digest
                continue

        notes_count = count_inbox_notes(ws_candidates)
        finished.sort(key=lambda it: (float(it.get("finished_at") or 0.0), str(it["job_id"])), reverse=True)
        text, shown_ids = render_digest(
            scope_label=scope_label,
            finished=finished,
            active=active,
            include_running=bool(include_running),
            mark_seen=bool(mark_seen),
            max_bytes=int(max_bytes),
            note=note,
            parked=parked,
            notes_inbox_count=notes_count,
        )
        if mark_seen and shown_ids:
            try:
                mark_digest_seen(self.config.digest_seen_file, self.config.digest_seen_lock, bucket_key, shown_ids)
            except (OSError, TimeoutError):
                pass
        return text

    def notes_action(
        self,
        action: str = "list",
        ids: Optional[list[str]] = None,
        workspace_dir: Optional[str] = None,
        target: Optional[str] = None,
    ) -> tuple[bool, dict[str, Any]]:
        """List, accept (append under `## Learned facts` in target), or reject workspace inbox notes."""
        act = str(action or "list").strip().lower()
        if act not in ("list", "accept", "reject"):
            return False, {"error": f"Unsupported action '{action}'. Use 'list', 'accept', or 'reject'."}
        try:
            ws = self._resolve_workspace(workspace_dir)
        except ValueError as exc:
            return False, {"error": str(exc)}
        if act == "list":
            p = inbox_path(ws)
            entries = list_inbox_notes(ws)
            return True, {
                "action": "list",
                "workspace_dir": str(ws),
                "inbox_file": str(p),
                "count": len(entries),
                "notes": entries,
            }
        id_list = list(ids) if ids is not None else []
        if not id_list:
            return False, {"error": f"ids must be a non-empty list for action='{act}'."}
        try:
            if act == "accept":
                tf = Path(target) if (target and str(target).strip()) else None
                res = accept_inbox_notes(ws, id_list, target_file=tf, locks_dir=self.config.locks_dir)
                ok = bool(res["accepted_ids"]) or not res["not_found"]
                if not ok:
                    res["error"] = f"No matching note id(s) found: {', '.join(res['not_found'])}."
                return ok, res
            res = reject_inbox_notes(ws, id_list)
            ok = bool(res["rejected_ids"]) or not res["not_found"]
            if not ok:
                res["error"] = f"No matching note id(s) found: {', '.join(res['not_found'])}."
            return ok, res
        except (ValueError, OSError, TimeoutError) as exc:
            return False, {"error": str(exc)}

    def workstreams_view(
        self,
        *,
        key: Optional[str] = None,
        since_days: Optional[float] = DEFAULT_WORKSTREAMS_SINCE_DAYS,
        max_bytes: int = DEFAULT_WORKSTREAMS_MAX_BYTES,
    ) -> tuple[bool, str, Any]:
        """Return `(ok, text_output, structured_data)` for all workstreams or a single `key`."""
        if key is not None and str(key).strip():
            found, text, data = read_workstream_detail(
                self.config.state_dir, str(key).strip(), max_bytes=int(max_bytes),
            )
            return found, text, data
        now_ep = time.time()
        text = format_workstreams_overview(
            self.config.state_dir, since_days=since_days, max_bytes=int(max_bytes), now_epoch=now_ep,
        )
        filtered, _ = filter_workstreams_by_age(
            load_all_workstreams(self.config.state_dir), since_days=since_days, now_epoch=now_ep,
        )
        return True, text, filtered

    def rebuild_workstreams(self) -> dict[str, Any]:
        """Regenerate all `<state_dir>/workstreams/<slug>.{md,json}` files from the global job index."""
        return rebuild_all_workstreams(
            state_dir=self.config.state_dir,
            locks_dir=self.config.locks_dir,
            jobs_index_dir=self.config.jobs_index_dir,
        )

    def manage_sessions(self, action: str = "list", session_key: Optional[str] = None) -> dict[str, Any]:
        act = (action or "").strip().lower()
        if act == "list":
            return {"sessions": self.sessions.list_all()}
        if act == "reset":
            if not session_key or not session_key.strip():
                return {"error": "session_key is required when action='reset'."}
            return {"action": "reset", "session_key": session_key.strip(),
                    "removed": self.sessions.reset(session_key.strip())}
        return {"error": f"Unsupported action '{action}'. Use 'list' or 'reset'."}

    def list_servers(self, *, include_dead: bool = False) -> dict[str, Any]:
        """List MCP server heartbeat records under `<state_dir>/servers/` and compare to on-disk version."""
        return list_server_heartbeats(
            self.config.servers_dir,
            state_dir=self.config.state_dir,
            include_dead=include_dead,
        )

    def probe_gpu_now(self, host: Optional[str] = None, timeout: float = 15.0) -> tuple[bool, dict[str, Any]]:
        """Probe remote GPU/gq status immediately and atomically update `<state_dir>/gpu_status.json`."""
        chosen = (host or "").strip()
        if chosen:
            match = next((h for h in self.config.allowed_ssh_hosts if h.lower() == chosen.lower()), None)
            if match is None:
                allowed = ", ".join(self.config.allowed_ssh_hosts) or "(none configured; set ZTC_WF_ALLOWED_SSH_HOSTS)"
                return False, {"error": f"SSH host '{chosen}' is not allowed. Allowed: {allowed}."}
            chosen = match
        elif self.config.default_ssh_hosts:
            chosen = self.config.default_ssh_hosts[0]
        else:
            return False, {
                "error": "No default SSH host configured. Set ZTC_WF_ALLOWED_SSH_HOSTS / ZTC_WF_DEFAULT_SSH_HOSTS.",
            }
        default_host = self.config.default_ssh_hosts[0] if self.config.default_ssh_hosts else None
        is_default_host = default_host is None or chosen.lower() == default_host.lower()
        _, record = poll_once_if_stale(
            status_file=self.config.gpu_status_file,
            lock_file=self.config.gpu_poll_lock,
            host=chosen,
            gq_root=self.config.gq_root,
            interval_seconds=max(1.0, float(self.config.gpu_poll_seconds or 60)),
            force=True,
            timeout=timeout,
            write_file=is_default_host,
        )
        assert record is not None
        return bool(record.get("ok")), record

    # ------------------------------------------------------------------ health
    async def _run(self, cmd: list[str], timeout: float) -> tuple[Optional[int], str, str]:
        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd, stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE, creationflags=_NO_WINDOW if os.name == "nt" else 0)
        except OSError as exc:
            return None, "", str(exc)
        try:
            out, err = await asyncio.wait_for(proc.communicate(), timeout=timeout)
        except asyncio.TimeoutError:
            kill_process_tree(proc.pid)
            return None, "", f"timeout after {timeout}s"
        return proc.returncode, out.decode("utf-8", "replace"), err.decode("utf-8", "replace")

    async def _fuse_registered(self) -> Optional[bool]:
        ts, val = self._fuse_cache
        if val is not None and time.monotonic() - ts < 600:
            return val
        rc, out, _ = await self._run(self.config.agy_argv() + ["mcp", "list"], 15)
        val = (self.config.fuse_mcp_name in out) if rc == 0 else None
        self._fuse_cache = (time.monotonic(), val)
        return val

    def _fuse_timeout(self) -> Optional[int]:
        """Seconds after which agy cuts a call to the fuse server off: its `timeoutSeconds` in agy's MCP registry,
        or agy's default when the key is absent. None if the registry cannot be read or has no such entry."""
        return read_mcp_timeout(self.config.agy_mcp_config, self.config.fuse_mcp_name)

    def _settings_problem(self) -> Optional[str]:
        p = self.config.agy_settings_path
        if not p.exists():
            return "missing"
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            return f"invalid JSON: {exc}"
        if not isinstance(data, dict):
            return "not a JSON object"
        if any(k.startswith("$") for k in data):
            return "contains '$'-keys; agy rejects them (unknown setting)"
        if data.get("toolPermission") != "always-proceed":
            return "toolPermission is not 'always-proceed'; headless runs fall back to request-review"
        return None

    async def health_check(self, deep: bool = False) -> dict[str, Any]:
        argv = self.config.agy_argv()
        agy_ok, agy_ver, agy_err = await asyncio.to_thread(probe_agy_version, argv, 15.0)
        fuse_limit = self._fuse_timeout()
        srv_info = await asyncio.to_thread(self.list_servers)
        res: dict[str, Any] = {
            "server": "ztc-workfusion",
            "version": ztc_workfusion.__version__,
            "on_disk_version": srv_info["on_disk_version"],
            "agy_executable": argv[0] if not self.config.agy_command_prefix else " ".join(argv),
            "agy_available": agy_ok,
            "agy_version": agy_ver if agy_ok else None,
            "agy_error": None if agy_ok else agy_err,
            "allowed_models": list(self.config.allowed_models),
            "default_model": self.config.default_model,
            "allowed_ssh_hosts": list(self.config.allowed_ssh_hosts),
            "default_ssh_hosts": list(self.config.default_ssh_hosts),
            "fuse_mcp_name": self.config.fuse_mcp_name,
            "fuse_mcp_registered": (await self._fuse_registered()) if agy_ok else None,
            "fuse_timeout_seconds": fuse_limit,
            "fuse_timeout_ok": None if fuse_limit is None else fuse_limit >= FUSE_MIN_TIMEOUT_S,
            "schema_ok": isinstance(read_json(self.config.schema_path), dict),
            "settings_problem": self._settings_problem(),
            "python_exe": self.config.python_exe,
            "state_dir": str(self.config.state_dir),
            "max_concurrent_jobs": self.config.max_concurrent_jobs,
            "normal_slots": self.config.max_concurrent_jobs,
            "reserved_slots": self.config.reserved_slots,
            "total_slots": self.config.max_concurrent_jobs + self.config.reserved_slots,
            "stall_seconds": self.config.stall_seconds,
            "stall_minutes": round(self.config.stall_seconds / 60.0, 2) if self.config.stall_seconds >= 60.0 else round(self.config.stall_seconds / 60.0, 4),
            "unattended_seconds": self.config.unattended_seconds,
        }
        ws = self.config.default_workspace
        rules_res = load_rules(self.config.rules_file, ws)
        res["rules_file"] = str(rules_res.path) if rules_res.path else None
        res["rules_ok"] = rules_res.ok
        res["rules_active"] = list(rules_res.active_names)
        res["rules_error"] = rules_res.error
        res["local_env_file"] = LOCAL_ENV_STATE.get("file")
        res["local_env_keys"] = list(LOCAL_ENV_STATE.get("keys") or [])
        if LOCAL_ENV_STATE.get("error"):
            res["local_env_error"] = LOCAL_ENV_STATE["error"]
        if ws:
            res["default_workspace"] = ws
            res["workspace_has_GEMINI_md"] = (Path(ws) / "GEMINI.md").is_file()
        active_rows = self.list_jobs(limit=20, active_only=True)["jobs"]
        res["active_jobs"] = active_rows
        parked_count = 0
        parked_needs_recovery = 0
        for jid in self.store.all_ids():
            jfiles = self._files(jid)
            if jfiles is None:
                continue
            jst = read_status(jfiles)
            if jst and job_effectively_parked(jfiles, jst):
                parked_count += 1
                if not runner_alive(jfiles):
                    parked_needs_recovery += 1
        res["parked_count"] = parked_count
        res["parked_needs_recovery"] = parked_needs_recovery
        res["saved_sessions"] = len(self.sessions.list_all())
        res["gpu_poll_seconds"] = self.config.gpu_poll_seconds
        res["gpu_status"] = gpu_status_summary(self.config.gpu_status_file)
        res["colab_cli_available"] = colab_cli_available(self.config)
        res["colab_quota_project_set"] = bool(self.config.colab_quota_project)
        res["colab_poll_seconds"] = self.config.colab_poll_seconds
        c_sum = colab_status_summary(self.config.colab_status_file)
        res["colab_status"] = c_sum
        res["claude_session"] = await asyncio.to_thread(_probe_claude_session_health)
        res["servers"] = srv_info["servers"]
        res["live_servers"] = srv_info["live_count"]
        res["outdated_servers"] = srv_info["outdated_count"]
        if deep and agy_ok:
            rc, out, err = await self._run(argv + ["models"], 90)
            listed = [m for m in self.config.allowed_models if m in out]
            res["agy_models_ok"] = rc == 0 and len(listed) == len(self.config.allowed_models)
            if not res["agy_models_ok"]:
                res["agy_models_error"] = (err or out)[-300:].strip()
        if deep:
            ssh: dict[str, Any] = {}
            for host in self.config.default_ssh_hosts:
                rc, out, err = await self._run(
                    ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", host, "hostname"], 40)
                ssh[host] = out.strip() if rc == 0 else f"FAILED: {(err or out).strip()[-200:]}"
            res["ssh"] = ssh
        warnings: list[str] = []
        if not self.config.allowed_ssh_hosts:
            warnings.append(
                "No SSH host is configured (local-only mode). Set ZTC_WF_ALLOWED_SSH_HOSTS "
                "(and ZTC_WF_GQ_ROOT if you use gq) to enable remote server tasks."
            )
        if rules_res.error:
            warnings.append(f"Research guardrails file invalid ({rules_res.path}): {rules_res.error}")
        if agy_ok:
            ver_warn = agy_version_warning(self.config.known_good_file, agy_ver)
            if ver_warn:
                warnings.append(ver_warn)
        on_disk_ver = srv_info.get("on_disk_version")
        if srv_info["outdated_count"] > 0 and on_disk_ver:
            warnings.append(
                f"{srv_info['outdated_count']} live MCP server(s) older than on-disk version {on_disk_ver}: "
                f"{OUTDATED_SERVER_HINT}."
            )
        elif on_disk_ver and is_version_older(ztc_workfusion.__version__, on_disk_ver) is True:
            warnings.append(
                f"This MCP server is running version {ztc_workfusion.__version__} "
                f"(on-disk version is {on_disk_ver}): {OUTDATED_SERVER_HINT}."
            )
        if isinstance(c_sum, dict) and c_sum.get("error") and "orphan_suspect" in str(c_sum.get("error")):
            warnings.append(f"Colab runtime warning: {c_sum['error']}")
        if warnings:
            res["warnings"] = warnings
        return res
