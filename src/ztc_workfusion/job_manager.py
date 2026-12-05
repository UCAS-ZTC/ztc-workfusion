"""Server-side job API: submit (spawn a detached runner), poll/wait, cancel, list, sessions, health.

All job state is on disk (see jobstore.py), so this class is stateless apart from caches; a restarted
MCP server or the CLI sees exactly the same jobs.
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any, Optional

from .agy_runner import build_prompt_document, normalize_fuse_mode, probe_agy_version
from .config import FUSE_MIN_TIMEOUT_S, PACKAGE_ROOT, WorkfusionConfig, read_mcp_timeout
from .fsutil import atomic_write_json, read_json
from .guardrails import load_rules
from .jobstore import (RUNNER_START_GRACE_S, JobFiles, JobStore, agy_version_warning,
                       is_failed_terminal_job, new_job_id, pending_predecessor, read_resolution,
                       read_status, report_outcome_for, runner_alive, session_queue_entry,
                       write_resolution, write_status)
from .models import JobStatus, is_terminal_value
from .process_utils import kill_if_same, kill_process_tree, truncate_json_payload
from .runner import write_full_result
from .session_store import SessionStore
from .verify import load_evidence, number_evidence, verify_report

_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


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

    def wait_command(self, job_id: str) -> str:
        py = Path(self.config.python_exe).as_posix()
        src = (PACKAGE_ROOT / "src").as_posix()
        return (f'PYTHONPATH="{src}" "{py}" -m ztc_workfusion.cli wait {job_id} '
                f'--state-dir "{self.config.state_dir.as_posix()}"')

    def _runtime(self) -> dict[str, Any]:
        c = self.config
        return {
            "agy_argv": c.agy_argv(),
            "schema_path": str(c.schema_path) if c.schema_path else None,
            "settings_path": str(c.agy_settings_path) if c.agy_settings_path else None,
            "sessions_file": str(c.sessions_file),
            "locks_dir": str(c.locks_dir),
            "state_dir": str(c.state_dir),
            "jobs_index_dir": str(c.jobs_index_dir),
            "known_good_file": str(c.known_good_file),
            "agy_mcp_config": str(c.agy_mcp_config),
            "stall_seconds": c.stall_seconds,
            "max_tool_calls": c.max_tool_calls,
            "max_consecutive_failures": c.max_consecutive_failures,
            "max_concurrent_jobs": c.max_concurrent_jobs,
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
    ) -> dict[str, Any]:
        if not (task_title or "").strip() or not (task_spec or "").strip():
            raise ValueError("task_title and task_spec must be non-empty.")
        chosen_model = self.config.validate_model(model)
        fuse_mode = normalize_fuse_mode(fuse_review)
        hosts = self.config.validate_ssh_hosts(ssh_hosts)
        ws = self._resolve_workspace(workspace_dir)
        key = session_key.strip() if session_key and session_key.strip() else None
        for label, path in (("report schema", self.config.schema_path), ("agy settings", self.config.agy_settings_path)):
            if not path.is_file():
                raise ValueError(f"{label} file missing: {path}")
        problem = self._settings_problem()
        if problem:
            raise ValueError(f"agy settings file {self.config.agy_settings_path}: {problem}")

        rules_res = load_rules(self.config.rules_file, ws)
        job_id = new_job_id()
        files = JobFiles(ws / ".workfusion" / "jobs" / job_id)
        files.dir.mkdir(parents=True, exist_ok=False)
        (files.dir / "artifacts").mkdir()
        files.prompt.write_text(
            build_prompt_document(
                job_id=job_id, task_title=task_title, task_spec=task_spec, model=chosen_model,
                job_dir=files.dir, ssh_hosts=hosts, read_only=read_only,
                fuse_review=fuse_mode, fuse_review_focus=fuse_review_focus,
                fuse_mcp_name=self.config.fuse_mcp_name, max_fuse_review_calls=self.config.max_fuse_review_calls,
                active_guardrails=rules_res.active_names,
            ),
            encoding="utf-8", newline="\n",
        )
        created_ns = time.time_ns()
        now = round(created_ns / 1e9, 2)
        spec = {
            "job_id": job_id, "task_title": task_title.strip(), "model": chosen_model,
            "workspace_dir": str(ws), "session_key": key, "read_only": bool(read_only),
            "ssh_hosts": list(hosts), "fuse_review": fuse_mode,
            "fuse_review_focus": fuse_review_focus, "created_at": now,
            "created_ns": created_ns, "runtime": self._runtime(),
        }
        atomic_write_json(files.spec, spec)
        write_status(files, {"job_id": job_id, "status": JobStatus.QUEUED.value, "title": spec["task_title"],
                             "model": chosen_model, "session_key": key, "read_only": bool(read_only),
                             "created_at": now, "resumes": 0, "job_dir": str(files.dir)})
        self.store.register(job_id, files.dir, spec["task_title"])
        entry = session_queue_entry(self.config.locks_dir, key, created_ns, job_id) if key else None
        if entry is not None:  # FIFO position among this session's turns
            atomic_write_json(entry, {"job_id": job_id, "job_dir": str(files.dir)})
        detached = self._spawn_runner(files.dir)

        warnings: list[str] = []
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
            "read_only": bool(read_only),
            "ssh_hosts": list(hosts),
            "session_key": key,
            "resumes_previous_turn": bool(key) and (self.sessions.get_conversation_id(key) is not None
                                                    or pending_predecessor(entry) is not None),
            "job_dir": str(files.dir),
            "wait_command": self.wait_command(job_id),
            "next_step": ("Run wait_command with Bash run_in_background=true; you are notified with the "
                          "compact result when the job ends. Do not poll in a loop."),
        }
        if warnings:
            res["warnings"] = warnings
        return res

    # ------------------------------------------------------------------ status
    def snapshot(self, job_id: str) -> tuple[bool, dict[str, Any]]:
        """(terminal, payload) for a job; detects runners that died without a terminal status."""
        files = self._files(job_id)
        if files is None:
            return True, {"job_id": job_id, "error": f"Unknown job_id '{job_id}'."}
        st = read_status(files)
        if st and not is_terminal_value(st.get("status")) and not runner_alive(files):
            st = read_status(files)  # the runner may have finished between the two reads
            created = float(st.get("created_at") or 0)
            if st.get("created_at") and not is_terminal_value(st.get("status")) and (
                    st.get("runner_started_at") or time.time() - created > RUNNER_START_GRACE_S):
                kill_if_same(st.get("agy_pid"), st.get("agy_identity"))  # normally already gone (job object)
                cancelled = files.cancel.exists()
                st.update(status=(JobStatus.CANCELLED if cancelled else JobStatus.FAILED).value,
                          finished_at=round(time.time(), 2), active_tool=None,
                          error=("Cancelled (runner already gone)." if cancelled else
                                 "Runner process disappeared without a final status (killed or crashed). "
                                 f"See {files.runner_log.as_posix()}, {(files.dir / 'runner_stderr.log').as_posix()} "
                                 f"and {files.stream.as_posix()}."))
                self._commit_terminal(files, job_id, st)
        if is_terminal_value(st.get("status")):
            full = read_json(files.full_result)
            if not isinstance(full, dict):
                full = {"job_id": job_id, "status": st.get("status"), "error": st.get("error"),
                        "job_dir": str(files.dir)}
            else:
                full = dict(full)
            res_info = read_resolution(files)
            if res_info is not None:
                full["resolution"] = res_info
            return True, truncate_json_payload(full, self.config.max_return_bytes)
        progress = {
            "job_id": job_id,
            "status": st.get("status"),
            "title": st.get("title"),
            "model": st.get("model"),
            "elapsed_seconds": round(time.time() - float(st.get("started_at") or st.get("created_at") or time.time()), 1),
            "last_progress_at": st.get("last_progress_at"),
            "resumes": st.get("resumes"),
            "last_stall": st.get("last_stall"),
            "waiting_for": st.get("waiting_for"),
            "tool_calls": st.get("tool_calls", 0),
            "tool_errors": st.get("tool_errors", 0),
            "active_tool": st.get("active_tool"),
            "recent_trace": st.get("recent_trace") or [],
            "launch_commands": st.get("launch_commands") or [],
        }
        return False, truncate_json_payload({k: v for k, v in progress.items() if v not in (None, [])},
                                            self.config.max_return_bytes)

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
            st.update(status=JobStatus.CANCELLED.value, finished_at=round(time.time(), 2), active_tool=None,
                      error=f"Cancelled: {reason} (forced; runner did not respond).")
            self._commit_terminal(files, job_id, st)
        res = {"job_id": job_id, "status": st.get("status"), "reason": reason}
        if st.get("launch_commands"):
            res["note"] = ("Remote work started by the agent keeps running (cancel only stops the local agy). "
                           "Check launch_commands.")
            res["launch_commands"] = st["launch_commands"]
        return res

    def _commit_terminal(self, files: JobFiles, job_id: str, st: dict[str, Any]) -> None:
        """full_result.json first, then status.json (a reader that sees the terminal status finds the result).
        If the runner already wrote a terminal full_result (and died before status.json), adopt it."""
        existing = read_json(files.full_result)
        if isinstance(existing, dict) and is_terminal_value(existing.get("status")):
            st.update(status=existing["status"], error=existing.get("error"))
        else:
            write_full_result(files, read_json(files.spec) or {"job_id": job_id}, st, None, None)
        write_status(files, st)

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
            ver = verify_report(
                report=report, ev=ev, job_id=job_id, read_only=bool(spec.get("read_only")),
                fuse_mode=str(spec.get("fuse_review") or ("required" if spec.get("require_fuse_review") else "off")),
                artifacts_dir=str(files.dir / "artifacts"), ssh_hosts=spec.get("ssh_hosts") or [],
                launches=[x for x in (full.get("launch_commands") or []) if not str(x).startswith("[script ")],
                gq_root=self.config.gq_root, remote=self.config.verify_remote,
                workspace_dir=spec.get("workspace_dir"), rules_file=rules_cfg, brief_text=brief_text)
        gq_root = rt["gq_root"] if "gq_root" in rt else self.config.gq_root
        return {
            "job_id": job_id, "status": st.get("status"), "title": st.get("title"),
            "fuse_review_mode": spec.get("fuse_review"), "read_only": spec.get("read_only"),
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
            start = st.get("started_at") or st.get("created_at")
            end = st.get("finished_at") or time.time()
            row: dict[str, Any] = {
                "job_id": jid, "status": st.get("status"), "title": str(st.get("title") or "")[:70],
                "model": st.get("model"), "session_key": st.get("session_key"),
                "minutes": round((end - start) / 60, 1) if start else None,
                "tool_calls": st.get("tool_calls", 0),
            }
            res_info = read_resolution(files)
            if res_info is not None:
                row["resolution"] = res_info
            rows.append(row)
            if len(rows) >= limit:
                break
        return {"jobs": rows}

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
        return True, {"job_id": job_id, "status": status, "resolution": record}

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
        res: dict[str, Any] = {
            "server": "ztc-workfusion",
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
            "stall_seconds": self.config.stall_seconds,
        }
        ws = self.config.default_workspace
        rules_res = load_rules(self.config.rules_file, ws)
        res["rules_file"] = str(rules_res.path) if rules_res.path else None
        res["rules_ok"] = rules_res.ok
        res["rules_active"] = list(rules_res.active_names)
        res["rules_error"] = rules_res.error
        if ws:
            res["default_workspace"] = ws
            res["workspace_has_GEMINI_md"] = (Path(ws) / "GEMINI.md").is_file()
        res["active_jobs"] = self.list_jobs(limit=20, active_only=True)["jobs"]
        res["saved_sessions"] = len(self.sessions.list_all())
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
        if warnings:
            res["warnings"] = warnings
        return res
