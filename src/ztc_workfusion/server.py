"""MCP stdio server entry point for ztc-workfusion."""

from __future__ import annotations

import asyncio
import json
import logging
import sys
from typing import Literal, Optional

from mcp.server.mcpserver import MCPServer

from .config import WorkfusionConfig
from .job_manager import JobManager
from .verify import format_audit

# A stdio MCP server must never write anything but protocol messages to stdout.
logging.basicConfig(level=logging.INFO, stream=sys.stderr,
                    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("ztc-workfusion")

def build_instructions(cfg: WorkfusionConfig) -> str:
    if cfg.allowed_ssh_hosts:
        host_part = f"gq job submission on the configured SSH host(s): {', '.join(cfg.allowed_ssh_hosts)}"
    else:
        host_part = "no SSH host configured (local-only until ZTC_WF_ALLOWED_SSH_HOSTS is set)"
    return (
        f"ztc-workfusion runs engineering work (code edits, scripts, smoke tests, {host_part}, "
        "log/metric collection) on Gemini 4 Neon through the unmodified Antigravity CLI, so it does not use the "
        "Claude quota. Models: 'gemini-4-neon-high' (default) or 'gemini-4-neon-xhigh' (hard debugging only). "
        "Protocol: (1) wf_submit_task with a self-contained brief (goal, exact paths, acceptance checks, what not "
        "to touch) and a session_key per workstream; (2) run the returned wait_command with Bash "
        "run_in_background=true and continue or end the turn: you are notified with the compact result when the "
        "job ends; never poll in a loop; (3) to continue the same line of work, submit again with the same "
        "session_key (the agent keeps its context). Jobs survive MCP restarts; wf_list_jobs shows them. "
        "Results are bounded to ~4 KB; full_result_file has everything. "
        "Supervision: Gemini is the engineer, you are the supervisor. Every result carries `verification` (automatic "
        "cross-checks: md5 of reported changes, queue state/log of reported server jobs, whether each reported number "
        "and its source appear in the job's own tool outputs, observed vs claimed ztc-fuse reviews, scope "
        "violations). Read verification.flags first; then re-read one or two key numbers yourself before using them "
        "in a decision (wf_audit_task shows where each number occurs in the raw tool outputs and every command the "
        "agent ran). fuse_review='auto' (default) lets "
        "Neon call ztc-fuse (Opus 5.5) itself for code it writes; research decisions and readout reviews stay with you."
    )


def create_server(config: Optional[WorkfusionConfig] = None) -> tuple[MCPServer, JobManager]:
    cfg = config or WorkfusionConfig.from_env()
    manager = JobManager(cfg)
    mcp = MCPServer(name="ztc-workfusion", instructions=build_instructions(cfg))

    def _dump(obj: object) -> str:
        return json.dumps(obj, ensure_ascii=False)

    @mcp.tool()
    async def wf_submit_task(
        task_title: str,
        task_spec: str,
        workspace_dir: Optional[str] = None,
        model: Literal["gemini-4-neon-high", "gemini-4-neon-xhigh"] = "gemini-4-neon-high",
        session_key: Optional[str] = None,
        read_only: bool = False,
        ssh_hosts: Optional[list[str]] = None,
        fuse_review: Literal["auto", "required", "off"] = "auto",
        fuse_review_focus: Optional[str] = None,
        timeout_minutes: int = 60,
    ) -> str:
        """Start an engineering job on Gemini 4 Neon (Antigravity CLI). Returns at once with job_id and wait_command.

        Args:
            task_title: Short title, e.g. "Stage-2 runner + smoke test".
            task_spec: Self-contained brief: goal, files/paths (local and remote servers), exact steps or acceptance
                checks, what must not be touched, what to report. The agent starts with no other context
                (except the workspace GEMINI.md and, with session_key, its own earlier turns).
            workspace_dir: Local working directory (agy cwd). Default: ZTC_WF_DEFAULT_WORKSPACE.
            model: 'gemini-4-neon-high' (default) or 'gemini-4-neon-xhigh' for hard debugging.
            session_key: Workstream name (e.g. "exp-a"). Same key = the agent resumes its previous conversation;
                turns of one key run one at a time.
            read_only: True for inspection only. Enforced by the brief (prompt rule), not by a sandbox.
            ssh_hosts: Hosts the agent may use. Default: ZTC_WF_DEFAULT_SSH_HOSTS; others must be in
                ZTC_WF_ALLOWED_SSH_HOSTS.
            fuse_review: Neon's own independent code review via ztc-fuse (Opus 5.5). 'auto' (default): Neon
                decides (before GPU/long jobs on new code, after non-trivial code edits, when stuck); 'required':
                at least one review before launching anything; 'off': none (pure inspection jobs).
            fuse_review_focus: Optional review checklist for that review.
            timeout_minutes: Wall-clock limit (1-240, default 60). Long GPU runs belong in gq, not here.
        """
        try:
            res = await manager.submit_task(
                task_title=task_title, task_spec=task_spec, workspace_dir=workspace_dir, model=model,
                session_key=session_key, read_only=read_only, ssh_hosts=ssh_hosts,
                fuse_review=fuse_review, fuse_review_focus=fuse_review_focus,
                timeout_minutes=timeout_minutes)
            return _dump(res)
        except (ValueError, OSError) as exc:
            return _dump({"error": str(exc)})

    @mcp.tool()
    async def wf_audit_task(job_id: str, reverify: bool = False, max_bytes: int = 12000) -> str:
        """Supervisor's evidence view of a finished job, built from its own tool stream (not from its report):
        verification flags, where each reported number occurs in the raw tool outputs, observed ztc-fuse calls,
        files written, and every tool call with its full command. Use it to spot-check before relying on a result.

        Args:
            job_id: Id returned by wf_submit_task.
            reverify: Re-run the cross-checks now, including md5 / queue / log checks on the servers.
            max_bytes: Size cap of the text (2000-40000, default 12000); tool calls are trimmed first.
        """
        a = await asyncio.to_thread(manager.audit, job_id, reverify)
        return format_audit(a, max(2000, min(int(max_bytes), 40000)))

    @mcp.tool()
    async def wf_poll_task(job_id: str, wait_seconds: int = 0) -> str:
        """Status or final compact result of a job. Prefer the background wait_command over polling.

        Args:
            job_id: Id returned by wf_submit_task.
            wait_seconds: Block up to this many seconds for completion (0-600, default 0 = return now).
        """
        return _dump(await manager.poll_task(job_id=job_id, wait_seconds=wait_seconds))

    @mcp.tool()
    async def wf_cancel_task(job_id: str, reason: str = "cancelled_by_coordinator") -> str:
        """Cancel a queued or running job; kills the local agy / PowerShell / ssh process tree. Remote work the
        agent already started (gq jobs, nohup) keeps running; the result lists such launch_commands.

        Args:
            job_id: Job to cancel.
            reason: Short reason recorded with the job.
        """
        return _dump(await manager.cancel_task(job_id=job_id, reason=reason))

    @mcp.tool()
    async def wf_list_jobs(limit: int = 10, active_only: bool = False) -> str:
        """List recent jobs (newest first) with status, title, session_key, minutes and tool-call count.

        Args:
            limit: Maximum rows (1-50).
            active_only: Only queued / running jobs.
        """
        return _dump(manager.list_jobs(limit=limit, active_only=active_only))

    @mcp.tool()
    async def wf_manage_sessions(action: Literal["list", "reset"] = "list",
                                 session_key: Optional[str] = None) -> str:
        """List workstream sessions (session_key -> agy conversation) or reset one to start fresh.

        Args:
            action: 'list' or 'reset'.
            session_key: Required for 'reset'.
        """
        return _dump(manager.manage_sessions(action=action, session_key=session_key))

    @mcp.tool()
    async def wf_health_check(deep: bool = False) -> str:
        """Local self-check (no Gemini tokens): agy version, settings, schema, ztc-fuse registration, active jobs.

        Args:
            deep: Also run `agy models` (sign-in check) and `ssh <host> hostname` for the default hosts.
        """
        return _dump(await manager.health_check(deep=deep))

    return mcp, manager


def main() -> None:
    mcp, _ = create_server()
    logger.info("Starting ztc-workfusion MCP server (stdio)")
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
