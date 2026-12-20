"""MCP stdio server entry point for ztc-workfusion."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import sys
import threading
import typing
from collections.abc import AsyncIterator
from typing import Literal, Optional

from mcp.server.mcpserver import MCPServer

import ztc_workfusion
from .colab import colab_cli_available, colab_poll_loop
from .config import (
    DEFAULT_COLAB_BUDGET_CU,
    DEFAULT_STALL_MINUTES,
    MAX_CONCURRENT_CAP,
    MAX_RESERVED_SLOTS,
    MAX_STALL_MINUTES,
    MIN_STALL_MINUTES,
    WorkfusionConfig,
)
from .engines import RECOMMENDED_CODEX_MODEL
from .gpu_status import gpu_poll_loop
from .job_manager import JobManager
from .server_registry import (
    SERVER_HEARTBEAT_INTERVAL_S,
    ServerHeartbeat,
    server_heartbeat_loop,
    stall_minutes_from_seconds,
)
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
    j_noun = "job" if cfg.max_concurrent_jobs == 1 else "jobs"
    if cfg.reserved_slots > 0:
        s_noun = "slot" if cfg.reserved_slots == 1 else "slots"
        slot_part = (
            f"at most {cfg.max_concurrent_jobs} normal Gemini {j_noun} plus {cfg.reserved_slots} extra "
            f"{s_noun} reserved for priority='high' (total {cfg.max_concurrent_jobs + cfg.reserved_slots}; "
            f"normal hard cap {MAX_CONCURRENT_CAP}, extra hard cap {MAX_RESERVED_SLOTS})"
        )
    else:
        slot_part = (
            f"at most {cfg.max_concurrent_jobs} normal Gemini {j_noun} "
            f"(hard cap {MAX_CONCURRENT_CAP}; extra reserved high-priority slot disabled)"
        )
    if cfg.codex_models:
        rec = RECOMMENDED_CODEX_MODEL if RECOMMENDED_CODEX_MODEL in cfg.codex_models else cfg.codex_models[0]
        if cfg.codex_models == (RECOMMENDED_CODEX_MODEL,):
            models_clause = (
                f"the model id {rec!r} (the default and the only GPT model allowed by default; other floor-passing "
                "ids require ZTC_WF_CODEX_MODELS) runs the job on the OpenAI Codex CLI (ChatGPT account) instead "
                "of Gemini (the suffix is the reasoning effort; nothing weaker than the floor is accepted)."
            )
        elif len(cfg.codex_models) == 1:
            models_clause = (
                f"the model id {rec!r} runs the job on the OpenAI Codex CLI (ChatGPT account) instead of Gemini; "
                f"use {rec!r} for GPT (the suffix is the reasoning effort; nothing weaker than the floor is accepted)."
            )
        else:
            models_clause = (
                f"the model ids {', '.join(repr(m) for m in cfg.codex_models)} run the job on the OpenAI Codex CLI "
                f"(ChatGPT account) instead of Gemini; use {rec!r} by default for GPT (the suffix is the reasoning "
                "effort; nothing weaker than the floor is accepted)."
            )
        codex_part = (
            f"GPT engine (v1.6.3): {models_clause} Pick GPT when Gemini is out of quota or when you want GPT for a "
            "task; everything else "
            "(brief, wait_command, verification, parks, continue/nudge/unpark, session_key) works the same and "
            "results carry `engine` and `token_usage`. GPT runs ONE job at a time machine-wide (the ChatGPT quota "
            "is small): further GPT jobs wait QUEUED, without stall alerts, until it is free. To move a Gemini job "
            "that sits PARKED in a quota wait (or any job you could `continue`) to GPT, call "
            f"`wf_supervise_task(job_id, action='continue', message=..., model={rec!r})`: same job id/dir, locks, "
            "write_scope and Colab runtimes (never reaped), and GPT starts from a handover note with the brief, "
            "your message and a factual summary of the earlier attempts; a later `continue` with a Gemini model "
            "resumes the old Gemini conversation. GPT usage-limit errors park the job in its own quota wait "
            "(group 'codex'). "
        )
    else:
        codex_part = ""
    return (
        f"ztc-workfusion runs engineering work (code edits, scripts, smoke tests, {host_part}, "
        "log/metric collection) on Gemini 4 Neon through the unmodified Antigravity CLI, so it does not use the "
        "Claude quota. Models: use 'gemini-4-neon-xhigh' for any non-trivial engineering task (may run for hours; "
        f"there is no time limit, only a {DEFAULT_STALL_MINUTES}-minute default stall alert — override per job via "
        f"`stall_minutes` ({MIN_STALL_MINUTES}-{MAX_STALL_MINUTES} min, or env ZTC_WF_STALL_MIN) or live via "
        "`set_stall` — where you decide wait/set_stall/nudge/cancel), and "
        "'gemini-4-neon-high' for small mechanical edits. "
        f"Concurrency cap: {slot_part}; extra jobs queue "
        "for an eligible slot. If you need more parallel work, use your own subagents instead of queueing more Gemini jobs. "
        f"{codex_part}"
        "Protocol: (1) wf_submit_task with a self-contained brief (goal, exact paths, acceptance checks, what not "
        "to touch) and a session_key per workstream (pass ssh_hosts=[] for a local-only job with no SSH); "
        "(2) run the returned wait_command with Bash "
        "run_in_background=true and continue or end the turn: you are notified with the compact result when the "
        "job ends (exit 0) or when a stall alert opens (exit 4); never poll in a loop. "
        "When a worker launches long remote work (> ~15 min), it may park (`outcome='parked'`, non-terminal "
        "status `PARKED`, unless `park_policy='off'`): the runner releases the concurrency slot, keeps the "
        "session lock, polls remote `gq_ids` / `path_exists` read-only over SSH without stall alerts, and "
        "auto-resumes the same conversation when done (or at `max_hours`). Similarly, when a turn hits "
        "`QUOTA_EXCEEDED` (and `park_policy != 'off'`), the runner automatically enters a `PARKED` quota-wait "
        "(slot released, session lock kept), polls `agy usage` read-only every 5 min (shared cache, no emails "
        "logged), and resumes the same conversation when Gemini quota > 0 or at the parsed reset time (up to "
        "24 h, throttled to <= 1 quota-resume/min globally). `wait` keeps waiting across parks "
        "and extends its timeout automatically (pass `--return-on-park` to exit 5 with a parked summary); use "
        "`wf_supervise_task(action='unpark')` to resume early, `wf_cancel_task` to cancel, `replace_parked=True` "
        "to cancel-and-replace a parked job on the same `session_key`, or `ztc-wf recover` (also automatic on "
        "MCP server startup) to respawn a dead parked runner; "
        "(3) on exit code 4 (event='stall_alert'), agy is NOT stopped automatically — read alert.diagnostics "
        "(active tool/command/seconds, local Windows Job processes & CPU/IO deltas, agy_cli.log tail, remote "
        "ssh/scp host and command). If the active command runs on a remote server, inspect that server yourself "
        "(process, log, or queue job) before deciding. Then apply wait / set_stall / nudge / cancel using one of the returned "
        "decide_with commands (or wf_supervise_task; `set_stall` also works anytime on a queued/running job without "
        "an open alert and closes an open alert when the new threshold is not yet exceeded), and re-run then_wait "
        "(which includes --seen-alert <id>) in the background. An unattended backstop (ZTC_WF_UNATTENDED_MIN, "
        "default 120 min, effective per job = max(unattended, 2 * stall_minutes), 0 = off) nudges only if "
        "an alert stays open with no decision AND non-agy child processes used < 1 CPU-second in the last 30 min "
        "(2 backstop nudges with no progress -> STALLED; never acts while a child process is working); "
        "(4) when a job fails (`FAILED`, `STALLED`, `CANCELLED`, `QUOTA_EXCEEDED`, `CIRCUIT_BROKEN`, `TIMEOUT`, "
        "`AUTH_REQUIRED`) or finishes with non-clean `SUCCESS` (`outcome` partial/blocked/failed, non-empty "
        "`needs_decision`, or unverdicted blocking verification flags), PREFER `wf_supervise_task(job_id, "
        "action='continue', message=...)` over starting a new job: it reopens the SAME `job_id` and SAME `agy` "
        "conversation with a short continue note (much cheaper than re-sending the brief), archives prior attempts "
        "under `<job_dir>/attempts/<n>/`, and auto-resolves prior failures once a continued attempt achieves clean "
        "SUCCESS. For follow-up work after clean SUCCESS, submit a new job with the same `session_key` "
        "(the agent keeps its context; a later successful turn auto-resolves earlier failed turns of "
        "that session). After handling a failed job manually, run `ztc-wf resolve <job_id> [--note TEXT]` to clear "
        "the failure. Jobs survive MCP restarts; wf_list_jobs shows them (including `resolution` when present). "
        "Results are bounded to ~4 KB; full_result_file has everything. "
        "Supervision: Gemini is the engineer, you are the supervisor. Every result carries `verification` (automatic "
        "cross-checks: md5 of reported changes, queue state/log of reported server jobs, whether each reported number "
        "and its source appear in the job's own tool outputs, observed vs claimed ztc-fuse reviews, scope "
        "violations). Read verification.flags first; then re-read one or two key numbers yourself before using them "
        "in a decision (wf_audit_task shows where each number occurs in the raw tool outputs and every command the "
        "agent ran). fuse_review='auto' (default) lets "
        "Neon call ztc-fuse (Opus 5.5) itself for code it writes; research decisions and readout reviews stay with you."
    )


# Default immutable model-id type for module-level annotations. create_server() resolves per-server
# tool annotations locally without mutating this global, so multiple servers with different configs
# can coexist safely in one process.
ModelId = Literal["gemini-4-neon-high", "gemini-4-neon-xhigh"]


def _bind_model_annotations(fn: object, model_id_type: object) -> object:
    """Resolve `ModelId` annotations on a tool function against `model_id_type` locally."""
    hints = typing.get_type_hints(fn, localns={"ModelId": model_id_type})
    fn.__annotations__ = hints  # type: ignore[attr-defined]
    return fn


def create_server(config: Optional[WorkfusionConfig] = None) -> tuple[MCPServer, JobManager]:
    cfg = config or WorkfusionConfig.from_env()
    manager = JobManager(cfg)
    model_id_type = Literal[tuple(cfg.all_models)]  # type: ignore[valid-type]

    @contextlib.asynccontextmanager
    async def _lifespan(_server: MCPServer) -> AsyncIterator[None]:
        hb: Optional[ServerHeartbeat] = None
        stop_event = asyncio.Event()
        abort_event = threading.Event()
        hb_task: Optional[asyncio.Task[None]] = None
        poll_task: Optional[asyncio.Task[None]] = None
        colab_task: Optional[asyncio.Task[None]] = None
        try:
            try:
                hb = ServerHeartbeat(
                    cfg.servers_dir,
                    version=ztc_workfusion.__version__,
                    python_exe=cfg.python_exe,
                    max_concurrent_jobs=cfg.max_concurrent_jobs,
                    reserved_slots=cfg.reserved_slots,
                    stall_minutes_default=stall_minutes_from_seconds(cfg.stall_seconds),
                )
                await asyncio.to_thread(hb.start)
            except Exception as exc:  # noqa: BLE001 - heartbeat must never break server startup
                logger.debug("Server heartbeat startup failed: %s", exc)
            try:
                rec = await asyncio.to_thread(manager.recover_parked_jobs)
                if rec.get("recovered") or rec.get("cancelled") or rec.get("failed"):
                    logger.info(
                        "Recovered parked jobs on startup: recovered=%s cancelled=%s failed=%s",
                        rec.get("recovered"), rec.get("cancelled"), rec.get("failed"),
                    )
            except Exception as exc:  # noqa: BLE001 - recovery must never break server startup
                logger.warning("Parked job recovery on startup failed: %s", exc)
            if hb is not None:
                hb_task = asyncio.create_task(
                    server_heartbeat_loop(
                        hb,
                        interval_seconds=SERVER_HEARTBEAT_INTERVAL_S,
                        stop_event=stop_event,
                    )
                )
            if cfg.gpu_poll_seconds > 0 and cfg.default_ssh_hosts:
                poll_task = asyncio.create_task(
                    gpu_poll_loop(
                        status_file=cfg.gpu_status_file,
                        lock_file=cfg.gpu_poll_lock,
                        host=cfg.default_ssh_hosts[0],
                        gq_root=cfg.gq_root,
                        interval_seconds=float(cfg.gpu_poll_seconds),
                        stop_event=stop_event,
                        abort_event=abort_event,
                    )
                )
            if cfg.colab_poll_seconds > 0 and (
                colab_cli_available(cfg) or cfg.colab_runtimes_file.exists()
            ):
                colab_task = asyncio.create_task(
                    colab_poll_loop(
                        cfg,
                        interval_seconds=float(cfg.colab_poll_seconds),
                        recover_parked_fn=manager.recover_parked_jobs,
                        stop_event=stop_event,
                        abort_event=abort_event,
                    )
                )
            yield
        finally:
            abort_event.set()
            stop_event.set()
            bg_tasks = [t for t in (hb_task, poll_task, colab_task) if t is not None]
            for t in bg_tasks:
                t.cancel()
            if bg_tasks:
                await asyncio.gather(*bg_tasks, return_exceptions=True)
            if hb is not None:
                try:
                    await asyncio.to_thread(hb.remove)
                except Exception as exc:  # noqa: BLE001 - heartbeat must never break shutdown
                    logger.debug("Server heartbeat removal failed: %s", exc)

    mcp = MCPServer(name="ztc-workfusion", instructions=build_instructions(cfg), lifespan=_lifespan)

    def _dump(obj: object) -> str:
        return json.dumps(obj, ensure_ascii=False)

    async def wf_submit_task(
        task_title: str,
        task_spec: str,
        workspace_dir: Optional[str] = None,
        model: ModelId = "gemini-4-neon-high",
        session_key: Optional[str] = None,
        read_only: bool = False,
        ssh_hosts: Optional[list[str]] = None,
        fuse_review: Literal["auto", "required", "off"] = "auto",
        fuse_review_focus: Optional[str] = None,
        write_scope: Optional[list[str]] = None,
        allow_scope_overlap: bool = False,
        stall_minutes: Optional[float] = None,
        park_policy: Literal["auto", "off"] = "auto",
        replace_parked: bool = False,
        brief_template: Optional[str] = None,
        priority: Literal["normal", "high"] = "normal",
        park_resume_model: Optional[ModelId] = None,
        colab: bool = False,
        colab_budget_cu: float = DEFAULT_COLAB_BUDGET_CU,
    ) -> str:
        """Start an engineering job on Gemini 4 Neon (Antigravity CLI) or, with a GPT model id, on the OpenAI Codex
        CLI. Returns at once with job_id and wait_command.

        There is no wall-clock time limit. After no progress for the stall limit (default 30 minutes, overridable
        per job via `stall_minutes` in 3-720 min or live via `wf_supervise_task(action="set_stall")`; active MCP
        calls get their timeoutSeconds + 120 s on top), the runner raises an OPEN stall alert with zero-token diagnostics
        instead of stopping agy automatically (`wait` returns exit code 4; decide via `wf_supervise_task` or
        `ztc-wf supervise`). Concurrency allows at most ZTC_WF_MAX_CONCURRENT normal Gemini jobs
        (default/hard cap 4) plus ZTC_WF_RESERVED_SLOTS extra slot reserved for `priority="high"`
        (default 1, hard cap 1, 0 = off; total <= cap + reserved <= 5); extra jobs queue for an eligible
        slot (use your own subagents for more parallel work).

        Args:
            task_title: Short title, e.g. "Stage-2 runner + smoke test".
            task_spec: Self-contained brief: goal, files/paths (local and remote servers), exact steps or acceptance
                checks, what must not be touched, what to report. The agent starts with no other context
                (except the workspace GEMINI.md and, with session_key, its own earlier turns).
            workspace_dir: Local working directory (agy cwd). Default: ZTC_WF_DEFAULT_WORKSPACE.
            model: 'gemini-4-neon-xhigh' for any non-trivial engineering task (may run for hours; there is no time
                limit, only the 30-minute stall alert by default), 'gemini-4-neon-high' for small mechanical edits.
                GPT (v1.6.3): 'gpt-6.3-astra-xhigh' (default and the only GPT model allowed by default; other
                floor-passing ids require ZTC_WF_CODEX_MODELS) runs the job on the OpenAI Codex CLI (engine 'codex';
                one GPT job at a time machine-wide, others wait QUEUED; own quota group 'codex'). Use GPT when
                Gemini is out of quota or when GPT is wanted for the task.
            session_key: Workstream name (e.g. "exp-a"). Same key = the agent resumes its previous conversation;
                turns of one key run one at a time.
            read_only: True for inspection only. Codex jobs enforce `-s read-only` / `sandbox_mode="read-only"`;
                agy jobs suppress `--dangerously-skip-permissions` (and optionally pass `--sandbox` with
                ZTC_WF_AGY_SANDBOX_READ_ONLY=1); otherwise enforced by the brief and verification.
            ssh_hosts: Hosts the agent may use. Omit (None) for ZTC_WF_DEFAULT_SSH_HOSTS; pass [] for a local-only
                job with no SSH; others must be in ZTC_WF_ALLOWED_SSH_HOSTS.
            fuse_review: Neon's own independent code review via ztc-fuse (Opus 5.5). 'auto' (default): Neon
                decides (before GPU/long jobs on new code, after non-trivial code edits, when stuck); 'required':
                at least one review before launching anything; 'off': none (pure inspection jobs).
            fuse_review_focus: Optional review checklist for that review.
            write_scope: Optional write-scope lease entries (local path or `host:/abs/path`; directories cover
                descendants; `*` / `?` / `**` globs allowed). Refuses submission if any active QUEUED/RUNNING job
                (across all workspaces) overlaps unless `allow_scope_overlap=True`. Read-only jobs always have an
                empty scope; write jobs without `write_scope` receive a warning.
            allow_scope_overlap: Set True to override refusal when `write_scope` overlaps an active job.
            stall_minutes: Optional per-job stall alert threshold in minutes. Omit (None) for ZTC_WF_STALL_MIN
                (default 30). Clamped to 3-720 (with a warning if clamped); stored in spec/status and shown in
                poll/list/digest. Active MCP call grace (timeoutSeconds + 120 s) still applies on top, and the
                unattended backstop uses max(unattended, 2 * stall_minutes) per job (0 = off).
            park_policy: 'auto' (default) allows the worker to end a turn with outcome='parked' to release
                its concurrency slot while the runner polls remote gq_ids/path_exists read-only over SSH and
                auto-resumes the same conversation; 'off' omits parking instructions and rejects parking.
            replace_parked: When session_key already has a PARKED job, submission is refused unless True,
                in which case the parked job is cancelled first.
            brief_template: Optional brief template name (`experiment`, `readout`, `code_change`, `survey`, or a
                workspace override/custom file at `<workspace>/.workfusion/briefs/<name>.md`; same name wins).
                Inserts `task_spec` verbatim into the template's `{{TASK}}` slot. Omit (None) for unchanged raw briefs.
            priority: 'normal' (default; uses normal slots 0..cap-1) or 'high' (probes extra reserved
                slots cap..cap+reserved-1 first, then normal slots 0..cap-1). Parked jobs re-acquire a
                slot using their original priority.
            park_resume_model: Optional allowed model id to use for turns resumed after a `PARKED` wait
                (e.g. 'gemini-4-neon-high' for pure post-run readouts). Omit (None) to keep `model`.
                Each resume's requested and actual model is recorded in `park_resume_models`; if `agy`
                cannot switch models when resuming a conversation, the runner detects it and falls back
                to the job's original `model`.
            colab: Enable Google Colab as a supplementary GPU backend for this job (default False).
                When True, the worker brief instructs using ONLY `ztc-wf colab ...` (naming runtimes
                `wf-<short>-<n>`, enforcing caps, zero-PC-disk streaming `push`/`pull`, detached training,
                and optional `{"colab": ...}` park conditions); runtimes are reaped automatically on exit.
            colab_budget_cu: Per-job Colab compute-unit cap when `colab=True` (default 20 CU).
        """
        try:
            res = await manager.submit_task(
                task_title=task_title, task_spec=task_spec, workspace_dir=workspace_dir, model=model,
                session_key=session_key, read_only=read_only, ssh_hosts=ssh_hosts,
                fuse_review=fuse_review, fuse_review_focus=fuse_review_focus,
                write_scope=write_scope, allow_scope_overlap=allow_scope_overlap,
                stall_minutes=stall_minutes, park_policy=park_policy, replace_parked=replace_parked,
                brief_template=brief_template, priority=priority, park_resume_model=park_resume_model,
                colab=colab, colab_budget_cu=colab_budget_cu)
            return _dump(res)
        except (ValueError, OSError) as exc:
            return _dump({"error": str(exc)})

    mcp.tool()(_bind_model_annotations(wf_submit_task, model_id_type))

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

    async def wf_supervise_task(
        job_id: str,
        action: Literal["wait", "set_stall", "nudge", "cancel", "unpark", "continue"],
        minutes: float = 30,
        note: Optional[str] = None,
        message: Optional[str] = None,
        alert_id: Optional[int] = None,
        message_file: Optional[str] = None,
        model: Optional[ModelId] = None,
        allow_scope_overlap: bool = False,
    ) -> str:
        """Apply a supervisor action to an active or failed/incomplete job.

        Active-job actions (written to `<job_dir>/supervisor.json` and applied once by the runner):
        - `wait`: acknowledge an open stall alert and keep agy running untouched for `minutes`.
        - `set_stall`: change the job's stall threshold to `minutes` (clamped to 3-720) anytime while
          queued/running/parked; closes an open alert when the new threshold is not yet exceeded.
        - `nudge`: stop the agy process tree and resume the same conversation with a continuation prompt quoting
          `message` when provided (counts toward `resumes`).
        - `unpark`: resume a `PARKED` job (remote wait or automatic quota-wait) immediately.
        - `cancel`: cancel the active job (same effect as `wf_cancel_task`).

        Failed/incomplete-job action (PREFER this over submitting a fresh job after failures):
        - `continue`: reopen a terminal failed/stalled/cancelled/quota-exceeded/circuit-broken/timeout/auth-required
          job — OR a `SUCCESS` job with non-clean result (`outcome` partial/blocked/failed, non-empty
          `needs_decision`, or unverdicted blocking verification flags) — under the SAME `job_id` and SAME
          `agy` conversation. Archives prior attempt files under `<job_dir>/attempts/<n>/`, writes a short
          `<job_dir>/continue_<attempt>.md` (no full brief or 12-rule preamble), enforces `write_scope` and
          `session_key` exclusivity, caps continues at `ZTC_WF_MAX_CONTINUES` (default 5), and auto-resolves
          prior failures on clean SUCCESS. Refuses `QUEUED`/`RUNNING` (use `nudge`), `PARKED` (use `unpark`),
          clean `SUCCESS` (submit a new job with same `session_key`), or unknown `conversation_id`.
        - Engine handover (v1.6): `continue` with `model` of the OTHER engine (Gemini id <-> GPT/codex id) moves the
          job to that engine in the same job id/dir (locks, write_scope, Colab runtimes kept, never reaped). The new
          engine starts from `<job_dir>/handover_<n>.md` (brief + your message + factual summary of earlier attempts);
          switching back resumes that engine's old conversation. Also allowed on a job `PARKED` in a QUOTA wait
          (only with a model of the other engine): that ends the quota wait, e.g. Gemini out of quota -> continue
          with a GPT model id. If the first switched turn fails before doing any work, the job returns to the old
          engine's quota wait.

        Args:
            job_id: Target job id.
            action: 'wait', 'set_stall', 'nudge', 'cancel', 'unpark', or 'continue'.
            minutes: For `wait`, minutes to suppress re-alerting (0 < minutes <= 1440, default 30).
                For `set_stall`, new stall threshold in minutes (clamped to 3-720, default 30).
            note: Optional short rationale logged in `status.json` `supervisor_log` / attempt history.
            message: Instruction for `nudge`/`unpark`, or required inline instruction for `continue`
                (up to 16,000 chars; mutually exclusive with `message_file`).
            alert_id: Optional stall alert id for `wait`/`nudge` (unused for other actions).
            message_file: For `continue` only: path to a UTF-8 file (<= 128 KiB, inside `workspace_dir` or
                `job_dir` via MCP) containing continuation instructions (mutually exclusive with `message`).
            model: For `continue` only: optional allowed model override (`gemini-4-neon-high` /
                `gemini-4-neon-xhigh`, or the GPT id `gpt-6.3-astra-xhigh` — the default and only GPT model allowed
                by default unless widened within the floor via `ZTC_WF_CODEX_MODELS`). Same engine: falls back to
                the original model if the CLI rejects switching. Other engine: engine handover (see above).
            allow_scope_overlap: For `continue` only: override refusal when `write_scope` overlaps an active job.
        """
        _, payload = await manager.supervise_task(
            job_id=job_id,
            action=action,
            minutes=minutes,
            note=note,
            message=message,
            by="coordinator",
            alert_id=alert_id,
            message_file=message_file,
            model=model,
            allow_scope_overlap=allow_scope_overlap,
            restrict_message_file=True,
        )
        return _dump(payload)

    mcp.tool()(_bind_model_annotations(wf_supervise_task, model_id_type))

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
        """List recent jobs (newest first) with status, title, session_key, minutes, tool-call count, and
        resolution (when present).

        Args:
            limit: Maximum rows (1-50).
            active_only: Only queued / running / parked jobs.
        """
        return _dump(manager.list_jobs(limit=limit, active_only=active_only))

    @mcp.tool()
    async def wf_digest(
        scope: Literal["this_session", "all"] = "this_session",
        include_running: bool = True,
        mark_seen: bool = True,
        max_bytes: int = 4000,
    ) -> str:
        """Compact digest of unseen finished jobs (newest first) plus one line per QUEUED/RUNNING/PARKED job.

        Tracks seen finished job IDs per Claude conversation in `<state_dir>/digest_seen.json` (or `_all` when
        `scope="all"`). When truncated to `max_bytes`, only shown finished jobs are marked seen so a follow-up
        call returns the rest.

        Args:
            scope: 'this_session' (only jobs from the current Claude conversation; falls back to 'all' if
                undetected) or 'all'.
            include_running: Append one compact status line per QUEUED/RUNNING job.
            mark_seen: Record returned finished job IDs as seen so subsequent digests skip them.
            max_bytes: UTF-8 byte cap (256-40000, default 4000).
        """
        try:
            return await asyncio.to_thread(
                manager.digest,
                scope=scope,
                include_running=include_running,
                mark_seen=mark_seen,
                max_bytes=max_bytes,
            )
        except ValueError as exc:
            return _dump({"error": str(exc)})

    @mcp.tool()
    async def wf_notes(
        action: Literal["list", "accept", "reject"] = "list",
        ids: Optional[list[str]] = None,
        workspace_dir: Optional[str] = None,
        target: Optional[str] = None,
    ) -> str:
        """Manage the workspace notes inbox (`<workspace>/.workfusion/notes_inbox.md`).

        Worker turns may propose durable, reusable project facts via `notes_suggestions`; the runner appends
        deduplicated entries to `notes_inbox.md` and never edits `GEMINI.md` automatically.
        - `list`: list pending suggestions with short ids.
        - `accept`: append accepted ids as bullets under `## Learned facts` in `target` (default
          `<workspace>/GEMINI.md`) and remove them from the inbox.
        - `reject`: remove rejected ids from the inbox without editing `target`.

        Args:
            action: 'list', 'accept', or 'reject'.
            ids: Short note ids to accept or reject (default empty for 'list').
            workspace_dir: Local workspace directory (default: ZTC_WF_DEFAULT_WORKSPACE).
            target: Optional destination file for action='accept' (default: `<workspace>/GEMINI.md`).
        """
        _, payload = await asyncio.to_thread(
            manager.notes_action,
            action=action,
            ids=ids or [],
            workspace_dir=workspace_dir,
            target=target,
        )
        return _dump(payload)

    @mcp.tool()
    async def wf_workstreams(
        key: Optional[str] = None,
        since_days: float = 7,
        max_bytes: int = 4000,
    ) -> str:
        """Read zero-token per-workstream summary files (`<state_dir>/workstreams/<slug>.md`).

        Without `key`: returns a one-line-per-workstream overview for workstreams active in the last
        `since_days` days (0 = all), newest first, bounded to `max_bytes`.
        With `key`: returns the full Markdown file for that `session_key`, bounded to `max_bytes`
        (dropping oldest turns first when trimmed so header, latest turns, open issues, and
        needs_decision stay visible). Run `ztc-wf workstreams --rebuild` to populate from history.

        Args:
            key: Optional `session_key` to inspect in full.
            since_days: Recency window in days for the overview (default 7; 0 = all). Ignored when `key` is set.
            max_bytes: UTF-8 byte cap (256-40000, default 4000).
        """
        try:
            ok, text, _ = await asyncio.to_thread(
                manager.workstreams_view,
                key=key,
                since_days=since_days,
                max_bytes=max_bytes,
            )
            return text if ok else _dump({"error": text})
        except ValueError as exc:
            return _dump({"error": str(exc)})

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
        """Local self-check (no Gemini tokens): server/on-disk version, live MCP servers (with stale & outdated
        reconnect hints), agy version, settings, schema, ztc-fuse registration, concurrency slots
        (`normal_slots`, `reserved_slots`, `total_slots`), active jobs.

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
