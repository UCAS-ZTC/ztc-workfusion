"""MCP server entry point for ztc-workfusion (dual-host: Claude Code & OpenAI Codex / GPT-6.3-Astra)."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import sys
import threading
import typing
from typing import Annotated, Any, AsyncIterator, Literal, Optional

from mcp.server.mcpserver import Context, MCPServer
from mcp.types import CallToolResult, TextContent
from pydantic import Field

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
from .engines import (
    ENGINE_CODEX,
    ENGINE_GEMINI_WEB,
    GEMINI_WEB_SPECIALTY_MODELS,
    RECOMMENDED_CODEX_MODEL,
    RECOMMENDED_GEMINI_WEB_MODEL,
)
from .gpu_status import gpu_poll_loop
from .job_manager import JobManager
from .server_registry import (
    SERVER_HEARTBEAT_INTERVAL_S,
    ServerHeartbeat,
    server_heartbeat_loop,
    stall_minutes_from_seconds,
)
from .verify import format_audit

logging.basicConfig(stream=sys.stderr, level=logging.INFO,
                    format="[ztc-workfusion] %(levelname)s %(message)s")
logger = logging.getLogger("ztc-workfusion")


def _host_slot_summary(cfg: WorkfusionConfig) -> tuple[str, str]:
    if cfg.allowed_ssh_hosts:
        hosts_str = ", ".join(cfg.allowed_ssh_hosts)
        def_str = ", ".join(cfg.default_ssh_hosts) or "none"
        host_part = f"SSH host(s) [{hosts_str}] (default: {def_str})"
    else:
        host_part = "local workspace (no SSH host configured; set ZTC_WF_ALLOWED_SSH_HOSTS to enable SSH)"
    j_noun = "job" if cfg.max_concurrent_jobs == 1 else "jobs"
    if cfg.reserved_slots > 0:
        r_noun = "slot" if cfg.reserved_slots == 1 else "slots"
        total_cap = cfg.max_concurrent_jobs + cfg.reserved_slots
        slot_part = (
            f"at most {cfg.max_concurrent_jobs} normal Gemini {j_noun} plus {cfg.reserved_slots} extra {r_noun} "
            f"reserved for priority='high' (total {total_cap}; "
            f"normal hard cap {MAX_CONCURRENT_CAP}, extra hard cap {MAX_RESERVED_SLOTS})"
        )
    else:
        slot_part = (
            f"at most {cfg.max_concurrent_jobs} normal Gemini {j_noun} "
            f"(hard cap {MAX_CONCURRENT_CAP}; extra reserved high-priority slot disabled)"
        )
    return host_part, slot_part


def build_instructions(cfg: WorkfusionConfig) -> str:
    host_part, slot_part = _host_slot_summary(cfg)
    gwb_part = (
        f"Gemini Web engine (via local gemini-web-bridge): models {', '.join(repr(m) for m in cfg.gemini_web_models)} "
        "(default & recommended: 'gemini-web-neon-task-high' with high thinking; also 'gemini-web-carbon-task-high' / "
        "'gemini-web-helium-task-high') run on the user's Gemini Web Ultra quota through "
        f"{cfg.gemini_web_base_url} (auto-started automatically if stopped). Full local access is enabled by default (read_only=false; "
        "do NOT pass read_only=true on Windows because Codex's read-only sandbox blocks pwsh/cmd). Uses an isolated "
        f"concurrency pool (max {cfg.gemini_web_max_concurrent}) and does not consume Antigravity or ChatGPT quotas. "
        "Specialty generation models (image/deep-research/video/music/gif) are exposed via `wf_gemini_web_generate`. "
        if (cfg.gemini_web_models and cfg.engine_allowed(ENGINE_GEMINI_WEB)) else ""
    )
    if cfg.host_client == "agy":
        return (
            f"ztc-workfusion (Gemini Web delegate mode for Antigravity): delegates jobs to Gemini Web Ultra models "
            f"({', '.join(repr(m) for m in cfg.gemini_web_models)}) via local gemini-web-bridge ({cfg.gemini_web_base_url}). "
            "`agy` self-delegation is disabled on agy hosts (anti-recursion). "
            f"Default model: '{cfg.default_model}'. {gwb_part}"
            "Call `wf_submit_task` (pass `gpu_build=true` to offload heavy builds/tests to "
            f"{cfg.gpu_build_host}), wait with `wf_poll_task(job_id, wait_seconds=45)`, and inspect complete outputs "
            "via `wf_read_artifact` and `wf_audit_task`. For images, deep research, video, music, or GIFs, call "
            "`wf_gemini_web_generate` directly."
        )
    if cfg.host_client == "codex":
        return (
            f"ztc-workfusion delegates thorough engineering work (code edits, refactors, scripts, tests, {host_part}) "
            "to Gemini 4 Neon via the unmodified Antigravity CLI (`agy`). "
            "Role split (Producer != Verifier): you (GPT-6.3-Astra) are the architect, orchestrator, and independent "
            "verifier; Gemini is the engineer. GPT/codex worker delegation is disabled on Codex hosts (anti-recursion). "
            f"Models: default '{cfg.default_model}' (use 'gemini-4-neon-xhigh' for deep, thorough engineering; "
            f"'gemini-4-neon-high' for small mechanical edits). {gwb_part}No wall-clock timeout; default "
            f"{DEFAULT_STALL_MINUTES}-minute stall alert ({MIN_STALL_MINUTES}-{MAX_STALL_MINUTES} min via "
            f"`stall_minutes` or live `set_stall`). Concurrency: {slot_part}. "
            "Protocol: (1) Call `wf_submit_task` with a self-contained brief (use `brief_template='engineering'` for "
            "thorough software tasks, `session_key` per workstream, `write_scope` for write jobs, `ssh_hosts=[]` for "
            "local-only jobs; pass `gpu_build=true` to offload heavy builds/tests to "
            f"{cfg.gpu_build_host}; use `fuse_review='off'` when you review Gemini's diff yourself, or `'auto'`/`'required'` "
            "for Opus 5.5 review). "
            "(2) Wait safely using `wf_poll_task(job_id, wait_seconds=45)` (repeat while QUEUED/RUNNING/PARKED; max "
            f"capped at {cfg.max_poll_wait_seconds}s for Codex client timeout safety) or run the PowerShell "
            "`wait_command` (`exit 0` done, `4` stall_alert, `5` parked with `--return-on-park`). "
            "(3) On `stall_alert`, read `diagnostics` and act via `wf_supervise_task` (`wait`/`set_stall`/`nudge`/`cancel`). "
            "On `FAILED`/`STALLED`/`CANCELLED`/`QUOTA_EXCEEDED` or non-clean `SUCCESS` (partial/blocked/blocking flags), "
            "prefer `wf_supervise_task(job_id, action='continue', message=...)` to resume the same job and conversation. "
            "(4) Anti-silent-success verification: read `verification.flags` first; NEVER rely on truncated previews or "
            "exit code 0 alone. Call `wf_read_artifact(job_id, target='full_result' | 'list_artifacts' | 'artifacts/...')` "
            "to inspect complete untruncated outputs, `details`, diffs, and logs, and `wf_audit_task(job_id)` to verify "
            "observed commands, numbers, and files before deciding."
        )

    if cfg.codex_models and cfg.engine_allowed(ENGINE_CODEX):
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
            f"GPT engine (v1.6.3+): {models_clause} Pick GPT when Gemini is out of quota or when you want GPT for a "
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
    codex_part = codex_part + gwb_part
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
        "to touch) and a session_key per workstream (pass ssh_hosts=[] for a local-only job with no SSH; "
        f"pass gpu_build=true to offload heavy builds/tests to {cfg.gpu_build_host}); "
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
        "Results are bounded to `max_return_bytes`; use `wf_read_artifact` to inspect `full_result.json` or `artifacts/*`. "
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
    hints = typing.get_type_hints(fn, localns={"ModelId": model_id_type}, include_extras=True)
    fn.__annotations__ = hints  # type: ignore[attr-defined]
    return fn


def _simplify_prop_schema(prop: dict[str, Any]) -> dict[str, Any]:
    """Flatten Pydantic `anyOf: [T, {type: null}]` and strip `title` for Codex/OpenAI JSON Schema compat."""
    p = dict(prop)
    p.pop("title", None)
    if "anyOf" in p and isinstance(p["anyOf"], list):
        non_null = [x for x in p["anyOf"] if x != {"type": "null"}]
        has_null = len(non_null) < len(p["anyOf"])
        if len(non_null) == 1 and isinstance(non_null[0], dict):
            inner = _simplify_prop_schema(non_null[0])
            p.pop("anyOf")
            has_enum = "enum" in inner
            for ik, iv in inner.items():
                if ik == "type" and has_null and isinstance(iv, str) and not has_enum:
                    p["type"] = [iv, "null"]
                else:
                    p[ik] = iv
            if has_enum:
                # Optional enum: omitted from `required` and kept free of `null` in `enum` (Codex & test compat).
                p.pop("default", None)
    if isinstance(p.get("items"), dict):
        p["items"] = _simplify_prop_schema(p["items"])
    return p


def _simplify_tool_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Produce a flat, strict, Codex-compatible (< 5 KB) JSON Schema from FastMCP's Pydantic schema."""
    out = dict(schema)
    out.pop("title", None)
    if out.get("type") == "object" and isinstance(out.get("properties"), dict):
        out["additionalProperties"] = False
        out["properties"] = {
            k: _simplify_prop_schema(v) if isinstance(v, dict) else v
            for k, v in out["properties"].items()
        }
    return out


def _error_result(payload: dict[str, Any], *, structured: bool = True) -> CallToolResult:
    """Return an MCP CallToolResult with isError=True while preserving JSON text content."""
    return CallToolResult(
        content=[TextContent(type="text", text=json.dumps(payload, ensure_ascii=False))],
        structured_content=payload if structured else None,
        is_error=True,
    )


def _detect_client_mismatch(ctx: Optional[Context], cfg: WorkfusionConfig) -> Optional[str]:
    """Inspect MCP initialize `clientInfo.name` for Codex-client-on-Claude-config mismatches."""
    if ctx is None or cfg.host_client == "codex":
        return None
    try:
        session = getattr(ctx, "session", None)
        cparams = getattr(session, "client_params", None)
        cinfo = getattr(cparams, "clientInfo", None) or getattr(cparams, "client_info", None)
        cname = str(getattr(cinfo, "name", "") or "").strip()
        if cname and "codex" in cname.lower():
            return (
                f"MCP client identifies as '{cname}' while server host_client is '{cfg.host_client}'. "
                "Set ZTC_WF_HOST_CLIENT=codex and ZTC_WF_ALLOWED_ENGINES=agy in ~/.codex/config.toml "
                "to enforce Gemini-only delegation, PowerShell commands, and Codex defaults."
            )
    except Exception:  # noqa: BLE001
        return None
    return None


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
        recover_task: Optional[asyncio.Task[None]] = None
        poll_task: Optional[asyncio.Task[None]] = None
        colab_task: Optional[asyncio.Task[None]] = None

        async def _recover_on_startup() -> None:
            try:
                rec = await asyncio.to_thread(manager.recover_parked_jobs)
                if rec.get("recovered") or rec.get("cancelled") or rec.get("failed"):
                    logger.info(
                        "Recovered parked jobs on startup: recovered=%s cancelled=%s failed=%s",
                        rec.get("recovered"), rec.get("cancelled"), rec.get("failed"),
                    )
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - recovery must never break server startup
                logger.warning("Parked job recovery on startup failed: %s", exc)

        try:
            try:
                hb = ServerHeartbeat(
                    cfg.servers_dir,
                    version=ztc_workfusion.__version__,
                    python_exe=cfg.python_exe,
                    max_concurrent_jobs=cfg.max_concurrent_jobs,
                    reserved_slots=cfg.reserved_slots,
                    stall_minutes_default=stall_minutes_from_seconds(cfg.stall_seconds),
                    host_client=cfg.host_client,
                )
                await asyncio.to_thread(hb.start)
            except Exception as exc:  # noqa: BLE001 - heartbeat must never break server startup
                logger.debug("Server heartbeat startup failed: %s", exc)
            # Run parked-job recovery asynchronously so MCP `initialize` never blocks startup_timeout_sec.
            recover_task = asyncio.create_task(_recover_on_startup())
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
            bg_tasks = [t for t in (recover_task, hb_task, poll_task, colab_task) if t is not None]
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

    codex_enabled = bool(cfg.codex_models and cfg.engine_allowed(ENGINE_CODEX))
    gwb_enabled = bool(cfg.gemini_web_models and cfg.engine_allowed(ENGINE_GEMINI_WEB))
    codex_submit_note = (
        f" Or pass GPT model {RECOMMENDED_CODEX_MODEL!r} (codex engine; 1 concurrent job machine-wide)."
        if codex_enabled else ""
    )
    gwb_submit_note = (
        f" Or pass Gemini Web Ultra model such as {RECOMMENDED_GEMINI_WEB_MODEL!r} "
        f"({', '.join(cfg.gemini_web_models[:4])}; gemini_web engine via local bridge)."
        if gwb_enabled else ""
    )
    codex_submit_note = codex_submit_note + gwb_submit_note
    codex_supervise_note = (
        f" `continue` with model={RECOMMENDED_CODEX_MODEL!r} (or Gemini id) performs cross-engine handover "
        "(including from quota-PARKED)."
        if codex_enabled else ""
    )

    async def wf_submit_task(
        task_title: Annotated[str, Field(description="Short job title (e.g. 'Refactor parser + tests').")],
        task_spec: Annotated[str, Field(description="Self-contained brief: goal, paths, steps, checks, what not to touch, and expected report.")],
        workspace_dir: Annotated[Optional[str], Field(description="Local working directory (default: ZTC_WF_DEFAULT_WORKSPACE).")] = None,
        model: Annotated[Optional[ModelId], Field(description="Model ID (default: ZTC_WF_DEFAULT_MODEL; 'gemini-4-neon-xhigh' for deep engineering, 'gemini-4-neon-high' for small edits).")] = None,
        session_key: Annotated[Optional[str], Field(description="Workstream key; same key resumes the prior conversation sequentially.")] = None,
        read_only: Annotated[bool, Field(description="True for inspection-only jobs (default: false).")] = False,
        ssh_hosts: Annotated[Optional[list[str]], Field(description="Allowed SSH host aliases; null=default hosts, []=local-only (no SSH).")] = None,
        fuse_review: Annotated[Literal["auto", "required", "off"], Field(description="Independent ztc-fuse Opus 5.5 code review: 'auto' (default), 'required', or 'off' (hard-denied via settings).")] = "auto",
        fuse_review_focus: Annotated[Optional[str], Field(description="Optional checklist passed to the independent reviewer.")] = None,
        write_scope: Annotated[Optional[list[str]], Field(description="Write-scope lease paths/globs (local or 'host:/abs/path'); refuses overlap with active jobs unless allow_scope_overlap=true.")] = None,
        allow_scope_overlap: Annotated[bool, Field(description="Allow write_scope overlap with active jobs (default: false).")] = False,
        stall_minutes: Annotated[Optional[float], Field(description="Per-job stall alert threshold in minutes (3-720; default: ZTC_WF_STALL_MIN=30).")] = None,
        park_policy: Annotated[Literal["auto", "off"], Field(description="'auto' (default) allows remote/quota PARKED waits; 'off' disables parking.")] = "auto",
        replace_parked: Annotated[bool, Field(description="Cancel and replace an existing PARKED job on the same session_key (default: false).")] = False,
        brief_template: Annotated[Optional[str], Field(description="Built-in template ('engineering', 'code_change', 'experiment', 'readout', 'survey') or workspace custom name.")] = None,
        priority: Annotated[Literal["normal", "high"], Field(description="'normal' (default, slots 0..cap-1) or 'high' (probes extra reserved slot first).")] = "normal",
        park_resume_model: Annotated[Optional[ModelId], Field(description="Optional same-engine model ID to use on turns resumed after PARKED waits.")] = None,
        colab: Annotated[bool, Field(description="Enable Google Colab supplementary GPU backend via ztc-wf colab (default: false).")] = False,
        colab_budget_cu: Annotated[float, Field(description="Per-job Colab compute-unit cap when colab=true (default: 20).")] = DEFAULT_COLAB_BUDGET_CU,
        gpu_build: Annotated[bool, Field(description="Enable optional GPU-CRSC remote build offload (default: false).")] = False,
    ) -> dict[str, Any]:
        try:
            return await manager.submit_task(
                task_title=task_title, task_spec=task_spec, workspace_dir=workspace_dir, model=model,
                session_key=session_key, read_only=read_only, ssh_hosts=ssh_hosts,
                fuse_review=fuse_review, fuse_review_focus=fuse_review_focus,
                write_scope=write_scope, allow_scope_overlap=allow_scope_overlap,
                stall_minutes=stall_minutes, park_policy=park_policy, replace_parked=replace_parked,
                brief_template=brief_template, priority=priority, park_resume_model=park_resume_model,
                colab=colab, colab_budget_cu=colab_budget_cu, gpu_build=gpu_build)
        except (ValueError, OSError) as exc:
            return _error_result({"error": str(exc)})  # type: ignore[return-value]

    wf_submit_task.__doc__ = (
        "Start a detached engineering job on Gemini 4 Neon ('gemini-4-neon-xhigh' for deep engineering, "
        "'gemini-4-neon-high' for small edits) via Antigravity CLI. Returns job_id and wait_command at once."
        f"{codex_submit_note} "
        "No wall-clock time limit: raises a non-killing stall alert after 30 minutes without progress "
        "(30-minute stall default, overridable via stall_minutes 3-720 or live set_stall). "
        "Concurrency: up to ZTC_WF_MAX_CONCURRENT normal slots plus ZTC_WF_RESERVED_SLOTS high-priority slot "
        "(total cap + reserved <= 5)."
    )
    mcp.tool()(_bind_model_annotations(wf_submit_task, model_id_type))

    if gwb_enabled:
        @mcp.tool()
        async def wf_gemini_web_generate(
            prompt: Annotated[str, Field(description="Prompt for image, deep research, video, music, or GIF generation.")],
            model: Annotated[str, Field(description="Specialty Gemini Web model ID (default: 'gemini-3.1-flash-image'). Allowed: gemini-3.1-flash-image, gemini-neon-deep-research, gemini-carbon-deep-research, gemini-helium-deep-research, gemini-auto-deep-research, gemini-deep-research, gemini-video, gemini-music, gemini-gif, gemini-video-gif.")] = "gemini-3.1-flash-image",
            thinking: Annotated[Optional[Literal["low", "medium", "high"]], Field(description="Thinking level for reasoning deep-research models (default: 'high').")] = None,
            output_dir: Annotated[Optional[str], Field(description="Optional local directory to save generated media/report files.")] = None,
            timeout_seconds: Annotated[Optional[float], Field(description="Optional request timeout in seconds (10-1800).")] = None,
        ) -> dict[str, Any]:
            """Generate images, deep-research reports, videos, music, or GIFs using the local Gemini Web Ultra backend."""
            from pathlib import Path as _Path
            from .gemini_web_runner import run_gemini_web_generate

            try:
                out_path = _Path(output_dir) if output_dir else None
                return await asyncio.to_thread(
                    run_gemini_web_generate,
                    prompt=prompt,
                    model=model,
                    base_url=cfg.gemini_web_base_url,
                    bridge_dir=cfg.gemini_web_bridge_dir,
                    output_dir=out_path,
                    state_dir=cfg.state_dir,
                    thinking=thinking,
                    timeout_seconds=timeout_seconds,
                )
            except (ValueError, RuntimeError, OSError) as exc:
                return _error_result({"error": str(exc)})  # type: ignore[return-value]

    @mcp.tool(structured_output=False)
    async def wf_audit_task(
        job_id: Annotated[str, Field(description="Job ID returned by wf_submit_task.")],
        reverify: Annotated[bool, Field(description="Re-run verification cross-checks now including remote servers (default: false).")] = False,
        max_bytes: Annotated[int, Field(description="Max UTF-8 bytes of audit text (2000-40000, default: 12000).")] = 12000,
    ) -> str:
        """Supervisor evidence view built from the job's tool stream: verification flags, raw number locations, observed ztc-fuse calls, files written, and tool commands."""
        a = await asyncio.to_thread(manager.audit, job_id, reverify)
        if a.get("error"):
            return _error_result({"job_id": job_id, "error": str(a["error"])}, structured=False)  # type: ignore[return-value]
        return format_audit(a, max(2000, min(int(max_bytes), 40000)))

    @mcp.tool()
    async def wf_read_artifact(
        job_id: Annotated[str, Field(description="Job ID returned by wf_submit_task.")],
        target: Annotated[str, Field(description="Named target ('full_result', 'status', 'prompt', 'runner_log', 'stderr', 'stream_tail', 'list_artifacts') or relative path under 'artifacts/'.")] = "full_result",
        offset_bytes: Annotated[int, Field(description="UTF-8 byte offset for paginated reading (default: 0).")] = 0,
        max_bytes: Annotated[int, Field(description="Max UTF-8 bytes to return (256-32000, default: 16000).")] = 16000,
    ) -> dict[str, Any]:
        """Read complete untruncated job results, logs, prompt, stream tail, or artifacts/* safely with byte pagination and secret redaction."""
        ok, payload = await asyncio.to_thread(
            manager.read_artifact,
            job_id=job_id,
            target=target,
            offset_bytes=offset_bytes,
            max_bytes=max_bytes,
        )
        if not ok:
            return _error_result(payload)  # type: ignore[return-value]
        return payload

    @mcp.tool()
    async def wf_poll_task(
        job_id: Annotated[str, Field(description="Job ID returned by wf_submit_task.")],
        wait_seconds: Annotated[Optional[int], Field(description="Seconds to block waiting for completion (0 to host max; default: ZTC_WF_POLL_DEFAULT_SEC).")] = None,
    ) -> dict[str, Any]:
        """Get current status or final result of a job (blocking up to wait_seconds when requested)."""
        payload = await manager.poll_task(job_id=job_id, wait_seconds=wait_seconds)
        if isinstance(payload, dict) and payload.get("error") and not payload.get("status"):
            return _error_result(payload)  # type: ignore[return-value]
        return payload

    async def wf_supervise_task(
        job_id: Annotated[str, Field(description="Target job ID.")],
        action: Annotated[Literal["wait", "set_stall", "nudge", "cancel", "unpark", "continue"], Field(description="Action: 'wait', 'set_stall', 'nudge', 'cancel', 'unpark', or 'continue'.")],
        minutes: Annotated[float, Field(description="Minutes for 'wait' (<=1440) or new stall threshold for 'set_stall' (3-720; default: 30).")] = 30,
        note: Annotated[Optional[str], Field(description="Short rationale logged in supervisor_log / attempt history.")] = None,
        message: Annotated[Optional[str], Field(description="Guidance for 'nudge'/'unpark', or required inline prompt for 'continue' (<=16000 chars; exclusive with message_file).")] = None,
        alert_id: Annotated[Optional[int], Field(description="Optional stall alert ID for 'wait'/'nudge'.")] = None,
        message_file: Annotated[Optional[str], Field(description="For 'continue' only: UTF-8 file inside workspace_dir or job_dir (<=128 KiB; exclusive with message).")] = None,
        model: Annotated[Optional[ModelId], Field(description="For 'continue' only: optional allowed model override.")] = None,
        allow_scope_overlap: Annotated[bool, Field(description="For 'continue' only: override write_scope overlap check (default: false).")] = False,
    ) -> dict[str, Any]:
        ok, payload = await manager.supervise_task(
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
        if not ok:
            return _error_result(payload)  # type: ignore[return-value]
        return payload

    wf_supervise_task.__doc__ = (
        "Apply a supervisor action to an active or failed/incomplete job: "
        "'wait' (ack stall alert), 'set_stall' (change stall threshold 3-720m), 'nudge' (stop & resume conversation), "
        "'unpark' (resume PARKED job early), 'cancel', or 'continue' (reopen failed or non-clean SUCCESS job "
        "in-place under the same job_id and conversation)."
        f"{codex_supervise_note}"
    )
    mcp.tool()(_bind_model_annotations(wf_supervise_task, model_id_type))

    @mcp.tool()
    async def wf_cancel_task(
        job_id: Annotated[str, Field(description="Job ID to cancel.")],
        reason: Annotated[str, Field(description="Short cancellation reason (default: 'cancelled_by_coordinator').")] = "cancelled_by_coordinator",
    ) -> dict[str, Any]:
        """Cancel a queued, running, or parked job (kills local worker process tree; already-launched remote work keeps running)."""
        payload = await manager.cancel_task(job_id=job_id, reason=reason)
        if isinstance(payload, dict) and payload.get("error"):
            return _error_result(payload)  # type: ignore[return-value]
        return payload

    @mcp.tool()
    async def wf_list_jobs(
        limit: Annotated[int, Field(description="Max rows to return (1-50, default: 10).")] = 10,
        active_only: Annotated[bool, Field(description="Only include QUEUED/RUNNING/PARKED jobs (default: false).")] = False,
    ) -> dict[str, Any]:
        """List recent jobs (newest first) with status, title, session_key, elapsed minutes, tool calls, and resolution."""
        return manager.list_jobs(limit=limit, active_only=active_only)

    @mcp.tool(structured_output=False)
    async def wf_digest(
        scope: Annotated[Literal["this_session", "all"], Field(description="'this_session' (default; current host conversation) or 'all'.")] = "this_session",
        include_running: Annotated[bool, Field(description="Include compact status lines for active jobs (default: true).")] = True,
        mark_seen: Annotated[bool, Field(description="Mark returned finished jobs as seen (default: true).")] = True,
        max_bytes: Annotated[int, Field(description="Max UTF-8 bytes of digest text (256-40000, default: 4000).")] = 4000,
    ) -> str:
        """Compact digest of unseen finished jobs plus active QUEUED/RUNNING/PARKED jobs, isolated per host session."""
        try:
            return await asyncio.to_thread(
                manager.digest,
                scope=scope,
                include_running=include_running,
                mark_seen=mark_seen,
                max_bytes=max_bytes,
            )
        except ValueError as exc:
            return _error_result({"error": str(exc)}, structured=False)  # type: ignore[return-value]

    @mcp.tool()
    async def wf_notes(
        action: Annotated[Literal["list", "accept", "reject"], Field(description="Action: 'list' (default), 'accept', or 'reject'.")] = "list",
        ids: Annotated[Optional[list[str]], Field(description="Note IDs to accept or reject (required for accept/reject).")] = None,
        workspace_dir: Annotated[Optional[str], Field(description="Local workspace directory (default: ZTC_WF_DEFAULT_WORKSPACE).")] = None,
        target: Annotated[Optional[str], Field(description="Destination markdown file for 'accept' (default: <workspace>/GEMINI.md).")] = None,
    ) -> dict[str, Any]:
        """List, accept (append under '## Learned facts'), or reject worker notes in <workspace>/.workfusion/notes_inbox.md."""
        ok, payload = await asyncio.to_thread(
            manager.notes_action,
            action=action,
            ids=ids or [],
            workspace_dir=workspace_dir,
            target=target,
        )
        if not ok:
            return _error_result(payload)  # type: ignore[return-value]
        return payload

    @mcp.tool(structured_output=False)
    async def wf_workstreams(
        key: Annotated[Optional[str], Field(description="Optional session_key to inspect in full (omit for overview).")] = None,
        since_days: Annotated[float, Field(description="Recency filter in days for overview (default: 7; 0 = all).")] = 7,
        max_bytes: Annotated[int, Field(description="Max UTF-8 bytes (256-40000, default: 4000).")] = 4000,
    ) -> str:
        """Read zero-token per-workstream summary files under <state_dir>/workstreams/."""
        try:
            ok, text, _ = await asyncio.to_thread(
                manager.workstreams_view,
                key=key,
                since_days=since_days,
                max_bytes=max_bytes,
            )
            if not ok:
                return _error_result({"error": text}, structured=False)  # type: ignore[return-value]
            return text
        except ValueError as exc:
            return _error_result({"error": str(exc)}, structured=False)  # type: ignore[return-value]

    @mcp.tool()
    async def wf_manage_sessions(
        action: Annotated[Literal["list", "reset"], Field(description="Action: 'list' (default) or 'reset'.")] = "list",
        session_key: Annotated[Optional[str], Field(description="Workstream session_key to reset (required when action='reset').")] = None,
    ) -> dict[str, Any]:
        """List saved workstream sessions or reset one to start a fresh conversation."""
        payload = manager.manage_sessions(action=action, session_key=session_key)
        if isinstance(payload, dict) and payload.get("error"):
            return _error_result(payload)  # type: ignore[return-value]
        return payload

    @mcp.tool()
    async def wf_health_check(
        deep: Annotated[bool, Field(description="Also probe `agy models` and SSH hostname on default hosts (default: false).")] = False,
        ctx: Optional[Context] = None,
    ) -> dict[str, Any]:
        """Fast parallel self-check (no Gemini tokens): server version, host_client, allowed_engines, agy/fuse/codex/Colab/gpu_build health, slots, and active jobs."""
        mismatch = _detect_client_mismatch(ctx, cfg)
        return await manager.health_check(deep=deep, client_mismatch_warning=mismatch)

    # Post-process every registered tool's schema for Codex `code_mode_only` compatibility:
    # flat (zero anyOf), strict (`additionalProperties: false`), no `title` clutter, and < 4 KB UTF-8.
    tool_mgr = getattr(mcp, "_tool_manager", None)
    reg_tools = getattr(tool_mgr, "_tools", None)
    if isinstance(reg_tools, dict):
        for t in reg_tools.values():
            if isinstance(getattr(t, "parameters", None), dict):
                t.parameters = _simplify_tool_schema(t.parameters)
            if isinstance(getattr(t, "output_schema", None), dict):
                out_s = dict(t.output_schema)
                out_s.pop("title", None)
                t.output_schema = out_s

    return mcp, manager


def main() -> None:
    mcp, _ = create_server()
    logger.info("Starting ztc-workfusion MCP server (stdio)")
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
