"""Command line for the coordinator's shell (no MCP round-trips needed).

  python -m ztc_workfusion.cli wait      <job_id> [--attempt N] [--timeout-min 720] [--seen-alert 0] [--return-on-park]
  python -m ztc_workfusion.cli supervise <job_id> [wait|set_stall|nudge|cancel|unpark|continue] [--action ...] [--minutes 30] [--note TEXT] [--message TEXT | --message-file PATH] [--model M] [--allow-scope-overlap]
  python -m ztc_workfusion.cli recover   [--state-dir DIR]              # respawn dead runners for PARKED jobs and finalize dead active jobs
  python -m ztc_workfusion.cli status    <job_id>
  python -m ztc_workfusion.cli list      [--limit 10] [--active]
  python -m ztc_workfusion.cli cancel    <job_id> [--reason TEXT]
  python -m ztc_workfusion.cli resolve   <job_id> [--note TEXT]       # mark a failed terminal job resolved
  python -m ztc_workfusion.cli audit     <job_id> [--reverify] [--max-bytes 16000]  # supervisor's evidence view
  python -m ztc_workfusion.cli read      <job_id> [--target full_result] [--offset 0] [--max-bytes 16000] [--json]  # read full_result / logs / artifacts/*
  python -m ztc_workfusion.cli flag-fp   <job_id> <code> [--note TEXT]  # mark a verification flag false positive
  python -m ztc_workfusion.cli flag-stats [--json]                      # per-code flag counts and FP rates
  python -m ztc_workfusion.cli reverify  [job_id ...] [--since YYYY-MM-DD] [--workspace DIR] [--codes c1,c2] [--dry-run] [--remote] [--json]
  python -m ztc_workfusion.cli gpu       [--host HOST] [--json]         # probe default SSH host GPU & gq status now
  python -m ztc_workfusion.cli digest    [--all] [--no-mark]            # compact digest of unseen finished + active jobs
  python -m ztc_workfusion.cli notes     [--workspace DIR] [--accept ID... --to FILE | --reject ID... | --clear-ids ID...]
  python -m ztc_workfusion.cli workstreams [KEY] [--since-days N] [--max-bytes 4000] [--rebuild] [--json]
  python -m ztc_workfusion.cli origins   [--backfill] [--state-dir DIR]  # list/backfill submitting Claude session
  python -m ztc_workfusion.cli servers   [--all] [--json] [--state-dir DIR]  # list live MCP servers & version status
  python -m ztc_workfusion.cli colab     new|exec|upload|download|stop|list|usage|push|pull|fetch|save|drive-pull|cache|status|reap ...

`wait` is meant to run as a background Bash task: Claude Code re-invokes the coordinator when it
exits, so waiting for a Gemini job costs no coordinator turns at all.
Exit codes: 0 success / final state, 2 unknown job or invalid target/decision, 3 wait timed out (job still active),
4 open stall alert with id > --seen-alert (job still running; read diagnostics, run supervise, then re-run wait),
5 job is PARKED (only when --return-on-park is given).
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Optional

from .colab import (
    DEFAULT_DOWNLOAD_MAX_MB,
    DEFAULT_STREAM_CHUNK_BYTES,
    ColabError,
    ColabPolicyError,
    create_runtime,
    download_from_runtime,
    exec_on_runtime,
    format_colab_status_table,
    list_runtimes_view,
    poll_colab_status_if_stale,
    pull_stream,
    push_stream,
    read_colab_status,
    reconcile_and_reap,
    resolve_caller_context,
    restore_msys_posix_path,
    stop_runtime,
    upload_to_runtime,
    usage_view,
)
from .colab_drive import (
    DEFAULT_DRIVE_CHUNK_BYTES,
    cache_list,
    cache_put,
    cache_rm,
    cache_verify,
    fetch_to_runtime,
    gc_drive_cache,
)
from .colab_rclone import (
    drive_fetch_to_runtime,
    handle_drive_cli,
    register_drive_cli,
)
from .config import WorkfusionConfig
from .fsutil import read_json
from .gpu_status import format_gpu_table
from .job_manager import JobManager
from .models import JobStatus
from .notes_inbox import format_notes_list
from .park import MAX_PARK_HOURS
from .process_utils import truncate_json_payload
from .server_registry import format_servers_table
from .verify import format_audit


def _print(obj: Any) -> None:
    sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def format_reverify_report(res: dict[str, Any]) -> str:
    """Format `JobManager.reverify_jobs()` output as a concise human-readable summary."""
    mode_tag = "DRY-RUN" if res.get("dry_run") else "APPLIED"
    lines = [
        f"Reverify ({mode_tag}, mode={res.get('mode')}, version={res.get('tool_version')}): "
        f"reverified={res.get('jobs_reverified', 0)} changed={res.get('jobs_changed', 0)} "
        f"unchanged={res.get('jobs_unchanged', 0)} written={res.get('jobs_written', 0)} "
        f"filtered={res.get('jobs_filtered_out', 0)} skipped={res.get('jobs_skipped', 0)}",
        f"Total flags: blocking {res.get('blocking_before_total', 0)} -> {res.get('blocking_after_total', 0)}, "
        f"info {res.get('info_before_total', 0)} -> {res.get('info_after_total', 0)}",
    ]
    code_rows = res.get("code_summary") or []
    if code_rows:
        w = max(4, max(len(str(r["code"])) for r in code_rows))
        lines.append("")
        lines.append(f"{'CODE':<{w}}  {'SEV':<8}  {'BEFORE':>6}  {'AFTER':>6}  {'JOBS':>9}")
        for r in code_rows:
            jobs_s = f"{r['before_jobs']}->{r['after_jobs']}"
            lines.append(
                f"{r['code']:<{w}}  {r['severity']:<8}  {r['before_count']:>6}  {r['after_count']:>6}  {jobs_s:>9}"
            )
    job_rows = res.get("jobs") or []
    if job_rows:
        lines.append("")
        lines.append("Per-job before -> after (blocking / info):")
        for jr in job_rows:
            mark = "*" if jr.get("changed") else " "
            cleared = [f["code"] for f in (jr.get("cleared_flags") or [])]
            added = [f["code"] for f in (jr.get("added_flags") or [])]
            note_parts: list[str] = []
            if cleared:
                note_parts.append(f"cleared={','.join(cleared)}")
            if added:
                note_parts.append(f"added={','.join(added)}")
            note_s = f"  [{'; '.join(note_parts)}]" if note_parts else ""
            lines.append(
                f"  {mark} {jr['job_id']}  blocking {jr['before_blocking']}->{jr['after_blocking']}  "
                f"info {jr['before_info']}->{jr['after_info']}{note_s}"
            )
    skipped = res.get("skipped") or []
    if skipped:
        lines.append("")
        lines.append(f"Skipped ({len(skipped)}):")
        for sk in skipped:
            lines.append(f"  - {sk['job_id']}: {sk['reason']}")
    return "\n".join(lines) + "\n"


def main(argv: Optional[list[str]] = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if raw_argv[:1] == ["codex-exec"]:
        # `ztc-wf codex-exec [--wait-sec N] -- exec ...`: the one gate to the shared ChatGPT/codex account
        # (account lock, model floor, isolation flags); stdio passes through untouched.
        from .codex_exec import run_codex_exec

        return run_codex_exec(raw_argv[1:])
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except (AttributeError, OSError):
        pass
    parser = argparse.ArgumentParser(prog="ztc-wf")
    parser.add_argument("--state-dir", default=None)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_wait = sub.add_parser("wait")
    p_wait.add_argument("job_id")
    p_wait.add_argument("--attempt", type=int, default=None,
                        help="wait until at least this attempt number reaches a terminal status")
    p_wait.add_argument("--timeout-min", type=float, default=720.0)
    p_wait.add_argument("--interval", type=float, default=5.0)
    p_wait.add_argument("--seen-alert", type=int, default=0)
    p_wait.add_argument("--return-on-park", action="store_true",
                        help="exit with code 5 and a compact summary when the job enters PARKED")
    p_supervise = sub.add_parser("supervise")
    p_supervise.add_argument("job_id")
    p_supervise.add_argument(
        "action_pos",
        nargs="?",
        choices=("wait", "set_stall", "nudge", "cancel", "unpark", "continue"),
        default=None,
    )
    p_supervise.add_argument(
        "--action",
        dest="action_opt",
        choices=("wait", "set_stall", "nudge", "cancel", "unpark", "continue"),
        default=None,
    )
    p_supervise.add_argument("--minutes", type=float, default=30.0)
    p_supervise.add_argument("--note", default=None)
    p_supervise.add_argument("--message", default=None)
    p_supervise.add_argument("--message-file", dest="message_file", default=None)
    p_supervise.add_argument(
        "--model", default=None,
        help=("continue only: model id. A model of the other engine (GPT via codex <-> Gemini via agy) moves the "
              "job to that engine with a handover note; also accepted on a job parked in a quota wait."),
    )
    p_supervise.add_argument("--allow-scope-overlap", dest="allow_scope_overlap", action="store_true")
    p_supervise.add_argument("--alert", dest="alert_id", type=int, default=None)
    p_status = sub.add_parser("status")
    p_status.add_argument("job_id")
    p_list = sub.add_parser("list")
    p_list.add_argument("--limit", type=int, default=10)
    p_list.add_argument("--active", action="store_true")
    p_cancel = sub.add_parser("cancel")
    p_cancel.add_argument("job_id")
    p_cancel.add_argument("--reason", default="cancelled_from_cli")
    p_resolve = sub.add_parser("resolve")
    p_resolve.add_argument("job_id")
    p_resolve.add_argument("--note", default="")
    p_audit = sub.add_parser("audit")
    p_audit.add_argument("job_id")
    p_audit.add_argument("--reverify", action="store_true", help="re-run the cross-checks now (servers too)")
    p_audit.add_argument("--max-bytes", type=int, default=16000)
    p_read = sub.add_parser("read", help="read full_result, logs, prompt, stream_tail, or artifacts/* safely")
    p_read.add_argument("job_id")
    p_read.add_argument(
        "--target", default="full_result",
        help="full_result | status | prompt | runner_log | stderr | stream_tail | list_artifacts | artifacts/<relpath>",
    )
    p_read.add_argument("--offset", type=int, default=0, help="UTF-8 byte offset (default 0)")
    p_read.add_argument("--max-bytes", type=int, default=16000, help="max bytes to return (256-32000)")
    p_read.add_argument("--json", dest="as_json", action="store_true", help="emit JSON envelope instead of raw text")
    p_origins = sub.add_parser("origins")
    p_origins.add_argument("--backfill", action="store_true",
                           help="fill missing claude_session by streaming Claude transcripts")
    p_flag_fp = sub.add_parser("flag-fp")
    p_flag_fp.add_argument("job_id")
    p_flag_fp.add_argument("code")
    p_flag_fp.add_argument("--note", default="")
    p_flag_stats = sub.add_parser("flag-stats")
    p_flag_stats.add_argument("--json", dest="as_json", action="store_true")
    p_reverify = sub.add_parser(
        "reverify",
        help="re-run verification with current code + rules on ended jobs (preserves verification_history)",
    )
    p_reverify.add_argument("job_ids", nargs="*", help="ended job ID(s) to re-verify")
    p_reverify.add_argument("--since", default=None, help="re-verify ended jobs on/after YYYY-MM-DD (UTC)")
    p_reverify.add_argument("--workspace", default=None, help="scan <workspace>/.workfusion/jobs/ directly")
    p_reverify.add_argument("--codes", default=None, help="comma-separated flag codes to filter target jobs")
    p_reverify.add_argument("--dry-run", dest="dry_run", action="store_true",
                            help="print before/after counts without writing any files")
    p_reverify.add_argument("--remote", action="store_true",
                            help="re-run live remote SSH probes (default: offline stream/report + carried-forward remote probes)")
    p_reverify.add_argument("--json", dest="as_json", action="store_true")
    p_gpu = sub.add_parser("gpu")
    p_gpu.add_argument("--host", default=None, help="override default SSH host (must be in allowed hosts)")
    p_gpu.add_argument("--timeout", type=float, default=15.0)
    p_gpu.add_argument("--json", dest="as_json", action="store_true")
    p_digest = sub.add_parser("digest")
    p_digest.add_argument("--all", dest="scope_all", action="store_true",
                          help="include jobs from all Claude conversations (bucket '_all')")
    p_digest.add_argument("--no-mark", dest="no_mark", action="store_true",
                          help="do not mark returned finished jobs as seen")
    p_digest.add_argument("--no-running", dest="no_running", action="store_true",
                          help="omit active QUEUED/RUNNING/PARKED jobs")
    p_digest.add_argument("--max-bytes", type=int, default=4000)
    p_recover = sub.add_parser("recover", help="respawn dead runners for PARKED jobs")
    p_notes = sub.add_parser("notes", help="list, accept, or reject workspace notes inbox suggestions")
    p_notes.add_argument("--workspace", default=None, help="workspace directory (default: ZTC_WF_DEFAULT_WORKSPACE or cwd)")
    p_notes_grp = p_notes.add_mutually_exclusive_group()
    p_notes_grp.add_argument("--accept", nargs="+", metavar="ID", default=None,
                             help="append accepted note id(s) under '## Learned facts' and remove from inbox")
    p_notes_grp.add_argument("--reject", nargs="+", metavar="ID", default=None,
                             help="remove rejected note id(s) from inbox")
    p_notes_grp.add_argument("--clear-ids", nargs="+", metavar="ID", default=None,
                             help="remove note id(s) from inbox (alias for --reject)")
    p_notes.add_argument("--to", dest="target", default=None,
                         help="target file for --accept (default: <workspace>/GEMINI.md)")
    p_notes.add_argument("--json", dest="as_json", action="store_true")
    p_ws = sub.add_parser("workstreams", help="overview, view, or rebuild zero-token workstream summary files")
    p_ws.add_argument("key", nargs="?", default=None, help="optional session_key to print full bounded file")
    p_ws.add_argument("--since-days", type=float, default=7.0,
                      help="recency filter in days for overview (default 7; 0 = all)")
    p_ws.add_argument("--max-bytes", type=int, default=4000)
    p_ws.add_argument("--rebuild", action="store_true",
                      help="regenerate all workstream files from existing indexed job dirs")
    p_ws.add_argument("--json", dest="as_json", action="store_true")
    p_servers = sub.add_parser("servers", help="list live MCP servers and compare versions against on-disk code")
    p_servers.add_argument("--all", dest="include_dead", action="store_true",
                           help="also include dead unpruned heartbeat files")
    p_servers.add_argument("--json", dest="as_json", action="store_true")

    # ---- Google Colab supplementary GPU backend CLI (`ztc-wf colab ...`)
    p_colab = sub.add_parser("colab", help="manage owned Google Colab runtimes and zero-PC-disk data streams")
    c_sub = p_colab.add_subparsers(dest="colab_cmd", required=True)

    pc_new = c_sub.add_parser("new", help="allocate an owned wf-<short>-<n> Colab runtime (enforces budget/caps)")
    pc_acc = pc_new.add_mutually_exclusive_group()
    pc_acc.add_argument("--gpu", default=None, help="GPU accelerator (e.g. T4, L4, G4, A100, H100; default T4)")
    pc_acc.add_argument("--tpu", default=None, help="TPU accelerator (e.g. v5e1, v6e1)")
    pc_acc.add_argument("--cpu", action="store_true", help="CPU-only runtime (must be in ZTC_WF_COLAB_ALLOWED)")
    pc_new.add_argument("--high-mem", action="store_true", dest="high_mem")
    pc_new.add_argument("--timeout", type=float, default=180.0)
    pc_new.add_argument("--job-id", default=None)
    pc_new.add_argument("--json", dest="as_json", action="store_true")

    pc_exec = c_sub.add_parser("exec", help="execute Python code or file on an owned Colab runtime")
    pc_exec.add_argument("-s", "--session", required=True)
    pc_ex_src = pc_exec.add_mutually_exclusive_group()
    pc_ex_src.add_argument("-f", "--file", default=None)
    pc_ex_src.add_argument("-c", "--code", default=None)
    pc_exec.add_argument("--timeout", type=float, default=60.0, help="idle timeout in seconds (0 = unlimited idle)")
    pc_exec.add_argument("--wall-timeout", type=float, default=None, help="hard wall-clock timeout in seconds")
    pc_exec.add_argument("--env", action="append", default=None, help="KEY=VALUE (repeatable; secret-like keys blocked)")
    pc_exec.add_argument("--job-id", default=None)
    pc_exec.add_argument("--json", dest="as_json", action="store_true")

    pc_up = c_sub.add_parser("upload", help="upload a local file (e.g. script) to an owned Colab runtime")
    pc_up.add_argument("-s", "--session", required=True)
    pc_up.add_argument("local_path")
    pc_up.add_argument("remote_path")
    pc_up.add_argument("--timeout", type=float, default=300.0)
    pc_up.add_argument("--job-id", default=None)
    pc_up.add_argument("--json", dest="as_json", action="store_true")

    pc_dl = c_sub.add_parser("download", help="download a small file from an owned Colab runtime")
    pc_dl.add_argument("-s", "--session", required=True)
    pc_dl.add_argument("remote_path")
    pc_dl.add_argument("local_path")
    pc_dl.add_argument("--max-mb", type=float, default=DEFAULT_DOWNLOAD_MAX_MB)
    pc_dl.add_argument("--timeout", type=float, default=300.0)
    pc_dl.add_argument("--job-id", default=None)
    pc_dl.add_argument("--json", dest="as_json", action="store_true")

    pc_stop = c_sub.add_parser("stop", help="stop an owned wf-... Colab runtime and confirm removal on server")
    pc_stop.add_argument("-s", "--session", required=True)
    pc_stop.add_argument("--reason", default="requested")
    pc_stop.add_argument("--timeout", type=float, default=40.0)
    pc_stop.add_argument("--job-id", default=None)
    pc_stop.add_argument("--json", dest="as_json", action="store_true")

    pc_list = c_sub.add_parser("list", help="list tracked and live Colab runtimes")
    pc_list.add_argument("--no-live", dest="no_live", action="store_true", help="skip calling `colab sessions`")
    pc_list.add_argument("--all", dest="include_stopped", action="store_true", help="include stopped/failed records")
    pc_list.add_argument("--job-id", default=None)
    pc_list.add_argument("--json", dest="as_json", action="store_true")

    pc_usage = c_sub.add_parser("usage", help="show Colab CU balance, burn rate, and daily/job budget spend")
    pc_usage.add_argument("--job-id", default=None)
    pc_usage.add_argument("--json", dest="as_json", action="store_true")

    pc_push = c_sub.add_parser("push", help="stream server -> Colab (dereferences symlinks by default; zero PC disk)")
    pc_push.add_argument("--host", required=True)
    pc_push.add_argument("--src", required=True)
    pc_push.add_argument("-s", "--session", required=True)
    pc_push.add_argument("--dst", required=True)
    pc_push.add_argument(
        "--via",
        choices=("auto", "drive", "direct"),
        default="auto",
        help=(
            "auto (Drive cache on Colab login account when >32 MiB), drive (Colab login account ztc-wf-cache; "
            "for large datasets prefer dedicated data Drive via `fetch --drive`), or direct (Jupyter PUT)"
        ),
    )
    pc_push.add_argument(
        "--no-dereference",
        action="store_true",
        help="preserve safe relative intra-tree symlinks instead of dereferencing (default dereferences symlinks)",
    )
    pc_push.add_argument("--chunk-mb", type=float, default=DEFAULT_STREAM_CHUNK_BYTES / 1_048_576.0)
    pc_push.add_argument("--timeout", type=float, default=600.0)
    pc_push.add_argument("--job-id", default=None)
    pc_push.add_argument("--json", dest="as_json", action="store_true")

    pc_fetch = c_sub.add_parser(
        "fetch",
        help="fetch a dataset/file from the dedicated Data Drive (--drive, default wfdrive) or Colab login-account cache (--key/--name)",
    )
    pc_fetch.add_argument("-s", "--session", required=True)
    pc_fetch_sel = pc_fetch.add_mutually_exclusive_group(required=True)
    pc_fetch_sel.add_argument(
        "--drive",
        default=None,
        help="path under ZTC_WF_DATA_DRIVE_REMOTE (default wfdrive), e.g. ztc-datasets/my_ds/part.tar or folder",
    )
    pc_fetch_sel.add_argument("--key", default=None, help="Colab login-account cache manifest SHA-256 key (full or >=8-char prefix)")
    pc_fetch_sel.add_argument("--name", default=None, help="Colab login-account cache alias set with `cache put --name`")
    pc_fetch.add_argument("--dst", required=True, help="destination dir on Colab (/content/... or /tmp/...)")
    pc_fetch.add_argument(
        "--map",
        action="append",
        default=None,
        dest="tar_map",
        help="repeatable <tarname>=<dir> mapping when fetching --drive tars (default extracts each tar to <dst>/<stem>/)",
    )
    pc_fetch.add_argument(
        "--overwrite",
        action="store_true",
        help="replace existing target dir(s) on Colab when using `fetch --drive` (refused by default)",
    )
    pc_fetch.add_argument("--timeout", type=float, default=None, help="timeout in seconds (default: 1800 for --drive, 600 for cache)")
    pc_fetch.add_argument("--no-verify", action="store_true", help="skip post-extract manifest hash for cache fetch (tar SHA still checked)")
    pc_fetch.add_argument("--job-id", default=None)
    pc_fetch.add_argument("--json", dest="as_json", action="store_true")

    register_drive_cli(c_sub)

    pc_cache = c_sub.add_parser(
        "cache",
        help="manage Google Drive cache on the Colab login account (ztc-wf-cache; for large datasets prefer dedicated data Drive `fetch --drive`)",
    )
    cc_sub = pc_cache.add_subparsers(dest="cache_cmd", required=True)

    pcc_put = cc_sub.add_parser(
        "put",
        help="stream SSH server dir into the Colab login account's Google Drive cache (ztc-wf-cache; dereferences symlinks by default; for dedicated data Drive use `drive-push` + `fetch --drive`)",
    )
    pcc_put.add_argument("--host", required=True)
    pcc_put.add_argument("--src", required=True)
    pcc_put.add_argument("--name", default=None, help="optional alias (must be unique per content key)")
    pcc_put.add_argument(
        "--no-dereference",
        action="store_true",
        help="preserve safe relative intra-tree symlinks instead of dereferencing (default dereferences symlinks)",
    )
    pcc_put.add_argument("--chunk-mb", type=float, default=DEFAULT_DRIVE_CHUNK_BYTES / 1_048_576.0)
    pcc_put.add_argument("--timeout", type=float, default=3600.0)
    pcc_put.add_argument("--job-id", default=None)
    pcc_put.add_argument("--json", dest="as_json", action="store_true")

    pcc_list = cc_sub.add_parser("list", help="list Google Drive cache entries (and cap usage)")
    pcc_list.add_argument("--sync", action="store_true", help="rebuild/sync local index from Drive appProperties")
    pcc_list.add_argument("--include-ephemeral", action="store_true")
    pcc_list.add_argument("--job-id", default=None)
    pcc_list.add_argument("--json", dest="as_json", action="store_true")

    pcc_rm = cc_sub.add_parser("rm", help="delete a ztc-workfusion Google Drive cache entry by key, prefix, or name")
    pcc_rm.add_argument("target")
    pcc_rm.add_argument("--job-id", default=None)
    pcc_rm.add_argument("--json", dest="as_json", action="store_true")

    pcc_verify = cc_sub.add_parser("verify", help="verify live Drive metadata, MD5, size, and local HMAC (0 bytes downloaded)")
    pcc_verify.add_argument("target")
    pcc_verify.add_argument("--job-id", default=None)
    pcc_verify.add_argument("--json", dest="as_json", action="store_true")

    pcc_gc = cc_sub.add_parser("gc", help="remove stale incomplete (>24h) and terminal-job ephemeral cache files")
    pcc_gc.add_argument("--max-age-hours", type=float, default=24.0)
    pcc_gc.add_argument("--json", dest="as_json", action="store_true")

    pc_pull = c_sub.add_parser("pull", help="stream Colab -> PC RAM -> server (zero PC disk, write_scope + SHA-256)")
    pc_pull.add_argument("-s", "--session", required=True)
    pc_pull.add_argument("--src", required=True)
    pc_pull.add_argument("--host", required=True)
    pc_pull.add_argument("--dst", required=True)
    pc_pull.add_argument("--chunk-mb", type=float, default=DEFAULT_STREAM_CHUNK_BYTES / 1_048_576.0)
    pc_pull.add_argument("--overwrite", action="store_true")
    pc_pull.add_argument("--timeout", type=float, default=600.0)
    pc_pull.add_argument("--job-id", default=None)
    pc_pull.add_argument("--json", dest="as_json", action="store_true")

    pc_status = c_sub.add_parser("status", help="display or refresh <state_dir>/colab_status.json")
    pc_status.add_argument("--refresh", action="store_true")
    pc_status.add_argument("--json", dest="as_json", action="store_true")

    pc_reap = c_sub.add_parser("reap", help="run zero-token orphan/budget/idle reconciliation once")
    pc_reap.add_argument("--json", dest="as_json", action="store_true")

    # also accept --state-dir after the subcommand
    for p in (p_wait, p_supervise, p_status, p_list, p_cancel, p_resolve, p_audit, p_read, p_origins,
              p_flag_fp, p_flag_stats, p_reverify, p_gpu, p_digest, p_recover, p_notes, p_ws, p_servers,
              p_colab, pc_new, pc_exec, pc_up, pc_dl, pc_stop, pc_list, pc_usage, pc_push,
              pc_fetch, pc_cache, pcc_put, pcc_list, pcc_rm, pcc_verify, pcc_gc,
              pc_pull, pc_status, pc_reap):
        p.add_argument("--state-dir", dest="state_dir_sub", default=None)
    args = parser.parse_args(argv)

    config = WorkfusionConfig.from_env()
    state_dir = getattr(args, "state_dir_sub", None) or args.state_dir
    if state_dir:
        config = dataclasses.replace(config, state_dir=Path(state_dir))
    mgr = JobManager(config)

    if args.cmd == "wait":
        min_attempt: Optional[int] = args.attempt
        if min_attempt is not None and min_attempt < 1:
            err_msg = f"--attempt must be >= 1, got {min_attempt}."
            sys.stderr.write(err_msg + "\n")
            _print({"job_id": args.job_id, "error": err_msg})
            return 2
        active_remaining_s = max(0.0, float(args.timeout_min) * 60.0)
        max_park_s = float(MAX_PARK_HOURS) * 3600.0 + 300.0
        prev_mono = time.monotonic()
        seen_alert = max(0, int(args.seen_alert))
        reopen_grace_deadline: Optional[float] = None
        while True:
            terminal, payload = mgr.snapshot(args.job_id)
            if terminal:
                if "error" in payload and "status" not in payload:
                    _print(payload)
                    return 2
                cur_att = int(payload.get("attempt") or 1)
                if min_attempt is not None and cur_att < min_attempt:
                    jfiles = mgr._files(args.job_id)
                    cstate = read_json(jfiles.continue_state, default=None) if jfiles is not None else None
                    reopen_pending = (
                        isinstance(cstate, dict)
                        and cstate.get("active") is True
                        and int(cstate.get("attempt") or 0) >= min_attempt
                    )
                    if reopen_pending:
                        now_m = time.monotonic()
                        if reopen_grace_deadline is None:
                            reopen_grace_deadline = now_m + 5.0
                        if now_m < reopen_grace_deadline:
                            time.sleep(0.1)
                            continue
                    err_msg = (
                        f"Job '{args.job_id}' is terminal at attempt {cur_att} "
                        f"(< requested --attempt {min_attempt})."
                    )
                    sys.stderr.write(err_msg + "\n")
                    _print({
                        "job_id": args.job_id,
                        "status": payload.get("status"),
                        "attempt": cur_att,
                        "error": err_msg,
                    })
                    return 2
                _print(payload)
                return 0
            now_mono = time.monotonic()
            dt = max(0.0, now_mono - prev_mono)
            prev_mono = now_mono

            status_val = payload.get("status")
            is_parked = status_val == JobStatus.PARKED.value
            if is_parked and args.return_on_park:
                park_payload = mgr.parked_event_payload(args.job_id)
                if park_payload is not None:
                    _print(park_payload)
                    return 5
            if not is_parked:
                alert_payload = mgr.open_alert_payload(args.job_id, seen_alert=seen_alert)
                if alert_payload is not None:
                    _print(alert_payload)
                    return 4

            # Extend wait across active remote/quota polling while PARKED (read `until` directly from disk
            # so truncation of large status payloads never drops the hold; do NOT pause if runner is dead
            # or `wake_reason` is already latched).
            park_hold = False
            if is_parked and payload.get("runner_alive") is not False:
                until_ep = mgr.park_hold_until(args.job_id)
                if until_ep is not None and min(max_park_s, until_ep - time.time()) > 0.0:
                    park_hold = True
            if not park_hold:
                active_remaining_s -= dt
                if active_remaining_s <= 0.0:
                    if is_parked and payload.get("runner_alive") is False:
                        payload["note"] = (
                            f"wait timed out after {args.timeout_min} min; job still PARKED "
                            "(runner not alive; run 'ztc-wf recover')"
                        )
                    elif is_parked:
                        payload["note"] = f"wait timed out after {args.timeout_min} min; job still PARKED"
                    else:
                        payload["note"] = f"wait timed out after {args.timeout_min} min; job still running"
                    _print(truncate_json_payload(payload, config.max_return_bytes))
                    return 3
            time.sleep(max(0.2, args.interval))
    if args.cmd == "supervise":
        if args.action_pos and args.action_opt and args.action_pos != args.action_opt:
            err_msg = f"Conflicting actions: positional '{args.action_pos}' vs --action '{args.action_opt}'."
            sys.stderr.write(err_msg + "\n")
            _print({"job_id": args.job_id, "error": err_msg})
            return 2
        chosen_action = args.action_opt or args.action_pos
        if not chosen_action:
            err_msg = "supervise requires an action (positional or --action: wait, set_stall, nudge, cancel, unpark, continue)."
            sys.stderr.write(err_msg + "\n")
            _print({"job_id": args.job_id, "error": err_msg})
            return 2
        ok, payload = asyncio.run(mgr.supervise_task(
            args.job_id,
            action=chosen_action,
            minutes=args.minutes,
            note=args.note,
            message=args.message,
            by="coordinator",
            alert_id=args.alert_id,
            message_file=args.message_file,
            model=args.model,
            allow_scope_overlap=bool(args.allow_scope_overlap),
            restrict_message_file=False,
        ))
        if ok:
            _print(payload)
            return 0
        sys.stderr.write(str(payload.get("error") or "Cannot supervise job.") + "\n")
        _print(payload)
        return 2
    if args.cmd == "status":
        terminal, payload = mgr.snapshot(args.job_id)
        _print(payload)
        return 2 if "error" in payload and "status" not in payload else 0
    if args.cmd == "list":
        _print(mgr.list_jobs(limit=args.limit, active_only=args.active))
        return 0
    if args.cmd == "cancel":
        _print(asyncio.run(mgr.cancel_task(args.job_id, reason=args.reason)))
        return 0
    if args.cmd == "resolve":
        ok, payload = mgr.resolve_job(args.job_id, note=args.note, by="coordinator")
        if ok:
            _print(payload)
            return 0
        sys.stderr.write(str(payload.get("error") or "Cannot resolve job.") + "\n")
        _print(payload)
        return 2
    if args.cmd == "audit":
        a = mgr.audit(args.job_id, reverify=args.reverify)
        sys.stdout.write(format_audit(a, max(2000, args.max_bytes)))
        return 2 if a.get("error") else 0
    if args.cmd == "origins":
        for row in mgr.list_origins(backfill=args.backfill):
            jid = row["job_id"]
            sid = row.get("session_id")
            title = row.get("title")
            if sid:
                clean_title = " ".join(str(title).split()) if isinstance(title, str) and title.strip() else ""
                label = f"{sid} | {clean_title}" if clean_title else str(sid)
                sys.stdout.write(f"{jid} -> {label}\n")
            else:
                sys.stdout.write(f"{jid} -> (none)\n")
        sys.stdout.flush()
        return 0
    if args.cmd == "flag-fp":
        ok, payload = mgr.record_flag_fp(args.job_id, args.code, note=args.note, by="coordinator")
        if ok:
            _print(payload)
            return 0
        sys.stderr.write(str(payload.get("error") or "Cannot record flag verdict.") + "\n")
        _print(payload)
        return 2
    if args.cmd == "flag-stats":
        stats = mgr.flag_stats()
        if args.as_json:
            _print(stats)
            return 0
        rows = stats["codes"]
        sys.stdout.write(f"Flag statistics ({stats['jobs_scanned']} job(s) scanned):\n")
        if not rows:
            sys.stdout.write("  (no verification flags recorded)\n")
            sys.stdout.flush()
            return 0
        w = max(4, max(len(r["code"]) for r in rows))
        sys.stdout.write(f"{'CODE':<{w}}  {'SEVERITY':<8}  {'COUNT':>5}  {'JOBS':>4}  {'FP':>4}  {'FP_RATE':>7}\n")
        for r in rows:
            rate_s = f"{r['fp_rate'] * 100:.1f}%" if r["fp_rate"] is not None else "-"
            sys.stdout.write(
                f"{r['code']:<{w}}  {r['severity']:<8}  {r['count']:>5}  {r['jobs']:>4}  {r['fp']:>4}  {rate_s:>7}\n"
            )
        sys.stdout.flush()
        return 0
    if args.cmd == "reverify":
        code_list = [args.codes] if args.codes else None
        try:
            res = mgr.reverify_jobs(
                job_ids=args.job_ids,
                since=args.since,
                workspace_dir=args.workspace,
                codes=code_list,
                dry_run=bool(args.dry_run),
                remote=bool(args.remote),
            )
        except ValueError as exc:
            sys.stderr.write(str(exc) + "\n")
            if args.as_json:
                _print({"error": str(exc)})
            return 2
        if args.as_json:
            _print(res)
        else:
            sys.stdout.write(format_reverify_report(res))
            sys.stdout.flush()
        return 0
    if args.cmd == "gpu":
        ok, payload = mgr.probe_gpu_now(host=args.host, timeout=max(2.0, float(args.timeout)))
        if "probed_at" not in payload:
            sys.stderr.write(str(payload.get("error") or "Cannot probe GPU status.") + "\n")
            if args.as_json:
                _print(payload)
            return 2
        if args.as_json:
            _print(payload)
        else:
            sys.stdout.write(format_gpu_table(payload))
            sys.stdout.flush()
        return 0 if ok else 1
    if args.cmd == "digest":
        text = mgr.digest(
            scope="all" if args.scope_all else "this_session",
            include_running=not args.no_running,
            mark_seen=not args.no_mark,
            max_bytes=args.max_bytes,
        )
        sys.stdout.write(text)
        sys.stdout.flush()
        return 0
    if args.cmd == "recover":
        _print(mgr.recover_parked_jobs())
        return 0
    if args.cmd == "notes":
        ws_arg = args.workspace or config.default_workspace or str(Path.cwd())
        if args.target and not args.accept:
            err_msg = "--to is only valid together with --accept."
            sys.stderr.write(err_msg + "\n")
            if args.as_json:
                _print({"error": err_msg})
            return 2
        if args.accept:
            ok, payload = mgr.notes_action(action="accept", ids=args.accept, workspace_dir=ws_arg, target=args.target)
        elif args.reject or args.clear_ids:
            ok, payload = mgr.notes_action(
                action="reject", ids=args.reject or args.clear_ids, workspace_dir=ws_arg,
            )
        else:
            ok, payload = mgr.notes_action(action="list", workspace_dir=ws_arg)
            if ok and not args.as_json:
                sys.stdout.write(format_notes_list(payload["notes"], Path(payload["inbox_file"])))
                sys.stdout.flush()
                return 0
        if ok:
            _print(payload)
            return 0
        sys.stderr.write(str(payload.get("error") or "Notes command failed.") + "\n")
        _print(payload)
        return 2
    if args.cmd == "workstreams":
        if args.rebuild:
            summary = mgr.rebuild_workstreams()
            if not args.key:
                _print(summary)
                return 0
        try:
            ok, text, data = mgr.workstreams_view(
                key=args.key,
                since_days=args.since_days,
                max_bytes=args.max_bytes,
            )
        except ValueError as exc:
            sys.stderr.write(str(exc) + "\n")
            if args.as_json:
                _print({"error": str(exc)})
            return 2
        if not ok:
            sys.stderr.write(text + "\n")
            if args.as_json:
                _print({"error": text})
            return 2
        if args.as_json:
            _print(data if data is not None else {"text": text})
        else:
            sys.stdout.write(text)
            sys.stdout.flush()
        return 0
    if args.cmd == "servers":
        info = mgr.list_servers(include_dead=args.include_dead)
        if args.as_json:
            _print(info)
        else:
            sys.stdout.write(format_servers_table(info))
            sys.stdout.flush()
        return 0
    if args.cmd == "read":
        ok, pay = mgr.read_artifact(
            args.job_id,
            target=args.target,
            offset_bytes=args.offset,
            max_bytes=args.max_bytes,
        )
        if not ok:
            if args.as_json:
                _print(pay)
            else:
                sys.stderr.write(str(pay.get("error") or "read failed") + "\n")
            return 2
        if args.as_json or args.target == "list_artifacts":
            _print(pay)
        else:
            sys.stdout.write(str(pay.get("content") or ""))
            if not str(pay.get("content") or "").endswith("\n"):
                sys.stdout.write("\n")
            sys.stdout.flush()
        return 0
    if args.cmd == "colab":
        return _handle_colab_cli(args, config, mgr)
    return 1


def _restore_cli_remote_path(raw: str) -> str:
    restored, note = restore_msys_posix_path(raw)
    if note:
        sys.stderr.write(f"[ztc-wf] {note}\n")
        sys.stderr.flush()
    return restored


def _restore_cli_tar_map(items: Optional[list[str]]) -> list[str]:
    out: list[str] = []
    for entry in items or ():
        if "=" not in entry:
            out.append(entry)
            continue
        idx = entry.find(".tar=")
        if idx != -1:
            k, v = entry[: idx + 4], entry[idx + 5 :]
        else:
            k, v = entry.split("=", 1)
        out.append(f"{k}={_restore_cli_remote_path(v)}")
    return out


def _handle_colab_cli(args: argparse.Namespace, config: WorkfusionConfig, mgr: JobManager) -> int:
    subcmd = args.colab_cmd
    as_json = bool(getattr(args, "as_json", False))
    try:
        if subcmd == "status":
            if args.refresh:
                _, rec = poll_colab_status_if_stale(
                    config, force=True, recover_parked_fn=mgr.recover_parked_jobs
                )
            else:
                rec = read_colab_status(config.colab_status_file)
                if rec is None:
                    _, rec = poll_colab_status_if_stale(
                        config, force=True, recover_parked_fn=mgr.recover_parked_jobs
                    )
            assert rec is not None
            if as_json:
                _print(rec)
            else:
                sys.stdout.write(format_colab_status_table(rec))
                sys.stdout.flush()
            return 0 if rec.get("ok") else 1

        if subcmd == "reap":
            ctx = resolve_caller_context(config, require_job=False)
            if ctx.is_worker:
                raise ColabPolicyError("Refused: worker jobs cannot invoke global `colab reap`.")
            res = reconcile_and_reap(config, recover_parked_fn=mgr.recover_parked_jobs)
            out = {
                "ok": not bool(res["orphan_suspects"]),
                "reaped": res["reaped"],
                "pending": res["pending"],
                "orphan_suspects": res["orphan_suspects"],
                "active": res["active_rows"],
                "daily_spent_cu": res["daily_spent_cu"],
            }
            if res["non_wf_warning"]:
                out["warning"] = res["non_wf_warning"]
            _print(out)
            return 0 if out["ok"] else 1

        req_jid = getattr(args, "job_id", None)
        need_job = subcmd in ("new", "pull")
        ctx = resolve_caller_context(config, requested_job_id=req_jid, require_job=need_job)

        if subcmd == "new":
            if args.cpu:
                accel = "CPU"
            elif args.tpu:
                accel = str(args.tpu).upper()
            elif args.gpu:
                accel = str(args.gpu).upper()
            else:
                accel = "T4"
            res = create_runtime(
                config, ctx, accelerator=accel, high_mem=bool(args.high_mem), timeout=float(args.timeout)
            )
            _print(res)
            return 0

        if subcmd == "exec":
            code = args.code
            fpath = args.file
            if code is None and fpath is None:
                if sys.stdin is not None and not sys.stdin.isatty():
                    code = sys.stdin.read()
                else:
                    raise ColabPolicyError("No code provided: pass -f FILE, -c CODE, or pipe stdin.")
            ex = exec_on_runtime(
                config, ctx, args.session,
                code=code, file=fpath, timeout=float(args.timeout),
                wall_timeout=args.wall_timeout, env=args.env,
            )
            if as_json:
                _print({
                    "ok": ex.returncode == 0,
                    "session": args.session,
                    "returncode": ex.returncode,
                    "timed_out": ex.timed_out,
                    "interrupted": ex.interrupted,
                    "truncated": ex.truncated,
                    "stdout": ex.stdout,
                    "stderr": ex.stderr,
                })
            else:
                if ex.stdout:
                    sys.stdout.write(ex.stdout)
                    if not ex.stdout.endswith("\n"):
                        sys.stdout.write("\n")
                    sys.stdout.flush()
                if ex.stderr:
                    sys.stderr.write(ex.stderr)
                    if not ex.stderr.endswith("\n"):
                        sys.stderr.write("\n")
                    sys.stderr.flush()
            return 0 if ex.returncode == 0 else ex.returncode

        if subcmd == "upload":
            res = upload_to_runtime(
                config, ctx, args.session, args.local_path, _restore_cli_remote_path(args.remote_path), timeout=float(args.timeout)
            )
            _print(res)
            return 0 if res.get("ok") else 1

        if subcmd == "download":
            res = download_from_runtime(
                config, ctx, args.session, _restore_cli_remote_path(args.remote_path), args.local_path,
                max_mb=float(args.max_mb), timeout=float(args.timeout),
            )
            _print(res)
            return 0 if res.get("ok") else 1

        if subcmd == "stop":
            res = stop_runtime(
                config, ctx, args.session, reason=str(args.reason), timeout=float(args.timeout)
            )
            _print(res)
            return 0 if res.get("ok") else 1

        if subcmd == "list":
            res = list_runtimes_view(
                config, ctx, include_live=not bool(args.no_live), include_stopped=bool(args.include_stopped)
            )
            _print(res)
            return 0

        if subcmd == "usage":
            res = usage_view(config, ctx)
            _print(res)
            return 0

        if subcmd == "push":
            cbytes = int(max(0.25, float(args.chunk_mb)) * 1_048_576)
            res = push_stream(
                config, ctx,
                host=args.host,
                src=_restore_cli_remote_path(args.src),
                session=args.session,
                dst=_restore_cli_remote_path(args.dst),
                chunk_bytes=cbytes,
                timeout=float(args.timeout),
                via=str(args.via),
                dereference=not bool(args.no_dereference),
            )
            _print(res)
            return 0

        if subcmd == "fetch":
            clean_dst = _restore_cli_remote_path(args.dst)
            if args.drive is not None:
                eff_to = float(args.timeout) if args.timeout is not None else 1800.0
                clean_drive = _restore_cli_remote_path(str(args.drive)).lstrip("/")
                res = drive_fetch_to_runtime(
                    config, ctx,
                    session=args.session,
                    drive_path=clean_drive,
                    dst=clean_dst,
                    tar_map=_restore_cli_tar_map(args.tar_map),
                    overwrite=bool(args.overwrite),
                    timeout=eff_to,
                )
            else:
                if args.tar_map:
                    raise ColabPolicyError("--map is only supported with `fetch --drive`.")
                eff_to = float(args.timeout) if args.timeout is not None else 600.0
                res = fetch_to_runtime(
                    config, ctx,
                    session=args.session, key=args.key, name=args.name, dst=clean_dst,
                    timeout=eff_to, verify_manifest=not bool(args.no_verify),
                )
            _print(res)
            return 0 if res.get("ok") else 1

        drive_rc = handle_drive_cli(
            args, config, ctx, restore_path_fn=_restore_cli_remote_path, print_json_fn=_print
        )
        if drive_rc is not None:
            return drive_rc

        if subcmd == "cache":
            cc = args.cache_cmd
            if cc == "put":
                cbytes = int(max(0.25, float(args.chunk_mb)) * 1_048_576)
                res = cache_put(
                    config, ctx,
                    host=args.host,
                    src=_restore_cli_remote_path(args.src),
                    name=args.name,
                    chunk_bytes=cbytes,
                    dereference=not bool(args.no_dereference),
                    timeout=float(args.timeout),
                )
                _print(res)
                return 0
            if cc == "list":
                res = cache_list(
                    config, ctx,
                    sync=bool(args.sync), include_ephemeral=bool(args.include_ephemeral),
                )
                _print(res)
                return 0
            if cc == "rm":
                res = cache_rm(config, ctx, target=str(args.target))
                _print(res)
                return 0 if res.get("ok") else 1
            if cc == "verify":
                res = cache_verify(config, ctx, target=str(args.target))
                _print(res)
                return 0 if res.get("ok") else 1
            if cc == "gc":
                if ctx.is_worker:
                    raise ColabPolicyError("cache gc is a coordinator-only operation.")
                res = gc_drive_cache(
                    config, ctx, max_incomplete_age_s=max(0.0, float(args.max_age_hours)) * 3600.0,
                )
                _print(res)
                return 0
            return 1

        if subcmd == "pull":
            cbytes = int(max(0.25, float(args.chunk_mb)) * 1_048_576)
            res = pull_stream(
                config, ctx,
                session=args.session,
                src=_restore_cli_remote_path(args.src),
                host=args.host,
                dst=_restore_cli_remote_path(args.dst),
                chunk_bytes=cbytes, overwrite=bool(args.overwrite), timeout=float(args.timeout),
            )
            _print(res)
            return 0

        return 1
    except ColabPolicyError as exc:
        msg = str(exc)
        sys.stderr.write(msg + "\n")
        _print({"ok": False, "error": msg, "kind": "policy"})
        return 2
    except (ColabError, TimeoutError, OSError) as exc:
        msg = str(exc)
        sys.stderr.write(msg + "\n")
        _print({"ok": False, "error": msg, "kind": "runtime"})
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
