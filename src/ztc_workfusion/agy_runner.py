"""Pure helpers for driving unmodified `agy` in headless stream-json mode.

Event format verified against agy 1.5.21 on 2026-12-05 (tests/fixtures/agy_stream_probe.ndjson):
  {"event":"init","conversation_id":..., "init":{"model","cwd","tools","permission_mode",...}}
  {"event":"step_update","step_update":{"step_index","state":"ACTIVE|DONE|ERROR",
       "step_type":"user_input|agent_response|tool|finish","tool_name",
       "tool_info":{"name","parameters","output"|"error":{"type","message"}},"usage",...}}
  {"event":"result","result":{"conversation_id","status":"SUCCESS",...,"response",
       "structured_output","duration_seconds","num_turns","usage"}}
A failed tool call arrives as state "ERROR"; a shell command with a non-zero exit code arrives as
state "DONE" whose output starts with "Command exited with code N.".
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any, Iterable, Optional

from .config import (AGY_EXTRA_SCRUBBED_ENV_PREFIXES, WORKER_SCRUBBED_ENV_NAMES,
                     WORKER_SCRUBBED_ENV_PREFIXES)
from .engines import ENGINE_AGY, agy_model_has_effort_suffix
from .fsutil import atomic_write_json
from .models import JobStatus
from .park import (
    DEFAULT_PARK_HOURS,
    DEFAULT_POLL_SECONDS,
    MAX_PARK_HOURS,
    MAX_PARKS_PER_JOB,
    MAX_POLL_SECONDS,
    MAX_WAIT_FOR_ITEMS,
    MIN_PARK_HOURS,
    MIN_POLL_SECONDS,
    normalize_park_policy,
)
from .process_utils import kill_process_tree

_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_MCP_ROUTER_TOOLS = frozenset({"call_mcp_tool", "list_resources", "read_resource"})


def probe_agy_version(agy_argv: list[str], timeout: float = 15.0) -> tuple[bool, Optional[str], Optional[str]]:
    """Run `<agy> --version` with a bounded wait and scrubbed env. Returns (ok, version_or_none, error_or_none)."""
    cmd = list(agy_argv) + ["--version"]
    try:
        proc = subprocess.Popen(
            cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            env=build_clean_worker_env(engine=ENGINE_AGY),
            creationflags=_NO_WINDOW if os.name == "nt" else 0,
        )
    except OSError as exc:
        return False, None, str(exc)
    try:
        out, err = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        kill_process_tree(proc.pid)
        try:
            proc.communicate(timeout=5)
        except Exception:  # noqa: BLE001 - pipe held by an escaped child
            pass
        return False, None, f"timeout after {timeout}s"
    rc = proc.returncode
    if rc == 0:
        ver = out.decode("utf-8", "replace").strip()
        return True, ver or None, None
    err_text = err.decode("utf-8", "replace").strip()
    return False, None, err_text or f"exit={rc}"

# Scrubbed before spawning any worker (agy or codex): Claude Code / account-switcher settings (CLAUDE*,
# incl. CLAUDECODE=1 which makes a nested Claude Code - e.g. the ztc-fuse reviewer - refuse to start),
# cross-engine & ambient cloud/token credentials (GEMINI_*, GOOGLE_*, ZTC_FUSE_*, GITHUB_*, HF_*, AWS_*,
# OPENAI_API_KEY, CODEX_API_KEY, OPENAI_BASE_URL, ANTHROPIC_*, HUGGING_FACE_HUB_TOKEN), Colab/Drive/rclone
# config, and this package's own Python environment (so `python` in the agent's shell is not the venv).
SCRUBBED_ENV_PREFIXES: tuple[str, ...] = WORKER_SCRUBBED_ENV_PREFIXES
SCRUBBED_ENV_NAMES: frozenset[str] = WORKER_SCRUBBED_ENV_NAMES


def _under(path: str, root: str) -> bool:
    p, r = os.path.normcase(os.path.normpath(path)), os.path.normcase(os.path.normpath(root))
    return p == r or p.startswith(r.rstrip("\\/") + os.sep)


def build_clean_worker_env(
    base_env: Optional[dict[str, str]] = None,
    *,
    engine: Optional[str] = None,
) -> dict[str, str]:
    """Strip cross-engine secrets and host session vars before spawning a worker.

    When `engine="agy"`, also strips all `CODEX_*` vars (including `CODEX_HOME`) so a Codex host
    never leaks its environment into Antigravity CLI or `ztc-fuse`. When `engine="codex"` or `None`,
    `CODEX_HOME` is preserved for ChatGPT login while `CODEX_THREAD_ID`, `CODEX_SANDBOX*`, `CODEX_API_KEY`,
    and all `OPENAI_*` vars are scrubbed.
    """
    source = dict(os.environ if base_env is None else base_env)
    venvs = [v for v in {source.get("VIRTUAL_ENV", ""), sys.prefix if sys.prefix != sys.base_prefix else ""} if v]
    extra_prefixes = AGY_EXTRA_SCRUBBED_ENV_PREFIXES if engine == ENGINE_AGY else ()
    prefixes = SCRUBBED_ENV_PREFIXES + extra_prefixes
    cleaned = {
        k: v for k, v in source.items()
        if not k.upper().startswith(prefixes) and k.upper() not in SCRUBBED_ENV_NAMES
    }
    for key in [k for k in cleaned if k.upper() == "PATH"]:
        parts = [p for p in cleaned[key].split(os.pathsep) if p and not any(_under(p, v) for v in venvs)]
        cleaned[key] = os.pathsep.join(parts)
    cleaned["PYTHONUTF8"] = "1"
    return cleaned


_SAFE_MCP_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")


def build_effective_agy_settings(
    base_settings_path: Optional[Path],
    job_dir: Path,
    *,
    fuse_mode: str = "auto",
    fuse_mcp_name: str = "ztc-fuse",
    extra_deny: Iterable[str] = (),
) -> Optional[Path]:
    """Return the settings JSON path to pass to `agy --settings`.

    When `fuse_mode == "off"` (or `extra_deny` is non-empty), writes a per-job `<job_dir>/agy_settings.json`
    merging `permissions.deny` rules (e.g. `mcp(ztc-fuse/*)`, enforced by agy 1.6.1+ even under
    `always-proceed`) without mutating the repository's base settings file.
    Fails closed when deny rules are required and the base settings file is missing or malformed.
    """
    deny_rules: list[str] = []
    mode = normalize_fuse_mode(fuse_mode)
    if mode == "off":
        clean_mcp = str(fuse_mcp_name or "").strip()
        if not clean_mcp or not _SAFE_MCP_NAME_RE.match(clean_mcp):
            raise ValueError(
                f"Invalid fuse_mcp_name {fuse_mcp_name!r} for permissions.deny rule "
                "(expected only letters, digits, '.', '_', '-')."
            )
        deny_rules.append(f"mcp({clean_mcp}/*)")
    for rule in extra_deny:
        rs = str(rule or "").strip()
        if rs and rs not in deny_rules:
            deny_rules.append(rs)

    base_p = Path(base_settings_path) if base_settings_path is not None else None
    if not deny_rules:
        return base_p

    out: dict[str, Any] = {}
    if base_p is not None and base_p.is_file():
        try:
            loaded = json.loads(base_p.read_text(encoding="utf-8-sig"))
            if isinstance(loaded, dict):
                out = dict(loaded)
        except (OSError, ValueError):
            out = {}

    perms = dict(out.get("permissions") or {}) if isinstance(out.get("permissions"), dict) else {}
    raw_deny = perms.get("deny")
    existing_deny = (
        [str(x) for x in raw_deny if isinstance(x, str) and x.strip()]
        if isinstance(raw_deny, list)
        else []
    )
    for r in deny_rules:
        if r not in existing_deny:
            existing_deny.append(r)
    perms["deny"] = existing_deny
    out["permissions"] = perms
    dest = Path(job_dir) / "agy_settings.json"
    atomic_write_json(dest, out)
    return dest


# --------------------------------------------------------------------------------------------
# Task brief
# --------------------------------------------------------------------------------------------

FUSE_MODES = ("auto", "required", "off")


def normalize_fuse_mode(value: Any) -> str:
    """'auto' | 'required' | 'off'; booleans map to required/off (older callers)."""
    if isinstance(value, bool):
        return "required" if value else "off"
    v = str(value or "auto").strip().lower()
    if v not in FUSE_MODES:
        raise ValueError(f"fuse_review must be one of {FUSE_MODES}, got '{value}'.")
    return v

def build_prompt_document(
    *,
    job_id: str,
    task_title: str,
    task_spec: str,
    model: str,
    job_dir: Path,
    ssh_hosts: tuple[str, ...],
    read_only: bool,
    fuse_review: str,
    fuse_review_focus: Optional[str],
    fuse_mcp_name: str,
    max_fuse_review_calls: int,
    active_guardrails: tuple[str, ...] = (),
    write_scope: Optional[Iterable[str]] = None,
    park_policy: str = "auto",
    gq_enabled: bool = True,
    brief_template: Optional[str] = None,
    brief_template_override: bool = False,
    task_body_override: Optional[str] = None,
    colab: bool = False,
    colab_budget_cu: Optional[float] = None,
    colab_daily_cu: Optional[float] = None,
    colab_max_runtimes: Optional[int] = None,
    colab_allowed: tuple[str, ...] = (),
    colab_idle_min: Optional[float] = None,
    colab_cli_prefix: Optional[str] = None,
    data_drive_remote: Optional[str] = None,
    drive_worker_write: str = "results",
    state_dir: Optional[Path] = None,
    host_client: str = "claude",
    gpu_build: bool = False,
    gpu_build_host: Optional[str] = None,
    gpu_build_root: Optional[str] = None,
    gpu_build_script: Optional[str] = None,
    gpu_build_jump_fallback: bool = True,
) -> str:
    """UTF-8 task brief written to <job_dir>/prompt.md (avoids the Windows command-line limit).

    Project-specific rules live in the workspace's GEMINI.md, which agy loads by itself.
    """
    hosts = ", ".join(f"`{h}`" for h in ssh_hosts) if ssh_hosts else "none (local-only job; no SSH host is allowed)"
    jd = (job_dir / "artifacts").as_posix()
    tmp = f"/tmp/wf_{job_id}_*"
    scope_list = [str(s).strip() for s in (write_scope or ()) if str(s).strip()]
    if read_only:
        scratch = (
            f"except inside the local artifact directory `{jd}` and server scratch files named `{tmp}`. "
            if ssh_hosts else f"except inside the local artifact directory `{jd}`. "
        )
        scope_rule = (
            "**READ-ONLY job.** Do not create, edit, move or delete any file, locally or on any server, "
            f"{scratch}"
            "Do not submit, cancel, stop or kill any job or process. Inspect, measure and report only."
        )
        scope_header = "- Write scope: (none — READ-ONLY)\n"
    elif scope_list:
        allowed_items = ", ".join(f"`{p}`" for p in scope_list)
        scratch_note = (
            f" (plus local artifact directory `{jd}` and server scratch `{tmp}`)"
            if ssh_hosts else f" (plus local artifact directory `{jd}`)"
        )
        scope_rule = (
            f"**Write scope lease.** You may create/modify/delete files only inside: {allowed_items}; "
            f"anything else is read-only{scratch_note}. "
            "Change only what the task asks for. Never delete or overwrite existing experiment outputs, "
            "datasets, checkpoints or records; write new outputs to new paths. If something old is in the "
            "way, stop and report it under `needs_decision` instead of removing it."
        )
        scope_header = f"- Write scope: {allowed_items}\n"
    else:
        scope_rule = (
            "Change only what the task asks for. Never delete or overwrite existing experiment outputs, "
            "datasets, checkpoints or records; write new outputs to new paths. If something old is in the "
            "way, stop and report it under `needs_decision` instead of removing it."
        )
        scope_header = ""
    mode = normalize_fuse_mode(fuse_review)
    focus = f" Review focus from the coordinator: {fuse_review_focus.strip()}." if (
        fuse_review_focus and fuse_review_focus.strip()) else ""
    how = (
        f"How: tool `delegate` of the `{fuse_mcp_name}` MCP server with backend \"claude\", model "
        "\"claude-opus-5-5\", timeout_sec 900. NEVER invoke `ztc-fuse` with backend \"codex\". "
        "The reviewer cannot see this job and cannot reach the server. "
        "Preferred: mode \"no-tools\", effort \"xhigh\", with everything pasted into the prompt (one billed call): "
        "goal of the code, the full diff or file (code and configs only, never data), how it will be run (gq "
        "job JSON), and what to check - formulas and losses, tensor shapes and broadcasting, gradient flow "
        "(`.detach()`, frozen parts), train/eval switches, frame/time indexing (off-by-one, causality), data "
        "splits and leakage, seeds, resource settings. If it must read several files, copy them (code only) "
        f"into `{jd}/review/` and use mode \"read-only\", cwd that folder, effort \"high\", and tell it to read "
        "all files in one batch. Ask for numbered findings with severity. A call can take up to 15 minutes; if it "
        "fails or times out, retry once with effort \"high\". Treat findings as claims: check each, fix the valid "
        "ones, and record fixed and rejected ones (with reason) in `fuse_review`."
    )
    if mode == "required":
        fuse_rule = (
            f"**Independent review REQUIRED** (at least 1, at most {max_fuse_review_calls} calls): before "
            f"launching any GPU or long job and before your final checks, get your code reviewed.{focus} {how} "
            "If the tool fails or is missing, do not launch long jobs; report it in `open_issues`."
        )
    elif mode == "auto":
        fuse_rule = (
            f"**Independent review AVAILABLE** (you decide; at most {max_fuse_review_calls} calls): use it before "
            "launching a GPU training or any job longer than about 1 GPU-hour that runs code you wrote or "
            "changed, after non-trivial edits to losses, metrics, data pipelines, evaluation or sampling code, and "
            "when the same bug survives 2 fixes. Skip it for read-only inventories, status collection and trivial "
            f"edits.{focus} {how}"
        )
    else:
        fuse_rule = f"Do not call `{fuse_mcp_name}` in this job (`fuse_review.used=false`)."

    if ssh_hosts:
        ssh_rule = (
            f"SSH only to {hosts}, always with `-o BatchMode=yes`. Never connect to any other host and never "
            "answer interactive password prompts."
        )
        shell_rule = (
            "Your terminal is Windows PowerShell. Put remote commands in single quotes, e.g. "
            f"`ssh -o BatchMode=yes {ssh_hosts[0]} 'cd /path; ls'`. For anything longer "
            "than one line or containing "
            f"single quotes, write a bash script (LF line endings) into `{jd}`, `scp` it to `{tmp}` on the "
            "server and run it with `bash`. PowerShell has no `<` redirection and expands `$var` inside double quotes."
        )
    else:
        ssh_rule = (
            "No SSH host is allowed in this job (local-only). Do not run `ssh`, `scp`, `rsync` or connect to any "
            "remote host."
        )
        shell_rule = (
            "Your terminal is Windows PowerShell. PowerShell has no `<` redirection and expands `$var` inside double "
            f"quotes; put temporary scripts in `{jd}`."
        )

    rules = [
        "You run headless: nobody can answer a question or a permission prompt. Never use ask_question / "
        "ask_permission style tools; decide the safe option yourself or list the question under `needs_decision`.",
        ssh_rule,
        shell_rule,
        scope_rule,
        "Never run blanket kills (`pkill python`, `killall`, `fuser -k`, patterns shared with other jobs). "
        "Stop only processes or queue jobs you started yourself, by exact PID or job id.",
        "Never write secrets (passwords, tokens, keys) into files, logs or the report. If a step needs "
        "sudo or a password, stop and report it under `needs_decision`.",
        "If the same error survives 3 attempts, stop. Report the exact error and your root-cause "
        "hypothesis in `open_issues`; do not keep looping.",
        "Copy numbers exactly as they appear in result files and give the source path. Never truncate "
        "fact-gathering, inventory, or test commands with `| head` / `| tail` in a way that hides counts "
        "or failures — check exact exit codes AND complete outputs. For every key number "
        "(results, metrics, counts used for decisions), include `source_file` (`<host>:/abs/path` or a local "
        "absolute path) plus exactly one locator: `json_key` (e.g. `metrics.ap50`, `rows[3].val`, or leading "
        "`[N]`/`last` for `.jsonl`), `pattern` (regex with exactly 1 capture group, optional 1-based `line`), "
        "or `csv` (`{\"row\": 0, \"col\": \"ap50\"}` or `{\"row\": {\"col\": \"arm\", \"equals\": \"base\"}, "
        "\"col\": \"ap50\"}`). Verification re-reads declared sources read-only; free-text `source` alone is "
        "still accepted but marked \"not checked\". In `changes`, do not hand-copy `md5` values: `md5` is "
        "optional (verification always computes and records the actual md5 itself) — omit `md5` or paste it "
        "verbatim from command output. Long command lines are "
        "cut short in the record the cross-check reads, so when one command prints several files, print each "
        "file's full path right before its content (`echo \"=== <full path>\"; cat <full path>`), and print "
        "the path again next to values a script extracts. Never round, "
        "estimate or invent a number. A number you calculated yourself needs `computed_by` (the script path or "
        "command you ran). If a check was not run, report it as `not_run`. Your report is cross-checked "
        "automatically against this job's tool calls and outputs"
        + (
            " and against the servers (md5 of `changes`, queue state and log of `server_jobs`, each number's value and source); "
            if (ssh_hosts or colab) else
            " (md5 of `changes`, each number's value and source); "
        )
        + "the coordinator re-reads "
        "key numbers itself. Mismatches are treated as errors, so report only what you saw. Only this job's "
        "tool outputs count: in a follow-up turn, re-read any number you report again, and count only this "
        "turn's review calls in `fuse_review.calls`.",
        (
            "Do not wait in the foreground for long jobs. Start them on the server (GPU work only through the "
            "queue named in the project rules; other work with `nohup ... &` on the server), confirm they really "
            "started (log exists, process/queue state), report their ids and log paths under `server_jobs`, and "
            "finish. Every LOCAL process you start (Start-Process, background jobs, ssh tunnels, `ssh host 'cmd &'` "
            "without nohup) is killed when this job ends."
            if (ssh_hosts or colab) else
            "Run local build, test, and verification commands thoroughly to completion before reporting. "
            "Every LOCAL background process you start (Start-Process, background jobs) is killed when this job ends."
        ),
        "Research and architectural decisions (what to run, arms, thresholds, test-set use) belong to the coordinator. If the "
        "task is ambiguous or blocked, do the safe part and list the open question under `needs_decision`.",
        f"Final answer: JSON matching the enforced schema. Keep `summary` concise (aim for <= 600 characters); "
        f"put thorough engineering rationale, edge cases checked, or walkthroughs in optional `details` or in "
        f"files inside `{jd}` (listed under `artifacts`). If you discovered a durable, "
        "reusable project fact the next engineer would otherwise have to rediscover (a path, a script's "
        "purpose, a tool quirk, an environment trap) — not experiment results or opinions — add an optional "
        "`notes_suggestions` item (`{\"topic\", \"text\", \"evidence\"}`, max 10, each `text` <= 400 chars); "
        "the runner appends them to `.workfusion/notes_inbox.md` (never edits `GEMINI.md` automatically).",
        fuse_rule,
    ]
    guard_line = (
        f"- Active guardrails: {', '.join(active_guardrails)} (checked automatically after completion)\n"
        if active_guardrails else ""
    )
    policy = normalize_park_policy(park_policy, default="auto")
    if policy == "auto" and (ssh_hosts or colab):
        park_header = "- Park policy: AUTO (use `outcome: \"parked\"` instead of waiting on long remote work)\n"
        if ssh_hosts and not colab:
            example_host = ssh_hosts[0]
            gq_hint = (
                f'`{{"host": "{example_host}", "gq_ids": ["job_id_1", "job_id_2"]}}` '
                "(satisfied when every id reaches a terminal `gq` state: `done`, `failed`, or `cancelled`) or "
                if gq_enabled else ""
            )
            gq_note = "" if gq_enabled else (
                " (`ZTC_WF_GQ_ROOT` is not configured for this server, so use `path_exists` rather than `gq_ids`.)"
            )
            park_section = (
                "\n## Parking on long remote work\n\n"
                "When you have launched remote work expected to take longer than ~15 minutes and nothing useful "
                "is left to do before it ends, do **NOT** wait in foreground loops (`gq wait`, `sleep`, repeated "
                "polling). Instead, end this turn cleanly with `outcome: \"parked\"`, a valid `park` object, and "
                "everything done so far in the report (`changes`, `server_jobs`, `checks`, `numbers`, `artifacts`, "
                "`fuse_review`). The runner frees the concurrency slot while keeping your session locked, polls "
                "the remote conditions read-only over SSH, and automatically resumes **this same conversation** "
                "with your `resume_prompt` plus each condition's observed final state (including `gq` exit code "
                "and log path when available, or a timeout notice if `max_hours` expires).\n\n"
                f"- `wait_for` (1–{MAX_WAIT_FOR_ITEMS} total conditions; each item has `host` in your allowed "
                f"ssh_hosts and **either** `gq_ids` or `path_exists`, never both): {gq_hint}"
                f'`{{"host": "{example_host}", "path_exists": "/abs/path/to/done.sentinel"}}` '
                f"(prefer an atomic sentinel file written at job completion, because file existence alone does "
                f"not mean writing finished).{gq_note}\n"
                "- `resume_prompt`: concise instructions for what to inspect and finish after wake-up.\n"
                f"- `max_hours` (optional, `{MIN_PARK_HOURS}`–`{MAX_PARK_HOURS}`, default `{int(DEFAULT_PARK_HOURS)}`) "
                f"and `poll_seconds` (optional, `{MIN_POLL_SECONDS}`–`{MAX_POLL_SECONDS}`, default `{DEFAULT_POLL_SECONDS}`).\n"
                f"- **Never park on local processes** (every local process dies when your turn exits). "
                f"Max {MAX_PARKS_PER_JOB} parks per job (the {MAX_PARKS_PER_JOB + 1}th request ends as `partial` "
                "with a blocking flag). If the task asks only to submit remote work and stop without follow-up, "
                "finish with `outcome: \"success\"` instead of `\"parked\"`.\n"
            )
        else:
            ssh_part = ""
            if ssh_hosts:
                example_host = ssh_hosts[0]
                gq_hint = (
                    f'`{{"host": "{example_host}", "gq_ids": ["job_id_1", "job_id_2"]}}` or '
                    if gq_enabled else ""
                )
                ssh_part = (
                    f"SSH item ({gq_hint}"
                    f'`{{"host": "{example_host}", "path_exists": "/abs/path/to/done.sentinel"}}`), OR '
                )
            park_section = (
                "\n## Parking on long remote work\n\n"
                "When you have launched remote work (SSH server or detached Colab training) expected to take longer "
                "than ~15 minutes and nothing useful is left to do before it ends, do **NOT** wait in foreground loops "
                "(`gq wait`, `sleep`, repeated polling). Instead, end this turn cleanly with `outcome: \"parked\"`, "
                "a valid `park` object, and everything done so far in the report. The runner frees the concurrency slot "
                "while keeping your session locked, keeps your Colab runtime(s) alive (within budget), polls conditions "
                "read-only with zero tokens, and auto-resumes **this same conversation** with observed states and "
                "Colab log tails (effective `max_hours` is capped by remaining Colab CU budget when runtimes are active).\n\n"
                f"- `wait_for` (1–{MAX_WAIT_FOR_ITEMS} total conditions): {ssh_part}"
                "Colab item "
                '`{"colab": {"session": "wf-<short>-1", "path_exists": "/content/done.sentinel", '
                '"process_gone": "<pid_or_pattern>", "log": "/content/train.log"}}` '
                "(mutually exclusive with `host`; `session` must be owned by this job; specify at least one of "
                "`path_exists` or `process_gone`; optional `log` tail is appended on wake; if the process exits "
                "without creating `path_exists` or the runtime stops/is reaped, the job wakes immediately with "
                "failure status).\n"
                "- `resume_prompt`: concise instructions for what to inspect, pull, and finish after wake-up.\n"
                f"- `max_hours` (optional, `{MIN_PARK_HOURS}`–`{MAX_PARK_HOURS}`, default `{int(DEFAULT_PARK_HOURS)}`) "
                f"and `poll_seconds` (optional, `{MIN_POLL_SECONDS}`–`{MAX_POLL_SECONDS}`, default `{DEFAULT_POLL_SECONDS}`).\n"
                f"- **Never park on local processes**. Max {MAX_PARKS_PER_JOB} parks per job.\n"
            )
    else:
        park_header = ""
        park_section = ""

    if colab:
        allowed_str = ", ".join(colab_allowed) if colab_allowed else "T4, L4, G4, A100, H100"
        bud_str = f"{colab_budget_cu:g}" if colab_budget_cu is not None else "20"
        daily_str = f"{colab_daily_cu:g}" if colab_daily_cu is not None else "100"
        max_rt_str = str(colab_max_runtimes) if colab_max_runtimes is not None else "2"
        idle_str = f"{colab_idle_min:g}" if colab_idle_min is not None else "20"
        cli_cmd = colab_cli_prefix or "ztc-wf"
        sd_flag = f' --state-dir "{state_dir.as_posix()}"' if state_dir is not None else ""
        dd_name = data_drive_remote or "wfdrive"
        dww = "full" if str(drive_worker_write or "").strip().lower() == "full" else "results"
        colab_header = (
            f"- Colab GPU backend: ENABLED (job cap `{bud_str}` CU | daily cap `{daily_str}` CU | "
            f"max concurrent `{max_rt_str}` | allowed: `{allowed_str}` | idle reaper: `{idle_str}` min"
            + (f" | data Drive: `{dd_name}` (worker write: `{dww}`)" if data_drive_remote is not None else "")
            + ")\n"
        )
        if dww == "full":
            drive_write_bullet = (
                f"  - **Save outputs & checkpoints (full data-Drive write)**: `save -s <S> --src /content/out --drive ztc-results/{job_id}/<sub> [--overwrite]` — "
                "`rclone copy --checksum`; this job has full data-Drive write access: you may write under `ztc-datasets/` and `ztc-results/` "
                f"(put new data sets under `ztc-datasets/<dataset>/...`, job outputs under `ztc-results/{job_id}/...`). "
                f"Existing files outside your own `ztc-results/{job_id}/` are never overwritten without `--overwrite`, and there is no user-callable Drive delete.\n"
                "  - **Push server data to Data Drive (ZERO PC disk)**: "
                "`drive-push --host <host> (--src <remote_dir_or_file> | --base <dir> --names <a b ...>) --drive ztc-datasets/<dataset>/<name>.tar [--overwrite] [--no-dereference]` — "
                "streams SSH server -> PC RAM -> dedicated Data Drive (`rclone rcat`) via a temp sibling object with triple MD5 verification (Server == PC == Drive) "
                "before promotion, and cleans only its temp object on error/mismatch. `--src` directory or `--base`+`--names` produces a `.tar`; a single non-tar file streams raw "
                "(and a single `.tar` pushed to a `.tar` target streams raw without double-tarring). Refuses overwriting existing Drive objects without `--overwrite` and enforces `ZTC_WF_DRIVE_DENY_GLOBS`.\n"
            )
        else:
            drive_write_bullet = (
                f"  - **Save outputs & checkpoints (results-only mode)**: `save -s <S> --src /content/out --drive ztc-results/{job_id}/<sub>` — "
                "`rclone copy --checksum`; `ztc-datasets/` is read-only and workers may only write under "
                f"`ztc-results/{job_id}/`.\n"
                "  - **Push server data to Data Drive (ZERO PC disk, results-only mode)**: "
                f"`drive-push --host <host> (--src <remote_dir_or_file> | --base <dir> --names <a b ...>) --drive ztc-results/{job_id}/<name>.tar [--overwrite] [--no-dereference]` — "
                "streams SSH server -> PC RAM -> dedicated Data Drive with triple MD5 check and no silent overwrite (`ztc-datasets/` is read-only in this job).\n"
            )
        colab_section = (
            "\n## Google Colab supplementary GPU backend\n\n"
            "Google Colab is enabled for this job as a supplementary GPU backend. **ALWAYS use ONLY `ztc-wf colab ...`** "
            "(never invoke raw `colab new`, `colab stop --all`, or touch non-`wf-` runtimes opened by the user). "
            "Your worker environment sets `ZTC_WF_JOB_ID`, `ZTC_WF_JOB_DIR`, and `ZTC_WF_STATE_DIR` automatically; "
            f"invoke the wrapper via:\n"
            f"`{cli_cmd} colab <subcommand> ...{sd_flag}`\n\n"
            "- **Lifecycle commands**: `new --gpu T4|L4|G4|A100|H100 [--high-mem]` (names runtime `wf-<short>-<n>`, "
            "records `accelerator` and `shape`, registers ownership, enforces budget before allocation), "
            "`exec -s <S> [-f script.py | -c code] [--timeout 60] [--wall-timeout 120]`, "
            "`upload -s <S> <local> /content/...`, `download -s <S> /content/... <local_in_job_dir>`, "
            "`stop -s <S>`, `list`, `usage`.\n"
            "- **Runner relay inside worker shells**: `colab exec`, `fetch --drive`, `save`, `drive-push`, `drive-pull`, and `cache` "
            "automatically route through the runner's file-based relay (`<job_dir>/colab_relay/`) so WebSocket and "
            "rclone/Drive calls run outside `agy`'s proxy (NEVER unset or bypass `HTTP_PROXY`/`HTTPS_PROXY`, and NEVER "
            "run credential-bearing `rclone` directly inside your worker shell). Interactive `colab ssh` is unsupported in "
            "worker shells. Exec limits: request JSON <= 64 KiB "
            "(for larger scripts, `upload` first and `exec` a short launcher), wall-timeout default 120 s / max 300 s, "
            "1 concurrent exec per job (FIFO), 1 MiB head+tail cap per output stream.\n"
            f"- **Dedicated Data Drive (PRIMARY data path — remote `{dd_name}`, separate from Colab login Drive)**: "
            "prefer this over `push` / `cache` for datasets and experiment outputs:\n"
            "  - **Fetch datasets**: `fetch -s <S> --drive ztc-datasets/<dataset>[/<file.tar>] --dst /content/data "
            "[--map <tarname>=<dir> ...]` — bootstraps pinned `/content/.wf/rclone` + `/tmp/.wf/rclone.conf` (`0600`) "
            "automatically, pre-checks runtime disk (+10% margin), streams `.tar` directly from Drive with MD5 check "
            "(deletes partial extraction on mismatch), and in folder mode extracts each `.tar` into `--map` or "
            "`<dst>/<stem>/` (never blindly merging) while copying non-tar files with `rclone copy --checksum`.\n"
            f"{drive_write_bullet}"
            "  - **Checkpoint / resume pattern (for long runs)**: save compact checkpoints periodically (e.g. every N epochs "
            f"or ~15-30 min) to `ztc-results/{job_id}/ckpt/` via `{cli_cmd} colab save` (always use `ztc-wf colab save` "
            "rather than invoking `/content/.wf/rclone` directly), and keep checkpoints small. Note the comparison rule below "
            "before deciding whether to resume vs re-run a judged experiment.\n"
            "  - **Pull results back to SSH server (ZERO PC disk)**: "
            f"`drive-pull --drive ztc-results/{job_id}/<sub> --host <host> --dst <remote_dir> [--overwrite]` "
            "(streams Data Drive -> PC RAM -> SSH server with MD5 verification; `<remote_dir>` **must** be inside `write_scope`).\n"
            "- **Experiment comparison rule (STRICT)**: within any comparison table or controlled experiment series, every arm "
            "MUST run on the **same Colab accelerator type and shape** (e.g. all `T4 Standard` or all `A100 High-RAM`, recorded in "
            "the job's Colab runtime record) and the **same batch size**. If a judged row in a comparison table is interrupted "
            "(preemption, budget cut, runtime crash), **re-run that row from scratch** rather than resuming mid-run so training "
            "dynamics and timings remain apples-to-apples.\n"
            "- **Keep `exec` calls short & run long training detached**: launch training in the background on the VM "
            "with an exit-code sentinel and record its PID so the idle reaper detects it:\n"
            "  `nohup sh -c 'python /content/train.py > /content/train.log 2>&1; "
            "echo $? > /content/wf_exit.code; touch /content/done.sentinel' >/dev/null 2>&1 & "
            "echo $! >> /tmp/wf_pids.txt`\n"
            "  Then finish with `outcome: \"parked\"` and a `colab` wait condition.\n"
            "- **Secondary data paths (Colab login account Drive cache & direct streaming, ZERO PC disk)**: "
            "`cache put` / `fetch --key|--name` / `push --via auto|drive|direct` use the **Colab login account's** Drive (`ztc-wf-cache`), "
            "NOT the dedicated data Drive. `push` and `cache put` dereference valid symlinks by default (failing clearly on "
            "dangling symlinks; pass `--no-dereference` to keep safe relative links) and refuse paths matching "
            "`ZTC_WF_DRIVE_DENY_GLOBS`. Use `pull --session <S> --src /content/... --host <host> --dst <remote_dir>` "
            "for direct Colab -> server streaming inside `write_scope`.\n"
            "- **Credentials & MSYS hygiene**: never print, log, or copy OAuth tokens, refresh tokens, `rclone.conf`, or "
            "runtime proxy tokens (including to the server). `MSYS_NO_PATHCONV=1` is set automatically by the wrapper and "
            "Git-Bash-mangled paths are restored at the CLI layer (still prefer setting `MSYS_NO_PATHCONV=1` in Git Bash).\n"
            "- **Cleanup**: call `stop -s <S>` as soon as you finish to save compute units. The runner and zero-token "
            "reaper also automatically release all runtimes owned by this job on completion, failure, crash, or cancel "
            "(a `PARKED` job keeps its runtimes while within budget; hitting the budget cap stops runtimes automatically).\n"
        )
    else:
        colab_header = ""
        colab_section = ""
    if gpu_build:
        gb_host = (gpu_build_host or (ssh_hosts[0] if ssh_hosts else "GPU-CRSC")).strip()
        gb_root = (gpu_build_root or "/mnt/data2/zhangtiancong/engine/build").strip().rstrip("/")
        gb_script = gpu_build_script.strip() if isinstance(gpu_build_script, str) and gpu_build_script.strip() else None
        gb_jump = bool(gpu_build_jump_fallback)
        jump_flag = " [-JumpFallback]" if gb_jump else ""
        jump_note = (
            f" Pass `-JumpFallback` (`-o ProxyJump=ztc-taiwan,US-ZTC`) if direct SSH to `{gb_host}` fails."
            if gb_jump else ""
        )
        gpu_build_header = (
            f"- GPU remote build backend: ENABLED (host `{gb_host}` | root `{gb_root}` | "
            f"helper: `{gb_script or 'direct ztc-build over SSH'}` | "
            f"jump fallback: `{'on' if gb_jump else 'off'}`)\n"
        )
        if gb_script:
            sync_flow = (
                f"- **One-click local Windows -> GPU -> pull (`remote-build.ps1`)**:\n"
                f'  `& "{gb_script}" -ProjectPath "<local-dir>" [-NodeMajor 22|24] [-SshHost {gb_host}]'
                f'{jump_flag} -Command "<cmd>" [-PullPaths "<rel1>","<rel2>"]`\n'
                "  Supports `-Doctor`, `-SyncOnly`, `-CleanRemote`, `-UseGpu`, `-NoProxy`, `-ExcludeExtra`, and "
                "default-excludes `.git`, `node_modules`, `.next`, `target`, `.gradle`, `build`, `out`, `dist`, "
                "`__pycache__`, `.venv`, `venv`, `.env`, `.env.*`, `*.jks`, `*.keystore`, `*.pem`, `*.key`."
                f"{jump_note}\n"
            )
        else:
            sync_flow = (
                f"- **Local Windows -> GPU workflow**: no local helper script is configured; pack source with "
                f"`tar.exe` (excluding `.git`, `node_modules`, `.next`, `target`, `.gradle`, `build`, `out`, `dist`, "
                f"`.env*`, keys), `scp` to `{gb_root}/workspaces/<project>` on `{gb_host}` with `-o BatchMode=yes`, "
                f"run `{gb_root}/bin/ztc-build`, and pull built artifacts from `{gb_root}/artifacts/`.\n"
            )
        gpu_build_section = (
            "\n## GPU remote build backend (optional offload)\n\n"
            f"Offload heavy compilation, builds, bundling, typechecking, linting, packaging, and full test suites "
            f"to `{gb_host}` (`{gb_root}`) instead of running them heavily on the local Windows PC. "
            "Read `~/.gemini/config/skills/gpu-remote-build/SKILL.md` for full details when needed.\n\n"
            "- **Non-interactive SSH (always call full path)**: `~/.bashrc` returns early in non-interactive shells, "
            f"so always invoke `{gb_root}/bin/ztc-build` directly:\n"
            f"  `ssh -o BatchMode=yes {gb_host} '{gb_root}/bin/ztc-build [--node 22|24] [--gpu] [--no-proxy] "
            f"[--cwd {gb_root}/workspaces/<project>] -- <command>'`\n"
            f"  Before the first heavy run (or after network recovery), verify `{gb_root}/bin/ztc-build doctor`; "
            f"prune old artifacts/tmp with `{gb_root}/bin/ztc-build gc --days 14`. When piping a bash script from "
            "PowerShell to `ssh ... bash -s`, strip CRLF (`tr -d '\\r'`).\n"
            f"{sync_flow}"
            "- **Large monorepos**: if the target repository defines a specialized incremental git-delta remote "
            "build script (documented in its repo/skill), prefer that over full-tree tar uploads.\n"
            "- **Preinstalled toolchains & defaults**: Node `v24.24.0` (default) / `v22.24.0` (`--node 22`), "
            "`pnpm 12.18.0`, `bun 1.4.2`, `go1.26.12` (incl. `GOOS=windows GOARCH=amd64`), `rustc 1.101.0` + "
            "`clippy` + `rustfmt` + `sccache 0.23.0` + `mold 3.1.0`, Android SDK 36 + OpenJDK 21, `gcc 12.4`, "
            "`cmake 3.28`, `ninja 1.11`, `uv 0.8.17`, `python3 -> /usr/local/bin/python3.13`; "
            "`ulimit -Sn 65536` (hard `1048576`), `CUDA_VISIBLE_DEVICES=\"\"` unless `--gpu`, "
            "`NODE_OPTIONS=--max-old-space-size=16384`, dual-track proxy (domestic mirrors direct; overseas via "
            "`127.0.0.1:10809` or auto-started `127.0.0.1:10819`).\n"
            f"- **Workspace layout**: keep project build trees under `{gb_root}/workspaces/<project>` and outputs "
            f"under `{gb_root}/artifacts/` (never mix with CI runner dirs).\n"
            "- **Cross-OS honesty & guardrails**: run cross-platform builds, bundling, `tsc`, lint, unit/integration "
            f"tests, Go `GOOS=windows` `.exe` cross-compile, Rust checks/tests, and Android APKs on `{gb_host}`. "
            "Keep Windows-native MSVC/Win32/WinUI/.NET builds, native Windows addons, real GUI testing, and final "
            "code signing on Windows; report truthfully what ran on Linux vs what still requires native Windows "
            "verification. Never modify `/etc`, `/usr/local`, `~/.bashrc`, "
            "`/mnt/data/zhangtiancong/toolchains/node-current` (`v20.18.1`), `gpu-monitor`, or the self-hosted "
            "GitHub Actions runners; never upload secrets, signing keys, keystores, release `.env`, or giant "
            "`node_modules`/`target`/`.next`/`.gradle` trees. Verify exit code `0` and confirm pulled artifacts exist "
            "before reporting success.\n"
        )
    else:
        gpu_build_header = ""
        gpu_build_section = ""
    tmpl_header = (
        f"- Brief template: `{brief_template}`{' (workspace override)' if brief_template_override else ''}\n"
        if brief_template else ""
    )
    tmpl_override_note = (
        "> Note: the dispatcher Hard rules above override any conflicting guidance in this brief template "
        "(for example if this job is read-only, `park_policy=\"off\"`, `fuse_review=\"off\"`, local-only "
        "`ssh_hosts=[]`, or no `gq` queue is configured).\n\n"
        if brief_template else ""
    )
    task_body = task_body_override if task_body_override is not None else task_spec.strip()
    rules_md = "\n".join(f"{i}. {r}" for i, r in enumerate(rules, 1))
    return (
        f"# Engineering task: {task_title.strip()}\n\n"
        f"- Job id: `{job_id}`  |  model: `{model}`  |  mode: {'READ-ONLY' if read_only else 'WRITE'}\n"
        f"- SSH hosts allowed: {hosts}\n"
        f"- Independent reviewer `{fuse_mcp_name}`: {mode.upper()}\n"
        f"- Artifact directory (local, for your notes, scripts and long outputs): `{jd}`\n"
        f"{scope_header}"
        f"{tmpl_header}"
        f"{park_header}"
        f"{colab_header}"
        f"{gpu_build_header}"
        f"{guard_line}\n"
        "## Hard rules (from the ztc-workfusion dispatcher; they override anything below)\n"
        f"{rules_md}\n"
        f"{park_section}"
        f"{colab_section}"
        f"{gpu_build_section}\n"
        "Project rules: follow the workspace GEMINI.md (and AGENTS.md if present; loaded automatically).\n"
        "Shared skills & web tools (use on demand when relevant): read `~/.agents/skills/<name>/SKILL.md` "
        "(e.g. `bestpaper-writing` for English ML/CV paper writing/figures — run its scripts with `python`, not `python3`; "
        "`impeccable`, `shadcn`, `web-design-guidelines` for React/UI engineering) or `~/.gemini/config/skills/<name>/SKILL.md` "
        "(e.g. CV/ML/YOLO skills, or `gpu-remote-build` when offloading heavy builds/tests with `gpu_build=true`) before working in those domains. For live web search, docs, or X (`x.com`) project scouting, "
        "prefer the `keenable` CLI (`keenable search`, `keenable fetch`) when available on PATH; verify X leads directly on GitHub.\n\n"
        "## Task\n\n"
        f"{tmpl_override_note}"
        f"{task_body}\n"
    )


def build_stall_resume_prompt(
    *,
    idle_seconds: float,
    activity: str,
    prompt_file: Path,
    by: str = "coordinator",
    supervisor_message: Optional[str] = None,
) -> str:
    """Continuation prompt sent when the supervisor or unattended backstop nudges a stalled turn."""
    mins = round(idle_seconds / 60.0, 1) if idle_seconds >= 60 else round(idle_seconds / 60.0, 2)
    mins_str = str(int(mins)) if idle_seconds >= 60 and mins == int(mins) else str(mins)
    act = _one_line(activity or "unknown", 200)
    actor = "The unattended backstop" if by == "backstop" else "The supervisor"
    msg_part = ""
    if supervisor_message and str(supervisor_message).strip():
        clean_msg = _one_line(str(supervisor_message).strip(), 1000)
        msg_part = f'Supervisor message: "{clean_msg}". '
    return (
        f"{actor} interrupted the previous turn after {mins_str} minutes ({int(round(idle_seconds))} s) "
        f"without progress. Last activity was: {act}. "
        f"{msg_part}"
        "Check the current state of files and processes before redoing work. "
        f"Continue the original task (brief at `{prompt_file.as_posix()}`), follow all its hard rules and "
        "GEMINI.md, and finish with the required JSON report matching the enforced schema."
    )


def default_agy_prompt(prompt_file: Path) -> str:
    """Default short pointer prompt sent to `agy -p` for the initial turn."""
    return (
        f"Read the complete task brief in the local UTF-8 file `{prompt_file.as_posix()}` and carry it out. "
        "Follow its hard rules and the project rules in GEMINI.md. Your final answer must match the "
        "enforced JSON schema."
    )


AGY_404_RETRY_NOTE: str = (
    "Note: the previous attempt failed with an Antigravity 404 transport error "
    "(NOT_FOUND (code 404): Requested entity was not found.); retry the previous instruction."
)

_AGY_404_NOT_FOUND_RE = re.compile(
    r"(?:NOT_FOUND\s*\(\s*code\s+404\s*\)|404\s+NOT_FOUND|\bcode\s+404\b)\s*:\s*Requested\s+entity\s+was\s+not\s+found\.?",
    re.IGNORECASE,
)


def is_agy_404_not_found(text: Optional[str]) -> bool:
    """True iff `text` matches agy's transient `NOT_FOUND (code 404): Requested entity was not found.` error."""
    if not isinstance(text, str) or not text:
        return False
    return bool(_AGY_404_NOT_FOUND_RE.search(text))


def build_agy_command(
    *,
    agy_argv: list[str],
    prompt_file: Path,
    model: str,
    workspace_dir: Path,
    job_dir: Path,
    schema_path: Optional[Path],
    settings_path: Optional[Path],
    disable_slash_commands: bool,
    skip_permissions: bool,
    resume_conversation_id: Optional[str],
    prompt_text: Optional[str] = None,
    read_only: bool = False,
    sandbox_read_only: bool = False,
    effort: Optional[str] = None,
    no_server: bool = False,
    print_timeout: Optional[str] = None,
) -> list[str]:
    short_prompt = prompt_text or default_agy_prompt(prompt_file)
    cmd = list(agy_argv) + [
        "-p", short_prompt,
        "--model", model,
        "--add-dir", str(workspace_dir),
        "--output-format", "stream-json",
        "--log-file", str(job_dir / "agy_cli.log"),
    ]
    # agy 1.6.1 rejects `--effort` when `--model` already encodes an effort suffix (e.g. `-xhigh`).
    clean_effort = str(effort or "").strip().lower()
    if clean_effort and not agy_model_has_effort_suffix(model):
        cmd += ["--effort", clean_effort]
    if no_server:
        cmd.append("--no-server")
    clean_pt = str(print_timeout or "").strip()
    if clean_pt:
        cmd += ["--print-timeout", clean_pt]
    if disable_slash_commands:
        cmd.append("--disable-slash-commands")
    if schema_path and schema_path.exists():
        cmd += ["--json-schema", str(schema_path)]
    if settings_path and settings_path.exists():
        cmd += ["--settings", str(settings_path)]
    if read_only and sandbox_read_only:
        cmd.append("--sandbox")
    # Never bypass permission prompts on read-only jobs even if skip_permissions is configured globally.
    if skip_permissions and not read_only:
        cmd.append("--dangerously-skip-permissions")
    if resume_conversation_id:
        cmd += ["--conversation", resume_conversation_id]
    return cmd


# --------------------------------------------------------------------------------------------
# Stream parsing and circuit breaker
# --------------------------------------------------------------------------------------------

_EXIT_RE = re.compile(r"\s*Command exited with code (-?\d+)")
# Polling/waiting tools: they neither count toward the tool-call cap nor break a failure streak.
_WAIT_TOOLS = frozenset({"wait", "wait_5_seconds", "command_status"})
# Remote work that keeps running after the agent ends (reported even when the job fails). Local background
# processes are not listed: they die with the job (Windows Job object, kill-on-close).
_LAUNCH_RE = re.compile(r"gq\s+submit|\bnohup\b|\btmux\s+new|\bsetsid\b|\bsbatch\b|\bscreen\s+-d",
                        re.IGNORECASE)
_FILE_KEYS = ("TargetFile", "AbsolutePath", "Path", "File")
# Write tools whose parameters may carry the file content (agy 1.5.21's write_file/edit_file carry only the path;
# their scripts are scanned from disk after the job, see verify.script_launches).
_CONTENT_WRITE_TOOLS = frozenset({"write_to_file", "write_file", "edit_file", "replace_file_content",
                                  "multi_replace_file_content", "sed_file"})
_PREVIEW_KEYS = ("CommandLine", "Command", "AbsolutePath", "TargetFile", "Path", "File", "Query", "Url", "Pattern")


def _one_line(text: str, limit: int) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _param_preview(params: Any, limit: int = 110) -> str:
    if not isinstance(params, dict):
        return ""
    srv = params.get("ServerName") or params.get("serverName")
    if isinstance(srv, str) and srv.strip():
        tool = params.get("ToolName") or params.get("toolName")
        label = f"{srv.strip()}.{tool.strip()}" if isinstance(tool, str) and tool.strip() else srv.strip()
        return _one_line(label, limit)
    for key in _PREVIEW_KEYS:
        if isinstance(params.get(key), str) and params[key].strip():
            return _one_line(params[key], limit)
    for val in params.values():
        if isinstance(val, str) and val.strip():
            return _one_line(val, limit)
    return ""


def mcp_tool_server(
    name: Any,
    params: Any = None,
    known_servers: Iterable[str] = (),
    fuse_name: str = "ztc-fuse",
) -> Optional[str]:
    """Return the MCP server name for an MCP tool call, '__default__' if MCP with no server name yet,
    or None for built-in (non-MCP) tools."""
    n = str(name or "").strip().lower()
    if not n:
        return None
    if n in _MCP_ROUTER_TOOLS:
        if isinstance(params, dict):
            srv = str(params.get("ServerName") or params.get("serverName") or "").strip()
            if srv:
                return srv
        return "__default__"
    if is_fuse_tool(name, params, fuse_name):
        return fuse_name
    if n.startswith("mcp__"):
        parts = n[5:].split("__", 1)
        if len(parts) == 2 and parts[0]:
            return parts[0]
    for srv in known_servers:
        s = str(srv or "").strip()
        if s and n.startswith(f"mcp_{s.lower()}_"):
            return s
    return None


def is_fuse_tool(name: Any, params: Any = None, fuse_name: str = "ztc-fuse") -> bool:
    """A call of the ztc-fuse `delegate` tool (not delegate_list, not another server's delegate). agy 1.5 routes
    MCP tools through `call_mcp_tool` with ServerName / ToolName; a direct `<server>_delegate` name is accepted."""
    n = str(name or "").lower()
    f = fuse_name.lower()
    if n == "call_mcp_tool":
        if not isinstance(params, dict):
            return False
        server = str(params.get("ServerName") or params.get("serverName") or "").strip().lower()
        tool = str(params.get("ToolName") or params.get("toolName") or "").strip().lower()
        return server == f and tool == "delegate"
    squash = lambda s: re.sub(r"[-_]", "", s)  # noqa: E731
    return squash(f) in squash(n) and n.endswith("delegate")


def nonzero_exit_code(output: Any) -> Optional[int]:
    if not isinstance(output, str):
        return None
    m = _EXIT_RE.match(output)
    if not m:
        return None
    code = int(m.group(1))
    return code if code != 0 else None


class StreamTracker:
    """Consumes agy stream-json events; tracks progress and decides when to break the circuit."""

    def __init__(self, max_tool_calls: int, max_consecutive_failures: int, trace_len: int = 8,
                 fuse_name: str = "ztc-fuse", known_mcp_servers: Iterable[str] = ()) -> None:
        self.fuse_name = fuse_name
        self._known_mcp_servers = tuple(str(s) for s in known_mcp_servers if s)
        self.max_tool_calls = max_tool_calls
        self.max_consecutive_failures = max_consecutive_failures
        self.conversation_id: Optional[str] = None
        self.tool_calls = 0
        self.tool_errors = 0
        self.consecutive_failures = 0
        self.active_tool: Optional[str] = None
        self.trace: deque[str] = deque(maxlen=trace_len)
        self.last_text = ""
        self.tokens = 0  # model tokens processed so far (input + output + cache reads, summed per response step)
        self.thinking_tokens = 0  # reasoning/thinking tokens reported by agy 1.6+ usage telemetry
        self.result_usage: Optional[dict[str, int]] = None
        self.result: Optional[dict[str, Any]] = None
        self.init_model: Optional[str] = None
        self.turn_init_seen: bool = False
        self.permission_mode: Optional[str] = None
        self.config_problem: Optional[str] = None
        self.history: list[str] = []  # every finished tool call (kept in full_result.json)
        self.launches: list[str] = []  # commands that start long-lived work
        self.step_errors: list[str] = []  # ERROR states on non-tool steps (model / quota errors)
        self.fuse_calls = 0  # finished calls to the ztc-fuse `delegate` tool (observed, not claimed)
        self.fuse_failed = 0
        self._seen_steps: set[tuple[Any, Any]] = set()
        self._active_tools: dict[Any, str] = {}
        self._active_tool_meta: dict[Any, dict[str, Any]] = {}
        self._active_mcp: dict[Any, str] = {}
        self._noid_seq = 0

    def begin_attempt(self) -> None:
        """Reset per-process step state before a resume attempt while keeping accumulated counters."""
        self._seen_steps.clear()
        self._active_tools.clear()
        self._active_tool_meta.clear()
        self._active_mcp.clear()
        self.active_tool = None
        self.result = None
        self.init_model = None
        self.turn_init_seen = False
        self.config_problem = None

    def reset_for_new_attempt(self) -> None:
        """Reset per-attempt counters/traces before an in-place auto-retry attempt while keeping
        `conversation_id` and accumulated `launches`."""
        self.tool_calls = 0
        self.tool_errors = 0
        self.consecutive_failures = 0
        self.tokens = 0
        self.thinking_tokens = 0
        self.result_usage = None
        self.last_text = ""
        self.trace.clear()
        self.history.clear()
        self.step_errors.clear()
        self.fuse_calls = 0
        self.fuse_failed = 0
        self.begin_attempt()

    def to_snapshot(self) -> dict[str, Any]:
        """Serialize accumulated cross-turn counters/traces for PARKED crash recovery (email-redacted)."""
        from .quota import redact_emails

        return {
            "version": 1,
            "conversation_id": self.conversation_id,
            "tool_calls": int(self.tool_calls),
            "tool_errors": int(self.tool_errors),
            "consecutive_failures": int(self.consecutive_failures),
            "tokens": int(self.tokens),
            "thinking_tokens": int(self.thinking_tokens),
            "last_text": redact_emails(str(self.last_text))[-1500:],
            "trace": [redact_emails(x) for x in self.trace],
            "history": [redact_emails(x) for x in self.history[-1000:]],
            "launches": [redact_emails(x) for x in self.launches[-2000:]],
            "step_errors": [redact_emails(x) for x in self.step_errors[-50:]],
            "fuse_calls": int(self.fuse_calls),
            "fuse_failed": int(self.fuse_failed),
        }

    def restore_snapshot(self, snap: dict[str, Any]) -> None:
        """Restore accumulated counters/traces written by `to_snapshot()`."""
        if not isinstance(snap, dict):
            return
        conv = snap.get("conversation_id")
        self.conversation_id = str(conv) if isinstance(conv, str) and conv.strip() else self.conversation_id
        for attr in ("tool_calls", "tool_errors", "consecutive_failures", "tokens", "thinking_tokens",
                     "fuse_calls", "fuse_failed"):
            raw = snap.get(attr)
            if isinstance(raw, int) and not isinstance(raw, bool) and raw >= 0:
                setattr(self, attr, raw)
        if isinstance(snap.get("last_text"), str):
            self.last_text = snap["last_text"][-1500:]
        if isinstance(snap.get("trace"), list):
            self.trace.clear()
            for item in snap["trace"]:
                if isinstance(item, str):
                    self.trace.append(item)
        if isinstance(snap.get("history"), list):
            self.history = [x for x in snap["history"] if isinstance(x, str)][-1000:]
        if isinstance(snap.get("launches"), list):
            self.launches = [x for x in snap["launches"] if isinstance(x, str)][-2000:]
        if isinstance(snap.get("step_errors"), list):
            self.step_errors = [x for x in snap["step_errors"] if isinstance(x, str)][-50:]
        self.begin_attempt()

    @property
    def active_mcp(self) -> dict[Any, str]:
        return dict(self._active_mcp)

    def active_tool_details(self, now_mono: Optional[float] = None) -> Optional[dict[str, Any]]:
        """Metadata for the most recent currently active tool (label, name, full command, active_seconds)."""
        if not self._active_tool_meta:
            return None
        meta = list(self._active_tool_meta.values())[-1]
        now = time.monotonic() if now_mono is None else now_mono
        started = float(meta["started_mono"])
        return {
            "label": meta["label"],
            "name": meta["name"],
            "command": meta["command"],
            "started_mono": started,
            "active_seconds": round(max(0.0, now - started), 1),
        }

    def _refresh_active_tool(self) -> None:
        if not self._active_tools:
            self.active_tool = None
        else:
            self.active_tool = list(self._active_tools.values())[-1]

    def last_activity(self, saw_log_progress: bool = False) -> str:
        """Human-readable summary of the active tool(s) or last finished trace line."""
        if self._active_tools:
            items = list(self._active_tools.values())
            if len(items) == 1:
                return f"active tool: {items[0]}"
            return _one_line(f"active tools ({len(items)}): {'; '.join(items[-2:])}", 200)
        if self.trace:
            return f"last trace: {self.trace[-1]}"
        if saw_log_progress:
            return "model call (:streamGenerateContent) with no tool events yet"
        if self.conversation_id:
            return "waiting for model output after init"
        return "startup (no stream events yet)"

    def feed(self, ev: dict[str, Any]) -> Optional[str]:
        """Update state from one event; return a circuit-breaker reason if the job must stop."""
        etype = ev.get("event")
        if etype == "init":
            self.turn_init_seen = True
            if ev.get("conversation_id"):
                self.conversation_id = str(ev["conversation_id"])
            init = ev.get("init") or {}
            raw_model = init.get("model")
            if isinstance(raw_model, str) and raw_model.strip():
                self.init_model = raw_model.strip()
            self.permission_mode = init.get("permission_mode")
            if self.permission_mode and self.permission_mode != "always-proceed":
                self.config_problem = (f"agy started with permission_mode '{self.permission_mode}'; headless jobs "
                                       "need 'always-proceed' (toolPermission in config/agy_worker_settings.json)")
                return self.config_problem
            return None
        if etype == "result":
            self.result = ev.get("result") or {}
            if self.result.get("conversation_id"):
                self.conversation_id = str(self.result["conversation_id"])
            raw_u = self.result.get("usage")
            if isinstance(raw_u, dict):
                clean_u: dict[str, int] = {}
                for uk in ("input_tokens", "output_tokens", "thinking_tokens", "cache_read_tokens", "total_tokens"):
                    val = raw_u.get(uk)
                    if isinstance(val, int) and not isinstance(val, bool) and val >= 0:
                        clean_u[uk] = val
                if clean_u:
                    self.result_usage = clean_u
                    if "thinking_tokens" in clean_u:
                        self.thinking_tokens = max(self.thinking_tokens, clean_u["thinking_tokens"])
            self._active_tools.clear()
            self._active_tool_meta.clear()
            self._active_mcp.clear()
            self.active_tool = None
            return None
        if etype != "step_update":
            return None

        su = ev.get("step_update") or {}
        if su.get("conversation_id") and not self.conversation_id:
            self.conversation_id = str(su["conversation_id"])
        stype, state = su.get("step_type"), su.get("state")

        if state == "ERROR" and stype != "tool":
            err = su.get("error")
            msg = err.get("message") or err.get("type") if isinstance(err, dict) else err
            self.step_errors.append(_one_line(str(msg or json.dumps(su, ensure_ascii=False)), 400))
            return None
        if stype == "agent_response":
            if isinstance(su.get("text_delta"), str) and su["text_delta"].strip():
                self.last_text = (self.last_text + su["text_delta"])[-1500:]
            usage = su.get("usage")
            resp_key = (su.get("step_index"), "response")
            if state == "DONE" and isinstance(usage, dict) and resp_key not in self._seen_steps:
                self._seen_steps.add(resp_key)
                for k in ("input_tokens", "output_tokens", "cache_read_tokens"):
                    try:
                        self.tokens += int(usage.get(k) or 0)
                    except (TypeError, ValueError):
                        pass
                try:
                    self.thinking_tokens += int(usage.get("thinking_tokens") or 0)
                except (TypeError, ValueError):
                    pass
            return None
        if stype != "tool":
            return None

        info = su.get("tool_info") or {}
        name = su.get("tool_name") or info.get("name") or "tool"
        params = info.get("parameters") if isinstance(info.get("parameters"), dict) else {}
        preview = _param_preview(params)
        idx = su.get("step_index")
        if state == "ACTIVE":
            label = f"{name}: {preview}" if preview else str(name)
            if idx is not None:
                akey: Any = ("idx", idx)
            else:
                self._noid_seq += 1
                akey = ("noid", str(name), self._noid_seq)
            self._active_tools[akey] = label
            raw_cmd = next(
                (params[k] for k in ("CommandLine", "Command", "command", "cmd")
                 if isinstance(params.get(k), str) and params[k].strip()),
                None,
            )
            prev_meta = self._active_tool_meta.get(akey)
            self._active_tool_meta[akey] = {
                "label": label,
                "name": str(name),
                "command": raw_cmd if raw_cmd is not None else (prev_meta["command"] if prev_meta else None),
                "started_mono": prev_meta["started_mono"] if prev_meta else time.monotonic(),
            }
            srv = mcp_tool_server(name, params, known_servers=self._known_mcp_servers, fuse_name=self.fuse_name)
            if srv is not None:
                prev_srv = self._active_mcp.get(akey)
                if prev_srv is None or (prev_srv == "__default__" and srv != "__default__"):
                    self._active_mcp[akey] = srv
            self._refresh_active_tool()
            return None
        if state in ("CANCELLED", "CANCELED", "SKIPPED", "ABORTED"):
            if idx is not None:
                akey = ("idx", idx)
                self._active_tools.pop(akey, None)
                self._active_tool_meta.pop(akey, None)
                self._active_mcp.pop(akey, None)
            else:
                match = next((k for k in self._active_tools if k[0] == "noid" and k[1] == str(name)), None)
                if match is not None:
                    self._active_tools.pop(match, None)
                    self._active_tool_meta.pop(match, None)
                    self._active_mcp.pop(match, None)
            self._refresh_active_tool()
            return None
        if state not in ("DONE", "ERROR"):
            return None
        step_key = (idx, state)
        if idx is not None and step_key in self._seen_steps:
            return None  # duplicate terminal event for the same step
        self._seen_steps.add(step_key)

        if idx is not None:
            akey = ("idx", idx)
            self._active_tools.pop(akey, None)
            self._active_tool_meta.pop(akey, None)
            self._active_mcp.pop(akey, None)
        else:
            match = next((k for k in self._active_tools if k[0] == "noid" and k[1] == str(name)), None)
            if match is not None:
                self._active_tools.pop(match, None)
                self._active_tool_meta.pop(match, None)
                self._active_mcp.pop(match, None)
        self._refresh_active_tool()
        full_cmd = params.get("CommandLine")
        if isinstance(full_cmd, str) and _LAUNCH_RE.search(full_cmd):
            self.launches.append(_one_line(full_cmd, 300))
        elif name in _CONTENT_WRITE_TOOLS:  # a script that will launch work when run (scp'd and run with bash)
            text = " ".join(v for v in params.values() if isinstance(v, str))
            if _LAUNCH_RE.search(text):
                target = next((params[k] for k in _FILE_KEYS if isinstance(params.get(k), str)), "?")
                self.launches.append(_one_line(f"[script] {target} contains: {_LAUNCH_RE.search(text).group(0)}",
                                               300))
        if name in _WAIT_TOOLS:
            return None
        self.tool_calls += 1
        err = info.get("error")
        if is_fuse_tool(name, params, self.fuse_name):
            self.fuse_calls += 1
            self.fuse_failed += int(bool(state == "ERROR" or err))
        exit_code = nonzero_exit_code(info.get("output"))
        if state == "ERROR" or err:
            self.tool_errors += 1
            self.consecutive_failures += 1
            msg = err.get("message") if isinstance(err, dict) else (err or "error")
            entry = _one_line(f"✗ {name}: {preview} -> {msg}", 160)
        elif exit_code is not None:
            self.consecutive_failures += 1
            entry = _one_line(f"✗ {name} (exit {exit_code}): {preview}", 160)
        else:
            self.consecutive_failures = 0
            entry = _one_line(f"✓ {name}: {preview}", 160)
        self.trace.append(entry)
        if len(self.history) < 1000:
            self.history.append(entry)

        if self.tool_calls >= self.max_tool_calls:
            return f"tool-call cap reached ({self.tool_calls}/{self.max_tool_calls})"
        if self.consecutive_failures >= self.max_consecutive_failures:
            return (f"{self.consecutive_failures} consecutive failed tool calls "
                    f"(cap {self.max_consecutive_failures})")
        return None


# --------------------------------------------------------------------------------------------
# Failure classification and result extraction
# --------------------------------------------------------------------------------------------

_AUTH_PATTERNS = ("authentication required", "not authenticated", "login required", "unauthenticated",
                  "please sign in", "sign in again", "reauthenticate", "invalid_grant")
_QUOTA_PATTERNS = ("quota exceeded", "quota reached", "individual quota", "exceeded your",
                   "resource_exhausted", "rate limit", "rate-limit",
                   "http 429", "status 429", "code 429", "too many requests")


def classify_failure(text: str, engine: Optional[str] = None) -> Optional[tuple[JobStatus, str]]:
    """Classify an error-channel text (never the agent's own text). `engine='codex'` uses the codex patterns."""
    from .quota import redact_emails

    if engine == "codex":
        from .codex_runner import classify_codex_failure

        return classify_codex_failure(text)
    if engine == "gemini_web":
        from .gemini_web_runner import classify_gemini_web_failure

        return classify_gemini_web_failure(text)
    scrubbed = redact_emails(text or "")
    lower = scrubbed.lower()
    if any(p in lower for p in _AUTH_PATTERNS):
        return (JobStatus.AUTH_REQUIRED,
                "Antigravity CLI sign-in expired or missing. The user must run interactive `agy` "
                "in a terminal to sign in, then retry.")
    if any(p in lower for p in _QUOTA_PATTERNS):
        return (JobStatus.QUOTA_EXCEEDED,
                f"Gemini quota or rate limit hit: {_one_line(scrubbed[-400:], 400)}")
    return None


def extract_report(result: dict[str, Any]) -> dict[str, Any]:
    """Structured report from a result event, falling back to parsing or wrapping the response text."""
    structured = result.get("structured_output")
    if isinstance(structured, dict):
        return structured
    response = str(result.get("response") or "").strip()
    if response:
        try:
            parsed = json.loads(response)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
    return {"outcome": "partial", "summary": response[:800] or "(agy returned no text)",
            "open_issues": ["agy did not return schema-conformant JSON; summary is raw response text."]}
