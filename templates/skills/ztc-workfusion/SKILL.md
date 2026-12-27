---
name: ztc-workfusion
description: >-
  Delegate thorough, unconstrained-token software and research engineering tasks to
  Gemini (Antigravity CLI `agy.exe`, default `gemini-4-neon-xhigh`) through the
  `ztc_workfusion` MCP server, then independently verify results, diffs, and full
  artifacts under Producer != Verifier. Use when orchestrating non-trivial coding,
  refactoring, debugging, test suites, or multi-file investigation from GPT-6.3-Astra
  (Codex Desktop/CLI) or Claude Code.
---

# ztc-workfusion — Delegating Thorough Engineering Work to Gemini

Use `ztc_workfusion` to hand non-trivial engineering work to **Gemini 4 Neon (`xhigh`)** in a detached background runner, then independently inspect and verify what Gemini actually did before accepting or shipping.

## 1. Core Principles

- **Role split**:
  - **Orchestrator & Independent Verifier (GPT-6.3-Astra / Claude)**: sets architecture, acceptance criteria, edge-case constraints, and scope; delegates thorough implementation/investigation; audits real tool evidence, diffs, and full artifacts; makes final decisions.
  - **Deep Engineer (Gemini `gemini-4-neon-xhigh`)**: reads the full relevant codebase carefully ("slow, thorough, complete engineering" / 慢工出细活), thinks deeply with unconstrained thinking budget, writes complete well-tested code, and reports verified evidence.
- **No self-recursion**: When hosted in Codex (GPT-6.3-Astra), `ztc_workfusion` strictly exposes **Gemini (`agy`)** models only and blocks GPT/Codex worker dispatch. Never try to delegate back to GPT through `ztc_workfusion`.
- **Producer != Verifier & Anti-Silent-Success**:
  - Never trust a summary or `exit 0` alone.
  - Always check `verification.flags_blocking` first, inspect full outputs with `wf_read_artifact`, spot-check raw tool outputs with `wf_audit_task`, and read the real modified files/diffs yourself.
  - Instruct Gemini never to truncate test or diagnostic output with `| head` / `| tail` in ways that hide counts or failures.

## 2. Discovering & Calling Tools in Codex (`code_mode_only`)

In Codex, MCP tools are registered under the `mcp__ztc_workfusion__*` namespace (for example `tools.mcp__ztc_workfusion__wf_submit_task(...)`). Run `wf_health_check()` once if you have not verified server status in the current thread.

Key tools:
- `wf_submit_task`: launch a detached Gemini job (`job_id` + `wait_command`).
- `wf_poll_task`: bounded server-side wait (`wait_seconds=45`) or instant status snapshot.
- `wf_read_artifact`: read complete untruncated `full_result`, `prompt`, `runner_log`, `stderr`, `stream_tail`, `list_artifacts`, or `artifacts/<relpath>` with byte pagination (`offset_bytes`, `max_bytes`).
- `wf_audit_task`: inspect deterministic `verification` evidence lines, command logs, and source-file re-reads.
- `wf_supervise_task`: `wait` / `set_stall` / `nudge` / `unpark` / `cancel` on active jobs, or **`continue`** on failed/partial/flagged terminal jobs (reuses `job_id` and Gemini conversation!).
- `wf_digest` / `wf_list_jobs` / `wf_workstreams` / `wf_notes` / `wf_manage_sessions` / `wf_cancel_task`.

## 3. Standard Workflow

### Step 1 — Submit a Self-Contained Thorough Brief (`wf_submit_task`)
- **`model`**: omit (defaults to `gemini-4-neon-xhigh` on Codex) or pass `"gemini-4-neon-xhigh"` for all non-trivial engineering; use `"gemini-4-neon-high"` only for small mechanical edits.
- **`brief_template`**: pass `"engineering"` for general software engineering tasks (or `"experiment"` / `"readout"` / `"code_change"` / `"survey"` for research workflows).
- **`workspace_dir`**: pass the exact target project root directory (important in Codex, where `ztc_workfusion` is typically registered globally without pinning a single workspace).
- **`session_key`**: reuse one stable slug per workstream (e.g. `"auth-refactor"`, `"bugfix-parser"`) so follow-up turns resume Gemini's existing conversation.
- **`write_scope`**: declare writable paths/globs on every non-read-only task (e.g. `["src/pkg/**", "tests/**"]`) to prevent parallel jobs from stepping on each other; pass `read_only=True` for pure audits/investigations.
- **`ssh_hosts`**: pass `[]` for pure local engineering tasks (disables SSH).
- **`gpu_build`**: optional boolean (default `false`), available on every calling harness (`agy`, `codex`, `claude`, `cursor`, CLI). Pass `true` to offload heavy compilation, builds, bundling, typechecking, linting, packaging, and full test suites to `GPU-CRSC` (`/mnt/data2/zhangtiancong/engine/build`) via `ztc-build` / `remote-build.ps1`. Leave `ssh_hosts` unset or include `GPU-CRSC` (combining `gpu_build=true` with `ssh_hosts=[]` is rejected). Keep Windows-native MSVC/Win32/WinUI/.NET builds, native addons, real GUI testing, and final code signing on Windows, and report Linux vs Windows-native boundaries truthfully.
- **`fuse_review`**:
  - Pass `"off"` when **you (GPT-6.3-Astra) are the independent cross-family verifier** reviewing Gemini's diffs directly (also hard-denies `ztc-fuse` in Gemini's session permissions).
  - Pass `"auto"` or `"required"` only when you want Gemini to also invoke a third-family Claude Opus 5.5 code review via `ztc-fuse`.
- In `task_spec`, state clearly: **Objective**, **Files to read first**, **Design/edge-case requirements**, **Verification commands to run in full**, **Do-not-touch boundaries**, and **What to put in `details` / `artifacts/`**.

### Step 2 — Wait Without Losing Progress
- **Preferred in Codex**: call `wf_poll_task(job_id, wait_seconds=45)` (repeating while status is `QUEUED` / `RUNNING` / `PARKED` — keeping each call `<= 45s` stays safely inside Codex MCP tool timeouts), **OR** run the returned PowerShell `wait_command` (`exit 0` = finished, `exit 4` = `stall_alert`, `exit 5` = `PARKED` with `--return-on-park`).
- **On `stall_alert`** (Gemini is NOT killed automatically): inspect `alert.diagnostics` (active tool, child CPU/IO, log tail). Decide via `wf_supervise_task`:
  - `action="wait"` (let legitimate deep work/builds keep running),
  - `action="set_stall"` (adjust threshold 3–720 min at any time),
  - `action="nudge"` (interrupt stuck process tree and resume same conversation with `message`),
  - `action="cancel"` (stop local process tree).

### Step 3 — Inspect Complete Evidence & Independently Verify
1. Check `verification.flags_blocking` and `verification.flags_info` first.
2. Check `report.outcome`, `report.checks`, `report.changes`, `report.numbers`, `report.open_issues`, and `report.needs_decision`.
3. **Never rely on truncated previews**: whenever `truncated` is true, or whenever you need Gemini's full engineering narrative (`report.details`), diffs, or test logs, call:
   - `wf_read_artifact(job_id, target="full_result")` (paginate with `offset_bytes=next_offset_bytes` until `eof == true`)
   - `wf_read_artifact(job_id, target="list_artifacts")` -> `wf_read_artifact(job_id, target="artifacts/<file>")`
   - `wf_audit_task(job_id)` to verify reported numbers and commands against raw `stream.ndjson`.
4. Read modified source files / `git diff` directly and run independent verification checks if anything looks suspicious.

### Step 4 — Recover In-Place (`continue`) Rather Than Restarting
- If a job ends in `FAILED`, `STALLED`, `CANCELLED`, `QUOTA_EXCEEDED`, `CIRCUIT_BROKEN`, `AUTH_REQUIRED`, or non-clean `SUCCESS` (`partial`/`blocked`/`failed`, unresolved `needs_decision`, or blocking flags):
  - Prefer `wf_supervise_task(job_id, action="continue", message="<specific fixes or clarifications>")` — reuses the same `job_id` and Gemini conversation, archives the prior attempt to `attempts/<n>/`, and saves input tokens.
- Only call `wf_manage_sessions(action="reset", session_key=...)` when intentionally abandoning prior conversation context.
