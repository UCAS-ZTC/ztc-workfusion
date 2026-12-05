# Independent code review: ztc-workfusion v0.2 (read-only)

You review a small Python MCP server. Find correctness bugs. Do not edit files.

## What the software does
A Claude Code coordinator (Windows 11, Git Bash shell) calls this stdio MCP server to run engineering jobs on the
unmodified Antigravity CLI `agy.exe` (Gemini model). Each job is executed by a *detached* runner process
(`python -m ztc_workfusion.runner <job_dir>`) so that it survives restarts of the MCP server. All state is on disk:
`<workspace>/.workfusion/jobs/<job_id>/{spec.json,status.json,prompt.md,stream.ndjson,stderr.log,full_result.json,
runner.lock,cancel.request}` plus `<state_dir>/{jobs/<id>.json, sessions.json, locks/...}`.
Cross-process coordination uses OS file locks (msvcrt.locking on Windows; released by the OS when a process dies):
`runner.lock` = runner liveness, `locks/slot_<i>.lock` = max concurrent agy jobs,
`locks/session_<slug>.lock` + `locks/queues/<slug>/<created_ns>_<job_id>.json` = FIFO, one turn at a time per
`session_key`. The coordinator waits for a job with a background shell command
`python -m ztc_workfusion.cli wait <job_id>` (blocks until a terminal status, prints a <=4 KB JSON).

## Facts about agy 1.5.21 (measured, treat as given)
- `agy -p ... --output-format stream-json` prints NDJSON: `init` (conversation_id, init.permission_mode),
  `step_update` (step_index, state ACTIVE|DONE|ERROR, step_type user_input|agent_response|tool|finish, tool_name,
  tool_info{parameters, output | error{type,message}}, usage), and a final `result` (status "SUCCESS",
  response, structured_output when --json-schema is given, usage). Real recording:
  `tests/fixtures/agy_stream_probe.ndjson`.
- A failed tool call is state ERROR. A shell command with non-zero exit is state DONE with output starting
  "Command exited with code N.".
- `--settings <file>` rejects unknown keys (e.g. "$schema") and exits 1. `{"toolPermission":"always-proceed"}`
  gives permission_mode always-proceed; without it headless runs use "request-review".
- agy runs shell commands in Windows PowerShell; it auto-loads GEMINI.md / AGENTS.md from its cwd.

## Files to read (read them all in ONE batch of parallel tool calls, then think)
`src/ztc_workfusion/config.py, fsutil.py, models.py, jobstore.py, session_store.py, process_utils.py,
agy_runner.py, runner.py, job_manager.py, cli.py, server.py`, `config/agy_worker_settings.json`,
`schemas/cv_report_schema.json`, `tests/test_workfusion.py`, `tests/fake_agy.py`.

## What to look for
- Races between the MCP server, the CLI and runners (status.json writes, cancel, orphan detection,
  lock probing, session FIFO, sessions.json updates); jobs that could hang forever, run twice, run out of order,
  or end with a wrong terminal status.
- Windows specifics: process creation flags (console windows, job-object breakaway), taskkill of process trees,
  msvcrt.locking semantics, os.replace sharing violations, encodings (UTF-8, Chinese paths), PowerShell.
- Stream parsing / circuit breaker / failure classification against the agy facts above.
- Payload truncation guaranteeing the size bound; information the coordinator needs that could be lost.
- Anything in the prompt brief or MCP tool descriptions that would mislead the Gemini agent or the coordinator.

## Output
A numbered list, most severe first. For each: file:line, the concrete failure scenario (inputs/timing -> wrong
result), severity (bug / risk / nit), and a minimal fix. Say plainly if you find nothing serious. At most 900 words.
