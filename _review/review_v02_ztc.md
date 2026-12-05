# ztc-fuse review round 1 (Opus 5.5 xhigh, 2026-12-05) — findings and coordinator disposition

1. job_manager snapshot/cancel kill recorded agy_pid -> PID reuse can kill unrelated process. ACCEPTED: identity (image + creation time) check, kill_if_same.
2. agy lifetime not tied to runner (runner crash/kill leaves agy running; children of a finished agy linger). ACCEPTED: Windows Job object KILL_ON_JOB_CLOSE, try/finally kill, best-effort progress writes. Verified with real agy: pwsh.exe is a direct child of agy.exe.
3. Terminal status written before full_result.json; snapshot converts unreadable status. ACCEPTED: full_result first, status last (commit); skip conversion when status unreadable.
4. CLAUDECODE, PYTHONPATH, VIRTUAL_ENV, venv PATH leak into agy. ACCEPTED.
5. ask_* tools in headless; permission_mode not checked; missing settings/schema silently skipped; no real agy run with settings. PARTLY: headless rule added; fail fast if permission_mode != always-proceed; submit rejects missing/invalid settings or schema. No real-agy run in health check (costs Gemini quota); the settings file was verified with real agy on 2026-12-05 (permission_mode always-proceed).
6. Truncation by characters, not bytes; fallback loses outcome / needs_decision / server_jobs; fallback size unchecked; CLI note after truncation. ACCEPTED.
7. Cancelled / timeout / broken jobs lose information about remote launches. ACCEPTED: launch_commands (gq submit, nohup, tmux, setsid, sbatch, Start-Process) kept in status/full_result/cancel response; full tool_history in full_result; cancel description says remote work keeps running.
8. Reset during a running turn undone by upsert; resumes_previous_turn wrong for queued turn. ACCEPTED: compare-and-set upsert; resumes_previous_turn also true when an earlier turn is pending.
9. Single kill attempt; readline may block. PARTLY: re-kill (TerminateJobObject + taskkill) every 10 s after a stop; not closing stdout from another thread (BufferedReader lock deadlock risk).
10. read_only only a prompt rule; /tmp scratch conflicts with read-only; artifacts mixed with control files. ACCEPTED: description says prompt-level; read-only allows /tmp/wf_<job_id>_*; artifacts/ subdir.
11. wait_command import path. ACCEPTED: PYTHONPATH prefix.
12. Breakaway failure silent. ACCEPTED: submit warning.
13. Exploratory non-zero exits; wait tools count. PARTLY: wait/command_status/wait_5_seconds excluded from cap and streak; dedupe by step_index; exit code matched at output start. Threshold 8 kept.
14. Nits: runner stderr to file (ACCEPTED, runner_stderr.log); SUCCESS result before a cancel/timeout is kept (ACCEPTED); ERROR on non-tool steps captured for classification (ACCEPTED).
