"""Fake OpenAI Codex CLI emitting the `codex exec --json` JSONL schema (zero-quota tests).

Schema: codex-cli 0.177.3 `exec --json` as observed on real signed-in runs (2026-12-12): thread.started /
turn.started / item.started|completed / turn.completed{usage incl. cache_write_input_tokens} / turn.failed /
error; item types agent_message (final one with "phase": "final_answer"), command_execution (POSIX-quoted
`"C:\\...\\pwsh.exe" -Command '<script>'`, CRLF output), file_change (absolute paths), error (warning item),
reasoning. Usage is per turn (a resumed tiny turn reported ~the same input_tokens, not the sum).

Behaviour is chosen by environment variables:
  FAKE_CODEX_MODE       success | no_json_then_json | quota | quota_then_success | auth | auth_then_success |
                        thread_lost | fail_no_work | model_not_found | slow   (default success)
  FAKE_CODEX_FAILS      number of failing calls for *_then_success modes (default 1)
  FAKE_CODEX_QUOTA_MSG  usage-limit message (default: "You've hit your usage limit ... try again in 1 seconds.")
  FAKE_CODEX_CALL_LOG   append one JSON line per `exec` call: {argv, stdin, cwd, thread_in, thread, env}
  FAKE_CODEX_COUNTER    counter file for *_then_success modes (default: <cwd>/.fake_codex_calls)
  FAKE_CODEX_LOGIN      in | out | plus   (`login status` output; default in)
  FAKE_CODEX_VALUE      number printed by the fake command (default 0.8731)
  FAKE_CODEX_DELAY      seconds to sleep before the final message (default 0.02; slow = 30)
  FAKE_CODEX_OUTCOME    report outcome (default success)
"""

from __future__ import annotations

import json
import os
import sys
import time
import uuid

_ENV_KEYS = ("ZTC_WF_JOB_ID", "ZTC_WF_JOB_DIR", "OPENAI_API_KEY", "CODEX_API_KEY", "CLAUDECODE",
             "ANTHROPIC_API_KEY", "CODEX_MANAGED_BY_NPM", "PYTHONUTF8")


def _emit(obj: dict) -> None:
    sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def _count_call() -> int:
    path = os.environ.get("FAKE_CODEX_COUNTER") or os.path.join(os.getcwd(), ".fake_codex_calls")
    n = 0
    try:
        with open(path, encoding="utf-8") as fh:
            n = int(fh.read().strip() or 0)
    except (OSError, ValueError):
        n = 0
    n += 1
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(str(n))
    return n


def _cmd(idx: int, script: str, output: str, exit_code: int = 0) -> None:
    command = f'"C:\\\\Program Files\\\\PowerShell\\\\7\\\\pwsh.exe" -Command \'{script}\''
    item = {"id": f"item_{idx}", "type": "command_execution", "command": command, "aggregated_output": "",
            "exit_code": None, "status": "in_progress"}
    _emit({"type": "item.started", "item": item})
    done = dict(item, aggregated_output=output, exit_code=exit_code,
                status="completed" if exit_code == 0 else "failed")
    _emit({"type": "item.completed", "item": done})


def _report(value: str, thread: str, call: int) -> dict:
    return {
        "outcome": os.environ.get("FAKE_CODEX_OUTCOME", "success"),
        "summary": f"codex fake finished (call {call}, thread {thread[:8]}).",
        "changes": [],
        "checks": [{"name": "smoke", "result": "pass"}],
        "numbers": [{"name": "accuracy", "value": value, "source": "local:python -c print(accuracy)"}],
        "server_jobs": [],
        "artifacts": [],
        "fuse_review": {"used": False, "calls": 0},
        "open_issues": [],
        "needs_decision": [],
    }


def main() -> int:
    argv = sys.argv[1:]
    if argv[:1] == ["--version"]:
        print("codex-cli 0.153.4-fake")
        return 0
    if argv[:2] == ["login", "status"]:
        mode = os.environ.get("FAKE_CODEX_LOGIN", "in")
        if mode == "out":
            print("Not logged in")
            return 1
        plan = " (Plus plan)" if mode == "plus" else ""
        sys.stderr.write(f"Logged in using ChatGPT - secret.owner@example.com{plan}\n")
        return 0
    if argv[:1] != ["exec"]:
        sys.stderr.write(f"fake codex: unsupported argv {argv}\n")
        return 2
    resume = len(argv) > 1 and argv[1] == "resume"
    prompt = sys.stdin.read() if argv and argv[-1] == "-" else ""
    thread_in = argv[-2] if resume else None
    thread = thread_in or str(uuid.uuid4())
    mode = os.environ.get("FAKE_CODEX_MODE", "success")
    log = os.environ.get("FAKE_CODEX_CALL_LOG")
    call = _count_call()
    if log:
        with open(log, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({
                "argv": argv, "stdin": prompt, "cwd": os.getcwd(), "thread_in": thread_in, "thread": thread,
                "call": call, "env": {k: os.environ.get(k) for k in _ENV_KEYS},
            }, ensure_ascii=False) + "\n")
    fails = int(os.environ.get("FAKE_CODEX_FAILS", "1"))
    value = os.environ.get("FAKE_CODEX_VALUE", "0.8731")
    delay = 30.0 if mode == "slow" else float(os.environ.get("FAKE_CODEX_DELAY", "0.02"))

    if mode == "thread_lost" and resume:
        sys.stderr.write(f"Error: thread not found: {thread_in}\n")
        _emit({"type": "error", "message": f"thread/resume failed: no rollout found for thread id {thread_in}"})
        return 1
    if mode in ("quota", "quota_then_success") and (mode == "quota" or call <= fails):
        msg = os.environ.get(
            "FAKE_CODEX_QUOTA_MSG",
            "You've hit your usage limit. Upgrade to Pro (https://chatgpt.com/explore/pro), or try again in 1 seconds.",
        )
        _emit({"type": "thread.started", "thread_id": thread})
        _emit({"type": "turn.started"})
        _emit({"type": "error", "message": msg})
        _emit({"type": "turn.failed", "error": {"message": msg}})
        return 1
    if mode in ("auth", "auth_then_success") and (mode == "auth" or call <= fails):
        msg = "unexpected status 401 Unauthorized: Your access token could not be refreshed. Please log in again."
        _emit({"type": "thread.started", "thread_id": thread})
        _emit({"type": "turn.started"})
        _emit({"type": "turn.failed", "error": {"message": msg}})
        return 1
    if mode == "model_not_found":
        msg = json.dumps({"type": "error", "status": 400, "error": {
            "type": "invalid_request_error", "code": "model_not_found",
            "message": "The 'gpt-x' model is not supported when using Codex with a ChatGPT account.",
            "subreason": "model_not_in_accessible_catalog"}})
        _emit({"type": "thread.started", "thread_id": thread})
        _emit({"type": "turn.started"})
        _emit({"type": "error", "message": msg})
        _emit({"type": "turn.failed", "error": {"message": msg}})
        return 1
    if mode == "fail_no_work":
        _emit({"type": "thread.started", "thread_id": thread})
        _emit({"type": "turn.started"})
        _emit({"type": "turn.failed", "error": {"message": "stream disconnected before completion: model error"}})
        return 1

    _emit({"type": "thread.started", "thread_id": thread})
    _emit({"type": "turn.started"})
    _emit({"type": "item.completed", "item": {"id": "item_0", "type": "reasoning", "text": "**Planning**"}})
    _emit({"type": "item.completed", "item": {"id": "item_w", "type": "error",
                                               "message": "Model metadata for `gpt-fake` not found; using defaults."}})
    _cmd(1, "python -c print(accuracy)", f"accuracy={value}\r\n")
    _cmd(2, "Get-Item missing.txt", "Get-Item: Cannot find path\r\n", exit_code=1)
    with open("codex_fake_out.txt", "w", encoding="utf-8") as fh:
        fh.write(f"accuracy={value}\n")
    _emit({"type": "item.completed", "item": {"id": "item_3", "type": "file_change", "status": "completed",
                                               "changes": [{"path": os.path.abspath("codex_fake_out.txt"),
                                                            "kind": "add"}]}})
    time.sleep(delay)
    if mode == "no_json_then_json" and "ONLY that JSON object" not in prompt:
        text = "All done: accuracy is " + value + "."
    else:
        text = json.dumps(_report(value, thread, call), ensure_ascii=False)
    _emit({"type": "item.completed", "item": {"id": "item_4", "type": "agent_message", "text": text,
                                               "phase": "final_answer"}})
    _emit({"type": "turn.completed", "usage": {"input_tokens": 1200, "cached_input_tokens": 200,
                                                "cache_write_input_tokens": 0, "output_tokens": 300,
                                                "reasoning_output_tokens": 50}})
    return 0


if __name__ == "__main__":
    sys.exit(main())
