"""Fake Antigravity CLI emitting the real agy 1.5.21 stream-json format (zero quota tests).

Behaviour is chosen by environment variables:
  FAKE_AGY_MODE      success | huge_output | plain_text | auth_error | quota_error | circuit_breaker |
                     nonzero_loop | slow | stall_once | stall_always | stall_then_recover | mcp_slow |
                     log_progress | log_bg_only | report_failed | report_blocked | clean_success |
                     park_sequence | park_invalid | park_extra_tools
  FAKE_AGY_PARK_TIMES number of turns to emit outcome='parked' before returning 'success' (default 1)
  FAKE_AGY_PARK_JSON  optional JSON object overriding the emitted `park` payload
  FAKE_AGY_CALL_LOG   append JSON line {pid, conv_in, conv, prompt, call_num} per invocation
  FAKE_AGY_DELAY     seconds to sleep before the result (default 0.05; 'slow' sleeps 30)
  FAKE_AGY_GATE_FILE path whose appearance unblocks 'stall_then_recover' (max wait 30s)
  FAKE_AGY_PIDFILE   write own PID here (cancel tests)
  FAKE_AGY_PIDS_LOG  append own PID (one per line) here (multi-attempt stall tests)
  FAKE_AGY_ARGV_LOG  append argv as one JSON line here
  FAKE_AGY_VERSION   version string returned by `--version` (default '1.5.21-fake')
  FAKE_AGY_VER_LOG   append a line here every time `--version` is called
  FAKE_AGY_HAS_FUSE  '1' -> `mcp list` shows ztc-fuse
  FAKE_AGY_FUSE_USED '1' -> report says ztc-fuse was used
"""

from __future__ import annotations

import json
import os
import sys
import time
import uuid


def _arg(flag: str, default: str = "") -> str:
    if flag in sys.argv:
        i = sys.argv.index(flag)
        if i + 1 < len(sys.argv):
            return sys.argv[i + 1]
    return default


def _emit(obj: dict) -> None:
    sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def _step(conv: str, idx: int, state: str, stype: str, **extra) -> None:
    su = {"conversation_id": conv, "step_index": idx, "state": state, "step_type": stype}
    su.update(extra)
    _emit({"event": "step_update", "step_update": su})


def _tool(conv: str, idx: int, cmd: str, *, error: str | None = None, exit_code: int = 0,
          output_text: str = "ok") -> None:
    params = {"CommandLine": cmd}
    _step(conv, idx, "ACTIVE", "tool", tool_name="run_command",
          tool_info={"name": "run_command", "parameters": params})
    if error:
        _step(conv, idx, "ERROR", "tool", tool_name="run_command",
              tool_info={"name": "run_command", "parameters": params,
                         "error": {"type": "TOOL_ERROR", "message": error}})
    else:
        _step(conv, idx, "DONE", "tool", tool_name="run_command",
              tool_info={"name": "run_command", "parameters": params,
                         "output": f"Command exited with code {exit_code}.\n\nCommand output:\n{output_text}\r\n"})


def main() -> int:
    if "--version" in sys.argv:
        if os.environ.get("FAKE_AGY_VER_LOG"):
            with open(os.environ["FAKE_AGY_VER_LOG"], "a", encoding="utf-8") as fh:
                fh.write("version\n")
        print(os.environ.get("FAKE_AGY_VERSION", "1.5.21-fake"))
        return 0
    if len(sys.argv) >= 3 and sys.argv[1] == "mcp" and sys.argv[2] == "list":
        print("ztc-fuse  stdio  enabled" if os.environ.get("FAKE_AGY_HAS_FUSE") == "1"
              else "No MCP servers configured.")
        return 0
    if len(sys.argv) >= 2 and sys.argv[1] == "models":
        print("Fetching available models...\ngemini-4-neon-high\tGemini 4 Neon (High)\n"
              "gemini-4-neon-xhigh\tGemini 4 Neon (XHigh)")
        return 0

    if os.environ.get("FAKE_AGY_PIDFILE"):
        with open(os.environ["FAKE_AGY_PIDFILE"], "w", encoding="utf-8") as fh:
            fh.write(str(os.getpid()))
    if os.environ.get("FAKE_AGY_PIDS_LOG"):
        with open(os.environ["FAKE_AGY_PIDS_LOG"], "a", encoding="utf-8") as fh:
            fh.write(f"{os.getpid()}\n")
    if os.environ.get("FAKE_AGY_ARGV_LOG"):
        with open(os.environ["FAKE_AGY_ARGV_LOG"], "a", encoding="utf-8") as fh:
            fh.write(json.dumps(sys.argv[1:], ensure_ascii=False) + "\n")

    mode = os.environ.get("FAKE_AGY_MODE", "success")
    delay = float(os.environ.get("FAKE_AGY_DELAY", "0.05"))
    model = _arg("--model", "gemini-4-neon-high")
    log_file = _arg("--log-file", "")
    conv_in = _arg("--conversation", "")
    conv = conv_in or f"conv-{uuid.uuid4().hex[:8]}"

    if mode == "auth_error":
        sys.stderr.write("Error: authentication required. Run interactive agy to sign in.\n")
        return 1
    if mode == "quota_error":
        sys.stderr.write("Error: RESOURCE_EXHAUSTED: quota exceeded for gemini-4-neon-high (HTTP 429).\n")
        return 1

    perm = "request-review" if mode == "no_permission" else "always-proceed"
    if conv_in and os.environ.get("FAKE_AGY_REJECT_MODEL_SWITCH") == "1":
        orig_m = os.environ.get("FAKE_AGY_ORIG_MODEL", "gemini-4-neon-xhigh")
        if model != orig_m:
            msg = os.environ.get(
                "FAKE_AGY_REJECT_MODEL_MSG",
                f"Error: cannot switch model from {orig_m} to {model} when resuming conversation.",
            )
            sys.stderr.write(msg + "\n")
            return 1
    init_model = os.environ.get("FAKE_AGY_FORCE_INIT_MODEL") if conv_in else None
    _emit({"event": "init", "conversation_id": conv,
           "init": {"model": init_model or model, "cwd": os.getcwd(), "tools": ["run_command"], "permission_mode": perm}})
    _step(conv, 0, "DONE", "user_input")
    _step(conv, 1, "DONE", "agent_response", usage={"input_tokens": 1000, "output_tokens": 50})

    if mode == "slow":
        _tool(conv, 2, "ssh -o BatchMode=yes gpu-host '/opt/gq/bin/gq submit /tmp/wf_job.json'")
        _step(conv, 3, "ACTIVE", "tool", tool_name="run_command",
              tool_info={"name": "run_command", "parameters": {"CommandLine": "ssh gpu-host sleep 30"}})
        time.sleep(30.0)
        return 0
    if mode == "stall_once" and not conv_in:
        if log_file:
            with open(log_file, "a", encoding="utf-8") as lfh:
                lfh.write("W1205 09:20:00.000000 1 retry.go:55] HTTP 429 retry backoff 4s\n")
                lfh.flush()
        _tool(conv, 2, "ssh -o BatchMode=yes gpu-host '/opt/gq/bin/gq submit /tmp/wf_stall.json'")
        _tool(conv, 3, "python check.py", error="transient error")
        _step(conv, 4, "ACTIVE", "tool", tool_name="run_command",
              tool_info={"name": "run_command", "parameters": {"CommandLine": "ssh -o BatchMode=yes gpu-host stuck_step"}})
        time.sleep(60.0)
        return 0
    if mode == "stall_always":
        _step(conv, 2, "ACTIVE", "tool", tool_name="run_command",
              tool_info={"name": "run_command", "parameters": {"CommandLine": "ssh -o BatchMode=yes gpu-host eternal_hang"}})
        time.sleep(60.0)
        return 0
    if mode == "stall_then_recover" and not conv_in:
        params = {"CommandLine": "ssh -o BatchMode=yes gpu-host 'python eval.py --epochs 5'"}
        _step(conv, 2, "ACTIVE", "tool", tool_name="run_command",
              tool_info={"name": "run_command", "parameters": params})
        gate = os.environ.get("FAKE_AGY_GATE_FILE", "")
        if gate:
            end_t = time.monotonic() + 30.0
            while time.monotonic() < end_t and not os.path.exists(gate):
                time.sleep(0.05)
        else:
            time.sleep(delay)
        _step(conv, 2, "DONE", "tool", tool_name="run_command",
              tool_info={"name": "run_command", "parameters": params,
                         "output": "Command exited with code 0.\n\nCommand output:\neval_done\r\n"})
    if mode == "mcp_slow":
        mcp_params = {"ServerName": "ztc-fuse", "ToolName": "delegate", "Arguments": '{"prompt": "review"}'}
        _step(conv, 10, "ACTIVE", "tool", tool_name="call_mcp_tool",
              tool_info={"name": "call_mcp_tool", "parameters": mcp_params})
        # Finish a parallel built-in tool while MCP stays ACTIVE to ensure MCP allowance is preserved.
        _tool(conv, 11, "echo parallel_ok", output_text="parallel_ok")
        time.sleep(delay)
        _step(conv, 10, "DONE", "tool", tool_name="call_mcp_tool",
              tool_info={"name": "call_mcp_tool", "parameters": mcp_params, "output": "1. ok"})
    if mode == "log_progress" and log_file:
        deadline = time.monotonic() + delay
        n = 0
        while time.monotonic() < deadline:
            n += 1
            with open(log_file, "a", encoding="utf-8") as lfh:
                lfh.write(
                    f"I1205 09:23:{n:02d}.000000 1 http_helpers.go:817] "
                    f"URL: https://example.invalid/v1internal:streamGenerateContent?alt=sse Trace: 0x{n:x}\n"
                )
                lfh.flush()
            time.sleep(0.35)
    if mode == "log_bg_only" and not conv_in and log_file:
        bg_lines = [
            "I1205 09:24:01.000000 1 http_helpers.go:817] URL: https://example.invalid/v1internal:fetchAvailableModels\n",
            "I1205 09:24:02.000000 1 http_helpers.go:817] URL: https://example.invalid/v1internal:loadCodeAssist\n",
            "I1205 09:24:03.000000 1 auth.go:42] token refreshed\n",
        ]
        for i in range(200):
            with open(log_file, "a", encoding="utf-8") as lfh:
                lfh.write(bg_lines[i % len(bg_lines)])
                lfh.flush()
            time.sleep(0.3)
        return 0
    if mode == "circuit_breaker":
        for i in range(2, 30):
            _tool(conv, i, "python train.py", error="CUDA OOM")
            time.sleep(0.01)
        return 0
    if mode == "nonzero_loop":
        for i in range(2, 30):
            _tool(conv, i, "ls /missing", exit_code=2)
            time.sleep(0.01)
        return 0

    if mode in ("park_sequence", "park_invalid", "park_extra_tools"):
        log_path = os.environ.get("FAKE_AGY_CALL_LOG", "")
        call_num = 1
        if log_path:
            if os.path.exists(log_path):
                with open(log_path, encoding="utf-8") as cfh:
                    call_num = sum(1 for ln in cfh if ln.strip()) + 1
            with open(log_path, "a", encoding="utf-8") as cfh:
                cfh.write(json.dumps({
                    "pid": os.getpid(),
                    "model": model,
                    "conv_in": conv_in,
                    "conv": conv,
                    "prompt": _arg("-p", ""),
                    "call_num": call_num,
                }, ensure_ascii=False) + "\n")
        else:
            call_num = 2 if conv_in else 1
        # Emit distinct verifiable numbers per turn so cross-turn verification is tested.
        if call_num == 1:
            _tool(conv, 2, "ssh -o BatchMode=yes gpu-box 'gq submit job_1'",
                  output_text='submitted job_1 {"baseline_loss": 2.418}')
        else:
            _tool(conv, 2, f"ssh -o BatchMode=yes gpu-box 'cat /work/metrics_{call_num}.json'",
                  output_text=f'{{"final_acc": 0.942, "turn": {call_num}}}')
        if mode == "park_extra_tools" and call_num >= 2:
            for ti in range(10, 22):
                _tool(conv, ti, f"echo step_{ti}", output_text=f"step_{ti}")
        park_times = int(os.environ.get("FAKE_AGY_PARK_TIMES", "1"))
        raw_pjson = os.environ.get("FAKE_AGY_PARK_JSON", "")
        if mode == "park_invalid":
            park_obj = json.loads(raw_pjson) if raw_pjson else {
                "wait_for": [{"host": "evil-host", "gq_ids": ["j1"]}],
                "resume_prompt": "should be rejected",
            }
            report = {
                "outcome": "parked",
                "summary": "Attempted invalid park request.",
                "changes": [],
                "checks": [{"name": "submit", "result": "pass"}],
                "numbers": [{"name": "baseline_loss", "value": "2.418", "source": "gpu-box:gq submit job_1"}],
                "park": park_obj,
            }
        elif call_num <= park_times:
            park_obj = json.loads(raw_pjson) if raw_pjson else {
                "wait_for": [{"host": "gpu-box", "gq_ids": ["job_1"]}],
                "resume_prompt": f"Collect results after park #{call_num} and report final_acc.",
                "max_hours": 1.0,
                "poll_seconds": 60,
            }
            report = {
                "outcome": "parked",
                "summary": f"Launched remote job_1; parking (turn {call_num}).",
                "changes": [],
                "server_jobs": [{"host": "gpu-box", "id": "job_1", "kind": "gq", "state": "running"}],
                "checks": [{"name": "submit", "result": "pass"}],
                "numbers": [{"name": "baseline_loss", "value": "2.418", "source": "gpu-box:gq submit job_1"}],
                "park": park_obj,
            }
        else:
            report = {
                "outcome": "success",
                "summary": f"Completed after {call_num - 1} park(s) in {conv}.",
                "changes": [],
                "server_jobs": [{"host": "gpu-box", "id": "job_1", "kind": "gq", "state": "done"}],
                "checks": [{"name": "eval", "result": "pass"}],
                "numbers": [
                    {"name": "baseline_loss", "value": "2.418", "source": "gpu-box:gq submit job_1"},
                    {"name": "final_acc", "value": "0.942", "source": f"gpu-box:/work/metrics_{call_num}.json"},
                ],
                "fuse_review": {"used": False, "calls": 0},
            }
        raw_notes = os.environ.get("FAKE_AGY_NOTES_JSON", "")
        if raw_notes:
            report["notes_suggestions"] = json.loads(raw_notes)
        text = json.dumps(report, ensure_ascii=False)
        _step(conv, 3, "DONE", "agent_response", text_delta=text + "\n")
        _step(conv, 4, "DONE", "finish")
        _emit({"event": "result", "result": {
            "conversation_id": conv, "status": "SUCCESS", "response": text + "\n",
            "structured_output": report, "duration_seconds": delay, "num_turns": 1,
            "usage": {"input_tokens": 500, "output_tokens": 120, "total_tokens": 620},
        }})
        return 0

    if mode not in ("mcp_slow", "log_progress", "stall_then_recover"):
        time.sleep(delay)
    _tool(conv, 2, "ssh -o BatchMode=yes gpu-host 'gq top'")
    _tool(conv, 5, "ssh -o BatchMode=yes gpu-host 'cat /repo/log.json'", output_text='{"loss_end": 1.7}')
    if os.environ.get("FAKE_AGY_FUSE_USED") == "1":  # agy routes MCP tools through call_mcp_tool
        params = {"ServerName": "ztc-fuse", "ToolName": "delegate", "Arguments": '{"prompt": "review"}'}
        _step(conv, 6, "ACTIVE", "tool", tool_name="call_mcp_tool",
              tool_info={"name": "call_mcp_tool", "parameters": params})
        _step(conv, 6, "DONE", "tool", tool_name="call_mcp_tool",
              tool_info={"name": "call_mcp_tool", "parameters": params, "output": "1. [major] missing .detach()"})
    summary = f"Executed via {model} (resumed={bool(conv_in)})."
    if mode == "huge_output":
        summary = "X" * 8000
    fuse_used = os.environ.get("FAKE_AGY_FUSE_USED") == "1" or mode == "mcp_slow"
    outcome = "success"
    if mode == "report_failed":
        outcome = "failed"
    elif mode == "report_blocked":
        outcome = "blocked"
    changes = ([] if mode == "clean_success" else
               [{"host": "gpu-host", "path": "/repo/train.py", "lines": "10-42", "what": "Updated loss"}])
    report = {
        "outcome": outcome,
        "summary": summary,
        "changes": changes,
        "checks": [{"name": "smoke", "result": "pass"}],
        "numbers": [{"name": "loss_end", "value": "1.7", "source": "gpu-host:/repo/log.json"}],
        "fuse_review": {"used": fuse_used, "calls": 1 if fuse_used else 0,
                        "findings": ["Missing .detach() on target branch"] if fuse_used else []},
    }
    raw_notes = os.environ.get("FAKE_AGY_NOTES_JSON", "")
    if raw_notes:
        report["notes_suggestions"] = json.loads(raw_notes)
    text = json.dumps(report, ensure_ascii=False)
    _step(conv, 3, "DONE", "agent_response", text_delta=text + "\n")
    _step(conv, 4, "DONE", "finish")
    result = {"conversation_id": conv, "status": "SUCCESS", "response": text + "\n",
              "duration_seconds": delay, "num_turns": 1,
              "usage": {"input_tokens": 1200, "output_tokens": 250, "total_tokens": 1450}}
    if mode == "plain_text":
        result["response"] = "Done, but no JSON here."
    else:
        result["structured_output"] = report
    _emit({"event": "result", "result": result})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
