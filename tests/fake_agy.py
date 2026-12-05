"""Fake Antigravity CLI emitting the real agy 1.5.21 stream-json format (zero quota tests).

Behaviour is chosen by environment variables:
  FAKE_AGY_MODE      success | huge_output | plain_text | auth_error | quota_error | circuit_breaker |
                     nonzero_loop | slow
  FAKE_AGY_DELAY     seconds to sleep before the result (default 0.05; 'slow' sleeps 30)
  FAKE_AGY_PIDFILE   write own PID here (cancel tests)
  FAKE_AGY_ARGV_LOG  append argv as one JSON line here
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
        print("1.5.21-fake")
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
    if os.environ.get("FAKE_AGY_ARGV_LOG"):
        with open(os.environ["FAKE_AGY_ARGV_LOG"], "a", encoding="utf-8") as fh:
            fh.write(json.dumps(sys.argv[1:], ensure_ascii=False) + "\n")

    mode = os.environ.get("FAKE_AGY_MODE", "success")
    delay = float(os.environ.get("FAKE_AGY_DELAY", "0.05"))
    model = _arg("--model", "gemini-4-neon-high")
    conv_in = _arg("--conversation", "")
    conv = conv_in or f"conv-{uuid.uuid4().hex[:8]}"

    if mode == "auth_error":
        sys.stderr.write("Error: authentication required. Run interactive agy to sign in.\n")
        return 1
    if mode == "quota_error":
        sys.stderr.write("Error: RESOURCE_EXHAUSTED: quota exceeded for gemini-4-neon-high (HTTP 429).\n")
        return 1

    perm = "request-review" if mode == "no_permission" else "always-proceed"
    _emit({"event": "init", "conversation_id": conv,
           "init": {"model": model, "cwd": os.getcwd(), "tools": ["run_command"], "permission_mode": perm}})
    _step(conv, 0, "DONE", "user_input")
    _step(conv, 1, "DONE", "agent_response", usage={"input_tokens": 1000, "output_tokens": 50})

    if mode == "slow":
        _tool(conv, 2, "ssh -o BatchMode=yes gpu-host '/opt/gq/bin/gq submit /tmp/wf_job.json'")
        _step(conv, 3, "ACTIVE", "tool", tool_name="run_command",
              tool_info={"name": "run_command", "parameters": {"CommandLine": "ssh gpu-host sleep 30"}})
        time.sleep(30.0)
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
    fuse_used = os.environ.get("FAKE_AGY_FUSE_USED") == "1"
    report = {
        "outcome": "success",
        "summary": summary,
        "changes": [{"host": "gpu-host", "path": "/repo/train.py", "lines": "10-42", "what": "Updated loss"}],
        "checks": [{"name": "smoke", "result": "pass"}],
        "numbers": [{"name": "loss_end", "value": "1.7", "source": "gpu-host:/repo/log.json"}],
        "fuse_review": {"used": fuse_used, "calls": 1 if fuse_used else 0,
                        "findings": ["Missing .detach() on target branch"] if fuse_used else []},
    }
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
