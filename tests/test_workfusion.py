"""Tests for ztc-workfusion (zero Gemini quota: a fake agy emits the real stream-json format)."""

from __future__ import annotations

import asyncio
import inspect
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from ztc_workfusion.agy_runner import (StreamTracker, build_clean_worker_env, build_prompt_document,
                                       classify_failure, extract_report, mcp_tool_server)
from ztc_workfusion.config import DEFAULT_WINDOWS_AGY_PATH, WorkfusionConfig, read_mcp_timeout
from ztc_workfusion.job_manager import JobManager
from ztc_workfusion.jobstore import JobFiles, read_resolution, read_status
from ztc_workfusion.models import TERMINAL_VALUES, JobStatus, is_terminal_value
from ztc_workfusion.process_utils import kill_process_tree, pid_alive, truncate_json_payload, utf8_size
from ztc_workfusion.runner import AgyLogTailer, stall_deadline
from ztc_workfusion.server import build_instructions, create_server

REPO_ROOT = Path(__file__).resolve().parents[1]
FAKE_AGY = REPO_ROOT / "tests" / "fake_agy.py"
PROBE = REPO_ROOT / "tests" / "fixtures" / "agy_stream_probe.ndjson"
REAL_AGY = Path(DEFAULT_WINDOWS_AGY_PATH)


def _config(tmp_path: Path, **overrides) -> WorkfusionConfig:
    ws = tmp_path / "ws"
    ws.mkdir(exist_ok=True)
    defaults = dict(
        agy_bin=sys.executable,
        agy_command_prefix=(sys.executable, str(FAKE_AGY)),
        python_exe=sys.executable,
        allowed_ssh_hosts=("gpu-host", "board-host"),
        default_ssh_hosts=("gpu-host",),
        state_dir=tmp_path / "state",
        default_workspace=str(ws),
        max_return_bytes=4096,
        verify_remote=False,  # never ssh to the real servers from tests
        agy_mcp_config=tmp_path / "mcp_config.json",  # never read the real agy registry from tests
    )
    defaults.update(overrides)
    return WorkfusionConfig(**defaults)


async def _wait(mgr: JobManager, job_id: str, timeout: float = 30.0) -> dict:
    return await mgr.poll_task(job_id, wait_seconds=int(timeout))


# ------------------------------------------------------------------------------------ pure units

def test_clean_worker_env_scrubs_claude_anthropic_and_own_venv() -> None:
    venv = r"D:\x\ztc-workfusion\.venv"
    dirty = {"PATH": os.pathsep.join([venv + r"\Scripts", r"C:\Windows"]), "CLAUDE_CONFIG_DIR": "x",
             "CLAUDECODE": "1", "claude_code_x": "y", "ANTHROPIC_API_KEY": "sk-ant-should-not-leak",
             "PYTHONPATH": "D:/x/src", "VIRTUAL_ENV": venv, "USERPROFILE": "C:/Users/me"}
    cleaned = build_clean_worker_env(dirty)
    assert cleaned["PATH"] == r"C:\Windows" and cleaned["USERPROFILE"] == "C:/Users/me"
    assert cleaned["PYTHONUTF8"] == "1"
    assert not any(k.upper().startswith(("CLAUDE", "ANTHROPIC_")) for k in cleaned)
    assert "PYTHONPATH" not in cleaned and "VIRTUAL_ENV" not in cleaned
    sibling = build_clean_worker_env({"PATH": venv + "2\\Scripts", "VIRTUAL_ENV": venv})
    assert sibling["PATH"] == venv + "2\\Scripts"  # only the venv itself is removed, not a sibling dir


def test_settings_file_is_accepted_by_agy() -> None:
    """agy 1.5.21 exits with 'unknown setting "$schema"' on $-keys; headless needs always-proceed."""
    data = json.loads((REPO_ROOT / "config" / "agy_worker_settings.json").read_text(encoding="utf-8"))
    assert not any(k.startswith("$") for k in data)
    assert data["toolPermission"] == "always-proceed"
    schema = json.loads((REPO_ROOT / "schemas" / "cv_report_schema.json").read_text(encoding="utf-8"))
    assert schema["required"] == ["outcome", "summary"]


def test_tracker_on_real_agy_probe_stream() -> None:
    """Recorded from agy 1.5.21: one successful run_command, one read_file in state ERROR."""
    tr = StreamTracker(max_tool_calls=300, max_consecutive_failures=8)
    lines = PROBE.read_text(encoding="utf-8").splitlines()
    # recorded without the worker settings file -> request-review, which a headless job must refuse
    assert "always-proceed" in (tr.feed(json.loads(lines[0])) or "")
    for line in lines[1:]:
        assert tr.feed(json.loads(line)) is None
    assert tr.conversation_id == "f339d9e3-6961-4cc1-8d6e-4e26cbcc3d5a"
    assert tr.tool_calls == 2 and tr.tool_errors == 1 and tr.consecutive_failures == 1
    assert tr.trace[0].startswith("✓ run_command: echo WF_PROBE_OK")
    assert tr.trace[1].startswith("✗ read_file") and "file does not exist" in tr.trace[1]
    assert tr.result["status"] == "SUCCESS"
    assert extract_report(tr.result)["echoed"] == "WF_PROBE_OK"


def test_tracker_breakers() -> None:
    def tool(state: str, output: str = "Command exited with code 0.", err: bool = False) -> dict:
        info = {"name": "run_command", "parameters": {"CommandLine": "x"}}
        info["error" if err else "output"] = {"type": "TOOL_ERROR", "message": "boom"} if err else output
        return {"event": "step_update", "step_update": {"step_type": "tool", "state": state,
                                                         "tool_name": "run_command", "tool_info": info}}

    tr = StreamTracker(max_tool_calls=100, max_consecutive_failures=3)
    assert tr.feed(tool("ERROR", err=True)) is None
    assert tr.feed(tool("DONE", "Command exited with code 1.")) is None
    assert tr.feed(tool("DONE")) is None  # success resets the streak
    assert tr.consecutive_failures == 0
    tr.feed(tool("ERROR", err=True))
    tr.feed(tool("DONE", "Command exited with code 127."))
    assert "consecutive" in (tr.feed(tool("ERROR", err=True)) or "")

    cap = StreamTracker(max_tool_calls=3, max_consecutive_failures=10)
    cap.feed(tool("DONE"))
    cap.feed(tool("DONE"))
    wait = tool("DONE")
    wait["step_update"]["tool_name"] = "wait_5_seconds"
    assert cap.feed(wait) is None and cap.tool_calls == 2  # waiting does not count
    assert "cap" in (cap.feed(tool("DONE")) or "")

    launch = StreamTracker(100, 10)
    ev = tool("DONE")
    ev["step_update"]["tool_info"]["parameters"]["CommandLine"] = "ssh gpu-host 'gq submit /tmp/a.json'"
    launch.feed(ev)
    assert launch.launches == ["ssh gpu-host 'gq submit /tmp/a.json'"] and len(launch.history) == 1
    script = StreamTracker(100, 10)
    script.feed({"event": "step_update", "step_update": {
        "step_type": "tool", "state": "DONE", "tool_name": "write_to_file", "step_index": 5,
        "tool_info": {"name": "write_to_file", "parameters": {
            "TargetFile": "D:/a/artifacts/run.sh", "CodeContent": "#!/bin/bash\nnohup python x.py > l 2>&1 &\n"}}}})
    assert script.launches and script.launches[0].startswith("[script] D:/a/artifacts/run.sh")
    perm = StreamTracker(100, 10)
    assert "always-proceed" in (perm.feed({"event": "init", "init": {"permission_mode": "request-review"}}) or "")
    # non-tool steps never count
    assert cap.feed({"event": "step_update", "step_update": {"step_type": "agent_response", "state": "DONE"}}) is None


def test_failure_classification_ignores_agent_text() -> None:
    from ztc_workfusion.jobstore import JobFiles as JF
    from ztc_workfusion.runner import _final_status
    tr = StreamTracker(10, 10)
    tr.result = {"status": "ERROR", "response": "I added a rate limit and OAuth login required check."}
    status, _ = _final_status({"kind": None, "reason": None}, tr, "", 1, JF(Path(".")))
    assert status == JobStatus.FAILED
    tr.step_errors.append("RESOURCE_EXHAUSTED: quota exceeded")
    assert _final_status({"kind": None, "reason": None}, tr, "", 1, JF(Path(".")))[0] == JobStatus.QUOTA_EXCEEDED


def test_classify_failure() -> None:
    assert classify_failure("Error: authentication required")[0] == JobStatus.AUTH_REQUIRED
    assert classify_failure("RESOURCE_EXHAUSTED (HTTP 429)")[0] == JobStatus.QUOTA_EXCEEDED
    assert classify_failure("some other error") is None
    assert extract_report({"response": "plain"})["outcome"] == "partial"


def test_truncate_keeps_protected_keys_and_bound() -> None:
    payload = {"job_id": "wf_x", "status": "SUCCESS", "full_result_file": "D:/" + "p" * 150,
               "report": {"outcome": "blocked", "summary": "S" * 9000, "changes": [{"path": "a" * 300}] * 40}}
    out = truncate_json_payload(payload, 2048)
    assert utf8_size(out) <= 2048 and out["truncated"] is True
    assert out["full_result_file"] == payload["full_result_file"] and out["job_id"] == "wf_x"
    assert out["report"]["outcome"] == "blocked"


def test_truncate_drops_tool_history_before_report_content() -> None:
    report = {"outcome": "success", "summary": "ok",
              "numbers": [{"name": f"m{i}", "value": "0.91", "source": "gpu-host:/x/res.json"} for i in range(12)]}
    payload = {"job_id": "wf_z", "status": "SUCCESS", "report": report,
               "tool_history": [f"✓ run_command: ssh gpu-host 'step {i}' " + "x" * 80 for i in range(200)],
               "job_dir": "D:/j", "full_result_file": "D:/j/full_result.json"}
    out = truncate_json_payload(payload, 4096)
    assert "tool_history" not in out and out["report"] == report


def test_truncate_fallback_is_bounded() -> None:
    payload = {"job_id": "wf_q", "status": "SUCCESS", "full_result_file": "D:/" + "f" * 200, "job_dir": "D:/" + "d" * 200,
               "launch_commands": ["nohup x"] * 3,
               "report": {"outcome": "partial", "summary": "长" * 3000,
                          "server_jobs": [{"id": "id" * 200} for _ in range(50)], "needs_decision": ["q" * 900] * 9}}
    out = truncate_json_payload(payload, 1024)
    assert utf8_size(out) <= 1024 and out["job_id"] == "wf_q"


def test_truncate_chinese_text_respects_byte_bound() -> None:
    zh = "检测结果正常，显存占用稳定。" * 120  # 3 bytes per character
    payload = {"job_id": "wf_y", "status": "SUCCESS", "full_result_file": "D:/工作/" + "目" * 60,
               "job_dir": "D:/工作/任务",
               "report": {"outcome": "partial", "summary": zh, "needs_decision": [zh] * 5,
                          "server_jobs": [{"id": f"job{i}", "log": zh} for i in range(30)],
                          "numbers": [{"name": zh, "value": "0.918", "source": zh}] * 30}}
    for limit in (1024, 2048, 4096):
        out = truncate_json_payload(payload, limit)
        assert utf8_size(out) <= limit, (limit, utf8_size(out))
        assert out["job_id"] == "wf_y" and out["full_result_file"] == payload["full_result_file"]
        assert (out.get("report") or {}).get("outcome", out.get("report_outcome")) == "partial"


# ------------------------------------------------------------------------------------ job lifecycle

@pytest.mark.asyncio
async def test_validation_rejects_bad_model_host_and_workspace(tmp_path: Path) -> None:
    mgr = JobManager(_config(tmp_path))
    for bad in ("gemini-4-neon-low", "claude-opus-5-5-high", "gpt-6.2"):
        with pytest.raises(ValueError, match="strictly allows only"):
            await mgr.submit_task("t", "s", model=bad)
    with pytest.raises(ValueError, match="not allowed"):
        await mgr.submit_task("t", "s", ssh_hosts=["some-other-host"])
    with pytest.raises(ValueError, match="does not exist"):
        await mgr.submit_task("t", "s", workspace_dir=str(tmp_path / "nope"))
    with pytest.raises(ValueError, match="non-empty"):
        await mgr.submit_task(" ", "s")
    assert not (tmp_path / "ws" / ".workfusion").exists()


@pytest.mark.asyncio
async def test_prompt_brief_rules(tmp_path: Path) -> None:
    mgr = JobManager(_config(tmp_path))
    ro = await mgr.submit_task("Inspect", "Check gq top", read_only=True)
    text = (Path(ro["job_dir"]) / "prompt.md").read_text(encoding="utf-8")
    assert "READ-ONLY" in text and "`gpu-host`" in text and "board-host" not in text
    assert "PowerShell" in text and "BatchMode=yes" in text and "pkill python" in text
    assert "headless" in text and "/artifacts" in text and f"/tmp/wf_{ro['job_id']}_*" in text
    assert (Path(ro["job_dir"]) / "artifacts").is_dir()
    assert "Independent review AVAILABLE" in text and "Check gq top" in text  # default: auto
    assert '"claude-opus-5-5"' in text and '"no-tools"' in text and "cross-checked" in text
    off = await mgr.submit_task("Inventory", "List files", read_only=True, fuse_review="off")
    assert "Do not call `ztc-fuse`" in (Path(off["job_dir"]) / "prompt.md").read_text(encoding="utf-8")
    rw = await mgr.submit_task("Board", "Measure latency", ssh_hosts=["gpu-host", "board-host"],
                               fuse_review="required", fuse_review_focus="check detach")
    text2 = (Path(rw["job_dir"]) / "prompt.md").read_text(encoding="utf-8")
    assert "mode: WRITE" in text2 and "`board-host`" in text2
    assert "Independent review REQUIRED" in text2 and "check detach" in text2
    assert rw["warnings"]  # fake agy has no ztc-fuse registered
    with pytest.raises(ValueError):
        await mgr.submit_task("x", "y", fuse_review="sometimes")
    for j in (ro, off, rw):
        assert (await _wait(mgr, j["job_id"]))["status"] == "SUCCESS"


@pytest.mark.asyncio
async def test_success_roundtrip_via_cli_wait(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    argv_log = tmp_path / "argv.jsonl"
    monkeypatch.setenv("FAKE_AGY_ARGV_LOG", str(argv_log))
    monkeypatch.setenv("FAKE_AGY_DELAY", "0.5")
    cfg = _config(tmp_path)
    mgr = JobManager(cfg)
    sub = await mgr.submit_task("Write runner", "Implement and smoke-test", model="gemini-4-neon-xhigh")
    assert sub["status"] == "QUEUED" and "ztc_workfusion.cli wait" in sub["wait_command"]

    proc = subprocess.run(
        [sys.executable, "-m", "ztc_workfusion.cli", "wait", sub["job_id"], "--state-dir",
         str(cfg.state_dir), "--interval", "1"],
        capture_output=True, timeout=60, cwd=str(REPO_ROOT))
    assert proc.returncode == 0, proc.stderr.decode("utf-8", "replace")
    res = json.loads(proc.stdout.decode("utf-8"))
    assert res["status"] == "SUCCESS" and res["model"] == "gemini-4-neon-xhigh"
    assert res["report"]["outcome"] == "success" and res["tool_calls"] == 2
    assert Path(res["full_result_file"]).exists()
    # status.json carries what the Claude Code pane shows, so it never reads full_result.json
    st = json.loads((Path(res["job_dir"]) / "status.json").read_text(encoding="utf-8"))
    assert st["tokens"] == 1050  # fake agy: one response step with 1000 in + 50 out
    ver = res["verification"]  # the fake report names /repo/train.py, which no tool call touched -> one flag
    assert st["brief"]["outcome"] == "success" and st["brief"]["verification_ok"] is ver["ok"] is False
    assert st["brief"]["flags"] == len(ver["flags"]) == 1 and st["brief"]["first_flag"] == ver["flags"][0]
    assert st["brief"]["needs_decision"] == 0

    argv = json.loads(argv_log.read_text(encoding="utf-8").splitlines()[-1])
    for flag in ("--model", "--output-format", "--json-schema", "--settings",
                 "--disable-slash-commands", "--log-file"):
        assert flag in argv
    assert "--print-timeout" not in argv and "--conversation" not in argv
    assert "timeout_minutes" not in sub
    spec_data = json.loads((Path(res["job_dir"]) / "spec.json").read_text(encoding="utf-8"))
    assert "timeout_minutes" not in spec_data
    assert st["resumes"] == 0 and isinstance(st["last_progress_at"], (int, float))
    assert st["agy_version"] == "1.5.21-fake"


@pytest.mark.asyncio
async def test_session_turns_serialize_and_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKE_AGY_DELAY", "1.0")
    mgr = JobManager(_config(tmp_path))
    t1 = await mgr.submit_task("Turn 1", "Implement block", session_key="exp-a")
    t2 = await mgr.submit_task("Turn 2", "Fix lr", session_key="exp-a")  # submitted while t1 runs
    assert t1["resumes_previous_turn"] is False and t2["resumes_previous_turn"] is True
    r1, r2 = await asyncio.gather(_wait(mgr, t1["job_id"]), _wait(mgr, t2["job_id"]))
    assert "resumed=False" in r1["report"]["summary"]
    assert "resumed=True" in r2["report"]["summary"]  # resolved at start, after t1 finished
    assert r2["resumed_conversation_id"] == r1["conversation_id"] == r2["conversation_id"]
    s1 = read_status(JobFiles(Path(t1["job_dir"])))
    s2 = read_status(JobFiles(Path(t2["job_dir"])))
    assert s2["started_at"] >= s1["finished_at"] - 0.05
    sessions = mgr.manage_sessions("list")["sessions"]
    assert sessions["exp-a"]["turns"] == 2 and sessions["exp-a"]["last_job_id"] == t2["job_id"]
    assert mgr.manage_sessions("reset", "exp-a")["removed"]["conversation_id"] == r1["conversation_id"]
    t3 = await mgr.submit_task("Turn 3", "Fresh start", session_key="exp-a")
    assert t3["resumes_previous_turn"] is False
    assert "resumed=False" in (await _wait(mgr, t3["job_id"]))["report"]["summary"]
    # a reset issued while a turn is running must not be undone when that turn finishes
    t4 = await mgr.submit_task("Turn 4", "x", session_key="exp-a")
    for _ in range(100):
        if (await mgr.poll_task(t4["job_id"]))["status"] == "RUNNING":
            break
        await asyncio.sleep(0.05)
    mgr.manage_sessions("reset", "exp-a")
    assert (await _wait(mgr, t4["job_id"]))["status"] == "SUCCESS"
    assert "exp-a" not in mgr.manage_sessions("list")["sessions"]


@pytest.mark.asyncio
async def test_concurrency_slots(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKE_AGY_DELAY", "1.0")
    mgr = JobManager(_config(tmp_path, max_concurrent_jobs=1))
    a = await mgr.submit_task("A", "a", session_key="ws-a")
    b = await mgr.submit_task("B", "b", session_key="ws-b")
    ra, rb = await asyncio.gather(_wait(mgr, a["job_id"]), _wait(mgr, b["job_id"]))
    assert ra["status"] == rb["status"] == "SUCCESS"
    sa = read_status(JobFiles(Path(a["job_dir"])))
    sb = read_status(JobFiles(Path(b["job_dir"])))
    first, second = sorted((sa, sb), key=lambda s: s["started_at"])
    assert second["started_at"] >= first["finished_at"] - 0.05


@pytest.mark.asyncio
async def test_circuit_breakers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mgr = JobManager(_config(tmp_path, max_consecutive_failures=4))
    monkeypatch.setenv("FAKE_AGY_MODE", "circuit_breaker")
    r1 = await _wait(mgr, (await mgr.submit_task("OOM loop", "x"))["job_id"])
    assert r1["status"] == "CIRCUIT_BROKEN" and "consecutive" in r1["error"] and r1["tool_calls"] == 4
    monkeypatch.setenv("FAKE_AGY_MODE", "nonzero_loop")
    r2 = await _wait(mgr, (await mgr.submit_task("exit loop", "x"))["job_id"])
    assert r2["status"] == "CIRCUIT_BROKEN" and r2["recent_trace"]


@pytest.mark.asyncio
async def test_auth_and_quota_classification(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mgr = JobManager(_config(tmp_path))
    monkeypatch.setenv("FAKE_AGY_MODE", "auth_error")
    assert (await _wait(mgr, (await mgr.submit_task("a", "x"))["job_id"]))["status"] == "AUTH_REQUIRED"
    monkeypatch.setenv("FAKE_AGY_MODE", "quota_error")
    assert (await _wait(mgr, (await mgr.submit_task("q", "x"))["job_id"]))["status"] == "QUOTA_EXCEEDED"
    monkeypatch.setenv("FAKE_AGY_MODE", "plain_text")
    r = await _wait(mgr, (await mgr.submit_task("p", "x"))["job_id"])
    assert r["status"] == "SUCCESS" and r["report"]["outcome"] == "partial"


@pytest.mark.asyncio
async def test_cancel_running_kills_agy_tree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pidfile = tmp_path / "agy.pid"
    monkeypatch.setenv("FAKE_AGY_MODE", "slow")
    monkeypatch.setenv("FAKE_AGY_PIDFILE", str(pidfile))
    mgr = JobManager(_config(tmp_path))
    sub = await mgr.submit_task("Slow", "wait")
    for _ in range(100):
        if pidfile.exists() and (await mgr.poll_task(sub["job_id"]))["status"] == "RUNNING":
            break
        await asyncio.sleep(0.1)
    agy_pid = int(pidfile.read_text())
    assert pid_alive(agy_pid)
    res = await mgr.cancel_task(sub["job_id"], reason="user_aborted")
    assert res["status"] == "CANCELLED"
    assert "gq submit" in res["launch_commands"][0]  # remote work the coordinator must check
    await asyncio.sleep(0.5)
    assert not pid_alive(agy_pid)
    final = await mgr.poll_task(sub["job_id"])
    assert final["status"] == "CANCELLED" and "user_aborted" in final["error"]
    assert "gq submit" in final["launch_commands"][0]


@pytest.mark.asyncio
async def test_cancel_queued_job(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKE_AGY_DELAY", "2.0")
    mgr = JobManager(_config(tmp_path, max_concurrent_jobs=1))
    jobs = [await mgr.submit_task("A", "a"), await mgr.submit_task("B", "b")]
    for _ in range(100):  # different sessions have no order: find which one got the slot
        states = [(await mgr.poll_task(j["job_id"]))["status"] for j in jobs]
        if sorted(states) == ["QUEUED", "RUNNING"]:
            break
        await asyncio.sleep(0.1)
    running, queued = (jobs if states[0] == "RUNNING" else jobs[::-1])
    assert (await mgr.cancel_task(queued["job_id"]))["status"] == "CANCELLED"
    assert (await _wait(mgr, running["job_id"]))["status"] == "SUCCESS"
    assert not (Path(queued["job_dir"]) / "stream.ndjson").exists()  # agy never started


@pytest.mark.asyncio
async def test_jobs_survive_server_restart_and_orphans_are_detected(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKE_AGY_DELAY", "1.0")
    cfg = _config(tmp_path)
    sub = await JobManager(cfg).submit_task("Survivor", "x", session_key="k")
    fresh = JobManager(cfg)  # simulates a restarted MCP server
    assert (await _wait(fresh, sub["job_id"]))["status"] == "SUCCESS"
    assert fresh.list_jobs()["jobs"][0]["job_id"] == sub["job_id"]

    monkeypatch.setenv("FAKE_AGY_MODE", "slow")
    victim = await fresh.submit_task("Victim", "x")
    for _ in range(100):
        st = read_status(JobFiles(Path(victim["job_dir"])))
        if st.get("status") == "RUNNING":
            break
        await asyncio.sleep(0.1)
    assert st["agy_in_job_object"] is True
    subprocess.run(["taskkill", "/PID", str(st["runner_pid"]), "/F"], capture_output=True)  # runner only, no /T
    for _ in range(50):
        if not pid_alive(st["agy_pid"]):
            break
        await asyncio.sleep(0.1)
    assert not pid_alive(st["agy_pid"])  # the job object took agy down with its runner
    res = await JobManager(cfg).poll_task(victim["job_id"])
    assert res["status"] == "FAILED" and "disappeared" in res["error"]


@pytest.mark.asyncio
async def test_stale_pid_is_never_killed_without_identity_match(tmp_path: Path) -> None:
    """A RUNNING status left behind (e.g. after a reboot) must not make the server kill a reused PID."""
    bystander = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        mgr = JobManager(_config(tmp_path))
        sub = await mgr.submit_task("Done job", "x")
        assert (await _wait(mgr, sub["job_id"]))["status"] == "SUCCESS"
        files = JobFiles(Path(sub["job_dir"]))
        st = read_status(files)
        st.update(status="RUNNING", agy_pid=bystander.pid, agy_identity=["agy.exe", 1],
                  runner_pid=bystander.pid, runner_identity=["python.exe", 1])
        files.status.write_text(json.dumps(st), encoding="utf-8")
        res = await mgr.poll_task(sub["job_id"])
        assert res["status"] == "SUCCESS" and pid_alive(bystander.pid)  # existing result adopted, no kill
    finally:
        bystander.kill()


@pytest.mark.asyncio
async def test_wrong_permission_mode_fails_fast(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKE_AGY_MODE", "no_permission")
    mgr = JobManager(_config(tmp_path))
    res = await _wait(mgr, (await mgr.submit_task("perm", "x"))["job_id"])
    assert res["status"] == "FAILED" and "always-proceed" in res["error"]


@pytest.mark.asyncio
async def test_huge_output_truncated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKE_AGY_MODE", "huge_output")
    mgr = JobManager(_config(tmp_path, max_return_bytes=2048))
    res = await _wait(mgr, (await mgr.submit_task("Huge", "x"))["job_id"])
    assert res["status"] == "SUCCESS" and res["truncated"] is True
    assert utf8_size(res) <= 2048
    full = json.loads(Path(res["full_result_file"]).read_text(encoding="utf-8"))
    assert len(full["report"]["summary"]) == 8000


@pytest.mark.asyncio
async def test_health_check_with_fake_agy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKE_AGY_HAS_FUSE", "1")
    h = await JobManager(_config(tmp_path)).health_check()
    assert h["agy_available"] and h["agy_version"] == "1.5.21-fake"
    assert h["fuse_mcp_registered"] is True and h["settings_problem"] is None and h["schema_ok"]
    assert h["workspace_has_GEMINI_md"] is False and h["active_jobs"] == []


def test_default_config_from_clean_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ("ZTC_WF_ALLOWED_SSH_HOSTS", "ZTC_WF_DEFAULT_SSH_HOSTS", "ZTC_WF_GQ_ROOT"):
        monkeypatch.delenv(var, raising=False)
    cfg = WorkfusionConfig.from_env()
    assert cfg.allowed_ssh_hosts == ()
    assert cfg.default_ssh_hosts == ()
    assert cfg.gq_root is None
    assert cfg.validate_ssh_hosts(None) == ()
    with pytest.raises(ValueError, match="not allowed"):
        cfg.validate_ssh_hosts(["gpu-host"])
    brief = build_prompt_document(
        job_id="wf_local", task_title="Local only", task_spec="Run pytest", model=cfg.default_model,
        job_dir=tmp_path, ssh_hosts=(), read_only=False, fuse_review="off", fuse_review_focus=None,
        fuse_mcp_name=cfg.fuse_mcp_name, max_fuse_review_calls=cfg.max_fuse_review_calls,
    )
    assert "no ssh host is allowed" in brief.lower()
    assert "``" not in brief


def test_env_sets_ssh_hosts_and_gq_root(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ZTC_WF_ALLOWED_SSH_HOSTS", "gpu-host,board-host")
    monkeypatch.setenv("ZTC_WF_DEFAULT_SSH_HOSTS", "gpu-host")
    monkeypatch.setenv("ZTC_WF_GQ_ROOT", "/opt/gq")
    cfg = WorkfusionConfig.from_env()
    assert cfg.allowed_ssh_hosts == ("gpu-host", "board-host")
    assert cfg.default_ssh_hosts == ("gpu-host",)
    assert cfg.gq_root == "/opt/gq"

    monkeypatch.delenv("ZTC_WF_DEFAULT_SSH_HOSTS", raising=False)
    assert WorkfusionConfig.from_env().default_ssh_hosts == ("gpu-host",)

    for off_val in ("off", "none", "-"):
        monkeypatch.setenv("ZTC_WF_GQ_ROOT", off_val)
        assert WorkfusionConfig.from_env().gq_root is None


@pytest.mark.asyncio
async def test_health_check_warns_when_no_ssh_host_configured(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKE_AGY_HAS_FUSE", "1")
    mgr_no_hosts = JobManager(_config(tmp_path, allowed_ssh_hosts=(), default_ssh_hosts=()))
    h = await mgr_no_hosts.health_check()
    assert h["allowed_ssh_hosts"] == [] and h["default_ssh_hosts"] == []
    assert "error" not in h
    assert any("ZTC_WF_ALLOWED_SSH_HOSTS" in w and "ZTC_WF_GQ_ROOT" in w for w in h.get("warnings", []))
    sub = await mgr_no_hosts.submit_task("Local", "Check files", fuse_review="off")
    assert sub["ssh_hosts"] == []
    assert (await _wait(mgr_no_hosts, sub["job_id"]))["status"] == "SUCCESS"

    mgr_with_hosts = JobManager(_config(tmp_path))
    h2 = await mgr_with_hosts.health_check()
    assert not any("ZTC_WF_ALLOWED_SSH_HOSTS" in w for w in h2.get("warnings", []))


def test_server_instructions_reflect_configured_hosts(tmp_path: Path) -> None:
    cfg_hosts = _config(tmp_path, allowed_ssh_hosts=("gpu-host", "board-host"), default_ssh_hosts=("gpu-host",))
    mcp_hosts, _ = create_server(cfg_hosts)
    instr = build_instructions(cfg_hosts)
    assert "gpu-host" in instr and "board-host" in instr
    assert mcp_hosts.instructions == instr

    cfg_none = _config(tmp_path, allowed_ssh_hosts=(), default_ssh_hosts=())
    mcp_none, _ = create_server(cfg_none)
    instr_none = build_instructions(cfg_none)
    assert "no SSH host configured" in instr_none
    assert mcp_none.instructions == instr_none


def test_gq_root_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ZTC_WF_GQ_ROOT", "off")
    assert WorkfusionConfig.from_env().gq_root is None
    monkeypatch.setenv("ZTC_WF_GQ_ROOT", "/opt/gq")
    assert WorkfusionConfig.from_env().gq_root == "/opt/gq"


@pytest.mark.asyncio
async def test_fuse_timeout_check(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKE_AGY_HAS_FUSE", "1")
    reg = tmp_path / "mcp_config.json"
    mgr = JobManager(_config(tmp_path))
    assert mgr._fuse_timeout() is None  # no registry file
    # agy default applies when the key is missing; a UTF-8 BOM must not break the read
    reg.write_text('\ufeff{"mcpServers": {"ztc-fuse": {"command": "node"}}}', encoding="utf-8")
    assert mgr._fuse_timeout() == 180
    h = await mgr.health_check()
    assert h["fuse_timeout_seconds"] == 180 and h["fuse_timeout_ok"] is False
    res = await mgr.submit_task("t", "s", fuse_review="auto")
    assert any("timeoutSeconds" in w for w in res.get("warnings", []))
    await _wait(mgr, res["job_id"])
    off = await mgr.submit_task("t", "s", fuse_review="off")
    assert not off.get("warnings")
    await _wait(mgr, off["job_id"])
    reg.write_text(json.dumps({"mcpServers": {"ztc-fuse": {"command": "node", "timeoutSeconds": 960}}}),
                   encoding="utf-8")
    h = await JobManager(_config(tmp_path)).health_check()
    assert h["fuse_timeout_seconds"] == 960 and h["fuse_timeout_ok"] is True


# ------------------------------------------------------------------------ v0.4 watchdog / cap / resolve / version

@pytest.mark.asyncio
async def test_no_timeout_parameter_and_legacy_timeout_status(tmp_path: Path) -> None:
    sig = inspect.signature(JobManager.submit_task)
    assert "timeout_minutes" not in sig.parameters
    assert not hasattr(WorkfusionConfig, "clamp_timeout_minutes")
    cfg = _config(tmp_path)
    assert not hasattr(cfg, "default_timeout_minutes") and not hasattr(cfg, "max_timeout_minutes")

    mcp, mgr = create_server(cfg)
    tools = await mcp.list_tools()
    submit_tool = next(t for t in tools if t.name == "wf_submit_task")
    schema = getattr(submit_tool, "input_schema", None) or getattr(submit_tool, "inputSchema", {})
    assert "timeout_minutes" not in (schema.get("properties") or {})
    assert "gemini-4-neon-xhigh" in (submit_tool.description or "")
    assert "gemini-4-neon-high" in (submit_tool.description or "")
    assert "10-minute stall" in (submit_tool.description or "")

    # Legacy TIMEOUT and new STALLED statuses are both terminal
    assert JobStatus.TIMEOUT.value in TERMINAL_VALUES and is_terminal_value("TIMEOUT")
    assert JobStatus.STALLED.value in TERMINAL_VALUES and is_terminal_value("STALLED")

    # An existing TIMEOUT job record on disk still loads cleanly and displays in status/list
    legacy_id = "wf_20260101_000000_abcdef"
    legacy_dir = tmp_path / "ws" / ".workfusion" / "jobs" / legacy_id
    legacy_dir.mkdir(parents=True)
    (legacy_dir / "status.json").write_text(json.dumps({
        "job_id": legacy_id, "status": "TIMEOUT", "title": "Legacy wall timeout",
        "model": "gemini-4-neon-high", "created_at": 1700000000.0, "finished_at": 1700003600.0,
        "error": "Wall-clock limit exceeded.", "tool_calls": 5,
    }), encoding="utf-8")
    mgr.store.register(legacy_id, legacy_dir, "Legacy wall timeout")
    term, payload = mgr.snapshot(legacy_id)
    assert term is True and payload["status"] == "TIMEOUT"
    assert any(r["job_id"] == legacy_id and r["status"] == "TIMEOUT" for r in mgr.list_jobs()["jobs"])


def test_concurrency_cap_circuit_breakers_and_stall_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ("ZTC_WF_MAX_CONCURRENT", "ZTC_WF_STALL_MIN", "ZTC_WF_MAX_TOOL_CALLS",
                "ZTC_WF_MAX_CONSECUTIVE_FAILURES"):
        monkeypatch.delenv(var, raising=False)
    cfg = WorkfusionConfig.from_env()
    assert cfg.max_concurrent_jobs == 3
    assert cfg.stall_seconds == 600.0
    assert cfg.max_tool_calls == 2000
    assert cfg.max_consecutive_failures == 12

    monkeypatch.setenv("ZTC_WF_MAX_CONCURRENT", "10")
    assert WorkfusionConfig.from_env().max_concurrent_jobs == 3
    monkeypatch.setenv("ZTC_WF_MAX_CONCURRENT", "0")
    assert WorkfusionConfig.from_env().max_concurrent_jobs == 1
    assert _config(tmp_path, max_concurrent_jobs=12).max_concurrent_jobs == 3
    assert _config(tmp_path, max_concurrent_jobs=0).max_concurrent_jobs == 1

    monkeypatch.setenv("ZTC_WF_STALL_MIN", "1")
    assert WorkfusionConfig.from_env().stall_seconds == 180.0
    monkeypatch.setenv("ZTC_WF_STALL_MIN", "999")
    assert WorkfusionConfig.from_env().stall_seconds == 7200.0
    monkeypatch.setenv("ZTC_WF_STALL_MIN", "15")
    assert WorkfusionConfig.from_env().stall_seconds == 900.0

    monkeypatch.setenv("ZTC_WF_MAX_TOOL_CALLS", "5000")
    assert WorkfusionConfig.from_env().max_tool_calls == 5000
    monkeypatch.setenv("ZTC_WF_MAX_TOOL_CALLS", "9999")
    assert WorkfusionConfig.from_env().max_tool_calls == 5000

    instr = build_instructions(cfg)
    assert "hard cap 3" in instr and "subagents" in instr
    assert "gemini-4-neon-xhigh" in instr and "gemini-4-neon-high" in instr


@pytest.mark.asyncio
async def test_ssh_hosts_empty_list_vs_none(tmp_path: Path) -> None:
    cfg = _config(tmp_path, allowed_ssh_hosts=("gpu-host", "board-host"), default_ssh_hosts=("gpu-host",))
    assert cfg.validate_ssh_hosts(None) == ("gpu-host",)
    assert cfg.validate_ssh_hosts([]) == ()
    assert cfg.validate_ssh_hosts(["", "   "]) == ()

    mgr = JobManager(cfg)
    default_job = await mgr.submit_task("Default host", "Check host", fuse_review="off")
    local_job = await mgr.submit_task("Local only", "Run pytest", ssh_hosts=[], fuse_review="off")
    assert default_job["ssh_hosts"] == ["gpu-host"]
    assert local_job["ssh_hosts"] == []

    default_brief = (Path(default_job["job_dir"]) / "prompt.md").read_text(encoding="utf-8")
    local_brief = (Path(local_job["job_dir"]) / "prompt.md").read_text(encoding="utf-8")
    assert "`gpu-host`" in default_brief
    assert "no ssh host is allowed" in local_brief.lower() and "`gpu-host`" not in local_brief
    for j in (default_job, local_job):
        await _wait(mgr, j["job_id"])


def test_agy_log_tailer_incremental_and_truncation(tmp_path: Path) -> None:
    log = tmp_path / "agy_cli.log"
    tailer = AgyLogTailer(log)
    assert tailer.poll_progress() is False  # file does not exist yet

    log.write_text(
        "I1205 09:00:00.000000 1 http_helpers.go:817] URL: https://x/v1internal:fetchAvailableModels\n"
        "I1205 09:00:01.000000 1 http_helpers.go:817] URL: https://x/v1internal:loadCodeAssist\n"
        "I1205 09:00:02.000000 1 auth.go:10] token refreshed\n"
        "E1205 09:00:03.000000 1 http_helpers.go:817] URL: https://x/v1internal:streamGenerateContent failed\n",
        encoding="utf-8",
    )
    assert tailer.poll_progress() is False

    # Partial line split across two writes
    with open(log, "a", encoding="utf-8") as fh:
        fh.write("I1205 09:01:00.000000 1 http_helpers.go:817] URL: https://x/v1internal:streamGenerate")
    assert tailer.poll_progress() is False
    with open(log, "a", encoding="utf-8") as fh:
        fh.write("Content?alt=sse Trace: 0x1\n")
    assert tailer.poll_progress() is True
    assert tailer.poll_progress() is False  # incremental: old line is not re-reported

    # sync_to_end skips existing lines
    t2 = AgyLogTailer(log)
    assert t2.poll_progress() is False

    # Truncation/recreation resets offset to 0
    log.write_text(
        "I1205 09:02:00.000000 1 http_helpers.go:817] URL: https://x/v1internal:streamGenerateContent?alt=sse\n",
        encoding="utf-8",
    )
    assert t2.poll_progress() is True
    assert t2.poll_progress() is False


def test_stall_deadline_and_parallel_mcp_tracking(tmp_path: Path) -> None:
    # Default stall without active MCP
    assert stall_deadline(100.0, 600.0, []) == 700.0
    # ztc-fuse 960s + 120s grace = 1080s from start (t=100 -> 1180)
    assert stall_deadline(100.0, 600.0, [100.0 + 960.0 + 120.0]) == 1180.0
    # Default MCP 180s + 120s grace = 300s extends a 180s stall limit, does not shorten a 600s stall limit
    assert stall_deadline(100.0, 180.0, [100.0 + 180.0 + 120.0]) == 400.0
    assert stall_deadline(100.0, 600.0, [100.0 + 180.0 + 120.0]) == 700.0

    # Parallel built-in tool completing must not clear an active MCP call
    tr = StreamTracker(100, 10, known_mcp_servers=("custom-mcp",))
    assert mcp_tool_server("call_mcp_tool", {"ServerName": "ztc-fuse", "ToolName": "delegate"}) == "ztc-fuse"
    assert mcp_tool_server("mcp_custom-mcp_run", {}, known_servers=("custom-mcp",)) == "custom-mcp"
    assert mcp_tool_server("run_command", {"CommandLine": "ls"}) is None

    tr.feed({"event": "step_update", "step_update": {
        "step_index": 5, "state": "ACTIVE", "step_type": "tool", "tool_name": "call_mcp_tool",
        "tool_info": {"name": "call_mcp_tool", "parameters": {"ServerName": "ztc-fuse", "ToolName": "delegate"}}}})
    tr.feed({"event": "step_update", "step_update": {
        "step_index": 6, "state": "ACTIVE", "step_type": "tool", "tool_name": "read_file",
        "tool_info": {"name": "read_file", "parameters": {"Path": "a.py"}}}})
    tr.feed({"event": "step_update", "step_update": {
        "step_index": 6, "state": "DONE", "step_type": "tool", "tool_name": "read_file",
        "tool_info": {"name": "read_file", "parameters": {"Path": "a.py"}, "output": "1 lines"}}})
    assert ("idx", 5) in tr.active_mcp and tr.active_mcp[("idx", 5)] == "ztc-fuse"
    assert tr.active_tool == "call_mcp_tool: ztc-fuse.delegate"

    # Case-insensitive server timeout lookup & non-positive fallback
    reg = tmp_path / "mcp.json"
    reg.write_text(json.dumps({"mcpServers": {"ZTC-Fuse": {"timeoutSeconds": 960}, "Bad": {"timeoutSeconds": 0}}}),
                   encoding="utf-8")
    assert read_mcp_timeout(reg, "ztc-fuse") == 960
    assert read_mcp_timeout(reg, "Bad") == 180
    assert read_mcp_timeout(reg, "missing") is None


@pytest.mark.asyncio
async def test_stall_watchdog_auto_resumes_and_accumulates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    argv_log = tmp_path / "argv.jsonl"
    pids_log = tmp_path / "pids.log"
    ver_log = tmp_path / "ver.log"
    monkeypatch.setenv("FAKE_AGY_MODE", "stall_once")
    monkeypatch.setenv("FAKE_AGY_ARGV_LOG", str(argv_log))
    monkeypatch.setenv("FAKE_AGY_PIDS_LOG", str(pids_log))
    monkeypatch.setenv("FAKE_AGY_VER_LOG", str(ver_log))

    mgr = JobManager(_config(tmp_path, stall_seconds=1.5))
    sub = await mgr.submit_task("Stall once", "Run work", fuse_review="off")
    res = await _wait(mgr, sub["job_id"], timeout=30.0)
    assert res["status"] == "SUCCESS"
    assert res["resumes"] == 1
    assert "resumed=True" in res["report"]["summary"]
    # Counters accumulate across both attempts: attempt 1 did 2 tools (1 error, 1 launch, 1050 tokens),
    # attempt 2 did 2 tools (0 errors, 1050 tokens).
    assert res["tool_calls"] == 4
    assert res["tool_errors"] == 1
    assert any("wf_stall.json" in c for c in res.get("launch_commands") or [])

    files = JobFiles(Path(sub["job_dir"]))
    st = read_status(files)
    assert st["resumes"] == 1
    assert st["tokens"] == 2100
    assert isinstance(st["last_progress_at"], (int, float))
    assert st["last_stall"]["idle_seconds"] >= 1.4
    assert "stuck_step" in st["last_stall"]["activity"]

    # stream.ndjson is appended (two init events) and both attempts' steps were counted by verify.load_evidence
    stream_events = [json.loads(ln) for ln in files.stream.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert sum(1 for e in stream_events if e.get("event") == "init") == 2
    from ztc_workfusion.verify import load_evidence
    ev = load_evidence(files.stream)
    assert len(ev.steps) == 4  # 2 from attempt 1 + 2 from attempt 2 despite restarted step_index
    assert "loss_end" not in " ".join(res["verification"]["flags"])

    # Second invocation resumed the exact same conversation with the continuation prompt
    argvs = [json.loads(ln) for ln in argv_log.read_text(encoding="utf-8").splitlines()]
    assert len(argvs) == 2
    assert "--conversation" not in argvs[0]
    assert argvs[1][argvs[1].index("--conversation") + 1] == res["conversation_id"]
    resume_prompt = argvs[1][argvs[1].index("-p") + 1]
    assert "without progress" in resume_prompt and "stuck_step" in resume_prompt
    assert "current state of files and processes" in resume_prompt

    # First stalled process was killed, and --version was cached once for the runner start
    pids = [int(x) for x in pids_log.read_text(encoding="utf-8").splitlines() if x.strip()]
    assert len(pids) == 2 and not pid_alive(pids[0])
    assert len(ver_log.read_text(encoding="utf-8").splitlines()) == 1


@pytest.mark.asyncio
async def test_three_stalls_end_in_stalled(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    argv_log = tmp_path / "argv.jsonl"
    pids_log = tmp_path / "pids.log"
    monkeypatch.setenv("FAKE_AGY_MODE", "stall_always")
    monkeypatch.setenv("FAKE_AGY_ARGV_LOG", str(argv_log))
    monkeypatch.setenv("FAKE_AGY_PIDS_LOG", str(pids_log))

    mgr = JobManager(_config(tmp_path, stall_seconds=1.0))
    sub = await mgr.submit_task("Always stall", "Hang forever", fuse_review="off")
    res = await _wait(mgr, sub["job_id"], timeout=30.0)
    assert res["status"] == "STALLED"
    assert res["resumes"] == 2
    assert "eternal_hang" in res["error"] and "Stalled 3 times" in res["error"]

    st = read_status(JobFiles(Path(sub["job_dir"])))
    assert st["status"] == "STALLED" and st["resumes"] == 2
    assert "eternal_hang" in st["last_stall"]["activity"]

    argvs = [json.loads(ln) for ln in argv_log.read_text(encoding="utf-8").splitlines()]
    assert len(argvs) == 3  # initial + 2 auto-resumes
    assert "--conversation" in argvs[1] and "--conversation" in argvs[2]
    pids = [int(x) for x in pids_log.read_text(encoding="utf-8").splitlines() if x.strip()]
    assert len(pids) == 3
    for pid in pids:
        assert not pid_alive(pid)


@pytest.mark.asyncio
async def test_active_mcp_call_within_allowance_is_not_a_stall(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    reg = tmp_path / "mcp_config.json"
    reg.write_text(json.dumps({"mcpServers": {"ztc-fuse": {"command": "node", "timeoutSeconds": 60}}}),
                   encoding="utf-8")
    monkeypatch.setenv("FAKE_AGY_MODE", "mcp_slow")
    monkeypatch.setenv("FAKE_AGY_DELAY", "2.6")
    mgr = JobManager(_config(tmp_path, stall_seconds=1.0))
    sub = await mgr.submit_task("Long MCP", "Run review", fuse_review="off")
    res = await _wait(mgr, sub["job_id"], timeout=30.0)
    assert res["status"] == "SUCCESS"
    assert res["resumes"] == 0
    st = read_status(JobFiles(Path(sub["job_dir"])))
    assert "last_stall" not in st


@pytest.mark.asyncio
async def test_agy_cli_log_progress_vs_background_lines(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mgr = JobManager(_config(tmp_path, stall_seconds=1.4))

    # Model-call lines (:streamGenerateContent) keep a stdout-silent turn alive with zero resumes
    monkeypatch.setenv("FAKE_AGY_MODE", "log_progress")
    monkeypatch.setenv("FAKE_AGY_DELAY", "2.8")
    ok_sub = await mgr.submit_task("Log progress", "Think silently", fuse_review="off")
    ok_res = await _wait(mgr, ok_sub["job_id"], timeout=30.0)
    assert ok_res["status"] == "SUCCESS" and ok_res["resumes"] == 0

    # Background polling lines (fetchAvailableModels / loadCodeAssist / token refreshed) do NOT count as progress
    monkeypatch.setenv("FAKE_AGY_MODE", "log_bg_only")
    monkeypatch.setenv("FAKE_AGY_DELAY", "0.05")
    bg_sub = await mgr.submit_task("Bg lines only", "Poll silently", fuse_review="off")
    bg_res = await _wait(mgr, bg_sub["job_id"], timeout=30.0)
    assert bg_res["status"] == "SUCCESS" and bg_res["resumes"] == 1


@pytest.mark.asyncio
async def test_resolve_cli_and_display(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _config(tmp_path)
    mgr = JobManager(cfg)

    def _run_resolve(job_id: str, note: str = "") -> subprocess.CompletedProcess:
        cmd = [sys.executable, "-m", "ztc_workfusion.cli", "resolve", job_id, "--state-dir", str(cfg.state_dir)]
        if note:
            cmd += ["--note", note]
        return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", timeout=30, cwd=str(REPO_ROOT))

    # Unknown job -> exit 2
    assert _run_resolve("wf_20260101_000000_000000").returncode == 2

    # SUCCESS with outcome=success -> refused (exit 2)
    monkeypatch.setenv("FAKE_AGY_MODE", "success")
    ok_job = await mgr.submit_task("Good", "x", fuse_review="off")
    await _wait(mgr, ok_job["job_id"])
    r_ok = _run_resolve(ok_job["job_id"], "should fail")
    assert r_ok.returncode == 2 and not (Path(ok_job["job_dir"]) / "resolution.json").exists()

    # SUCCESS with outcome=partial -> refused (exit 2)
    monkeypatch.setenv("FAKE_AGY_MODE", "plain_text")
    part_job = await mgr.submit_task("Partial", "x", fuse_review="off")
    await _wait(mgr, part_job["job_id"])
    assert _run_resolve(part_job["job_id"]).returncode == 2

    # Non-SUCCESS terminal (AUTH_REQUIRED) -> allowed (exit 0)
    monkeypatch.setenv("FAKE_AGY_MODE", "auth_error")
    fail_job = await mgr.submit_task("Auth fail", "x", fuse_review="off")
    await _wait(mgr, fail_job["job_id"])
    r_fail = _run_resolve(fail_job["job_id"], "re-authenticated")
    assert r_fail.returncode == 0
    rec = read_resolution(JobFiles(Path(fail_job["job_dir"])))
    assert rec is not None and rec["by"] == "coordinator" and rec["note"] == "re-authenticated"
    assert rec["superseded_by"] is None and isinstance(rec["resolved_at"], (int, float))

    # Surfaced in poll_task, list_jobs, CLI status, and CLI list
    polled = await mgr.poll_task(fail_job["job_id"])
    assert polled["resolution"] == rec
    listed = {r["job_id"]: r for r in mgr.list_jobs(limit=20)["jobs"]}
    assert listed[fail_job["job_id"]]["resolution"] == rec
    assert "resolution" not in listed[ok_job["job_id"]]

    cli_st = subprocess.run(
        [sys.executable, "-m", "ztc_workfusion.cli", "status", fail_job["job_id"], "--state-dir", str(cfg.state_dir)],
        capture_output=True, text=True, encoding="utf-8", timeout=30, cwd=str(REPO_ROOT),
    )
    assert cli_st.returncode == 0 and json.loads(cli_st.stdout)["resolution"] == rec
    cli_ls = subprocess.run(
        [sys.executable, "-m", "ztc_workfusion.cli", "list", "--limit", "20", "--state-dir", str(cfg.state_dir)],
        capture_output=True, text=True, encoding="utf-8", timeout=30, cwd=str(REPO_ROOT),
    )
    assert cli_ls.returncode == 0
    cli_rows = {r["job_id"]: r for r in json.loads(cli_ls.stdout)["jobs"]}
    assert cli_rows[fail_job["job_id"]]["resolution"] == rec

    # SUCCESS with report.outcome failed or blocked -> allowed (exit 0)
    for mode in ("report_failed", "report_blocked"):
        monkeypatch.setenv("FAKE_AGY_MODE", mode)
        j = await mgr.submit_task(mode, "x", fuse_review="off")
        await _wait(mgr, j["job_id"])
        assert _run_resolve(j["job_id"], f"fixed {mode}").returncode == 0

    # Active RUNNING job -> refused (exit 2)
    monkeypatch.setenv("FAKE_AGY_MODE", "slow")
    run_job = await mgr.submit_task("Running", "x", fuse_review="off")
    try:
        for _ in range(100):
            if (await mgr.poll_task(run_job["job_id"]))["status"] == "RUNNING":
                break
            await asyncio.sleep(0.05)
        assert _run_resolve(run_job["job_id"]).returncode == 2
        assert not (Path(run_job["job_dir"]) / "resolution.json").exists()
    finally:
        await mgr.cancel_task(run_job["job_id"])


@pytest.mark.asyncio
async def test_auto_supersede_by_session_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _config(tmp_path)
    mgr = JobManager(cfg)

    monkeypatch.setenv("FAKE_AGY_MODE", "auth_error")
    j_s1_fail = await mgr.submit_task("S1 fail", "x", session_key="s1", fuse_review="off")
    await _wait(mgr, j_s1_fail["job_id"])

    monkeypatch.setenv("FAKE_AGY_MODE", "report_blocked")
    j_s1_blocked = await mgr.submit_task("S1 blocked", "x", session_key="s1", fuse_review="off")
    await _wait(mgr, j_s1_blocked["job_id"])

    monkeypatch.setenv("FAKE_AGY_MODE", "quota_error")
    j_s1_manual = await mgr.submit_task("S1 manual", "x", session_key="s1", fuse_review="off")
    await _wait(mgr, j_s1_manual["job_id"])
    ok_manual, _ = mgr.resolve_job(j_s1_manual["job_id"], note="handled manually", by="coordinator")
    assert ok_manual

    monkeypatch.setenv("FAKE_AGY_MODE", "auth_error")
    j_other = await mgr.submit_task("S2 fail", "x", session_key="s2", fuse_review="off")
    j_nokey = await mgr.submit_task("No key fail", "x", fuse_review="off")
    await asyncio.gather(_wait(mgr, j_other["job_id"]), _wait(mgr, j_nokey["job_id"]))

    # Synthetic RUNNING job with the same session_key must never be touched
    fake_running_id = "wf_20260101_000001_111111"
    fake_running_dir = tmp_path / "ws" / ".workfusion" / "jobs" / fake_running_id
    fake_running_dir.mkdir(parents=True)
    (fake_running_dir / "status.json").write_text(json.dumps({
        "job_id": fake_running_id, "status": "RUNNING", "session_key": "s1", "created_at": 1700000001.0,
    }), encoding="utf-8")
    mgr.store.register(fake_running_id, fake_running_dir, "Running placeholder")

    # Synthetic LATER failed job (created_ns far in the future) must NOT be superseded
    future_id = "wf_20990101_000001_222222"
    future_dir = tmp_path / "ws" / ".workfusion" / "jobs" / future_id
    future_dir.mkdir(parents=True)
    (future_dir / "spec.json").write_text(json.dumps({
        "job_id": future_id, "session_key": "s1", "created_ns": 9_999_999_999_000_000_000,
    }), encoding="utf-8")
    (future_dir / "status.json").write_text(json.dumps({
        "job_id": future_id, "status": "FAILED", "session_key": "s1", "created_at": 9_999_999_999.0,
    }), encoding="utf-8")
    mgr.store.register(future_id, future_dir, "Later failure")

    # SUCCESS with outcome=failed must NOT supersede earlier failures
    monkeypatch.setenv("FAKE_AGY_MODE", "report_failed")
    j_s1_rf = await mgr.submit_task("S1 report failed", "x", session_key="s1", fuse_review="off")
    await _wait(mgr, j_s1_rf["job_id"])
    assert read_resolution(JobFiles(Path(j_s1_fail["job_dir"]))) is None

    # SUCCESS with outcome=partial DOES supersede earlier unresolved failures in s1
    monkeypatch.setenv("FAKE_AGY_MODE", "plain_text")
    j_s1_partial = await mgr.submit_task("S1 partial", "x", session_key="s1", fuse_review="off")
    res_p = await _wait(mgr, j_s1_partial["job_id"])
    assert res_p["status"] == "SUCCESS" and res_p["report"]["outcome"] == "partial"

    for earlier in (j_s1_fail, j_s1_blocked, j_s1_rf):
        r = read_resolution(JobFiles(Path(earlier["job_dir"])))
        assert r is not None
        assert r["by"] == "auto" and r["superseded_by"] == j_s1_partial["job_id"]
        assert "superseded by a later successful turn of the same session" in r["note"]

    # Manual resolution preserved; other session, keyless, running, and later jobs untouched
    r_man = read_resolution(JobFiles(Path(j_s1_manual["job_dir"])))
    assert r_man is not None and r_man["by"] == "coordinator" and r_man["note"] == "handled manually"
    assert read_resolution(JobFiles(Path(j_other["job_dir"]))) is None
    assert read_resolution(JobFiles(Path(j_nokey["job_dir"]))) is None
    assert read_resolution(JobFiles(fake_running_dir)) is None
    assert read_resolution(JobFiles(future_dir)) is None


@pytest.mark.asyncio
async def test_agy_version_guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKE_AGY_HAS_FUSE", "1")
    monkeypatch.setenv("FAKE_AGY_VERSION", "1.5.25-fake")
    cfg = _config(tmp_path)
    mgr = JobManager(cfg)

    # No agy_known_good.json yet -> no version warning
    h0 = await mgr.health_check()
    assert not any("agy changed" in w for w in h0.get("warnings") or [])
    assert not cfg.known_good_file.exists()

    # Job whose verification.ok is False does NOT write agy_known_good.json
    monkeypatch.setenv("FAKE_AGY_MODE", "success")
    unver = await mgr.submit_task("Unverified", "x", fuse_review="off")
    assert not unver.get("warnings")
    r_unver = await _wait(mgr, unver["job_id"])
    assert r_unver["verification"]["ok"] is False
    assert read_status(JobFiles(Path(unver["job_dir"])))["agy_version"] == "1.5.25-fake"
    assert not cfg.known_good_file.exists()

    # Verified SUCCESS job writes agy_known_good.json
    monkeypatch.setenv("FAKE_AGY_MODE", "clean_success")
    good = await mgr.submit_task("Verified", "x", fuse_review="off")
    r_good = await _wait(mgr, good["job_id"])
    assert r_good["status"] == "SUCCESS" and r_good["verification"]["ok"] is True
    kg = json.loads(cfg.known_good_file.read_text(encoding="utf-8"))
    assert kg["version"] == "1.5.25-fake" and kg["job_id"] == good["job_id"] and isinstance(kg["at"], (int, float))

    # Same version -> still no warning
    h_same = await mgr.health_check()
    assert not any("agy changed" in w for w in h_same.get("warnings") or [])
    same_sub = await mgr.submit_task("Same ver", "x", fuse_review="off")
    assert not same_sub.get("warnings")
    await _wait(mgr, same_sub["job_id"])

    # Version changes -> BOTH health_check and submit_task carry the exact warning
    monkeypatch.setenv("FAKE_AGY_VERSION", "1.5.26-fake")
    expected = ("agy changed from 1.5.25-fake to 1.5.26-fake since the last verified job; "
                "run a small read-only smoke job before trusting results")
    h_diff = await mgr.health_check()
    assert expected in (h_diff.get("warnings") or [])
    diff_sub = await mgr.submit_task("Diff ver", "x", fuse_review="off")
    assert expected in (diff_sub.get("warnings") or [])
    # Once this clean job succeeds on 1.5.26-fake, known-good updates and warning disappears
    await _wait(mgr, diff_sub["job_id"])
    assert json.loads(cfg.known_good_file.read_text(encoding="utf-8"))["version"] == "1.5.26-fake"
    assert not any("agy changed" in w for w in (await mgr.health_check()).get("warnings") or [])


def test_review_hardening_edge_cases(tmp_path: Path) -> None:
    from ztc_workfusion.jobstore import write_resolution
    from ztc_workfusion.runner import _supersede_earlier_failures

    # Non-finite stall_seconds rejected
    for bad in (float("inf"), float("-inf"), float("nan"), 0.0, -5.0):
        with pytest.raises(ValueError, match="stall_seconds"):
            _config(tmp_path, stall_seconds=bad)

    # Atomic create-if-absent (overwrite=False) never overwrites an existing manual resolution
    jf = JobFiles(tmp_path / "job_manual")
    jf.dir.mkdir()
    first = write_resolution(jf, by="coordinator", note="keep me", overwrite=True)
    second = write_resolution(jf, by="auto", note="should not overwrite", superseded_by="wf_new", overwrite=False)
    assert first is not None and second is None
    assert read_resolution(jf) == first

    # _supersede_earlier_failures falls back to spec.json when legacy status.json omits session_key
    idx_dir = tmp_path / "idx"
    old_id = "wf_20260101_000001_aaaaaa"
    old_dir = tmp_path / old_id
    old_dir.mkdir()
    (old_dir / "spec.json").write_text(json.dumps({"job_id": old_id, "session_key": "legacy-s", "created_ns": 10}),
                                       encoding="utf-8")
    (old_dir / "status.json").write_text(json.dumps({"job_id": old_id, "status": "FAILED", "created_at": 100.0}),
                                         encoding="utf-8")
    from ztc_workfusion.jobstore import JobStore
    JobStore(idx_dir).register(old_id, old_dir, "legacy")
    n = _supersede_earlier_failures(
        {"job_id": "wf_20260101_000002_bbbbbb", "session_key": "legacy-s", "created_ns": 20, "created_at": 200.0},
        {"started_at": 200.0},
        idx_dir,
    )
    assert n == 1
    assert read_resolution(JobFiles(old_dir))["by"] == "auto"

    # StreamTracker clears active MCP on CANCELLED without counting a tool call
    tr = StreamTracker(100, 10)
    tr.feed({"event": "step_update", "step_update": {
        "step_index": 7, "state": "ACTIVE", "step_type": "tool", "tool_name": "call_mcp_tool",
        "tool_info": {"name": "call_mcp_tool", "parameters": {"ServerName": "ztc-fuse", "ToolName": "delegate"}}}})
    assert tr.active_mcp
    tr.feed({"event": "step_update", "step_update": {
        "step_index": 7, "state": "CANCELLED", "step_type": "tool", "tool_name": "call_mcp_tool",
        "tool_info": {"name": "call_mcp_tool", "parameters": {"ServerName": "ztc-fuse", "ToolName": "delegate"}}}})
    assert not tr.active_mcp and tr.active_tool is None and tr.tool_calls == 0


@pytest.mark.asyncio
async def test_utc_job_ids_and_timestamps_with_legacy_compat(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import time as _time
    from ztc_workfusion.jobstore import JOB_ID_RE, JobStore, new_job_id, utc_timestamp
    from ztc_workfusion.session_store import SessionStore

    fake_utc = _time.struct_time((2026, 12, 5, 18, 30, 45, 5, 339, 0))
    fake_local = _time.struct_time((2026, 12, 5, 13, 30, 45, 5, 339, 0))
    monkeypatch.setattr(_time, "gmtime", lambda *a: fake_utc)
    monkeypatch.setattr(_time, "localtime", lambda *a: fake_local)

    jid = new_job_id()
    assert JOB_ID_RE.match(jid) and jid.startswith("wf_20261205_183045_")
    assert utc_timestamp() == "2026-12-05T18:30:45Z"

    # Index created_at uses UTC 'Z', and legacy local-time index entries still load
    store = JobStore(tmp_path / "jobs")
    legacy_id = "wf_20261205_063858_abcdef"
    legacy_dir = tmp_path / legacy_id
    legacy_dir.mkdir()
    (tmp_path / "jobs").mkdir(parents=True)
    (tmp_path / "jobs" / f"{legacy_id}.json").write_text(
        json.dumps({"job_id": legacy_id, "job_dir": str(legacy_dir), "title": "old",
                    "created_at": "2026-12-05 06:38:58"}),
        encoding="utf-8",
    )
    new_dir = tmp_path / jid
    new_dir.mkdir()
    store.register(jid, new_dir, "new")
    new_idx = json.loads((tmp_path / "jobs" / f"{jid}.json").read_text(encoding="utf-8"))
    assert new_idx["created_at"] == "2026-12-05T18:30:45Z"
    assert store.job_dir(legacy_id) == legacy_dir
    assert store.recent_ids(10) == [jid, legacy_id]

    # SessionStore updated_at uses UTC 'Z', and legacy sessions without 'Z' still load & upsert
    sfile = tmp_path / "sessions.json"
    sfile.write_text(json.dumps({
        "legacy": {"conversation_id": "c-old", "model": "gemini-4-neon-high", "workspace_dir": "D:/w",
                   "turns": 1, "last_job_id": legacy_id, "last_status": "SUCCESS",
                   "updated_at": "2026-12-05 06:38:58"}
    }), encoding="utf-8")
    ss = SessionStore(sfile, tmp_path / "sessions.lock")
    assert ss.get_conversation_id("legacy") == "c-old"
    rec = ss.upsert("legacy", "c-old", "gemini-4-neon-high", "D:/w", jid, "SUCCESS",
                    expected_conversation_id="c-old")
    assert rec is not None and rec["turns"] == 2 and rec["updated_at"] == "2026-12-05T18:30:45Z"

    # Detached runner.log uses UTC 'Z' timestamps
    monkeypatch.undo()
    mgr = JobManager(_config(tmp_path))
    sub = await mgr.submit_task("UTC log check", "x", fuse_review="off")
    await _wait(mgr, sub["job_id"])
    rlog = (Path(sub["job_dir"]) / "runner.log").read_text(encoding="utf-8").splitlines()
    assert rlog and all("T" in ln.split()[0] and ln.split()[0].endswith("Z") for ln in rlog)


@pytest.mark.asyncio
@pytest.mark.skipif(not REAL_AGY.exists(), reason="real agy.exe not installed")
async def test_mcp_stdio_end_to_end(tmp_path: Path) -> None:
    params = StdioServerParameters(
        command=sys.executable, args=["-m", "ztc_workfusion.server"], cwd=str(REPO_ROOT),
        env={**os.environ, "PYTHONUTF8": "1", "ZTC_WF_AGY_BIN": str(REAL_AGY),
             "ZTC_WF_STATE_DIR": str(tmp_path / "state"), "ZTC_WF_DEFAULT_WORKSPACE": str(tmp_path)})
    async with stdio_client(params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            names = {t.name for t in (await session.list_tools()).tools}
            assert names == {"wf_submit_task", "wf_poll_task", "wf_cancel_task", "wf_list_jobs",
                             "wf_manage_sessions", "wf_health_check", "wf_audit_task"}
            h = json.loads((await session.call_tool("wf_health_check", {})).content[0].text)
            assert h["agy_available"] is True and h["settings_problem"] is None
            assert h["allowed_models"] == ["gemini-4-neon-high", "gemini-4-neon-xhigh"]
            bad = json.loads((await session.call_tool(
                "wf_submit_task", {"task_title": "t", "task_spec": "s", "ssh_hosts": ["evil"]})).content[0].text)
            assert "not allowed" in bad["error"]
