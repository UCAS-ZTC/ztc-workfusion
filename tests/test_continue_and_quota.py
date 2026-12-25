"""Comprehensive tests for v1.3.0: supervisor `continue` and automatic quota recovery."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Optional

import pytest

from ztc_workfusion.colab import freeze_policy_on_submit, reap_job_runtimes
from ztc_workfusion.config import WorkfusionConfig
from ztc_workfusion.digest import is_job_seen, mark_digest_seen, read_digest_seen, read_digest_seen_attempts
from ztc_workfusion.fsutil import FileLock, atomic_write_json, read_json
from ztc_workfusion.job_manager import JobManager, _read_continue_message
from ztc_workfusion.jobstore import (
    MAX_CONTINUE_MESSAGE_CHARS,
    MAX_CONTINUE_MESSAGE_FILE_BYTES,
    JobFiles,
    is_clean_success,
    read_resolution,
    read_status,
    runner_alive,
    write_status,
)
from ztc_workfusion.models import JobStatus
from ztc_workfusion.process_utils import kill_process_tree
from ztc_workfusion.quota import (
    build_continue_document,
    cached_probe_agy_usage,
    format_quota_summary,
    model_usage_group,
    parse_agy_usage,
    parse_quota_reset_epoch,
    quota_gate_remaining,
    redact_emails,
    try_claim_quota_resume_gate,
)
from ztc_workfusion.server import create_server

REPO_ROOT = Path(__file__).resolve().parents[1]
FAKE_AGY = REPO_ROOT / "tests" / "fake_agy.py"


def _make_config(tmp_path: Path, **overrides: Any) -> WorkfusionConfig:
    ws = tmp_path / "ws"
    ws.mkdir(exist_ok=True)
    defaults: dict[str, Any] = dict(
        agy_bin=sys.executable,
        agy_command_prefix=(sys.executable, str(FAKE_AGY)),
        python_exe=sys.executable,
        allowed_ssh_hosts=(),
        default_ssh_hosts=(),
        default_workspace=str(ws),
        state_dir=tmp_path / "state",
        schema_path=REPO_ROOT / "schemas" / "cv_report_schema.json",
        agy_settings_path=REPO_ROOT / "config" / "agy_worker_settings.json",
        verify_remote=False,
        stall_seconds=1800.0,
        unattended_seconds=0.0,
        max_concurrent_jobs=2,
        reserved_slots=0,
        max_continues=5,
        quota_poll_seconds=300,
        quota_max_hours=24.0,
        quota_resume_gap_seconds=60.0,
    )
    defaults.update(overrides)
    return WorkfusionConfig(**defaults)


def _run_cli(*args: str, env_extra: Optional[dict[str, str]] = None) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    src = str(REPO_ROOT / "src")
    env["PYTHONPATH"] = src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    if env_extra:
        env.update(env_extra)
    return subprocess.run(
        [sys.executable, "-m", "ztc_workfusion.cli", *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        timeout=30,
    )


async def _wait_status(
    mgr: JobManager,
    job_id: str,
    pred: Any,
    *,
    timeout: float = 15.0,
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    last: dict[str, Any] = {}
    while time.monotonic() < deadline:
        _, last = mgr.snapshot(job_id)
        if pred(last):
            return last
        await asyncio.sleep(0.1)
    raise AssertionError(f"Timed out waiting for condition on {job_id}; last snapshot: {last}")


def _patch_fast_quota_runtime(files: JobFiles, *, poll_s: float = 0.15, max_h: float = 24.0, gap_s: float = 0.0) -> None:
    """Tune a job's spec.json runtime quota intervals for sub-second integration tests."""
    spec = read_json(files.spec)
    assert isinstance(spec, dict)
    spec["runtime"]["quota_poll_seconds"] = poll_s
    spec["runtime"]["quota_max_hours"] = max_h
    spec["runtime"]["quota_resume_gap_seconds"] = gap_s
    atomic_write_json(files.spec, spec)


# ==============================================================================
# Group A: Unit tests (quota parsing, email redaction, gate, cache, message validation)
# ==============================================================================

def test_redact_emails_plain_and_encoded() -> None:
    raw = "Account alice.smith+tag@corp.example.com and bob%40sub.domain.org hit 429!"
    clean = redact_emails(raw)
    assert "alice.smith" not in clean
    assert "corp.example.com" not in clean
    assert "bob%40" not in clean
    assert "sub.domain.org" not in clean
    assert clean.count("<redacted>") == 2
    assert redact_emails(None) == ""
    assert redact_emails("") == ""


def test_parse_agy_usage_all_formats() -> None:
    # 1. Real agy 1.5.x tab-separated format with email header
    tab_out = (
        "Account: private.user@example.com\n"
        "Gemini Models\tWeekly Limit Remaining\t98%\t2026-12-16T13:13:49Z\n"
        "Gemini Models\tFive Hour Limit Remaining\t92%\t2026-12-09T18:13:49Z\n"
        "Claude and GPT models\tWeekly Limit Remaining\t0%\t\n"
        "Claude and GPT models\tFive Hour Limit Remaining\t0%\t\n"
    )
    res_g = parse_agy_usage(tab_out, group="gemini")
    assert res_g["ok"] is True
    assert res_g["available"] is True
    assert res_g["five_hour_pct"] == 92.0
    assert res_g["weekly_pct"] == 98.0
    assert res_g["five_hour_reset"] == "2026-12-09T18:13:49Z"
    assert res_g["weekly_reset"] == "2026-12-16T13:13:49Z"
    assert "private.user" not in json.dumps(res_g)

    # 3P group exhausted while Gemini is available
    res_3p = parse_agy_usage(tab_out, group="3p")
    assert res_3p["ok"] is True
    assert res_3p["available"] is False
    assert res_3p["five_hour_pct"] == 0.0
    assert res_3p["weekly_pct"] == 0.0

    # 2. Gemini 5h exhausted (0%) while weekly > 0 -> NOT available
    exh_5h = (
        "Gemini Models\tWeekly Limit Remaining\t80%\t2026-12-16T13:13:49Z\n"
        "Gemini Models\tFive Hour Limit Remaining\t0%\t2026-12-09T18:13:49Z\n"
    )
    r5 = parse_agy_usage(exh_5h, group="gemini")
    assert r5["ok"] is True and r5["available"] is False

    # 3. Sectioned whitespace text
    sec_out = (
        "Gemini Models\n"
        "  Five Hour Limit Remaining: 15% (resets 2026-12-09T18:00:00Z)\n"
        "  Weekly Limit Remaining: 64%\n"
        "Claude and GPT models\n"
        "  Five Hour Limit Remaining: 0%\n"
        "  Weekly Limit Remaining: 0%\n"
    )
    rs = parse_agy_usage(sec_out, group="gemini")
    assert rs["ok"] is True and rs["available"] is True
    assert rs["five_hour_pct"] == 15.0 and rs["weekly_pct"] == 64.0

    # 4. JSON output (`agy usage --json`)
    js_out = json.dumps({
        "command": {
            "data": {
                "groups": [
                    {
                        "name": "Gemini Models",
                        "buckets": [
                            {"window": "weekly", "remaining_fraction": 0.91, "reset_time": "2026-12-16T13:13:49Z"},
                            {"window": "5h", "remaining_fraction": 0.45, "reset_time": "2026-12-09T18:13:49Z"},
                        ],
                    }
                ]
            }
        }
    })
    rj = parse_agy_usage(js_out, group="gemini")
    assert rj["ok"] is True and rj["available"] is True
    assert rj["five_hour_pct"] == 45.0 and rj["weekly_pct"] == 91.0

    # 5. Partial / missing / corrupt output -> fail-closed
    assert parse_agy_usage("", group="gemini")["available"] is False
    assert parse_agy_usage("Gemini Models\tFive Hour Limit Remaining\t50%\n", group="gemini")["ok"] is False
    assert parse_agy_usage("garbage output", group="gemini")["ok"] is False

    # 6. Auth required
    ra = parse_agy_usage("Error: Authentication required. Please sign in.", group="gemini")
    assert ra["ok"] is False and ra["available"] is False
    assert ra["error"] == "probe unavailable: auth_required"

    # 7. Model usage group mapping
    assert model_usage_group("gemini-4-neon-high") == "gemini"
    assert model_usage_group("gemini-4-neon-xhigh") == "gemini"
    assert model_usage_group("claude-opus-5-5") == "3p"
    assert model_usage_group("unknown-xyz") is None


def test_parse_quota_reset_epoch() -> None:
    now = 1_760_000_000.0
    assert parse_quota_reset_epoch("Quota exhausted. Resets in 4h16m.", now_epoch=now) == now + 4 * 3600 + 16 * 60
    assert parse_quota_reset_epoch("Retry after 45s please", now_epoch=now) == now + 45.0
    assert parse_quota_reset_epoch("Resets in 1d 2h 3m 4s", now_epoch=now) == now + 86400 + 7200 + 180 + 4
    iso = parse_quota_reset_epoch("Limit resets at 2025-10-09T12:00:00Z", now_epoch=1_760_000_000.0)
    assert iso is not None and iso > now
    assert parse_quota_reset_epoch("No reset info here", now_epoch=now) is None


def test_anti_stampede_gate_and_shared_probe_cache(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    locks_dir = state_dir / "locks"
    state_dir.mkdir(parents=True)
    locks_dir.mkdir(parents=True)

    # Anti-stampede gate
    assert quota_gate_remaining(state_dir, min_gap_seconds=60.0, now_epoch=1000.0) == 0.0
    ok1, wait1 = try_claim_quota_resume_gate(state_dir, locks_dir, "job_1", min_gap_seconds=60.0, now_epoch=1000.0)
    assert ok1 is True and wait1 == 0.0
    ok2, wait2 = try_claim_quota_resume_gate(state_dir, locks_dir, "job_2", min_gap_seconds=60.0, now_epoch=1025.0)
    assert ok2 is False and wait2 == 35.0
    assert quota_gate_remaining(state_dir, min_gap_seconds=60.0, now_epoch=1025.0) == 35.0
    ok3, wait3 = try_claim_quota_resume_gate(state_dir, locks_dir, "job_2", min_gap_seconds=60.0, now_epoch=1060.5)
    assert ok3 is True and wait3 == 0.0

    # Shared probe cache
    calls = {"n": 0}

    def _fake_probe(_argv: list[str], *, group: str = "gemini", timeout: float = 30.0) -> dict[str, Any]:
        calls["n"] += 1
        return {
            "ok": True, "available": False, "group": group,
            "five_hour_pct": 0.0, "weekly_pct": 80.0,
            "five_hour_reset": None, "weekly_reset": None,
            "probed_at": time.time(), "error": None,
        }

    r1 = cached_probe_agy_usage(["agy"], state_dir=state_dir, locks_dir=locks_dir, max_age_seconds=60.0, probe_fn=_fake_probe)
    r2 = cached_probe_agy_usage(["agy"], state_dir=state_dir, locks_dir=locks_dir, max_age_seconds=60.0, probe_fn=_fake_probe)
    assert calls["n"] == 1 and r1["weekly_pct"] == 80.0 and r2["weekly_pct"] == 80.0
    r3 = cached_probe_agy_usage(["agy"], state_dir=state_dir, locks_dir=locks_dir, max_age_seconds=60.0, force=True, probe_fn=_fake_probe)
    assert calls["n"] == 2 and r3["weekly_pct"] == 80.0


def test_continue_message_validation_security(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    job_dir = ws / ".workfusion" / "jobs" / "wf_test"
    ws.mkdir()
    job_dir.mkdir(parents=True)
    outside = tmp_path / "outside.txt"
    outside.write_text("outside ok", encoding="utf-8")

    # Inline caps: 16,000 ok, 16,001 refused, no 1,000-char truncation!
    ok_text, sha, ln = _read_continue_message(
        message="a" * MAX_CONTINUE_MESSAGE_CHARS, message_file=None, workspace_dir=ws, job_dir=job_dir,
    )
    assert len(ok_text) == MAX_CONTINUE_MESSAGE_CHARS and ln == MAX_CONTINUE_MESSAGE_CHARS and len(sha) == 16
    with pytest.raises(ValueError, match="limit"):
        _read_continue_message(
            message="a" * (MAX_CONTINUE_MESSAGE_CHARS + 1), message_file=None, workspace_dir=ws, job_dir=job_dir,
        )

    # Both or neither or NUL refused
    in_ws = ws / "msg.md"
    in_ws.write_text("fix it", encoding="utf-8")
    with pytest.raises(ValueError, match="not both"):
        _read_continue_message(message="hi", message_file=str(in_ws), workspace_dir=ws, job_dir=job_dir)
    with pytest.raises(ValueError, match="requires"):
        _read_continue_message(message=None, message_file=None, workspace_dir=ws, job_dir=job_dir)
    with pytest.raises(ValueError, match="NUL"):
        _read_continue_message(message="bad\x00msg", message_file=None, workspace_dir=ws, job_dir=job_dir)

    # File caps: <= 128 KiB ok, > 128 KiB refused
    big_ok = ws / "ok128k.txt"
    big_ok.write_bytes(b"x" * MAX_CONTINUE_MESSAGE_FILE_BYTES)
    t_big, _, ln_big = _read_continue_message(
        message=None, message_file=str(big_ok), workspace_dir=ws, job_dir=job_dir, restrict_message_file=True,
    )
    assert ln_big == MAX_CONTINUE_MESSAGE_FILE_BYTES and len(t_big) == MAX_CONTINUE_MESSAGE_FILE_BYTES

    too_big = ws / "too_big.txt"
    too_big.write_bytes(b"x" * (MAX_CONTINUE_MESSAGE_FILE_BYTES + 1))
    with pytest.raises(ValueError, match="128 KiB"):
        _read_continue_message(message=None, message_file=str(too_big), workspace_dir=ws, job_dir=job_dir)

    # Non-UTF-8, directory, missing, UNC, reserved device names refused
    bad_utf = ws / "bad.bin"
    bad_utf.write_bytes(b"\xff\xfe\xfd")
    with pytest.raises(ValueError, match="UTF-8"):
        _read_continue_message(message=None, message_file=str(bad_utf), workspace_dir=ws, job_dir=job_dir)
    with pytest.raises(ValueError, match="regular file"):
        _read_continue_message(message=None, message_file=str(ws), workspace_dir=ws, job_dir=job_dir)
    with pytest.raises(ValueError, match="UNC"):
        _read_continue_message(message=None, message_file=r"\\server\share\x.txt", workspace_dir=ws, job_dir=job_dir)
    with pytest.raises(ValueError, match="reserved device"):
        _read_continue_message(message=None, message_file="CON.txt", workspace_dir=ws, job_dir=job_dir)

    # MCP path restriction vs CLI unrestricted
    with pytest.raises(ValueError, match="workspace_dir or job_dir"):
        _read_continue_message(
            message=None, message_file=str(outside), workspace_dir=ws, job_dir=job_dir, restrict_message_file=True,
        )
    t_out, _, _ = _read_continue_message(
        message=None, message_file=str(outside), workspace_dir=ws, job_dir=job_dir, restrict_message_file=False,
    )
    assert t_out == "outside ok"


# ==============================================================================
# Group B: Supervisor `continue` integration tests
# ==============================================================================

async def test_continue_from_failed_full_lifecycle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    call_log = tmp_path / "calls.jsonl"
    monkeypatch.setenv("FAKE_AGY_MODE", "fail_once_then_success")
    monkeypatch.setenv("FAKE_AGY_CALL_LOG", str(call_log))
    cfg = _make_config(tmp_path)
    mgr = JobManager(cfg)

    sub = await mgr.submit_task(
        "Continue lifecycle",
        "Check input file and compute metrics.",
        model="gemini-4-neon-high",
        session_key="ws-cont-life",
        ssh_hosts=[],
        fuse_review="off",
    )
    jid = sub["job_id"]
    res1 = await mgr.poll_task(jid, wait_seconds=15)
    assert res1["status"] == "FAILED"
    assert res1["attempt"] == 1
    conv1 = res1["conversation_id"]
    assert conv1

    files = JobFiles(Path(sub["job_dir"]))
    # Use a 2,500-char inline message to prove NO 1,000-char truncation!
    long_msg = "CREATED_FILE_NOW: " + ("guidance_detail_" * 160) + " END_MARKER_2500"
    assert len(long_msg) > 2000

    ok, cont = await mgr.supervise_task(jid, action="continue", message=long_msg, note="provided missing file")
    assert ok is True, cont
    assert cont["job_id"] == jid
    assert cont["attempt"] == 2
    assert cont["continues"] == 1
    assert cont["conversation_id"] == conv1
    assert "--attempt 2" in cont["wait_command"]

    res2 = await mgr.poll_task(jid, wait_seconds=15, min_attempt=2)
    assert res2["status"] == "SUCCESS"
    assert res2["attempt"] == 2
    assert res2["continues"] == 1
    assert res2["conversation_id"] == conv1
    assert res2["report"]["outcome"] == "success"
    # Verification sees attempt-1 tool output for attempt1_val=42.5 AND attempt-2 output for attempt2_val=99.1!
    assert res2["verification"]["ok"] is True
    assert res2["verification"]["flags_blocking"] == 0

    # Auto-resolution written cleanly!
    res_info = read_resolution(files, current_attempt=2)
    assert res_info is not None
    assert res_info["by"] == "auto"
    assert res_info["resolved_by"] == "continue"
    assert res_info["attempt"] == 2
    assert res_info["resolves_attempts"] == [1]
    assert res2.get("resolution", {}).get("resolved_by") == "continue"

    # Attempt 1 archive preserved
    att1 = files.attempts_dir / "1"
    assert (att1 / "status.json").is_file()
    assert (att1 / "full_result.json").is_file()
    assert (att1 / "result_summary.json").is_file()
    assert read_json(att1 / "status.json")["status"] == "FAILED"

    # Continue document has FULL 2,500-char message and NO full brief/12-rule preamble!
    c2_text = (files.dir / "continue_2.md").read_text(encoding="utf-8")
    assert "END_MARKER_2500" in c2_text
    assert "missing input file" in c2_text
    assert "Hard rules" not in c2_text
    assert "NEVER run blanket process kills" not in c2_text

    # Stream has attempt marker and fake_agy resumed exact conversation_id
    stream_lines = [json.loads(ln) for ln in files.stream.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert any(ev.get("event") == "wf_attempt" and ev.get("attempt") == 2 for ev in stream_lines)
    calls = [json.loads(ln) for ln in call_log.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(calls) == 2
    assert calls[1]["conv_in"] == conv1
    assert "continue_2.md" in calls[1]["prompt"]

    # Attempts metadata recorded in status.json and full_result.json
    st = read_status(files)
    assert len(st["attempts"]) == 2
    assert st["attempts"][0]["status"] == "FAILED" and st["attempts"][0]["attempt"] == 1
    assert st["attempts"][1]["status"] == "SUCCESS" and st["attempts"][1]["executed"] is True


async def test_continue_allowed_states_and_refusals(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _make_config(tmp_path)
    mgr = JobManager(cfg)

    # 1. Partial outcome -> allowed
    monkeypatch.setenv("FAKE_AGY_MODE", "partial_then_success")
    s_part = await mgr.submit_task("Partial", "Do work", ssh_hosts=[], fuse_review="off")
    r_part = await mgr.poll_task(s_part["job_id"], wait_seconds=15)
    assert r_part["status"] == "SUCCESS" and r_part["report"]["outcome"] == "partial"
    ok, c_part = await mgr.supervise_task(s_part["job_id"], action="continue", message="finish step 2")
    assert ok is True, c_part
    r_part2 = await mgr.poll_task(s_part["job_id"], wait_seconds=15, min_attempt=2)
    assert r_part2["status"] == "SUCCESS" and r_part2["report"]["outcome"] == "success"

    # Clean SUCCESS -> REFUSED!
    ok_clean, err_clean = await mgr.supervise_task(s_part["job_id"], action="continue", message="more")
    assert ok_clean is False
    assert "clean SUCCESS" in err_clean["error"]

    # 2. needs_decision non-empty -> allowed
    monkeypatch.setenv("FAKE_AGY_MODE", "needs_decision_then_success")
    s_nd = await mgr.submit_task("NeedsDec", "Pick option", ssh_hosts=[], fuse_review="off")
    r_nd = await mgr.poll_task(s_nd["job_id"], wait_seconds=15)
    assert r_nd["status"] == "SUCCESS" and r_nd["report"]["needs_decision"]
    ok, _ = await mgr.supervise_task(s_nd["job_id"], action="continue", message="Use lr=3e-4")
    assert ok is True
    r_nd2 = await mgr.poll_task(s_nd["job_id"], wait_seconds=15, min_attempt=2)
    assert r_nd2["status"] == "SUCCESS" and not r_nd2["report"].get("needs_decision")

    # 3. Unverdicted blocking verification flag -> allowed; if marked FP -> refused as clean!
    monkeypatch.setenv("FAKE_AGY_MODE", "blocking_flag_then_success")
    s_bf = await mgr.submit_task("BlockFlag", "Check num", ssh_hosts=[], fuse_review="off")
    r_bf = await mgr.poll_task(s_bf["job_id"], wait_seconds=15)
    assert r_bf["status"] == "SUCCESS" and r_bf["verification"]["flags_blocking"] > 0
    ok_fp, _ = mgr.record_flag_fp(s_bf["job_id"], "number_not_found", note="known fp")
    assert ok_fp is True
    ok_after_fp, err_after_fp = await mgr.supervise_task(s_bf["job_id"], action="continue", message="retry")
    assert ok_after_fp is False and "clean SUCCESS" in err_after_fp["error"]

    # Without FP verdict -> allowed!
    s_bf2 = await mgr.submit_task("BlockFlag2", "Check num", ssh_hosts=[], fuse_review="off")
    r_bf2 = await mgr.poll_task(s_bf2["job_id"], wait_seconds=15)
    assert r_bf2["verification"]["flags_blocking"] > 0
    ok_bf2, _ = await mgr.supervise_task(s_bf2["job_id"], action="continue", message="fix bogus number")
    assert ok_bf2 is True
    r_bf2_done = await mgr.poll_task(s_bf2["job_id"], wait_seconds=15, min_attempt=2)
    assert r_bf2_done["status"] == "SUCCESS" and r_bf2_done["verification"]["flags_blocking"] == 0

    # 4. Unknown conversation_id (auth_error before init) -> REFUSED
    monkeypatch.setenv("FAKE_AGY_MODE", "auth_error")
    s_nc = await mgr.submit_task("NoConv", "Do work", ssh_hosts=[], fuse_review="off")
    r_nc = await mgr.poll_task(s_nc["job_id"], wait_seconds=15)
    assert r_nc["status"] == "AUTH_REQUIRED" and not r_nc.get("conversation_id")
    ok_nc, err_nc = await mgr.supervise_task(s_nc["job_id"], action="continue", message="retry after login")
    assert ok_nc is False and "conversation_id" in err_nc["error"]

    # 5. Terminal statuses STALLED, CANCELLED, QUOTA_EXCEEDED, CIRCUIT_BROKEN, TIMEOUT, AUTH_REQUIRED (with conv_id) -> ALLOWED
    monkeypatch.setattr(mgr, "_spawn_runner", lambda _d: True)
    for idx_t, term_st in enumerate(("STALLED", "CANCELLED", "QUOTA_EXCEEDED", "CIRCUIT_BROKEN", "TIMEOUT", "AUTH_REQUIRED")):
        jid_t = f"wf_20261209_10000{idx_t}_aa000{idx_t}"
        jdir = Path(cfg.default_workspace) / ".workfusion" / "jobs" / jid_t
        jdir.mkdir(parents=True)
        (jdir / "artifacts").mkdir()
        files_t = JobFiles(jdir)
        files_t.prompt.write_text("brief", encoding="utf-8")
        atomic_write_json(files_t.spec, {
            "job_id": jid_t, "task_title": term_st, "model": "gemini-4-neon-high",
            "workspace_dir": cfg.default_workspace, "session_key": None, "read_only": True,
            "ssh_hosts": [], "runtime": mgr._runtime(),
        })
        write_status(files_t, {
            "job_id": jid_t, "status": term_st, "attempt": 1, "continues": 0,
            "conversation_id": f"conv-{term_st.lower()}", "error": f"ended {term_st}",
            "created_at": time.time() - 60, "finished_at": time.time() - 10,
        })
        mgr.store.register(jid_t, jdir, term_st)
        ok_t, res_t = await mgr.supervise_task(jid_t, action="continue", message=f"recover from {term_st}")
        assert ok_t is True, f"{term_st} failed: {res_t}"
        assert res_t["attempt"] == 2

    # 6. Refused on RUNNING (points to nudge) and PARKED (points to unpark)
    for idx_a, (active_st, hint) in enumerate((("RUNNING", "nudge"), ("QUEUED", "nudge"), ("PARKED", "unpark"))):
        jid_a = f"wf_20261209_10001{idx_a}_bb000{idx_a}"
        jdir = Path(cfg.default_workspace) / ".workfusion" / "jobs" / jid_a
        jdir.mkdir(parents=True)
        files_a = JobFiles(jdir)
        atomic_write_json(files_a.spec, {
            "job_id": jid_a, "task_title": active_st, "model": "gemini-4-neon-high",
            "workspace_dir": cfg.default_workspace, "session_key": None, "read_only": True,
            "ssh_hosts": [], "runtime": mgr._runtime(),
        })
        write_status(files_a, {
            "job_id": jid_a, "status": active_st, "attempt": 1, "created_at": time.time(),
            "conversation_id": "conv-active",
        })
        if active_st == "PARKED":
            atomic_write_json(files_a.park_state, {
                "version": 1, "active": True, "kind": "quota", "attempt": 1,
                "since": time.time(), "until": time.time() + 3600, "poll_seconds": 300,
                "quota_started_at": time.time(), "quota_deadline": time.time() + 3600, "quota_max_hours": 1.0,
                "wait_for": [{"quota": {"group": "gemini"}}],
            })
        mgr.store.register(jid_a, jdir, active_st)
        ok_a, err_a = await mgr.supervise_task(jid_a, action="continue", message="should fail")
        assert ok_a is False and hint in err_a["error"]

    # 7. Continue-only params rejected on non-continue actions
    ok_bad, err_bad = await mgr.supervise_task("wf_x", action="nudge", model="gemini-4-neon-xhigh")
    assert ok_bad is False and "only valid for action='continue'" in err_bad["error"]


async def test_continue_cas_double_continue_and_max_continues(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_AGY_MODE", "fail_always_after_init")
    cfg = _make_config(tmp_path, max_continues=2)
    mgr = JobManager(cfg)

    sub = await mgr.submit_task("CAS & Max", "Fail repeatedly", ssh_hosts=[], fuse_review="off")
    jid = sub["job_id"]
    res1 = await mgr.poll_task(jid, wait_seconds=15)
    assert res1["status"] == "FAILED"
    # Verify email redacted from error!
    assert "leak.me@example.com" not in (res1.get("error") or "")
    assert "<redacted>" in (res1.get("error") or "")

    # Concurrent double continue: exactly ONE succeeds, the other is refused!
    r_pair = await asyncio.gather(
        mgr.supervise_task(jid, action="continue", message="race 1"),
        mgr.supervise_task(jid, action="continue", message="race 2"),
    )
    oks = [ok for ok, _ in r_pair]
    assert sorted(oks) == [False, True], r_pair

    res2 = await mgr.poll_task(jid, wait_seconds=15, min_attempt=2)
    assert res2["status"] == "FAILED" and res2["attempt"] == 2 and res2["continues"] == 1

    # 2nd continue succeeds (reaches max_continues=2)
    ok2, _ = await mgr.supervise_task(jid, action="continue", message="try 3")
    assert ok2 is True
    res3 = await mgr.poll_task(jid, wait_seconds=15, min_attempt=3)
    assert res3["status"] == "FAILED" and res3["attempt"] == 3 and res3["continues"] == 2

    # 3rd continue refused by max_continues=2
    ok3, err3 = await mgr.supervise_task(jid, action="continue", message="try 4")
    assert ok3 is False and "max continues" in err3["error"]


async def test_continue_write_scope_and_session_key_conflicts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _make_config(tmp_path)
    mgr = JobManager(cfg)
    ws = Path(cfg.default_workspace)
    (ws / "src").mkdir()

    # Create failed job J1 with write_scope=["src/"] and session_key="sess-c"
    monkeypatch.setenv("FAKE_AGY_MODE", "fail_once_then_success")
    s1 = await mgr.submit_task(
        "Job1", "Edit src", session_key="sess-c", write_scope=["src/"], ssh_hosts=[], fuse_review="off",
    )
    j1 = s1["job_id"]
    r1 = await mgr.poll_task(j1, wait_seconds=15)
    assert r1["status"] == "FAILED"

    # Simulate an active job J2 holding overlapping write_scope=["src/a.py"] on a different session
    j2_dir = ws / ".workfusion" / "jobs" / "wf_20261209_110000_22aaaa"
    j2_dir.mkdir(parents=True)
    j2_files = JobFiles(j2_dir)
    j2_lock = FileLock(j2_files.runner_lock)
    assert j2_lock.try_acquire()
    try:
        atomic_write_json(j2_files.spec, {
            "job_id": j2_dir.name, "task_title": "Overlapper", "model": "gemini-4-neon-high",
            "workspace_dir": str(ws), "session_key": "other-sess", "write_scope": [str((ws / "src" / "a.py").resolve())],
            "ssh_hosts": [], "runtime": mgr._runtime(),
        })
        write_status(j2_files, {
            "job_id": j2_dir.name, "status": "RUNNING", "title": "Overlapper",
            "session_key": "other-sess", "created_at": time.time(),
            "write_scope": [str((ws / "src" / "a.py").resolve())],
        })
        mgr.store.register(j2_dir.name, j2_dir, "Overlapper", write_scope=[str((ws / "src" / "a.py").resolve())], session_key="other-sess")

        # Continue J1 refused on scope overlap
        ok_ov, err_ov = await mgr.supervise_task(j1, action="continue", message="fix")
        assert ok_ov is False and "write_scope overlaps" in err_ov["error"]

        # Simulate active job J3 on SAME session_key="sess-c" -> refused even with allow_scope_overlap=True
        j3_dir = ws / ".workfusion" / "jobs" / "wf_20261209_110001_33bbbb"
        j3_dir.mkdir(parents=True)
        j3_files = JobFiles(j3_dir)
        j3_lock = FileLock(j3_files.runner_lock)
        assert j3_lock.try_acquire()
        try:
            atomic_write_json(j3_files.spec, {
                "job_id": j3_dir.name, "task_title": "SameSess", "model": "gemini-4-neon-high",
                "workspace_dir": str(ws), "session_key": "sess-c", "ssh_hosts": [], "runtime": mgr._runtime(),
            })
            write_status(j3_files, {
                "job_id": j3_dir.name, "status": "RUNNING", "title": "SameSess",
                "session_key": "sess-c", "created_at": time.time(),
            })
            mgr.store.register(j3_dir.name, j3_dir, "SameSess", session_key="sess-c")
            ok_ss, err_ss = await mgr.supervise_task(j1, action="continue", message="fix", allow_scope_overlap=True)
            assert ok_ss is False and "session_key 'sess-c'" in err_ss["error"]
        finally:
            j3_lock.release()
        write_status(j3_files, {"job_id": j3_dir.name, "status": "SUCCESS", "session_key": "sess-c", "finished_at": time.time()})

        # Advance sessions.json to J3; continuing J1 with allow_scope_overlap=True succeeds WITHOUT clobbering sessions.json!
        rec_j3 = mgr.sessions.upsert(
            "sess-c", "conv-j3-newer", "gemini-4-neon-high", str(ws), j3_dir.name, "SUCCESS",
            expected_conversation_id=r1["conversation_id"],
        )
        assert rec_j3 is not None
        ok_go, res_go = await mgr.supervise_task(j1, action="continue", message="fix now", allow_scope_overlap=True)
        assert ok_go is True, res_go
        assert any("already advanced" in w for w in (res_go.get("warnings") or []))
        r1_done = await mgr.poll_task(j1, wait_seconds=15, min_attempt=2)
        assert r1_done["status"] == "SUCCESS"
        assert mgr.sessions.get("sess-c")["last_job_id"] == j3_dir.name
        assert mgr.sessions.get("sess-c")["conversation_id"] == "conv-j3-newer"
    finally:
        j2_lock.release()


async def test_continue_cli_positional_message_file_and_wait_attempt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_AGY_MODE", "fail_once_then_success")
    cfg = _make_config(tmp_path)
    mgr = JobManager(cfg)

    sub = await mgr.submit_task("CLI Continue", "Run CLI test", ssh_hosts=[], fuse_review="off")
    jid = sub["job_id"]
    res1 = await mgr.poll_task(jid, wait_seconds=15)
    assert res1["status"] == "FAILED"

    msg_file = tmp_path / "external_note.md"
    msg_file.write_text("CLI_FILE_GUIDANCE: create missing artifact and finish.", encoding="utf-8")

    # Positional `supervise <job> continue --message-file <path>`
    c_proc = _run_cli(
        "supervise", jid, "continue",
        "--message-file", str(msg_file),
        "--note", "from cli",
        "--state-dir", str(cfg.state_dir),
    )
    assert c_proc.returncode == 0, c_proc.stderr
    c_out = json.loads(c_proc.stdout)
    assert c_out["attempt"] == 2 and c_out["status"] == "QUEUED"

    # `ztc-wf wait <job> --attempt 2` returns attempt 2 SUCCESS
    w_proc = _run_cli(
        "wait", jid, "--attempt", "2", "--interval", "0.2", "--timeout-min", "1",
        "--state-dir", str(cfg.state_dir),
    )
    assert w_proc.returncode == 0, w_proc.stderr
    w_out = json.loads(w_proc.stdout)
    assert w_out["attempt"] == 2 and w_out["status"] == "SUCCESS"

    # `ztc-wf wait <job> --attempt 3` on terminal attempt 2 exits 2 cleanly (never hangs)
    w_bad = _run_cli(
        "wait", jid, "--attempt", "3", "--interval", "0.2", "--timeout-min", "1",
        "--state-dir", str(cfg.state_dir),
    )
    assert w_bad.returncode == 2
    assert "attempt 2" in w_bad.stderr


async def test_continue_model_override_fallback_and_conv_lost(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    call_log = tmp_path / "calls_mod.jsonl"
    monkeypatch.setenv("FAKE_AGY_MODE", "fail_once_then_success")
    monkeypatch.setenv("FAKE_AGY_CALL_LOG", str(call_log))
    monkeypatch.setenv("FAKE_AGY_REJECT_MODEL_SWITCH", "1")
    monkeypatch.setenv("FAKE_AGY_ORIG_MODEL", "gemini-4-neon-high")
    cfg = _make_config(tmp_path)
    mgr = JobManager(cfg)

    sub = await mgr.submit_task("Model Fallback", "Try xhigh on continue", model="gemini-4-neon-high", ssh_hosts=[], fuse_review="off")
    jid = sub["job_id"]
    r1 = await mgr.poll_task(jid, wait_seconds=15)
    assert r1["status"] == "FAILED"

    ok, _ = await mgr.supervise_task(jid, action="continue", message="switch to xhigh", model="gemini-4-neon-xhigh")
    assert ok is True
    r2 = await mgr.poll_task(jid, wait_seconds=15, min_attempt=2)
    assert r2["status"] == "SUCCESS"
    assert r2["attempts"][-1].get("model_fallback") is True

    # Conversation-lost fallback recovery
    monkeypatch.delenv("FAKE_AGY_REJECT_MODEL_SWITCH", raising=False)
    monkeypatch.setenv("FAKE_AGY_MODE", "fail_once_then_success")
    sub_cl = await mgr.submit_task("ConvLost", "Work", ssh_hosts=[], fuse_review="off")
    r_cl1 = await mgr.poll_task(sub_cl["job_id"], wait_seconds=15)
    assert r_cl1["status"] == "FAILED"
    old_conv = r_cl1["conversation_id"]

    monkeypatch.setenv("FAKE_AGY_MODE", "conv_lost_once")
    ok_cl, _ = await mgr.supervise_task(sub_cl["job_id"], action="continue", message="resume lost conv")
    assert ok_cl is True
    r_cl2 = await mgr.poll_task(sub_cl["job_id"], wait_seconds=15, min_attempt=2)
    assert r_cl2["status"] == "SUCCESS"
    assert r_cl2["conversation_id"] != old_conv
    assert r_cl2["attempts"][-1].get("conversation_lost") is True
    assert (Path(sub_cl["job_dir"]) / "conv_lost_recovery.md").is_file()


async def test_continue_cancel_recover_alert_ids_and_colab_reopen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _make_config(tmp_path)
    mgr = JobManager(cfg)
    ws = Path(cfg.default_workspace)

    # 1. Cancel a continued job while running
    monkeypatch.setenv("FAKE_AGY_MODE", "fail_once_then_success")
    sub = await mgr.submit_task("CancelCont", "Will cancel", ssh_hosts=[], fuse_review="off")
    jid = sub["job_id"]
    r1 = await mgr.poll_task(jid, wait_seconds=15)
    assert r1["status"] == "FAILED"

    monkeypatch.setenv("FAKE_AGY_MODE", "slow")
    ok_c, _ = await mgr.supervise_task(jid, action="continue", message="go slow")
    assert ok_c is True
    await _wait_status(mgr, jid, lambda p: p.get("status") == "RUNNING" and p.get("attempt") == 2)
    cres = await mgr.cancel_task(jid, reason="stop attempt 2")
    assert cres["status"] == "CANCELLED"
    files = JobFiles(Path(sub["job_dir"]))
    assert not files.continue_state.exists()

    # 2. Dead runner on reopened job BEFORE agy spawned -> recover marks FAILED, executed=False, continues NOT consumed!
    monkeypatch.setattr(mgr, "_spawn_runner", lambda _d: True)
    ok_c2, _ = await mgr.supervise_task(jid, action="continue", message="dead before spawn")
    assert ok_c2 is True
    # Backdate reopened_at past RUNNER_START_GRACE_S so recover treats it as dead
    st_dead = read_status(files)
    assert st_dead["attempt"] == 3 and st_dead["continues"] == 2
    st_dead["reopened_at"] = time.time() - 60.0
    write_status(files, st_dead)
    rec = mgr.recover_parked_jobs()
    assert jid in rec["failed"]
    st_after = read_status(files)
    assert st_after["status"] == "FAILED"
    assert st_after["continues"] == 1  # attempt 3 never spawned agy -> slot NOT consumed!
    assert st_after["attempts"][-1]["executed"] is False

    # 3. Stall alert IDs monotonically increase across attempts & Colab tombstone reopened
    jid_col = "wf_20261209_120000_c01ab1"
    jdir_c = ws / ".workfusion" / "jobs" / jid_col
    jdir_c.mkdir(parents=True)
    (jdir_c / "artifacts").mkdir()
    fc = JobFiles(jdir_c)
    fc.prompt.write_text("brief", encoding="utf-8")
    atomic_write_json(fc.spec, {
        "job_id": jid_col, "task_title": "ColabReopen", "model": "gemini-4-neon-high",
        "workspace_dir": str(ws), "session_key": None, "ssh_hosts": [], "colab": True,
        "colab_budget_cu": 20.0, "runtime": mgr._runtime(),
    })
    write_status(fc, {
        "job_id": jid_col, "status": "FAILED", "attempt": 1, "continues": 0,
        "conversation_id": "conv-colab-1", "created_at": time.time() - 100, "finished_at": time.time() - 10,
        "last_stall": {"id": 4, "state": "cleared"},
        "colab": True, "colab_budget_cu": 20.0,
    })
    mgr.store.register(jid_col, jdir_c, "ColabReopen")
    freeze_policy_on_submit(cfg, jid_col, 20.0)
    reap_job_runtimes(cfg, jid_col, reason="test_close", close_job=True)
    rt_before = read_json(cfg.colab_runtimes_file)
    assert jid_col in (rt_before.get("closed_jobs") or {})

    ok_col, _ = await mgr.supervise_task(jid_col, action="continue", message="reopen colab")
    assert ok_col is True
    st_col = read_status(fc)
    assert st_col["next_alert_id"] == 5  # strictly > 4!
    rt_after = read_json(cfg.colab_runtimes_file)
    assert jid_col not in (rt_after.get("closed_jobs") or {})


async def test_continue_downstream_readers_and_mcp_tool_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_AGY_MODE", "fail_once_then_success")
    cfg = _make_config(tmp_path)
    mcp, mgr = create_server(cfg)

    # MCP tool count is 12 (11 + v1.7 wf_read_artifact) and wf_supervise_task exposes continue + new args
    tools = {t.name: t for t in await mcp.list_tools()}
    assert len(tools) == 12
    sup_schema = getattr(tools["wf_supervise_task"], "input_schema", None) or getattr(
        tools["wf_supervise_task"], "inputSchema", {}
    )
    props = sup_schema.get("properties") or {}
    assert "continue" in (props.get("action", {}).get("enum") or [])
    for k in ("message_file", "model", "allow_scope_overlap"):
        assert k in props

    sub = await mgr.submit_task("Downstream", "Check digest & workstream", session_key="ws-down", ssh_hosts=[], fuse_review="off")
    jid = sub["job_id"]
    r1 = await mgr.poll_task(jid, wait_seconds=15)
    assert r1["status"] == "FAILED"

    # Digest sees attempt 1 and marks it seen
    d1 = mgr.digest(scope="all", mark_seen=True)
    assert jid in d1
    d1_again = mgr.digest(scope="all", mark_seen=True)
    assert jid not in d1_again

    # Continue to attempt 2 -> digest MUST show attempt 2 even though attempt 1 was seen!
    ok, _ = await mgr.supervise_task(jid, action="continue", message="finish cleanly")
    assert ok is True
    r2 = await mgr.poll_task(jid, wait_seconds=15, min_attempt=2)
    assert r2["status"] == "SUCCESS"

    d2 = mgr.digest(scope="all", mark_seen=True)
    assert jid in d2 and "attempt 2" in d2
    d2_again = mgr.digest(scope="all", mark_seen=True)
    assert jid not in d2_again

    # Workstreams updated and rebuildable with `[attempt 2]`
    ok_ws, ws_text, ws_data = mgr.workstreams_view(key="ws-down")
    assert ok_ws is True and "[attempt 2]" in ws_text
    assert ws_data["turns"][-1]["attempt"] == 2
    reb = mgr.rebuild_workstreams()
    assert reb["rebuilt"] >= 1
    ok_ws2, ws_text2, _ = mgr.workstreams_view(key="ws-down")
    assert ok_ws2 is True and "[attempt 2]" in ws_text2

    # Health check exposes v1.3.0 config knobs
    hc = await mgr.health_check()
    assert hc["max_continues"] == 5
    assert hc["quota_poll_seconds"] == 300
    assert hc["quota_max_hours"] == 24.0


# ==============================================================================
# Group C: Automatic Quota Recovery Addendum integration tests
# ==============================================================================

async def test_auto_quota_wait_wake_on_agy_usage_slot_released_no_email_leak(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    usage_file = tmp_path / "usage.txt"
    usage_file.write_text(
        "Account: secret.owner@example.com\n"
        "Gemini Models\tWeekly Limit Remaining\t85%\t2026-12-16T13:13:49Z\n"
        "Gemini Models\tFive Hour Limit Remaining\t0%\t2026-12-09T18:13:49Z\n",
        encoding="utf-8",
    )
    call_log = tmp_path / "quota_calls.jsonl"
    monkeypatch.setenv("FAKE_AGY_MODE", "quota_after_init_then_success")
    monkeypatch.setenv("FAKE_AGY_QUOTA_FAILS", "1")
    monkeypatch.setenv("FAKE_AGY_USAGE_FILE", str(usage_file))
    monkeypatch.setenv("FAKE_AGY_CALL_LOG", str(call_log))

    # Concurrency = 1 so we prove the slot is RELEASED during quota-wait!
    cfg = _make_config(
        tmp_path, max_concurrent_jobs=1, reserved_slots=0,
        quota_poll_seconds=10, quota_resume_gap_seconds=0.0,
    )
    mgr = JobManager(cfg)

    # Patch _runtime for fast 0.15s quota polling in test
    orig_rt = mgr._runtime
    monkeypatch.setattr(mgr, "_runtime", lambda: {**orig_rt(), "quota_poll_seconds": 0.15, "quota_resume_gap_seconds": 0.0})

    s1 = await mgr.submit_task(
        "QuotaLocal", "Local-only job hitting 429", session_key="ws-quota", ssh_hosts=[], fuse_review="off",
    )
    j1 = s1["job_id"]

    # Wait until J1 enters PARKED (kind="quota") and initial usage probe populates five_hour_pct
    snap_p = await _wait_status(
        mgr, j1,
        lambda p: (
            p.get("status") == "PARKED"
            and (p.get("parked") or {}).get("kind") == "quota"
            and (p.get("parked") or {}).get("quota", {}).get("five_hour_pct") is not None
        ),
        timeout=15.0,
    )
    assert snap_p["parked"]["reason"] == "quota"
    assert snap_p["parked"]["quota"].get("five_hour_pct") == 0.0
    assert snap_p["parked"]["quota"].get("weekly_pct") == 85.0

    # Verify slot is RELEASED: submit J2 (different session) with max_concurrent_jobs=1 -> finishes immediately!
    monkeypatch.setenv("FAKE_AGY_MODE", "clean_success")
    s2 = await mgr.submit_task("ConcurrentOther", "Needs freed slot", ssh_hosts=[], fuse_review="off")
    r2 = await mgr.poll_task(s2["job_id"], wait_seconds=15)
    assert r2["status"] == "SUCCESS"

    # Restore quota > 0 -> J1 wakes automatically and finishes SUCCESS in SAME conversation!
    monkeypatch.setenv("FAKE_AGY_MODE", "quota_after_init_then_success")
    usage_file.write_text(
        "Account: secret.owner@example.com\n"
        "Gemini Models\tWeekly Limit Remaining\t85%\t2026-12-16T13:13:49Z\n"
        "Gemini Models\tFive Hour Limit Remaining\t50%\t2026-12-09T18:13:49Z\n",
        encoding="utf-8",
    )
    r1 = await mgr.poll_task(j1, wait_seconds=15)
    assert r1["status"] == "SUCCESS", r1
    assert r1["report"]["outcome"] == "success"
    assert r1["quota_resumes"] == 1
    assert r1["verification"]["ok"] is True
    # The RUNNING write after the quota wait carries the resume stamp the Colab idle reaper uses.
    st_q = read_status(JobFiles(Path(s1["job_dir"])))
    assert isinstance(st_q.get("resumed_at"), float)
    assert st_q["resumed_at"] >= float(st_q["started_at"])

    # Same conversation_id resumed, quota_resume_1.md created, ZERO email leakage anywhere!
    calls = [json.loads(ln) for ln in call_log.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(calls) == 2
    assert calls[1]["conv_in"] == calls[0]["conv"]
    files1 = JobFiles(Path(s1["job_dir"]))
    assert (files1.dir / "quota_resume_1.md").is_file()
    for fname in ("status.json", "full_result.json", "runner.log", "quota_resume_1.md"):
        txt = (files1.dir / fname).read_text(encoding="utf-8", errors="replace")
        assert "secret.owner@example.com" not in txt
        assert "secret.acct@example.com" not in txt


async def test_auto_quota_wait_wake_on_reset_time_and_pre_init(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    usage_file = tmp_path / "usage_zero.txt"
    usage_file.write_text(
        "Gemini Models\tWeekly Limit Remaining\t80%\t\n"
        "Gemini Models\tFive Hour Limit Remaining\t0%\t\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("FAKE_AGY_MODE", "quota_after_init_then_success")
    monkeypatch.setenv("FAKE_AGY_QUOTA_FAILS", "1")
    monkeypatch.setenv("FAKE_AGY_QUOTA_MSG", "Error: RESOURCE_EXHAUSTED (HTTP 429). Resets in 1s.")
    monkeypatch.setenv("FAKE_AGY_USAGE_FILE", str(usage_file))

    cfg = _make_config(tmp_path)
    mgr = JobManager(cfg)
    orig_rt = mgr._runtime
    # Poll interval long (30s) so wake MUST happen from parsed reset_time (1s), NOT agy usage!
    monkeypatch.setattr(mgr, "_runtime", lambda: {**orig_rt(), "quota_poll_seconds": 30.0, "quota_resume_gap_seconds": 0.0})

    s1 = await mgr.submit_task("ResetTimeWake", "Wake at reset time", ssh_hosts=[], fuse_review="off")
    r1 = await mgr.poll_task(s1["job_id"], wait_seconds=15)
    assert r1["status"] == "SUCCESS", r1
    assert r1["quota_resumes"] == 1
    qdoc = (Path(s1["job_dir"]) / "quota_resume_1.md").read_text(encoding="utf-8")
    assert "reset_time" in qdoc

    # Pre-init 429 (no conversation_id before quota-wait) -> wakes and re-runs original prompt.md!
    pre_log = tmp_path / "pre_init_calls.jsonl"
    monkeypatch.setenv("FAKE_AGY_CALL_LOG", str(pre_log))
    monkeypatch.setenv("FAKE_AGY_MODE", "quota_before_init_then_success")
    monkeypatch.setenv("FAKE_AGY_QUOTA_FAILS", "1")
    monkeypatch.setenv("FAKE_AGY_QUOTA_MSG", "Error: RESOURCE_EXHAUSTED (HTTP 429). Resets in 1s.")
    s2 = await mgr.submit_task("PreInitQuota", "429 before init", ssh_hosts=[], fuse_review="off")
    r2 = await mgr.poll_task(s2["job_id"], wait_seconds=15)
    assert r2["status"] == "SUCCESS", r2
    assert r2["quota_resumes"] == 1


async def test_auto_quota_wait_expiry_park_off_and_contradiction_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    usage_file = tmp_path / "usage_state.txt"
    usage_file.write_text(
        "Gemini Models\tWeekly Limit Remaining\t80%\t\n"
        "Gemini Models\tFive Hour Limit Remaining\t0%\t\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("FAKE_AGY_MODE", "quota_always")
    monkeypatch.setenv("FAKE_AGY_USAGE_FILE", str(usage_file))
    cfg = _make_config(tmp_path)
    mgr = JobManager(cfg)
    orig_rt = mgr._runtime

    # 1. park_policy="off" -> immediately terminal QUOTA_EXCEEDED
    s_off = await mgr.submit_task("NoQuotaPark", "Off", park_policy="off", ssh_hosts=[], fuse_review="off")
    r_off = await mgr.poll_task(s_off["job_id"], wait_seconds=15)
    assert r_off["status"] == "QUOTA_EXCEEDED"
    assert not r_off.get("quota_resumes")
    assert "secret.acct@example.com" not in (r_off.get("error") or "")

    # 2. Tiny max_hours (~0.8s) with usage staying 0% -> expires into terminal QUOTA_EXCEEDED
    monkeypatch.setattr(
        mgr, "_runtime",
        lambda: {**orig_rt(), "quota_poll_seconds": 0.15, "quota_max_hours": 0.00025, "quota_resume_gap_seconds": 0.0},
    )
    s_exp = await mgr.submit_task("QuotaExpire", "Wait expires", ssh_hosts=[], fuse_review="off")
    r_exp = await mgr.poll_task(s_exp["job_id"], wait_seconds=15)
    assert r_exp["status"] == "QUOTA_EXCEEDED"
    assert "exhausted" in (r_exp.get("error") or "").lower()

    # 3. Contradiction cap: agy usage claims available (50%) while agy keeps returning 429 -> stops after 3x!
    usage_file.write_text(
        "Gemini Models\tWeekly Limit Remaining\t90%\t\n"
        "Gemini Models\tFive Hour Limit Remaining\t50%\t\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        mgr, "_runtime",
        lambda: {**orig_rt(), "quota_poll_seconds": 0.15, "quota_max_hours": 1.0, "quota_resume_gap_seconds": 0.0},
    )
    s_con = await mgr.submit_task("QuotaContradict", "Probe lies", ssh_hosts=[], fuse_review="off")
    r_con = await mgr.poll_task(s_con["job_id"], wait_seconds=20)
    assert r_con["status"] == "QUOTA_EXCEEDED"
    assert r_con.get("quota_resumes", 0) == 3
    assert "3 times" in (r_con.get("error") or "")


async def test_auto_quota_wait_anti_stampede_gate_and_crash_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    usage_file = tmp_path / "usage_gate.txt"
    usage_file.write_text(
        "Gemini Models\tWeekly Limit Remaining\t85%\t\n"
        "Gemini Models\tFive Hour Limit Remaining\t0%\t\n",
        encoding="utf-8",
    )
    call_log_1 = tmp_path / "gate_c1.jsonl"
    call_log_2 = tmp_path / "gate_c2.jsonl"
    monkeypatch.setenv("FAKE_AGY_MODE", "quota_after_init_then_success")
    monkeypatch.setenv("FAKE_AGY_QUOTA_FAILS", "1")
    monkeypatch.setenv("FAKE_AGY_USAGE_FILE", str(usage_file))

    cfg = _make_config(tmp_path, max_concurrent_jobs=2, reserved_slots=0)
    mgr = JobManager(cfg)
    orig_rt = mgr._runtime
    monkeypatch.setattr(
        mgr, "_runtime",
        lambda: {**orig_rt(), "quota_poll_seconds": 0.15, "quota_max_hours": 1.0, "quota_resume_gap_seconds": 1.5},
    )

    monkeypatch.setenv("FAKE_AGY_CALL_LOG", str(call_log_1))
    s1 = await mgr.submit_task("GateJob1", "Wait on quota 1", ssh_hosts=[], fuse_review="off")
    await _wait_status(mgr, s1["job_id"], lambda p: p.get("status") == "PARKED", timeout=15.0)

    monkeypatch.setenv("FAKE_AGY_CALL_LOG", str(call_log_2))
    s2 = await mgr.submit_task("GateJob2", "Wait on quota 2", ssh_hosts=[], fuse_review="off")
    await _wait_status(mgr, s2["job_id"], lambda p: p.get("status") == "PARKED", timeout=15.0)

    # Flip quota available -> both wake, throttled by 1.5s global gate!
    usage_file.write_text(
        "Gemini Models\tWeekly Limit Remaining\t85%\t\n"
        "Gemini Models\tFive Hour Limit Remaining\t60%\t\n",
        encoding="utf-8",
    )
    r1, r2 = await asyncio.gather(
        mgr.poll_task(s1["job_id"], wait_seconds=20),
        mgr.poll_task(s2["job_id"], wait_seconds=20),
    )
    assert r1["status"] == "SUCCESS" and r2["status"] == "SUCCESS"
    c1 = [json.loads(ln) for ln in call_log_1.read_text(encoding="utf-8").splitlines() if ln.strip()]
    c2 = [json.loads(ln) for ln in call_log_2.read_text(encoding="utf-8").splitlines() if ln.strip()]
    resume_ts = sorted([c1[1]["ts"], c2[1]["ts"]])
    assert (resume_ts[1] - resume_ts[0]) >= 1.2, f"Gate gap too small: {resume_ts}"

    # Crash recovery of quota-parked runner via `ztc-wf recover`
    monkeypatch.delenv("FAKE_AGY_CALL_LOG", raising=False)
    monkeypatch.setenv("FAKE_AGY_MODE", "clean_success")
    jid_rec = "wf_20261209_130000_00ec01"
    jdir_r = Path(cfg.default_workspace) / ".workfusion" / "jobs" / jid_rec
    jdir_r.mkdir(parents=True)
    (jdir_r / "artifacts").mkdir()
    fr = JobFiles(jdir_r)
    fr.prompt.write_text("brief", encoding="utf-8")
    now = time.time()
    atomic_write_json(fr.spec, {
        "job_id": jid_rec, "task_title": "QuotaCrashRecover", "model": "gemini-4-neon-high",
        "workspace_dir": cfg.default_workspace, "session_key": None, "ssh_hosts": [],
        "park_policy": "auto", "runtime": {**orig_rt(), "quota_poll_seconds": 0.15, "quota_max_hours": 1.0, "quota_resume_gap_seconds": 0.0},
    })
    atomic_write_json(fr.park_state, {
        "version": 1, "active": True, "kind": "quota", "reason": "quota", "attempt": 1,
        "conversation_id": "conv-qrec-1", "base_conversation_id": "conv-qrec-1", "had_conversation": True,
        "orig_prompt_file": "prompt.md", "since": now - 10, "until": now + 3600, "poll_seconds": 0.15,
        "quota_started_at": now - 10, "quota_deadline": now + 3600, "quota_max_hours": 1.0,
        "quota_group": "gemini", "quota_model": "gemini-4-neon-high",
        "wait_for": [{"quota": {"group": "gemini", "model": "gemini-4-neon-high"}}],
        "tracker": {"conversation_id": "conv-qrec-1"},
    })
    write_status(fr, {
        "job_id": jid_rec, "status": "PARKED", "attempt": 1, "created_at": now - 20,
        "conversation_id": "conv-qrec-1", "parked": {"kind": "quota", "reason": "quota", "since": now - 10, "until": now + 3600},
    })
    mgr.store.register(jid_rec, jdir_r, "QuotaCrashRecover")

    rec = mgr.recover_parked_jobs([jid_rec])
    assert rec["recovered"] == [jid_rec]
    r_rec = await mgr.poll_task(jid_rec, wait_seconds=15)
    assert r_rec["status"] == "SUCCESS", r_rec
    assert r_rec["quota_resumes"] == 1


async def test_opus_review_regressions_continue_preinit_quota_self_queue_and_legacy_cancel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify fixes for Opus 5.5 code review findings #1, #2, #4, #5, #6, #8b."""
    from ztc_workfusion.agy_runner import StreamTracker
    from ztc_workfusion.jobstore import pending_predecessor, session_queue_entry, write_resolution

    # Finding #4: StreamTracker.to_snapshot redacts plain and %40 emails
    tr = StreamTracker(10, 5)
    tr.step_errors.append("quota reached for leak.one@example.com and leak%40two.example.org")
    tr.trace.append("tool failed for leak.three@example.com")
    tr.last_text = "email is leak.four@example.com"
    snap = tr.to_snapshot()
    snap_s = json.dumps(snap)
    for bad in ("leak.one", "leak%40two", "leak.three", "leak.four"):
        assert bad not in snap_s

    # Finding #5: legacy resolution.json without `attempt` matches attempt 1, NOT attempt 2
    jdir_r = tmp_path / "res_test"
    jdir_r.mkdir()
    fr = JobFiles(jdir_r)
    write_resolution(fr, by="coordinator", note="legacy")
    assert read_resolution(fr, current_attempt=1) is not None
    assert read_resolution(fr, current_attempt=2) is None

    # Finding #2: pending_predecessor skips and unlinks job's own leftover older queue entry
    q_locks = tmp_path / "qlocks"
    old_e = session_queue_entry(q_locks, "k1", 100, "wf_20261209_140000_aaaaaa")
    new_e = session_queue_entry(q_locks, "k1", 200, "wf_20261209_140000_aaaaaa")
    atomic_write_json(old_e, {"job_id": "wf_20261209_140000_aaaaaa", "job_dir": str(jdir_r)})
    atomic_write_json(new_e, {"job_id": "wf_20261209_140000_aaaaaa", "job_dir": str(jdir_r)})
    assert pending_predecessor(new_e) is None
    assert not old_e.exists()

    # Finding #1 & #6: continued attempt with legacy v1.2 cancel decision in supervisor.json,
    # hitting 429 BEFORE init -> does NOT get cancelled AND replays `continue_2.md` after quota wakes!
    usage_file = tmp_path / "u_pre.txt"
    usage_file.write_text(
        "Gemini Models\tWeekly Limit Remaining\t80%\t\n"
        "Gemini Models\tFive Hour Limit Remaining\t0%\t\n",
        encoding="utf-8",
    )
    call_log = tmp_path / "pre_cont_calls.jsonl"
    monkeypatch.setenv("FAKE_AGY_MODE", "fail_once_then_success")
    monkeypatch.setenv("FAKE_AGY_CALL_LOG", str(call_log))
    monkeypatch.setenv("FAKE_AGY_USAGE_FILE", str(usage_file))
    cfg = _make_config(tmp_path)
    mgr = JobManager(cfg)
    orig_rt = mgr._runtime
    monkeypatch.setattr(
        mgr, "_runtime",
        lambda: {**orig_rt(), "quota_poll_seconds": 0.15, "quota_max_hours": 1.0, "quota_resume_gap_seconds": 0.0},
    )

    s1 = await mgr.submit_task("ContPreInit429", "Do task", ssh_hosts=[], fuse_review="off")
    jid = s1["job_id"]
    r1 = await mgr.poll_task(jid, wait_seconds=15)
    assert r1["status"] == "FAILED"
    conv1 = r1["conversation_id"]
    files = JobFiles(Path(s1["job_dir"]))

    # Inject a legacy v1.2 `cancel` decision (no `attempt` key, timestamp earlier than reopen)
    atomic_write_json(files.supervisor, {
        "next_id": 2,
        "decisions": [{"id": 1, "action": "cancel", "by": "coordinator", "note": "old v1.2 cancel", "at": time.time() - 50}],
    })

    # Switch to pre-init 429 for call #2 (first call of attempt 2), then success on call #3!
    monkeypatch.setenv("FAKE_AGY_MODE", "quota_before_init_then_success")
    monkeypatch.setenv("FAKE_AGY_QUOTA_FAILS", "2")
    monkeypatch.setenv("FAKE_AGY_QUOTA_MSG", "Error: RESOURCE_EXHAUSTED (HTTP 429). Resets in 1s.")

    ok, _ = await mgr.supervise_task(jid, action="continue", message="MUST_DELIVER_CONTINUE_2")
    assert ok is True
    r2 = await mgr.poll_task(jid, wait_seconds=20, min_attempt=2)
    assert r2["status"] == "SUCCESS", r2
    assert r2["attempt"] == 2
    assert r2["quota_resumes"] == 1
    calls = [json.loads(ln) for ln in call_log.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(calls) == 3
    # Call #3 (post-quota-wake) MUST still resume conv1 AND point to `continue_2.md` (NOT quota_resume_1.md)!
    assert calls[2]["conv_in"] == conv1
    assert "continue_2.md" in calls[2]["prompt"]

