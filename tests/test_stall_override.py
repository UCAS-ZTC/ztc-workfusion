"""Tests for 30-min default stall threshold, per-job stall_minutes, live set_stall, and backstop floor."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from ztc_workfusion import runner as runner_mod
from ztc_workfusion.config import (
    DEFAULT_STALL_MINUTES,
    DEFAULT_STALL_SECONDS,
    MAX_STALL_MINUTES,
    MCP_STALL_GRACE_S,
    MIN_STALL_MINUTES,
    WorkfusionConfig,
    clamp_stall_minutes,
    effective_unattended_seconds,
)
from ztc_workfusion.digest import build_finished_item, format_finished_block
from ztc_workfusion.fsutil import atomic_write_json, read_json
from ztc_workfusion.job_manager import JobManager
from ztc_workfusion.jobstore import JobFiles, append_supervisor_decision, read_status
from ztc_workfusion.runner import stall_deadline
from ztc_workfusion.server import build_instructions, create_server

REPO_ROOT = Path(__file__).resolve().parents[1]
FAKE_AGY = REPO_ROOT / "tests" / "fake_agy.py"


def _config(tmp_path: Path, **overrides) -> WorkfusionConfig:
    ws = tmp_path / "ws"
    ws.mkdir(exist_ok=True)
    defaults = dict(
        agy_bin=sys.executable,
        agy_command_prefix=(sys.executable, str(FAKE_AGY)),
        python_exe=sys.executable,
        allowed_ssh_hosts=("gpu-box",),
        default_ssh_hosts=("gpu-box",),
        state_dir=tmp_path / "state",
        default_workspace=str(ws),
        max_return_bytes=4096,
        verify_remote=False,
        agy_mcp_config=tmp_path / "mcp_config.json",
    )
    defaults.update(overrides)
    return WorkfusionConfig(**defaults)


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    env["PYTHONUTF8"] = "1"
    return subprocess.run(
        [sys.executable, "-m", "ztc_workfusion.cli", *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        timeout=30,
    )


async def _wait_until(pred, *, timeout: float = 12.0, step: float = 0.05):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        val = pred()
        if val:
            return val
        await asyncio.sleep(step)
    raise AssertionError(f"Condition not met within {timeout}s")


def test_stall_defaults_env_override_and_clamp(monkeypatch: pytest.MonkeyPatch) -> None:
    assert DEFAULT_STALL_MINUTES == 30
    assert DEFAULT_STALL_SECONDS == 1800
    assert MIN_STALL_MINUTES == 3
    assert MAX_STALL_MINUTES == 720

    monkeypatch.delenv("ZTC_WF_STALL_MIN", raising=False)
    assert WorkfusionConfig.from_env().stall_seconds == 1800.0

    monkeypatch.setenv("ZTC_WF_STALL_MIN", "1")
    assert WorkfusionConfig.from_env().stall_seconds == 180.0
    monkeypatch.setenv("ZTC_WF_STALL_MIN", "45")
    assert WorkfusionConfig.from_env().stall_seconds == 2700.0
    monkeypatch.setenv("ZTC_WF_STALL_MIN", "720")
    assert WorkfusionConfig.from_env().stall_seconds == 43200.0
    monkeypatch.setenv("ZTC_WF_STALL_MIN", "9999")
    assert WorkfusionConfig.from_env().stall_seconds == 43200.0

    assert clamp_stall_minutes(1) == 3.0
    assert clamp_stall_minutes(0) == 3.0
    assert clamp_stall_minutes(-5) == 3.0
    assert clamp_stall_minutes(3) == 3.0
    assert clamp_stall_minutes(45.126) == 45.13
    assert clamp_stall_minutes(720) == 720.0
    assert clamp_stall_minutes(999) == 720.0
    for bad in (True, False, float("nan"), float("inf"), float("-inf"), "abc"):
        with pytest.raises(ValueError):
            clamp_stall_minutes(bad)  # type: ignore[arg-type]


def test_effective_unattended_seconds_floor() -> None:
    assert effective_unattended_seconds(0, 1800) == 0.0
    assert effective_unattended_seconds(-5, 1800) == 0.0
    assert effective_unattended_seconds(7200, 1800) == 7200.0
    assert effective_unattended_seconds(7200, 3600) == 7200.0
    assert effective_unattended_seconds(7200, 5400) == 10800.0
    assert effective_unattended_seconds(7200, 43200) == 86400.0
    assert effective_unattended_seconds(10, 60) == 120.0


def test_mcp_grace_stacks_on_per_job_stall_minutes() -> None:
    base = 1000.0
    # Short per-job stall (3 min = 180s) still gets MCP grace (960 + 120 = 1080s)
    mcp_dl = base + 960.0 + MCP_STALL_GRACE_S
    assert stall_deadline(base, 180.0, [mcp_dl]) == mcp_dl
    # Long per-job stall (60 min = 3600s) wins over shorter MCP grace (180 + 120 = 300s)
    short_mcp = base + 180.0 + MCP_STALL_GRACE_S
    assert stall_deadline(base, 3600.0, [short_mcp]) == base + 3600.0


@pytest.mark.asyncio
async def test_submit_stall_minutes_clamp_and_visibility(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_AGY_MODE", "ok")
    cfg = _config(tmp_path)
    mcp, mgr = create_server(cfg)

    instr = build_instructions(cfg)
    assert "30-minute" in instr
    assert "stall_minutes" in instr
    assert "set_stall" in instr
    assert "max(unattended, 2 * stall_minutes)" in instr

    tools = {t.name: t for t in await mcp.list_tools()}
    submit_schema = getattr(tools["wf_submit_task"], "input_schema", None) or getattr(
        tools["wf_submit_task"], "inputSchema", {}
    )
    assert "stall_minutes" in (submit_schema.get("properties") or {})
    assert "30 minutes" in (tools["wf_submit_task"].description or "")

    sup_schema = getattr(tools["wf_supervise_task"], "input_schema", None) or getattr(
        tools["wf_supervise_task"], "inputSchema", {}
    )
    act_enum = (sup_schema.get("properties") or {}).get("action", {}).get("enum") or []
    assert "set_stall" in act_enum

    hc = await mgr.health_check()
    assert hc["stall_seconds"] == 1800.0
    assert hc["stall_minutes"] == 30.0

    # Valid explicit stall_minutes=45
    sub = await mgr.submit_task(
        "Per-job 45", "Finish quickly", read_only=True, ssh_hosts=[], fuse_review="off", stall_minutes=45
    )
    assert sub["stall_minutes"] == 45.0
    assert not any("clamped" in w for w in (sub.get("warnings") or []))
    files = JobFiles(Path(sub["job_dir"]))
    spec = read_json(files.spec) or {}
    assert spec["stall_minutes"] == 45.0
    assert spec["runtime"]["stall_seconds"] == 2700.0

    res = await mgr.poll_task(sub["job_id"], wait_seconds=20)
    assert res["status"] == "SUCCESS"
    assert res["stall_minutes"] == 45.0
    full = read_json(files.full_result) or {}
    assert full["stall_minutes"] == 45.0
    st = read_status(files)
    assert st["stall_minutes"] == 45.0

    rows = mgr.list_jobs(limit=10)["jobs"]
    row = next(r for r in rows if r["job_id"] == sub["job_id"])
    assert row["stall_minutes"] == 45.0

    dig = mgr.digest(scope="all", mark_seen=False)
    assert "stall_minutes=45" in dig

    # Clamping checks (disable spawning to keep fast)
    monkeypatch.setattr(mgr, "_spawn_runner", lambda _d: True)
    low = await mgr.submit_task(
        "Low clamp", "Body", read_only=True, ssh_hosts=[], fuse_review="off", stall_minutes=1
    )
    assert low["stall_minutes"] == 3.0
    assert any("clamped to 3" in w for w in (low.get("warnings") or []))

    high = await mgr.submit_task(
        "High clamp", "Body", read_only=True, ssh_hosts=[], fuse_review="off", stall_minutes=999
    )
    assert high["stall_minutes"] == 720.0
    assert any("clamped to 720" in w for w in (high.get("warnings") or []))

    # Rounding within [3, 720] must NOT emit a clamp warning
    rounded = await mgr.submit_task(
        "Rounded", "Body", read_only=True, ssh_hosts=[], fuse_review="off", stall_minutes=45.126
    )
    assert rounded["stall_minutes"] == 45.13
    assert not any("clamped" in w for w in (rounded.get("warnings") or []))

    # Active snapshot and active digest line include stall_minutes
    term, snap = mgr.snapshot(low["job_id"])
    assert term is False and snap["stall_minutes"] == 3.0
    dig_active = mgr.digest(scope="all", mark_seen=False)
    assert "stall_minutes=3" in dig_active

    for bad in (True, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            await mgr.submit_task(
                "Bad", "Body", read_only=True, ssh_hosts=[], fuse_review="off", stall_minutes=bad  # type: ignore[arg-type]
            )


@pytest.mark.asyncio
async def test_set_stall_while_running_without_open_alert_and_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_AGY_MODE", "stall_always")
    cfg = _config(tmp_path, stall_seconds=60.0, unattended_seconds=0.0)
    mgr = JobManager(cfg)
    threads: list[threading.Thread] = []

    def inproc_spawn(job_dir: Path) -> bool:
        t = threading.Thread(target=runner_mod.main, args=([str(job_dir)],), daemon=True)
        t.start()
        threads.append(t)
        return True

    monkeypatch.setattr(mgr, "_spawn_runner", inproc_spawn)
    sub = await mgr.submit_task(
        "Running tweak", "Long remote wait", read_only=True, ssh_hosts=[], fuse_review="off"
    )
    jid = sub["job_id"]
    files = JobFiles(Path(sub["job_dir"]))
    try:
        await _wait_until(lambda: read_status(files).get("status") == "RUNNING")
        assert read_status(files).get("stall_alert") is None

        # set_stall without an open alert emits no warning and omits alert_id
        ok, payload = await mgr.supervise_task(
            jid, action="set_stall", minutes=120, note="remote scoring"
        )
        assert ok is True
        assert "warning" not in payload
        assert payload["decision"]["action"] == "set_stall"
        assert payload["decision"]["minutes"] == 120.0
        assert "alert_id" not in payload["decision"]

        st = await _wait_until(
            lambda: read_status(files) if read_status(files).get("stall_minutes") == 120.0 else None
        )
        first_changed = st["stall_minutes_changed_at"]
        assert isinstance(first_changed, (int, float))
        assert any(
            e["action"] == "set_stall" and e.get("minutes") == 120.0
            for e in (st.get("supervisor_log") or [])
        )
        rlog = files.runner_log.read_text(encoding="utf-8")
        assert "action=set_stall" in rlog and "->120" in rlog

        # Invalid minutes rejected
        for bad_m in (0, -5, True, float("nan"), float("inf")):
            bad_ok, bad_res = await mgr.supervise_task(
                jid, action="set_stall", minutes=bad_m  # type: ignore[arg-type]
            )
            assert bad_ok is False and "error" in bad_res

        # CLI set_stall with low clamp
        cp_low = await asyncio.to_thread(
            _run_cli,
            "supervise", jid, "--action", "set_stall", "--minutes", "1",
            "--note", "lower bound", "--state-dir", str(cfg.state_dir),
        )
        assert cp_low.returncode == 0, f"stderr={cp_low.stderr!r} stdout={cp_low.stdout!r}"
        cli_out = json.loads(cp_low.stdout)
        assert cli_out["decision"]["minutes"] == 3.0
        assert "clamped to 3" in (cli_out.get("warning") or "")

        st2 = await _wait_until(
            lambda: read_status(files) if read_status(files).get("stall_minutes") == 3.0 else None
        )
        assert st2["stall_minutes_changed_at"] >= first_changed

        # Applied only once
        set_stall_entries = [e for e in (st2.get("supervisor_log") or []) if e["action"] == "set_stall"]
        assert len(set_stall_entries) == 2

        # Snapshot / list / digest reflect updated stall_minutes
        _, snap = mgr.snapshot(jid)
        assert snap["stall_minutes"] == 3.0
        assert snap["stall_minutes_changed_at"] == st2["stall_minutes_changed_at"]
        row = next(r for r in mgr.list_jobs()["jobs"] if r["job_id"] == jid)
        assert row["stall_minutes"] == 3.0
        assert "stall_minutes=3" in mgr.digest(scope="all", mark_seen=False)

        # High clamp warning
        ok_hi, hi_out = await mgr.supervise_task(jid, action="set_stall", minutes=999)
        assert ok_hi is True and hi_out["decision"]["minutes"] == 720.0
        assert "clamped to 720" in (hi_out.get("warning") or "")
    finally:
        await mgr.cancel_task(jid, reason="test done")
        for t in threads:
            t.join(timeout=10.0)

    # Terminal job refused (API and CLI)
    ok_term, res_term = await mgr.supervise_task(jid, action="set_stall", minutes=60)
    assert ok_term is False and "terminal" in res_term["error"].lower()
    cp_term = await asyncio.to_thread(
        _run_cli, "supervise", jid, "--action", "set_stall", "--minutes", "60",
        "--state-dir", str(cfg.state_dir),
    )
    assert cp_term.returncode == 2


@pytest.mark.asyncio
async def test_set_stall_closes_open_alert_and_keeps_exceeded_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_AGY_MODE", "stall_always")
    cfg = _config(tmp_path, stall_seconds=0.6, unattended_seconds=0.0)
    mgr = JobManager(cfg)
    threads: list[threading.Thread] = []

    def inproc_spawn(job_dir: Path) -> bool:
        t = threading.Thread(target=runner_mod.main, args=([str(job_dir)],), daemon=True)
        t.start()
        threads.append(t)
        return True

    monkeypatch.setattr(mgr, "_spawn_runner", inproc_spawn)
    sub = await mgr.submit_task(
        "Close alert", "Wait silently", read_only=True, ssh_hosts=[], fuse_review="off"
    )
    jid = sub["job_id"]
    files = JobFiles(Path(sub["job_dir"]))
    try:
        await _wait_until(
            lambda: (read_status(files).get("stall_alert") or {}).get("state") == "open"
        )
        ev = mgr.open_alert_payload(jid, seen_alert=0)
        assert ev is not None
        assert ev["alert"]["id"] == 1
        assert ev["alert"]["stall_minutes"] == pytest.approx(0.01, abs=0.002)
        assert any("--action set_stall" in c for c in ev["decide_with"])

        # Setting a threshold that is ALREADY exceeded (0.002 min = 0.12s < 0.6s idle) keeps alert #1 OPEN
        append_supervisor_decision(files, action="set_stall", by="coordinator", minutes=0.002, note="too tight")
        st_tight = await _wait_until(
            lambda: read_status(files)
            if any(e.get("note") == "too tight" for e in (read_status(files).get("supervisor_log") or []))
            else None
        )
        assert st_tight["stall_alert"]["id"] == 1
        assert st_tight["stall_alert"]["state"] == "open"
        assert st_tight["stall_minutes_changed_at"] is not None

        # Raising threshold past current idle closes (acknowledges) alert #1
        ok, _ = await mgr.supervise_task(jid, action="set_stall", minutes=5, note="give 5m")
        assert ok is True
        st_closed = await _wait_until(
            lambda: read_status(files)
            if (read_status(files).get("stall_alert") or {}).get("state") == "acked"
            else None
        )
        assert st_closed["stall_alert"]["id"] == 1
        assert st_closed["stall_minutes"] == 5.0
        assert st_closed["stall_minutes_changed_at"] is not None
        assert mgr.open_alert_payload(jid, seen_alert=0) is None
        rlog = files.runner_log.read_text(encoding="utf-8")
        assert "acknowledged open alert #1" in rlog

        # Remains quiet without re-alerting
        await asyncio.sleep(0.8)
        st_quiet = read_status(files)
        assert st_quiet["status"] == "RUNNING"
        assert st_quiet["stall_alert"]["id"] == 1
        assert st_quiet["stall_alert"]["state"] == "acked"

        # Lowering threshold below current idle while acked by set_stall raises alert #2
        append_supervisor_decision(files, action="set_stall", by="coordinator", minutes=0.005, note="re-tighten")
        st_re = await _wait_until(
            lambda: read_status(files)
            if (read_status(files).get("stall_alert") or {}).get("id") == 2
            and (read_status(files).get("stall_alert") or {}).get("state") == "open"
            else None
        )
        assert st_re["stall_alert"]["id"] == 2
    finally:
        await mgr.cancel_task(jid, reason="test done")
        for t in threads:
            t.join(timeout=10.0)


@pytest.mark.asyncio
async def test_set_stall_after_wait_honors_raised_threshold(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_AGY_MODE", "stall_always")
    cfg = _config(tmp_path, stall_seconds=0.5, unattended_seconds=0.0)
    mgr = JobManager(cfg)
    threads: list[threading.Thread] = []

    def inproc_spawn(job_dir: Path) -> bool:
        t = threading.Thread(target=runner_mod.main, args=([str(job_dir)],), daemon=True)
        t.start()
        threads.append(t)
        return True

    monkeypatch.setattr(mgr, "_spawn_runner", inproc_spawn)
    sub = await mgr.submit_task(
        "Wait then set_stall", "Wait silently", read_only=True, ssh_hosts=[], fuse_review="off"
    )
    jid = sub["job_id"]
    files = JobFiles(Path(sub["job_dir"]))
    try:
        await _wait_until(
            lambda: (read_status(files).get("stall_alert") or {}).get("state") == "open"
        )
        ok_w, _ = await mgr.supervise_task(jid, action="wait", minutes=0.02, note="short wait")
        assert ok_w is True
        await _wait_until(
            lambda: (read_status(files).get("stall_alert") or {}).get("state") == "acked"
        )
        ok_s, _ = await mgr.supervise_task(jid, action="set_stall", minutes=5, note="extend threshold")
        assert ok_s is True
        await _wait_until(lambda: read_status(files).get("stall_minutes") == 5.0)
        # Sleep past the original 0.02 min (1.2s) wait window; alert #2 must NOT open
        await asyncio.sleep(1.5)
        st = read_status(files)
        assert st["status"] == "RUNNING"
        assert st["stall_alert"]["id"] == 1
        assert st["stall_alert"]["state"] == "acked"
    finally:
        await mgr.cancel_task(jid, reason="test done")
        for t in threads:
            t.join(timeout=10.0)


@pytest.mark.asyncio
async def test_set_stall_while_queued_applies_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_AGY_MODE", "stall_always")
    cfg = _config(tmp_path, max_concurrent_jobs=1, stall_seconds=60.0, unattended_seconds=0.0)
    mgr = JobManager(cfg)
    threads: list[threading.Thread] = []

    def inproc_spawn(job_dir: Path) -> bool:
        t = threading.Thread(target=runner_mod.main, args=([str(job_dir)],), daemon=True)
        t.start()
        threads.append(t)
        return True

    monkeypatch.setattr(mgr, "_spawn_runner", inproc_spawn)
    s1 = await mgr.submit_task("Holder", "Hold slot", read_only=True, ssh_hosts=[], fuse_review="off")
    j1, f1 = s1["job_id"], JobFiles(Path(s1["job_dir"]))
    j2 = None
    try:
        await _wait_until(lambda: read_status(f1).get("status") == "RUNNING")
        s2 = await mgr.submit_task("Queued job", "Wait for slot", read_only=True, ssh_hosts=[], fuse_review="off")
        j2, f2 = s2["job_id"], JobFiles(Path(s2["job_dir"]))
        assert read_status(f2).get("status") == "QUEUED"

        ok, out = await mgr.supervise_task(j2, action="set_stall", minutes=90, note="queued bump")
        assert ok is True and "warning" not in out

        await mgr.cancel_task(j1, reason="release slot")
        st2 = await _wait_until(
            lambda: read_status(f2)
            if read_status(f2).get("status") == "RUNNING" and read_status(f2).get("stall_minutes") == 90.0
            else None
        )
        assert isinstance(st2["stall_minutes_changed_at"], (int, float))
        entries = [e for e in (st2.get("supervisor_log") or []) if e["action"] == "set_stall"]
        assert len(entries) == 1 and entries[0].get("minutes") == 90.0
        assert "->90" in f2.runner_log.read_text(encoding="utf-8")
    finally:
        await mgr.cancel_task(j1, reason="cleanup")
        if j2 is not None:
            await mgr.cancel_task(j2, reason="cleanup")
        for t in threads:
            t.join(timeout=10.0)


@pytest.mark.asyncio
async def test_backstop_respects_twice_stall_floor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_AGY_MODE", "stall_always")

    def idle_sampler(_job: object) -> list[dict]:
        return [{"pid": 777771, "name": "child.exe", "created": 100, "cpu_seconds": 2.0, "io_bytes": 0}]

    monkeypatch.setattr(runner_mod, "_sample_job_processes", idle_sampler)
    # Raw unattended_seconds=0.3 is shorter than 2 * stall_seconds=1.6 -> effective backstop is 1.6s.
    cfg = _config(tmp_path, stall_seconds=0.8, unattended_seconds=0.3)
    mgr = JobManager(cfg)
    threads: list[threading.Thread] = []

    def inproc_spawn(job_dir: Path) -> bool:
        t = threading.Thread(target=runner_mod.main, args=([str(job_dir)],), daemon=True)
        t.start()
        threads.append(t)
        return True

    monkeypatch.setattr(mgr, "_spawn_runner", inproc_spawn)
    sub = await mgr.submit_task("Backstop floor", "Hang silently", read_only=True, ssh_hosts=[], fuse_review="off")
    jid = sub["job_id"]
    files = JobFiles(Path(sub["job_dir"]))
    try:
        await _wait_until(
            lambda: (read_status(files).get("stall_alert") or {}).get("state") == "open"
        )
        # At +0.9s after open: well past raw 0.3s, still well below 2 * 0.8s = 1.6s.
        await asyncio.sleep(0.9)
        st_early = read_status(files)
        assert st_early.get("resumes", 0) == 0
        assert not any(e.get("by") == "backstop" for e in (st_early.get("supervisor_log") or []))

        # Once >= 1.6s elapses, backstop nudges as expected.
        st_later = await _wait_until(
            lambda: read_status(files) if read_status(files).get("resumes", 0) >= 1 else None,
            timeout=10.0,
        )
        assert any(e.get("by") == "backstop" and e.get("action") == "nudge" for e in st_later["supervisor_log"])
    finally:
        await mgr.cancel_task(jid, reason="test done")
        for t in threads:
            t.join(timeout=10.0)


@pytest.mark.asyncio
async def test_legacy_spec_without_stall_minutes_runs_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_AGY_MODE", "ok")
    cfg = _config(tmp_path)
    mgr = JobManager(cfg)

    for label, include_rt_stall, expected_min in (
        ("with_rt", True, 2.0),
        ("no_rt", False, 30.0),
    ):
        jid = f"wf_20260101_00000{1 if include_rt_stall else 2}_aa0001"
        jdir = Path(cfg.default_workspace) / ".workfusion" / "jobs" / jid
        files = JobFiles(jdir)
        files.dir.mkdir(parents=True)
        (files.dir / "artifacts").mkdir(parents=True)
        files.prompt.write_text("Legacy prompt", encoding="utf-8")
        rt = mgr._runtime()
        if include_rt_stall:
            rt["stall_seconds"] = 120.0
        else:
            rt.pop("stall_seconds", None)
        legacy_spec = {
            "job_id": jid,
            "task_title": f"Legacy {label}",
            "model": "gemini-4-neon-high",
            "workspace_dir": str(cfg.default_workspace),
            "session_key": None,
            "read_only": True,
            "ssh_hosts": [],
            "fuse_review": "off",
            "fuse_review_focus": None,
            "created_at": time.time(),
            "runtime": rt,
        }
        assert "stall_minutes" not in legacy_spec
        atomic_write_json(files.spec, legacy_spec)
        atomic_write_json(files.status, {
            "job_id": jid,
            "status": "QUEUED",
            "title": legacy_spec["task_title"],
            "model": "gemini-4-neon-high",
            "created_at": legacy_spec["created_at"],
            "job_dir": str(files.dir),
        })
        mgr.store.register(jid, files.dir, legacy_spec["task_title"])

        await asyncio.to_thread(runner_mod.main, [str(files.dir)])
        st = read_status(files)
        assert st["status"] == "SUCCESS"
        assert st["stall_minutes"] == expected_min

    # Digest on legacy finished record without stall_minutes omits stall_minutes=
    legacy_item = build_finished_item(
        "wf_20260101_000003_bb0002",
        {"status": "SUCCESS", "title": "Old job", "created_at": 100.0, "finished_at": 160.0},
        None,
        str(tmp_path / "full_result.json"),
    )
    assert legacy_item["stall_minutes"] is None
    assert "stall_minutes=" not in format_finished_block(legacy_item)
