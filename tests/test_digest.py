"""Tests for Feature 4: wf_digest MCP tool, ztc-wf digest CLI, seen-marking, and fair truncation."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from ztc_workfusion.digest import ALL_SCOPE_KEY, read_digest_seen
from ztc_workfusion.fsutil import FileLock
from ztc_workfusion.job_manager import JobManager
from ztc_workfusion.jobstore import JobFiles, write_resolution
from ztc_workfusion.server import create_server

from test_workfusion import REPO_ROOT, _config


def _seed_finished(
    mgr: JobManager,
    ws: Path,
    jid: str,
    *,
    title: str,
    status: str = "SUCCESS",
    outcome: str = "success",
    summary: str = "Done cleanly.",
    error: str | None = None,
    numbers: list[dict] | None = None,
    verification: dict | None = None,
    session_id: str | None = None,
    finished_at: float = 1700000100.0,
    duration_s: float = 180.0,
    resolved: bool = False,
) -> Path:
    jdir = ws / ".workfusion" / "jobs" / jid
    jdir.mkdir(parents=True, exist_ok=True)
    cs = {"session_id": session_id, "title": f"chat-{session_id}"} if session_id else None
    st = {
        "job_id": jid,
        "status": status,
        "title": title,
        "created_at": finished_at - duration_s,
        "started_at": finished_at - duration_s,
        "finished_at": finished_at,
        "tool_calls": 12,
        "claude_session": cs,
    }
    if error:
        st["error"] = error
    (jdir / "status.json").write_text(json.dumps(st), encoding="utf-8")
    full: dict = {"job_id": jid, "status": status, "title": title}
    if status == "SUCCESS":
        full["report"] = {
            "outcome": outcome,
            "summary": summary,
            "numbers": numbers or [],
        }
    else:
        full["error"] = error or "boom"
    if verification is not None:
        full["verification"] = verification
    (jdir / "full_result.json").write_text(json.dumps(full), encoding="utf-8")
    if resolved:
        write_resolution(JobFiles(jdir), by="coordinator", note="handled")
    mgr.store.register(jid, jdir, title, claude_session=cs)
    return jdir


def _seed_active(
    mgr: JobManager,
    ws: Path,
    jid: str,
    *,
    title: str,
    status: str = "RUNNING",
    session_id: str | None = None,
    tool_calls: int = 7,
    active_tool: str | None = "run_command: ssh gpu-box 'tail -f train.log'",
    waiting_for: str | None = None,
    open_stall_id: int | None = None,
) -> FileLock:
    jdir = ws / ".workfusion" / "jobs" / jid
    jdir.mkdir(parents=True, exist_ok=True)
    lock = FileLock(jdir / "runner.lock")
    assert lock.try_acquire()
    cs = {"session_id": session_id, "title": f"chat-{session_id}"} if session_id else None
    now = time.time()
    st: dict = {
        "job_id": jid,
        "status": status,
        "title": title,
        "created_at": now - 240,
        "started_at": now - 240 if status == "RUNNING" else None,
        "runner_started_at": now - 239,
        "tool_calls": tool_calls,
        "active_tool": active_tool,
        "waiting_for": waiting_for,
        "claude_session": cs,
    }
    if open_stall_id is not None:
        st["stall_alert"] = {
            "id": open_stall_id,
            "state": "open",
            "diagnostics": {"remote": {"host": "gpu-box", "remote_command": "python eval.py"}},
        }
    (jdir / "status.json").write_text(json.dumps(st), encoding="utf-8")
    mgr.store.register(jid, jdir, title, claude_session=cs)
    return lock


def test_digest_session_scoping_and_seen_marking(tmp_path: Path) -> None:
    cfg = _config(tmp_path)
    ws = Path(cfg.default_workspace)  # type: ignore[arg-type]
    mgr = JobManager(cfg)

    _seed_finished(
        mgr, ws, "wf_20261206_010000_aaa111",
        title="Older job A", session_id="sess-alpha", finished_at=1000.0,
        summary="A" * 260,
        numbers=[
            {"name": "ap50", "value": "0.8734", "source": "gpu-box:/x/r.json"},
            {"name": "bad_m", "value": "0.9999", "source": "gpu-box:/x/r.json"},
            {"name": "src_m", "value": "0.5123", "source": "gpu-box:/x/other.json"},
            {"name": "tiny", "value": "1", "source": "cmd"},
        ],
        verification={
            "ok": False,
            "flags": ["1 number(s) not found verbatim: bad_m=0.9999", "1 number source(s) never touched: src_m"],
            "flag_details": [
                {"code": "number_not_found", "severity": "blocking", "text": "1 number(s) not found verbatim: bad_m=0.9999"},
                {"code": "number_source_untouched", "severity": "info", "text": "1 number source(s) never touched: src_m"},
            ],
            "flags_blocking": 1,
            "flags_info": 1,
            "checked": {
                "numbers": "2/3 values found in tool outputs (4 reported)",
                "numbers_unverified": ["bad_m"],
                "sources_untouched": ["src_m"],
            },
        },
    )
    _seed_finished(
        mgr, ws, "wf_20261206_020000_bbb222",
        title="Newer job A", session_id="sess-alpha", finished_at=2000.0,
        status="FAILED", error="runner crashed on missing file", resolved=True,
    )
    _seed_finished(
        mgr, ws, "wf_20261206_030000_ccc333",
        title="Other session job", session_id="sess-beta", finished_at=3000.0,
        summary="Belongs to beta",
        verification={"ok": True, "flags": [], "flag_details": [], "flags_blocking": 0, "flags_info": 0, "checked": {}},
    )
    lk_run = _seed_active(
        mgr, ws, "wf_20261206_040000_ddd444",
        title="Active A", session_id="sess-alpha", open_stall_id=2,
    )
    lk_q = _seed_active(
        mgr, ws, "wf_20261206_040100_eee555",
        title="Queued B", status="QUEUED", session_id="sess-beta",
        active_tool=None, waiting_for="a free slot",
    )
    try:
        # mark_seen=False does not write digest_seen.json
        preview = mgr.digest(scope="this_session", mark_seen=False, session_id="sess-alpha")
        assert not cfg.digest_seen_file.exists()
        assert "[bbb222]" in preview and "[aaa111]" in preview
        assert preview.index("[bbb222]") < preview.index("[aaa111]")  # newest first
        assert "ccc333" not in preview and "eee555" not in preview
        assert "[resolved]" in preview and "runner crashed" in preview
        assert "bad_m=0.9999 [UNVERIFIED]" in preview
        assert "ap50=0.8734 [ok]" in preview
        assert "src_m=0.5123 [src-untouched]" in preview
        assert "tiny=1 [n/a]" in preview
        assert preview.index("bad_m=0.9999") < preview.index("ap50=0.8734")  # unverified first
        assert "1 blocking, 1 info | BLOCKING:" in preview
        assert "full_result.json" in preview
        assert "A" * 210 not in preview  # summary clipped to ~200 chars
        assert "wf_20261206_040000_ddd444" in preview and "stall=yes (#2)" in preview and "tools=7" in preview

        # mark_seen=True records only sess-alpha finished jobs (never active job)
        first = mgr.digest(scope="this_session", mark_seen=True, session_id="sess-alpha")
        assert "[bbb222]" in first and "[aaa111]" in first
        seen = read_digest_seen(cfg.digest_seen_file)
        assert sorted(seen["sess-alpha"]) == ["wf_20261206_010000_aaa111", "wf_20261206_020000_bbb222"]
        assert ALL_SCOPE_KEY not in seen

        # Second call for sess-alpha shows 0 unseen finished, still shows active job
        second = mgr.digest(scope="this_session", mark_seen=True, session_id="sess-alpha")
        assert "unseen_finished=0" in second
        assert "[aaa111]" not in second and "wf_20261206_040000_ddd444" in second

        # include_running=False omits active
        empty = mgr.digest(scope="this_session", include_running=False, session_id="sess-alpha")
        assert "no unseen finished jobs" in empty and "ddd444" not in empty

        # scope="all" uses its own `_all` bucket and sees all 3 finished + both active
        all_txt = mgr.digest(scope="all", mark_seen=True)
        assert "[ccc333]" in all_txt and "[bbb222]" in all_txt and "[aaa111]" in all_txt
        assert "ddd444" in all_txt and "eee555" in all_txt and "stall=no" in all_txt
        assert len(read_digest_seen(cfg.digest_seen_file)[ALL_SCOPE_KEY]) == 3

        # No Claude session detected falls back to `_all` with clear note
        fb = mgr.digest(scope="this_session", mark_seen=False)
        assert "no Claude session detected" in fb and "unseen_finished=0" in fb
    finally:
        lk_run.release()
        lk_q.release()


def test_digest_fair_truncation_pagination_and_utf8(tmp_path: Path) -> None:
    cfg = _config(tmp_path)
    ws = Path(cfg.default_workspace)  # type: ignore[arg-type]
    mgr = JobManager(cfg)

    for i in range(10):
        _seed_finished(
            mgr, ws, f"wf_20261206_0100{i:02d}_f000{i:02d}",
            title=f"实验任务 {i} 评估管线",
            summary="中文摘要结果稳定正常。" * 18,
            finished_at=1000.0 + i * 10,
            verification={"ok": True, "flags": [], "flag_details": [], "flags_blocking": 0, "flags_info": 0, "checked": {}},
        )
    locks = [
        _seed_active(mgr, ws, f"wf_20261206_0200{i:02d}_a000{i:02d}", title=f"运行中任务 {i}")
        for i in range(6)
    ]
    try:
        limit = 1400
        page1 = mgr.digest(scope="all", include_running=True, mark_seen=True, max_bytes=limit)
        assert len(page1.encode("utf-8")) <= limit
        # Fair split: BOTH finished and active sections appear despite 10 finished + 6 active
        assert "FINISHED (10):" in page1 and "ACTIVE (6):" in page1
        assert "… cut:" in page1 and "not marked seen" in page1

        seen_after_1 = set(read_digest_seen(cfg.digest_seen_file).get(ALL_SCOPE_KEY, []))
        assert 1 <= len(seen_after_1) < 10

        # Calling digest repeatedly drains all remaining unseen finished jobs without losing any!
        for _ in range(12):
            nxt = mgr.digest(scope="all", include_running=False, mark_seen=True, max_bytes=limit)
            assert len(nxt.encode("utf-8")) <= limit
            if "unseen_finished=0" in nxt:
                break
        seen_final = set(read_digest_seen(cfg.digest_seen_file).get(ALL_SCOPE_KEY, []))
        assert len(seen_final) == 10
    finally:
        for lk in locks:
            lk.release()


def test_digest_legacy_verification_without_flag_details(tmp_path: Path) -> None:
    cfg = _config(tmp_path)
    ws = Path(cfg.default_workspace)  # type: ignore[arg-type]
    mgr = JobManager(cfg)
    _seed_finished(
        mgr, ws, "wf_20261205_120000_1e9ac1",
        title="Legacy job",
        numbers=[
            {"name": "n1", "value": "11.1", "source": "a.json"},
            {"name": "n6", "value": "66.6", "source": "a.json"},
        ],
        verification={
            "ok": False,
            "flags": [
                "6 number(s) not found verbatim in this job's tool outputs: n1=11.1, n2=22.2, n3=33.3, n4=44.4, n5=55.5 …",
                "1 number source(s) never touched by a tool call in this job: other",
            ],
            "checked": {"numbers": "0/6 values found in tool outputs (6 reported)"},
        },
    )
    txt = mgr.digest(scope="all", mark_seen=False)
    assert "n1=11.1 [UNVERIFIED]" in txt
    assert "n6=66.6 [check-audit]" in txt
    assert "1 blocking, 1 info | BLOCKING:" in txt


@pytest.mark.asyncio
async def test_digest_cli_and_mcp_tool(tmp_path: Path) -> None:
    cfg = _config(tmp_path)
    ws = Path(cfg.default_workspace)  # type: ignore[arg-type]
    mcp, mgr = create_server(cfg)

    tools = await mcp.list_tools()
    d_tool = next(t for t in tools if t.name == "wf_digest")
    props = d_tool.input_schema.get("properties", {})
    assert {"scope", "include_running", "mark_seen", "max_bytes"} <= set(props)

    _seed_finished(mgr, ws, "wf_20261206_050000_c11001", title="CLI digest test", summary="All good.")
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT / "src"), "ZTC_WF_LOCAL_ENV": "off"}
    r1 = subprocess.run(
        [sys.executable, "-m", "ztc_workfusion.cli", "digest", "--all", "--no-mark",
         "--state-dir", str(cfg.state_dir)],
        capture_output=True, text=True, env=env, cwd=str(REPO_ROOT),
    )
    assert r1.returncode == 0 and "[c11001]" in r1.stdout
    assert not cfg.digest_seen_file.exists()

    r2 = subprocess.run(
        [sys.executable, "-m", "ztc_workfusion.cli", "digest", "--all",
         "--state-dir", str(cfg.state_dir)],
        capture_output=True, text=True, env=env, cwd=str(REPO_ROOT),
    )
    assert r2.returncode == 0 and "[c11001]" in r2.stdout
    assert cfg.digest_seen_file.exists()

    r3 = subprocess.run(
        [sys.executable, "-m", "ztc_workfusion.cli", "digest", "--all",
         "--state-dir", str(cfg.state_dir)],
        capture_output=True, text=True, env=env, cwd=str(REPO_ROOT),
    )
    assert r3.returncode == 0 and "unseen_finished=0" in r3.stdout


def test_digest_watermark_long_legacy_flag_and_malformed_job(tmp_path: Path) -> None:
    from ztc_workfusion.digest import is_job_seen, mark_digest_seen, read_digest_watermarks

    # #10 Watermark keeps trimmed old jobs permanently seen
    sf = tmp_path / "digest_seen.json"
    lf = tmp_path / "digest_seen.lock"
    ids = [f"wf_20261206_0000{i:02d}_00000{i}" for i in range(6)]
    mark_digest_seen(sf, lf, ALL_SCOPE_KEY, ids, max_per_key=3)
    seen = set(read_digest_seen(sf)[ALL_SCOPE_KEY])
    wm = read_digest_watermarks(sf)[ALL_SCOPE_KEY]
    assert len(seen) == 3 and wm == ids[2]
    assert all(is_job_seen(j, seen, wm) for j in ids)
    assert not is_job_seen("wf_20261206_999999_ffffff", seen, wm)

    # #24 Legacy flag cut at 220-char cap without trailing `…` treated as truncated
    # #25 Malformed non-numeric started_at/finished_at does not crash digest()
    cfg = _config(tmp_path)
    ws = Path(cfg.default_workspace)  # type: ignore[arg-type]
    mgr = JobManager(cfg)
    long_flag = "2 number(s) not found verbatim in this job's tool outputs: " + ("x" * 170)
    assert len(long_flag) >= 215
    _seed_finished(
        mgr, ws, "wf_20261206_060000_100001", title="Long legacy",
        numbers=[{"name": "later_metric", "value": "12.34", "source": "a.json"}],
        verification={"ok": False, "flags": [long_flag[:220]]},
    )
    bad_dir = ws / ".workfusion" / "jobs" / "wf_20261206_060100_bad001"
    bad_dir.mkdir(parents=True)
    (bad_dir / "status.json").write_text(json.dumps({
        "job_id": "wf_20261206_060100_bad001", "status": "SUCCESS", "title": "Corrupt ts",
        "started_at": "not-a-number", "finished_at": "bad",
    }), encoding="utf-8")
    (bad_dir / "full_result.json").write_text("{}", encoding="utf-8")
    mgr.store.register("wf_20261206_060100_bad001", bad_dir, "Corrupt ts")
    out = mgr.digest(scope="all", mark_seen=False)
    assert "later_metric=12.34 [check-audit]" in out
    assert "[bad001]" in out and "?m" in out

