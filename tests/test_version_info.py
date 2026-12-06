"""Tests for per-server heartbeat files, job version fields, wf_health_check, and ztc-wf servers."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

import pytest

import ztc_workfusion
from ztc_workfusion.digest import (
    build_active_item,
    build_finished_item,
    build_parked_item,
    format_active_line,
    format_finished_block,
    format_parked_line,
    render_digest,
)
from ztc_workfusion.fsutil import FileLock, read_json
from ztc_workfusion.gpu_status import utc_iso_now
from ztc_workfusion.job_manager import JobManager
from ztc_workfusion.jobstore import JobFiles, read_status
from ztc_workfusion.process_utils import pid_alive
from ztc_workfusion.server import create_server
from ztc_workfusion.server_registry import (
    OUTDATED_SERVER_HINT,
    SERVER_PRUNE_AGE_S,
    SERVER_STALE_SECONDS,
    ServerHeartbeat,
    format_servers_table,
    is_version_older,
    list_servers,
    prune_stale_server_files,
    read_on_disk_version,
    server_heartbeat_loop,
)

from test_workfusion import REPO_ROOT, _config

EXPECTED_HEARTBEAT_KEYS = {
    "pid",
    "parent_pid",
    "version",
    "started_at",
    "heartbeat_at",
    "claude_session_id",
    "claude_session_title",
    "python_exe",
    "max_concurrent_jobs",
    "reserved_slots",
    "stall_minutes_default",
}


class _FakeClock:
    def __init__(self, start: float = 1_765_000_000.0) -> None:
        self.now = float(start)

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> float:
        self.now += float(seconds)
        return self.now


def test_heartbeat_write_refresh_session_changes_and_remove(tmp_path: Path) -> None:
    clock = _FakeClock(1_765_000_000.0)
    servers_dir = tmp_path / "state" / "servers"
    states: list[tuple[Optional[str], Optional[str]] | Exception] = [
        (None, None),
        ("sess-1", None),
        ("sess-1", "First Title"),
        ("sess-1", "Renamed Title"),
        ("sess-1", None),  # transient read miss on same session preserves existing title
        RuntimeError("transient detection error"),
        ("sess-2", None),  # /clear switches session id -> drops old session's title
        ("sess-2", "Second Chat"),
        (None, None),  # session disappeared -> clears both
    ]
    idx = {"i": 0}

    def detect() -> tuple[Optional[str], Optional[str]]:
        item = states[idx["i"]]
        idx["i"] += 1
        if isinstance(item, Exception):
            raise item
        return item

    hb = ServerHeartbeat(
        servers_dir,
        version="1.0.2",
        python_exe="C:/fake/.venv/Scripts/python.exe",
        max_concurrent_jobs=4,
        reserved_slots=1,
        stall_minutes_default=30.0,
        pid=4242,
        parent_pid=1001,
        now_fn=clock,
        detect_session_fn=detect,
        pid_alive_fn=lambda _p: True,
    )

    p0 = hb.start()
    assert p0 is not None
    assert hb.path == servers_dir / "4242.json"
    assert hb.path.is_file()
    disk0 = json.loads(hb.path.read_text(encoding="utf-8"))
    assert set(disk0.keys()) == EXPECTED_HEARTBEAT_KEYS
    assert disk0 == {
        "pid": 4242,
        "parent_pid": 1001,
        "version": "1.0.2",
        "started_at": utc_iso_now(1_765_000_000.0),
        "heartbeat_at": utc_iso_now(1_765_000_000.0),
        "claude_session_id": None,
        "claude_session_title": None,
        "python_exe": "C:/fake/.venv/Scripts/python.exe",
        "max_concurrent_jobs": 4,
        "reserved_slots": 1,
        "stall_minutes_default": 30.0,
    }
    assert disk0["started_at"].endswith("Z") and "T" in disk0["started_at"]

    expected_transitions = [
        ("sess-1", None),
        ("sess-1", "First Title"),
        ("sess-1", "Renamed Title"),
        ("sess-1", "Renamed Title"),
        ("sess-1", "Renamed Title"),
        ("sess-2", None),
        ("sess-2", "Second Chat"),
        (None, None),
    ]
    for exp_sid, exp_title in expected_transitions:
        clock.advance(30.0)
        res = hb.refresh()
        assert res is not None
        disk = json.loads(hb.path.read_text(encoding="utf-8"))
        assert disk["started_at"] == disk0["started_at"]
        assert disk["heartbeat_at"] == utc_iso_now(clock.now)
        assert disk["claude_session_id"] == exp_sid
        assert disk["claude_session_title"] == exp_title

    # Clean removal deletes file and blocks any late in-flight refresh from recreating it.
    assert hb.remove() is True
    assert not hb.path.exists()
    clock.advance(30.0)
    assert hb.refresh() is None
    assert not hb.path.exists()


def test_heartbeat_remove_does_not_clobber_newer_instance_and_failures_are_nonfatal(tmp_path: Path) -> None:
    clock = _FakeClock(1_765_000_000.0)
    servers_dir = tmp_path / "servers"
    hb_old = ServerHeartbeat(
        servers_dir, version="1.0.1", pid=5000, parent_pid=10,
        now_fn=clock, detect_session_fn=lambda: (None, None), pid_alive_fn=lambda _p: True,
    )
    hb_old.start()
    clock.advance(5.0)
    hb_new = ServerHeartbeat(
        servers_dir, version="1.0.2", pid=5000, parent_pid=10,
        now_fn=clock, detect_session_fn=lambda: (None, None), pid_alive_fn=lambda _p: True,
    )
    hb_new.start()

    # Old instance sees a different started_at and leaves the newer file alone.
    assert hb_old.remove() is False
    assert hb_new.path.is_file()
    assert json.loads(hb_new.path.read_text(encoding="utf-8"))["version"] == "1.0.2"
    assert hb_new.remove() is True
    assert not hb_new.path.exists()

    # Blocking regular file where servers_dir should be -> never raises.
    blocker = tmp_path / "not_a_dir"
    blocker.write_text("x", encoding="utf-8")
    hb_fail = ServerHeartbeat(
        blocker / "servers", version="1.0.2", pid=5001, parent_pid=10,
        now_fn=clock, detect_session_fn=lambda: (None, None), pid_alive_fn=lambda _p: True,
    )
    assert hb_fail.start() is None
    assert hb_fail.refresh() is None
    assert hb_fail.remove() is True


def test_pruning_keeps_live_and_recent_removes_dead_stale(tmp_path: Path) -> None:
    clock = _FakeClock(1_765_010_000.0)
    sdir = tmp_path / "servers"
    sdir.mkdir()

    def _write(name: str, payload: object) -> Path:
        p = sdir / name
        p.write_text(json.dumps(payload), encoding="utf-8")
        return p

    dead_stale = _write("101.json", {"pid": 101, "heartbeat_at": utc_iso_now(clock.now - 601.0)})
    dead_exact = _write("102.json", {"pid": 102, "heartbeat_at": utc_iso_now(clock.now - SERVER_PRUNE_AGE_S)})
    dead_recent = _write("103.json", {"pid": 103, "heartbeat_at": utc_iso_now(clock.now - 120.0)})
    live_stale = _write("104.json", {"pid": 104, "heartbeat_at": utc_iso_now(clock.now - 3600.0)})
    live_fresh = _write("105.json", {"pid": 105, "heartbeat_at": utc_iso_now(clock.now - 10.0)})
    excluded_dead = _write("106.json", {"pid": 106, "heartbeat_at": utc_iso_now(clock.now - 1200.0)})
    err_pid = _write("107.json", {"pid": 107, "heartbeat_at": utc_iso_now(clock.now - 1200.0)})
    no_hb = _write("108.json", {"pid": 108, "version": "1.0.1"})
    corrupt = sdir / "109.json"
    corrupt.write_text("{not-json", encoding="utf-8")
    tmp_file = sdir / "101.json.999.1.tmp"
    tmp_file.write_text("{}", encoding="utf-8")
    note_file = sdir / "README.json"
    note_file.write_text("{}", encoding="utf-8")

    live_set = {104, 105}

    def fake_alive(p: Optional[int]) -> bool:
        if p == 107:
            raise OSError("simulated probe error")
        return p in live_set

    pruned = prune_stale_server_files(
        sdir,
        max_age_seconds=SERVER_PRUNE_AGE_S,
        now_fn=clock,
        pid_alive_fn=fake_alive,
        exclude_pids=(106,),
    )
    assert pruned == [101]
    assert not dead_stale.exists()
    for kept in (dead_exact, dead_recent, live_stale, live_fresh, excluded_dead, err_pid, no_hb, corrupt, tmp_file, note_file):
        assert kept.exists(), f"expected {kept.name} to be kept"

    # Also verify pid_alive safely rejects invalid inputs and detects current process.
    assert pid_alive(os.getpid()) is True
    for bad in (None, False, True, 0, -5, 0x1_0000_0000):
        assert pid_alive(bad) is False  # type: ignore[arg-type]


def test_two_servers_coexisting_and_stale_detection(tmp_path: Path) -> None:
    clock = _FakeClock(1_765_020_000.0)
    state_dir = tmp_path / "state"
    sdir = state_dir / "servers"
    init_file = tmp_path / "src" / "ztc_workfusion" / "__init__.py"
    init_file.parent.mkdir(parents=True)
    init_file.write_text('__version__ = "1.0.2"\n', encoding="utf-8")

    # Pre-seed a dead stale server to verify ServerHeartbeat.start() prunes it.
    sdir.mkdir(parents=True)
    (sdir / "9001.json").write_text(
        json.dumps({"pid": 9001, "version": "1.0.0", "heartbeat_at": utc_iso_now(clock.now - 900.0)}),
        encoding="utf-8",
    )

    live_pids = {2001, 2002}
    hb1 = ServerHeartbeat(
        sdir, version="1.0.1", pid=2001, parent_pid=100,
        now_fn=clock, detect_session_fn=lambda: ("s-old", "Old Conversation"),
        pid_alive_fn=lambda p: p in live_pids,
    )
    hb1.start()
    assert not (sdir / "9001.json").exists()

    clock.advance(200.0)  # hb1 is now stale (> 120 s)
    hb2 = ServerHeartbeat(
        sdir, version="1.0.2", pid=2002, parent_pid=200,
        now_fn=clock, detect_session_fn=lambda: ("s-new", "Current Chat"),
        pid_alive_fn=lambda p: p in live_pids,
    )
    hb2.start()

    assert hb1.path.is_file() and hb2.path.is_file()
    info = list_servers(sdir, state_dir=state_dir, now_fn=clock, pid_alive_fn=lambda p: p in live_pids)
    assert info["on_disk_version"] == "1.0.2"
    assert info["live_count"] == 2
    assert info["outdated_count"] == 1
    assert info["dead_files"] == 0
    by_pid = {r["pid"]: r for r in info["servers"]}
    assert by_pid[2001]["stale"] is True
    assert by_pid[2001]["outdated"] is True
    assert by_pid[2001]["hint"] == OUTDATED_SERVER_HINT
    assert by_pid[2001]["claude_session_title"] == "Old Conversation"
    assert by_pid[2002]["stale"] is False
    assert by_pid[2002]["outdated"] is False
    assert by_pid[2002]["hint"] is None

    # Removing hb1 leaves hb2 untouched.
    hb1.remove()
    live_pids.discard(2001)
    assert not hb1.path.exists() and hb2.path.is_file()
    info2 = list_servers(sdir, state_dir=state_dir, now_fn=clock, pid_alive_fn=lambda p: p in live_pids)
    assert [r["pid"] for r in info2["servers"]] == [2002]
    assert info2["outdated_count"] == 0
    hb2.remove()
    assert not hb2.path.exists()


@pytest.mark.asyncio
async def test_mcp_lifespan_writes_refreshes_prunes_and_removes_heartbeat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _config(tmp_path)
    cfg.servers_dir.mkdir(parents=True, exist_ok=True)
    stale_dead = cfg.servers_dir / "999999991.json"
    stale_dead.write_text(
        json.dumps({"pid": 999999991, "version": "0.9.0", "heartbeat_at": utc_iso_now(time.time() - 900.0)}),
        encoding="utf-8",
    )
    monkeypatch.setattr("ztc_workfusion.server.SERVER_HEARTBEAT_INTERVAL_S", 0.08)

    mcp, mgr = create_server(cfg)
    own_file = cfg.servers_dir / f"{os.getpid()}.json"
    assert not own_file.exists()

    async with mcp._lowlevel_server.lifespan(mcp._lowlevel_server):
        assert not stale_dead.exists()
        assert own_file.is_file()
        first = json.loads(own_file.read_text(encoding="utf-8"))
        assert set(first.keys()) == EXPECTED_HEARTBEAT_KEYS
        assert first["pid"] == os.getpid()
        assert first["version"] == ztc_workfusion.__version__
        assert first["max_concurrent_jobs"] == cfg.max_concurrent_jobs
        assert first["reserved_slots"] == cfg.reserved_slots

        hc = await mgr.health_check()
        assert hc["version"] == ztc_workfusion.__version__
        assert hc["on_disk_version"] == read_on_disk_version()
        assert hc["live_servers"] == 1
        assert hc["outdated_servers"] == 0
        assert hc["servers"][0]["pid"] == os.getpid()
        assert hc["servers"][0]["stale"] is False

        # Wait briefly so background server_heartbeat_loop refreshes heartbeat_at at least once.
        await asyncio.sleep(0.22)
        second = json.loads(own_file.read_text(encoding="utf-8"))
        assert second["started_at"] == first["started_at"]
        assert second["heartbeat_at"] > first["heartbeat_at"]

    assert not own_file.exists()

    # Heartbeat failure inside lifespan must never stop the server from starting.
    monkeypatch.setattr(ServerHeartbeat, "start", lambda self: (_ for _ in ()).throw(RuntimeError("boom")))
    mcp2, _ = create_server(cfg)
    async with mcp2._lowlevel_server.lifespan(mcp2._lowlevel_server):
        assert not own_file.exists()


@pytest.mark.asyncio
async def test_server_heartbeat_loop_stops_promptly(tmp_path: Path) -> None:
    clock = _FakeClock(1_765_030_000.0)
    ticks = {"n": 0}

    def tick_clock() -> float:
        ticks["n"] += 1
        clock.advance(30.0)
        return clock.now

    hb = ServerHeartbeat(
        tmp_path / "servers", version="1.0.2", pid=3333, parent_pid=1,
        now_fn=tick_clock, detect_session_fn=lambda: ("s", "T"), pid_alive_fn=lambda _p: True,
    )
    hb.start()
    stop = asyncio.Event()
    task = asyncio.create_task(server_heartbeat_loop(hb, interval_seconds=0.05, stop_event=stop))
    await asyncio.sleep(0.16)
    stop.set()
    await task
    assert ticks["n"] >= 3  # 1 from prune + 1 from start + >=1 from refresh
    hb.remove()


def test_version_comparison_and_read_on_disk_version(tmp_path: Path) -> None:
    assert is_version_older("1.0.1", "1.0.2") is True
    assert is_version_older("1.0.2", "1.0.10") is True
    assert is_version_older("1.0", "1.0.1") is True
    assert is_version_older("1.0", "1.0.0") is False
    assert is_version_older("1.0.2", "1.0.2") is False
    assert is_version_older("1.0.3", "1.0.2") is False
    assert is_version_older("1.0.2rc1", "1.0.2") is True
    assert is_version_older("1.0.2-beta.1", "1.0.2") is True
    assert is_version_older("1.0.2.dev0", "1.0.2a1") is True
    assert is_version_older("1.0.2", "1.0.2.post1") is True
    assert is_version_older("v1.0.1", "1.0.2") is True
    assert is_version_older(None, "1.0.2") is None
    assert is_version_older("custom-dev", "1.0.2") is None

    # Reads running package __init__.py by default and matches imported __version__.
    assert read_on_disk_version() == ztc_workfusion.__version__

    # Ignores comments/docstrings, handles UTF-8 BOM and annotated assignments.
    fake_init = tmp_path / "pkg_init.py"
    fake_init.write_text(
        '\ufeff"""__version__ = "0.0.0" decoy"""\n'
        '# __version__ = "0.0.1"\n'
        '__version__: str = "2.3.4"\n',
        encoding="utf-8",
    )
    assert read_on_disk_version(init_path=fake_init) == "2.3.4"
    assert read_on_disk_version(init_path=tmp_path / "missing.py") is None

    # Resolves sibling src/ztc_workfusion/__init__.py for a repo-hosted state_dir.
    install_root = tmp_path / "install"
    inst_init = install_root / "src" / "ztc_workfusion" / "__init__.py"
    inst_init.parent.mkdir(parents=True)
    inst_init.write_text('__version__ = "9.8.7"\n', encoding="utf-8")
    assert read_on_disk_version(state_dir=install_root / "state") == "9.8.7"
    # Standalone state_dir without sibling src falls back to running code's __init__.py.
    assert read_on_disk_version(state_dir=tmp_path / "standalone_state") == ztc_workfusion.__version__


@pytest.mark.asyncio
async def test_job_server_version_and_tool_version_in_spec_status_poll_list_digest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _config(tmp_path)
    mgr = JobManager(cfg)
    actual_pkg_ver = ztc_workfusion.__version__

    # 1. Queued job before runner starts: spec gets server_version, status has no tool_version yet.
    monkeypatch.setattr(mgr, "_spawn_runner", lambda _d: True)
    q_sub = await mgr.submit_task("Queued only", "Do work", read_only=True, ssh_hosts=[], fuse_review="off")
    assert q_sub["server_version"] == actual_pkg_ver
    q_files = JobFiles(Path(q_sub["job_dir"]))
    q_spec = read_json(q_files.spec) or {}
    q_st = read_status(q_files)
    assert q_spec["server_version"] == actual_pkg_ver
    assert "tool_version" not in q_st

    term, q_snap = mgr.snapshot(q_sub["job_id"])
    assert term is False
    assert q_snap["server_version"] == actual_pkg_ver
    assert "tool_version" not in q_snap
    q_row = next(r for r in mgr.list_jobs(limit=10)["jobs"] if r["job_id"] == q_sub["job_id"])
    assert q_row["server_version"] == actual_pkg_ver
    assert "tool_version" not in q_row
    q_dig = mgr.digest(scope="all", mark_seen=False)
    assert f"srv={actual_pkg_ver}" in q_dig
    assert "tool=" not in q_dig

    # 2. Full job run where submitting server had an older version ("1.0.1") than the spawned runner.
    monkeypatch.undo()
    monkeypatch.setenv("ZTC_WF_LOCAL_ENV", "off")
    monkeypatch.setenv("ZTC_WF_CLAUDE_CONFIG_DIR", str(tmp_path / "_no_claude_config"))
    monkeypatch.setattr(ztc_workfusion, "__version__", "1.0.1")
    sub = await mgr.submit_task("Versioned run", "Finish fast", read_only=True, ssh_hosts=[], fuse_review="off")
    assert sub["server_version"] == "1.0.1"
    files = JobFiles(Path(sub["job_dir"]))
    spec = read_json(files.spec) or {}
    assert spec["server_version"] == "1.0.1"

    res = await mgr.poll_task(sub["job_id"], wait_seconds=25)
    assert res["status"] == "SUCCESS"
    assert res["server_version"] == "1.0.1"
    assert res["tool_version"] == actual_pkg_ver

    st = read_status(files)
    assert st["tool_version"] == actual_pkg_ver
    full = read_json(files.full_result) or {}
    assert full["server_version"] == "1.0.1"
    assert full["tool_version"] == actual_pkg_ver

    rows = {r["job_id"]: r for r in mgr.list_jobs(limit=10)["jobs"]}
    assert rows[sub["job_id"]]["server_version"] == "1.0.1"
    assert rows[sub["job_id"]]["tool_version"] == actual_pkg_ver

    dig = mgr.digest(scope="all", mark_seen=False)
    assert f"srv=1.0.1/tool={actual_pkg_ver}" in dig

    # 3. Parked & legacy digest formatting + tight max_bytes bound.
    legacy_fin = build_finished_item("wf_20261206_010000_000001", {"status": "SUCCESS", "title": "Old"}, None, "/f.json")
    assert "srv=" not in format_finished_block(legacy_fin)
    assert "tool=" not in format_finished_block(legacy_fin)

    legacy_act = build_active_item("wf_20261206_010001_000002", {"status": "RUNNING", "title": "Old act"})
    assert "srv=" not in format_active_line(legacy_act)

    parked_it = build_parked_item(
        "wf_20261206_010002_000003",
        {"status": "PARKED", "title": "Parked v", "tool_version": "1.0.2", "parked": {"since": 100.0, "until": 200.0}},
        now_epoch=150.0,
        server_version="1.0.1",
    )
    assert "srv=1.0.1/tool=1.0.2" in format_parked_line(parked_it)

    tight, _ = render_digest(
        scope_label="all",
        finished=[build_finished_item(
            "wf_20261206_010003_000004",
            {"status": "SUCCESS", "title": "Very long title " * 4, "tool_version": "1.0.2"},
            {"server_version": "1.0.1"},
            "/f.json",
        )],
        active=[],
        include_running=False,
        mark_seen=False,
        max_bytes=256,
    )
    assert len(tight.encode("utf-8")) <= 256


@pytest.mark.asyncio
async def test_health_check_and_cli_servers_outdated_hint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    install_root = tmp_path / "inst"
    inst_init = install_root / "src" / "ztc_workfusion" / "__init__.py"
    inst_init.parent.mkdir(parents=True)
    inst_init.write_text('__version__ = "1.0.5"\n', encoding="utf-8")
    state_dir = install_root / "state"
    sdir = state_dir / "servers"
    sdir.mkdir(parents=True)
    ws = tmp_path / "ws"
    ws.mkdir()

    cfg = _config(tmp_path, state_dir=state_dir, default_workspace=str(ws))
    mgr = JobManager(cfg)

    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT / "src"), "ZTC_WF_LOCAL_ENV": "off"}

    # Empty state dir: CLI succeeds and shows on-disk version.
    r_empty = subprocess.run(
        [sys.executable, "-m", "ztc_workfusion.cli", "servers", "--state-dir", str(state_dir)],
        capture_output=True, text=True, env=env, cwd=str(REPO_ROOT),
    )
    assert r_empty.returncode == 0, r_empty.stderr
    assert "1.0.5" in r_empty.stdout
    assert "no live MCP servers" in r_empty.stdout

    # Even with no server heartbeat files, health_check warns when in-memory server version < on-disk.
    monkeypatch.setattr(ztc_workfusion, "__version__", "1.0.2")
    hc_self_old = await mgr.health_check()
    assert hc_self_old["version"] == "1.0.2"
    assert hc_self_old["on_disk_version"] == "1.0.5"
    assert hc_self_old["live_servers"] == 0
    assert any(OUTDATED_SERVER_HINT in w for w in (hc_self_old.get("warnings") or []))

    # Spawn a second real live Python process so two distinct live OS PIDs coexist.
    sleeper = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    try:
        now = time.time()
        old_pid = os.getpid()
        cur_pid = sleeper.pid
        dead_pid = 999999993

        (sdir / f"{old_pid}.json").write_text(json.dumps({
            "pid": old_pid,
            "parent_pid": os.getppid(),
            "version": "1.0.1",
            "started_at": utc_iso_now(now - 600.0),
            "heartbeat_at": utc_iso_now(now - (SERVER_STALE_SECONDS + 30.0)),  # stale!
            "claude_session_id": "sess-old",
            "claude_session_title": "Ablation Sweep",
            "python_exe": sys.executable,
            "max_concurrent_jobs": 4,
            "reserved_slots": 1,
            "stall_minutes_default": 30.0,
        }), encoding="utf-8")
        (sdir / f"{cur_pid}.json").write_text(json.dumps({
            "pid": cur_pid,
            "parent_pid": os.getpid(),
            "version": "1.0.5",
            "started_at": utc_iso_now(now - 60.0),
            "heartbeat_at": utc_iso_now(now - 5.0),  # fresh!
            "claude_session_id": "sess-cur",
            "claude_session_title": "Paper Readout",
            "python_exe": sys.executable,
            "max_concurrent_jobs": 4,
            "reserved_slots": 1,
            "stall_minutes_default": 30.0,
        }), encoding="utf-8")
        (sdir / f"{dead_pid}.json").write_text(json.dumps({
            "pid": dead_pid,
            "parent_pid": 1,
            "version": "1.0.0",
            "started_at": utc_iso_now(now - 300.0),
            "heartbeat_at": utc_iso_now(now - 200.0),  # dead, recent (<10m)
            "claude_session_id": "sess-dead",
            "claude_session_title": "Crashed Chat",
            "python_exe": sys.executable,
            "max_concurrent_jobs": 4,
            "reserved_slots": 1,
            "stall_minutes_default": 30.0,
        }), encoding="utf-8")

        hc = await mgr.health_check()
        assert hc["live_servers"] == 2
        assert hc["outdated_servers"] == 1
        by_pid = {r["pid"]: r for r in hc["servers"]}
        assert set(by_pid.keys()) == {old_pid, cur_pid}
        assert by_pid[old_pid]["stale"] is True
        assert by_pid[old_pid]["outdated"] is True
        assert by_pid[old_pid]["hint"] == OUTDATED_SERVER_HINT
        assert by_pid[cur_pid]["stale"] is False
        assert by_pid[cur_pid]["outdated"] is False
        assert by_pid[cur_pid]["hint"] is None
        assert any(OUTDATED_SERVER_HINT in w for w in (hc.get("warnings") or []))

        # Table CLI (--state-dir before subcommand).
        r_tbl = subprocess.run(
            [sys.executable, "-m", "ztc_workfusion.cli", "--state-dir", str(state_dir), "servers"],
            capture_output=True, text=True, env=env, cwd=str(REPO_ROOT),
        )
        assert r_tbl.returncode == 0, r_tbl.stderr
        out = r_tbl.stdout
        assert "on-disk version: 1.0.5" in out
        assert "live: 2, outdated: 1" in out
        assert str(dead_pid) not in out
        assert "1 dead unpruned file(s)" in out
        old_line = next(ln for ln in out.splitlines() if ln.startswith(str(old_pid)))
        cur_line = next(ln for ln in out.splitlines() if ln.startswith(str(cur_pid)))
        assert "1.0.1" in old_line and "yes" in old_line and "Ablation Sweep" in old_line
        assert OUTDATED_SERVER_HINT in old_line
        assert "1.0.5" in cur_line and "no" in cur_line and "Paper Readout" in cur_line
        assert OUTDATED_SERVER_HINT not in cur_line

        # --all reveals dead unpruned record with alive=no and no reconnect hint.
        r_all = subprocess.run(
            [sys.executable, "-m", "ztc_workfusion.cli", "servers", "--all", "--state-dir", str(state_dir)],
            capture_output=True, text=True, env=env, cwd=str(REPO_ROOT),
        )
        assert r_all.returncode == 0, r_all.stderr
        dead_line = next(ln for ln in r_all.stdout.splitlines() if ln.startswith(str(dead_pid)))
        assert "ALIVE" in r_all.stdout and "Crashed Chat" in dead_line and OUTDATED_SERVER_HINT not in dead_line

        # --json outputs structured payload.
        r_json = subprocess.run(
            [sys.executable, "-m", "ztc_workfusion.cli", "servers", "--json", "--state-dir", str(state_dir)],
            capture_output=True, text=True, env=env, cwd=str(REPO_ROOT),
        )
        assert r_json.returncode == 0, r_json.stderr
        parsed = json.loads(r_json.stdout)
        assert parsed["on_disk_version"] == "1.0.5"
        assert parsed["live_count"] == 2
        assert parsed["outdated_count"] == 1
        assert parsed["dead_files"] == 1

        # Table omits HINT column cleanly when all live servers are current or newer.
        clean_tbl = format_servers_table({
            "on_disk_version": "1.0.2",
            "live_count": 1,
            "outdated_count": 0,
            "dead_files": 0,
            "servers": [{
                "pid": 123,
                "version": "1.0.3",
                "started_at": "2026-12-06T12:00:00.000Z",
                "stale": False,
                "alive": True,
                "claude_session_title": None,
                "hint": None,
            }],
        })
        assert "HINT" not in clean_tbl and "2026-12-06T12:00:00Z" in clean_tbl and "(none)" in clean_tbl
    finally:
        sleeper.terminate()
        try:
            sleeper.wait(timeout=5)
        except subprocess.TimeoutExpired:
            sleeper.kill()
            sleeper.wait(timeout=5)


@pytest.mark.asyncio
async def test_runner_writes_tool_version_when_cancelled_while_queued(tmp_path: Path) -> None:
    cfg = _config(tmp_path, max_concurrent_jobs=1, reserved_slots=0)
    mgr = JobManager(cfg)
    cfg.locks_dir.mkdir(parents=True, exist_ok=True)
    slot0 = FileLock(cfg.locks_dir / "slot_0.lock")
    assert slot0.try_acquire()
    try:
        sub = await mgr.submit_task("Held queue", "Wait for slot", read_only=True, ssh_hosts=[], fuse_review="off")
        files = JobFiles(Path(sub["job_dir"]))
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            st = read_status(files)
            if st.get("runner_started_at"):
                break
            await asyncio.sleep(0.1)
        st = read_status(files)
        assert st.get("tool_version") == ztc_workfusion.__version__
        res = await mgr.cancel_task(sub["job_id"], reason="stop_test")
        assert res["status"] == "CANCELLED"
        full = read_json(files.full_result) or {}
        assert full["tool_version"] == ztc_workfusion.__version__
        assert full["server_version"] == ztc_workfusion.__version__
    finally:
        slot0.release()
