"""Tests for Claude Code session origin detection, transcript title scanning, refresh and backfill.

All fixtures are synthetic fake files inside `tmp_path` using placeholder ids and titles only.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import threading
import time
from pathlib import Path

import pytest

from ztc_workfusion import claude_origin, cli, runner
from ztc_workfusion.claude_origin import (
    _scan_transcript_title,
    claude_config_dir,
    clear_title_cache,
    find_claude_session,
    find_job_origins_in_transcripts,
    get_parent_pid,
    session_title,
)
from ztc_workfusion.config import WorkfusionConfig
from ztc_workfusion.job_manager import JobManager
from ztc_workfusion.jobstore import JobFiles, JobStore, read_status

REPO_ROOT = Path(__file__).resolve().parents[1]
FAKE_AGY = REPO_ROOT / "tests" / "fake_agy.py"


def _make_config(tmp_path: Path, **overrides) -> WorkfusionConfig:
    ws = tmp_path / "ws"
    ws.mkdir(exist_ok=True)
    defaults = dict(
        agy_bin=sys.executable,
        agy_command_prefix=(sys.executable, str(FAKE_AGY)),
        python_exe=sys.executable,
        allowed_ssh_hosts=("gpu-host",),
        default_ssh_hosts=("gpu-host",),
        state_dir=tmp_path / "state",
        default_workspace=str(ws),
        max_return_bytes=4096,
        verify_remote=False,
        agy_mcp_config=tmp_path / "mcp_config.json",
    )
    defaults.update(overrides)
    return WorkfusionConfig(**defaults)


def _write_session_file(cfg_dir: Path, pid: int, payload: dict) -> Path:
    p = cfg_dir / "sessions" / f"{pid}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return p


def _write_transcript(cfg_dir: Path, project: str, session_id: str, rows: list[dict]) -> Path:
    p = cfg_dir / "projects" / project / f"{session_id}.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return p


def _append_row(path: Path, row: dict) -> None:
    with open(path, "a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")


# ------------------------------------------------------------------------------ config dir & process chain

def test_claude_config_dir_precedence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    wf_dir = tmp_path / "wf_claude"
    cl_dir = tmp_path / "std_claude"
    monkeypatch.setenv("ZTC_WF_CLAUDE_CONFIG_DIR", str(wf_dir))
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(cl_dir))
    assert claude_config_dir() == wf_dir

    monkeypatch.setenv("ZTC_WF_CLAUDE_CONFIG_DIR", "   ")
    assert claude_config_dir() == cl_dir

    monkeypatch.delenv("ZTC_WF_CLAUDE_CONFIG_DIR", raising=False)
    monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
    assert claude_config_dir() == Path.home() / ".claude"


def test_find_claude_session_mcp_and_cli_chains_and_clear_reload(tmp_path: Path) -> None:
    cfg = tmp_path / "claude"
    _write_session_file(cfg, 1000, {
        "pid": 1000,
        "sessionId": "00000000-0000-4000-8000-000000000001",
        "cwd": "D:/research/example-proj",
        "kind": "interactive",
        "entrypoint": "claude-vscode",
        "name": "demo-session",
        "status": "busy",
    })

    # MCP server path: claude (1000) -> python (2000)
    mcp_tree = {2000: 1000, 1000: 1}
    res_mcp = find_claude_session(start_pid=2000, config_dir=cfg, get_ppid=mcp_tree.get)
    assert res_mcp == {
        "session_id": "00000000-0000-4000-8000-000000000001",
        "pid": 1000,
        "cwd": "D:/research/example-proj",
        "entrypoint": "claude-vscode",
        "name": "demo-session",
    }

    # CLI path: claude (1000) -> bash (2500) -> python (3000)
    cli_tree = {3000: 2500, 2500: 1000, 1000: 1}
    res_cli = find_claude_session(start_pid=3000, config_dir=cfg, get_ppid=cli_tree.get)
    assert res_cli is not None and res_cli["session_id"] == "00000000-0000-4000-8000-000000000001"

    # Fresh read on every call: after /clear the same PID gets a new sessionId
    _write_session_file(cfg, 1000, {
        "pid": 1000,
        "sessionId": "00000000-0000-4000-8000-000000000002",
        "cwd": "D:/research/example-proj",
        "entrypoint": "claude-vscode",
        "name": None,
    })
    res_after = find_claude_session(start_pid=2000, config_dir=cfg, get_ppid=mcp_tree.get)
    assert res_after is not None and res_after["session_id"] == "00000000-0000-4000-8000-000000000002"
    assert res_after["name"] is None


def test_find_claude_session_depth_limit_cycles_and_malformed_files(tmp_path: Path) -> None:
    cfg = tmp_path / "claude"
    # Build chain: 100 -> 101 -> ... -> 113 (13 hops)
    chain = {100 + i: 100 + i + 1 for i in range(13)}
    _write_session_file(cfg, 112, {"pid": 112, "sessionId": "sess-depth-12"})
    assert find_claude_session(start_pid=100, config_dir=cfg, get_ppid=chain.get)["session_id"] == "sess-depth-12"

    (cfg / "sessions" / "112.json").unlink()
    _write_session_file(cfg, 113, {"pid": 113, "sessionId": "sess-depth-13"})
    assert find_claude_session(start_pid=100, config_dir=cfg, get_ppid=chain.get) is None

    # Corrupt closer session file is skipped without raising; valid ancestor is still returned
    (cfg / "sessions" / "101.json").write_text("{not-valid-json", encoding="utf-8")
    _write_session_file(cfg, 102, {"pid": 102, "sessionId": ""})
    _write_session_file(cfg, 103, {"sessionId": "sess-ancestor"})
    found = find_claude_session(start_pid=100, config_dir=cfg, get_ppid=chain.get)
    assert found is not None and found["session_id"] == "sess-ancestor" and found["pid"] == 103

    # Cycle never loops forever
    cyc = {500: 501, 501: 500}
    assert find_claude_session(start_pid=500, config_dir=cfg, get_ppid=cyc.get) is None

    # Exception inside get_ppid never raises
    def _boom(_pid: int) -> int:
        raise RuntimeError("snapshot boom")

    assert find_claude_session(start_pid=999, config_dir=cfg, get_ppid=_boom) is None


@pytest.mark.skipif(os.name != "nt", reason="Windows Toolhelp32 smoke check")
def test_windows_get_parent_pid_matches_os_getppid() -> None:
    assert get_parent_pid(os.getpid()) == os.getppid()


# ------------------------------------------------------------------------------ transcript title scanning

def test_session_title_precedence_and_user_fallbacks(tmp_path: Path) -> None:
    clear_title_cache()
    cfg = tmp_path / "claude"

    # 1. Multiple ai-title rows -> returns the last one
    sid_ai = "sess-ai-0001"
    _write_transcript(cfg, "proj-a", sid_ai, [
        {"type": "user", "message": {"role": "user", "content": "Initial user prompt"}},
        {"type": "ai-title", "aiTitle": "First Auto Title", "sessionId": sid_ai},
        {"type": "ai-title", "aiTitle": "Final Auto Title", "sessionId": sid_ai},
    ])
    assert session_title(sid_ai, config_dir=cfg) == "Final Auto Title"

    # 2. custom-title beats ai-title even when ai-title appears later; last custom-title wins
    sid_custom = "sess-custom-0002"
    _write_transcript(cfg, "proj-a", sid_custom, [
        {"type": "ai-title", "aiTitle": "Auto Before", "sessionId": sid_custom},
        {"type": "custom-title", "customTitle": "Manual One", "sessionId": sid_custom},
        {"type": "custom-title", "customTitle": "Manual Two", "sessionId": sid_custom},
        {"type": "ai-title", "aiTitle": "Auto After", "sessionId": sid_custom},
    ])
    assert session_title(sid_custom, config_dir=cfg) == "Manual Two"

    # 3. First user message fallback (string content > 40 chars, whitespace collapsed)
    sid_user_str = "sess-user-str-0003"
    long_prompt = "Investigate   why validation\nloss spikes sharply after epoch twelve"
    _write_transcript(cfg, "proj-b", sid_user_str, [
        {"type": "user", "isMeta": True, "message": {"role": "user", "content": "meta caveat ignored"}},
        {"type": "user", "message": {"role": "user", "content": long_prompt}},
        {"type": "user", "message": {"role": "user", "content": "Second prompt ignored"}},
    ])
    assert session_title(sid_user_str, config_dir=cfg) == "Investigate why validation loss spikes s"
    assert len(session_title(sid_user_str, config_dir=cfg) or "") == 40

    # 4. First user message fallback (list of content blocks, skipping tool_result / image)
    sid_user_blk = "sess-user-blk-0004"
    _write_transcript(cfg, "proj-b", sid_user_blk, [
        {"type": "user", "message": {"role": "user", "content": [{"type": "tool_result", "content": "ok"}]}},
        {"type": "user", "message": {"role": "user", "content": [
            {"type": "image", "source": {"type": "base64"}},
            {"type": "text", "text": "   "},
            {"type": "text", "text": "Compare baseline checkpoint accuracy on val split"},
        ]}},
    ])
    assert session_title(sid_user_blk, config_dir=cfg) == "Compare baseline checkpoint accuracy on "

    # 5. Empty transcript / unsafe session ids / missing transcript -> None
    sid_empty = "sess-empty-0005"
    _write_transcript(cfg, "proj-b", sid_empty, [{"type": "system", "text": "boot"}])
    assert session_title(sid_empty, config_dir=cfg) is None
    assert session_title("missing-session", config_dir=cfg) is None
    assert session_title("../escape", config_dir=cfg) is None
    assert session_title("wild*", config_dir=cfg) is None
    assert session_title(None, config_dir=cfg) is None


def test_session_title_cache_hit_and_invalidation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    clear_title_cache()
    cfg = tmp_path / "claude"
    sid = "sess-cache-0001"
    p = _write_transcript(cfg, "proj-c", sid, [
        {"type": "ai-title", "aiTitle": "Title V1", "sessionId": sid},
    ])

    calls = 0
    real_scan = claude_origin._scan_transcript_title

    def _counting_scan(*args, **kwargs):
        nonlocal calls
        calls += 1
        return real_scan(*args, **kwargs)

    monkeypatch.setattr(claude_origin, "_scan_transcript_title", _counting_scan)
    assert session_title(sid, config_dir=cfg) == "Title V1"
    assert session_title(sid, config_dir=cfg) == "Title V1"
    assert calls == 1

    _append_row(p, {"type": "custom-title", "customTitle": "Title V2", "sessionId": sid})
    assert session_title(sid, config_dir=cfg) == "Title V2"
    assert calls == 2
    assert session_title(sid, config_dir=cfg) == "Title V2"
    assert calls == 2


class _CountingReader:
    """File wrapper tracking total bytes read to prove tail scanning avoids reading the full file."""

    def __init__(self, raw_fh) -> None:
        self._fh = raw_fh
        self.bytes_read = 0

    def seek(self, offset: int, whence: int = 0) -> int:
        return self._fh.seek(offset, whence)

    def read(self, n: int = -1) -> bytes:
        data = self._fh.read(n)
        self.bytes_read += len(data)
        return data


def test_session_title_big_file_tail_scan_and_boundary_and_cap(tmp_path: Path) -> None:
    clear_title_cache()
    cfg = tmp_path / "claude"
    sid = "sess-big-tail"
    p = cfg / "projects" / "proj-big" / f"{sid}.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)

    # Create a > 5 MB file (exceeds default 4 MB first tail window) with a title right at the end.
    filler = (json.dumps({"type": "progress", "payload": "x" * 980}) + "\n").encode("ascii")
    repeat = (5 * 1024 * 1024) // len(filler) + 10
    with open(p, "wb") as fh:
        fh.write(b'{"type":"user","message":{"role":"user","content":"Earliest user message"}}\n')
        for _ in range(repeat):
            fh.write(filler)
        fh.write(b'{"type":"ai-title","aiTitle":"Tail Window Title","sessionId":"sess-big-tail"}\n')

    file_size = p.stat().st_size
    assert file_size > 5 * 1024 * 1024
    assert session_title(sid, config_dir=cfg) == "Tail Window Title"

    with open(p, "rb") as raw_fh:
        cr = _CountingReader(raw_fh)
        title = _scan_transcript_title(cr, file_size)
    assert title == "Tail Window Title"
    # Only the 4 MB tail (+1 alignment byte) should be read, not the whole > 5 MB file.
    assert cr.bytes_read <= 4 * 1024 * 1024 + 16

    # Title straddling the first tail-window boundary is recovered by the second window.
    p_straddle = tmp_path / "straddle.jsonl"
    head = b'{"type":"progress","p":"' + b"a" * 2000 + b'"}\n'
    mid_title = b'{"type":"custom-title","customTitle":"Boundary Straddle"}\n'
    tail = b'{"type":"progress","p":"' + b"b" * 1000 + b'"}\n'
    p_straddle.write_bytes(head + mid_title + tail)
    # Place window 1 cut strictly inside `mid_title`.
    win1 = len(tail) + len(mid_title) // 2
    with open(p_straddle, "rb") as raw_fh:
        assert _scan_transcript_title(
            raw_fh, p_straddle.stat().st_size, tail_windows=(win1, 8192), chunk_size=256
        ) == "Boundary Straddle"

    # Fallback to earliest user message when no title rows exist anywhere in a multi-window file.
    p_notitle = tmp_path / "notitle.jsonl"
    p_notitle.write_bytes(
        b'{"type":"user","message":{"role":"user","content":"Very first message at head"}}\n'
        + (b'{"type":"progress","p":"' + b"z" * 400 + b'"}\n') * 30
        + b'{"type":"user","message":{"role":"user","content":"Later message in tail"}}\n'
    )
    with open(p_notitle, "rb") as raw_fh:
        assert _scan_transcript_title(
            raw_fh, p_notitle.stat().st_size, tail_windows=(1024, 4096), chunk_size=256
        ) == "Very first message at head"

    # Hard byte cap stops work on oversized transcripts.
    with open(p_notitle, "rb") as raw_fh:
        cr_cap = _CountingReader(raw_fh)
        _ = _scan_transcript_title(
            cr_cap, p_notitle.stat().st_size, tail_windows=(1024, 4096), max_bytes=1500, chunk_size=256
        )
    assert cr_cap.bytes_read <= 1500


# ------------------------------------------------------------------------------ backfill & origins CLI

def test_backfill_selection_rule_and_origins_cli_privacy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    clear_title_cache()
    cfg_dir = tmp_path / "claude"
    monkeypatch.setenv("ZTC_WF_CLAUDE_CONFIG_DIR", str(cfg_dir))

    jid_queued = "wf_20261205_010000_aaaaaa"
    jid_multi_q = "wf_20261205_020000_bbbbbb"
    jid_mention = "wf_20261205_030000_cccccc"
    jid_existing = "wf_20261205_040000_dddddd"
    jid_orphan = "wf_20261205_050000_eeeeee"

    secret_body = "PRIVATE_TRANSCRIPT_BODY_MUST_NOT_BE_PRINTED"

    # Transcript s1: earlier plain mention of jid_queued (plus UNQUEUED trap); later QUEUED for jid_multi_q
    _write_transcript(cfg_dir, "proj-1", "sess-1111", [
        {"type": "ai-title", "aiTitle": "Alpha Chat"},
        {"timestamp": "2026-12-05T08:00:00Z", "text": f"{secret_body} saw {jid_queued} UNQUEUED"},
        {"timestamp": "2026-12-05T11:00:00Z", "text": f"copied {jid_multi_q} QUEUED {secret_body}"},
        {"timestamp": "2026-12-05T09:30:00Z", "text": f"later ref {jid_mention}"},
    ])
    # Transcript s2: later timestamp than s1, but has escaped JSON submit result with QUEUED for jid_queued
    _write_transcript(cfg_dir, "proj-1", "sess-2222", [
        {"type": "custom-title", "customTitle": "Beta Submit"},
        {"timestamp": "2026-12-05T08:05:00Z",
         "content": json.dumps({"job_id": jid_queued, "status": "QUEUED", "note": secret_body})},
        {"timestamp": "2026-12-05T10:00:00Z", "text": f"submit {jid_multi_q} QUEUED"},
    ])
    # Transcript s3: earliest timestamp mentioning jid_mention (no QUEUED anywhere)
    _write_transcript(cfg_dir, "proj-2", "sess-3333", [
        {"type": "ai-title", "aiTitle": "Gamma Early"},
        {"timestamp": "2026-12-05T07:15:00Z", "text": f"checked {jid_mention} {secret_body}"},
        {"timestamp": "2026-12-05T06:00:00Z", "text": f"submit {jid_existing} QUEUED"},
    ])

    # Pure helper check
    origins_map = find_job_origins_in_transcripts(
        [jid_queued, jid_multi_q, jid_mention, jid_orphan], config_dir=cfg_dir
    )
    assert origins_map == {
        jid_queued: "sess-2222",
        jid_multi_q: "sess-2222",
        jid_mention: "sess-3333",
    }

    # Build fake job store & job dirs (one already has claude_session and must stay untouched)
    state_dir = tmp_path / "state"
    store = JobStore(state_dir / "jobs")
    for jid in (jid_queued, jid_multi_q, jid_mention, jid_existing, jid_orphan):
        jdir = tmp_path / "ws" / ".workfusion" / "jobs" / jid
        jdir.mkdir(parents=True)
        existing_cs = (
            {"session_id": "sess-keep", "title": "Keep Me", "pid": 42, "detected_at": "2026-12-05T04:00:00Z"}
            if jid == jid_existing else None
        )
        (jdir / "status.json").write_text(
            json.dumps({"job_id": jid, "status": "SUCCESS", "title": f"Task {jid}",
                        "claude_session": existing_cs}),
            encoding="utf-8",
        )
        store.register(jid, jdir, f"Task {jid}", claude_session=existing_cs)

    # First list without --backfill
    rc = cli.main(["origins", "--state-dir", str(state_dir)])
    assert rc == 0
    out_before = capsys.readouterr().out
    assert f"{jid_existing} -> sess-keep | Keep Me" in out_before
    assert f"{jid_queued} -> (none)" in out_before
    assert secret_body not in out_before

    # Now run with --backfill (--state-dir before subcommand too)
    rc2 = cli.main(["--state-dir", str(state_dir), "origins", "--backfill"])
    assert rc2 == 0
    out_after = capsys.readouterr().out
    assert f"{jid_queued} -> sess-2222 | Beta Submit" in out_after
    assert f"{jid_multi_q} -> sess-2222 | Beta Submit" in out_after
    assert f"{jid_mention} -> sess-3333 | Gamma Early" in out_after
    assert f"{jid_existing} -> sess-keep | Keep Me" in out_after
    assert f"{jid_orphan} -> (none)" in out_after
    assert secret_body not in out_after

    # Verify persisted in both status.json and job index, and jid_existing was NOT overwritten
    st_q = read_status(JobFiles(tmp_path / "ws" / ".workfusion" / "jobs" / jid_queued))
    assert st_q["claude_session"]["session_id"] == "sess-2222"
    assert st_q["claude_session"]["title"] == "Beta Submit"
    assert st_q["claude_session"]["pid"] is None
    assert st_q["claude_session"]["detected_at"].endswith("Z")

    idx_q = store.read_entry(jid_queued)
    assert idx_q is not None and idx_q["claude_session"]["session_id"] == "sess-2222"

    st_keep = read_status(JobFiles(tmp_path / "ws" / ".workfusion" / "jobs" / jid_existing))
    assert st_keep["claude_session"]["session_id"] == "sess-keep"
    assert st_keep["claude_session"]["pid"] == 42


def test_backfill_streams_long_line_across_chunk_boundary(tmp_path: Path) -> None:
    """Overlong JSONL lines (> max_line_bytes) still match job_id + QUEUED without matching QUEUED_EXTRA."""
    p = tmp_path / "long.jsonl"
    jid_ok = "wf_20261205_070000_111111"
    jid_false = "wf_20261205_070001_222222"
    line_false = (
        b'{"timestamp":"2026-12-05T07:00:00Z","pad":"' + b"a" * 300
        + f' {jid_false} QUEUED_EXTRA '.encode("ascii") + b"b" * 300 + b'"}\n'
    )
    line_ok = (
        b'{"timestamp":"2026-12-05T07:01:00Z","pad":"' + b"c" * 300
        + f' {jid_ok} QUEUED '.encode("ascii") + b"d" * 300 + b'"}\n'
    )
    p.write_bytes(line_false + line_ok)
    job_re = claude_origin.re.compile(
        rb"(?<![A-Za-z0-9_])(?:" + jid_ok.encode("ascii") + rb"|" + jid_false.encode("ascii") + rb")(?![A-Za-z0-9_])"
    )
    with open(p, "rb") as fh:
        hits = list(claude_origin._iter_line_job_hits(fh, job_re, chunk_size=128, max_line_bytes=200))
    assert len(hits) == 2
    assert hits[0][1] == {jid_false} and hits[0][2] is False and hits[0][3] is not None
    assert hits[1][1] == {jid_ok} and hits[1][2] is True and hits[1][3] is not None


def test_mcp_example_uses_direct_venv_python() -> None:
    data = json.loads((REPO_ROOT / ".mcp.example.json").read_text(encoding="utf-8"))
    srv = data["mcpServers"]["ztc-workfusion"]
    assert srv["command"].endswith("/.venv/Scripts/python.exe")
    assert srv["args"] == ["-m", "ztc_workfusion.server"]
    assert "UV_LINK_MODE" not in srv.get("env", {})


# ------------------------------------------------------------------------------ submit, refresh, wait & health

@pytest.mark.asyncio
async def test_submit_stores_and_exposes_claude_session_and_runner_refreshes_title(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    clear_title_cache()
    cfg_dir = tmp_path / "claude"
    sid = "sess-submit-0001"
    _write_session_file(cfg_dir, 4444, {
        "pid": 4444,
        "sessionId": sid,
        "cwd": str(tmp_path),
        "entrypoint": "claude-vscode",
        "name": "conv-alias",
    })
    transcript = _write_transcript(cfg_dir, "proj-live", sid, [
        {"type": "ai-title", "aiTitle": "Initial Title", "sessionId": sid},
    ])
    monkeypatch.setenv("ZTC_WF_CLAUDE_CONFIG_DIR", str(cfg_dir))
    real_find = find_claude_session
    monkeypatch.setattr(
        claude_origin,
        "find_claude_session",
        lambda start_pid=None, **kw: real_find(
            start_pid=5555, config_dir=cfg_dir, get_ppid={5555: 4444}.get
        ),
    )

    gate = tmp_path / "release.gate"
    monkeypatch.setenv("FAKE_AGY_MODE", "stall_then_recover")
    monkeypatch.setenv("FAKE_AGY_GATE_FILE", str(gate))

    cfg = _make_config(tmp_path, stall_seconds=60.0)
    mgr = JobManager(cfg)
    sub = await mgr.submit_task("Origin tracking test", "Verify claude_session persistence", fuse_review="off")
    jid = sub["job_id"]
    jdir = Path(sub["job_dir"])
    files = JobFiles(jdir)

    # Stored immediately in submit return, spec.json, status.json and job index
    assert sub["claude_session"]["session_id"] == sid
    assert sub["claude_session"]["title"] == "Initial Title"
    assert sub["claude_session"]["pid"] == 4444
    assert sub["claude_session"]["detected_at"].endswith("Z")

    spec = json.loads(files.spec.read_text(encoding="utf-8"))
    assert spec["claude_session"]["session_id"] == sid
    assert spec["claude_session"]["title"] == "Initial Title"

    idx = mgr.store.read_entry(jid)
    assert idx is not None and idx["claude_session"]["session_id"] == sid
    assert idx["claude_session"]["title"] == "Initial Title"

    # Wait until runner enters RUNNING and check poll_task + list_jobs while active
    deadline = time.monotonic() + 15.0
    while time.monotonic() < deadline:
        st_live = read_status(files)
        if st_live.get("status") == "RUNNING":
            break
        await asyncio.sleep(0.05)
    assert read_status(files).get("status") == "RUNNING"

    live_poll = await mgr.poll_task(jid, wait_seconds=0)
    assert live_poll["claude_session"]["session_id"] == sid
    assert live_poll["claude_session"]["title"] == "Initial Title"

    listed_live = mgr.list_jobs(limit=10)["jobs"]
    assert listed_live[0]["job_id"] == jid
    assert listed_live[0]["claude_session"]["title"] == "Initial Title"

    # Rename the conversation while the detached runner is executing, then let fake_agy finish.
    _append_row(transcript, {"type": "custom-title", "customTitle": "Renamed Final Title", "sessionId": sid})
    gate.write_text("go", encoding="utf-8")

    # `ztc-wf wait` returns final payload containing the refreshed claude_session title
    capsys.readouterr()
    rc = await asyncio.to_thread(
        cli.main, ["wait", jid, "--state-dir", str(cfg.state_dir), "--interval", "0.2", "--timeout-min", "1"]
    )
    assert rc == 0
    wait_payload = json.loads(capsys.readouterr().out)
    assert wait_payload["status"] == "SUCCESS"
    assert wait_payload["claude_session"]["session_id"] == sid
    assert wait_payload["claude_session"]["title"] == "Renamed Final Title"

    # status.json, full_result.json, index entry, wf_poll_task and wf_list_jobs all reflect the refreshed title
    assert read_status(files)["claude_session"]["title"] == "Renamed Final Title"
    full = json.loads(files.full_result.read_text(encoding="utf-8"))
    assert full["claude_session"]["title"] == "Renamed Final Title"
    idx_after = mgr.store.read_entry(jid)
    assert idx_after is not None and idx_after["claude_session"]["title"] == "Renamed Final Title"
    assert (await mgr.poll_task(jid))["claude_session"]["title"] == "Renamed Final Title"
    assert mgr.list_jobs(limit=10)["jobs"][0]["claude_session"]["title"] == "Renamed Final Title"


def test_runner_mid_run_title_refresh_throttled(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """In-process runner test verifying periodic mid-run refresh updates status.json while RUNNING."""
    clear_title_cache()
    cfg_dir = tmp_path / "claude"
    sid = "sess-mid-refresh"
    transcript = _write_transcript(cfg_dir, "proj-mid", sid, [
        {"type": "ai-title", "aiTitle": "Before Mid Refresh", "sessionId": sid},
    ])
    monkeypatch.setenv("ZTC_WF_CLAUDE_CONFIG_DIR", str(cfg_dir))
    monkeypatch.setattr(runner, "_TITLE_REFRESH_S", 0.2)

    gate = tmp_path / "mid.gate"
    monkeypatch.setenv("FAKE_AGY_MODE", "stall_then_recover")
    monkeypatch.setenv("FAKE_AGY_GATE_FILE", str(gate))

    cfg = _make_config(tmp_path, stall_seconds=60.0)
    mgr = JobManager(cfg)
    jid = "wf_20261205_060000_123456"
    jdir = Path(cfg.default_workspace or tmp_path) / ".workfusion" / "jobs" / jid
    jdir.mkdir(parents=True)
    (jdir / "artifacts").mkdir()
    files = JobFiles(jdir)
    files.prompt.write_text("Brief", encoding="utf-8")
    init_cs = {"session_id": sid, "title": "Before Mid Refresh", "pid": 7777, "detected_at": "2026-12-05T06:00:00Z"}
    spec = {
        "job_id": jid,
        "task_title": "Mid refresh check",
        "model": cfg.default_model,
        "workspace_dir": str(cfg.default_workspace),
        "session_key": None,
        "read_only": True,
        "ssh_hosts": [],
        "fuse_review": "off",
        "fuse_review_focus": None,
        "created_at": time.time(),
        "created_ns": time.time_ns(),
        "claude_session": init_cs,
        "runtime": mgr._runtime(),
    }
    files.spec.write_text(json.dumps(spec), encoding="utf-8")
    files.status.write_text(json.dumps({
        "job_id": jid, "status": "QUEUED", "title": "Mid refresh check",
        "model": cfg.default_model, "created_at": spec["created_at"], "claude_session": init_cs,
    }), encoding="utf-8")
    mgr.store.register(jid, jdir, "Mid refresh check", claude_session=init_cs)

    t = threading.Thread(target=runner.run_job, args=(jdir,), daemon=True)
    t.start()
    try:
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline and read_status(files).get("status") != "RUNNING":
            time.sleep(0.05)
        assert read_status(files).get("status") == "RUNNING"

        _append_row(transcript, {"type": "ai-title", "aiTitle": "Updated Mid Run", "sessionId": sid})
        deadline2 = time.monotonic() + 10.0
        while time.monotonic() < deadline2:
            cur = read_status(files)
            if cur.get("claude_session", {}).get("title") == "Updated Mid Run":
                break
            time.sleep(0.05)
        cur = read_status(files)
        assert cur.get("status") == "RUNNING"
        assert cur["claude_session"]["title"] == "Updated Mid Run"
    finally:
        gate.write_text("done", encoding="utf-8")
        t.join(timeout=15.0)
    assert not t.is_alive()


@pytest.mark.asyncio
async def test_submit_is_non_fatal_when_origin_detection_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _raise(*_args, **_kwargs):
        raise RuntimeError("origin probe exploded")

    monkeypatch.setattr(claude_origin, "find_claude_session", _raise)
    mgr = JobManager(_make_config(tmp_path))
    sub = await mgr.submit_task("Non-fatal origin", "Still succeeds", fuse_review="off")
    assert "claude_session" not in sub
    res = await mgr.poll_task(sub["job_id"], wait_seconds=20)
    assert res["status"] == "SUCCESS"
    assert "claude_session" not in res


@pytest.mark.asyncio
async def test_health_check_reports_claude_session_and_title(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clear_title_cache()
    cfg_dir = tmp_path / "claude"
    sid = "sess-health-0001"
    _write_session_file(cfg_dir, 8888, {
        "pid": 8888,
        "sessionId": sid,
        "cwd": "D:/research/example-proj",
        "entrypoint": "claude-vscode",
        "name": "health-demo",
    })
    _write_transcript(cfg_dir, "proj-h", sid, [
        {"type": "custom-title", "customTitle": "Health Conversation", "sessionId": sid},
    ])
    monkeypatch.setenv("ZTC_WF_CLAUDE_CONFIG_DIR", str(cfg_dir))

    # Absent when no ancestor matches
    h_none = await JobManager(_make_config(tmp_path)).health_check()
    assert "claude_session" in h_none and h_none["claude_session"] is None

    # Present with find_claude_session() fields + title when detected
    real_find = find_claude_session
    monkeypatch.setattr(
        claude_origin,
        "find_claude_session",
        lambda start_pid=None, **kw: real_find(
            start_pid=9999, config_dir=cfg_dir, get_ppid={9999: 8888}.get
        ),
    )
    h = await JobManager(_make_config(tmp_path)).health_check()
    assert h["claude_session"] == {
        "session_id": sid,
        "pid": 8888,
        "cwd": "D:/research/example-proj",
        "entrypoint": "claude-vscode",
        "name": "health-demo",
        "title": "Health Conversation",
    }


def test_update_claude_session_keeps_index_write_time(tmp_path: Path) -> None:
    from ztc_workfusion.jobstore import JobStore
    store = JobStore(tmp_path / "jobs")
    (tmp_path / "jobs").mkdir()
    job_dir = tmp_path / "wsjobs" / "wf_20261205_000000_abcdef"
    job_dir.mkdir(parents=True)
    store.register("wf_20261205_000000_abcdef", job_dir, "Old job")
    idx = tmp_path / "jobs" / "wf_20261205_000000_abcdef.json"
    old_ns = 1_700_000_000_000_000_000
    os.utime(idx, ns=(old_ns, old_ns))
    assert store.update_claude_session("wf_20261205_000000_abcdef", {"session_id": "sess-1", "title": "T"})
    assert idx.stat().st_mtime_ns == old_ns
    assert store.read_entry("wf_20261205_000000_abcdef")["claude_session"]["title"] == "T"


def test_env_fallback_when_parent_chain_is_broken(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = tmp_path / "cfg"
    (cfg / "sessions").mkdir(parents=True)
    (cfg / "sessions" / "4242.json").write_text(
        json.dumps({"pid": 4242, "sessionId": "sess-from-pid", "cwd": "/w", "entrypoint": "cli", "name": "n"}),
        encoding="utf-8")
    monkeypatch.setenv("ZTC_WF_CLAUDE_CONFIG_DIR", str(cfg))
    # The real process chain has no session file in this fake config dir, so the walk finds nothing.
    monkeypatch.setenv("CLAUDE_PID", "4242")
    monkeypatch.setenv("CLAUDE_CODE_SESSION_ID", "sess-from-env")
    assert find_claude_session()["session_id"] == "sess-from-pid"
    monkeypatch.setenv("CLAUDE_PID", "999999")  # no such session file: the session id variable is used
    assert find_claude_session()["session_id"] == "sess-from-env"
    monkeypatch.setenv("CLAUDE_CODE_SESSION_ID", "../bad")
    assert find_claude_session() is None
    # Explicit start pid / parent function (tests, other callers) never consult the environment.
    monkeypatch.setenv("CLAUDE_CODE_SESSION_ID", "sess-from-env")
    assert find_claude_session(start_pid=1, get_ppid=lambda _p: None) is None
