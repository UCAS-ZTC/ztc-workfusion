"""Tests for v1.7.0 Track B: dual-host origin detection, server heartbeats, and digest isolation.

All fixtures are synthetic fake files inside `tmp_path`; no real user credentials or configs are read.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional

import pytest

from ztc_workfusion import claude_origin
from ztc_workfusion.claude_origin import (
    clear_title_cache,
    find_claude_session,
    find_codex_host_pid,
    find_codex_session,
    find_host_origin,
)
from ztc_workfusion.digest import (
    ALL_SCOPE_KEY,
    CODEX_BUCKET_PREFIX,
    digest_bucket_key,
    digest_fallback_note,
    digest_scope_label,
    extract_job_origin,
    is_job_seen,
    job_matches_session,
    job_origin_bucket_key,
    mark_digest_seen,
    read_digest_seen,
    read_digest_seen_attempts,
    read_digest_watermarks,
)


def _write_claude_session(cfg_dir: Path, pid: int, session_id: str, title: Optional[str] = None) -> None:
    sp = cfg_dir / "sessions" / f"{pid}.json"
    sp.parent.mkdir(parents=True, exist_ok=True)
    sp.write_text(
        json.dumps({
            "pid": pid,
            "sessionId": session_id,
            "cwd": "D:/work/demo",
            "entrypoint": "claude-vscode",
            "name": "demo",
        }),
        encoding="utf-8",
    )
    if title is not None:
        tp = cfg_dir / "projects" / "proj-demo" / f"{session_id}.jsonl"
        tp.parent.mkdir(parents=True, exist_ok=True)
        tp.write_text(
            json.dumps({"type": "custom-title", "customTitle": title, "sessionId": session_id}) + "\n",
            encoding="utf-8",
        )


# ------------------------------------------------------------------------------ claude_origin dual-host tests

def test_find_codex_host_pid_matches_case_insensitive_paths_and_ignores_decoys() -> None:
    # 3000 (python.exe) -> 2000 (cmd.exe) -> 1000 (Codex.exe) -> 1 (explorer.exe)
    ppids = {3000: 2000, 2000: 1000, 1000: 1}
    names = {
        3000: "python.exe",
        2000: "cmd.exe",
        1000: "Codex.exe",
        1: "explorer.exe",
    }
    assert find_codex_host_pid(start_pid=3000, get_ppid=ppids.get, get_image_name=names.get) == 1000

    # Lowercase codex.exe, POSIX codex, and full path variants
    for variant in (
        "codex.exe",
        "CODEX.EXE",
        r"C:\Users\demo\AppData\Local\Codex\Codex.exe",
        "/usr/local/bin/codex",
        "codex",
    ):
        assert find_codex_host_pid(
            start_pid=3000,
            get_ppid=ppids.get,
            get_image_name=lambda p, v=variant: v if p == 1000 else "python.exe",
        ) == 1000

    # Decoy image names that merely contain "codex" must NOT match
    for decoy in ("my_codex.exe", "codex_runner.exe", "codex-mcp-client.exe", "notcodex", ""):
        assert find_codex_host_pid(
            start_pid=3000,
            get_ppid=ppids.get,
            get_image_name=lambda p, d=decoy: d if p == 1000 else "python.exe",
        ) is None


def test_find_codex_host_pid_depth_cycles_invalid_and_exceptions() -> None:
    chain = {100 + i: 100 + i + 1 for i in range(13)}
    assert find_codex_host_pid(
        start_pid=100,
        get_ppid=chain.get,
        get_image_name=lambda p: "codex.exe" if p == 112 else "python.exe",
        max_depth=12,
    ) == 112
    assert find_codex_host_pid(
        start_pid=100,
        get_ppid=chain.get,
        get_image_name=lambda p: "codex.exe" if p == 113 else "python.exe",
        max_depth=12,
    ) is None

    # Cycle never loops
    cyc = {500: 501, 501: 500}
    assert find_codex_host_pid(start_pid=500, get_ppid=cyc.get, get_image_name=lambda _p: "python.exe") is None

    # Invalid start_pid values
    for bad in (0, -5, True, False):
        assert find_codex_host_pid(start_pid=bad, get_ppid=chain.get, get_image_name=lambda _p: "codex.exe") is None  # type: ignore[arg-type]

    # Exceptions inside callbacks never raise
    def _boom(_pid: int):
        raise RuntimeError("probe boom")

    assert find_codex_host_pid(start_pid=200, get_ppid=_boom, get_image_name=lambda _p: "python.exe") is None
    assert find_codex_host_pid(start_pid=200, get_ppid=lambda _p: None, get_image_name=_boom) is None


def test_find_codex_session_env_pid_server_pid_and_no_secret_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Ensure auth.json with sentinel secret in CODEX_HOME is never read or returned
    fake_codex_home = tmp_path / "codex_home"
    fake_codex_home.mkdir()
    secret_marker = "SECRET_OAUTH_TOKEN_MUST_NEVER_BE_READ"
    (fake_codex_home / "auth.json").write_text(json.dumps({"access_token": secret_marker}), encoding="utf-8")
    monkeypatch.setenv("CODEX_HOME", str(fake_codex_home))
    monkeypatch.delenv("CODEX_THREAD_ID", raising=False)

    # 1. Nothing detected and no explicit server_pid -> None
    assert find_codex_session(
        start_pid=2000,
        get_ppid=lambda _p: None,
        get_image_name=lambda _p: "python.exe",
    ) is None

    # 2. Ancestor codex.exe detected (no CODEX_THREAD_ID, as in Codex stdio MCP)
    res_pid = find_codex_session(
        start_pid=2000,
        server_pid=8888,
        get_ppid={2000: 1500}.get,
        get_image_name={2000: "python.exe", 1500: "Codex.exe"}.get,
    )
    assert res_pid == {
        "host": "codex",
        "session_id": "codex-srv-8888",
        "pid": 1500,
        "server_pid": 8888,
        "thread_id": None,
        "cwd": None,
        "title": "Codex (pid 1500)",
    }

    # 3. Explicit server_pid only (no codex.exe ancestor, no CODEX_THREAD_ID) -> still non-None
    res_srv = find_codex_session(
        start_pid=2000,
        server_pid=7777,
        get_ppid=lambda _p: None,
        get_image_name=lambda _p: "python.exe",
    )
    assert res_srv == {
        "host": "codex",
        "session_id": "codex-srv-7777",
        "pid": None,
        "server_pid": 7777,
        "thread_id": None,
        "cwd": None,
        "title": "Codex",
    }

    # 4. Valid CODEX_THREAD_ID (e.g. shell CLI command under Codex)
    monkeypatch.setenv("CODEX_THREAD_ID", "thread-2026-abc123")
    res_env = find_codex_session(server_pid=9001)
    assert res_env == {
        "host": "codex",
        "session_id": "thread-2026-abc123",
        "pid": None,
        "server_pid": 9001,
        "thread_id": "thread-2026-abc123",
        "cwd": None,
        "title": "Codex",
    }
    assert secret_marker not in json.dumps(res_env)

    # 5. Unsafe CODEX_THREAD_ID is rejected via _is_safe_session_id
    assert claude_origin._is_safe_session_id("bad\x00id") is False
    for bad_tid in ("../escape", "a/b", "a\\b", "wild*", "..", "."):
        monkeypatch.setenv("CODEX_THREAD_ID", bad_tid)
        res_bad = find_codex_session(
            start_pid=2000,
            get_ppid=lambda _p: None,
            get_image_name=lambda _p: "python.exe",
        )
        assert res_bad is None


def test_find_host_origin_modes_claude_codex_and_auto(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clear_title_cache()
    cfg = tmp_path / "claude"
    _write_claude_session(cfg, 1000, "claude-sess-001", title="Claude Chat")
    monkeypatch.delenv("CODEX_THREAD_ID", raising=False)
    monkeypatch.delenv("CLAUDE_PID", raising=False)
    monkeypatch.delenv("CLAUDE_CODE_SESSION_ID", raising=False)

    # 1. host_client="codex" (and "gpt" alias): guaranteed non-None with codex-srv-<pid>, ignores Claude
    for mode in ("codex", "gpt"):
        origin = find_host_origin(
            host_client=mode,
            start_pid=2000,
            server_pid=6123,
            config_dir=cfg,
            get_ppid={2000: 1000}.get,
            get_image_name={2000: "python.exe", 1000: "claude.exe"}.get,
        )
        assert origin == {
            "host": "codex",
            "session_id": "codex-srv-6123",
            "pid": None,
            "server_pid": 6123,
            "thread_id": None,
            "cwd": None,
            "title": "Codex",
        }

    # 2. host_client="claude": returns Claude origin + title, preserves find_claude_session shape
    cl_origin = find_host_origin(
        host_client="claude",
        start_pid=2000,
        config_dir=cfg,
        get_ppid={2000: 1000}.get,
    )
    assert cl_origin == {
        "host": "claude",
        "session_id": "claude-sess-001",
        "pid": 1000,
        "cwd": "D:/work/demo",
        "entrypoint": "claude-vscode",
        "name": "demo",
        "title": "Claude Chat",
    }
    # Existing find_claude_session remains 100% unchanged (no "host" or "title" injected)
    raw_cl = find_claude_session(start_pid=2000, config_dir=cfg, get_ppid={2000: 1000}.get)
    assert raw_cl is not None and "host" not in raw_cl and "title" not in raw_cl

    # host_client="claude" returns None even if CODEX_THREAD_ID is set when no Claude session matches
    monkeypatch.setenv("CODEX_THREAD_ID", "codex-thread-xyz")
    assert find_host_origin(
        host_client="claude",
        start_pid=9999,
        config_dir=cfg,
        get_ppid=lambda _p: None,
    ) is None

    # 3. host_client="auto": checks Claude first even when CODEX_THREAD_ID is set
    auto_claude = find_host_origin(
        host_client="auto",
        start_pid=2000,
        config_dir=cfg,
        get_ppid={2000: 1000}.get,
    )
    assert auto_claude is not None and auto_claude["host"] == "claude"
    assert auto_claude["session_id"] == "claude-sess-001"

    # auto falls back to CODEX_THREAD_ID when no Claude session exists
    auto_tid = find_host_origin(
        host_client="auto",
        start_pid=9999,
        server_pid=5555,
        config_dir=cfg,
        get_ppid=lambda _p: None,
        get_image_name=lambda _p: "python.exe",
    )
    assert auto_tid is not None and auto_tid["host"] == "codex"
    assert auto_tid["session_id"] == "codex-thread-xyz"
    assert auto_tid["thread_id"] == "codex-thread-xyz"

    # auto falls back to codex.exe ancestor PID when neither Claude nor CODEX_THREAD_ID exists
    monkeypatch.delenv("CODEX_THREAD_ID", raising=False)
    auto_pid = find_host_origin(
        host_client="auto",
        start_pid=4000,
        server_pid=4000,
        config_dir=cfg,
        get_ppid={4000: 3000}.get,
        get_image_name={4000: "python.exe", 3000: "codex.exe"}.get,
    )
    assert auto_pid == {
        "host": "codex",
        "session_id": "codex-srv-4000",
        "pid": 3000,
        "server_pid": 4000,
        "thread_id": None,
        "cwd": None,
        "title": "Codex (pid 3000)",
    }

    # auto returns None when neither Claude nor Codex is detected (even if server_pid is provided)
    assert find_host_origin(
        host_client="auto",
        start_pid=9999,
        server_pid=9999,
        config_dir=cfg,
        get_ppid=lambda _p: None,
        get_image_name=lambda _p: "python.exe",
    ) is None


# ------------------------------------------------------------------------------ digest dual-host bucket & origin tests

def test_digest_bucket_keys_labels_and_fallback_notes() -> None:
    assert CODEX_BUCKET_PREFIX == "codex:"
    # Claude raw keys preserved verbatim
    assert digest_bucket_key("sess-alpha") == "sess-alpha"
    assert digest_bucket_key("sess-alpha", host="claude") == "sess-alpha"
    # Codex keys prefixed cleanly without double-prefixing
    assert digest_bucket_key("codex-srv-1234", host="codex") == "codex:codex-srv-1234"
    assert digest_bucket_key("codex-srv-1234", host="gpt") == "codex:codex-srv-1234"
    assert digest_bucket_key("codex:codex-srv-1234", host="codex") == "codex:codex-srv-1234"
    assert digest_bucket_key("codex:codex-srv-1234") == "codex:codex-srv-1234"
    # Empty / reserved keys -> ALL_SCOPE_KEY
    for empty_or_reserved in (None, "", "   ", ALL_SCOPE_KEY, "_watermarks", "_seen_attempts"):
        assert digest_bucket_key(empty_or_reserved, host="codex") == ALL_SCOPE_KEY

    # Scope labels
    assert digest_scope_label(ALL_SCOPE_KEY) == "all"
    assert digest_scope_label("0123456789abcdef") == "session:0123456789ab"
    assert digest_scope_label("codex:codex-srv-12345") == "codex:codex-srv-12345"

    # Fallback notes keep Claude wording untouched and host-neutral for Codex
    assert digest_fallback_note(None) == "no Claude session detected"
    assert digest_fallback_note("claude") == "no Claude session detected"
    assert digest_fallback_note("codex") == "no host session detected"


def test_digest_origin_fallback_matching_and_bucket_isolation(tmp_path: Path) -> None:
    claude_st = {"claude_session": {"session_id": "shared-id", "title": "Claude Chat"}}
    codex_st = {
        "claude_session": None,
        "host_client": "codex",
        "origin_session": {"host": "codex", "session_id": "shared-id", "title": "Codex (pid 42)"},
    }
    codex_idx_only = {
        "origin_session": {"host": "codex", "session_id": "codex-srv-777", "title": "Codex"},
    }
    codex_host_from_top = {
        "host_client": "codex",
        "origin_session": {"session_id": "codex-srv-888"},
    }
    orphan_st = {"status": "SUCCESS"}

    assert extract_job_origin(claude_st) == {"host": "claude", "session_id": "shared-id", "title": "Claude Chat"}
    assert extract_job_origin(codex_st) == {"host": "codex", "session_id": "shared-id", "title": "Codex (pid 42)"}
    assert extract_job_origin({}, codex_idx_only) == {"host": "codex", "session_id": "codex-srv-777", "title": "Codex"}
    assert extract_job_origin(codex_host_from_top) == {"host": "codex", "session_id": "codex-srv-888", "title": None}
    assert extract_job_origin(orphan_st) is None

    # Same raw session_id on Claude vs Codex maps to distinct buckets and NEVER cross-matches
    assert job_origin_bucket_key(claude_st) == "shared-id"
    assert job_origin_bucket_key(codex_st) == "codex:shared-id"
    assert job_matches_session(claude_st, "shared-id", host="claude") is True
    assert job_matches_session(claude_st, "shared-id", host="codex") is False
    assert job_matches_session(codex_st, "shared-id", host="codex") is True
    assert job_matches_session(codex_st, "codex:shared-id") is True
    assert job_matches_session(codex_st, "shared-id", host="claude") is False
    assert job_matches_session({}, "codex-srv-777", index_entry=codex_idx_only, host="codex") is True
    assert job_matches_session(orphan_st, "shared-id", host="codex") is False

    # Cursor buckets in digest_seen.json stay cleanly isolated across Claude, Codex instances, and _all
    sf = tmp_path / "digest_seen.json"
    lf = tmp_path / "digest_seen.lock"
    cl_key = digest_bucket_key("shared-id", host="claude")
    cx1_key = digest_bucket_key("codex-srv-100", host="codex")
    cx2_key = digest_bucket_key("codex-srv-200", host="codex")

    mark_digest_seen(sf, lf, cl_key, ["wf_20261225_010000_000001", "wf_20261225_010001_000002"], max_per_key=1)
    mark_digest_seen(
        sf, lf, cx1_key,
        ["wf_20261225_020000_000003", "wf_20261225_020001_000004"],
        attempt_by_job={"wf_20261225_020001_000004": 2},
    )
    mark_digest_seen(sf, lf, cx2_key, ["wf_20261225_030000_000005"])
    mark_digest_seen(sf, lf, ALL_SCOPE_KEY, ["wf_20261225_010000_000001"])

    seen = read_digest_seen(sf)
    wms = read_digest_watermarks(sf)
    atts = read_digest_seen_attempts(sf)

    assert set(seen.keys()) == {cl_key, cx1_key, cx2_key, ALL_SCOPE_KEY}
    assert seen[cl_key] == ["wf_20261225_010001_000002"]
    assert wms[cl_key] == "wf_20261225_010000_000001"
    assert cx1_key not in wms
    assert seen[cx1_key] == ["wf_20261225_020000_000003"]
    assert atts[cx1_key] == {"wf_20261225_020001_000004": 2}
    assert seen[cx2_key] == ["wf_20261225_030000_000005"]

    assert is_job_seen("wf_20261225_020000_000003", set(seen[cx1_key]), wms.get(cx1_key)) is True
    assert is_job_seen("wf_20261225_020000_000003", set(seen[cx2_key]), wms.get(cx2_key)) is False
    assert is_job_seen(
        "wf_20261225_020001_000004", set(seen[cx1_key]), wms.get(cx1_key),
        attempt=2, seen_attempts=atts.get(cx1_key),
    ) is True
    assert is_job_seen(
        "wf_20261225_020001_000004", set(seen[cx1_key]), wms.get(cx1_key),
        attempt=3, seen_attempts=atts.get(cx1_key),
    ) is False

    # Guard against corrupting reserved metadata keys
    with pytest.raises(ValueError):
        mark_digest_seen(sf, lf, "_watermarks", ["wf_20261225_040000_000006"])
    with pytest.raises(ValueError):
        mark_digest_seen(sf, lf, "_seen_attempts", ["wf_20261225_040000_000006"])


# ------------------------------------------------------------------------------ server_registry dual-host tests

class _FakeClock:
    def __init__(self, start: float = 1_766_000_000.0) -> None:
        self.now = float(start)

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> float:
        self.now += float(seconds)
        return self.now


def test_outdated_hint_for_host() -> None:
    from ztc_workfusion.server_registry import (
        OUTDATED_CODEX_SERVER_HINT,
        OUTDATED_SERVER_HINT,
        outdated_hint_for_host,
    )

    assert outdated_hint_for_host("codex") == "restart Codex or open a new Codex thread"
    assert outdated_hint_for_host("CODEX") == OUTDATED_CODEX_SERVER_HINT
    assert outdated_hint_for_host("gpt") == OUTDATED_CODEX_SERVER_HINT
    assert outdated_hint_for_host("claude") == "reconnect /mcp in that conversation"
    assert outdated_hint_for_host("CLAUDE") == OUTDATED_SERVER_HINT
    assert outdated_hint_for_host(None) == OUTDATED_SERVER_HINT
    assert outdated_hint_for_host("") == OUTDATED_SERVER_HINT


def test_server_heartbeat_codex_and_detect_origin_fn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ztc_workfusion.server_registry import ServerHeartbeat

    monkeypatch.delenv("CODEX_THREAD_ID", raising=False)
    clock = _FakeClock()
    sdir = tmp_path / "servers"

    # 1. Default Codex heartbeat (no detect_origin_fn): persists additive host_client & origin_session_*
    # while keeping claude_session_id / claude_session_title as None for panel compatibility.
    monkeypatch.setattr(claude_origin, "find_codex_host_pid", lambda *a, **kw: 1234)
    hb_auto = ServerHeartbeat(
        sdir,
        version="1.7.0",
        pid=4040,
        parent_pid=1234,
        host_client="codex",
        now_fn=clock,
        pid_alive_fn=lambda _p: True,
    )
    res0 = hb_auto.start()
    assert res0 is not None
    disk0 = json.loads(hb_auto.path.read_text(encoding="utf-8"))
    assert disk0["host_client"] == "codex"
    assert disk0["origin_session_id"] == "codex-srv-4040"
    assert disk0["origin_session_title"] == "Codex (pid 1234)"
    assert disk0["claude_session_id"] is None
    assert disk0["claude_session_title"] is None
    assert hb_auto.remove() is True

    # 2. Custom detect_origin_fn transitions (title update, transient None miss, error, switch)
    events: list[Optional[dict] | Exception] = [
        {"host": "codex", "session_id": "codex-srv-5050", "title": "Codex (pid 900)"},
        {"host": "codex", "session_id": "codex-srv-5050", "title": None},  # preserve title on same session
        RuntimeError("transient probe error"),  # preserve everything on error
        {"host": "codex", "session_id": "codex-srv-5050", "title": "Codex Desktop"},
        {"host": "codex", "session_id": "thread-next", "title": None},  # new session drops old title
    ]
    idx = {"i": 0}

    def _detect_origin() -> Optional[dict]:
        item = events[idx["i"]]
        idx["i"] += 1
        if isinstance(item, Exception):
            raise item
        return item

    hb_custom = ServerHeartbeat(
        sdir,
        version="1.7.0",
        pid=5050,
        parent_pid=900,
        host_client="codex",
        detect_origin_fn=_detect_origin,
        now_fn=clock,
        pid_alive_fn=lambda _p: True,
    )
    hb_custom.start()
    d = json.loads(hb_custom.path.read_text(encoding="utf-8"))
    assert d["origin_session_id"] == "codex-srv-5050"
    assert d["origin_session_title"] == "Codex (pid 900)"
    assert d["claude_session_id"] is None and d["claude_session_title"] is None

    for exp_sid, exp_title in (
        ("codex-srv-5050", "Codex (pid 900)"),
        ("codex-srv-5050", "Codex (pid 900)"),
        ("codex-srv-5050", "Codex Desktop"),
        ("thread-next", None),
    ):
        clock.advance(30.0)
        hb_custom.refresh()
        cur = json.loads(hb_custom.path.read_text(encoding="utf-8"))
        assert cur["host_client"] == "codex"
        assert cur["origin_session_id"] == exp_sid
        assert cur["origin_session_title"] == exp_title
        assert cur["claude_session_id"] is None and cur["claude_session_title"] is None
    assert hb_custom.remove() is True

    # 3. Claude heartbeat with detect_origin_fn preserves exact 11-key disk format (Option A)
    hb_claude = ServerHeartbeat(
        sdir,
        version="1.7.0",
        pid=6060,
        parent_pid=100,
        host_client="claude",
        detect_origin_fn=lambda: {"host": "claude", "session_id": "cl-1", "title": "Claude Thread"},
        now_fn=clock,
        pid_alive_fn=lambda _p: True,
    )
    hb_claude.start()
    cl_disk = json.loads(hb_claude.path.read_text(encoding="utf-8"))
    assert cl_disk["claude_session_id"] == "cl-1"
    assert cl_disk["claude_session_title"] == "Claude Thread"
    assert "host_client" not in cl_disk
    assert "origin_session_id" not in cl_disk
    assert "origin_session_title" not in cl_disk
    assert hb_claude.remove() is True


def test_list_servers_and_format_table_dual_host_and_claude_backward_compat(tmp_path: Path) -> None:
    from ztc_workfusion.server_registry import (
        OUTDATED_CODEX_SERVER_HINT,
        OUTDATED_SERVER_HINT,
        ServerHeartbeat,
        format_servers,
        format_servers_table,
        list_servers,
    )

    clock = _FakeClock()
    state_dir = tmp_path / "state"
    sdir = state_dir / "servers"
    init_file = tmp_path / "src" / "ztc_workfusion" / "__init__.py"
    init_file.parent.mkdir(parents=True)
    init_file.write_text('__version__ = "1.7.0"\n', encoding="utf-8")

    live = {3001, 3002, 3003}
    # 1. Outdated Claude server (11-key format)
    hb_cl = ServerHeartbeat(
        sdir, version="1.6.3", pid=3001, parent_pid=10, host_client="claude",
        now_fn=clock, detect_session_fn=lambda: ("cl-sess", "Claude Research"),
        pid_alive_fn=lambda p: p in live,
    )
    hb_cl.start()

    # Claude-only table stays 100% identical to v1.6.3 format (no HOST column, CLAUDE SESSION header)
    cl_only_info = list_servers(sdir, state_dir=state_dir, now_fn=clock, pid_alive_fn=lambda p: p in live)
    assert len(cl_only_info["servers"]) == 1
    cl_row = cl_only_info["servers"][0]
    assert cl_row["host_client"] == "claude"
    assert cl_row["origin_session_id"] == "cl-sess"
    assert cl_row["origin_session_title"] == "Claude Research"
    assert cl_row["hint"] == OUTDATED_SERVER_HINT
    cl_tbl = format_servers_table(cl_only_info)
    assert "CLAUDE SESSION" in cl_tbl
    assert "HOST" not in cl_tbl
    assert OUTDATED_SERVER_HINT in cl_tbl

    # 2. Add outdated Codex server + up-to-date Codex server
    clock.advance(5.0)
    hb_cx_old = ServerHeartbeat(
        sdir, version="1.6.3", pid=3002, parent_pid=20, host_client="codex",
        now_fn=clock,
        detect_origin_fn=lambda: {"host": "codex", "session_id": "codex-srv-3002", "title": "Codex (pid 20)"},
        pid_alive_fn=lambda p: p in live,
    )
    hb_cx_old.start()

    clock.advance(5.0)
    hb_cx_new = ServerHeartbeat(
        sdir, version="1.7.0", pid=3003, parent_pid=30, host_client="codex",
        now_fn=clock,
        detect_origin_fn=lambda: {"host": "codex", "session_id": "codex-srv-3003", "title": "Codex (pid 30)"},
        pid_alive_fn=lambda p: p in live,
    )
    hb_cx_new.start()

    mixed_info = list_servers(sdir, state_dir=state_dir, now_fn=clock, pid_alive_fn=lambda p: p in live)
    assert mixed_info["live_count"] == 3
    assert mixed_info["outdated_count"] == 2
    by_pid = {r["pid"]: r for r in mixed_info["servers"]}

    assert by_pid[3001]["host_client"] == "claude"
    assert by_pid[3001]["hint"] == OUTDATED_SERVER_HINT
    assert by_pid[3002]["host_client"] == "codex"
    assert by_pid[3002]["claude_session_id"] is None
    assert by_pid[3002]["origin_session_id"] == "codex-srv-3002"
    assert by_pid[3002]["origin_session_title"] == "Codex (pid 20)"
    assert by_pid[3002]["outdated"] is True
    assert by_pid[3002]["hint"] == OUTDATED_CODEX_SERVER_HINT
    assert by_pid[3003]["host_client"] == "codex"
    assert by_pid[3003]["outdated"] is False
    assert by_pid[3003]["hint"] is None

    mixed_tbl = format_servers(mixed_info)
    assert mixed_tbl == format_servers_table(mixed_info)
    assert "HOST" in mixed_tbl and "SESSION" in mixed_tbl and "CLAUDE SESSION" not in mixed_tbl
    line_cl = next(ln for ln in mixed_tbl.splitlines() if ln.startswith("3001"))
    line_cx_old = next(ln for ln in mixed_tbl.splitlines() if ln.startswith("3002"))
    line_cx_new = next(ln for ln in mixed_tbl.splitlines() if ln.startswith("3003"))
    assert "claude" in line_cl and "Claude Research" in line_cl and OUTDATED_SERVER_HINT in line_cl
    assert "codex" in line_cx_old and "Codex (pid 20)" in line_cx_old and OUTDATED_CODEX_SERVER_HINT in line_cx_old
    assert "codex" in line_cx_new and "Codex (pid 30)" in line_cx_new and OUTDATED_CODEX_SERVER_HINT not in line_cx_new


@pytest.mark.skipif(os.name != "nt", reason="Windows Toolhelp32 snapshot smoke check")
def test_windows_process_snapshot_and_codex_host_probe() -> None:
    snap = claude_origin._windows_process_snapshot()
    me = os.getpid()
    assert me in snap
    ppid, exe = snap[me]
    assert ppid == os.getppid()
    assert isinstance(exe, str) and len(exe) > 0
    # Must run safely without raising regardless of parent process
    res = find_codex_host_pid()
    assert res is None or (isinstance(res, int) and res > 0)
