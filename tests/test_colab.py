"""Comprehensive fake-CLI unit and integration tests for Colab GPU backend (v1.1.0)."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Optional

import pytest

from tests.fake_colab import FakeJupyterServer, _load_state, _save_state, make_fake_ssh_builder
from ztc_workfusion import cli as wf_cli
from ztc_workfusion import colab
from ztc_workfusion.agy_runner import build_prompt_document
from ztc_workfusion.config import (
    DEFAULT_COLAB_ALLOWED,
    DEFAULT_COLAB_BUDGET_CU,
    DEFAULT_COLAB_DAILY_CU,
    DEFAULT_COLAB_IDLE_MIN,
    DEFAULT_COLAB_MAX_RUNTIMES,
    DEFAULT_COLAB_POLL_SEC,
    WorkfusionConfig,
    resolve_default_colab_cli,
)
from ztc_workfusion.fsutil import FileLock, atomic_write_json, read_json
from ztc_workfusion.job_manager import JobManager
from ztc_workfusion.jobstore import JobFiles, JobStore, read_status
from ztc_workfusion.models import JobStatus
from ztc_workfusion.park import (
    build_park_resume_document,
    colab_state_key,
    poll_wait_for,
    summarize_wait_for,
    validate_park_request,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
FAKE_COLAB = REPO_ROOT / "tests" / "fake_colab.py"
FAKE_AGY = REPO_ROOT / "tests" / "fake_agy.py"


def _make_cfg(
    tmp_path: Path,
    *,
    fake_state: Optional[Path] = None,
    cli_config: Optional[Path] = None,
    **overrides: Any,
) -> tuple[WorkfusionConfig, Path, Path]:
    ws = tmp_path / "ws"
    ws.mkdir(parents=True, exist_ok=True)
    fstate = fake_state or (tmp_path / "fake_colab_state.json")
    ccfg = cli_config or (tmp_path / "colab_cli_sessions.json")
    if not fstate.exists():
        _save_state(fstate, _load_state(fstate))
    defaults: dict[str, Any] = dict(
        agy_bin=sys.executable,
        agy_command_prefix=(sys.executable, str(FAKE_AGY)),
        python_exe=sys.executable,
        allowed_ssh_hosts=("gpu-box", "board-box"),
        default_ssh_hosts=("gpu-box",),
        state_dir=tmp_path / "state",
        default_workspace=str(ws),
        max_return_bytes=8192,
        verify_remote=False,
        agy_mcp_config=tmp_path / "mcp_config.json",
        colab_cli=sys.executable,
        colab_command_prefix=(sys.executable, str(FAKE_COLAB), "--state", str(fstate)),
        colab_cli_config=ccfg,
        colab_poll_seconds=0,
        allow_loopback_colab_url=True,
    )
    defaults.update(overrides)
    return WorkfusionConfig(**defaults), fstate, ccfg


_HELD_LOCKS: list[FileLock] = []


@pytest.fixture(autouse=True)
def _release_held_runner_locks():
    yield
    while _HELD_LOCKS:
        lk = _HELD_LOCKS.pop()
        try:
            lk.release()
        except Exception:
            pass


def _job_dir(cfg: WorkfusionConfig, job_id: str) -> Path:
    return Path(cfg.default_workspace) / ".workfusion" / "jobs" / job_id


def _register_job(
    cfg: WorkfusionConfig,
    job_id: str,
    *,
    status: str = "RUNNING",
    colab_enabled: bool = True,
    budget_cu: float = 20.0,
    ssh_hosts: list[str] | None = None,
    write_scope: list[str] | None = None,
    mode: str = "WRITE",
    runner_pid: Optional[int] = None,
    parked: Optional[dict[str, Any]] = None,
) -> JobFiles:
    jdir = _job_dir(cfg, job_id)
    jf = JobFiles(jdir)
    jdir.mkdir(parents=True, exist_ok=True)
    (jdir / "artifacts").mkdir(parents=True, exist_ok=True)
    ws_list = [] if write_scope is None else list(write_scope)
    spec: dict[str, Any] = {
        "job_id": job_id,
        "title": f"Job {job_id}",
        "read_only": (mode.upper() == "READ"),
        "mode": mode,
        "ssh_hosts": ["gpu-box"] if ssh_hosts is None else list(ssh_hosts),
        "write_scope": ws_list,
        "colab": colab_enabled,
        "colab_budget_cu": budget_cu,
        "created_at": time.time(),
    }
    atomic_write_json(jf.spec, spec)
    st: dict[str, Any] = {
        "job_id": job_id,
        "title": spec["title"],
        "status": status,
        "runner_pid": os.getpid() if runner_pid is None else runner_pid,
        "created_at": time.time(),
        "started_at": time.time(),
    }
    if parked is not None:
        st["parked"] = parked
    atomic_write_json(jf.status, st)
    if runner_pid is None and status in ("RUNNING", "PARKED", "QUEUED"):
        lk = FileLock(jf.runner_lock)
        if lk.try_acquire():
            _HELD_LOCKS.append(lk)
    JobStore(cfg.jobs_index_dir).register(job_id, jdir, spec["title"], write_scope=ws_list)
    if colab_enabled:
        colab.freeze_policy_on_submit(cfg, job_id, budget_cu)
    return jf


def _ctx(cfg: WorkfusionConfig, job_id: str, *, is_worker: bool = False) -> colab.CallerContext:
    return colab.CallerContext(
        is_worker=is_worker,
        job_id=job_id,
        job_dir=_job_dir(cfg, job_id),
        state_dir=cfg.state_dir,
    )


# ---------------------------------------------------------------------------- config & security helpers


def test_config_colab_defaults_and_quota_project_hidden_from_repr(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("ZTC_WF_STATE_DIR", str(tmp_path / "st"))
    monkeypatch.setenv("ZTC_WF_COLAB_QUOTA_PROJECT", "my-secret-quota-proj-123")
    cfg = WorkfusionConfig.from_env()
    assert cfg.colab_daily_cu == DEFAULT_COLAB_DAILY_CU == 100.0
    assert cfg.colab_max_runtimes == DEFAULT_COLAB_MAX_RUNTIMES == 2
    assert cfg.colab_allowed == DEFAULT_COLAB_ALLOWED == ("T4", "L4", "G4", "A100", "H100")
    assert cfg.colab_idle_min == DEFAULT_COLAB_IDLE_MIN == 20.0
    assert cfg.colab_poll_seconds == DEFAULT_COLAB_POLL_SEC == 120
    assert cfg.colab_quota_project == "my-secret-quota-proj-123"
    assert "my-secret-quota-proj-123" not in repr(cfg)
    assert cfg.colab_public_api_headers() == {"x-goog-user-project": "my-secret-quota-proj-123"}


def test_config_colab_clamping_and_allowed_normalization(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("ZTC_WF_STATE_DIR", str(tmp_path / "st"))
    monkeypatch.setenv("ZTC_WF_COLAB_DAILY_CU", "50")
    monkeypatch.setenv("ZTC_WF_COLAB_MAX_RUNTIMES", "99")
    monkeypatch.setenv("ZTC_WF_COLAB_ALLOWED", "t4, l4, invalid_gpu, a100")
    monkeypatch.setenv("ZTC_WF_COLAB_IDLE_MIN", "0")
    monkeypatch.setenv("ZTC_WF_COLAB_POLL_SEC", "5")
    cfg = WorkfusionConfig.from_env()
    assert cfg.colab_daily_cu == 50.0
    assert cfg.colab_max_runtimes == 20
    assert cfg.colab_allowed == ("T4", "L4", "A100")
    assert cfg.colab_idle_min == 0.0
    assert cfg.colab_poll_seconds == 5


def test_resolve_default_colab_cli_excludes_cwd_and_rejects_scripts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake_cwd = tmp_path / "cwd"
    fake_cwd.mkdir()
    (fake_cwd / "colab.exe").write_bytes(b"not-real")
    (fake_cwd / "colab.cmd").write_text("@echo off\n", encoding="utf-8")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    bad_bat = bin_dir / "colab.bat"
    bad_bat.write_text("@echo off\n", encoding="utf-8")
    monkeypatch.chdir(fake_cwd)
    monkeypatch.setenv("PATH", f"{fake_cwd}{os.pathsep}{bin_dir}")
    # Even explicit .bat must be rejected (returns None)!
    assert resolve_default_colab_cli(str(bad_bat)) is None
    resolved = resolve_default_colab_cli(None)
    assert resolved is None or Path(resolved).resolve().parent != fake_cwd.resolve()


def test_redaction_fence_and_env_secret_blocking() -> None:
    raw = (
        "url=https://rt.googleusercontent.com/files/a?colab-runtime-proxy-token=FAKE-TOK-99 "
        "hdr=Bearer FAKE-BEARER-TOKEN-888888888888 "
        "custom=SUPER-SECRET-VAL"
    )
    red = colab.redact_secrets(raw, extra_secrets=("SUPER-SECRET-VAL",))
    assert "FAKE-TOK-99" not in red
    assert "FAKE-BEARER-TOKEN" not in red
    assert "SUPER-SECRET-VAL" not in red

    fence = colab.dynamic_code_fence("hello ```world```` end")
    assert len(fence) >= 5 and set(fence) == {"`"}

    san = colab.sanitize_log_tail("line1\x1b[31mred\x1b[0m\nline2\x00null\n", max_lines=10)
    assert "\x1b" not in san and "\x00" not in san and "red" in san

    assert colab.validate_env_pairs(["BATCH_SIZE=32", "LR=1e-4"]) == ["BATCH_SIZE=32", "LR=1e-4"]
    for bad in ("OPENAI_API_KEY=abc", "MY_TOKEN=xyz", "DB_PASSWORD=123", "AWS_SECRET=456", "NO_EQUALS"):
        with pytest.raises(colab.ColabPolicyError):
            colab.validate_env_pairs([bad])


def test_jupyter_http_blocks_redirects_and_disallowed_hosts(tmp_path: Path) -> None:
    with pytest.raises(colab.ColabError):
        colab.validate_runtime_url("https://evil.example.com", allow_loopback=False)
    with pytest.raises(colab.ColabError):
        colab.validate_runtime_url("http://127.0.0.1:9999", allow_loopback=False)
    assert colab.validate_runtime_url("http://127.0.0.1:9999", allow_loopback=True) == "http://127.0.0.1:9999"
    assert (
        colab.validate_runtime_url("https://abc-123.prod.colab.googleusercontent.com/", allow_loopback=False)
        == "https://abc-123.prod.colab.googleusercontent.com"
    )
    assert (
        colab.validate_runtime_url("https://8080-gpu-t4-s-demo.us-west1.prod.r.colab.dev/", allow_loopback=False)
        == "https://8080-gpu-t4-s-demo.us-west1.prod.r.colab.dev"
    )

    with FakeJupyterServer(tmp_path / "vm", expected_token="FAKE-PROXY-TOKEN-1") as srv:
        srv.redirect_location = "https://evil.example.com/steal"
        hc = colab.JupyterRuntimeHTTP(srv.base_url, "FAKE-PROXY-TOKEN-1", allow_loopback=True)
        with pytest.raises(colab.ColabError, match="302"):
            hc.get_meta("/content/x")

    # Auth fallback from header to query param on 403 without leaking token in errors.
    with FakeJupyterServer(tmp_path / "vm2", expected_token="FAKE-PROXY-TOKEN-Q") as srv:
        (tmp_path / "vm2" / "content" / "ok.txt").write_text("hi", encoding="utf-8")
        srv.require_query_token = True
        hc = colab.JupyterRuntimeHTTP(srv.base_url, "FAKE-PROXY-TOKEN-Q", allow_loopback=True)
        meta = hc.get_meta("/content/ok.txt")
        assert meta is not None and meta["size"] == 2
        assert hc._use_query_token is True


# ---------------------------------------------------------------------------- naming, registry, create/stop


def test_naming_dual_registry_and_collision_skip(tmp_path: Path) -> None:
    cfg, fstate, _ = _make_cfg(tmp_path, colab_max_runtimes=4)
    jid = "wf_20261208_120000_ab12cd"
    jf = _register_job(cfg, jid)
    ctx = _ctx(cfg, jid)

    # Pre-seed a live session colliding with wf-ab12cd-1 on server!
    st = _load_state(fstate)
    st["sessions"]["m-s-existing1"] = {"name": "wf-ab12cd-1", "endpoint": "m-s-existing1", "accelerator": "T4"}
    _save_state(fstate, st)

    r1 = colab.create_runtime(cfg, ctx, accelerator="T4")
    assert r1["session"] == "wf-ab12cd-2"
    r2 = colab.create_runtime(cfg, ctx, accelerator="L4")
    assert r2["session"] == "wf-ab12cd-3"

    global_reg = read_json(cfg.colab_runtimes_file, default={})
    assert "wf-ab12cd-2" in global_reg["runtimes"]
    assert "wf-ab12cd-3" in global_reg["runtimes"]
    mirror = read_json(jf.colab_runtimes, default={})
    assert {item["name"] for item in mirror["runtimes"]} == {"wf-ab12cd-2", "wf-ab12cd-3"}
    assert mirror["job_id"] == jid


def test_aborted_create_adopts_and_stops_unique_unmapped_endpoint(tmp_path: Path) -> None:
    cfg, fstate, _ = _make_cfg(tmp_path)
    jid = "wf_20261208_120000_dead01"
    _register_job(cfg, jid)
    st = _load_state(fstate)
    st["faults"]["new_leak_unmapped_then_fail"] = True
    st["faults"]["new_leak_count"] = 1
    _save_state(fstate, st)

    with pytest.raises(colab.ColabError, match="simulated crash"):
        colab.create_runtime(cfg, _ctx(cfg, jid), accelerator="T4")

    # The unique leaked `[?]` endpoint MUST have been adopted and stopped!
    after = _load_state(fstate)
    assert after["sessions"] == {}
    reg = read_json(cfg.colab_runtimes_file, default={})
    rec = reg["runtimes"]["wf-dead01-1"]
    assert rec["state"] == "stopped"
    assert rec["stop_reason"] == "aborted_create_adopted_unmapped"


def test_aborted_create_ambiguous_unmapped_flags_orphan_suspect_without_stopping(tmp_path: Path) -> None:
    cfg, fstate, _ = _make_cfg(tmp_path)
    jid = "wf_20261208_120000_ab0002"
    _register_job(cfg, jid)
    st = _load_state(fstate)
    st["faults"]["new_leak_unmapped_then_fail"] = True
    st["faults"]["new_leak_count"] = 2
    _save_state(fstate, st)

    with pytest.raises(colab.ColabError):
        colab.create_runtime(cfg, _ctx(cfg, jid), accelerator="T4")

    after = _load_state(fstate)
    assert len(after["sessions"]) == 2  # refused to guess & stop user's potential runtime!
    reg = read_json(cfg.colab_runtimes_file, default={})
    assert reg["runtimes"]["wf-ab0002-1"]["state"] == "orphan_suspect"


def test_stop_endpoint_fallback_and_stop_pending_when_still_live(tmp_path: Path) -> None:
    cfg, fstate, _ = _make_cfg(tmp_path)
    jid = "wf_20261208_120000_570001"
    _register_job(cfg, jid)
    ctx = _ctx(cfg, jid)
    r1 = colab.create_runtime(cfg, ctx, accelerator="T4")
    nm = r1["session"]

    # Force stop-by-name to return "not found" -> must succeed via endpoint fallback!
    st = _load_state(fstate)
    st["faults"]["stop_fail_by_name_only"] = True
    _save_state(fstate, st)
    res = colab.stop_runtime(cfg, ctx, nm)
    assert res["confirmed_gone"] is True
    assert _load_state(fstate)["sessions"] == {}

    # Now create another and force server to ignore stop -> must mark stop_pending (NOT stopped)!
    st = _load_state(fstate)
    st["faults"] = {}
    _save_state(fstate, st)
    r2 = colab.create_runtime(cfg, ctx, accelerator="T4")
    st = _load_state(fstate)
    st["faults"]["stop_leave_alive"] = True
    _save_state(fstate, st)
    res2 = colab.stop_runtime(cfg, ctx, r2["session"])
    assert res2["confirmed_gone"] is False
    reg = read_json(cfg.colab_runtimes_file, default={})
    assert reg["runtimes"][r2["session"]]["state"] == "stop_pending"


def test_closed_job_tombstone_rejects_new_runtime(tmp_path: Path) -> None:
    cfg, _, _ = _make_cfg(tmp_path)
    jid = "wf_20261208_120000_700001"
    _register_job(cfg, jid)
    colab.reap_job_runtimes(cfg, jid, reason="cancelled", close_job=True)
    with pytest.raises(colab.ColabPolicyError, match="closed|terminal|cancelled"):
        colab.create_runtime(cfg, _ctx(cfg, jid), accelerator="T4")


# ---------------------------------------------------------------------------- budget & spend accounting


def test_budget_refusals_and_80pct_soft_warning(tmp_path: Path) -> None:
    cfg, fstate, _ = _make_cfg(
        tmp_path,
        colab_allowed=("T4", "L4"),
        colab_max_runtimes=1,
        colab_daily_cu=10.0,
    )
    jid = "wf_20261208_120000_b0d001"
    _register_job(cfg, jid, budget_cu=20.0)
    ctx = _ctx(cfg, jid)

    # Disallowed accelerator
    with pytest.raises(colab.ColabPolicyError, match="not allowed"):
        colab.create_runtime(cfg, ctx, accelerator="H100")

    # Min balance floor refusal
    st = _load_state(fstate)
    st["balance_cu"] = 0.02
    _save_state(fstate, st)
    with pytest.raises(colab.ColabPolicyError, match="balance"):
        colab.create_runtime(cfg, ctx, accelerator="T4")

    # Restore balance and create 1 runtime -> max_runtimes=1 refuses 2nd
    st["balance_cu"] = 100.0
    _save_state(fstate, st)
    r1 = colab.create_runtime(cfg, ctx, accelerator="T4")
    with pytest.raises(colab.ColabPolicyError, match="concurrent|Max"):
        colab.create_runtime(cfg, ctx, accelerator="T4")
    colab.stop_runtime(cfg, ctx, r1["session"])

    # Per-job min-window refusal (19.99 / 20.00 spent -> cannot admit 5 min of L4)
    reg = read_json(cfg.colab_runtimes_file, default={})
    reg["job_cu"][jid] = 19.99
    atomic_write_json(cfg.colab_runtimes_file, reg)
    with pytest.raises(colab.ColabPolicyError, match="budget"):
        colab.create_runtime(cfg, ctx, accelerator="L4")

    # 80% soft warning (16.5 / 20.0 spent -> allows T4 with warning)
    reg["job_cu"][jid] = 16.5
    atomic_write_json(cfg.colab_runtimes_file, reg)
    r2 = colab.create_runtime(cfg, ctx, accelerator="T4")
    assert any("80%" in w or "budget" in w.lower() for w in r2.get("budget_warnings", []))
    colab.stop_runtime(cfg, ctx, r2["session"])

    # Global daily cap refusal
    day = colab.utc_day_key(time.time())
    reg = read_json(cfg.colab_runtimes_file, default={})
    reg["job_cu"][jid] = 0.0
    reg["daily_cu"][day] = 9.99
    atomic_write_json(cfg.colab_runtimes_file, reg)
    with pytest.raises(colab.ColabPolicyError, match="daily"):
        colab.create_runtime(cfg, ctx, accelerator="T4")


def test_cross_midnight_accrual_balance_drop_floor_and_single_runtime_calibration(tmp_path: Path) -> None:
    # Two instants straddling UTC midnight: 2026-12-08T23:30:00Z -> 2026-12-09T00:30:00Z
    t0 = 1796772600.0  # verify exact UTC split
    d0 = colab.utc_day_key(t0)
    t1 = t0 + 3600.0
    d1 = colab.utc_day_key(t1)
    assert d0 != d1

    cfg, fstate, _ = _make_cfg(tmp_path, colab_max_runtimes=3)
    jid = "wf_20261208_120000_a1d001"
    _register_job(cfg, jid, budget_cu=50.0)
    now_box = [t0]

    # Add a manual user runtime BEFORE ours -> calibration MUST NOT absorb manual runtime's rate!
    st = _load_state(fstate)
    st["balance_cu"] = 1000.0
    st["sessions"]["m-s-manual01"] = {"name": "my-notebook", "endpoint": "m-s-manual01", "accelerator": "A100", "rate": 11.77}
    _save_state(fstate, st)

    r1 = colab.create_runtime(cfg, _ctx(cfg, jid), accelerator="T4", now_fn=lambda: now_box[0])
    # Because active_assignments == 2 (manual + ours), rate must stay fallback (NOT 13.73)!
    assert r1["rate_cu_h"] == pytest.approx(1.96) and r1["rate_source"] == "usage_delta"
    assert r1["rate_cu_h"] < 5.0

    # Advance 1 hour across midnight and stop
    now_box[0] = t1
    colab.stop_runtime(cfg, _ctx(cfg, jid), r1["session"], now_fn=lambda: now_box[0])
    reg = read_json(cfg.colab_runtimes_file, default={})
    assert reg["daily_cu"][d0] > 0 and reg["daily_cu"][d1] > 0
    assert reg["daily_cu"][d0] + reg["daily_cu"][d1] == pytest.approx(r1["rate_cu_h"], rel=0.02)

    # Balance-drop daily floor: if real balance dropped by 25 CU on d1, effective daily spent >= 25.
    reg["daily_balance_start"][d1] = 1000.0
    eff = colab.effective_daily_spent_unlocked(reg, t1, current_balance=975.0)
    assert eff >= 25.0


# ---------------------------------------------------------------------------- ownership & frozen policy


def test_ownership_isolation_and_ancestry_forced_worker_mode(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg, fstate, _ = _make_cfg(tmp_path, colab_max_runtimes=4, colab_allowed=("T4",))
    j1 = "wf_20261208_120000_0a0001"
    j2 = "wf_20261208_120000_0a0002"
    _register_job(cfg, j1, runner_pid=os.getpid(), budget_cu=20.0)
    _register_job(cfg, j2, runner_pid=535353, budget_cu=20.0)

    r1 = colab.create_runtime(cfg, _ctx(cfg, j1), accelerator="T4")

    # Worker from j2 cannot stop or exec on j1's runtime
    with pytest.raises(colab.ColabPolicyError):
        colab.stop_runtime(cfg, _ctx(cfg, j2, is_worker=True), r1["session"])
    with pytest.raises(colab.ColabPolicyError):
        colab.exec_on_runtime(cfg, _ctx(cfg, j2, is_worker=True), r1["session"], code="print(1)")
    # Cannot target non-wf- session
    with pytest.raises(colab.ColabPolicyError):
        colab.stop_runtime(cfg, _ctx(cfg, j1, is_worker=True), "manual-notebook")

    # Process ancestry binds caller to j1 even if caller spoofs `--job-id j2` and env vars!
    monkeypatch.delenv("ZTC_WF_JOB_ID", raising=False)
    monkeypatch.setenv("ZTC_WF_COLAB_ALLOWED", "T4,H100")
    monkeypatch.setenv("ZTC_WF_COLAB_DAILY_CU", "999999")
    ctx_anc = colab.resolve_caller_context(cfg, requested_job_id=j2, ancestors=[99999, os.getpid(), 1])
    assert ctx_anc.is_worker is True
    assert ctx_anc.via_ancestry is True
    assert ctx_anc.job_id == j1  # spoofed j2 ignored!

    # Frozen policy prevents worker from overriding allowed accelerators via inflated config!
    inflated_cfg = WorkfusionConfig(**{**cfg.__dict__, "colab_allowed": ("T4", "H100"), "colab_daily_cu": 99999.0})
    with pytest.raises(colab.ColabPolicyError, match="not allowed"):
        colab.create_runtime(inflated_cfg, ctx_anc, accelerator="H100")


def test_worker_download_confined_to_job_dir_and_size_limit(tmp_path: Path) -> None:
    vm_root = tmp_path / "vm"
    (vm_root / "content").mkdir(parents=True)
    (vm_root / "content" / "small.txt").write_text("ok", encoding="utf-8")
    (vm_root / "content" / "big.bin").write_bytes(b"x" * 2048)

    with FakeJupyterServer(vm_root) as srv:
        cfg, fstate, _ = _make_cfg(tmp_path)
        st = _load_state(fstate)
        st["vm_root"] = str(vm_root)
        st["jupyter_url"] = srv.base_url
        _save_state(fstate, st)
        jid = "wf_20261208_120000_d10001"
        jf = _register_job(cfg, jid)
        wctx = _ctx(cfg, jid, is_worker=True)
        r = colab.create_runtime(cfg, wctx, accelerator="T4")

        # Outside job_dir refused for worker
        with pytest.raises(colab.ColabPolicyError, match="job_dir"):
            colab.download_from_runtime(cfg, wctx, r["session"], "/content/small.txt", tmp_path / "escape.txt")

        # Inside job_dir allowed
        out_ok = _job_dir(cfg, jid) / "artifacts" / "small.txt"
        colab.download_from_runtime(cfg, wctx, r["session"], "/content/small.txt", out_ok)
        assert out_ok.read_text(encoding="utf-8") == "ok"

        # Exceeding max_mb refused
        with pytest.raises(colab.ColabPolicyError, match="max-mb"):
            colab.download_from_runtime(cfg, wctx, r["session"], "/content/big.bin", _job_dir(cfg, jid) / "artifacts" / "big.bin", max_mb=0.001)


# ---------------------------------------------------------------------------- reaper & orphan reconcile


def test_reconcile_orphans_ignores_manual_keeps_parked_and_reaps_idle_and_budget(tmp_path: Path) -> None:
    cfg, fstate, _ = _make_cfg(tmp_path, colab_max_runtimes=6, colab_idle_min=10.0)
    t0 = time.time()
    now_box = [t0]

    j_run_idle = "wf_20261208_120000_1d1e01"
    j_run_busy = "wf_20261208_120000_b05e01"
    j_parked = "wf_20261208_120000_aa0001"
    j_term = "wf_20261208_120000_7e0001"
    j_dead = "wf_20261208_120000_dead02"
    j_over = "wf_20261208_120000_0e0001"

    _register_job(cfg, j_run_idle, status="RUNNING", budget_cu=50.0)
    _register_job(cfg, j_run_busy, status="RUNNING", budget_cu=50.0)
    _register_job(cfg, j_parked, status="PARKED", budget_cu=50.0, parked={"since": t0, "until": t0 + 7200})
    _register_job(cfg, j_term, status="RUNNING", budget_cu=50.0)
    _register_job(cfg, j_dead, status="RUNNING", budget_cu=50.0, runner_pid=99999999)
    _register_job(cfg, j_over, status="RUNNING", budget_cu=1.0)

    r_idle = colab.create_runtime(cfg, _ctx(cfg, j_run_idle), accelerator="T4", now_fn=lambda: now_box[0])
    r_busy = colab.create_runtime(cfg, _ctx(cfg, j_run_busy), accelerator="T4", now_fn=lambda: now_box[0])
    r_park = colab.create_runtime(cfg, _ctx(cfg, j_parked), accelerator="T4", now_fn=lambda: now_box[0])
    r_term = colab.create_runtime(cfg, _ctx(cfg, j_term), accelerator="T4", now_fn=lambda: now_box[0])
    r_dead = colab.create_runtime(cfg, _ctx(cfg, j_dead), accelerator="T4", now_fn=lambda: now_box[0])
    r_over = colab.create_runtime(cfg, _ctx(cfg, j_over), accelerator="T4", now_fn=lambda: now_box[0])

    # Mark j_term as FAILED without calling reap (simulates crash before reap)
    st_term = read_json(JobFiles(_job_dir(cfg, j_term)).status, default={})
    st_term["status"] = "FAILED"
    atomic_write_json(JobFiles(_job_dir(cfg, j_term)).status, st_term)

    # Seed: (1) untracked wf- orphan, (2) manual user runtime, (3) untracked `[?]` runtime
    fst = _load_state(fstate)
    fst["sessions"]["m-s-orphanwf"] = {"name": "wf-dead99-1", "endpoint": "m-s-orphanwf", "accelerator": "T4"}
    fst["sessions"]["m-s-user0001"] = {"name": "user-manual-nb", "endpoint": "m-s-user0001", "accelerator": "A100"}
    fst["sessions"]["m-s-unmapped"] = {"name": "?", "endpoint": "m-s-unmapped", "accelerator": "L4"}
    _save_state(fstate, fst)

    # Push j_over spend past 1.0 CU
    reg = read_json(cfg.colab_runtimes_file, default={})
    reg["job_cu"][j_over] = 1.05
    atomic_write_json(cfg.colab_runtimes_file, reg)

    # Advance 15 min (> idle_min=10)
    now_box[0] = t0 + 900.0

    def _busy_check(_client: colab.ColabClient, sname: str) -> Optional[bool]:
        if sname == r_busy["session"]:
            return True
        return False

    summary = colab.reconcile_and_reap(cfg, busy_check_fn=_busy_check, now_fn=lambda: now_box[0])
    live_names = {srec["name"] for srec in _load_state(fstate)["sessions"].values()}

    # Stopped: wf-dead99-1 (orphan), r_term (terminal), r_dead (owner_runner_dead), r_over (budget), r_idle (idle)
    assert "wf-dead99-1" not in live_names
    assert r_term["session"] not in live_names
    assert r_dead["session"] not in live_names
    assert r_over["session"] not in live_names
    assert r_idle["session"] not in live_names

    # Preserved: manual user runtime, untracked `[?]`, parked job runtime, busy running job runtime!
    assert "user-manual-nb" in live_names
    assert "?" in live_names
    assert r_park["session"] in live_names
    assert r_busy["session"] in live_names
    assert any(a["name"] == r_park["session"] for a in summary["active_rows"])


def test_reconcile_skips_idle_when_inflight_lease_active_and_2miss_gone(tmp_path: Path) -> None:
    cfg, fstate, _ = _make_cfg(tmp_path, colab_idle_min=5.0)
    t0 = time.time()
    jid = "wf_20261208_120000_1ea501"
    _register_job(cfg, jid, status="RUNNING", budget_cu=50.0)
    r = colab.create_runtime(cfg, _ctx(cfg, jid), accelerator="T4", now_fn=lambda: t0)

    # Active op lease protects against idle reaping even when last_activity_at is 20 min old!
    reg_old = read_json(cfg.colab_runtimes_file, default={})
    reg_old["runtimes"][r["session"]]["last_activity_at"] = t0 - 1200.0
    reg_old["runtimes"][r["session"]]["created_at"] = t0 - 1200.0
    atomic_write_json(cfg.colab_runtimes_file, reg_old)
    with colab._runtime_op_lease(cfg, r["session"], "push"):
        colab.reconcile_and_reap(cfg, busy_check_fn=lambda _c, _s: False, now_fn=lambda: t0 + 5.0)
        assert any(v["name"] == r["session"] for v in _load_state(fstate)["sessions"].values())

    # Vanish runtime on server -> 1st miss keeps active with missing_polls=1, 2nd miss marks stopped!
    fst = _load_state(fstate)
    fst["sessions"] = {}
    _save_state(fstate, fst)
    colab.reconcile_and_reap(cfg, now_fn=lambda: t0 + 10.0)
    reg1 = read_json(cfg.colab_runtimes_file, default={})
    assert reg1["runtimes"][r["session"]]["state"] == "active"
    assert reg1["runtimes"][r["session"]]["miss_count"] == 1
    colab.reconcile_and_reap(cfg, now_fn=lambda: t0 + 20.0)
    reg2 = read_json(cfg.colab_runtimes_file, default={})
    assert reg2["runtimes"][r["session"]]["state"] == "stopped"
    assert reg2["runtimes"][r["session"]]["stop_reason"] == "gone_on_server"


def test_reconcile_calls_recover_parked_fn_for_dead_parked_runner(tmp_path: Path) -> None:
    cfg, fstate, _ = _make_cfg(tmp_path)
    t0 = time.time()
    jid = "wf_20261208_120000_aa0002"
    _register_job(cfg, jid, status="PARKED", runner_pid=99999998, parked={"since": t0, "until": t0 + 3600})
    r = colab.create_runtime(cfg, _ctx(cfg, jid), accelerator="T4", now_fn=lambda: t0)

    recovered: list[str] = []
    colab.reconcile_and_reap(
        cfg,
        recover_parked_fn=lambda ids: (recovered.extend(ids) or {"recovered": ids}),
        now_fn=lambda: t0 + 60.0,
    )
    assert jid in recovered
    # Runtime stays alive while within park deadline!
    assert any(v["name"] == r["session"] for v in _load_state(fstate)["sessions"].values())

    # Past park deadline + grace with dead runner -> stopped as park_timeout_abandoned!
    colab.reconcile_and_reap(cfg, now_fn=lambda: t0 + 7200.0)
    assert _load_state(fstate)["sessions"] == {}


def test_exec_wall_timeout_interrupts_remote_kernel(tmp_path: Path) -> None:
    with FakeJupyterServer(tmp_path / "vm") as srv:
        cfg, fstate, _ = _make_cfg(tmp_path)
        st = _load_state(fstate)
        st["jupyter_url"] = srv.base_url
        _save_state(fstate, st)
        jid = "wf_20261208_120000_7a0001"
        _register_job(cfg, jid)
        r = colab.create_runtime(cfg, _ctx(cfg, jid), accelerator="T4")
        st = _load_state(fstate)
        st["exec_sleep"] = 5.0
        _save_state(fstate, st)
        res = colab.exec_on_runtime(cfg, _ctx(cfg, jid), r["session"], code="import time; time.sleep(5)", timeout=1, wall_timeout=0.5)
        assert res.timed_out is True
        assert res.returncode == 124
        assert res.interrupted is True
        assert len(srv.interrupted_kernels) == 1


# ---------------------------------------------------------------------------- park validation, polling, resume


def test_validate_park_request_colab_rules() -> None:
    base = dict(gq_root=None, park_policy="AUTO", park_count=0, conversation_id="conv-1")

    # Allowed with ssh_hosts=[] when colab_enabled=True and session is owned
    norm, err = validate_park_request(
        {
            "wait_for": [{"colab": {"session": "wf-abc123-1", "path_exists": "/content/done", "log": "/content/run.log"}}],
            "resume_prompt": "collect results",
        },
        ssh_hosts=[],
        colab_enabled=True,
        owned_colab_sessions=["wf-abc123-1"],
        **base,
    )
    assert err is None and norm is not None
    assert norm["wait_for"][0]["colab"]["session"] == "wf-abc123-1"

    # Refused when colab_enabled=False
    _, err = validate_park_request(
        {"wait_for": [{"colab": {"session": "wf-abc123-1", "path_exists": "/content/done"}}], "resume_prompt": "x"},
        ssh_hosts=["gpu-box"],
        colab_enabled=False,
        owned_colab_sessions=["wf-abc123-1"],
        **base,
    )
    assert err is not None and err[0] == "park_invalid" and "colab=True" in err[1]

    # Fail-closed when owned_colab_sessions is None or doesn't include session
    for owned in (None, [], ["wf-other1-1"]):
        _, err = validate_park_request(
            {"wait_for": [{"colab": {"session": "wf-abc123-1", "path_exists": "/content/done"}}], "resume_prompt": "x"},
            ssh_hosts=[],
            colab_enabled=True,
            owned_colab_sessions=owned,
            **base,
        )
        assert err is not None and err[0] == "park_invalid" and "owner" in err[1].lower() or (err is not None and err[0] == "park_invalid" and "owned" in err[1].lower())

    # Combining host and colab rejected; neither rejected; missing both conditions rejected
    for bad_item in (
        {"host": "gpu-box", "path_exists": "/tmp/a", "colab": {"session": "wf-abc123-1", "path_exists": "/content/a"}},
        {"path_exists": "/tmp/a"},
        {"colab": {"session": "wf-abc123-1"}},
        {"colab": {"session": "manual-nb", "path_exists": "/content/a"}},
    ):
        _, err = validate_park_request(
            {"wait_for": [bad_item], "resume_prompt": "x"},
            ssh_hosts=["gpu-box"],
            colab_enabled=True,
            owned_colab_sessions=["wf-abc123-1", "manual-nb"],
            **base,
        )
        assert err is not None


def test_poll_wait_for_colab_3state_and_dynamic_fence_resume(tmp_path: Path) -> None:
    wf_items = [
        {"host": "gpu-box", "path_exists": "/tmp/still_waiting"},
        {"colab": {"session": "wf-abc123-1", "path_exists": "/content/done", "process_gone": "train.py", "log": "/content/train.log"}},
    ]
    k_ssh = "gpu-box:path:/tmp/still_waiting"
    k_col = colab_state_key("wf-abc123-1", "/content/done", "train.py")

    def _ssh_pending(_host: str, _items: list[dict[str, Any]], _gq: Optional[str], _to: float):
        return True, {k_ssh: {"state": "pending", "done": False}}, None

    # 1. Colab pending
    res1 = poll_wait_for(
        wf_items,
        gq_root=None,
        probe_fn=_ssh_pending,
        colab_probe_fn=lambda _s, _it, _ps, _to, _n: (True, {k_col: {"state": "pending", "done": False}}, None, None),
    )
    assert res1["all_met"] is False and res1["any_failed"] is False

    # 2. Colab failed wakes IMMEDIATELY even though SSH item is still pending!
    res2 = poll_wait_for(
        wf_items,
        gq_root=None,
        probe_fn=_ssh_pending,
        colab_probe_fn=lambda _s, _it, _ps, _to, _n: (
            True,
            {k_col: {"state": "failed:process_exited_without_path", "done": True, "failed": True}},
            {"session": "wf-abc123-1", "state": "active"},
            None,
        ),
    )
    assert res2["any_failed"] is True and res2["all_met"] is False

    # 3. 5 consecutive probe errors escalate to failed
    errs: dict[str, int] = {}
    for i in range(5):
        r = poll_wait_for(
            [wf_items[1]],
            gq_root=None,
            prev_colab_errors=errs,
            colab_probe_fn=lambda _s, _it, _ps, _to, _n: (False, {}, None, "network timeout"),
            max_consec_colab_errors=5,
        )
        errs = r["colab_errors"]
        if i < 4:
            assert r["any_failed"] is False
        else:
            assert r["any_failed"] is True

    # 4. Resume document includes sanitized log tail with dynamic fence longer than backticks inside!
    doc = build_park_resume_document(
        job_id="wf_20261208_120000_abc123",
        park_count=1,
        park_resumes=0,
        since=1000.0,
        until=2000.0,
        woke_at=1500.0,
        wake_reason="colab_failed",
        wait_for=wf_items,
        states=res2["states"],
        host_errors={},
        resume_prompt="inspect failure",
        prompt_file=tmp_path / "prompt.md",
        colab_snapshots={
            "wf-abc123-1": {
                "state": "active",
                "accelerator": "T4",
                "logs": {"/content/train.log": "epoch 1 ```fence_inject``` done\nTraceback: OOM"},
            }
        },
    )
    assert "colab_failed" in doc
    assert "````" in doc
    assert "Traceback: OOM" in doc
    assert "colab:wf-abc123-1" in summarize_wait_for(wf_items, res2["states"])


def test_probe_colab_session_conditions_rest_fast_path_and_settle(tmp_path: Path) -> None:
    vm_root = tmp_path / "vm"
    (vm_root / "content").mkdir(parents=True)
    with FakeJupyterServer(vm_root) as srv:
        cfg, fstate, _ = _make_cfg(tmp_path)
        st = _load_state(fstate)
        st["jupyter_url"] = srv.base_url
        st["vm_root"] = str(vm_root)
        _save_state(fstate, st)
        jid = "wf_20261208_120000_a0b001"
        _register_job(cfg, jid)
        r = colab.create_runtime(cfg, _ctx(cfg, jid), accelerator="T4")
        sname = r["session"]

        # path_exists only -> uses REST GET ?content=0 (zero `colab exec` calls!)
        from ztc_workfusion.park import group_wait_for_by_colab
        items_path = group_wait_for_by_colab([{"colab": {"session": sname, "path_exists": "/content/done.flag"}}])[sname]
        calls_before = len(_load_state(fstate)["calls"])
        ok, st1, _, err = colab.probe_colab_session_conditions(cfg, sname, items_path)
        assert ok and err is None
        k = colab_state_key(sname, "/content/done.flag", None)
        assert st1[k]["done"] is False
        (vm_root / "content" / "done.flag").write_text("ok", encoding="utf-8")
        ok, st2, _, err = colab.probe_colab_session_conditions(cfg, sname, items_path, prev_states=st1)
        assert ok and st2[k]["done"] is True
        new_calls = _load_state(fstate)["calls"][calls_before:]
        assert not any(c and c[0] == "exec" for c in new_calls)

        # Combined (path_exists=False, process_gone=True) -> 1st poll settles (pending), 2nd poll fails!
        items_both = group_wait_for_by_colab([{"colab": {"session": sname, "path_exists": "/content/missing.flag", "process_gone": "train.py"}}])[sname]
        kb = colab_state_key(sname, "/content/missing.flag", "train.py")
        fst = _load_state(fstate)
        fst["exec_stdout_override"] = "WF_PARK_PROBE=" + json.dumps({
            "paths": {"/content/missing.flag": False},
            "procs": {kb: [False, None]},
            "logs": {},
        }) + "\n"
        _save_state(fstate, fst)
        ok, sb1, _, _ = colab.probe_colab_session_conditions(cfg, sname, items_both)
        assert ok and sb1[kb]["done"] is False and sb1[kb].get("failed") is not True
        ok, sb2, _, _ = colab.probe_colab_session_conditions(cfg, sname, items_both, prev_states=sb1)
        assert ok and sb2[kb]["done"] is False and sb2[kb]["failed"] is True

        # grace_after_path_min: (path=True, proc_gone=False) waits within grace, then completes after grace!
        items_grace = group_wait_for_by_colab([
            {"colab": {"session": sname, "path_exists": "/content/done.flag", "process_gone": "train.py", "grace_after_path_min": 5.0}}
        ])[sname]
        kg = colab_state_key(sname, "/content/done.flag", "train.py")
        fst = _load_state(fstate)
        fst["exec_stdout_override"] = "WF_PARK_PROBE=" + json.dumps({
            "paths": {"/content/done.flag": True},
            "procs": {kg: [True, "12345"]},
            "logs": {},
        }) + "\n"
        _save_state(fstate, fst)
        t_base = time.time()
        ok, sg1, _, _ = colab.probe_colab_session_conditions(cfg, sname, items_grace, now_epoch=t_base)
        assert ok and sg1[kg]["done"] is False and sg1[kg]["state"] == "path_exists_proc_running"
        ok, sg2, _, _ = colab.probe_colab_session_conditions(cfg, sname, items_grace, prev_states=sg1, now_epoch=t_base + 360.0)
        assert ok and sg2[kg]["done"] is True and sg2[kg]["state"] == "path_exists_proc_hung"

        # Stopped in registry -> immediate runtime_gone failure!
        fst = _load_state(fstate)
        fst["exec_stdout_override"] = None
        _save_state(fstate, fst)
        colab.stop_runtime(cfg, _ctx(cfg, jid), sname)
        ok, sg, _, _ = colab.probe_colab_session_conditions(cfg, sname, items_path)
        assert ok and sg[k]["failed"] is True


# ---------------------------------------------------------------------------- streaming push & pull (zero PC disk)


def test_push_pull_streaming_zero_pc_disk_413_halving_and_split_fallback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    server_root = tmp_path / "server"
    vm_root = tmp_path / "vm"
    src_dir = server_root / "data" / "batch1"
    src_dir.mkdir(parents=True)
    payload_a = os.urandom(650_000)
    payload_b = os.urandom(550_000)
    (src_dir / "a.bin").write_bytes(payload_a)
    (src_dir / "b.bin").write_bytes(payload_b)

    # Track PC temp directory to prove zero temp files are created on PC during push/pull!
    isolated_tmp = tmp_path / "pc_temp"
    isolated_tmp.mkdir()
    monkeypatch.setenv("TMP", str(isolated_tmp))
    monkeypatch.setenv("TEMP", str(isolated_tmp))
    monkeypatch.setattr(tempfile, "tempdir", str(isolated_tmp))

    ssh_builder = make_fake_ssh_builder(server_root)

    with FakeJupyterServer(vm_root) as srv:
        # Force 413 halving on chunk 1 (start at 1 MiB -> 512 KiB -> 256 KiB) AND /tmp -> /content fallback!
        srv.max_put_bytes = 300_000
        srv.reject_tmp_put = True
        cfg, fstate, _ = _make_cfg(tmp_path)
        st = _load_state(fstate)
        st["vm_root"] = str(vm_root)
        st["jupyter_url"] = srv.base_url
        _save_state(fstate, st)
        jid = "wf_20261208_120000_57a001"
        _register_job(cfg, jid, write_scope=["gpu-box:/out/results"])
        ctx = _ctx(cfg, jid)
        r = colab.create_runtime(cfg, ctx, accelerator="T4")

        res_push = colab.push_stream(
            cfg,
            ctx,
            host="gpu-box",
            src="/data/batch1",
            session=r["session"],
            dst="/content/in",
            chunk_bytes=1_048_576,
            ssh_builder=ssh_builder,
        )
        assert res_push["sha256_verified"] is True
        assert res_push["files"] == 2
        assert res_push["chunks"] >= 4
        assert (vm_root / "content" / "in" / "batch1" / "a.bin").read_bytes() == payload_a
        assert (vm_root / "content" / "in" / "batch1" / "b.bin").read_bytes() == payload_b
        assert list(isolated_tmp.iterdir()) == []
        # Temp tar cleaned up on Colab VM
        assert not list((vm_root / "content").glob("wf_xfer_*.tar"))

        # Pull via `/files/` stream
        (vm_root / "content" / "out_dir").mkdir(parents=True)
        out_blob = os.urandom(300_000)
        (vm_root / "content" / "out_dir" / "model.bin").write_bytes(out_blob)
        res_pull = colab.pull_stream(
            cfg,
            ctx,
            session=r["session"],
            src="/content/out_dir",
            host="gpu-box",
            dst="/out/results",
            chunk_bytes=131_072,
            ssh_builder=ssh_builder,
        )
        assert res_pull["sha256_verified"] is True
        assert res_pull["transport"] == "files_stream"
        assert (server_root / "out" / "results" / "out_dir" / "model.bin").read_bytes() == out_blob
        assert list(isolated_tmp.iterdir()) == []

        # Overwrite refused without --overwrite!
        with pytest.raises(colab.ColabPolicyError, match="already exists"):
            colab.pull_stream(
                cfg, ctx, session=r["session"], src="/content/out_dir",
                host="gpu-box", dst="/out/results", ssh_builder=ssh_builder,
            )

        # Pull via `contents_split` fallback when `/files/` returns 404, WITH overwrite=True!
        srv.files_status_override = 404
        out_blob2 = os.urandom(280_000)
        (vm_root / "content" / "out_dir" / "model.bin").write_bytes(out_blob2)
        res_pull2 = colab.pull_stream(
            cfg,
            ctx,
            session=r["session"],
            src="/content/out_dir",
            host="gpu-box",
            dst="/out/results",
            chunk_bytes=100_000,
            overwrite=True,
            ssh_builder=ssh_builder,
        )
        assert res_pull2["sha256_verified"] is True
        assert res_pull2["transport"] == "contents_split"
        assert (server_root / "out" / "results" / "out_dir" / "model.bin").read_bytes() == out_blob2
        assert list(isolated_tmp.iterdir()) == []


def test_push_pull_sha_mismatch_leaves_existing_dest_untouched(tmp_path: Path) -> None:
    server_root = tmp_path / "server"
    vm_root = tmp_path / "vm"
    (server_root / "data").mkdir(parents=True)
    (server_root / "data" / "f.bin").write_bytes(b"hello world" * 100)
    (server_root / "out" / "res").mkdir(parents=True)
    (server_root / "out" / "res" / "good.txt").write_text("KEEP-ME", encoding="utf-8")
    (vm_root / "content" / "res").mkdir(parents=True)
    (vm_root / "content" / "res" / "good.txt").write_text("CORRUPTED-REPLACEMENT", encoding="utf-8")

    ssh_builder = make_fake_ssh_builder(server_root)
    with FakeJupyterServer(vm_root) as srv:
        cfg, fstate, _ = _make_cfg(tmp_path)
        st = _load_state(fstate)
        st["vm_root"] = str(vm_root)
        st["jupyter_url"] = srv.base_url
        _save_state(fstate, st)
        jid = "wf_20261208_120000_5a0001"
        _register_job(cfg, jid, write_scope=["gpu-box:/out"])
        ctx = _ctx(cfg, jid)
        r = colab.create_runtime(cfg, ctx, accelerator="T4")

        # Corrupt push chunk write -> SHA mismatch!
        srv.corrupt_put_after_write = True
        with pytest.raises(colab.ColabError, match="sha|SHA|mismatch"):
            colab.push_stream(
                cfg, ctx, host="gpu-box", src="/data/f.bin", session=r["session"], dst="/content/in",
                ssh_builder=ssh_builder,
            )
        srv.corrupt_put_after_write = False

        # Corrupt pull stream -> SHA mismatch AND existing destination MUST remain untouched!
        srv.corrupt_files_get = True
        with pytest.raises(colab.ColabError, match="SHA-256 mismatch"):
            colab.pull_stream(
                cfg, ctx, session=r["session"], src="/content/res", host="gpu-box", dst="/out",
                overwrite=True, ssh_builder=ssh_builder,
            )
        assert (server_root / "out" / "res" / "good.txt").read_text(encoding="utf-8") == "KEEP-ME"
        # No leftover staging tar/dir on server
        assert not list((server_root / "out").glob("wf_pull_*"))


def test_push_credential_denylist_and_pull_write_scope_guards(tmp_path: Path) -> None:
    server_root = tmp_path / "server"
    vm_root = tmp_path / "vm"
    server_root.mkdir()
    (vm_root / "content" / "pkg").mkdir(parents=True)
    (vm_root / "content" / "pkg" / "ok.pt").write_bytes(b"weights")
    (vm_root / "content" / "pkg" / "bad.sh").write_bytes(b"echo bad")
    # Simulate symlink escape `/safe/link -> /outside/secret`
    (server_root / ".wf_symlink_map.json").write_text(
        json.dumps({"/safe/link": "/outside/secret"}), encoding="utf-8"
    )
    ssh_builder = make_fake_ssh_builder(server_root)

    # Credential paths denied on push
    for secret_path in ("~/.ssh/id_ed25519", "/home/u/.aws/credentials", "/etc/shadow", "/app/.env.prod", "/k/key.pem"):
        with pytest.raises(colab.ColabPolicyError):
            colab.check_push_path_allowed(secret_path)

    with FakeJupyterServer(vm_root) as srv:
        cfg, fstate, _ = _make_cfg(tmp_path, colab_max_runtimes=4)
        st = _load_state(fstate)
        st["vm_root"] = str(vm_root)
        st["jupyter_url"] = srv.base_url
        _save_state(fstate, st)

        # READ job cannot pull
        j_ro = "wf_20261208_120000_f00001"
        _register_job(cfg, j_ro, mode="READ", write_scope=["gpu-box:/safe"])
        r_ro = colab.create_runtime(cfg, _ctx(cfg, j_ro), accelerator="T4")
        with pytest.raises(colab.ColabPolicyError, match="read_only"):
            colab.pull_stream(cfg, _ctx(cfg, j_ro), session=r_ro["session"], src="/content/pkg", host="gpu-box", dst="/safe", ssh_builder=ssh_builder)

        # WRITE job without write_scope / out-of-scope / symlink escape / glob member mismatch
        j_w = "wf_20261208_120000_f10001"
        _register_job(cfg, j_w, mode="WRITE", write_scope=["gpu-box:/safe"])
        r_w = colab.create_runtime(cfg, _ctx(cfg, j_w), accelerator="T4")
        with pytest.raises(colab.ColabPolicyError, match="write_scope"):
            colab.pull_stream(cfg, _ctx(cfg, j_w), session=r_w["session"], src="/content/pkg", host="gpu-box", dst="/other", ssh_builder=ssh_builder)
        with pytest.raises(colab.ColabPolicyError, match="write_scope"):
            colab.pull_stream(cfg, _ctx(cfg, j_w), session=r_w["session"], src="/content/pkg", host="gpu-box", dst="/safe/link", ssh_builder=ssh_builder)

        # Glob write_scope `*.pt` rejects tar containing `bad.sh`
        j_g = "wf_20261208_120000_f20001"
        _register_job(cfg, j_g, mode="WRITE", write_scope=["gpu-box:/safe/**/*.pt"])
        r_g = colab.create_runtime(cfg, _ctx(cfg, j_g), accelerator="T4")
        with pytest.raises(colab.ColabPolicyError, match="write_scope"):
            colab.pull_stream(cfg, _ctx(cfg, j_g), session=r_g["session"], src="/content/pkg", host="gpu-box", dst="/safe", ssh_builder=ssh_builder)


# ---------------------------------------------------------------------------- status file, poller, CLI


def test_status_file_schema_freshness_error_and_poll_loop_cancel(tmp_path: Path) -> None:
    cfg, fstate, _ = _make_cfg(tmp_path)
    jid = "wf_20261208_120000_570002"
    _register_job(cfg, jid)
    r = colab.create_runtime(cfg, _ctx(cfg, jid), accelerator="T4")

    probed, rec = colab.poll_colab_status_if_stale(cfg, interval_seconds=120, force=True)
    assert probed is True and rec is not None
    expected_keys = {"balance_cu", "burn_rate_cu_h", "active", "daily_spent_cu", "probed_at", "ok", "error"}
    assert expected_keys.issubset(rec.keys())
    assert rec["ok"] is True and rec["error"] is None
    assert len(rec["active"]) == 1
    assert {"name", "accelerator", "job_id", "since", "idle_min"}.issubset(rec["active"][0].keys())
    assert rec["active"][0]["name"] == r["session"]

    # Freshness skip (second call within interval returns probed=False)
    probed2, _ = colab.poll_colab_status_if_stale(cfg, interval_seconds=120, force=False)
    assert probed2 is False

    # Error recording
    fst = _load_state(fstate)
    fst["faults"]["usage_error"] = "HTTP 401 token expired"
    _save_state(fstate, fst)
    probed3, rec3 = colab.poll_colab_status_if_stale(cfg, interval_seconds=120, force=True)
    assert probed3 is True and rec3 is not None and rec3["ok"] is False and rec3["error"]

    # Async poll loop cancels cleanly
    async def _run_loop() -> None:
        stop_ev = asyncio.Event()
        task = asyncio.create_task(colab.colab_poll_loop(cfg, interval_seconds=60, stop_event=stop_ev, jitter=False))
        await asyncio.sleep(0.15)
        stop_ev.set()
        await asyncio.wait_for(task, timeout=5.0)

    asyncio.run(_run_loop())


def test_cli_colab_subcommands_exit_codes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg, fstate, ccfg = _make_cfg(tmp_path)
    jid = "wf_20261208_120000_c11001"
    _register_job(cfg, jid)
    monkeypatch.setattr(wf_cli.WorkfusionConfig, "from_env", classmethod(lambda cls: cfg))

    rc = wf_cli.main(["colab", "new", "--json", "--gpu", "T4", "--job-id", jid])
    assert rc == 0
    created = json.loads(capsys.readouterr().out)
    sname = created["session"]
    assert sname == "wf-c11001-1"

    # Policy error -> exit code 2
    rc_bad = wf_cli.main(["colab", "stop", "--json", "-s", "manual-nb", "--job-id", jid])
    assert rc_bad == 2
    capsys.readouterr()

    rc_list = wf_cli.main(["colab", "list", "--json", "--job-id", jid])
    assert rc_list == 0
    assert any(x["name"] == sname for x in json.loads(capsys.readouterr().out)["tracked"])

    rc_usage = wf_cli.main(["colab", "usage", "--json", "--job-id", jid])
    assert rc_usage == 0
    assert json.loads(capsys.readouterr().out)["active_assignments"] == 1

    rc_stop = wf_cli.main(["colab", "stop", "--json", "-s", sname, "--job-id", jid])
    assert rc_stop == 0
    assert json.loads(capsys.readouterr().out)["confirmed_gone"] is True

    rc_stat = wf_cli.main(["colab", "status", "--json", "--refresh"])
    assert rc_stat == 0
    assert json.loads(capsys.readouterr().out)["ok"] is True


# ---------------------------------------------------------------------------- JobManager / Runner E2E & back-compat


def test_back_compat_colab_false_has_zero_colab_fields_or_prompt_section(tmp_path: Path) -> None:
    cfg, _, _ = _make_cfg(tmp_path)
    p_off = build_prompt_document(
        job_id="wf_20261208_120000_bc0001",
        task_title="Plain job",
        task_spec="Do plain task",
        model="gemini-4-neon-xhigh",
        job_dir=tmp_path / "j1",
        ssh_hosts=("gpu-box",),
        read_only=True,
        fuse_review="off",
        fuse_review_focus=None,
        fuse_mcp_name="ztc-fuse",
        max_fuse_review_calls=0,
        park_policy="off",
    )
    assert "Google Colab" not in p_off and "ztc-wf colab" not in p_off

    p_on = build_prompt_document(
        job_id="wf_20261208_120000_bc0002",
        task_title="Colab job",
        task_spec="Do colab task",
        model="gemini-4-neon-xhigh",
        job_dir=tmp_path / "j2",
        ssh_hosts=(),
        read_only=False,
        fuse_review="off",
        fuse_review_focus=None,
        fuse_mcp_name="ztc-fuse",
        max_fuse_review_calls=0,
        park_policy="auto",
        colab=True,
        colab_budget_cu=15.0,
        colab_allowed=("T4", "L4"),
        colab_max_runtimes=2,
        colab_idle_min=20.0,
    )
    assert "## Google Colab supplementary GPU backend" in p_on
    assert "ztc-wf colab" in p_on
    assert "15" in p_on
    assert '"colab"' in p_on  # park Colab syntax shown even with ssh_hosts=[]


def test_job_manager_reaps_on_terminal_cancel_and_health_check_hides_quota_project(tmp_path: Path) -> None:
    cfg, fstate, _ = _make_cfg(tmp_path, colab_quota_project="my-secret-qp-999")
    mgr = JobManager(cfg)

    hc = asyncio.run(mgr.health_check())
    assert hc["colab_quota_project_set"] is True
    assert "my-secret-qp-999" not in json.dumps(hc)

    # Plain colab=False job spec/status contain NO colab keys
    sub_plain = asyncio.run(mgr.submit_task(task_title="plain", task_spec="echo ok", read_only=True, ssh_hosts=["gpu-box"]))
    jid_plain = sub_plain["job_id"]
    jdir_plain = JobStore(cfg.jobs_index_dir).job_dir(jid_plain)
    assert jdir_plain is not None
    spec_plain = read_json(JobFiles(jdir_plain).spec, default={})
    assert "colab" not in spec_plain and "colab_budget_cu" not in spec_plain
    asyncio.run(mgr.poll_task(jid_plain, wait_seconds=20))
    st_plain = read_status(JobFiles(jdir_plain))
    assert "colab_cu_spent" not in st_plain

    # Colab=True job: cancel reaps its runtime!
    jid_c = "wf_20261208_120000_ca0001"
    _register_job(cfg, jid_c, status="RUNNING", runner_pid=99999997, colab_enabled=True, budget_cu=12.0)
    r = colab.create_runtime(cfg, _ctx(cfg, jid_c), accelerator="T4")
    assert len(_load_state(fstate)["sessions"]) == 1
    asyncio.run(mgr.cancel_task(jid_c))
    assert _load_state(fstate)["sessions"] == {}
    term, snap = mgr.snapshot(jid_c)
    assert term is True and "colab_cu_spent" in snap


def test_runner_e2e_reaps_colab_runtime_on_success_and_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg, fstate, _ = _make_cfg(tmp_path)
    mgr = JobManager(cfg)
    for scenario in ("success", "error"):
        monkeypatch.setenv("FAKE_AGY_SCENARIO", scenario)
        sub = asyncio.run(mgr.submit_task(
            task_title=f"colab-{scenario}",
            task_spec="test colab",
            read_only=False,
            ssh_hosts=["gpu-box"],
            colab=True,
            colab_budget_cu=10.0,
        ))
        jid = sub["job_id"]
        # Attach a runtime to the job immediately (may race runner exit, so ignore closed-job if already done).
        try:
            colab.create_runtime(cfg, _ctx(cfg, jid), accelerator="T4")
        except colab.ColabPolicyError:
            pass
        res = asyncio.run(mgr.poll_task(jid, wait_seconds=25))
        assert res["status"] in ("SUCCESS", "FAILED")
        # Either runner reaped it in finally, or tombstone stopped creation: zero leaked sessions!
        assert _load_state(fstate)["sessions"] == {}


# ---------------------------------------------------------------------------- Opus 5.5 review regression tests


def test_dead_creating_adopted_and_stopped_on_retry_new(tmp_path: Path) -> None:
    """Finding #1: a dead `creating` record from a killed `colab new` is adopted & stopped on retry."""
    cfg, fstate, _ = _make_cfg(tmp_path, colab_max_runtimes=1)
    jid = "wf_20261208_120000_dc0001"
    _register_job(cfg, jid, budget_cu=50.0)
    ctx = _ctx(cfg, jid)

    # Case A: leaked runtime appeared under its planned `wf-` name.
    reg = colab._load_registry_unlocked(cfg.colab_runtimes_file)
    reg["job_seq"][jid] = 1
    reg["runtimes"]["wf-dc0001-1"] = {
        "name": "wf-dc0001-1",
        "reservation_id": "res-dead-1",
        "job_id": jid,
        "job_dir": str(_job_dir(cfg, jid)),
        "accelerator": "T4",
        "endpoint": None,
        "state": "creating",
        "pid": 99999991,
        "pid_identity": "dead",
        "reserved_at": time.time() - 30.0,
        "pre_unmapped_endpoints": [],
        "rate_cu_h": 1.32,
        "cu_spent": 0.0,
        "leases": [],
    }
    atomic_write_json(cfg.colab_runtimes_file, reg)
    fst = _load_state(fstate)
    fst["sessions"]["m-s-leakname1"] = {"name": "wf-dc0001-1", "endpoint": "m-s-leakname1", "accelerator": "T4"}
    _save_state(fstate, fst)

    # Retry `new` with max_runtimes=1 -> must stop leaked wf-dc0001-1 and succeed with wf-dc0001-2!
    r2 = colab.create_runtime(cfg, ctx, accelerator="T4")
    assert r2["session"] == "wf-dc0001-2"
    assert set(v["name"] for v in _load_state(fstate)["sessions"].values()) == {"wf-dc0001-2"}
    reg_after = read_json(cfg.colab_runtimes_file, default={})
    assert reg_after["runtimes"]["wf-dc0001-1"]["state"] == "stopped"
    colab.stop_runtime(cfg, ctx, r2["session"])

    # Case B: leaked runtime appeared as an unnamed `[?]` (not in pre_unmapped_endpoints).
    reg2 = read_json(cfg.colab_runtimes_file, default={})
    reg2["job_seq"][jid] = 3
    reg2["runtimes"]["wf-dc0001-3"] = {
        "name": "wf-dc0001-3",
        "reservation_id": "res-dead-3",
        "job_id": jid,
        "job_dir": str(_job_dir(cfg, jid)),
        "accelerator": "T4",
        "endpoint": None,
        "state": "creating",
        "pid": 99999992,
        "pid_identity": "dead",
        "reserved_at": time.time() - 30.0,
        "pre_unmapped_endpoints": [{"endpoint": "m-s-userpre", "accelerator": "T4"}],
        "rate_cu_h": 1.32,
        "cu_spent": 0.0,
        "leases": [],
    }
    atomic_write_json(cfg.colab_runtimes_file, reg2)
    fst = _load_state(fstate)
    fst["sessions"] = {
        "m-s-userpre": {"name": "?", "endpoint": "m-s-userpre", "accelerator": "T4"},
        "m-s-leakedq": {"name": "?", "endpoint": "m-s-leakedq", "accelerator": "T4"},
    }
    _save_state(fstate, fst)

    r4 = colab.create_runtime(cfg, ctx, accelerator="T4")
    assert r4["session"] == "wf-dc0001-4"
    live_eps = set(_load_state(fstate)["sessions"].keys())
    assert "m-s-leakedq" not in live_eps  # adopted and stopped!
    assert "m-s-userpre" in live_eps      # pre-existing user `[?]` untouched!


def test_reconcile_skips_wf_session_claimed_by_other_state_dir(tmp_path: Path) -> None:
    """Finding #2: two state dirs sharing one Google account do not reap each other's live runtimes."""
    fstate = tmp_path / "shared_fake.json"
    ccfg = tmp_path / "shared_cli" / "sessions.json"
    cfg_a, _, _ = _make_cfg(tmp_path / "a", fake_state=fstate, cli_config=ccfg)
    cfg_b, _, _ = _make_cfg(tmp_path / "b", fake_state=fstate, cli_config=ccfg)
    jid_a = "wf_20261208_120000_aa1111"
    _register_job(cfg_a, jid_a)
    ra = colab.create_runtime(cfg_a, _ctx(cfg_a, jid_a), accelerator="T4")

    # State dir B reconciles -> MUST NOT kill state dir A's active runtime!
    colab.reconcile_and_reap(cfg_b)
    assert any(v["name"] == ra["session"] for v in _load_state(fstate)["sessions"].values())

    # Once state dir A marks it stopped in its registry, B treats a lingering server VM as orphan & reaps it.
    reg_a = read_json(cfg_a.colab_runtimes_file, default={})
    reg_a["runtimes"][ra["session"]]["state"] = "stopped"
    atomic_write_json(cfg_a.colab_runtimes_file, reg_a)
    colab.reconcile_and_reap(cfg_b)
    assert _load_state(fstate)["sessions"] == {}


def test_parse_sessions_output_strict_rejects_partial_garbage() -> None:
    """Finding #5: strict parser fails closed if any row fails to parse even when another row matches."""
    partial = (
        "[wf-ab12cd-1] m-s-abc123 | Hardware: T4 | Shape: Standard | Variant: GPU\n"
        "[wf-ab12cd-2] m-s-def456 || UNEXPECTED NEW CLI FORMAT\n"
    )
    with pytest.raises(colab.ColabError, match="Could not parse"):
        colab.parse_sessions_output(partial, strict=True)
    # Non-strict mode (for `colab status` detail lines) still accepts valid rows.
    parsed = colab.parse_sessions_output(partial, strict=False)
    assert len(parsed) == 1 and parsed[0].name == "wf-ab12cd-1"


def test_active_record_without_endpoint_adopts_unmapped_and_blocks_false_stop(tmp_path: Path) -> None:
    """Finding #4: active record with endpoint=None checks new `[?]` before declaring gone."""
    cfg, fstate, _ = _make_cfg(tmp_path)
    jid = "wf_20261208_120000_e00001"
    _register_job(cfg, jid)
    r = colab.create_runtime(cfg, _ctx(cfg, jid), accelerator="T4")
    sname = r["session"]

    # Simulate endpoint=None in registry while server shows two new `[?]` entries.
    reg = read_json(cfg.colab_runtimes_file, default={})
    reg["runtimes"][sname]["endpoint"] = None
    reg["runtimes"][sname]["pre_unmapped_endpoints"] = []
    atomic_write_json(cfg.colab_runtimes_file, reg)
    fst = _load_state(fstate)
    fst["sessions"] = {
        "m-s-unk1": {"name": "?", "endpoint": "m-s-unk1", "accelerator": "T4"},
        "m-s-unk2": {"name": "?", "endpoint": "m-s-unk2", "accelerator": "T4"},
    }
    _save_state(fstate, fst)

    # stop_confirmed MUST NOT falsely claim confirmed_gone!
    sres = colab.stop_runtime(cfg, _ctx(cfg, jid), sname)
    assert sres["confirmed_gone"] is False

    # Reconcile promotes ambiguous missing-endpoint record to orphan_suspect instead of gone_on_server.
    reg2 = read_json(cfg.colab_runtimes_file, default={})
    reg2["runtimes"][sname]["state"] = "active"
    reg2["runtimes"][sname]["endpoint"] = None
    atomic_write_json(cfg.colab_runtimes_file, reg2)
    colab.reconcile_and_reap(cfg)
    reg3 = read_json(cfg.colab_runtimes_file, default={})
    assert reg3["runtimes"][sname]["state"] == "orphan_suspect"


def test_repush_existing_dir_removes_stale_files_and_pull_timeout_keeps_staging(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Findings #3 & #7: re-push replaces stale files atomically; pull extract timeout preserves staging."""
    server_root = tmp_path / "server"
    vm_root = tmp_path / "vm"
    (server_root / "ds").mkdir(parents=True)
    (server_root / "ds" / "keep.txt").write_text("v1", encoding="utf-8")
    (server_root / "ds" / "stale.txt").write_text("old", encoding="utf-8")
    (server_root / "out" / "res").mkdir(parents=True)
    (server_root / "out" / "res" / "orig.txt").write_text("SAFE", encoding="utf-8")
    ssh_builder = make_fake_ssh_builder(server_root)

    with FakeJupyterServer(vm_root) as srv:
        cfg, fstate, _ = _make_cfg(tmp_path)
        st = _load_state(fstate)
        st["vm_root"] = str(vm_root)
        st["jupyter_url"] = srv.base_url
        _save_state(fstate, st)
        jid = "wf_20261208_120000_f30001"
        _register_job(cfg, jid, write_scope=["gpu-box:/out"])
        ctx = _ctx(cfg, jid)
        r = colab.create_runtime(cfg, ctx, accelerator="T4")

        # Initial push, then delete stale.txt & update keep.txt and re-push -> must succeed & remove stale.txt!
        res1 = colab.push_stream(cfg, ctx, host="gpu-box", src="/ds", session=r["session"], dst="/content/in", ssh_builder=ssh_builder)
        assert res1["sha256_verified"] is True
        (server_root / "ds" / "stale.txt").unlink()
        (server_root / "ds" / "keep.txt").write_text("v2", encoding="utf-8")
        res2 = colab.push_stream(cfg, ctx, host="gpu-box", src="/ds", session=r["session"], dst="/content/in", ssh_builder=ssh_builder)
        assert res2["sha256_verified"] is True
        assert not (vm_root / "content" / "in" / "ds" / "stale.txt").exists()
        assert (vm_root / "content" / "in" / "ds" / "keep.txt").read_text(encoding="utf-8") == "v2"

        # Simulate timeout during server_extract_py -> staging tar preserved (not rm -rf'd) & orig intact!
        (vm_root / "content" / "res").mkdir(parents=True)
        (vm_root / "content" / "res" / "orig.txt").write_text("NEW", encoding="utf-8")
        orig_rpe = colab._remote_python_exec

        def _timeout_on_extract(host, script, args, **kw):
            if "server_manifest_mismatch" in script:
                err = colab.ColabError("SSH command timed out")
                err.timed_out = True
                raise err
            return orig_rpe(host, script, args, **kw)

        monkeypatch.setattr(colab, "_remote_python_exec", _timeout_on_extract)
        with pytest.raises(colab.ColabError, match="left staging untouched"):
            colab.pull_stream(
                cfg, ctx, session=r["session"], src="/content/res",
                host="gpu-box", dst="/out", overwrite=True, ssh_builder=ssh_builder,
            )
        assert (server_root / "out" / "res" / "orig.txt").read_text(encoding="utf-8") == "SAFE"
        assert list((server_root / "out").glob("wf_pull_*.tar"))  # preserved!


def test_idle_reaper_cas_skips_when_lease_added_during_busy_probe_and_refuses_stopping(tmp_path: Path) -> None:
    """Finding #6: atomic CAS prevents idle reaper killing a runtime that acquires a lease mid-probe."""
    cfg, fstate, _ = _make_cfg(tmp_path, colab_idle_min=5.0)
    t0 = time.time()
    jid = "wf_20261208_120000_ca5001"
    _register_job(cfg, jid)
    r = colab.create_runtime(cfg, _ctx(cfg, jid), accelerator="T4", now_fn=lambda: t0 - 600.0)
    sname = r["session"]

    lease_cm = colab._runtime_op_lease(cfg, sname, "exec")
    entered = [False]

    def _busy_then_lease(_cli: colab.ColabClient, _s: str) -> Optional[bool]:
        # Simulate a new op starting AFTER busy probe sees idle (right before Step 4 stop)!
        lease_cm.__enter__()
        entered[0] = True
        return False

    try:
        colab.reconcile_and_reap(cfg, busy_check_fn=_busy_then_lease, now_fn=lambda: t0)
        assert entered[0] is True
        assert any(v["name"] == sname for v in _load_state(fstate)["sessions"].values())
    finally:
        if entered[0]:
            lease_cm.__exit__(None, None, None)

    # _runtime_op_lease refuses when runtime state is `stopping`!
    reg = read_json(cfg.colab_runtimes_file, default={})
    reg["runtimes"][sname]["state"] = "stopping"
    atomic_write_json(cfg.colab_runtimes_file, reg)
    with pytest.raises(colab.ColabError, match="not active"):
        with colab._runtime_op_lease(cfg, sname, "push"):
            pass


def test_detached_worker_env_job_dir_forces_worker_mode(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Finding #13: broken Toolhelp32 parent chain still forces worker mode via live ZTC_WF_JOB_DIR."""
    cfg, _, _ = _make_cfg(tmp_path)
    j1 = "wf_20261208_120000_d70001"
    j2 = "wf_20261208_120000_d70002"
    _register_job(cfg, j1)  # holds live runner.lock
    _register_job(cfg, j2)
    monkeypatch.setenv("ZTC_WF_JOB_DIR", str(_job_dir(cfg, j1)))
    ctx = colab.resolve_caller_context(cfg, requested_job_id=j2, ancestors=[99999, 1])
    assert ctx.is_worker is True and ctx.via_ancestry is False and ctx.job_id == j1


# ---------------------------------------------------------------------------- public repo hygiene scan


def test_public_repo_hygiene_no_real_secrets_or_tokens() -> None:
    patterns = [
        ("google_oauth_access", re.compile(r"ya29\.[A-Za-z0-9._-]{12,}")),
        ("google_refresh_token", re.compile(r"1//[A-Za-z0-9._-]{16,}")),
        ("proxy_token_non_fake", re.compile(r"colab-runtime-proxy-token=(?!FAKE-|<|\{|REDACTED)[A-Za-z0-9._-]{8,}")),
        ("private_key_pem", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
        ("anthropic_key", re.compile(r"sk-ant-(?!should-not-leak|fake|test)[A-Za-z0-9_-]{10,}")),
    ]
    scan_paths: list[Path] = []
    for folder in ("src", "tests", "templates", "schemas"):
        scan_paths.extend(p for p in (REPO_ROOT / folder).rglob("*") if p.is_file() and p.suffix in {".py", ".json", ".md", ".template"})
    readme = REPO_ROOT / "README.md"
    if readme.is_file():
        scan_paths.append(readme)

    hits: list[str] = []
    for p in scan_paths:
        if p.name == "test_colab.py":
            continue
        txt = p.read_text(encoding="utf-8", errors="replace")
        for label, rx in patterns:
            if rx.search(txt):
                hits.append(f"{p.relative_to(REPO_ROOT)}: {label}")
    assert hits == [], f"Hygiene violations found: {hits}"
