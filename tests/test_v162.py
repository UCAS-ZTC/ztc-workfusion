"""Synthetic unit and integration tests for v1.6.2 (A1-A5).

Zero real workspace paths, host aliases, or project names; uses fake_agy.py and monkeypatched probes.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from ztc_workfusion import agy_runner, park, runner, verify as verify_mod
from ztc_workfusion.agy_runner import AGY_404_RETRY_NOTE, is_agy_404_not_found
from ztc_workfusion.config import (
    DEFAULT_AGY_404_RETRIES,
    MAX_AGY_404_RETRIES,
    WorkfusionConfig,
)
from ztc_workfusion.engines import ENGINE_AGY, ENGINE_CODEX
from ztc_workfusion.fsutil import FileLock, atomic_write_json, read_json
from ztc_workfusion.job_manager import JobManager
from ztc_workfusion.jobstore import JobFiles, append_supervisor_decision, read_status, write_status
from ztc_workfusion.models import JobStatus
from ztc_workfusion.park import GQ_NON_TERMINAL_DIRS, GQ_SCAN_DIRS, classify_gq_state
from ztc_workfusion.runner import StatusWriter, _LockHolder, _acquire_slot_lock, _build_status_parked, run_job
from ztc_workfusion.session_store import SessionStore
from ztc_workfusion.verify import (
    FLAG_SEVERITIES,
    _ALWAYS_REMOTE_PROBE_CODES,
    _STATIC_REVERIFY_CODES,
    _claimed_state,
    classify_legacy_flag,
    load_evidence,
    merge_offline_reverify,
    merge_remote_reverify,
    verify_report,
)

FAKE_AGY = Path(__file__).parent / "fake_agy.py"


def _make_cfg(tmp_path: Path, **overrides: Any) -> WorkfusionConfig:
    defaults: dict[str, Any] = dict(
        agy_command_prefix=(sys.executable, str(FAKE_AGY)),
        state_dir=tmp_path / "state",
        allowed_ssh_hosts=("gpu-box",),
        default_ssh_hosts=("gpu-box",),
        gq_root="/opt/gq",
        verify_remote=False,
        max_concurrent_jobs=4,
        reserved_slots=1,
        codex_account_lock=tmp_path / "state" / "locks" / "codex_account.lock",
        agy_404_retries=1,
        max_continues=5,
    )
    defaults.update(overrides)
    return WorkfusionConfig(**defaults)


def _setup_job(
    tmp_path: Path,
    cfg: WorkfusionConfig,
    *,
    job_id: str = "wf_20261216_010000_aaaaaa",
    session_key: str | None = "sess-v162",
    model: str = "gemini-4-neon-high",
    priority: str = "normal",
    park_policy: str = "auto",
) -> tuple[Path, JobFiles, dict[str, Any]]:
    ws = tmp_path / "ws"
    ws.mkdir(parents=True, exist_ok=True)
    jdir = ws / ".workfusion" / "jobs" / job_id
    jdir.mkdir(parents=True, exist_ok=True)
    (jdir / "artifacts").mkdir(exist_ok=True)
    files = JobFiles(jdir)
    files.prompt.write_text("# Synthetic Task\nDo synthetic work.\n", encoding="utf-8")
    mgr = JobManager(cfg)
    spec: dict[str, Any] = {
        "job_id": job_id,
        "task_title": "Synthetic task",
        "workspace_dir": str(ws),
        "model": model,
        "engine": cfg.engine_for(model),
        "priority": priority,
        "session_key": session_key,
        "read_only": False,
        "ssh_hosts": list(cfg.default_ssh_hosts),
        "fuse_review": "off",
        "created_at": time.time(),
        "created_ns": time.time_ns(),
        "park_policy": park_policy,
        "runtime": mgr._runtime(),
    }
    atomic_write_json(files.spec, spec)
    write_status(files, {
        "job_id": job_id,
        "status": JobStatus.QUEUED.value,
        "title": "Synthetic task",
        "attempt": 1,
        "continues": 0,
        "attempts": [],
        "model": model,
        "engine": spec["engine"],
        "priority": priority,
        "session_key": session_key,
        "created_at": spec["created_at"],
        "slot": None,
        "waiting": None,
        "job_dir": str(jdir),
    })
    return ws, files, spec


# ---------------------------------------------------------------------------
# A1: Slot and waiting facts in status.json
# ---------------------------------------------------------------------------

def test_a1_slot_and_waiting_agy_normal_and_high(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path, max_concurrent_jobs=2, reserved_slots=1)
    _, files_n, spec_n = _setup_job(tmp_path, cfg, job_id="wf_20261216_010001_000001", priority="normal")
    _, files_h, spec_h = _setup_job(tmp_path, cfg, job_id="wf_20261216_010002_000002", priority="high")
    sw_n = StatusWriter(files_n, read_status(files_n))
    sw_h = StatusWriter(files_h, read_status(files_h))

    # Normal job acquires slot_0 (pool="agy", index=0, extra=False).
    sl_n, cancel_n, ext_n, _ = _acquire_slot_lock(spec_n, files_n, sw_n, engine=ENGINE_AGY)
    assert sl_n is not None and not cancel_n and not ext_n
    assert sl_n.path.name == "slot_0.lock"
    st_n = read_status(files_n)
    assert st_n["slot"] == {"pool": "agy", "index": 0, "extra": False}
    assert st_n["waiting"] is None

    # High-priority job acquires extra reserved slot_2 first (pool="agy", index=2, extra=True).
    sl_h, cancel_h, ext_h, _ = _acquire_slot_lock(spec_h, files_h, sw_h, engine=ENGINE_AGY)
    assert sl_h is not None and not cancel_h and not ext_h
    assert sl_h.path.name == "slot_2.lock"
    st_h = read_status(files_h)
    assert st_h["slot"] == {"pool": "agy", "index": 2, "extra": True}
    assert st_h["waiting"] is None

    # _LockHolder.release_slot clears status.json["slot"] to None and releases the lock.
    holder_n = _LockHolder(slot=sl_n, sw=sw_n)
    holder_h = _LockHolder(slot=sl_h, sw=sw_h)
    holder_n.release_slot()
    assert read_status(files_n)["slot"] is None
    holder_h.release_all()
    assert read_status(files_h)["slot"] is None


def test_a1_waiting_slot_and_account_lock_for_codex(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path, max_concurrent_jobs=1, reserved_slots=0)
    locks_dir = cfg.locks_dir
    locks_dir.mkdir(parents=True, exist_ok=True)

    # 1. Busy agy slot -> waiting={"kind": "slot", "pool": "agy"}
    busy_agy = FileLock(locks_dir / "slot_0.lock")
    assert busy_agy.try_acquire()
    _, files_w, spec_w = _setup_job(tmp_path, cfg, job_id="wf_20261216_010003_000003")
    sw_w = StatusWriter(files_w, read_status(files_w))

    def _release_soon() -> None:
        time.sleep(0.35)
        busy_agy.release()

    t = threading.Thread(target=_release_soon, daemon=True)
    t.start()
    seen_waiting: list[Any] = []
    orig_update = sw_w.update

    def _spy_update(force: bool = False, **fields: Any) -> bool:
        if "waiting" in fields and fields["waiting"] is not None:
            seen_waiting.append(fields["waiting"])
        return orig_update(force=force, **fields)

    sw_w.update = _spy_update  # type: ignore[method-assign]
    sl_w, cancel_w, ext_w, _ = _acquire_slot_lock(spec_w, files_w, sw_w, engine=ENGINE_AGY)
    t.join(timeout=5)
    assert sl_w is not None and not cancel_w and not ext_w
    assert {"kind": "slot", "pool": "agy"} in seen_waiting
    st_w = read_status(files_w)
    assert st_w["slot"] == {"pool": "agy", "index": 0, "extra": False}
    assert st_w["waiting"] is None
    sl_w.release()

    # 2. Busy codex account lock -> waiting={"kind": "account_lock"}, then slot={"pool": "codex", "index": 0, "extra": False}
    acct_lock = FileLock(cfg.codex_account_lock)
    assert acct_lock.try_acquire()
    _, files_c, spec_c = _setup_job(
        tmp_path, cfg, job_id="wf_20261216_010004_000004", model=cfg.codex_models[0],
    )
    sw_c = StatusWriter(files_c, read_status(files_c))

    def _release_acct() -> None:
        time.sleep(0.35)
        acct_lock.release()

    t2 = threading.Thread(target=_release_acct, daemon=True)
    t2.start()
    seen_c_wait: list[Any] = []
    orig_c_upd = sw_c.update

    def _spy_c_upd(force: bool = False, **fields: Any) -> bool:
        if "waiting" in fields and fields["waiting"] is not None:
            seen_c_wait.append(fields["waiting"])
        return orig_c_upd(force=force, **fields)

    sw_c.update = _spy_c_upd  # type: ignore[method-assign]
    sl_c, cancel_c, ext_c, _ = _acquire_slot_lock(spec_c, files_c, sw_c, engine=ENGINE_CODEX)
    t2.join(timeout=5)
    assert sl_c is not None and not cancel_c and not ext_c
    assert {"kind": "account_lock"} in seen_c_wait
    st_c = read_status(files_c)
    assert st_c["slot"] == {"pool": "codex", "index": 0, "extra": False}
    assert st_c["waiting"] is None
    sl_c.release()


def test_a1_lock_holder_releases_even_if_status_write_fails(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    _, files, _ = _setup_job(tmp_path, cfg, job_id="wf_20261216_010005_000005")
    sw = StatusWriter(files, read_status(files))
    sl = FileLock(cfg.locks_dir / "slot_0.lock")
    se = FileLock(cfg.locks_dir / "session_s.lock")
    assert sl.try_acquire() and se.try_acquire()

    def _boom(*args: Any, **kwargs: Any) -> bool:
        raise RuntimeError("disk gone")

    sw.update = _boom  # type: ignore[method-assign]
    holder = _LockHolder(session=se, slot=sl, sw=sw)
    holder.release_all()
    # Both OS locks MUST be released despite the status write raising.
    assert FileLock(cfg.locks_dir / "slot_0.lock").try_acquire()
    assert FileLock(cfg.locks_dir / "session_s.lock").try_acquire()


# ---------------------------------------------------------------------------
# A2: parked.quota_group in status.json and bounded payloads
# ---------------------------------------------------------------------------

def test_a2_parked_quota_group_exposed_and_preserved(tmp_path: Path) -> None:
    base_pstate = {
        "kind": "quota",
        "since": 1000.0,
        "until": 2000.0,
        "wait_for": [{"quota": {"group": "gemini"}}],
        "poll_seconds": 300,
        "states": {"quota": "exhausted"},
        "park_count": 0,
    }
    assert _build_status_parked({**base_pstate, "quota_group": "gemini"})["quota_group"] == "gemini"
    assert _build_status_parked({**base_pstate, "quota_group": "codex"})["quota_group"] == "codex"
    assert _build_status_parked({**base_pstate, "quota_group": "3p"})["quota_group"] == "3p"
    # Fallback when quota_group key absent: read quota.group, else infer from engine.
    assert _build_status_parked({**base_pstate, "quota": {"group": "3p"}})["quota_group"] == "3p"
    assert _build_status_parked({**base_pstate, "engine": ENGINE_CODEX})["quota_group"] == "codex"
    assert _build_status_parked({**base_pstate, "engine": ENGINE_AGY})["quota_group"] == "gemini"
    assert "quota_group" not in _build_status_parked(base_pstate)

    # Compact fallback in _bound_parked_for_payload keeps kind/reason/quota_group even under tight budget.
    mgr = JobManager(_make_cfg(tmp_path))
    big_parked = _build_status_parked({
        **base_pstate,
        "quota_group": "codex",
        "states": {f"k{i}": {"done": False, "state": "x" * 100} for i in range(40)},
    })
    compact = mgr._bound_parked_for_payload(big_parked, budget=100)
    assert compact["kind"] == "quota"
    assert compact["reason"] == "quota"
    assert compact["quota_group"] == "codex"


# ---------------------------------------------------------------------------
# A3: reverify trace in status.json["brief"] + idempotency
# ---------------------------------------------------------------------------

def test_a3_reverify_brief_trace_and_idempotency(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    ws, files, spec = _setup_job(tmp_path, cfg, job_id="wf_20261216_010010_000010")
    files.stream.write_text(
        json.dumps({"event": "init", "conversation_id": "conv-a3", "init": {"model": "gemini-4-neon-high"}}) + "\n",
        encoding="utf-8",
    )
    report = {"outcome": "success", "summary": "done", "changes": [], "checks": [], "numbers": []}
    prev_ver = {
        "ok": False,
        "flags": ["remote command to a host outside ['gpu-box'] (1x), e.g.: ssh bad-host"],
        "flag_details": [{
            "code": "ssh_host_disallowed",
            "severity": "blocking",
            "text": "remote command to a host outside ['gpu-box'] (1x), e.g.: ssh bad-host",
            "origin": "static",
        }],
        "flags_blocking": 1,
        "flags_info": 0,
        "checked": {},
    }
    atomic_write_json(files.full_result, {
        "job_id": spec["job_id"],
        "status": "SUCCESS",
        "attempt": 1,
        "report": report,
        "verification": prev_ver,
    })
    write_status(files, {
        **read_status(files),
        "status": JobStatus.SUCCESS.value,
        "finished_at": time.time(),
        "brief": {
            "outcome": "success",
            "summary": "done",
            "flags": 1,
            "flags_blocking": 1,
            "flags_info": 0,
        },
    })
    mgr = JobManager(cfg)

    # Dry-run writes nothing to status.json["brief"].
    dry = mgr.reverify_jobs(job_ids=[spec["job_id"]], workspace_dir=ws, dry_run=True)
    assert dry["jobs_changed"] == 1 and dry["jobs_written"] == 0
    assert "reverified_at" not in read_status(files)["brief"]

    # Real write stamps reverified_at, flags_blocking_before, cleared_codes.
    res1 = mgr.reverify_jobs(job_ids=[spec["job_id"]], workspace_dir=ws, dry_run=False)
    assert res1["jobs_changed"] == 1 and res1["jobs_written"] == 1
    brief1 = read_status(files)["brief"]
    assert isinstance(brief1["reverified_at"], str) and brief1["reverified_at"].endswith("Z")
    assert brief1["flags_blocking_before"] == 1
    assert brief1["flags_blocking"] == 0
    assert brief1["flags"] == 0
    assert brief1["flags_info"] == 0
    assert brief1["cleared_codes"] == ["ssh_host_disallowed"]

    # Second run is strictly idempotent: zero changes, zero writes, trace preserved.
    res2 = mgr.reverify_jobs(job_ids=[spec["job_id"]], workspace_dir=ws, dry_run=False)
    assert res2["jobs_changed"] == 0 and res2["jobs_written"] == 0
    assert read_status(files)["brief"] == brief1


# ---------------------------------------------------------------------------
# A4: Auto-retry on agy 404 NOT_FOUND
# ---------------------------------------------------------------------------

def test_a4_config_and_matcher(monkeypatch: pytest.MonkeyPatch) -> None:
    assert is_agy_404_not_found("NOT_FOUND (code 404): Requested entity was not found.")
    assert is_agy_404_not_found("prefix NOT_FOUND (code 404): Requested entity was not found suffix")
    assert is_agy_404_not_found("404 NOT_FOUND: Requested entity was not found.")
    assert is_agy_404_not_found("code 404: Requested entity was not found")
    assert not is_agy_404_not_found("HTTP 404 page not found")
    assert not is_agy_404_not_found("INTERNAL (code 500): temporary error")
    assert not is_agy_404_not_found(None)

    monkeypatch.delenv("ZTC_WF_AGY_404_RETRIES", raising=False)
    assert WorkfusionConfig.from_env().agy_404_retries == DEFAULT_AGY_404_RETRIES
    monkeypatch.setenv("ZTC_WF_AGY_404_RETRIES", "99")
    assert WorkfusionConfig.from_env().agy_404_retries == MAX_AGY_404_RETRIES
    monkeypatch.setenv("ZTC_WF_AGY_404_RETRIES", "0")
    assert WorkfusionConfig.from_env().agy_404_retries == 0
    monkeypatch.setenv("ZTC_WF_AGY_404_RETRIES", "not-a-number")
    assert WorkfusionConfig.from_env().agy_404_retries == DEFAULT_AGY_404_RETRIES


def test_a4_transient_404_auto_retries_and_succeeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(runner, "_AGY_404_RETRY_DELAY_S", 0.05)
    call_log = tmp_path / "calls.jsonl"
    monkeypatch.setenv("FAKE_AGY_MODE", "err_404_once_then_success")
    monkeypatch.setenv("FAKE_AGY_CALL_LOG", str(call_log))
    monkeypatch.setenv("FAKE_AGY_DELAY", "0.01")

    cfg = _make_cfg(tmp_path, agy_404_retries=1, max_continues=5)
    _, files, spec = _setup_job(tmp_path, cfg, job_id="wf_20261216_010020_000020")

    run_job(files.dir)

    st = read_status(files)
    fr = read_json(files.full_result)
    assert st["status"] == JobStatus.SUCCESS.value
    assert st["attempt"] == 2
    assert st["continues"] == 1
    assert st["auto_retries"] == 1
    assert st["slot"] is None and st["waiting"] is None
    assert fr["auto_retries"] == 1
    assert fr["report"]["outcome"] == "success"
    # Attempt 1 archived cleanly, no spurious resolution.json.
    assert (files.attempts_dir / "1" / "status.json").is_file()
    assert (files.attempts_dir / "1" / "full_result.json").is_file()
    assert (files.attempts_dir / "1" / "result_summary.json").is_file()
    assert not files.resolution.exists()
    # Same conversation reused and fixed transport-error note prepended to retry prompt.
    calls = [json.loads(ln) for ln in call_log.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(calls) == 2
    assert calls[1]["conv_in"] == calls[0]["conv"]
    assert calls[1]["prompt"].startswith(AGY_404_RETRY_NOTE)
    assert "prompt.md" in calls[1]["prompt"]
    # Session store turn count incremented properly (reopened_via_continue is False).
    sess = SessionStore(cfg.sessions_file, cfg.locks_dir / "sessions.lock").get(spec["session_key"])
    assert sess is not None and sess["turns"] == 1
    # Runner log mentions auto-retry.
    assert "agy 404 auto-retry #1" in files.runner_log.read_text(encoding="utf-8")


def test_a4_stderr_only_404_with_empty_result_error_auto_retries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(runner, "_AGY_404_RETRY_DELAY_S", 0.05)
    call_log = tmp_path / "calls_stderr404.jsonl"
    monkeypatch.setenv("FAKE_AGY_MODE", "err_404_stderr_only_then_success")
    monkeypatch.setenv("FAKE_AGY_CALL_LOG", str(call_log))
    monkeypatch.setenv("FAKE_AGY_DELAY", "0.01")

    cfg = _make_cfg(tmp_path, agy_404_retries=1, max_continues=5)
    _, files, _ = _setup_job(tmp_path, cfg, job_id="wf_20261216_010029_000029")
    run_job(files.dir)
    st = read_status(files)
    assert st["status"] == JobStatus.SUCCESS.value
    assert st["attempt"] == 2 and st["auto_retries"] == 1
    assert len(call_log.read_text(encoding="utf-8").splitlines()) == 2


def test_a4_repeated_404_fails_with_new_session_key_hint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(runner, "_AGY_404_RETRY_DELAY_S", 0.05)
    call_log = tmp_path / "calls_rep.jsonl"
    monkeypatch.setenv("FAKE_AGY_MODE", "err_404_always")
    monkeypatch.setenv("FAKE_AGY_CALL_LOG", str(call_log))
    monkeypatch.setenv("FAKE_AGY_DELAY", "0.01")

    cfg = _make_cfg(tmp_path, agy_404_retries=1, max_continues=5)
    _, files, _ = _setup_job(tmp_path, cfg, job_id="wf_20261216_010021_000021")

    run_job(files.dir)

    st = read_status(files)
    assert st["status"] == JobStatus.FAILED.value
    assert st["attempt"] == 2
    assert st["auto_retries"] == 1
    assert "repeated 404 on this conversation" in st["error"]
    assert "new session_key" in st["error"]
    calls = [json.loads(ln) for ln in call_log.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(calls) == 2


def test_a4_disabled_or_non_404_or_step_only_404_never_retries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(runner, "_AGY_404_RETRY_DELAY_S", 0.05)
    monkeypatch.setenv("FAKE_AGY_DELAY", "0.01")

    # 1. ZTC_WF_AGY_404_RETRIES=0 -> fails on call 1, no retry, no "repeated 404" hint.
    cl1 = tmp_path / "c1.jsonl"
    monkeypatch.setenv("FAKE_AGY_MODE", "err_404_always")
    monkeypatch.setenv("FAKE_AGY_CALL_LOG", str(cl1))
    cfg0 = _make_cfg(tmp_path / "d0", agy_404_retries=0)
    _, f0, _ = _setup_job(tmp_path / "d0", cfg0, job_id="wf_20261216_010022_000022")
    run_job(f0.dir)
    st0 = read_status(f0)
    assert st0["status"] == JobStatus.FAILED.value
    assert st0["attempt"] == 1 and not st0.get("auto_retries")
    assert "repeated 404" not in (st0.get("error") or "")
    assert len(cl1.read_text(encoding="utf-8").splitlines()) == 1

    # 2. Non-404 error (500) -> no retry.
    cl2 = tmp_path / "c2.jsonl"
    monkeypatch.setenv("FAKE_AGY_MODE", "err_500_always")
    monkeypatch.setenv("FAKE_AGY_CALL_LOG", str(cl2))
    cfg1 = _make_cfg(tmp_path / "d1", agy_404_retries=1)
    _, f1, _ = _setup_job(tmp_path / "d1", cfg1, job_id="wf_20261216_010023_000023")
    run_job(f1.dir)
    assert read_status(f1)["attempt"] == 1
    assert len(cl2.read_text(encoding="utf-8").splitlines()) == 1

    # 3. Mid-turn step error had 404, final result error is 500 -> no retry (strict result.error check).
    cl3 = tmp_path / "c3.jsonl"
    monkeypatch.setenv("FAKE_AGY_MODE", "err_404_in_step_then_500")
    monkeypatch.setenv("FAKE_AGY_CALL_LOG", str(cl3))
    cfg2 = _make_cfg(tmp_path / "d2", agy_404_retries=1)
    _, f2, _ = _setup_job(tmp_path / "d2", cfg2, job_id="wf_20261216_010024_000024")
    run_job(f2.dir)
    assert read_status(f2)["attempt"] == 1
    assert len(cl3.read_text(encoding="utf-8").splitlines()) == 1


def test_a4_cancel_during_retry_pause_and_nudge_early_wake(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FAKE_AGY_DELAY", "0.01")

    # 1. Cancel during 404 retry pause -> CANCELLED immediately, prior 404 recorded, continues stays 0.
    monkeypatch.setattr(runner, "_AGY_404_RETRY_DELAY_S", 10.0)
    cl_c = tmp_path / "c_cancel.jsonl"
    monkeypatch.setenv("FAKE_AGY_MODE", "err_404_once_then_success")
    monkeypatch.setenv("FAKE_AGY_CALL_LOG", str(cl_c))
    cfg_c = _make_cfg(tmp_path / "dc", agy_404_retries=1)
    _, fc, _ = _setup_job(tmp_path / "dc", cfg_c, job_id="wf_20261216_010025_000025")

    def _cancel_in_pause() -> None:
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            wf = str(read_status(fc).get("waiting_for") or "")
            if "agy 404" in wf:
                fc.cancel.write_text("stop now", encoding="utf-8")
                return
            time.sleep(0.05)

    tc = threading.Thread(target=_cancel_in_pause, daemon=True)
    tc.start()
    run_job(fc.dir)
    tc.join(timeout=5)
    st_c = read_status(fc)
    assert st_c["status"] == JobStatus.CANCELLED.value
    assert st_c["attempt"] == 1 and st_c["continues"] == 0 and not st_c.get("auto_retries")
    assert "404" in (st_c.get("error") or "")

    # 2. Supervisor nudge during pause wakes early and appends message to retry prompt.
    cl_n = tmp_path / "c_nudge.jsonl"
    monkeypatch.setenv("FAKE_AGY_CALL_LOG", str(cl_n))
    cfg_n = _make_cfg(tmp_path / "dn", agy_404_retries=1)
    _, fn, _ = _setup_job(tmp_path / "dn", cfg_n, job_id="wf_20261216_010026_000026")

    def _nudge_in_pause() -> None:
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            wf = str(read_status(fn).get("waiting_for") or "")
            if "agy 404" in wf:
                append_supervisor_decision(fn, action="nudge", by="coordinator", message="check output_x")
                return
            time.sleep(0.05)

    tn = threading.Thread(target=_nudge_in_pause, daemon=True)
    tn.start()
    t0 = time.monotonic()
    run_job(fn.dir)
    elapsed = time.monotonic() - t0
    tn.join(timeout=5)
    assert elapsed < 5.0  # woke early, did not wait full 10s
    st_n = read_status(fn)
    assert st_n["status"] == JobStatus.SUCCESS.value and st_n["auto_retries"] == 1
    calls_n = [json.loads(ln) for ln in cl_n.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(calls_n) == 2 and "check output_x" in calls_n[1]["prompt"]


def test_a4_per_turn_budget_across_park_and_max_continues_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(runner, "_AGY_404_RETRY_DELAY_S", 0.05)
    monkeypatch.setattr(runner, "_park_sleep_seconds", lambda _s: 0.05)
    monkeypatch.setattr(
        runner, "_probe_park_host",
        lambda host, gq_ids, paths, gq_root, timeout, tick_cb: (
            True, {f"{host}:gq:{j}": {"kind": "gq", "host": host, "id": j, "state": "done", "done": True} for j in gq_ids}, None
        ),
    )
    monkeypatch.setenv("FAKE_AGY_MODE", "err_404_then_park_then_404")
    monkeypatch.setenv("FAKE_AGY_DELAY", "0.01")

    # With agy_404_retries=1 and max_continues=5: turn 1 gets 1 retry, parks, turn 2 gets its own 1 retry -> SUCCESS!
    cl1 = tmp_path / "p_ok.jsonl"
    monkeypatch.setenv("FAKE_AGY_CALL_LOG", str(cl1))
    cfg_ok = _make_cfg(tmp_path / "pok", agy_404_retries=1, max_continues=5)
    _, f_ok, _ = _setup_job(tmp_path / "pok", cfg_ok, job_id="wf_20261216_010027_000027")
    run_job(f_ok.dir)
    st_ok = read_status(f_ok)
    assert st_ok["status"] == JobStatus.SUCCESS.value
    assert st_ok["auto_retries"] == 2
    assert st_ok["continues"] == 2
    assert st_ok["attempt"] == 3
    calls_ok = [json.loads(ln) for ln in cl1.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(calls_ok) == 4
    # Call 4 (post-park 404 retry) must reference park_resume_1.md with the transport-error note!
    assert calls_ok[3]["prompt"].startswith(AGY_404_RETRY_NOTE)
    assert "park_resume_1.md" in calls_ok[3]["prompt"]

    # With max_continues=1: turn 1 consumes the single continue budget, turn 2 skips auto-retry and fails.
    cl2 = tmp_path / "p_cap.jsonl"
    monkeypatch.setenv("FAKE_AGY_CALL_LOG", str(cl2))
    cfg_cap = _make_cfg(tmp_path / "pcap", agy_404_retries=1, max_continues=1)
    _, f_cap, _ = _setup_job(tmp_path / "pcap", cfg_cap, job_id="wf_20261216_010028_000028")
    run_job(f_cap.dir)
    st_cap = read_status(f_cap)
    assert st_cap["status"] == JobStatus.FAILED.value
    assert st_cap["auto_retries"] == 1 and st_cap["continues"] == 1
    assert "max_continues reached" in f_cap.runner_log.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# A5: server_job_log_pending vs server_job_log_missing + reverify --remote
# ---------------------------------------------------------------------------

def test_a5_registry_park_ready_and_claimed_state() -> None:
    assert FLAG_SEVERITIES["server_job_log_pending"] == "info"
    assert FLAG_SEVERITIES["server_job_log_missing"] == "blocking"
    assert "server_job_log_pending" in _ALWAYS_REMOTE_PROBE_CODES
    assert "server_job_log_pending" not in _STATIC_REVERIFY_CODES
    assert classify_legacy_flag("log of server job j1 not yet written (gq state=pending): /x.log") == (
        "server_job_log_pending", "info",
    )
    assert classify_legacy_flag("log of server job j1 not found: /x.log") == (
        "server_job_log_missing", "blocking",
    )
    assert "ready" in GQ_SCAN_DIRS and "ready" in GQ_NON_TERMINAL_DIRS
    assert classify_gq_state("ready", None, None) == ("ready", False)
    # _claimed_state must NOT match "ready" inside ordinary prose like "already queued".
    assert _claimed_state("already submitted") == "submitted"


@pytest.mark.parametrize("gq_state", ["pending", "ready", "blocked", "held", "running"])
def test_a5_active_gq_state_downgrades_missing_log_to_info(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, gq_state: str,
) -> None:
    def _fake_probe(host: str, md5_paths, log_paths, gq_ids, gq_root: str, timeout: float = 60.0):
        out = {("LOG", p): "MISSING" for p in log_paths}
        for j in gq_ids:
            out[("GQ", j)] = gq_state
        return out

    monkeypatch.setattr(verify_mod, "remote_probe", _fake_probe)
    stream = tmp_path / "s.ndjson"
    stream.write_text("", encoding="utf-8")
    report = {
        "outcome": "success",
        "server_jobs": [{"host": "gpu-box", "id": "job_a", "kind": "gq", "state": "queued", "log": "/logs/job_a.log"}],
    }
    ver = verify_report(
        report=report, ev=load_evidence(stream), job_id="wf_a5", read_only=False, fuse_mode="off",
        artifacts_dir=str(tmp_path / "art"), ssh_hosts=["gpu-box"], launches=[], gq_root="/opt/gq", remote=True,
    )
    assert ver["flags_blocking"] == 0
    assert ver["flags_info"] == 1
    assert ver["flag_details"][0]["code"] == "server_job_log_pending"
    assert f"gq state={gq_state}" in ver["flag_details"][0]["text"]


@pytest.mark.parametrize("gq_state", ["done", "failed", "cancelled", "archived", "MISSING"])
def test_a5_terminal_or_unknown_gq_keeps_blocking_log_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, gq_state: str,
) -> None:
    def _fake_probe(host: str, md5_paths, log_paths, gq_ids, gq_root: str, timeout: float = 60.0):
        out = {("LOG", p): "MISSING" for p in log_paths}
        for j in gq_ids:
            out[("GQ", j)] = gq_state
        return out

    monkeypatch.setattr(verify_mod, "remote_probe", _fake_probe)
    stream = tmp_path / "s2.ndjson"
    stream.write_text("", encoding="utf-8")
    report = {
        "outcome": "success",
        "server_jobs": [{"host": "gpu-box", "id": "job_b", "kind": "gq", "state": "done", "log": "/logs/job_b.log"}],
    }
    ver = verify_report(
        report=report, ev=load_evidence(stream), job_id="wf_a5b", read_only=False, fuse_mode="off",
        artifacts_dir=str(tmp_path / "art"), ssh_hosts=["gpu-box"], launches=[], gq_root="/opt/gq", remote=True,
    )
    codes = [d["code"] for d in ver["flag_details"]]
    assert "server_job_log_missing" in codes
    assert "server_job_log_pending" not in codes
    assert ver["flags_blocking"] >= 1


def test_a5_remote_probe_script_ordering_and_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    captured_stdin: list[str] = []

    class _FakeProc:
        returncode = 0
        pid = 1234

        def communicate(self, data: bytes, timeout: float = 60.0) -> tuple[bytes, bytes]:
            captured_stdin.append(data.decode("utf-8"))
            return (
                b"GQ\tjob_ok\thold\nGQ\tjob_arc\tarchive\nGQ\t12345\tready\nLOG\t/logs/job_ok.log\tMISSING\n",
                b"",
            )

    monkeypatch.setattr(verify_mod.subprocess, "Popen", lambda *a, **k: _FakeProc())
    res = verify_mod.remote_probe(
        "gpu-box", [], ["/logs/job_ok.log"], ["job_ok", "job_arc", 12345, "job_nl\n", "../evil", "bad;id"], "~/gq",
    )
    assert len(captured_stdin) == 1
    script = captured_stdin[0]
    # GQ probed BEFORE LOG, invalid ids (incl. trailing newline) rejected, numeric ids allowed, tilde expanded.
    assert script.index("GQ\\t") < script.index("LOG\\t")
    assert "../evil" not in script and "bad;id" not in script and "job_nl" not in script
    assert "12345.json" in script
    assert '"$HOME"/gq' in script
    # Normalized states via classify_gq_state.
    assert res[("GQ", "job_ok")] == "held"
    assert res[("GQ", "job_arc")] == "archived"
    assert res[("GQ", "12345")] == "ready"
    assert res[("LOG", "/logs/job_ok.log")] == "MISSING"


def test_a5_reverify_offline_vs_remote_no_drift_and_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _make_cfg(tmp_path)
    ws, files, spec = _setup_job(tmp_path, cfg, job_id="wf_20261216_010030_000030")
    files.stream.write_text("", encoding="utf-8")
    report = {
        "outcome": "success",
        "summary": "launched jobs",
        "changes": [{"host": "local", "path": str(ws / "deleted_later.py"), "what": "removed later"}],
        "checks": [],
        "numbers": [],
        "server_jobs": [
            {"host": "gpu-box", "id": "j_now_ok", "kind": "gq", "state": "queued", "log": "/logs/j_now_ok.log"},
            {"host": "gpu-box", "id": "j_pending", "kind": "gq", "state": "queued", "log": "/logs/j_pending.log"},
            {"host": "gpu-box", "id": "j_failed", "kind": "gq", "state": "queued", "log": "/logs/j_failed.log"},
            {"host": "gpu-box", "id": "j_was_clean", "kind": "gq", "state": "queued", "log": "/logs/j_was_clean.log"},
        ],
    }
    prev_ver = {
        "ok": False,
        "flags": [
            "log of server job j_now_ok not found: /logs/j_now_ok.log",
            "log of server job j_pending not found: /logs/j_pending.log",
            "log of server job j_failed not found: /logs/j_failed.log",
        ],
        "flag_details": [
            {"code": "server_job_log_missing", "severity": "blocking", "text": "log of server job j_now_ok not found: /logs/j_now_ok.log", "origin": "remote_probe"},
            {"code": "server_job_log_missing", "severity": "blocking", "text": "log of server job j_pending not found: /logs/j_pending.log", "origin": "remote_probe"},
            {"code": "server_job_log_missing", "severity": "blocking", "text": "log of server job j_failed not found: /logs/j_failed.log", "origin": "remote_probe"},
        ],
        "flags_blocking": 3,
        "flags_info": 0,
        "checked": {},
    }
    atomic_write_json(files.full_result, {
        "job_id": spec["job_id"],
        "status": "SUCCESS",
        "attempt": 1,
        "report": report,
        "verification": prev_ver,
    })
    write_status(files, {
        **read_status(files),
        "status": JobStatus.SUCCESS.value,
        "finished_at": time.time(),
        "brief": {"outcome": "success", "summary": "launched jobs", "flags": 3, "flags_blocking": 3, "flags_info": 0},
    })
    mgr = JobManager(cfg)

    # 1. Offline reverify carries all 3 server_job_log_missing forward without SSH.
    off = mgr.reverify_jobs(job_ids=[spec["job_id"]], workspace_dir=ws, remote=False, dry_run=True)
    assert off["blocking_before_total"] == 3 and off["blocking_after_total"] == 3

    # 2. Remote reverify probes ONLY previously flagged server jobs (never invents change_missing or drift on j_was_clean).
    probed_gqs: list[str] = []

    def _remote_ok(host: str, md5_paths, log_paths, gq_ids, gq_root: str, timeout: float = 60.0):
        probed_gqs.extend(gq_ids)
        return {
            ("LOG", "/logs/j_now_ok.log"): "OK",
            ("GQ", "j_now_ok"): "done",
            ("LOG", "/logs/j_pending.log"): "MISSING",
            ("GQ", "j_pending"): "pending",
            ("LOG", "/logs/j_failed.log"): "MISSING",
            ("GQ", "j_failed"): "failed",
        }

    monkeypatch.setattr(verify_mod, "remote_probe", _remote_ok)
    rem = mgr.reverify_jobs(job_ids=[spec["job_id"]], workspace_dir=ws, remote=True, dry_run=True)
    assert "j_was_clean" not in probed_gqs
    assert rem["blocking_before_total"] == 3 and rem["blocking_after_total"] == 1
    assert rem["info_before_total"] == 0 and rem["info_after_total"] == 1
    row = rem["jobs"][0]
    assert "change_missing" not in row["after_codes"]
    assert "server_job_log_pending" in row["after_codes"]
    assert "server_job_log_missing" in row["after_codes"]

    # 3. SSH error during remote reverify fails closed: emits server_check_failed AND keeps all 3 prior blocking flags.
    def _remote_fail(*args: Any, **kwargs: Any):
        raise RuntimeError("ssh refused")

    monkeypatch.setattr(verify_mod, "remote_probe", _remote_fail)
    rem_err = mgr.reverify_jobs(job_ids=[spec["job_id"]], workspace_dir=ws, remote=True, dry_run=True)
    assert rem_err["blocking_after_total"] == 4
    assert "server_check_failed" in rem_err["jobs"][0]["after_codes"]
    assert rem_err["jobs"][0]["after_codes"].count("server_job_log_missing") == 3
