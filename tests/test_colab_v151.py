"""The Colab idle reaper must not stop a runtime right after its owner job resumes.

Covers: post-resume grace measured from the resume (runner `resumed_at` stamp), owner state changes
observed across reconcile passes (legacy runners without the stamp), runner restarts, owner changes
inside one reconcile pass, the configurable grace, and that truly idle runtimes are still reaped.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Optional

import pytest

from tests import test_colab as base
from tests.fake_colab import _load_state
from ztc_workfusion import __version__, colab
from ztc_workfusion.config import DEFAULT_COLAB_RESUME_GRACE_MIN, WorkfusionConfig
from ztc_workfusion.fsutil import atomic_write_json, read_json
from ztc_workfusion.jobstore import JobFiles


@pytest.fixture(autouse=True)
def _release_locks_held_by_base_helpers():
    yield
    while base._HELD_LOCKS:
        lk = base._HELD_LOCKS.pop()
        try:
            lk.release()
        except Exception:
            pass


IDLE_MIN = 20.0
NEVER_BUSY = lambda _c, _s: False  # noqa: E731 - the training on the runtime has ended


def _live_names(fstate: Path) -> set[str]:
    return {s["name"] for s in _load_state(fstate)["sessions"].values()}


def _status_path(cfg: WorkfusionConfig, job_id: str) -> Path:
    return JobFiles(base._job_dir(cfg, job_id)).status


def _patch_status(cfg: WorkfusionConfig, job_id: str, **fields: Any) -> None:
    p = _status_path(cfg, job_id)
    st = read_json(p, default={}) or {}
    for k, v in fields.items():
        if v is None:
            st.pop(k, None)
        else:
            st[k] = v
    atomic_write_json(p, st)


def _age_runtime(cfg: WorkfusionConfig, name: str, last_exec_at: float) -> None:
    reg = read_json(cfg.colab_runtimes_file, default={})
    rec = reg["runtimes"][name]
    rec["last_activity_at"] = last_exec_at
    rec["created_at"] = last_exec_at - 60.0
    rec.pop("last_busy_seen_at", None)
    atomic_write_json(cfg.colab_runtimes_file, reg)


def _rec(cfg: WorkfusionConfig, name: str) -> dict[str, Any]:
    return read_json(cfg.colab_runtimes_file, default={})["runtimes"][name]


def _parked_job_with_old_runtime(
    tmp_path: Path, job_id: str, **cfg_overrides: Any
) -> tuple[WorkfusionConfig, Path, str, float]:
    """A parked job whose runtime ran a long training: last exec 140 min before `t0`."""
    cfg, fstate, _ = base._make_cfg(tmp_path, colab_idle_min=IDLE_MIN, **cfg_overrides)
    t0 = 1_900_000_000.0
    base._register_job(
        cfg, job_id, status="PARKED", budget_cu=500.0,
        parked={"since": t0 - 9000.0, "until": t0 + 36000.0},
    )
    _patch_status(cfg, job_id, runner_started_at=t0 - 10000.0)
    r = colab.create_runtime(cfg, base._ctx(cfg, job_id), accelerator="T4", now_fn=lambda: t0 - 9000.0)
    name = r["session"]
    _age_runtime(cfg, name, t0 - 140 * 60.0)
    # While parked: exempt from idle reaping (unchanged v1.5.0 behaviour).
    colab.reconcile_and_reap(cfg, busy_check_fn=NEVER_BUSY, now_fn=lambda: t0)
    assert name in _live_names(fstate)
    return cfg, fstate, name, t0


# ---------------------------------------------------------------------------- the reported incident


def test_resumed_owner_with_stamp_gets_grace_from_resume_not_from_last_exec(tmp_path: Path) -> None:
    jid = "wf_20261212_000000_a15101"
    cfg, fstate, name, t0 = _parked_job_with_old_runtime(tmp_path, jid)

    # The park wakes (training ended): the runner writes RUNNING + resumed_at in one status write.
    t_resume = t0 + 600.0
    _patch_status(cfg, jid, status="RUNNING", parked=None, resumed_at=t_resume)

    # ~25 s later the reaper runs. v1.5.0 stopped the runtime here (`idle_timeout`, last exec 150 min old).
    out = colab.reconcile_and_reap(cfg, busy_check_fn=NEVER_BUSY, now_fn=lambda: t_resume + 25.0)
    assert name in _live_names(fstate)
    assert not out["reaped"]
    assert _rec(cfg, name)["state"] == "active"

    # Still protected just before the grace ends (default grace = idle limit = 20 min).
    colab.reconcile_and_reap(cfg, busy_check_fn=NEVER_BUSY, now_fn=lambda: t_resume + 19 * 60.0)
    assert name in _live_names(fstate)

    # A busy runtime is never reaped after the grace either.
    colab.reconcile_and_reap(cfg, busy_check_fn=lambda _c, _s: True, now_fn=lambda: t_resume + 21 * 60.0)
    assert name in _live_names(fstate)


def test_truly_idle_runtime_is_reaped_once_the_grace_has_passed(tmp_path: Path) -> None:
    jid = "wf_20261212_000000_a15102"
    cfg, fstate, name, t0 = _parked_job_with_old_runtime(tmp_path, jid)
    t_resume = t0 + 600.0
    _patch_status(cfg, jid, status="RUNNING", parked=None, resumed_at=t_resume)
    colab.reconcile_and_reap(cfg, busy_check_fn=NEVER_BUSY, now_fn=lambda: t_resume + 25.0)
    assert name in _live_names(fstate)

    # Nobody used the runtime during the grace -> the protection against idle runtimes still applies.
    out = colab.reconcile_and_reap(cfg, busy_check_fn=NEVER_BUSY, now_fn=lambda: t_resume + 21 * 60.0)
    assert name not in _live_names(fstate)
    assert [r["reason"] for r in out["reaped"]] == ["idle_timeout"]
    assert _rec(cfg, name)["stop_reason"] == "idle_timeout"


def test_exec_during_grace_moves_idle_clock_as_before(tmp_path: Path) -> None:
    jid = "wf_20261212_000000_a15103"
    cfg, fstate, name, t0 = _parked_job_with_old_runtime(tmp_path, jid)
    t_resume = t0 + 600.0
    _patch_status(cfg, jid, status="RUNNING", parked=None, resumed_at=t_resume)
    # The resumed agent saves its results 5 min after the resume (an exec records activity).
    reg = read_json(cfg.colab_runtimes_file, default={})
    reg["runtimes"][name]["last_activity_at"] = t_resume + 300.0
    atomic_write_json(cfg.colab_runtimes_file, reg)
    colab.reconcile_and_reap(cfg, busy_check_fn=NEVER_BUSY, now_fn=lambda: t_resume + 22 * 60.0)
    assert name in _live_names(fstate)  # 17 min since the last exec < 20 min idle limit
    colab.reconcile_and_reap(cfg, busy_check_fn=NEVER_BUSY, now_fn=lambda: t_resume + 26 * 60.0)
    assert name not in _live_names(fstate)


# ---------------------------------------------------------------------------- legacy runner (no resume stamp)


def test_owner_leaving_park_without_stamp_is_never_reaped_in_that_pass(tmp_path: Path) -> None:
    jid = "wf_20261212_000000_a15104"
    cfg, fstate, name, t0 = _parked_job_with_old_runtime(tmp_path, jid)
    assert _rec(cfg, name)["owner_seen"]["parked"] is True

    # A legacy runner leaves the park without `resumed_at`.
    t1 = t0 + 900.0
    _patch_status(cfg, jid, status="RUNNING", parked=None)
    colab.reconcile_and_reap(cfg, busy_check_fn=NEVER_BUSY, now_fn=lambda: t1)
    assert name in _live_names(fstate)
    rec = _rec(cfg, name)
    assert rec["idle_grace_from"] == pytest.approx(t1)
    assert rec["idle_grace_reason"] == "owner_left_park"
    assert rec["owner_seen"]["parked"] is False

    # Grace measured from the observed change.
    colab.reconcile_and_reap(cfg, busy_check_fn=NEVER_BUSY, now_fn=lambda: t1 + 19 * 60.0)
    assert name in _live_names(fstate)
    colab.reconcile_and_reap(cfg, busy_check_fn=NEVER_BUSY, now_fn=lambda: t1 + 21 * 60.0)
    assert name not in _live_names(fstate)


def test_quota_wait_resume_and_runner_restart_open_a_grace(tmp_path: Path) -> None:
    cfg, fstate, _ = base._make_cfg(tmp_path, colab_idle_min=IDLE_MIN)
    t0 = 1_900_000_000.0
    jid = "wf_20261212_000000_a15105"
    base._register_job(cfg, jid, status="RUNNING", budget_cu=500.0)
    _patch_status(cfg, jid, runner_started_at=t0 - 20000.0)
    r = colab.create_runtime(cfg, base._ctx(cfg, jid), accelerator="T4", now_fn=lambda: t0 - 19000.0)
    name = r["session"]
    _age_runtime(cfg, name, t0 - 300.0)
    colab.reconcile_and_reap(cfg, busy_check_fn=NEVER_BUSY, now_fn=lambda: t0)
    assert name in _live_names(fstate)

    # Quota wait (PARKED) for 2 h, then the runner process is restarted (recover) and resumes.
    _patch_status(cfg, jid, status="PARKED", parked={"since": t0 + 60.0, "until": t0 + 90000.0})
    colab.reconcile_and_reap(cfg, busy_check_fn=NEVER_BUSY, now_fn=lambda: t0 + 3600.0)
    assert name in _live_names(fstate)
    t_restart = t0 + 7200.0
    _patch_status(cfg, jid, status="RUNNING", parked=None, runner_started_at=t_restart, runner_pid=os.getpid())
    colab.reconcile_and_reap(cfg, busy_check_fn=NEVER_BUSY, now_fn=lambda: t_restart + 30.0)
    assert name in _live_names(fstate)
    colab.reconcile_and_reap(cfg, busy_check_fn=NEVER_BUSY, now_fn=lambda: t_restart + 10 * 60.0)
    assert name in _live_names(fstate)
    colab.reconcile_and_reap(cfg, busy_check_fn=NEVER_BUSY, now_fn=lambda: t_restart + 21 * 60.0)
    assert name not in _live_names(fstate)


def test_runner_restart_alone_opens_grace_from_runner_start(tmp_path: Path) -> None:
    cfg, fstate, _ = base._make_cfg(tmp_path, colab_idle_min=IDLE_MIN)
    t0 = 1_900_000_000.0
    jid = "wf_20261212_000000_a15106"
    base._register_job(cfg, jid, status="RUNNING", budget_cu=500.0)
    # Runner process restarted 40 s ago; the runtime's last exec was 3 h ago.
    _patch_status(cfg, jid, runner_started_at=t0 - 40.0)
    r = colab.create_runtime(cfg, base._ctx(cfg, jid), accelerator="T4", now_fn=lambda: t0 - 12000.0)
    name = r["session"]
    _age_runtime(cfg, name, t0 - 3 * 3600.0)
    colab.reconcile_and_reap(cfg, busy_check_fn=NEVER_BUSY, now_fn=lambda: t0)
    assert name in _live_names(fstate)


# ---------------------------------------------------------------------------- change inside one pass


def test_owner_change_during_the_busy_probe_cancels_the_idle_stop(tmp_path: Path) -> None:
    # Grace 0 isolates the same-pass rule from the grace window.
    cfg, fstate, _ = base._make_cfg(tmp_path, colab_idle_min=IDLE_MIN, colab_resume_grace_min=0.0)
    t0 = 1_900_000_000.0
    jid = "wf_20261212_000000_a15107"
    base._register_job(cfg, jid, status="RUNNING", budget_cu=500.0)
    _patch_status(cfg, jid, runner_started_at=t0 - 20000.0, runner_pid=os.getpid())
    r = colab.create_runtime(cfg, base._ctx(cfg, jid), accelerator="T4", now_fn=lambda: t0 - 19000.0)
    name = r["session"]
    _age_runtime(cfg, name, t0 - 3 * 3600.0)

    def _probe_then_owner_restarts(_c: colab.ColabClient, _s: str) -> Optional[bool]:
        # While the probe runs, the owner's runner is restarted (new start time).
        _patch_status(cfg, jid, runner_started_at=t0 + 1.0)
        return False

    out = colab.reconcile_and_reap(cfg, busy_check_fn=_probe_then_owner_restarts, now_fn=lambda: t0)
    assert name in _live_names(fstate)
    assert not out["reaped"]

    # Next pass: its Step 1 is the first to record the restarted owner -> still no idle stop.
    colab.reconcile_and_reap(cfg, busy_check_fn=NEVER_BUSY, now_fn=lambda: t0 + 120.0)
    assert name in _live_names(fstate)
    assert _rec(cfg, name)["idle_grace_reason"] == "owner_runner_restarted"

    # Pass after that: no further change, grace 0 -> the idle runtime is reaped (protection kept).
    out3 = colab.reconcile_and_reap(cfg, busy_check_fn=NEVER_BUSY, now_fn=lambda: t0 + 240.0)
    assert name not in _live_names(fstate)
    assert [x["reason"] for x in out3["reaped"]] == ["idle_timeout"]


def test_first_observation_is_not_a_state_change_and_idle_running_is_reaped(tmp_path: Path) -> None:
    cfg, fstate, _ = base._make_cfg(tmp_path, colab_idle_min=IDLE_MIN)
    t0 = 1_900_000_000.0
    jid = "wf_20261212_000000_a15108"
    base._register_job(cfg, jid, status="RUNNING", budget_cu=500.0)
    _patch_status(cfg, jid, runner_started_at=t0 - 20000.0)
    r = colab.create_runtime(cfg, base._ctx(cfg, jid), accelerator="T4", now_fn=lambda: t0 - 19000.0)
    name = r["session"]
    _age_runtime(cfg, name, t0 - 3 * 3600.0)
    reg = read_json(cfg.colab_runtimes_file, default={})
    reg["runtimes"][name].pop("owner_seen", None)  # record written by v1.5.0
    atomic_write_json(cfg.colab_runtimes_file, reg)
    out = colab.reconcile_and_reap(cfg, busy_check_fn=NEVER_BUSY, now_fn=lambda: t0)
    assert name not in _live_names(fstate)
    assert [x["reason"] for x in out["reaped"]] == ["idle_timeout"]


def test_parked_owner_still_exempt_and_budget_cap_still_applies(tmp_path: Path) -> None:
    jid = "wf_20261212_000000_a15109"
    cfg, fstate, name, t0 = _parked_job_with_old_runtime(tmp_path, jid)
    colab.reconcile_and_reap(cfg, busy_check_fn=NEVER_BUSY, now_fn=lambda: t0 + 5 * 3600.0)
    assert name in _live_names(fstate)
    reg = read_json(cfg.colab_runtimes_file, default={})
    reg["job_cu"][jid] = 501.0
    atomic_write_json(cfg.colab_runtimes_file, reg)
    out = colab.reconcile_and_reap(cfg, busy_check_fn=NEVER_BUSY, now_fn=lambda: t0 + 5 * 3600.0 + 60.0)
    assert name not in _live_names(fstate)
    assert [x["reason"] for x in out["reaped"]] == ["budget_exceeded"]


# ---------------------------------------------------------------------------- configuration


def test_resume_grace_setting_env_policy_and_frozen_roundtrip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ZTC_WF_STATE_DIR", str(tmp_path / "st"))
    monkeypatch.delenv("ZTC_WF_COLAB_RESUME_GRACE_MIN", raising=False)
    monkeypatch.setenv("ZTC_WF_COLAB_IDLE_MIN", "30")
    cfg = WorkfusionConfig.from_env()
    assert cfg.colab_resume_grace_min == DEFAULT_COLAB_RESUME_GRACE_MIN == -1.0
    assert colab.effective_resume_grace_min(colab.policy_from_config(cfg)) == 30.0

    for raw, want in (("45", 45.0), ("0", 0.0), ("-5", -1.0), ("99999", 1440.0), ("nope", -1.0)):
        monkeypatch.setenv("ZTC_WF_COLAB_RESUME_GRACE_MIN", raw)
        assert WorkfusionConfig.from_env().colab_resume_grace_min == want

    monkeypatch.setenv("ZTC_WF_COLAB_RESUME_GRACE_MIN", "45")
    cfg45 = WorkfusionConfig.from_env()
    frozen = colab.policy_to_runtime_dict(cfg45)
    assert frozen["resume_grace_min"] == 45.0
    assert colab.policy_from_dict(frozen, cfg).resume_grace_min == 45.0
    rt = {"state_dir": str(tmp_path / "st"), "colab": frozen}
    assert colab.config_from_runner_rt(rt).colab_resume_grace_min == 45.0

    # A spec frozen by v1.5.0 has no key: the runner falls back to its live env, then to the default.
    legacy = dict(frozen)
    legacy.pop("resume_grace_min")
    assert colab.config_from_runner_rt({"state_dir": str(tmp_path / "st"), "colab": legacy}).colab_resume_grace_min == 45.0
    monkeypatch.delenv("ZTC_WF_COLAB_RESUME_GRACE_MIN")
    assert colab.config_from_runner_rt({"state_dir": str(tmp_path / "st"), "colab": legacy}).colab_resume_grace_min == -1.0

    with pytest.raises(ValueError):
        WorkfusionConfig(state_dir=tmp_path / "st2", colab_resume_grace_min=float("nan"))


def test_configured_grace_shorter_than_idle_limit(tmp_path: Path) -> None:
    jid = "wf_20261212_000000_a15110"
    cfg, fstate, name, t0 = _parked_job_with_old_runtime(tmp_path, jid, colab_resume_grace_min=5.0)
    t_resume = t0 + 600.0
    _patch_status(cfg, jid, status="RUNNING", parked=None, resumed_at=t_resume)
    colab.reconcile_and_reap(cfg, busy_check_fn=NEVER_BUSY, now_fn=lambda: t_resume + 4 * 60.0)
    assert name in _live_names(fstate)
    colab.reconcile_and_reap(cfg, busy_check_fn=NEVER_BUSY, now_fn=lambda: t_resume + 6 * 60.0)
    assert name not in _live_names(fstate)


def test_resume_grace_version() -> None:
    assert tuple(int(x) for x in __version__.split(".")) >= (1, 6, 0)
