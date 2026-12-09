"""Comprehensive unit and integration tests for ztc-workfusion v1.2.0:
- Part A: Runner-side file-based Colab exec relay (zero-trust, claim-once, timeouts, concurrency,
  crash recovery, heartbeat staleness, output head+tail cap & secret redaction, audit log,
  and real loopback 403-on-WebSocket HTTP proxy simulation).
- Part B: Google Drive data cache & Drive-staged transfers (narrowed drive.file token exact scope,
  _NoRedirectHandler on 302/308, quota project enforcement, zero-disk resumable upload with
  308/Range partial acks / drop recovery / 200-on-status / 404 restart / 401 refresh /
  PATCH override fallback, dedupe, ZTC_WF_DRIVE_CACHE_GB cap + reservations + trashed accounting,
  local HMAC-SHA256 metadata verification & index rebuild, list/verify/rm ownership isolation,
  async single-pass fetch with token wipe before download + PUT empty wipe before DELETE +
  Range resume + SHA mismatch rollback, push --via auto|drive|direct, CLI exit codes, and
  colab=False back-compat).
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Optional

import pytest

from tests.fake_colab import FakeJupyterServer, _load_state, _save_state, make_fake_ssh_builder
from tests.fake_drive import FakeDriveServer, FakeWsRejectingProxy
from ztc_workfusion import cli as wf_cli
from ztc_workfusion import colab, colab_drive, colab_relay
from ztc_workfusion.agy_runner import build_prompt_document
from ztc_workfusion.config import DEFAULT_DRIVE_CACHE_GB, WorkfusionConfig
from ztc_workfusion.fsutil import FileLock, atomic_write_json, read_json
from ztc_workfusion.jobstore import JobFiles
from ztc_workfusion.models import JobStatus

REPO_ROOT = Path(__file__).resolve().parents[1]
FAKE_COLAB = REPO_ROOT / "tests" / "fake_colab.py"
FAKE_AGY = REPO_ROOT / "tests" / "fake_agy.py"


def _make_cfg(
    tmp_path: Path,
    *,
    drive: Optional[FakeDriveServer] = None,
    fake_state: Optional[Path] = None,
    cli_config: Optional[Path] = None,
    quota_project: Optional[str] = "my-quota-project",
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
        colab_quota_project=quota_project,
        colab_poll_seconds=0,
        allow_loopback_colab_url=True,
        drive_cache_gb=DEFAULT_DRIVE_CACHE_GB,
    )
    if drive is not None:
        defaults["drive_api_base"] = drive.api_base
        defaults["drive_upload_base"] = drive.upload_base
        defaults["drive_token_uri"] = drive.token_uri
    defaults.update(overrides)
    return WorkfusionConfig(**defaults), fstate, ccfg


def _register_job(
    cfg: WorkfusionConfig,
    job_id: str,
    *,
    status: str = "RUNNING",
    colab_enabled: bool = True,
    budget_cu: float = 20.0,
    ssh_hosts: Optional[list[str]] = None,
    mode: str = "WRITE",
    read_only: bool = False,
) -> tuple[JobFiles, dict[str, Any]]:
    jdir = Path(cfg.default_workspace or ".") / ".workfusion" / "jobs" / job_id
    jf = JobFiles(jdir)
    jdir.mkdir(parents=True, exist_ok=True)
    (jdir / "artifacts").mkdir(parents=True, exist_ok=True)
    spec: dict[str, Any] = {
        "job_id": job_id,
        "workspace_dir": str(cfg.default_workspace),
        "mode": mode,
        "read_only": bool(read_only or mode.upper() == "READ_ONLY"),
        "colab": bool(colab_enabled),
        "colab_budget_cu": float(budget_cu),
        "ssh_hosts": list(cfg.allowed_ssh_hosts) if ssh_hosts is None else list(ssh_hosts),
        "write_scope": [],
        "runtime": {
            "state_dir": str(cfg.state_dir),
            "colab": colab.policy_to_runtime_dict(cfg),
        },
    }
    atomic_write_json(jf.spec, spec)
    atomic_write_json(jf.status, {
        "job_id": job_id,
        "status": status,
        "pid": os.getpid(),
        "updated_at": time.time(),
    })
    cfg.jobs_index_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(cfg.jobs_index_dir / f"{job_id}.json", {
        "job_id": job_id,
        "job_dir": str(jdir),
        "workspace_dir": str(cfg.default_workspace),
        "status": status,
    })
    if colab_enabled:
        colab.freeze_policy_on_submit(cfg, job_id, budget_cu)
    return jf, spec


def _ctx(cfg: WorkfusionConfig, job_id: Optional[str], *, is_worker: bool = True) -> colab.CallerContext:
    jdir = (Path(cfg.default_workspace or ".") / ".workfusion" / "jobs" / job_id) if job_id else None
    return colab.CallerContext(is_worker=is_worker, job_id=job_id, job_dir=jdir, state_dir=cfg.state_dir)


def _create_session(cfg: WorkfusionConfig, job_id: str, fstate: Path, *, gpu: str = "T4") -> str:
    ctx = _ctx(cfg, job_id, is_worker=True)
    r = colab.create_runtime(cfg, ctx, accelerator=gpu)
    return str(r["session"])


class _LocalRuntimeHttp:
    """In-memory + temp-dir Jupyter Contents API test double recording EVERY PUT payload & DELETE."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self.puts: list[tuple[str, bytes]] = []
        self.deletes: list[str] = []

    def _map(self, remote_path: str) -> Path:
        rel = remote_path.strip("/")
        return self.root / rel

    def get_meta(self, remote_path: str, *, timeout: float = 20.0) -> Optional[dict[str, Any]]:
        p = self._map(remote_path)
        if not p.exists():
            return None
        return {"path": remote_path.strip("/"), "type": "directory" if p.is_dir() else "file", "size": p.stat().st_size if p.is_file() else 0}

    def put_chunk(self, remote_path: str, raw_bytes: bytes, *, chunk: Optional[int] = None, timeout: Optional[float] = None) -> dict[str, Any]:
        self.puts.append((remote_path, bytes(raw_bytes)))
        p = self._map(remote_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(raw_bytes)
        return {"path": remote_path.strip("/")}

    def get_content_bytes(self, remote_path: str, *, timeout: Optional[float] = None) -> bytes:
        p = self._map(remote_path)
        if not p.is_file():
            err = colab.ColabError(f"404 {remote_path}")
            err.http_status = 404  # type: ignore[attr-defined]
            raise err
        return p.read_bytes()

    def delete_path(self, remote_path: str, *, timeout: float = 20.0) -> bool:
        self.deletes.append(remote_path)
        p = self._map(remote_path)
        if p.is_file() or p.is_symlink():
            p.unlink()
            return True
        if p.is_dir():
            shutil.rmtree(p, ignore_errors=True)
            return True
        return True


class _RemappingExecClient:
    """Fake ColabClient that executes actual generated `fetch` prep/launch scripts mapped into `rt_root`."""

    def __init__(self, rt_root: Path, *, fail_launch: bool = False, base_argv: Optional[list[str]] = None) -> None:
        self.rt_root = rt_root
        self.http = _LocalRuntimeHttp(rt_root)
        self.exec_history: list[str] = []
        self.fail_launch = fail_launch
        self.procs: list[subprocess.Popen[bytes]] = []
        self._argv = list(base_argv or [])

    def _base_argv(self) -> list[str]:
        return list(self._argv)

    def _extra_secrets(self) -> tuple[str, ...]:
        return ()

    def http_for_session(self, session: str, *, refresh: bool = False, min_ttl_seconds: float = 0.0, timeout: float = 30.0) -> _LocalRuntimeHttp:
        return self.http

    def _remap_code(self, code: str) -> str:
        c_dir = (self.rt_root / "content").as_posix()
        t_dir = (self.rt_root / "tmp").as_posix()
        out = code.replace("/content/", c_dir + "/").replace("'/content'", repr(c_dir)).replace('"/content"', json.dumps(c_dir))
        out = out.replace("/tmp/", t_dir + "/").replace("'/tmp'", repr(t_dir)).replace('"/tmp"', json.dumps(t_dir))
        return out

    def exec_code(self, session: str, *, code: str, timeout: float = 60.0, wall_timeout: Optional[float] = None, env: Any = None) -> colab.ExecResult:
        self.exec_history.append(code)
        if self.fail_launch and "WF_FETCH_PID=" in code:
            return colab.ExecResult(returncode=1, stdout="", stderr="simulated launch failure")
        mapped = self._remap_code(code)
        # Note: on Windows `start_new_session=True` is fine (maps to DETACHED/NEW_SESSION); run Python synchronously
        # for prep/launch (launch itself spawns the detached `run.py` subprocess with `python -I`!).
        proc = subprocess.run(
            [sys.executable, "-c", mapped],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=30.0,
            check=False,
        )
        return colab.ExecResult(
            returncode=proc.returncode,
            stdout=proc.stdout.decode("utf-8", "replace"),
            stderr=proc.stderr.decode("utf-8", "replace"),
        )


def _make_dataset(root: Path, name: str, files: dict[str, bytes]) -> Path:
    ds = root / name
    ds.mkdir(parents=True, exist_ok=True)
    for rel, data in files.items():
        fp = ds / rel
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_bytes(data)
    return ds


# ============================================================================ Part A — Relay tests

def test_relay_exec_happy_path_fifo_audit_and_env_isolation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg, fstate, _ = _make_cfg(tmp_path)
    jid = "wf_20261209_000001_aaaa01"
    jf, spec = _register_job(cfg, jid)
    sess = _create_session(cfg, jid, fstate)

    # Plant a secret env var in the host process that MUST NOT leak into runner-spawned child processes!
    monkeypatch.setenv("MY_LEAKY_API_SECRET", "SHOULD_NOT_APPEAR_999")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path / "hijack_py"))

    relay = colab_relay.ColabExecRelay(cfg, jid, jf.dir, spec, heartbeat_interval_s=0.25, scan_interval_s=0.03)
    relay.start()
    try:
        assert jf.colab_relay_heartbeat.is_file()
        wctx = _ctx(cfg, jid, is_worker=True)

        # Basic exec routed automatically via relay (with remote-only --env injection!).
        res = colab.exec_on_runtime(
            cfg, wctx, sess,
            code=(
                "import os\n"
                "print('HELLO_RELAY')\n"
                "print('FOO=' + os.environ.get('FOO', ''))\n"
                "print('LEAK=' + os.environ.get('MY_LEAKY_API_SECRET', 'CLEAN'))\n"
                "print('PYP=' + os.environ.get('PYTHONPATH', 'CLEAN'))\n"
            ),
            env=["FOO=bar_123"],
            timeout=20.0,
            wall_timeout=30.0,
        )
        assert res.returncode == 0, res.stderr
        assert "HELLO_RELAY" in res.stdout
        assert "FOO=bar_123" in res.stdout
        assert "LEAK=CLEAN" in res.stdout
        assert "PYP=CLEAN" in res.stdout
        assert res.truncated is False

        # Verify local child env never received `FOO` (checked via clean helper).
        clean_env = colab_relay.build_clean_runner_subprocess_env()
        assert "MY_LEAKY_API_SECRET" not in clean_env
        assert "PYTHONPATH" not in clean_env

        # FIFO ordering: submit 2 concurrent execs from worker threads (per-job concurrency == 1!).
        order: list[str] = []
        lock = threading.Lock()

        def _run_seq(tag: str, delay: float) -> None:
            r = colab_relay.submit_relay_exec(
                jf.dir, sess, code=f"import time; time.sleep({delay}); print('TAG_{tag}')", wall_timeout=30.0
            )
            assert r.returncode == 0
            with lock:
                order.append(tag)

        t1 = threading.Thread(target=_run_seq, args=("FIRST", 0.35))
        t1.start()
        time.sleep(0.12)
        t2 = threading.Thread(target=_run_seq, args=("SECOND", 0.0))
        t2.start()
        t1.join(timeout=20.0)
        t2.join(timeout=20.0)
        assert order == ["FIRST", "SECOND"]

        # Verify audit log lives OUTSIDE worker job_dir under <state_dir>/colab/relay/<job_id>/audit.jsonl
        audit_p = cfg.colab_relay_audit_dir / jid / "audit.jsonl"
        assert audit_p.is_file()
        assert not (jf.colab_relay_dir / "audit.jsonl").exists()
        recs = [json.loads(ln) for ln in audit_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(recs) >= 3
        for r in recs:
            assert r["job_id"] == jid
            assert r["session"] == sess
            assert r["op"] == "exec"
            assert re.fullmatch(r"[0-9a-f]{64}", r["code_sha256"])
            assert "HELLO_RELAY" not in json.dumps(r)
            assert "bar_123" not in json.dumps(r)
    finally:
        relay.stop(timeout=5.0)
    hb_end = read_json(jf.colab_relay_heartbeat, default={})
    assert hb_end.get("stopped") is True


def test_relay_zero_trust_cross_job_spoof_oversize_and_hardlink(tmp_path: Path) -> None:
    cfg, fstate, _ = _make_cfg(tmp_path)
    j1 = "wf_20261209_000002_bbbb01"
    j2 = "wf_20261209_000002_bbbb02"
    jf1, spec1 = _register_job(cfg, j1)
    jf2, spec2 = _register_job(cfg, j2)
    s1 = _create_session(cfg, j1, fstate)
    s2 = _create_session(cfg, j2, fstate)

    relay1 = colab_relay.ColabExecRelay(cfg, j1, jf1.dir, spec1, heartbeat_interval_s=0.3, scan_interval_s=0.03)
    relay1.start()
    try:
        # 1. Cross-job session rejected (even if request spoofs `job_id: j2`!).
        hb = read_json(jf1.colab_relay_heartbeat)
        rid_spoof = uuid.uuid4().hex
        (jf1.colab_relay_dir / f"req-{rid_spoof}.json").write_text(json.dumps({
            "version": 1,
            "req_id": rid_spoof,
            "job_id": j2,  # spoofed!
            "epoch": hb["epoch"],
            "not_after": time.time() + 60.0,
            "op": "exec",
            "session": s2,
            "code": "print('PWN')",
            "idle_timeout": 10.0,
            "wall_timeout": 15.0,
            "env": [],
        }), encoding="utf-8")
        resp_p = jf1.colab_relay_dir / f"resp-{rid_spoof}.json"
        for _ in range(80):
            if resp_p.is_file():
                break
            time.sleep(0.05)
        assert resp_p.is_file()
        resp = read_json(resp_p)
        assert resp["ok"] is False
        assert resp["returncode"] == 2
        assert resp["job_id"] == j1
        assert "PWN" not in json.dumps(resp)

        # 2. Oversized > 64 KiB request rejected (including multibyte CJK UTF-8 expansion!).
        with pytest.raises(colab.ColabPolicyError, match="64 KiB"):
            colab_relay.submit_relay_exec(jf1.dir, s1, code="中" * 23_000, wall_timeout=15.0)

        # 3. Timeout > 300s rejected!
        with pytest.raises(colab.ColabPolicyError, match="300"):
            colab_relay.submit_relay_exec(jf1.dir, s1, code="print(1)", wall_timeout=301.0)

        # 4. Non-wf session rejected (raw crafted request).
        rid_bad = uuid.uuid4().hex
        (jf1.colab_relay_dir / f"req-{rid_bad}.json").write_text(json.dumps({
            "version": 1, "req_id": rid_bad, "epoch": hb["epoch"], "not_after": time.time() + 60.0,
            "op": "exec", "session": "user-personal-runtime", "code": "print(1)",
            "idle_timeout": 5.0, "wall_timeout": 10.0, "env": [],
        }), encoding="utf-8")
        rp_bad = jf1.colab_relay_dir / f"resp-{rid_bad}.json"
        for _ in range(80):
            if rp_bad.is_file():
                break
            time.sleep(0.05)
        assert read_json(rp_bad)["returncode"] == 2

        # 5. Hardlink rejected (`nNumberOfLinks > 1`)!
        outside = tmp_path / "outside_secret.json"
        outside.write_text(json.dumps({
            "version": 1, "req_id": "a" * 32, "epoch": hb["epoch"], "not_after": time.time() + 60.0,
            "op": "exec", "session": s1, "code": "print('HL')", "idle_timeout": 5.0, "wall_timeout": 10.0, "env": [],
        }), encoding="utf-8")
        hl_path = tmp_path / "hardlinked_req.json"
        try:
            os.link(outside, hl_path)
            raw_hl, err_hl = colab_relay.read_safe_bounded_file(hl_path)
            assert raw_hl is None
            assert err_hl == "hardlink_rejected"
        except OSError:
            pytest.skip("os.link not supported on this filesystem")
    finally:
        relay1.stop(timeout=5.0)


def test_relay_timeout_kills_tree_and_returns_rc124(tmp_path: Path) -> None:
    cfg, fstate, _ = _make_cfg(tmp_path)
    jid = "wf_20261209_000003_cccc01"
    jf, spec = _register_job(cfg, jid)
    sess = _create_session(cfg, jid, fstate)

    relay = colab_relay.ColabExecRelay(cfg, jid, jf.dir, spec, heartbeat_interval_s=0.3, scan_interval_s=0.03)
    relay.start()
    try:
        t0 = time.monotonic()
        res = colab_relay.submit_relay_exec(
            jf.dir, sess, code="import time; time.sleep(30)", timeout=1.0, wall_timeout=1.5
        )
        elapsed = time.monotonic() - t0
        assert res.returncode == 124
        assert res.timed_out is True
        assert "remote command may still be running" in res.stderr
        assert elapsed < 15.0
    finally:
        relay.stop(timeout=5.0)


def test_relay_crash_recovery_dedupe_and_epoch_cancel(tmp_path: Path) -> None:
    cfg, fstate, _ = _make_cfg(tmp_path)
    jid = "wf_20261209_000004_dddd01"
    jf, spec = _register_job(cfg, jid)
    sess = _create_session(cfg, jid, fstate)

    rdir = jf.colab_relay_dir
    rdir.mkdir(parents=True, exist_ok=True)
    # Plant 2 orphaned `.claimed` requests simulating runner crash: one started, one NOT started!
    rid_started = "1" * 32
    rid_unstarted = "2" * 32
    (rdir / f"req-{rid_started}.claimed").write_text(json.dumps({"req_id": rid_started, "op": "exec", "session": sess}), encoding="utf-8")
    (rdir / f"started-{rid_started}").write_text(json.dumps({"req_id": rid_started}), encoding="utf-8")
    (rdir / f"req-{rid_unstarted}.claimed").write_text(json.dumps({"req_id": rid_unstarted, "op": "exec", "session": sess}), encoding="utf-8")

    relay = colab_relay.ColabExecRelay(cfg, jid, jf.dir, spec, heartbeat_interval_s=0.3, scan_interval_s=0.03)
    relay.start()
    try:
        rs = read_json(rdir / f"resp-{rid_started}.json")
        ru = read_json(rdir / f"resp-{rid_unstarted}.json")
        assert rs["outcome_unknown"] is True
        assert "runner restarted; outcome unknown" in rs["error"].lower()
        assert ru["outcome_unknown"] is False
        assert "not executed" in ru["error"].lower() or "never started" in ru["error"].lower() or "restarted" in ru["error"].lower()
        assert not (rdir / f"req-{rid_started}.claimed").exists()
        assert not (rdir / f"req-{rid_unstarted}.claimed").exists()

        # Re-submitting same UUID is ignored/deduped (never re-run!).
        marker = tmp_path / "should_not_exist.txt"
        hb = read_json(jf.colab_relay_heartbeat)
        (rdir / f"req-{rid_started}.json").write_text(json.dumps({
            "version": 1, "req_id": rid_started, "epoch": hb["epoch"], "not_after": time.time() + 60.0,
            "op": "exec", "session": sess, "code": f"open({str(marker)!r}, 'w').write('X')",
            "idle_timeout": 5.0, "wall_timeout": 10.0, "env": [],
        }), encoding="utf-8")
        time.sleep(0.3)
        assert not marker.exists()

        # Stale epoch rejected without executing!
        rid_old = "3" * 32
        (rdir / f"req-{rid_old}.json").write_text(json.dumps({
            "version": 1, "req_id": rid_old, "epoch": "old-dead-epoch", "not_after": time.time() + 60.0,
            "op": "exec", "session": sess, "code": f"open({str(marker)!r}, 'w').write('Y')",
            "idle_timeout": 5.0, "wall_timeout": 10.0, "env": [],
        }), encoding="utf-8")
        # Expired not_after rejected without executing!
        rid_exp = "4" * 32
        (rdir / f"req-{rid_exp}.json").write_text(json.dumps({
            "version": 1, "req_id": rid_exp, "epoch": hb["epoch"], "not_after": time.time() - 5.0,
            "op": "exec", "session": sess, "code": f"open({str(marker)!r}, 'w').write('Z')",
            "idle_timeout": 5.0, "wall_timeout": 10.0, "env": [],
        }), encoding="utf-8")
        for rid_chk in (rid_old, rid_exp):
            rp = rdir / f"resp-{rid_chk}.json"
            for _ in range(80):
                if rp.is_file():
                    break
                time.sleep(0.04)
            assert rp.is_file()
            assert read_json(rp)["ok"] is False
        assert not marker.exists()
    finally:
        relay.stop(timeout=5.0)


def test_relay_stale_heartbeat_fails_fast_and_global_slot_cap(tmp_path: Path) -> None:
    cfg, fstate, _ = _make_cfg(tmp_path)
    jid = "wf_20261209_000005_eeee01"
    jf, spec = _register_job(cfg, jid)
    sess = _create_session(cfg, jid, fstate)

    rdir = jf.colab_relay_dir
    rdir.mkdir(parents=True, exist_ok=True)
    # Write a heartbeat with frozen seq and updated_at 1s ago, alive PID -> worker detects no seq increment > stale_s!
    atomic_write_json(jf.colab_relay_heartbeat, {
        "pid": os.getpid(), "epoch": "ep1", "seq": 7, "updated_at": time.time(), "stopped": False
    })
    t0 = time.monotonic()
    with pytest.raises(colab.ColabError, match="stale"):
        colab_relay.submit_relay_exec(jf.dir, sess, code="print(1)", wall_timeout=10.0, stale_s=1.0)
    assert (time.monotonic() - t0) < 5.0
    # Abandoned request should have been renamed to `.abandoned` or marked cancelled!
    assert not list(rdir.glob("req-*.json"))

    # Global cap of 3 slots: hold all 3 locks and confirm slot acquisition blocks until one releases.
    sdir = cfg.state_dir / "locks" / "colab_relay"
    sdir.mkdir(parents=True, exist_ok=True)
    held = [FileLock(sdir / f"relay_slot_{i}.lock") for i in range(3)]
    for lk in held:
        assert lk.try_acquire()
    try:
        flag = [False]
        got_lk: list[Any] = []

        def _waiter() -> None:
            got_lk.append(colab_relay._acquire_global_relay_slot(cfg.state_dir, num_slots=3, abort_cb=lambda: flag[0]))

        tw = threading.Thread(target=_waiter)
        tw.start()
        time.sleep(0.25)
        assert tw.is_alive()
        held[1].release()
        tw.join(timeout=3.0)
        assert not tw.is_alive() and got_lk and got_lk[0] is not None
        got_lk[0].release()
    finally:
        for lk in held:
            with contextlib.suppress(Exception):
                lk.release()


def test_relay_head_tail_cap_and_split_secret_redaction() -> None:
    secret = "ya" + "29.FAKE_SUPER_SECRET_TOKEN_XYZ_9876543210"
    buf = colab_relay._HeadTailByteBuffer(half_bytes=560 * 1024)
    # Put secret in head, across boundary, and in tail!
    head_part = (b"A" * 1000) + secret.encode() + (b"B" * (560 * 1024 - 1010))
    mid_part = secret[10:].encode() + ("中".encode("utf-8") * 200_000)
    tail_part = (b"C" * 500_000) + secret.encode() + (b"D" * 1000)
    buf.feed(head_part)
    buf.feed(mid_part)
    buf.feed(tail_part)
    oh, ot, od = buf.parts()
    out_s, truncated, orig = colab_relay.cap_and_redact_head_tail(
        oh, ot, od, max_bytes=colab_relay.MAX_RELAY_OUTPUT_BYTES, extra_secrets=(secret,)
    )
    assert truncated is True
    assert orig == len(head_part) + len(mid_part) + len(tail_part)
    assert len(out_s.encode("utf-8")) <= colab_relay.MAX_RELAY_OUTPUT_BYTES
    assert secret not in out_s
    assert "FAKE_SUPER_SECRET" not in out_s


def test_relay_succeeds_when_worker_behind_403_websocket_proxy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Reproduces agy.exe's local HTTP proxy (`403 WebSocket upgrades are not allowed.`)."""
    with FakeWsRejectingProxy() as proxy:
        # Confirm a direct WebSocket upgrade through the proxy receives HTTP 403!
        with socket.create_connection(("127.0.0.1", proxy.port), timeout=5.0) as s:
            s.sendall(
                b"GET http://example.colab.dev/api/kernels/1/channels HTTP/1.1\r\n"
                b"Host: example.colab.dev\r\n"
                b"Connection: Upgrade\r\n"
                b"Upgrade: websocket\r\n\r\n"
            )
            chunks_rx = []
            while True:
                part = s.recv(4096)
                if not part:
                    break
                chunks_rx.append(part)
            hdr = b"".join(chunks_rx).decode("latin1")
        assert "403 Forbidden" in hdr and "WebSocket upgrades are not allowed" in hdr
        assert proxy.ws_rejected_count == 1

        cfg, fstate, _ = _make_cfg(tmp_path)
        jid = "wf_20261209_000006_ffff01"
        jf, spec = _register_job(cfg, jid)
        sess = _create_session(cfg, jid, fstate)

        # Runner runs OUTSIDE agy's proxy; spawn the WORKER in a separate subprocess with
        # `HTTP_PROXY`/`HTTPS_PROXY = proxy.url` (worker NEVER unsets or bypasses its proxy!).
        relay = colab_relay.ColabExecRelay(cfg, jid, jf.dir, spec, heartbeat_interval_s=0.3, scan_interval_s=0.03)
        relay.start()
        try:
            w_env = dict(os.environ)
            w_env["PYTHONPATH"] = str(REPO_ROOT / "src")
            w_env["HTTP_PROXY"] = proxy.url
            w_env["HTTPS_PROXY"] = proxy.url
            w_code = (
                "import json, os; from pathlib import Path; "
                "from ztc_workfusion import colab_relay; "
                f"r = colab_relay.submit_relay_exec(Path({str(jf.dir)!r}), {sess!r}, "
                "code=\"import os; print('THROUGH_RELAY_OK'); print('GOT_FAKE_PROXY=' + str(os.environ.get('HTTPS_PROXY') == "
                + repr(proxy.url)
                + "))\", wall_timeout=20.0); "
                "print(json.dumps({'rc': r.returncode, 'out': r.stdout, 'w_proxy': os.environ.get('HTTPS_PROXY')}))"
            )
            wp = subprocess.run(
                [sys.executable, "-c", w_code],
                env=w_env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30.0, check=False,
            )
            assert wp.returncode == 0, wp.stderr.decode("utf-8", "replace")
            info = json.loads(wp.stdout.decode("utf-8").strip().splitlines()[-1])
            assert info["rc"] == 0
            assert "THROUGH_RELAY_OK" in info["out"]
            assert "GOT_FAKE_PROXY=False" in info["out"]
            # Worker's own env still has HTTPS_PROXY untouched (never bypassed!).
            assert info["w_proxy"] == proxy.url
        finally:
            relay.stop(timeout=5.0)


def test_relay_watchdog_stop_aborts_pending_exec_cleanly(tmp_path: Path) -> None:
    cfg, fstate, _ = _make_cfg(tmp_path)
    jid = "wf_20261209_000007_111101"
    jf, spec = _register_job(cfg, jid)
    sess = _create_session(cfg, jid, fstate)

    relay = colab_relay.ColabExecRelay(cfg, jid, jf.dir, spec, heartbeat_interval_s=0.3, scan_interval_s=0.03)
    relay.start()
    try:
        # Start a slow exec in background, then stop the runtime from coordinator!
        res_holder: list[colab.ExecResult] = []

        def _slow() -> None:
            res_holder.append(
                colab_relay.submit_relay_exec(jf.dir, sess, code="import time; time.sleep(20)", wall_timeout=30.0)
            )

        t = threading.Thread(target=_slow)
        t.start()
        time.sleep(0.6)
        stop_res = colab.stop_runtime(cfg, _ctx(cfg, jid, is_worker=False), sess, reason="watchdog_budget")
        assert stop_res["confirmed_gone"] is True
        t.join(timeout=15.0)
        assert not t.is_alive() and len(res_holder) == 1
        assert res_holder[0].returncode != 0
        assert res_holder[0].aborted is True or "stopping" in res_holder[0].stderr.lower() or "not active" in res_holder[0].stderr.lower()
    finally:
        relay.stop(timeout=5.0)


# ============================================================================ Part B — Google Drive cache tests

def test_drive_token_scope_narrowing_and_noredirect_308(tmp_path: Path) -> None:
    with FakeDriveServer() as srv:
        # 1. Exact drive.file scope succeeds.
        t_ok = srv.mint_token()
        assert colab_drive._verify_narrowed_scope(t_ok).scope == colab_drive.DRIVE_SCOPE

        # 2. Widened cloud-platform scope is REFUSED (fail-closed!).
        srv.token_scope_response = "https://www.googleapis.com/auth/drive.file https://www.googleapis.com/auth/cloud-platform"
        t_wide = srv.mint_token()
        with pytest.raises(colab.ColabError, match="scope"):
            colab_drive._verify_narrowed_scope(t_wide)

        # 3. Missing quota project is REFUSED cleanly with ColabPolicyError (rc=2).
        cfg_no_qp, _, _ = _make_cfg(tmp_path, drive=srv, quota_project=None)
        with pytest.raises(colab.ColabPolicyError, match="ZTC_WF_COLAB_QUOTA_PROJECT"):
            colab_drive._require_quota_project(cfg_no_qp)

        # 4. CPython 3.11+ `308 Resume Incomplete` WITH a `Location` header MUST NOT redirect!
        srv.token_scope_response = colab_drive.DRIVE_SCOPE
        client = colab_drive.DriveClient(
            quota_project="my-quota-project",
            token_provider=srv.mint_token,
            api_base=srv.api_base,
            upload_base=srv.upload_base,
            allow_loopback=True,
        )
        loc = client.start_resumable_upload({"name": "t.tar", "appProperties": {"ztc_wf_cache": "1"}})
        srv.upload_faults.append({"kind": "redirect_308_with_location"})
        st, rend, _ = client.upload_chunk(loc, b"X" * (256 * 1024), 0, total_bytes=None)
        assert st == 308
        assert rend == (256 * 1024) - 1

        # 5. Redact upload_id in error formatting.
        red = colab_drive._redact_drive_url(f"{loc}&extra=1")
        assert "FAKE_UPLOAD_SECRET" not in red
        assert "upload_id=<REDACTED>" in red


def test_drive_cache_put_resumable_faults_patch_override_and_dedupe(tmp_path: Path) -> None:
    srv_root = tmp_path / "ssh_server"
    payload = os.urandom(900 * 1024)  # ~900 KiB -> 4 chunks of 256 KiB!
    _make_dataset(srv_root, "ds1", {"train.bin": payload, "meta.json": b'{"k":1}'})
    ssh_builder = make_fake_ssh_builder(srv_root)

    with FakeDriveServer() as srv:
        srv.reject_raw_patch = True  # Force `POST` + `X-HTTP-Method-Override: PATCH` fallback!
        # Inject: (1) unaligned partial ack on chunk 1 (131072 B = 128 KiB!),
        #         (2) transient 503 after save on next chunk,
        #         (3) HTTP 401 token expiry mid-upload,
        #         (4) transient 503 on another chunk!
        srv.upload_faults = [
            {"kind": "partial", "accept_bytes": 131_072},
            {"kind": "drop_after_save"},
            {"kind": "status", "code": 401},
        ]
        cfg, _, _ = _make_cfg(tmp_path, drive=srv)
        ctx = _ctx(cfg, None, is_worker=False)
        res = colab_drive.cache_put(
            cfg, ctx,
            host="gpu-box", src="/ds1", name="imagenet-mini",
            chunk_bytes=256 * 1024,
            token_provider=srv.mint_token,
            ssh_builder=ssh_builder,
        )
        assert res["ok"] is True
        assert res["deduped"] is False
        assert res["patch_override_used"] is True
        assert srv.patch_override_seen >= 1
        assert srv.token_counter >= 2  # refreshed after 401!
        # EVERY non-final chunk MUST be an exact multiple of 256 KiB (even after 128 KiB partial ack!).
        assert srv.non_final_chunk_sizes
        assert all(sz % (256 * 1024) == 0 for sz in srv.non_final_chunk_sizes), srv.non_final_chunk_sizes
        # Stored bytes match reported tar_sha256 & tar_md5!
        blob = srv.blobs[res["file_id"]]
        assert len(blob) == res["tar_bytes"]
        assert hashlib.sha256(blob).hexdigest() == res["tar_sha256"]
        assert hashlib.md5(blob).hexdigest() == res["tar_md5"]

        # Second identical put -> deduped, 0 uploaded bytes!
        res2 = colab_drive.cache_put(
            cfg, ctx,
            host="gpu-box", src="/ds1", name="imagenet-mini",
            chunk_bytes=256 * 1024,
            token_provider=srv.mint_token,
            ssh_builder=ssh_builder,
        )
        assert res2["deduped"] is True
        assert res2["uploaded_bytes"] == 0
        assert res2["file_id"] == res["file_id"]

        # Same name with DIFFERENT content -> ColabPolicyError (rc=2)!
        _make_dataset(srv_root, "ds2", {"other.bin": b"different data" * 100})
        with pytest.raises(colab.ColabPolicyError, match="already points"):
            colab_drive.cache_put(
                cfg, ctx,
                host="gpu-box", src="/ds2", name="imagenet-mini",
                chunk_bytes=256 * 1024,
                token_provider=srv.mint_token,
                ssh_builder=ssh_builder,
            )


def test_drive_cache_put_404_restart_and_drop_on_final_200_status(tmp_path: Path) -> None:
    srv_root = tmp_path / "ssh_server"
    _make_dataset(srv_root, "ds_r", {"a.bin": os.urandom(350 * 1024)})
    ssh_builder = make_fake_ssh_builder(srv_root)

    with FakeDriveServer() as srv:
        # First chunk succeeds (256 KiB), second hits 404 expired session -> full restart from byte 0!
        # On restart: chunk 1 succeeds, final chunk hits drop_after_save -> status query returns 200!
        srv.upload_faults = [
            {},  # chunk 1 ok
            {"kind": "status", "code": 404},  # triggers restart #1!
            {},  # restart chunk 1 ok
            {"kind": "drop_after_save"},  # final chunk saved then 503 -> status query returns 200!
        ]
        cfg, _, _ = _make_cfg(tmp_path, drive=srv)
        res = colab_drive.cache_put(
            cfg, _ctx(cfg, None, is_worker=False),
            host="gpu-box", src="/ds_r",
            chunk_bytes=256 * 1024,
            token_provider=srv.mint_token,
            ssh_builder=ssh_builder,
        )
        assert res["ok"] is True
        assert res["restarts"] == 1
        assert hashlib.sha256(srv.blobs[res["file_id"]]).hexdigest() == res["tar_sha256"]


def test_drive_cache_put_deletes_on_md5_mismatch_and_refuses_symlinks(tmp_path: Path) -> None:
    srv_root = tmp_path / "ssh_server"
    _make_dataset(srv_root, "ds_bad", {"a.bin": b"hello" * 1000})
    ssh_builder = make_fake_ssh_builder(srv_root)

    with FakeDriveServer() as srv:
        srv.upload_faults = [{"kind": "corrupt_md5"}]
        cfg, _, _ = _make_cfg(tmp_path, drive=srv)
        with pytest.raises(colab.ColabError, match="integrity check failed"):
            colab_drive.cache_put(
                cfg, _ctx(cfg, None, is_worker=False),
                host="gpu-box", src="/ds_bad",
                chunk_bytes=256 * 1024,
                token_provider=srv.mint_token,
                ssh_builder=ssh_builder,
            )
        # Corrupt file was deleted on Drive!
        non_folder = [f for f in srv.files.values() if f.get("mimeType") != colab_drive.CACHE_FOLDER_MIME]
        assert non_folder == []

    # v1.4 Fix 6b: valid symlinks dereference by default; dangling symlinks are refused with path listing.
    ds_sym = srv_root / "ds_sym"
    ds_sym.mkdir()
    (ds_sym / "real.txt").write_text("x", encoding="utf-8")
    try:
        os.symlink(ds_sym / "real.txt", ds_sym / "link.txt")
        os.symlink(ds_sym / "missing.txt", ds_sym / "broken.txt")
    except OSError:
        pytest.skip("os.symlink requires privilege on Windows")
    with FakeDriveServer() as srv:
        cfg, _, _ = _make_cfg(tmp_path, drive=srv)
        with pytest.raises(colab.ColabPolicyError, match="dangling symlink"):
            colab_drive.cache_put(
                cfg, _ctx(cfg, None, is_worker=False),
                host="gpu-box", src="/ds_sym",
                chunk_bytes=256 * 1024,
                token_provider=srv.mint_token,
                ssh_builder=ssh_builder,
            )
        # Removing the broken link lets the valid symlink dereference cleanly.
        (ds_sym / "broken.txt").unlink()
        ok_deref = colab_drive.cache_put(
            cfg, _ctx(cfg, None, is_worker=False),
            host="gpu-box", src="/ds_sym",
            chunk_bytes=256 * 1024,
            token_provider=srv.mint_token,
            ssh_builder=ssh_builder,
        )
        assert ok_deref["ok"] is True and ok_deref["src_files"] == 2


def test_drive_cache_cap_reservations_hmac_rebuild_verify_and_rm_isolation(tmp_path: Path) -> None:
    srv_root = tmp_path / "ssh_server"
    _make_dataset(srv_root, "ds_small", {"x.bin": os.urandom(200 * 1024)})
    _make_dataset(srv_root, "ds_big", {"y.bin": os.urandom(400 * 1024)})
    ssh_builder = make_fake_ssh_builder(srv_root)

    with FakeDriveServer() as srv:
        # Cap at 0.0005 GB (500,000 B): ds_small fits, ds_big exceeds -> refuse, NO silent eviction!
        cfg, _, _ = _make_cfg(tmp_path, drive=srv, drive_cache_gb=0.0005)
        j1 = "wf_20261209_000010_aa1111"
        j2 = "wf_20261209_000010_bb2222"
        _register_job(cfg, j1)
        _register_job(cfg, j2)

        r1 = colab_drive.cache_put(
            cfg, _ctx(cfg, j1, is_worker=True),
            host="gpu-box", src="/ds_small", name="small-ds",
            chunk_bytes=256 * 1024,
            token_provider=srv.mint_token,
            ssh_builder=ssh_builder,
        )
        fid1 = r1["file_id"]

        with pytest.raises(colab.ColabPolicyError, match="size cap exceeded"):
            colab_drive.cache_put(
                cfg, _ctx(cfg, j1, is_worker=True),
                host="gpu-box", src="/ds_big",
                chunk_bytes=256 * 1024,
                token_provider=srv.mint_token,
                ssh_builder=ssh_builder,
            )
        # Existing entry was NOT evicted!
        assert fid1 in srv.files

        # Active in-flight reservation also blocks exceeding cap!
        cfg_wide, _, _ = _make_cfg(tmp_path, drive=srv, drive_cache_gb=0.001)
        idx = read_json(cfg_wide.colab_drive_cache_file)
        idx["reservations"]["active_put"] = {"est_bytes": 900_000, "pid": os.getpid(), "ts": time.time(), "key": "f" * 64}
        atomic_write_json(cfg_wide.colab_drive_cache_file, idx)
        with pytest.raises(colab.ColabPolicyError, match="size cap exceeded"):
            colab_drive.cache_put(
                cfg_wide, _ctx(cfg_wide, j1, is_worker=True),
                host="gpu-box", src="/ds_big",
                chunk_bytes=256 * 1024,
                token_provider=srv.mint_token,
                ssh_builder=ssh_builder,
            )
        idx["reservations"].clear()
        atomic_write_json(cfg_wide.colab_drive_cache_file, idx)

        # Plant an UNSIGNED / tampered Drive cache file AND a user personal file (no ztc_wf_cache)!
        poisoned = srv._create_file_record(
            {
                "name": "evil.tar",
                "appProperties": {
                    "ztc_wf_cache": "1",
                    "ztc_wf_complete": "1",
                    "ztc_wf_key": "e" * 64,
                    "ztc_wf_tar_sha": "d" * 64,
                    "ztc_wf_base": "evil",
                    "ztc_wf_mac": "0" * 64,  # INVALID HMAC!
                },
            },
            b"poison",
        )
        personal = srv._create_file_record({"name": "my_thesis.pdf", "appProperties": {}}, b"pdfdata")

        # Delete local index -> rebuild via `cache list --sync`! Must keep valid fid1 & skip poisoned!
        cfg.colab_drive_cache_file.unlink()
        lst = colab_drive.cache_list(cfg, _ctx(cfg, None, is_worker=False), sync=True, token_provider=srv.mint_token)
        assert lst["count"] == 1
        assert lst["entries"][0]["file_id"] == fid1
        assert lst["skipped_unauthenticated"] == 1

        # cache verify downloads 0 bytes!
        dl_before = srv.download_requests
        ver = colab_drive.cache_verify(cfg, _ctx(cfg, None, is_worker=False), target="small-ds", token_provider=srv.mint_token)
        assert ver["ok"] is True
        assert ver["mac_valid"] is True
        assert ver["downloaded_bytes"] == 0
        assert srv.download_requests == dl_before

        # Tamper md5Checksum on server -> verify detects mismatch!
        orig_md5 = srv.files[fid1]["md5Checksum"]
        srv.files[fid1]["md5Checksum"] = "f" * 32
        ver_bad = colab_drive.cache_verify(cfg, _ctx(cfg, None, is_worker=False), target=r1["key"][:10], token_provider=srv.mint_token)
        assert ver_bad["ok"] is False
        assert "md5_mismatch" in ver_bad["mismatches"]
        srv.files[fid1]["md5Checksum"] = orig_md5

        # Ownership & user-file protection on `cache rm`:
        # 1. Refuses user personal file without ztc_wf_cache=='1'
        with pytest.raises(colab.ColabPolicyError, match="ztc_wf_cache"):
            colab_drive.cache_rm(cfg, _ctx(cfg, None, is_worker=False), target=personal["id"], token_provider=srv.mint_token)
        assert personal["id"] in srv.files

        # 2. Worker j2 CANNOT delete worker j1's entry!
        with pytest.raises(colab.ColabPolicyError, match="only delete"):
            colab_drive.cache_rm(cfg, _ctx(cfg, j2, is_worker=True), target="small-ds", token_provider=srv.mint_token)
        assert fid1 in srv.files

        # 3. Worker j1 CAN delete its own entry!
        rm_ok = colab_drive.cache_rm(cfg, _ctx(cfg, j1, is_worker=True), target="small-ds", token_provider=srv.mint_token)
        assert rm_ok["deleted"] is True
        assert fid1 not in srv.files
        assert poisoned["id"] in srv.files  # untouched unless explicitly removed


def test_drive_fetch_async_single_pass_range_resume_token_hygiene_and_rollback(tmp_path: Path) -> None:
    srv_root = tmp_path / "ssh_server"
    data_a = os.urandom(300 * 1024)
    _make_dataset(srv_root, "ds_fetch", {"sub/weights.bin": data_a, "readme.txt": b"v2"})
    ssh_builder = make_fake_ssh_builder(srv_root)

    with FakeDriveServer() as srv:
        cfg, fstate, _ = _make_cfg(tmp_path, drive=srv)
        jid = "wf_20261209_000011_cc3333"
        _register_job(cfg, jid)
        sess = _create_session(cfg, jid, fstate)

        put_r = colab_drive.cache_put(
            cfg, _ctx(cfg, jid, is_worker=False),
            host="gpu-box", src="/ds_fetch", name="my-weights",
            chunk_bytes=256 * 1024,
            token_provider=srv.mint_token,
            ssh_builder=ssh_builder,
        )

        # Pre-populate existing /content/ds_fetch so we verify atomic replacement!
        rt_root = tmp_path / "rt_root"
        old_dir = rt_root / "content" / "ds_fetch"
        old_dir.mkdir(parents=True, exist_ok=True)
        (old_dir / "stale.txt").write_text("OLD_STALE", encoding="utf-8")

        fake_client = _RemappingExecClient(rt_root)
        # Inject mid-download truncation so `run.py` exercises `Range: bytes=<n>-` 206 resume!
        srv.download_faults = [{"kind": "truncate_bytes", "bytes": 120_000}]

        res = colab_drive.fetch_to_runtime(
            cfg, _ctx(cfg, jid, is_worker=False),
            session=sess, name="my-weights", dst="/content",
            timeout=60.0,
            verify_manifest=True,
            client_factory=lambda _c, _p: fake_client,
            token_provider=srv.mint_token,
        )
        assert res["ok"] is True
        assert res["manifest_verified"] is True
        assert res["retries"] >= 1  # Range resume happened!
        assert res["token_scope"] == colab_drive.DRIVE_SCOPE
        assert (rt_root / "content" / "ds_fetch" / "sub" / "weights.bin").read_bytes() == data_a
        assert not (rt_root / "content" / "ds_fetch" / "stale.txt").exists()  # clean swap!

        # TOKEN HYGIENE: narrowed token NEVER appears in exec history, result JSON, or leftover files!
        all_exec = "\n".join(fake_client.exec_history)
        res_json = json.dumps(res)
        for tok in srv.valid_tokens:
            assert tok not in all_exec
            assert tok not in res_json
        assert not list((rt_root / "content").glob("wf_dtok_*"))
        assert not list((rt_root / "content").glob("wf_fetch_*.status.json"))

        # Test failed launch -> host `finally:` MUST overwrite token with `{"t":""}` BEFORE DELETE!
        fail_client = _RemappingExecClient(tmp_path / "rt_root_fail", fail_launch=True)
        with pytest.raises(colab.ColabError, match="launch failed"):
            colab_drive.fetch_to_runtime(
                cfg, _ctx(cfg, jid, is_worker=False),
                session=sess, name="my-weights", dst="/content",
                client_factory=lambda _c, _p: fail_client,
                token_provider=srv.mint_token,
            )
        tok_puts = [payload for p, payload in fail_client.http.puts if p.endswith("/t")]
        assert len(tok_puts) == 2
        assert tok_puts[1] == b'{"t":""}'  # wiped BEFORE delete!
        assert any(d.endswith("/t") for d in fail_client.http.deletes)

        # Test tampered blob -> SHA-256 mismatch aborts BEFORE touching existing /content/ds_fetch!
        srv.blobs[put_r["file_id"]] = b"\x00" * len(srv.blobs[put_r["file_id"]])
        with pytest.raises(colab.ColabError, match="sha256_mismatch|tar"):
            colab_drive.fetch_to_runtime(
                cfg, _ctx(cfg, jid, is_worker=False),
                session=sess, name="my-weights", dst="/content",
                client_factory=lambda _c, _p: fake_client,
                token_provider=srv.mint_token,
            )
        # Previous valid dataset is STILL intact!
        assert (rt_root / "content" / "ds_fetch" / "sub" / "weights.bin").read_bytes() == data_a


def test_push_via_drive_ephemeral_and_permanent_reuse_and_auto_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    srv_root = tmp_path / "ssh_server"
    _make_dataset(srv_root, "ds_push", {"m.bin": os.urandom(120 * 1024)})
    ssh_builder = make_fake_ssh_builder(srv_root)

    with FakeDriveServer() as srv:
        cfg, fstate, _ = _make_cfg(tmp_path, drive=srv)
        jid = "wf_20261209_000012_dd4444"
        _register_job(cfg, jid)
        sess = _create_session(cfg, jid, fstate)
        rt_root = tmp_path / "rt_push"
        fake_client = _RemappingExecClient(rt_root)

        # 1. `push --via drive` with no existing cache entry -> ephemeral created, fetched, DELETED!
        res = colab.push_stream(
            cfg, _ctx(cfg, jid, is_worker=False),
            host="gpu-box", src="/ds_push", session=sess, dst="/content",
            via="drive",
            chunk_bytes=256 * 1024,
            client_factory=lambda _c, _p: fake_client,
            ssh_builder=ssh_builder,
            drive_token_provider=srv.mint_token,
        )
        assert res["ok"] is True
        assert res["via"] == "drive"
        assert res["reused_cache"] is False
        assert res["ephemeral_deleted"] is True
        assert res["file_id"] not in srv.files

        # 2. Pre-cache permanently -> `push --via drive` reuses & does NOT delete it!
        perm = colab_drive.cache_put(
            cfg, _ctx(cfg, jid, is_worker=False),
            host="gpu-box", src="/ds_push", name="perm-ds",
            chunk_bytes=256 * 1024,
            token_provider=srv.mint_token,
            ssh_builder=ssh_builder,
        )
        res_reuse = colab.push_stream(
            cfg, _ctx(cfg, jid, is_worker=False),
            host="gpu-box", src="/ds_push", session=sess, dst="/content",
            via="drive",
            chunk_bytes=256 * 1024,
            client_factory=lambda _c, _p: fake_client,
            ssh_builder=ssh_builder,
            drive_token_provider=srv.mint_token,
        )
        assert res_reuse["reused_cache"] is True
        assert res_reuse["ephemeral_deleted"] is None
        assert perm["file_id"] in srv.files

        # 3. `via="auto"` chooses Drive when `src_bytes > DRIVE_AUTO_THRESHOLD_BYTES` (monkeypatched small)!
        monkeypatch.setattr(colab_drive, "DRIVE_AUTO_THRESHOLD_BYTES", 10_000)
        res_auto = colab.push_stream(
            cfg, _ctx(cfg, jid, is_worker=False),
            host="gpu-box", src="/ds_push", session=sess, dst="/content",
            via="auto",
            chunk_bytes=256 * 1024,
            client_factory=lambda _c, _p: fake_client,
            ssh_builder=ssh_builder,
            drive_token_provider=srv.mint_token,
        )
        assert res_auto["via"] == "drive"

        # 4. `via="drive"` without quota project -> ColabPolicyError (rc=2)!
        cfg_no_qp, _, _ = _make_cfg(tmp_path, drive=srv, fake_state=fstate, quota_project=None)
        with pytest.raises(colab.ColabPolicyError, match="ZTC_WF_COLAB_QUOTA_PROJECT"):
            colab.push_stream(
                cfg_no_qp, _ctx(cfg_no_qp, jid, is_worker=False),
                host="gpu-box", src="/ds_push", session=sess, dst="/content",
                via="drive",
                client_factory=lambda _c, _p: fake_client,
                ssh_builder=ssh_builder,
            )


def test_relay_end_to_end_cache_put_list_verify_fetch_rm_for_worker(tmp_path: Path) -> None:
    """Worker with NO ZTC_WF_COLAB_QUOTA_PROJECT performs cache ops + fetch cleanly through ColabExecRelay."""
    srv_root = tmp_path / "ssh_server"
    _make_dataset(srv_root, "ds_w", {"d.bin": os.urandom(80 * 1024)})
    ssh_builder = make_fake_ssh_builder(srv_root)

    with FakeDriveServer() as srv:
        cfg_runner, fstate, _ = _make_cfg(tmp_path, drive=srv, quota_project="my-quota-project")
        cfg_worker, _, _ = _make_cfg(tmp_path, drive=srv, fake_state=fstate, quota_project=None)
        jid = "wf_20261209_000013_ee5555"
        jf, spec = _register_job(cfg_runner, jid)
        sess = _create_session(cfg_runner, jid, fstate)
        rt_root = tmp_path / "rt_worker"
        fake_client = _RemappingExecClient(rt_root)

        relay = colab_relay.ColabExecRelay(
            cfg_runner, jid, jf.dir, spec,
            heartbeat_interval_s=0.25, scan_interval_s=0.03,
            client_factory=lambda _c, _p: fake_client,
            drive_token_provider=srv.mint_token,
            ssh_builder=ssh_builder,
        )
        relay.start()
        try:
            wctx = _ctx(cfg_worker, jid, is_worker=True)
            put_r = colab_drive.cache_put(cfg_worker, wctx, host="gpu-box", src="/ds_w", name="w-ds", chunk_bytes=256 * 1024)
            assert put_r["ok"] is True
            lst_r = colab_drive.cache_list(cfg_worker, wctx, sync=True)
            assert lst_r["count"] == 1
            ver_r = colab_drive.cache_verify(cfg_worker, wctx, target="w-ds")
            assert ver_r["ok"] is True
            fet_r = colab_drive.fetch_to_runtime(cfg_worker, wctx, session=sess, name="w-ds", dst="/content")
            assert fet_r["ok"] is True
            assert (rt_root / "content" / "ds_w" / "d.bin").is_file()
            rm_r = colab_drive.cache_rm(cfg_worker, wctx, target="w-ds")
            assert rm_r["deleted"] is True
        finally:
            relay.stop(timeout=5.0)


def test_cli_subcommands_exit_codes_and_brief_back_compat(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    # 1. `colab=False` brief contains ZERO mention of relay/cache/fetch/drive!
    prompt_off = build_prompt_document(
        job_id="wf_20261209_000014_ff6666",
        task_title="Inspect repo",
        task_spec="Check files.",
        model="gemini-4-neon-xhigh",
        job_dir=tmp_path / "joff",
        ssh_hosts=(),
        read_only=True,
        fuse_review="off",
        fuse_review_focus=None,
        fuse_mcp_name="ztc-fuse",
        max_fuse_review_calls=2,
        colab=False,
    )
    assert "Google Colab" not in prompt_off
    assert "cache put" not in prompt_off
    assert "colab_relay" not in prompt_off

    # 2. `colab=True` brief mentions cache put, fetch, push --via, relay, and colab ssh unsupported.
    prompt_on = build_prompt_document(
        job_id="wf_20261209_000014_ff6666",
        task_title="Train on T4",
        task_spec="Run training.",
        model="gemini-4-neon-xhigh",
        job_dir=tmp_path / "jon",
        ssh_hosts=("gpu-box",),
        read_only=False,
        fuse_review="off",
        fuse_review_focus=None,
        fuse_mcp_name="ztc-fuse",
        max_fuse_review_calls=2,
        colab=True,
    )
    for needle in ("cache put", "fetch -s", "--via auto|drive|direct", "colab_relay", "colab ssh"):
        assert needle in prompt_on

    # 3. CLI policy refusal (`rc=2`) when quota project missing on `colab cache list --sync`!
    sd = tmp_path / "cli_state"
    rc = wf_cli.main(["colab", "cache", "list", "--sync", "--json", "--state-dir", str(sd)])
    assert rc == 2
    out = capsys.readouterr().out
    assert '"kind": "policy"' in out

    # 4. Config default ZTC_WF_DRIVE_CACHE_GB == 2000.0
    assert WorkfusionConfig.from_env().drive_cache_gb == 2000.0
    monkeypatch.setenv("ZTC_WF_DRIVE_CACHE_GB", "250")
    assert WorkfusionConfig.from_env().drive_cache_gb == 250.0


def test_drive_cache_trashed_cap_storage_quota_and_gc(tmp_path: Path) -> None:
    srv_root = tmp_path / "ssh_server"
    _make_dataset(srv_root, "ds_gc", {"z.bin": os.urandom(180 * 1024)})
    ssh_builder = make_fake_ssh_builder(srv_root)

    with FakeDriveServer() as srv:
        # 1. Trashed cache file still counts toward ZTC_WF_DRIVE_CACHE_GB!
        srv._create_file_record(
            {"name": "trashed.tar", "trashed": True, "appProperties": {"ztc_wf_cache": "1", "ztc_wf_complete": "1"}},
            b"T" * 400_000,
        )
        cfg, _, _ = _make_cfg(tmp_path, drive=srv, drive_cache_gb=0.0005)
        with pytest.raises(colab.ColabPolicyError, match="size cap exceeded"):
            colab_drive.cache_put(
                cfg, _ctx(cfg, None, is_worker=False),
                host="gpu-box", src="/ds_gc", chunk_bytes=256 * 1024,
                token_provider=srv.mint_token, ssh_builder=ssh_builder,
            )

        # 2. Insufficient account storageQuota blocks upload cleanly!
        cfg_big, _, _ = _make_cfg(tmp_path, drive=srv, drive_cache_gb=100.0)
        srv.quota_limit = 500_000
        srv.quota_usage = 490_000
        with pytest.raises(colab.ColabPolicyError, match="free space"):
            colab_drive.cache_put(
                cfg_big, _ctx(cfg_big, None, is_worker=False),
                host="gpu-box", src="/ds_gc", chunk_bytes=256 * 1024,
                token_provider=srv.mint_token, ssh_builder=ssh_builder,
            )
        srv.quota_limit = 10 * 1024 * 1024 * 1024

        # 3. gc_drive_cache cleans terminal-job ephemeral & >24h incomplete entries (never permanent!).
        j_done = "wf_20261209_000015_aa7777"
        _register_job(cfg_big, j_done, status=JobStatus.FAILED.value)
        eph_old = srv._create_file_record(
            {"name": "eph.tar", "appProperties": {"ztc_wf_cache": "1", "ztc_wf_complete": "1", "ztc_wf_ephemeral": "1", "ztc_wf_job": j_done}},
            b"E" * 100,
        )
        inc_old = srv._create_file_record(
            {"name": "inc.tar", "appProperties": {"ztc_wf_cache": "1", "ztc_wf_complete": "0"}},
            b"I" * 100,
        )
        srv.files[inc_old["id"]]["createdTime"] = "2020-01-01T00:00:00.000Z"
        perm_keep = srv._create_file_record(
            {"name": "keep.tar", "appProperties": {"ztc_wf_cache": "1", "ztc_wf_complete": "1", "ztc_wf_ephemeral": "0"}},
            b"K" * 100,
        )
        gcr = colab_drive.gc_drive_cache(cfg_big, _ctx(cfg_big, None, is_worker=False), token_provider=srv.mint_token)
        assert set(gcr["deleted_ids"]) == {eph_old["id"], inc_old["id"]}
        assert perm_keep["id"] in srv.files


def test_drive_nonzero_ssh_tar_and_fetch_abusive_and_302_blocked(tmp_path: Path) -> None:
    srv_root = tmp_path / "ssh_server"
    _make_dataset(srv_root, "ds_err", {"a.bin": os.urandom(64 * 1024)})
    real_ssh = make_fake_ssh_builder(srv_root)

    def _failing_tar_ssh(host: str, cmd: str) -> list[str]:
        if cmd.startswith("tar -cf -") or "--wf-tar-stream" in cmd:
            return [sys.executable, "-c", "import sys; sys.stdout.buffer.write(b'PARTIAL' * 5000); sys.stdout.buffer.flush(); sys.stderr.write('tar read error\\n'); sys.exit(2)"]
        return real_ssh(host, cmd)

    with FakeDriveServer() as srv:
        cfg, fstate, _ = _make_cfg(tmp_path, drive=srv)
        with pytest.raises(colab.ColabError, match="rc=2"):
            colab_drive.cache_put(
                cfg, _ctx(cfg, None, is_worker=False),
                host="gpu-box", src="/ds_err", chunk_bytes=256 * 1024,
                token_provider=srv.mint_token, ssh_builder=_failing_tar_ssh,
            )
        # Partial Drive file deleted!
        assert [f for f in srv.files.values() if f.get("mimeType") != colab_drive.CACHE_FOLDER_MIME] == []

        # Upload validly, then verify fetch refuses `cannotDownloadAbusiveFile` AND `302` redirect!
        jid = "wf_20261209_000016_bb8888"
        _register_job(cfg, jid)
        sess = _create_session(cfg, jid, fstate)
        colab_drive.cache_put(
            cfg, _ctx(cfg, jid, is_worker=False),
            host="gpu-box", src="/ds_err", name="err-ds", chunk_bytes=256 * 1024,
            token_provider=srv.mint_token, ssh_builder=real_ssh,
        )
        fc = _RemappingExecClient(tmp_path / "rt_err")
        srv.download_faults = [{"kind": "abusive"}]
        with pytest.raises(colab.ColabError, match="cannotDownloadAbusiveFile"):
            colab_drive.fetch_to_runtime(
                cfg, _ctx(cfg, jid, is_worker=False), session=sess, name="err-ds", dst="/content",
                client_factory=lambda _c, _p: fc, token_provider=srv.mint_token,
            )
        srv.download_faults = [{"kind": "redirect_302"}]
        with pytest.raises(colab.ColabError, match="drive_http_302"):
            colab_drive.fetch_to_runtime(
                cfg, _ctx(cfg, jid, is_worker=False), session=sess, name="err-ds", dst="/content",
                client_factory=lambda _c, _p: fc, token_provider=srv.mint_token,
            )


def test_relay_cancel_marker_blocks_queued_ghost_exec_and_gc(tmp_path: Path) -> None:
    cfg, fstate, _ = _make_cfg(tmp_path)
    jid = "wf_20261209_000017_cc9999"
    jf, spec = _register_job(cfg, jid)
    sess = _create_session(cfg, jid, fstate)
    marker = tmp_path / "ghost.txt"

    relay = colab_relay.ColabExecRelay(cfg, jid, jf.dir, spec, heartbeat_interval_s=0.3, scan_interval_s=0.03)
    relay.start()
    try:
        hb = read_json(jf.colab_relay_heartbeat)
        # First exec holds executor for 0.6s.
        t1 = threading.Thread(
            target=lambda: colab_relay.submit_relay_exec(jf.dir, sess, code="import time; time.sleep(0.6); print('OK1')", wall_timeout=20.0)
        )
        t1.start()
        time.sleep(0.15)
        # Queue second exec AND immediately plant its `cancel-<uuid>` marker!
        rid_c = "5" * 32
        (jf.colab_relay_dir / f"cancel-{rid_c}").write_text('{"req_id":"' + rid_c + '"}', encoding="utf-8")
        (jf.colab_relay_dir / f"req-{rid_c}.json").write_text(json.dumps({
            "version": 1, "req_id": rid_c, "epoch": hb["epoch"], "not_after": time.time() + 60.0,
            "op": "exec", "session": sess, "code": f"open({str(marker)!r}, 'w').write('GHOST')",
            "idle_timeout": 5.0, "wall_timeout": 10.0, "env": [],
        }), encoding="utf-8")
        t1.join(timeout=15.0)
        rp = jf.colab_relay_dir / f"resp-{rid_c}.json"
        for _ in range(80):
            if rp.is_file():
                break
            time.sleep(0.05)
        assert rp.is_file()
        assert read_json(rp)["ok"] is False
        assert not marker.exists()

        # Verify GC cleans stale resp & tmp files!
        old_resp = jf.colab_relay_dir / f"resp-{'9' * 32}.json"
        old_tmp = jf.colab_relay_dir / "req-old.tmp"
        old_resp.write_text("{}", encoding="utf-8")
        old_tmp.write_text("{}", encoding="utf-8")
        old_ts = time.time() - 7200.0
        os.utime(old_resp, (old_ts, old_ts))
        os.utime(old_tmp, (old_ts, old_ts))
        relay._gc_old_files()
        assert not old_resp.exists()
        assert not old_tmp.exists()
    finally:
        relay.stop(timeout=5.0)


def test_opus_review_regressions_h1_h3_m1_m3_m4_m5_m6_junction(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression suite covering post-coding Opus 5.5 review findings."""
    # M4: DriveApiError is a ColabError subclass.
    assert issubclass(colab_drive.DriveApiError, colab.ColabError)

    # M5: v2 HMAC detects tampering of ztc_wf_name, ztc_wf_job, and ztc_wf_ephemeral.
    srv_root = tmp_path / "ssh_server"
    _make_dataset(srv_root, "ds_reg", {"f.bin": os.urandom(64 * 1024)})
    ssh_builder = make_fake_ssh_builder(srv_root)

    with FakeDriveServer() as srv:
        cfg_r, fstate, _ = _make_cfg(tmp_path, drive=srv, quota_project="my-quota-project")
        cfg_w, _, _ = _make_cfg(tmp_path, drive=srv, fake_state=fstate, quota_project=None)
        jid = "wf_20261209_000018_dd1122"
        jf, spec = _register_job(cfg_r, jid)
        sess = _create_session(cfg_r, jid, fstate)
        hkey = colab_drive.load_or_create_hmac_key(cfg_r)

        p1 = colab_drive.cache_put(
            cfg_r, _ctx(cfg_r, jid, is_worker=False),
            host="gpu-box", src="/ds_reg", name="orig-name", chunk_bytes=256 * 1024,
            token_provider=srv.mint_token, ssh_builder=ssh_builder,
        )
        fid = p1["file_id"]
        assert colab_drive.verify_entry_mac(hkey, srv.files[fid])[0] is True
        for prop_k, bad_v in (("ztc_wf_name", "hijacked"), ("ztc_wf_job", "other_job"), ("ztc_wf_ephemeral", "1")):
            orig_v = srv.files[fid]["appProperties"].get(prop_k)
            srv.files[fid]["appProperties"][prop_k] = bad_v
            ok_m, reasons = colab_drive.verify_entry_mac(hkey, srv.files[fid])
            assert ok_m is False and "mac_mismatch" in reasons
            srv.files[fid]["appProperties"][prop_k] = orig_v

        # Dedupe rename recomputes valid v2 MAC!
        p2 = colab_drive.cache_put(
            cfg_r, _ctx(cfg_r, jid, is_worker=False),
            host="gpu-box", src="/ds_reg", name="renamed-ok", chunk_bytes=256 * 1024,
            token_provider=srv.mint_token, ssh_builder=ssh_builder,
        )
        assert p2["deduped"] is True and p2["name"] == "renamed-ok"
        assert colab_drive.verify_entry_mac(hkey, srv.files[fid])[0] is True
        colab_drive.cache_rm(cfg_r, _ctx(cfg_r, jid, is_worker=False), target=fid, token_provider=srv.mint_token)

        # H3: Source mutated between pre-manifest and tar -> rejected & uploaded Drive file deleted!
        mut_dir = _make_dataset(srv_root, "ds_mut", {"m.bin": b"BEFORE" * 5000})
        def _mutating_ssh(host: str, cmd: str) -> list[str]:
            if cmd.startswith("tar -cf -") or "--wf-tar-stream" in cmd:
                (mut_dir / "m.bin").write_bytes(b"AFTER!" * 5000)
            return ssh_builder(host, cmd)
        with pytest.raises(colab.ColabError, match="changed during upload"):
            colab_drive.cache_put(
                cfg_r, _ctx(cfg_r, jid, is_worker=False),
                host="gpu-box", src="/ds_mut", chunk_bytes=256 * 1024,
                token_provider=srv.mint_token, ssh_builder=_mutating_ssh,
            )
        assert [f for f in srv.files.values() if f.get("mimeType") != colab_drive.CACHE_FOLDER_MIME] == []

        # H1 + M3: Worker with NO quota_project calls `push_stream(..., via="auto")` (patched default_ssh_cmd)
        # AND an `exec` completes concurrently while a slow `cache_put` runs on the Drive lane!
        rt_root = tmp_path / "rt_h1"
        fc = _RemappingExecClient(rt_root, base_argv=list(cfg_r.colab_command_prefix or ()))
        def _slow_tar_ssh(host: str, cmd: str) -> list[str]:
            if (cmd.startswith("tar -cf -") or "--wf-tar-stream" in cmd) and "ds_slow" in cmd:
                time.sleep(0.8)
            return ssh_builder(host, cmd)
        _make_dataset(srv_root, "ds_slow", {"s.bin": os.urandom(32 * 1024)})
        monkeypatch.setattr(colab, "default_ssh_cmd", ssh_builder)
        monkeypatch.setattr(colab_drive, "DRIVE_AUTO_THRESHOLD_BYTES", 10_000)

        relay = colab_relay.ColabExecRelay(
            cfg_r, jid, jf.dir, spec,
            heartbeat_interval_s=0.25, scan_interval_s=0.03,
            client_factory=lambda _c, _p: fc,
            drive_token_provider=srv.mint_token,
            ssh_builder=_slow_tar_ssh,
        )
        relay.start()
        try:
            wctx = _ctx(cfg_w, jid, is_worker=True)
            pr = colab.push_stream(
                cfg_w, wctx,
                host="gpu-box", src="/ds_reg", session=sess, dst="/content",
                via="auto", chunk_bytes=256 * 1024,
            )
            assert pr["ok"] is True and pr["via"] == "drive" and pr["ephemeral_deleted"] is True

            # M3: Start slow cache_put on Drive lane, then verify fast exec returns BEFORE slow put ends!
            put_done = [0.0]
            def _bg_put() -> None:
                colab_drive.cache_put(cfg_w, wctx, host="gpu-box", src="/ds_slow", chunk_bytes=256 * 1024)
                put_done[0] = time.monotonic()
            tp = threading.Thread(target=_bg_put)
            tp.start()
            time.sleep(0.15)
            # Relay's exec lane invokes fake_colab via subprocess (independent of _t_drive!).
            er = colab_relay.submit_relay_exec(jf.dir, sess, code="print('FAST_EXEC')", wall_timeout=15.0)
            exec_done = time.monotonic()
            tp.join(timeout=15.0)
            assert er.returncode == 0 and "FAST_EXEC" in er.stdout
            assert put_done[0] > 0.0 and exec_done < put_done[0]

            # M1: Control characters expanding JSON response > 3 MiB read cleanly (up to 16 MiB cap)!
            er_ctrl = colab_relay.submit_relay_exec(
                jf.dir, sess,
                code="import sys; sys.stdout.write('\\x01' * 650000); sys.stdout.flush()",
                wall_timeout=20.0,
            )
            assert er_ctrl.returncode == 0
            assert len(er_ctrl.stdout) == 650000
        finally:
            relay.stop(timeout=5.0)

        # M6: Relay with empty frozen ssh_hosts fails closed even if worker tampers spec.json!
        j_empty = "wf_20261209_000019_ee3344"
        jf_e, spec_e = _register_job(cfg_r, j_empty, ssh_hosts=[])
        relay_e = colab_relay.ColabExecRelay(
            cfg_r, j_empty, jf_e.dir, spec_e,
            heartbeat_interval_s=0.25, scan_interval_s=0.03,
            drive_token_provider=srv.mint_token, ssh_builder=ssh_builder,
        )
        relay_e.start()
        try:
            tampered = dict(spec_e)
            tampered["ssh_hosts"] = ["gpu-box"]
            atomic_write_json(jf_e.spec, tampered)
            with pytest.raises(colab.ColabPolicyError, match="ssh_hosts"):
                colab_drive.cache_put(
                    cfg_w, _ctx(cfg_w, j_empty, is_worker=True),
                    host="gpu-box", src="/ds_reg", chunk_bytes=256 * 1024,
                )
        finally:
            relay_e.stop(timeout=5.0)

    # Windows junction & _DirPin rename-blocking test (no admin privilege required!).
    if sys.platform == "win32":
        import _winapi

        target_d = tmp_path / "junc_target"
        target_d.mkdir()
        junc_d = tmp_path / "junc_link"
        _winapi.CreateJunction(str(target_d), str(junc_d))
        try:
            assert colab_relay._is_reparse_point_win(junc_d) is True
        finally:
            with contextlib.suppress(OSError):
                junc_d.rmdir()

        pin_dir = tmp_path / "pin_test_dir"
        pin_dir.mkdir()
        pin = colab_relay._DirPin(pin_dir)
        assert pin.acquire() is True
        try:
            with pytest.raises(PermissionError):
                os.rename(str(pin_dir), str(tmp_path / "pin_renamed"))
        finally:
            pin.release()
