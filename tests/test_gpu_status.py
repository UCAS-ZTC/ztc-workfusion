"""Tests for Feature 2: GPU/gq status probe parsing, idle_since carry-over, poller lock, CLI, health_check."""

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

from ztc_workfusion.config import WorkfusionConfig
from ztc_workfusion.gpu_status import (
    apply_idle_since,
    build_remote_probe_script,
    format_gpu_table,
    gpu_poll_loop,
    gpu_status_summary,
    is_gpu_idle,
    parse_nvidia_smi_csv,
    parse_probe_output,
    poll_once_if_stale,
    read_gpu_status,
)
from ztc_workfusion.job_manager import JobManager

from test_workfusion import REPO_ROOT, _config


def test_parse_nvidia_smi_and_gq_fixtures() -> None:
    fixture = (
        "===GPU===\n"
        "0, 54, 6741, 46068\n"
        "2, 0, 12, 46068\n"
        "1, 9.5 %, 1020 MiB, 46068 MiB\n"
        "3, [N/A], 500, 46068\n"
        "GPU_RC\t0\n"
        "===GQ===\n"
        "GQ\trunning\t4\n"
        "GQ\tpending\t12\n"
        "GQ\tready\t2\n"
        "GQ\tblocked\t9\n"
        "GQ\theld\t1\n"
    )
    ok, gpus, gq, err = parse_probe_output(fixture)
    assert ok is True and err is None
    assert [g["index"] for g in gpus] == [0, 1, 2, 3]
    assert gpus[0] == {"index": 0, "util": 54, "mem_used": 6741, "mem_total": 46068}
    assert gpus[1] == {"index": 1, "util": 9.5, "mem_used": 1020, "mem_total": 46068}
    assert gpus[2] == {"index": 2, "util": 0, "mem_used": 12, "mem_total": 46068}
    assert gpus[3] == {"index": 3, "util": None, "mem_used": 500, "mem_total": 46068}
    assert gq == {"running": 4, "pending": 12, "ready": 2, "blocked": 9, "held": 1}

    # nvidia-smi failure
    bad_rc = "===GPU===\nNVIDIA-SMI has failed because driver lost\nGPU_RC\t9\n===GQ===\nGQ\trunning\t1\n"
    ok2, gpus2, gq2, err2 = parse_probe_output(bad_rc)
    assert ok2 is False and gpus2 == [] and "driver lost" in (err2 or "") and gq2 == {"running": 1}

    # nvidia-smi missing
    ok3, _, _, err3 = parse_probe_output("===GPU===\nGPU_ERR\tnvidia-smi not found\n")
    assert ok3 is False and "not found" in (err3 or "")

    # Unexpected stdout with no section marker
    ok4, _, _, err4 = parse_probe_output("Permission denied (publickey).")
    assert ok4 is False and "Permission denied" in (err4 or "")

    # GPU ok, gq_root missing -> GPU data preserved, gq holds error
    ok5, gpus5, gq5, err5 = parse_probe_output(
        "===GPU===\n0, 1, 100, 24576\nGPU_RC\t0\n===GQ===\nGQ_ERR\tgq_root not found\n"
    )
    assert ok5 is True and err5 is None and len(gpus5) == 1 and gq5 == {"error": "gq_root not found"}

    # Garbage CSV lines
    g_empty, bad_lines = parse_nvidia_smi_csv("not,csv\n0, junk, junk, junk\n")
    assert g_empty == [] and len(bad_lines) == 2

    # Script omits GQ section when gq_root is None
    assert "===GQ===" not in build_remote_probe_script(None)
    assert "===GQ===" in build_remote_probe_script("/opt/gq")


def test_idle_thresholds_and_idle_since_carryover() -> None:
    assert is_gpu_idle(9, 1023) is True
    assert is_gpu_idle(9.9, 1023.9) is True
    assert is_gpu_idle(10, 500) is False
    assert is_gpu_idle(5, 1024) is False
    assert is_gpu_idle(None, 0) is False
    assert is_gpu_idle(0, None) is False

    t1 = "2026-01-01T00:00:00.000Z"
    t2 = "2026-01-01T00:05:00.000Z"
    t3 = "2026-01-01T00:10:00.000Z"
    t4 = "2026-01-01T00:15:00.000Z"

    # Poll 1: GPU 0 idle, GPU 1 busy
    g1, cnt1 = apply_idle_since(
        [{"index": 0, "util": 2, "mem_used": 100, "mem_total": 46068},
         {"index": 1, "util": 80, "mem_used": 20000, "mem_total": 46068}],
        None, "gpu-box", t1,
    )
    assert cnt1 == 1 and g1[0]["idle_since"] == t1 and g1[1]["idle_since"] is None
    rec1 = {"host": "gpu-box", "ok": True, "probed_at": t1, "gpus": g1}

    # Poll 2: GPU 0 stays idle (carries t1), GPU 1 becomes idle (gets t2)
    g2, cnt2 = apply_idle_since(
        [{"index": 0, "util": 0, "mem_used": 200, "mem_total": 46068},
         {"index": 1, "util": 3, "mem_used": 512, "mem_total": 46068}],
        rec1, "gpu-box", t2,
    )
    assert cnt2 == 2 and g2[0]["idle_since"] == t1 and g2[1]["idle_since"] == t2
    rec2 = {"host": "gpu-box", "ok": True, "probed_at": t2, "gpus": g2}

    # Poll 3: GPU 0 hits mem_used=1024 (busy -> None), GPU 1 stays idle (keeps t2)
    g3, cnt3 = apply_idle_since(
        [{"index": 0, "util": 0, "mem_used": 1024, "mem_total": 46068},
         {"index": 1, "util": 1, "mem_used": 10, "mem_total": 46068}],
        rec2, "gpu-box", t3,
    )
    assert cnt3 == 1 and g3[0]["idle_since"] is None and g3[1]["idle_since"] == t2
    rec3 = {"host": "gpu-box", "ok": True, "probed_at": t3, "gpus": g3}

    # Poll 4: GPU 0 becomes idle again -> fresh t4; different host does NOT carry over
    g4, cnt4 = apply_idle_since(
        [{"index": 0, "util": 1, "mem_used": 10, "mem_total": 46068},
         {"index": 1, "util": 1, "mem_used": 10, "mem_total": 46068}],
        rec3, "gpu-box", t4,
    )
    assert cnt4 == 2 and g4[0]["idle_since"] == t4 and g4[1]["idle_since"] == t2
    g_other, _ = apply_idle_since(
        [{"index": 1, "util": 1, "mem_used": 10, "mem_total": 46068}],
        rec3, "other-box", t4,
    )
    assert g_other[0]["idle_since"] == t4


def test_poll_once_records_failure_without_raising(tmp_path: Path) -> None:
    sf = tmp_path / "gpu_status.json"
    lf = tmp_path / "locks" / "gpu_status.lock"

    def boom(host: str, gq_root, timeout: float):
        raise RuntimeError("network unreachable")

    did, rec = poll_once_if_stale(
        status_file=sf, lock_file=lf, host="gpu-box", gq_root="/opt/gq",
        interval_seconds=60.0, probe_fn=boom,
    )
    assert did is True and rec is not None
    assert rec["ok"] is False and "network unreachable" in rec["error"]
    assert rec["gpus"] == [] and rec["idle_count"] == 0
    assert read_gpu_status(sf)["ok"] is False

    # Still fresh after error -> second caller backs off instead of hammering dead host
    calls = 0

    def count_probe(host, gq_root, timeout):
        nonlocal calls
        calls += 1
        return True, [], {}, None

    did2, _ = poll_once_if_stale(
        status_file=sf, lock_file=lf, host="gpu-box", gq_root="/opt/gq",
        interval_seconds=60.0, probe_fn=count_probe,
    )
    assert did2 is False and calls == 0


@pytest.mark.asyncio
async def test_two_concurrent_async_pollers_probe_once_per_interval(tmp_path: Path) -> None:
    sf = tmp_path / "gpu_status.json"
    lf = tmp_path / "locks" / "gpu_status.lock"
    call_times: list[float] = []
    mu = threading.Lock()

    def slow_probe(host: str, gq_root, timeout: float):
        time.sleep(0.15)
        with mu:
            call_times.append(time.monotonic())
        return (
            True,
            [{"index": 0, "util": 0, "mem_used": 128, "mem_total": 46068}],
            {"running": 1, "pending": 0, "ready": 0, "blocked": 0, "held": 0},
            None,
        )

    stop = asyncio.Event()
    t1 = asyncio.create_task(gpu_poll_loop(
        status_file=sf, lock_file=lf, host="gpu-box", gq_root="/opt/gq",
        interval_seconds=1.2, probe_fn=slow_probe, stop_event=stop, jitter=False,
    ))
    t2 = asyncio.create_task(gpu_poll_loop(
        status_file=sf, lock_file=lf, host="gpu-box", gq_root="/opt/gq",
        interval_seconds=1.2, probe_fn=slow_probe, stop_event=stop, jitter=False,
    ))
    await asyncio.sleep(0.6)
    stop.set()
    await asyncio.gather(t1, t2)
    assert len(call_times) == 1, f"expected 1 probe across 2 concurrent pollers, got {len(call_times)}"
    data = read_gpu_status(sf)
    assert data is not None and data["ok"] is True and data["idle_count"] == 1


def test_two_concurrent_os_processes_probe_only_once(tmp_path: Path) -> None:
    sf = tmp_path / "gpu_status.json"
    lf = tmp_path / "locks" / "gpu_status.lock"
    log_f = tmp_path / "probes.log"
    worker = (
        "import time\nfrom pathlib import Path\n"
        "from ztc_workfusion.gpu_status import poll_once_if_stale\n"
        f"sf, lf, lg = Path({str(sf)!r}), Path({str(lf)!r}), Path({str(log_f)!r})\n"
        "def fp(h, g, t):\n"
        "  time.sleep(0.35)\n"
        "  with open(lg, 'a', encoding='utf-8') as fh: fh.write('hit\\n')\n"
        "  return True, [{'index': 0, 'util': 1, 'mem_used': 50, 'mem_total': 16384}], {'running': 0, 'pending': 0}, None\n"
        "did, _ = poll_once_if_stale(status_file=sf, lock_file=lf, host='gpu-box', interval_seconds=30.0, probe_fn=fp)\n"
        "print('DID' if did else 'SKIP')\n"
    )
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")}
    p1 = subprocess.Popen([sys.executable, "-c", worker], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
    p2 = subprocess.Popen([sys.executable, "-c", worker], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
    o1, e1 = p1.communicate(timeout=15)
    o2, e2 = p2.communicate(timeout=15)
    assert p1.returncode == 0, e1
    assert p2.returncode == 0, e2
    results = sorted([o1.strip(), o2.strip()])
    assert results == ["DID", "SKIP"], results
    hits = log_f.read_text(encoding="utf-8").splitlines()
    assert len(hits) == 1


@pytest.mark.asyncio
async def test_health_check_and_cli_gpu(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ZTC_WF_GPU_POLL_SEC", "0")
    assert WorkfusionConfig.from_env().gpu_poll_seconds == 0
    monkeypatch.delenv("ZTC_WF_GPU_POLL_SEC")
    assert WorkfusionConfig.from_env().gpu_poll_seconds == 60

    cfg = _config(tmp_path)
    mgr = JobManager(cfg)
    h0 = await mgr.health_check()
    assert h0["gpu_status"] is None and h0["gpu_poll_seconds"] == 60

    # Write a status file and verify health_check summary + table formatting
    now = time.time()
    poll_once_if_stale(
        status_file=cfg.gpu_status_file,
        lock_file=cfg.gpu_poll_lock,
        host="gpu-host",
        gq_root="/opt/gq",
        interval_seconds=60.0,
        probe_fn=lambda h, g, t: (
            True,
            [{"index": 0, "util": 0, "mem_used": 64, "mem_total": 46068},
             {"index": 1, "util": 65, "mem_used": 30000, "mem_total": 46068}],
            {"running": 2, "pending": 5, "ready": 1, "blocked": 4, "held": 0},
            None,
        ),
        now_fn=lambda: now - 300.0,
    )
    h1 = await mgr.health_check()
    gs = h1["gpu_status"]
    assert gs is not None and gs["host"] == "gpu-host" and gs["ok"] is True
    assert gs["gpu_count"] == 2 and gs["idle_count"] == 1
    assert gs["gq"]["blocked"] == 4 and gs["age_seconds"] >= 299.0

    rec = read_gpu_status(cfg.gpu_status_file)
    assert rec is not None
    tbl = format_gpu_table(rec, now_epoch=now)
    assert "idle: 1/2" in tbl and "idle (5m)" in tbl and "busy" in tbl and "blocked=4" in tbl
    assert gpu_status_summary(tmp_path / "missing.json") is None

    # CLI refuses when no SSH host is configured
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT / "src"), "ZTC_WF_LOCAL_ENV": "off"}
    env.pop("ZTC_WF_ALLOWED_SSH_HOSTS", None)
    env.pop("ZTC_WF_DEFAULT_SSH_HOSTS", None)
    r_none = subprocess.run(
        [sys.executable, "-m", "ztc_workfusion.cli", "gpu", "--state-dir", str(cfg.state_dir)],
        capture_output=True, text=True, env=env, cwd=str(REPO_ROOT),
    )
    assert r_none.returncode == 2

    # CLI refuses disallowed host
    env["ZTC_WF_ALLOWED_SSH_HOSTS"] = "gpu-box"
    r_bad = subprocess.run(
        [sys.executable, "-m", "ztc_workfusion.cli", "gpu", "--host", "evil-box", "--state-dir", str(cfg.state_dir)],
        capture_output=True, text=True, env=env, cwd=str(REPO_ROOT),
    )
    assert r_bad.returncode == 2


def test_transient_error_preserves_idle_since_and_nondefault_host_no_overwrite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ztc_workfusion import gpu_status as gs_mod
    from ztc_workfusion.fsutil import FileLock

    sf = tmp_path / "gpu_status.json"
    lf = tmp_path / "locks" / "gpu_status.lock"
    t0 = 1700000000.0
    # Poll 1: ok, GPU 0 idle
    _, r1 = poll_once_if_stale(
        status_file=sf, lock_file=lf, host="gpu-host", interval_seconds=60.0,
        probe_fn=lambda h, g, t: (True, [{"index": 0, "util": 0, "mem_used": 64, "mem_total": 46068}], {}, None),
        now_fn=lambda: t0,
    )
    first_idle = r1["gpus"][0]["idle_since"]
    assert first_idle is not None
    # Poll 2 (65s later): transient failure saves last_idle_since
    _, r2 = poll_once_if_stale(
        status_file=sf, lock_file=lf, host="gpu-host", interval_seconds=60.0,
        probe_fn=lambda h, g, t: (False, [], {}, "temporary timeout"),
        now_fn=lambda: t0 + 65.0,
    )
    assert r2["ok"] is False and r2["last_idle_since"]["0"] == first_idle
    # Poll 3 (130s later, within gap): recovers and preserves original idle_since!
    _, r3 = poll_once_if_stale(
        status_file=sf, lock_file=lf, host="gpu-host", interval_seconds=60.0,
        probe_fn=lambda h, g, t: (True, [{"index": 0, "util": 1, "mem_used": 64, "mem_total": 46068}], {}, None),
        now_fn=lambda: t0 + 130.0,
    )
    assert r3["ok"] is True and r3["gpus"][0]["idle_since"] == first_idle

    # #16 Non-default host probe does NOT overwrite default host's gpu_status.json
    cfg = _config(tmp_path)
    mgr = JobManager(cfg)
    poll_once_if_stale(
        status_file=cfg.gpu_status_file, lock_file=cfg.gpu_poll_lock, host="gpu-host", interval_seconds=60.0,
        probe_fn=lambda h, g, t: (True, [{"index": 0, "util": 0, "mem_used": 64, "mem_total": 46068}], {}, None),
        now_fn=lambda: t0,
    )
    monkeypatch.setattr(
        gs_mod, "probe_ssh_gpu_status",
        lambda h, g, to, **kw: (True, [{"index": 0, "util": 99, "mem_used": 8000, "mem_total": 8192}], {}, None),
    )
    ok_other, rec_other = mgr.probe_gpu_now(host="board-host")
    assert ok_other is True and rec_other["host"] == "board-host"
    assert read_gpu_status(cfg.gpu_status_file)["host"] == "gpu-host"  # untouched!

    # #17 Forced probe never runs unlocked when lock is held elsewhere
    holder = FileLock(lf)
    assert holder.try_acquire()
    ran = False
    try:
        def should_not_run(h, g, t):
            nonlocal ran
            ran = True
            return True, [], {}, None

        did_f, rec_f = poll_once_if_stale(
            status_file=sf, lock_file=lf, host="gpu-host", interval_seconds=60.0,
            force=True, timeout=0.2, probe_fn=should_not_run,
        )
        # Note timeout is clamped min 2.0s; test with short fake FileLock acquire returning False? Actually wait 2s is fine!
        assert did_f is False and ran is False and rec_f is not None and rec_f["ok"] is False
    finally:
        holder.release()

