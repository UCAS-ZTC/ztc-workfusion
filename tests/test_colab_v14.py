"""Comprehensive test suite for v1.4.0 Data Drive backend (`colab_rclone.py`), relay v1.4, and 5 field fixes."""

from __future__ import annotations

import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Any, Optional

import pytest

from ztc_workfusion import (
    __version__,
    agy_runner,
    cli,
    colab,
    colab_drive,
    colab_rclone,
    colab_relay,
    runner,
)
from ztc_workfusion.config import (
    DEFAULT_DATA_DRIVE_REMOTE,
    DEFAULT_PUSH_MAX_GB,
    WorkfusionConfig,
    normalize_data_drive_remote,
    normalize_drive_deny_globs,
    resolve_default_rclone,
)
from ztc_workfusion.fsutil import atomic_write_json, read_json
from ztc_workfusion.job_manager import JobManager
from ztc_workfusion.jobstore import JobFiles

from fake_colab import FakeJupyterServer, make_fake_ssh_builder
from fake_drive import FakeDriveServer
from fake_rclone import (
    FAKE_ACCESS_TOKEN,
    FAKE_CLIENT_SECRET,
    FAKE_OTHER_REFRESH_TOKEN,
    FAKE_RCLONE_VERSION,
    FAKE_REFRESH_TOKEN,
    FakeRcloneDownloadServer,
    init_fake_rclone_state,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
FAKE_COLAB_PY = Path(__file__).resolve().parent / "fake_colab.py"
FAKE_RCLONE_PY = Path(__file__).resolve().parent / "fake_rclone.py"
ALL_FAKE_SECRETS = (
    FAKE_CLIENT_SECRET,
    FAKE_ACCESS_TOKEN,
    FAKE_REFRESH_TOKEN,
    FAKE_OTHER_REFRESH_TOKEN,
)


def _assert_no_secrets(text: str, *, label: str = "") -> None:
    for sec in ALL_FAKE_SECRETS:
        assert sec not in text, f"Secret leaked in {label or 'output'}: {sec[:16]}..."


def _make_tar_bytes(files: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.PAX_FORMAT) as tf:
        for rel, data in sorted(files.items()):
            ti = tarfile.TarInfo(name=rel)
            ti.size = len(data)
            ti.mode = 0o644
            tf.addfile(ti, io.BytesIO(data))
    return buf.getvalue()


def _md5_bytes(data: bytes) -> str:
    return hashlib.md5(data).hexdigest().lower()


def _make_v14_cfg(
    tmp_path: Path,
    *,
    fake_colab_state: Optional[Path] = None,
    fake_rclone_state: Optional[Path] = None,
    drive_root: Optional[Path] = None,
    drive_srv: Optional[FakeDriveServer] = None,
    data_drive_remote: Optional[str] = "wfdrive",
    drive_deny_globs: tuple[str, ...] = (),
    push_max_gb: float = DEFAULT_PUSH_MAX_GB,
    quota_project: Optional[str] = "my-quota-project",
    **overrides: Any,
) -> tuple[WorkfusionConfig, Path, Path, Path]:
    state_dir = tmp_path / "state"
    ws = tmp_path / "ws"
    ws.mkdir(parents=True, exist_ok=True)
    fstate = fake_colab_state or (tmp_path / "fake_colab_state.json")
    rstate = fake_rclone_state or (tmp_path / "fake_rclone_state.json")
    droot = drive_root or (tmp_path / "fake_drive_root")
    if not rstate.exists():
        init_fake_rclone_state(rstate, droot, remote=data_drive_remote or "wfdrive")
    ccfg = tmp_path / "colab_sessions.json"
    defaults: dict[str, Any] = dict(
        agy_bin="agy",
        default_workspace=str(ws),
        state_dir=state_dir,
        schema_path=REPO_ROOT / "schemas" / "cv_report_schema.json",
        agy_settings_path=REPO_ROOT / "config" / "agy_worker_settings.json",
        allowed_ssh_hosts=("gpu-box",),
        default_ssh_hosts=("gpu-box",),
        colab_command_prefix=(sys.executable, str(FAKE_COLAB_PY), "--state", str(fstate)),
        colab_cli_config=ccfg,
        colab_quota_project=quota_project,
        colab_poll_seconds=0,
        allow_loopback_colab_url=True,
        data_drive_remote=data_drive_remote,
        rclone_cli=None,
        rclone_command_prefix=(sys.executable, str(FAKE_RCLONE_PY), "--state", str(rstate)),
        drive_deny_globs=drive_deny_globs,
        push_max_gb=push_max_gb,
    )
    if drive_srv is not None:
        defaults["drive_api_base"] = drive_srv.api_base
        defaults["drive_upload_base"] = drive_srv.upload_base
        defaults["drive_token_uri"] = drive_srv.token_uri
    defaults.update(overrides)
    return WorkfusionConfig(**defaults), fstate, rstate, droot


def _register_job(
    cfg: WorkfusionConfig,
    job_id: str,
    *,
    write_scope: Optional[list[str]] = None,
    read_only: bool = False,
    colab_enabled: bool = True,
    budget_cu: float = 20.0,
) -> tuple[JobFiles, dict[str, Any]]:
    jdir = Path(cfg.default_workspace or ".") / ".workfusion" / "jobs" / job_id
    jf = JobFiles(jdir)
    jdir.mkdir(parents=True, exist_ok=True)
    (jdir / "artifacts").mkdir(parents=True, exist_ok=True)
    spec: dict[str, Any] = {
        "job_id": job_id,
        "workspace_dir": str(cfg.default_workspace),
        "mode": "READ_ONLY" if read_only else "WRITE",
        "read_only": bool(read_only),
        "colab": bool(colab_enabled),
        "colab_budget_cu": float(budget_cu),
        "ssh_hosts": list(cfg.allowed_ssh_hosts),
        "write_scope": list(write_scope or []),
        "runtime": {
            "state_dir": str(cfg.state_dir),
            "colab": colab.policy_to_runtime_dict(cfg),
        },
    }
    atomic_write_json(jf.spec, spec)
    atomic_write_json(jf.status, {"job_id": job_id, "status": "RUNNING", "pid": os.getpid(), "updated_at": time.time()})
    cfg.jobs_index_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(cfg.jobs_index_dir / f"{job_id}.json", {
        "job_id": job_id, "job_dir": str(jdir), "workspace_dir": str(cfg.default_workspace), "status": "RUNNING",
    })
    if colab_enabled:
        colab.freeze_policy_on_submit(cfg, job_id, budget_cu)
    return jf, spec


def _ctx(cfg: WorkfusionConfig, job_id: Optional[str], *, is_worker: bool = True) -> colab.CallerContext:
    jdir = (Path(cfg.default_workspace or ".") / ".workfusion" / "jobs" / job_id) if job_id else None
    return colab.CallerContext(is_worker=is_worker, job_id=job_id, job_dir=jdir, state_dir=cfg.state_dir)


class _V14LocalRuntimeHttp:
    """In-memory + temp-dir Jupyter Contents API double recording EVERY PUT & DELETE."""

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "content").mkdir(exist_ok=True)
        (self.root / "tmp").mkdir(exist_ok=True)
        self.puts: list[tuple[str, bytes]] = []
        self.deletes: list[str] = []

    def _map(self, remote_path: str) -> Path:
        return self.root / remote_path.strip("/")

    def get_meta(self, remote_path: str, *, timeout: float = 20.0) -> Optional[dict[str, Any]]:
        p = self._map(remote_path)
        if not p.exists():
            return None
        return {
            "path": remote_path.strip("/"),
            "type": "directory" if p.is_dir() else "file",
            "size": p.stat().st_size if p.is_file() else 0,
        }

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
        # On Windows NTFS, polling concurrently with atomic os.replace() can briefly raise PermissionError.
        for _ in range(10):
            try:
                return p.read_bytes()
            except PermissionError:
                time.sleep(0.02)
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


class _V14RemappingExecClient:
    """Executes actual v1.4 Colab bootstrap/fetch/save scripts inside `rt_root` with fake rclone shim."""

    def __init__(
        self,
        rt_root: Path,
        rclone_state: Path,
        *,
        fake_disk_free_bytes: Optional[int] = None,
    ) -> None:
        self.rt_root = rt_root.resolve()
        self.rclone_state = rclone_state.resolve()
        self.http = _V14LocalRuntimeHttp(self.rt_root)
        self.exec_history: list[str] = []
        self.fake_disk_free_bytes = fake_disk_free_bytes

    def http_for_session(self, session: str, *, refresh: bool = False, min_ttl_seconds: float = 0.0, timeout: float = 30.0) -> _V14LocalRuntimeHttp:
        return self.http

    def _rclone_shim_prologue(self) -> str:
        c_dir = (self.rt_root / "content").as_posix()
        t_dir = (self.rt_root / "tmp").as_posix()
        mapped_rbin = f"{c_dir}/.wf/rclone"
        lines = [
            "import os as _os, shutil as _sh, subprocess as _sp, sys as _sy",
            f"_WF_MAP_RBIN = {mapped_rbin!r}",
            f"_WF_FAKE_RC = [{sys.executable!r}, {str(FAKE_RCLONE_PY)!r}, '--state', {str(self.rclone_state)!r}]",
            "def _wf_rw_cmd(cmd):",
            "    if isinstance(cmd, (list, tuple)) and cmd:",
            "        c0 = str(cmd[0]).replace('\\\\', '/')",
            "        if c0 == _WF_MAP_RBIN or c0.endswith('/.wf/rclone'):",
            "            return _WF_FAKE_RC + list(cmd[1:])",
            "    return cmd",
            "_wf_orig_run = _sp.run",
            "def _wf_run(cmd, *a, **kw):",
            "    return _wf_orig_run(_wf_rw_cmd(cmd), *a, **kw)",
            "_sp.run = _wf_run",
            "_wf_orig_popen = _sp.Popen",
            "class _WfPopen(_wf_orig_popen):",
            "    def __init__(self, cmd, *a, **kw):",
            "        super().__init__(_wf_rw_cmd(cmd), *a, **kw)",
            "_sp.Popen = _WfPopen",
        ]
        if self.fake_disk_free_bytes is not None:
            fb = int(self.fake_disk_free_bytes)
            lines += [
                "_wf_orig_du = _sh.disk_usage",
                "def _wf_du(p):",
                "    d = _wf_orig_du(p)",
                f"    return _sh._ntuple_diskusage(max(d.total, {fb}), max(0, max(d.total, {fb}) - {fb}), {fb})",
                "_sh.disk_usage = _wf_du",
            ]
        # Keep posix root helper clean
        _ = t_dir
        return "\n".join(lines) + "\n"

    def _remap_code(self, code: str) -> str:
        c_dir = (self.rt_root / "content").as_posix()
        t_dir = (self.rt_root / "tmp").as_posix()
        out = code.replace("/content/", c_dir + "/").replace("'/content'", repr(c_dir)).replace('"/content"', json.dumps(c_dir))
        out = out.replace("/tmp/", t_dir + "/").replace("'/tmp'", repr(t_dir)).replace('"/tmp"', json.dumps(t_dir))
        return out

    def exec_code(self, session: str, *, code: str, timeout: float = 60.0, wall_timeout: Optional[float] = None, env: Any = None) -> colab.ExecResult:
        self.exec_history.append(code)
        mapped = self._rclone_shim_prologue() + self._remap_code(code)
        proc = subprocess.run(
            [sys.executable, "-c", mapped],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=60.0,
            check=False,
        )
        # If prep_code just wrote a detached `run.py`, prepend the same shim prologue so `python -I run.py` uses fake_rclone too!
        if "WF_PREP=OK" in code:
            for run_py in (self.rt_root / "tmp").glob("wf_d*/run.py"):
                orig = run_py.read_text(encoding="utf-8")
                if "_WF_MAP_RBIN" not in orig:
                    run_py.write_text(self._rclone_shim_prologue() + orig, encoding="utf-8")
        return colab.ExecResult(
            returncode=proc.returncode,
            stdout=proc.stdout.decode("utf-8", "replace"),
            stderr=proc.stderr.decode("utf-8", "replace"),
        )


# ---------------------------------------------------------------------------- 1. Config & Health Check

def test_v14_config_and_data_drive_health_check(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert tuple(int(x) for x in __version__.split(".")[:2]) >= (1, 4)
    assert normalize_data_drive_remote(None) == DEFAULT_DATA_DRIVE_REMOTE
    assert normalize_data_drive_remote("wfdrive:") == "wfdrive"
    assert normalize_data_drive_remote("off") is None
    with pytest.raises(ValueError, match="ZTC_WF_DATA_DRIVE_REMOTE"):
        normalize_data_drive_remote("bad remote!")

    assert normalize_drive_deny_globs("server:**/test/**, drive:ztc-datasets/secret/*, **/test/**") == (
        "server:**/test/**",
        "drive:ztc-datasets/secret/*",
        "**/test/**",
    )
    # Reject .bat/.cmd shims
    bad_bat = tmp_path / "rclone.bat"
    bad_bat.write_text("@echo off\n", encoding="utf-8")
    assert resolve_default_rclone(str(bad_bat)) is None

    # Config env loading
    monkeypatch.setenv("ZTC_WF_DATA_DRIVE_REMOTE", "my_drive")
    monkeypatch.setenv("ZTC_WF_DRIVE_DENY_GLOBS", "**/test_set/**,*.secret")
    monkeypatch.setenv("ZTC_WF_PUSH_MAX_GB", "12.5")
    env_cfg = WorkfusionConfig.from_env()
    assert env_cfg.data_drive_remote == "my_drive"
    assert env_cfg.drive_deny_globs == ("**/test_set/**", "*.secret")
    assert env_cfg.push_max_gb == 12.5
    assert env_cfg.rclone_cli is None  # conftest isolates ZTC_WF_RCLONE=off

    # Health check: healthy remote, null-quota shared drive, invalid_grant, worker skip
    cfg, _, rstate, _ = _make_v14_cfg(tmp_path)
    hc_ok = colab_rclone.check_data_drive_health(cfg)
    assert hc_ok["ok"] is True
    assert hc_ok["remote"] == "wfdrive"
    assert hc_ok["rclone_version"] == FAKE_RCLONE_VERSION
    assert hc_ok["quota"]["total_gb"] == 2000.0
    assert hc_ok["quota"]["free_gb"] == 1900.0
    _assert_no_secrets(json.dumps(hc_ok), label="health_check_ok")

    # Null quota (Shared Drive / Team Drive) must NOT be treated as failure!
    st = json.loads(rstate.read_text(encoding="utf-8"))
    st["faults"]["null_quota"] = True
    rstate.write_text(json.dumps(st), encoding="utf-8")
    hc_null = colab_rclone.check_data_drive_health(cfg)
    assert hc_null["ok"] is True
    assert "total_gb" not in (hc_null.get("quota") or {})
    assert "free_gb" not in (hc_null.get("quota") or {})

    # invalid_grant -> actionable reconnect hint, never leaks secret
    st["faults"]["null_quota"] = False
    st["faults"]["invalid_grant"] = True
    rstate.write_text(json.dumps(st), encoding="utf-8")
    hc_bad = colab_rclone.check_data_drive_health(cfg)
    assert hc_bad["ok"] is False
    assert "rclone config reconnect wfdrive:" in (hc_bad.get("error") or "")
    _assert_no_secrets(json.dumps(hc_bad), label="health_check_invalid_grant")

    # Worker skip (Finding #1)
    st["faults"]["invalid_grant"] = False
    rstate.write_text(json.dumps(st), encoding="utf-8")
    hc_worker = colab_rclone.check_data_drive_health(cfg, is_worker=True)
    assert hc_worker["ok"] is None and hc_worker["skipped"] == "worker"

    # JobManager.health_check() includes `data_drive`
    import asyncio
    mgr = JobManager(cfg)
    mgr_hc = asyncio.run(mgr.health_check())
    assert "data_drive" in mgr_hc
    assert mgr_hc["data_drive"]["ok"] is True
    _assert_no_secrets(json.dumps(mgr_hc), label="JobManager.health_check")


# ---------------------------------------------------------------------------- 2. Minimal conf, dual-origin SHA-256, bootstrap idempotency

def test_v14_bootstrap_conf_pinned_rclone_and_idempotency(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg, fstate, rstate, _ = _make_v14_cfg(tmp_path)
    jid = "wf_20261209_150001_aa0001"
    _register_job(cfg, jid)
    sess = colab.create_runtime(cfg, _ctx(cfg, jid, is_worker=False), accelerator="T4")["session"]

    # Minimal conf strips other_personal_remote completely
    rem1, ini1, hash1, secs1 = colab_rclone.extract_minimal_rclone_conf(cfg)
    assert rem1 == "wfdrive"
    assert "[wfdrive]" in ini1
    assert "other_personal_remote" not in ini1
    assert FAKE_OTHER_REFRESH_TOKEN not in ini1
    assert FAKE_REFRESH_TOKEN in secs1

    # Rotating access_token / expiry keeps canonical hash identical
    st = json.loads(rstate.read_text(encoding="utf-8"))
    tok_obj = json.loads(st["config_dump"]["wfdrive"]["token"])
    tok_obj["access_token"] = "ya29" + ".ROTATED_ACCESS_TOKEN_2"
    tok_obj["expiry"] = "2099-02-02T00:00:00Z"
    st["config_dump"]["wfdrive"]["token"] = json.dumps(tok_obj)
    rstate.write_text(json.dumps(st), encoding="utf-8")
    _, _, hash2, _ = colab_rclone.extract_minimal_rclone_conf(cfg)
    assert hash2 == hash1

    # Dual-origin SHA-256 verification: mismatch fails closed; agreement succeeds & caches
    with FakeRcloneDownloadServer(mismatch_secondary_sha=True) as bad_srv:
        with pytest.raises(colab.ColabError, match="SHA-256 mismatch"):
            colab_rclone.resolve_pinned_rclone_sha256(
                cfg, FAKE_RCLONE_VERSION,
                primary_url=bad_srv.primary_sha_url,
                secondary_url=bad_srv.secondary_sha_url,
                allow_loopback=True,
            )

    with pytest.raises(colab.ColabPolicyError, match="Invalid rclone version"):
        colab_rclone.resolve_pinned_rclone_sha256(cfg, "v1.76.0-DEV", allow_loopback=True)

    rt_root = tmp_path / "rt_boot"
    fc = _V14RemappingExecClient(rt_root, rstate)
    policy = colab.policy_from_config(cfg)
    with FakeRcloneDownloadServer() as dl_srv:
        res1 = colab_rclone.ensure_runtime_rclone_and_conf(
            cfg, _ctx(cfg, jid, is_worker=False), policy, fc, fc.http, sess,
            sha256_urls=(dl_srv.primary_sha_url, dl_srv.secondary_sha_url),
            download_url_override=dl_srv.zip_url,
        )
        assert res1["installed_bin"] is True
        assert res1["installed_conf"] is True
        assert res1["version"] == FAKE_RCLONE_VERSION
        assert (rt_root / "content" / ".wf" / "rclone").is_file()
        assert (rt_root / "tmp" / ".wf" / "rclone.conf").is_file()
        # Staging dir (non-hidden wf_rc_stage_*) was zeroed & deleted!
        assert not list((rt_root / "content").glob("*wf_rc_stage_*"))
        # Zero secrets in exec history!
        for h_code in fc.exec_history:
            _assert_no_secrets(h_code, label="exec_history")
        # Default-URL resolution writes and reads the SHA-256 cache file cleanly.
        monkeypatch.setattr(colab_rclone, "RCLONE_DOWNLOAD_BASE", f"{dl_srv.base_url}/primary")
        monkeypatch.setattr(colab_rclone, "RCLONE_GITHUB_RELEASE_BASE", f"{dl_srv.base_url}/secondary")
        sha_cached = colab_rclone.resolve_pinned_rclone_sha256(cfg, FAKE_RCLONE_VERSION, allow_loopback=True)
        assert sha_cached == dl_srv.zip_sha256
        assert cfg.colab_rclone_sha256_cache_file.is_file()

        # Second call: idempotent (both bin and conf skipped even after access_token rotation!)
        res2 = colab_rclone.ensure_runtime_rclone_and_conf(
            cfg, _ctx(cfg, jid, is_worker=False), policy, fc, fc.http, sess,
            sha256_urls=(dl_srv.primary_sha_url, dl_srv.secondary_sha_url),
            download_url_override=dl_srv.zip_url,
        )
        assert res2["installed_bin"] is False
        assert res2["installed_conf"] is False

        # Third call after refresh_token rotation -> conf updated, bin untouched!
        st = json.loads(rstate.read_text(encoding="utf-8"))
        tok_obj = json.loads(st["config_dump"]["wfdrive"]["token"])
        tok_obj["refresh_token"] = "1/" + "/ROTATED_REFRESH_TOKEN_NEW"
        st["config_dump"]["wfdrive"]["token"] = json.dumps(tok_obj)
        rstate.write_text(json.dumps(st), encoding="utf-8")
        res3 = colab_rclone.ensure_runtime_rclone_and_conf(
            cfg, _ctx(cfg, jid, is_worker=False), policy, fc, fc.http, sess,
            sha256_urls=(dl_srv.primary_sha_url, dl_srv.secondary_sha_url),
            download_url_override=dl_srv.zip_url,
        )
        assert res3["installed_bin"] is False
        assert res3["installed_conf"] is True

    # Corrupt zip download fails closed on SHA-256 mismatch
    rt_root_bad = tmp_path / "rt_boot_bad"
    fc_bad = _V14RemappingExecClient(rt_root_bad, rstate)
    with FakeRcloneDownloadServer(corrupt_zip_download=True) as bad_zip_srv:
        with pytest.raises(colab.ColabError, match="rclone_sha256_mismatch"):
            colab_rclone.ensure_runtime_rclone_and_conf(
                cfg, _ctx(cfg, jid, is_worker=False), policy, fc_bad, fc_bad.http, sess,
                sha256_urls=(bad_zip_srv.primary_sha_url, bad_zip_srv.secondary_sha_url),
                download_url_override=bad_zip_srv.zip_url,
            )


# ---------------------------------------------------------------------------- 3. `fetch --drive`

def test_v14_fetch_drive_single_tar_folder_map_md5_and_guards(tmp_path: Path) -> None:
    cfg, fstate, rstate, droot = _make_v14_cfg(tmp_path)
    jid = "wf_20261209_150002_aa0002"
    _register_job(cfg, jid)
    sess = colab.create_runtime(cfg, _ctx(cfg, jid, is_worker=False), accelerator="T4")["session"]

    # Populate fake Drive: single tar, folder with 2 tars + non-tar + subdir containing nested .tar, plus single non-tar file.
    ds_dir = droot / "ztc-datasets" / "uav_demo"
    ds_dir.mkdir(parents=True, exist_ok=True)
    tar_img = _make_tar_bytes({"001.jpg": b"IMG_ONE" * 200, "002.jpg": b"IMG_TWO" * 200})
    tar_lbl = _make_tar_bytes({"001.txt": b"LBL_ONE", "002.txt": b"LBL_TWO"})
    (ds_dir / "images.tar").write_bytes(tar_img)
    (ds_dir / "labels.tar").write_bytes(tar_lbl)
    (ds_dir / "meta.json").write_text('{"n": 2}\n', encoding="utf-8")
    (ds_dir / "sub").mkdir()
    (ds_dir / "sub" / "nested.tar").write_bytes(b"NOT_TOPLEVEL_TAR")
    (droot / "ztc-datasets" / "single.txt").write_bytes(b"HELLO_SINGLE_FILE")

    rt_root = tmp_path / "rt_fetch"
    fc = _V14RemappingExecClient(rt_root, rstate)
    cctx = _ctx(cfg, jid, is_worker=False)

    with FakeRcloneDownloadServer() as dl_srv:
        # (a) Single .tar streaming MD5 + extract
        r1 = colab_rclone.drive_fetch_to_runtime(
            cfg, cctx, session=sess,
            drive_path="ztc-datasets/uav_demo/images.tar", dst="/content/one_tar",
            client_factory=lambda _c, _p: fc,
            _sha256_urls=(dl_srv.primary_sha_url, dl_srv.secondary_sha_url),
            _download_url_override=dl_srv.zip_url,
        )
        assert r1["ok"] is True and r1["kind"] == "tar"
        assert len(r1["tars"]) == 1
        assert r1["tars"][0]["md5_ok"] is True
        assert r1["tars"][0]["bytes"] == len(tar_img)
        assert (rt_root / "content" / "one_tar" / "001.jpg").read_bytes() == b"IMG_ONE" * 200

        # (b) MD5 mismatch on single .tar -> fails & deletes partial extraction!
        st = json.loads(rstate.read_text(encoding="utf-8"))
        st["faults"]["md5_corrupt_paths"] = ["ztc-datasets/uav_demo/images.tar"]
        rstate.write_text(json.dumps(st), encoding="utf-8")
        with pytest.raises(colab.ColabError, match="tar_md5_mismatch"):
            colab_rclone.drive_fetch_to_runtime(
                cfg, cctx, session=sess,
                drive_path="ztc-datasets/uav_demo/images.tar", dst="/content/corrupt_tar",
                client_factory=lambda _c, _p: fc,
                _sha256_urls=(dl_srv.primary_sha_url, dl_srv.secondary_sha_url),
                _download_url_override=dl_srv.zip_url,
            )
        assert not (rt_root / "content" / "corrupt_tar").exists()
        assert not list((rt_root / "content").glob(".wf_extract_*"))
        st["faults"]["md5_corrupt_paths"] = []
        rstate.write_text(json.dumps(st), encoding="utf-8")

        # (c) Folder default (no --map): each tar -> <dst>/<stem>/, non-tars + subdir/nested.tar copied!
        r_dir = colab_rclone.drive_fetch_to_runtime(
            cfg, cctx, session=sess,
            drive_path="ztc-datasets/uav_demo", dst="/content/ds_default",
            client_factory=lambda _c, _p: fc,
            _sha256_urls=(dl_srv.primary_sha_url, dl_srv.secondary_sha_url),
            _download_url_override=dl_srv.zip_url,
        )
        assert r_dir["ok"] is True and r_dir["kind"] == "folder" and len(r_dir["tars"]) == 2
        assert (rt_root / "content" / "ds_default" / "images" / "001.jpg").is_file()
        assert (rt_root / "content" / "ds_default" / "labels" / "001.txt").is_file()
        assert (rt_root / "content" / "ds_default" / "meta.json").is_file()
        assert (rt_root / "content" / "ds_default" / "sub" / "nested.tar").read_bytes() == b"NOT_TOPLEVEL_TAR"
        assert not (rt_root / "content" / "ds_default" / "images.tar").exists()

        # (d) Folder with --map remapping + same-dir merge without collision!
        r_map = colab_rclone.drive_fetch_to_runtime(
            cfg, cctx, session=sess,
            drive_path="ztc-datasets/uav_demo", dst="/content/ds_mapped",
            tar_map=["images.tar=/content/shared_dir", "labels.tar=/content/shared_dir"],
            client_factory=lambda _c, _p: fc,
            _sha256_urls=(dl_srv.primary_sha_url, dl_srv.secondary_sha_url),
            _download_url_override=dl_srv.zip_url,
        )
        assert r_map["ok"] is True
        assert (rt_root / "content" / "shared_dir" / "001.jpg").is_file()
        assert (rt_root / "content" / "shared_dir" / "001.txt").is_file()

        # (e) Intra-fetch collision when two tars mapped to same dir contain same filename!
        col_dir = droot / "ztc-datasets" / "collide"
        col_dir.mkdir(parents=True, exist_ok=True)
        (col_dir / "a.tar").write_bytes(_make_tar_bytes({"dup.txt": b"A"}))
        (col_dir / "b.tar").write_bytes(_make_tar_bytes({"dup.txt": b"B"}))
        with pytest.raises(colab.ColabError, match="tar_file_collision"):
            colab_rclone.drive_fetch_to_runtime(
                cfg, cctx, session=sess,
                drive_path="ztc-datasets/collide", dst="/content/col_out",
                tar_map=["a.tar=/content/col_same", "b.tar=/content/col_same"],
                client_factory=lambda _c, _p: fc,
                _sha256_urls=(dl_srv.primary_sha_url, dl_srv.secondary_sha_url),
                _download_url_override=dl_srv.zip_url,
            )

        # (f) Nested --map targets refused, unused --map refused, duplicate --map refused
        with pytest.raises(colab.ColabPolicyError, match="Nested --map"):
            colab_rclone.drive_fetch_to_runtime(
                cfg, cctx, session=sess,
                drive_path="ztc-datasets/uav_demo", dst="/content/x",
                tar_map=["images.tar=/content/nest", "labels.tar=/content/nest/sub"],
                client_factory=lambda _c, _p: fc,
            )
        with pytest.raises(colab.ColabPolicyError, match="Unused --map"):
            colab_rclone.drive_fetch_to_runtime(
                cfg, cctx, session=sess,
                drive_path="ztc-datasets/uav_demo", dst="/content/x",
                tar_map=["nonexistent.tar=/content/x1"],
                client_factory=lambda _c, _p: fc,
            )
        with pytest.raises(colab.ColabPolicyError, match="Duplicate --map"):
            colab_rclone.parse_tar_map(["a.tar=/content/x", "a.tar=/content/y"])

        # (g) Duplicate Drive filenames -> rclone dedupe hint
        st["faults"]["duplicate_names"] = {"ztc-datasets/uav_demo": ["images.tar"]}
        rstate.write_text(json.dumps(st), encoding="utf-8")
        with pytest.raises(colab.ColabError, match="rclone dedupe"):
            colab_rclone.drive_fetch_to_runtime(
                cfg, cctx, session=sess, drive_path="ztc-datasets/uav_demo", dst="/content/dup",
                client_factory=lambda _c, _p: fc,
            )
        st["faults"]["duplicate_names"] = {}

        # (h) Native Google Doc refused
        st["faults"]["google_doc_paths"] = ["ztc-datasets/uav_demo/meta.json"]
        rstate.write_text(json.dumps(st), encoding="utf-8")
        with pytest.raises(colab.ColabPolicyError, match="Google Docs"):
            colab_rclone.drive_fetch_to_runtime(
                cfg, cctx, session=sess, drive_path="ztc-datasets/uav_demo", dst="/content/gdoc",
                client_factory=lambda _c, _p: fc,
            )
        st["faults"]["google_doc_paths"] = []
        rstate.write_text(json.dumps(st), encoding="utf-8")

        # (i) Pre-flight disk check failure
        fc_low = _V14RemappingExecClient(rt_root, rstate, fake_disk_free_bytes=100)
        with pytest.raises(colab.ColabError, match="insufficient_disk"):
            colab_rclone.drive_fetch_to_runtime(
                cfg, cctx, session=sess,
                drive_path="ztc-datasets/uav_demo/images.tar", dst="/content/low_disk",
                client_factory=lambda _c, _p: fc_low,
                _sha256_urls=(dl_srv.primary_sha_url, dl_srv.secondary_sha_url),
                _download_url_override=dl_srv.zip_url,
            )

        # (j) Single non-tar file fetch
        r_sf = colab_rclone.drive_fetch_to_runtime(
            cfg, cctx, session=sess,
            drive_path="ztc-datasets/single.txt", dst="/content/single_dst",
            client_factory=lambda _c, _p: fc,
            _sha256_urls=(dl_srv.primary_sha_url, dl_srv.secondary_sha_url),
            _download_url_override=dl_srv.zip_url,
        )
        assert r_sf["ok"] is True and r_sf["kind"] == "file"
        assert (rt_root / "content" / "single_dst" / "single.txt").read_bytes() == b"HELLO_SINGLE_FILE"


# ---------------------------------------------------------------------------- 4. `save`

def test_v14_save_to_drive_guards_and_excludes(tmp_path: Path) -> None:
    cfg, fstate, rstate, droot = _make_v14_cfg(
        tmp_path,
        drive_deny_globs=("**/secret_split/**", "drive:ztc-results/*/blocked/**"),
        drive_worker_write="results",
    )
    jid = "wf_20261209_150003_aa0003"
    _register_job(cfg, jid)
    sess = colab.create_runtime(cfg, _ctx(cfg, jid, is_worker=False), accelerator="T4")["session"]

    rt_root = tmp_path / "rt_save"
    fc = _V14RemappingExecClient(rt_root, rstate)
    out_dir = rt_root / "content" / "exp_out"
    (out_dir / ".wf").mkdir(parents=True)
    (out_dir / ".wf" / "rclone").write_text("bin", encoding="utf-8")
    (out_dir / "rclone.conf").write_text("SECRET_CONF", encoding="utf-8")
    (out_dir / "secret_split").mkdir()
    (out_dir / "secret_split" / "test.csv").write_text("DENIED", encoding="utf-8")
    (out_dir / "metrics.json").write_text('{"ap50": 0.91}\n', encoding="utf-8")
    (out_dir / "latest.pt").write_bytes(b"CKPT_BYTES" * 100)

    cctx = _ctx(cfg, jid, is_worker=False)
    wctx = _ctx(cfg, jid, is_worker=True)

    with FakeRcloneDownloadServer() as dl_srv:
        # Coordinator saves to ztc-results/<jid>/run1 -> excludes .wf, rclone.conf, secret_split!
        sr = colab_rclone.drive_save_from_runtime(
            cfg, cctx, session=sess, src="/content/exp_out", drive_path=f"ztc-results/{jid}/run1",
            client_factory=lambda _c, _p: fc,
            _sha256_urls=(dl_srv.primary_sha_url, dl_srv.secondary_sha_url),
            _download_url_override=dl_srv.zip_url,
        )
        assert sr["ok"] is True and sr["files"] == 2 and sr["checksum"] is True
        saved_dir = droot / "ztc-results" / jid / "run1"
        assert (saved_dir / "metrics.json").is_file()
        assert (saved_dir / "latest.pt").is_file()
        assert not (saved_dir / "rclone.conf").exists()
        assert not (saved_dir / ".wf").exists()
        assert not (saved_dir / "secret_split").exists()

        # Refuse ztc-datasets/ by default
        with pytest.raises(colab.ColabPolicyError, match="ztc-datasets"):
            colab_rclone.drive_save_from_runtime(
                cfg, cctx, session=sess, src="/content/exp_out", drive_path="ztc-datasets/new_ds",
                client_factory=lambda _c, _p: fc,
            )
        # Allow ztc-datasets/ for coordinator with allow_datasets=True
        sr_ds = colab_rclone.drive_save_from_runtime(
            cfg, cctx, session=sess, src="/content/exp_out", drive_path="ztc-datasets/new_ds",
            allow_datasets=True,
            client_factory=lambda _c, _p: fc,
            _sha256_urls=(dl_srv.primary_sha_url, dl_srv.secondary_sha_url),
            _download_url_override=dl_srv.zip_url,
        )
        assert sr_ds["ok"] is True and (droot / "ztc-datasets" / "new_ds" / "metrics.json").is_file()

        # Worker restricted strictly to ztc-results/<own_job_id>/ (refuses other job AND ztc-datasets even with allow_datasets=True!)
        sr_w = colab_rclone.drive_save_from_runtime(
            cfg, wctx, session=sess, src="/content/exp_out", drive_path=f"ztc-results/{jid}/worker_ckpt",
            client_factory=lambda _c, _p: fc,
            _sha256_urls=(dl_srv.primary_sha_url, dl_srv.secondary_sha_url),
            _download_url_override=dl_srv.zip_url,
        )
        assert sr_w["ok"] is True
        with pytest.raises(colab.ColabPolicyError, match="workers may only write under"):
            colab_rclone.drive_save_from_runtime(
                cfg, wctx, session=sess, src="/content/exp_out", drive_path="ztc-results/other_job/hijack",
                client_factory=lambda _c, _p: fc,
            )
        with pytest.raises(colab.ColabPolicyError, match="ztc-datasets|workers may only write under"):
            colab_rclone.drive_save_from_runtime(
                cfg, wctx, session=sess, src="/content/exp_out", drive_path="ztc-datasets/hijack",
                allow_datasets=True,
                client_factory=lambda _c, _p: fc,
            )

        # Dangerous --src roots refused
        for bad_src in ("/content", "/tmp", "/content/.wf", "/content/drive/MyDrive", "/etc/passwd"):
            with pytest.raises(colab.ColabPolicyError):
                colab_rclone.drive_save_from_runtime(
                    cfg, cctx, session=sess, src=bad_src, drive_path=f"ztc-results/{jid}/x",
                    client_factory=lambda _c, _p: fc,
                )

        # Deny-glob match on drive_path refused
        with pytest.raises(colab.ColabPolicyError, match="ZTC_WF_DRIVE_DENY_GLOBS"):
            colab_rclone.drive_save_from_runtime(
                cfg, cctx, session=sess, src="/content/exp_out", drive_path=f"ztc-results/{jid}/blocked/x",
                client_factory=lambda _c, _p: fc,
            )

        # Single excluded file -> rejected cleanly!
        (rt_root / "content" / "only_conf").mkdir(parents=True)
        (rt_root / "content" / "only_conf" / "rclone.conf").write_text("X", encoding="utf-8")
        with pytest.raises((colab.ColabPolicyError, colab.ColabError), match="src_excluded_by_policy|no_files_to_save"):
            colab_rclone.drive_save_from_runtime(
                cfg, cctx, session=sess, src="/content/only_conf/rclone.conf", drive_path=f"ztc-results/{jid}/empty",
                client_factory=lambda _c, _p: fc,
                _sha256_urls=(dl_srv.primary_sha_url, dl_srv.secondary_sha_url),
                _download_url_override=dl_srv.zip_url,
            )

    # Read-only job refuses save (even on its own owned runtime!)
    jid_ro = "wf_20261209_150003_ro0003"
    _register_job(cfg, jid_ro, read_only=True)
    ro_ctx = _ctx(cfg, jid_ro, is_worker=False)
    sess_ro = colab.create_runtime(cfg, ro_ctx, accelerator="T4")["session"]
    with pytest.raises(colab.ColabPolicyError, match="read_only"):
        colab_rclone.drive_save_from_runtime(
            cfg, ro_ctx, session=sess_ro,
            src="/content/exp_out", drive_path=f"ztc-results/{jid_ro}/x",
            client_factory=lambda _c, _p: fc,
        )


# ---------------------------------------------------------------------------- 5. `drive-pull`

def test_v14_drive_pull_tar_single_folder_overwrite_and_scope(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg, _, rstate, droot = _make_v14_cfg(tmp_path)
    srv_root = tmp_path / "ssh_server"
    srv_root.mkdir()
    ssh_builder = make_fake_ssh_builder(srv_root)

    # Populate Drive: tar, single file, nested folder
    tar_payload = _make_tar_bytes({"res/preds.txt": b"PRED_DATA" * 100, "res/score.json": b'{"ok":true}'})
    (droot / "ztc-results" / "j1").mkdir(parents=True)
    (droot / "ztc-results" / "j1" / "out.tar").write_bytes(tar_payload)
    (droot / "ztc-results" / "j1" / "summary.txt").write_bytes(b"SUMMARY_LINE\n")
    (droot / "ztc-results" / "j1" / "tree" / "sub").mkdir(parents=True)
    (droot / "ztc-results" / "j1" / "tree" / "a.txt").write_bytes(b"AAA")
    (droot / "ztc-results" / "j1" / "tree" / "sub" / "b.bin").write_bytes(b"\x00\x01\x1a\xff" * 64)

    cctx = _ctx(cfg, None, is_worker=False)

    # (a) Single .tar zero-PC-disk stream -> server extract + dual MD5!
    r_tar = colab_rclone.drive_pull_to_server(
        cfg, cctx, drive_path="ztc-results/j1/out.tar", host="gpu-box", dst="/work/tar_dst",
        ssh_builder=ssh_builder,
    )
    assert r_tar["ok"] is True and r_tar["kind"] == "tar" and r_tar["md5_ok"] is True
    assert (srv_root / "work" / "tar_dst" / "res" / "preds.txt").read_bytes() == b"PRED_DATA" * 100

    # (b) MD5 mismatch on single .tar -> fails & cleans up server stage!
    st = json.loads(rstate.read_text(encoding="utf-8"))
    st["faults"]["md5_corrupt_paths"] = ["ztc-results/j1/out.tar"]
    rstate.write_text(json.dumps(st), encoding="utf-8")
    with pytest.raises(colab.ColabError, match="MD5 mismatch"):
        colab_rclone.drive_pull_to_server(
            cfg, cctx, drive_path="ztc-results/j1/out.tar", host="gpu-box", dst="/work/bad_tar_dst",
            ssh_builder=ssh_builder,
        )
    assert not (srv_root / "work" / "bad_tar_dst" / "res").exists()
    assert not list((srv_root / "work" / "bad_tar_dst").glob(".wf_dpull_stage_*"))
    st["faults"]["md5_corrupt_paths"] = []
    rstate.write_text(json.dumps(st), encoding="utf-8")

    # (c) Single non-tar file + overwrite guard + --overwrite
    r_sf = colab_rclone.drive_pull_to_server(
        cfg, cctx, drive_path="ztc-results/j1/summary.txt", host="gpu-box", dst="/work/single_out",
        ssh_builder=ssh_builder,
    )
    assert r_sf["ok"] is True and r_sf["kind"] == "file" and r_sf["md5_ok"] is True
    assert (srv_root / "work" / "single_out" / "summary.txt").read_bytes() == b"SUMMARY_LINE\n"
    with pytest.raises(colab.ColabPolicyError, match="already exists"):
        colab_rclone.drive_pull_to_server(
            cfg, cctx, drive_path="ztc-results/j1/summary.txt", host="gpu-box", dst="/work/single_out",
            overwrite=False, ssh_builder=ssh_builder,
        )
    (droot / "ztc-results" / "j1" / "summary.txt").write_bytes(b"UPDATED_SUMMARY\n")
    r_ow = colab_rclone.drive_pull_to_server(
        cfg, cctx, drive_path="ztc-results/j1/summary.txt", host="gpu-box", dst="/work/single_out",
        overwrite=True, ssh_builder=ssh_builder,
    )
    assert r_ow["ok"] is True
    assert (srv_root / "work" / "single_out" / "summary.txt").read_bytes() == b"UPDATED_SUMMARY\n"

    # (d) Multi-file nested folder framed stream
    r_fld = colab_rclone.drive_pull_to_server(
        cfg, cctx, drive_path="ztc-results/j1/tree", host="gpu-box", dst="/work/tree_out",
        ssh_builder=ssh_builder,
    )
    assert r_fld["ok"] is True and r_fld["kind"] == "folder" and r_fld["files"] == 2
    assert (srv_root / "work" / "tree_out" / "a.txt").read_bytes() == b"AAA"
    assert (srv_root / "work" / "tree_out" / "sub" / "b.bin").read_bytes() == b"\x00\x01\x1a\xff" * 64

    # (e) Server disk pre-flight exhaustion
    monkeypatch.setenv("WF_FAKE_DISK_FREE_BYTES", "50")
    with pytest.raises(colab.ColabError, match="insufficient_disk"):
        colab_rclone.drive_pull_to_server(
            cfg, cctx, drive_path="ztc-results/j1/out.tar", host="gpu-box", dst="/work/low_srv",
            ssh_builder=ssh_builder,
        )
    monkeypatch.delenv("WF_FAKE_DISK_FREE_BYTES", raising=False)

    # (f) Coordinator refuses system root (/etc) and $HOME (/home/tester)
    with pytest.raises(colab.ColabPolicyError, match="system path"):
        colab_rclone.drive_pull_to_server(
            cfg, cctx, drive_path="ztc-results/j1/summary.txt", host="gpu-box", dst="/etc/my_out",
            ssh_builder=ssh_builder,
        )
    with pytest.raises(colab.ColabPolicyError, match=r"\$HOME"):
        colab_rclone.drive_pull_to_server(
            cfg, cctx, drive_path="ztc-results/j1/summary.txt", host="gpu-box", dst="/home/tester",
            ssh_builder=ssh_builder,
        )

    # (g) Worker write_scope enforcement (exact dir, outside scope, glob member refusal, symlink escape)
    jid_w = "wf_20261209_150004_aa0004"
    _register_job(cfg, jid_w, write_scope=["gpu-box:/work/allowed/**"])
    wctx = _ctx(cfg, jid_w, is_worker=True)
    r_w_ok = colab_rclone.drive_pull_to_server(
        cfg, wctx, drive_path="ztc-results/j1/summary.txt", host="gpu-box", dst="/work/allowed/run1",
        ssh_builder=ssh_builder,
    )
    assert r_w_ok["ok"] is True
    with pytest.raises(colab.ColabPolicyError, match="write_scope"):
        colab_rclone.drive_pull_to_server(
            cfg, wctx, drive_path="ztc-results/j1/summary.txt", host="gpu-box", dst="/work/forbidden",
            ssh_builder=ssh_builder,
        )

    # Symlink escape inside write_scope pointing outside!
    (srv_root / ".wf_symlink_map.json").write_text(
        json.dumps({"/work/allowed/escape_link": "/work/outside_secret"}), encoding="utf-8"
    )
    with pytest.raises(colab.ColabPolicyError, match="escapes job write_scope"):
        colab_rclone.drive_pull_to_server(
            cfg, wctx, drive_path="ztc-results/j1/summary.txt", host="gpu-box", dst="/work/allowed/escape_link",
            ssh_builder=ssh_builder,
        )

    # Glob write_scope refuses tar containing non-matching member!
    jid_g = "wf_20261209_150004_bb0004"
    _register_job(cfg, jid_g, write_scope=["gpu-box:/work/glob_only/res/*.txt"])
    with pytest.raises(colab.ColabPolicyError, match="write_scope"):
        colab_rclone.drive_pull_to_server(
            cfg, _ctx(cfg, jid_g, is_worker=True),
            drive_path="ztc-results/j1/out.tar", host="gpu-box", dst="/work/glob_only",
            ssh_builder=ssh_builder,
        )


# ---------------------------------------------------------------------------- 6a. MSYS path restoration

def test_v14_fix6a_msys_path_restoration(capsys: pytest.CaptureFixture[str]) -> None:
    git_roots = ("C:/Program Files/Git", "D:/Apps/msys64")
    tmp_roots = ("C:/Users/alice/AppData/Local/Temp",)

    p1, note1 = colab.restore_msys_posix_path(
        "C:/Program Files/Git/content/uav_data", git_roots=git_roots, tmp_roots=tmp_roots
    )
    assert p1 == "/content/uav_data" and note1 is not None and "MSYS_NO_PATHCONV=1" in note1

    p2, note2 = colab.restore_msys_posix_path(
        "C:\\Users\\alice\\AppData\\Local\\Temp\\wf_stage\\out", git_roots=git_roots, tmp_roots=tmp_roots
    )
    assert p2 == "/tmp/wf_stage/out" and note2 is not None

    # Non-Git Windows path must NOT be mangled/restored
    p3, note3 = colab.restore_msys_posix_path(
        "D:/random/windows/folder", git_roots=git_roots, tmp_roots=tmp_roots
    )
    assert p3 == "D:/random/windows/folder" and note3 is None

    # Normal POSIX path untouched
    p4, note4 = colab.restore_msys_posix_path("/content/ok", git_roots=git_roots, tmp_roots=tmp_roots)
    assert p4 == "/content/ok" and note4 is None

    # CLI helper prints stderr note & restores --map values too!
    old_git = colab.detect_git_for_windows_roots
    try:
        colab.detect_git_for_windows_roots = lambda: git_roots  # type: ignore[assignment]
        restored_dst = cli._restore_cli_remote_path("C:/Program Files/Git/content/ds")
        assert restored_dst == "/content/ds"
        restored_maps = cli._restore_cli_tar_map(["a.tar=C:/Program Files/Git/content/a"])
        assert restored_maps == ["a.tar=/content/a"]
    finally:
        colab.detect_git_for_windows_roots = old_git  # type: ignore[assignment]
    err_out = capsys.readouterr().err
    assert "MSYS_NO_PATHCONV=1" in err_out


# ---------------------------------------------------------------------------- 6b. Server tar deref, dangling, cycle, hardlink, --no-dereference, push_max_gb

def test_v14_fix6b_symlink_deref_dangling_cycle_hardlink_and_noderef(tmp_path: Path) -> None:
    srv_root = tmp_path / "ssh_server"
    srv_root.mkdir()
    ssh_builder = make_fake_ssh_builder(srv_root)

    # Build a dataset with valid file & dir symlinks
    ext_dir = srv_root / "ext_store"
    ext_dir.mkdir()
    (ext_dir / "real_img.bin").write_bytes(b"REAL_IMG" * 128)
    (ext_dir / "sub_ext").mkdir()
    (ext_dir / "sub_ext" / "nested.txt").write_text("NESTED_OK", encoding="utf-8")

    ds_ok = srv_root / "ds_links"
    ds_ok.mkdir()
    (ds_ok / "local.txt").write_text("LOCAL", encoding="utf-8")
    try:
        os.symlink(ext_dir / "real_img.bin", ds_ok / "img_link.bin")
        os.symlink(ext_dir / "sub_ext", ds_ok / "dir_link", target_is_directory=True)
    except OSError:
        pytest.skip("os.symlink requires privilege on Windows")

    with FakeDriveServer() as drv:
        cfg, _, _, _ = _make_v14_cfg(tmp_path, drive_srv=drv)
        cctx = _ctx(cfg, None, is_worker=False)

        # (1) Default dereference=True succeeds and includes dereferenced files!
        r_deref = colab_drive.cache_put(
            cfg, cctx, host="gpu-box", src="/ds_links", chunk_bytes=256 * 1024,
            token_provider=drv.mint_token, ssh_builder=ssh_builder,
        )
        assert r_deref["ok"] is True and r_deref["src_files"] == 3 and r_deref["dereference"] is True

        # (2) Dangling symlinks: lists up to 10 paths (+ overflow count for 12 broken links!)
        ds_dang = srv_root / "ds_dang"
        ds_dang.mkdir()
        for k in range(12):
            os.symlink(ds_dang / f"missing_{k:02d}.txt", ds_dang / f"broken_{k:02d}.txt")
        with pytest.raises(colab.ColabPolicyError) as exc_d:
            colab_drive.cache_put(
                cfg, cctx, host="gpu-box", src="/ds_dang", chunk_bytes=256 * 1024,
                token_provider=drv.mint_token, ssh_builder=ssh_builder,
            )
        msg_d = str(exc_d.value)
        assert "dangling symlink" in msg_d
        assert "broken_00.txt" in msg_d and "broken_09.txt" in msg_d and "+2 more" in msg_d

        # (3) Directory symlink cycle refused
        ds_cyc = srv_root / "ds_cyc"
        (ds_cyc / "sub").mkdir(parents=True)
        os.symlink(ds_cyc, ds_cyc / "sub" / "loop", target_is_directory=True)
        with pytest.raises(colab.ColabPolicyError, match="symlink cycle"):
            colab_drive.cache_put(
                cfg, cctx, host="gpu-box", src="/ds_cyc", chunk_bytes=256 * 1024,
                token_provider=drv.mint_token, ssh_builder=ssh_builder,
            )

        # (4) Symlink to credential path refused!
        cred_dir = srv_root / "home" / "tester" / ".ssh"
        cred_dir.mkdir(parents=True, exist_ok=True)
        cred_key = cred_dir / "id_rsa"
        cred_key.write_text("FAKE-PRIVATE-KEY", encoding="utf-8")
        ds_cred_sym = srv_root / "ds_cred_sym"
        ds_cred_sym.mkdir()
        os.symlink(cred_key, ds_cred_sym / "innocent.txt")
        with pytest.raises(colab.ColabPolicyError, match="denied path"):
            colab_drive.cache_put(
                cfg, cctx, host="gpu-box", src="/ds_cred_sym", chunk_bytes=256 * 1024,
                token_provider=drv.mint_token, ssh_builder=ssh_builder,
            )

        # (5) Hardlink to credential file refused!
        ds_cred_hl = srv_root / "ds_cred_hl"
        ds_cred_hl.mkdir()
        os.link(cred_key, ds_cred_hl / "hardlinked_key.txt")
        with pytest.raises(colab.ColabPolicyError, match="hardlink"):
            colab_drive.cache_put(
                cfg, cctx, host="gpu-box", src="/ds_cred_hl", chunk_bytes=256 * 1024,
                token_provider=drv.mint_token, ssh_builder=ssh_builder,
            )

        # (6) --no-dereference preserves safe relative intra-tree symlink with distinct key, refuses external link!
        ds_rel = srv_root / "ds_rel"
        ds_rel.mkdir()
        (ds_rel / "target.txt").write_text("HELLO_REL", encoding="utf-8")
        os.symlink("target.txt", ds_rel / "rel_link.txt")
        r_d1 = colab_drive.cache_put(
            cfg, cctx, host="gpu-box", src="/ds_rel", dereference=True, chunk_bytes=256 * 1024,
            token_provider=drv.mint_token, ssh_builder=ssh_builder,
        )
        r_d0 = colab_drive.cache_put(
            cfg, cctx, host="gpu-box", src="/ds_rel", dereference=False, chunk_bytes=256 * 1024,
            token_provider=drv.mint_token, ssh_builder=ssh_builder,
        )
        assert r_d0["ok"] is True and r_d0["dereference"] is False
        assert r_d0["key"] != r_d1["key"]  # M\tnoderef\n separates cache namespaces!
        # External symlink refused with --no-dereference!
        with pytest.raises(colab.ColabPolicyError, match="--no-dereference"):
            colab_drive.cache_put(
                cfg, cctx, host="gpu-box", src="/ds_links", dereference=False, chunk_bytes=256 * 1024,
                token_provider=drv.mint_token, ssh_builder=ssh_builder,
            )

        # (7) ZTC_WF_PUSH_MAX_GB cap refuses oversized source!
        ds_big = srv_root / "ds_over_cap"
        ds_big.mkdir()
        (ds_big / "big.bin").write_bytes(b"X" * 200_000)
        cfg_tiny, _, _, _ = _make_v14_cfg(tmp_path, drive_srv=drv, push_max_gb=0.0001)
        with pytest.raises(colab.ColabPolicyError, match="ZTC_WF_PUSH_MAX_GB"):
            colab_drive.cache_put(
                cfg_tiny, _ctx(cfg_tiny, None, is_worker=False),
                host="gpu-box", src="/ds_over_cap", chunk_bytes=256 * 1024,
                token_provider=drv.mint_token, ssh_builder=ssh_builder,
            )


# ---------------------------------------------------------------------------- 6c. Help text clarity

def test_v14_fix6c_help_text_distinguishes_login_cache_vs_data_drive(capsys: pytest.CaptureFixture[str]) -> None:
    def _help_for(*args: str) -> str:
        with pytest.raises(SystemExit) as se:
            cli.main(list(args) + ["--help"])
        assert se.value.code == 0
        out = capsys.readouterr()
        return out.out + "\n" + out.err

    colab_help = _help_for("colab")
    cache_help = _help_for("colab", "cache")
    cache_put_help = _help_for("colab", "cache", "put")
    push_help = _help_for("colab", "push")
    fetch_help = _help_for("colab", "fetch")
    save_help = _help_for("colab", "save")
    dpull_help = _help_for("colab", "drive-pull")

    assert "Colab login account" in cache_help and "ztc-wf-cache" in cache_help
    assert "Colab login account" in colab_help and "ztc-wf-cache" in colab_help
    assert "Colab login account" in push_help and "ztc-wf-cache" in push_help
    assert "--no-dereference" in push_help and "--no-dereference" in cache_put_help
    assert "--drive" in fetch_help and "--map" in fetch_help
    assert "ztc-datasets" in save_help and "--allow-datasets" in save_help
    assert "--overwrite" in dpull_help


# ---------------------------------------------------------------------------- 6d. CU forfeiture vs consumption & registry preservation

def test_v14_fix6d_cu_forfeiture_vs_consumption_and_registry_preservation(tmp_path: Path) -> None:
    # (1) 2037 CU monthly expiry while idle -> 0.0 CU spend, logged as forfeiture + warning!
    reg = colab._empty_registry()
    t0 = 1_765_000_000.0
    reg["notes"] = "operator memo preserved"
    colab._record_balance_unlocked(reg, 2500.0, t0, burn_rate_cu_h=0.0)
    colab._record_balance_unlocked(reg, 463.0, t0 + 120.0, burn_rate_cu_h=0.0)
    spent_idle = colab.effective_daily_spent_unlocked(reg, t0 + 120.0, current_balance=463.0)
    assert spent_idle == 0.0
    assert len(reg["balance_events"]) == 1
    assert reg["balance_events"][0]["kind"] == "forfeiture"
    assert abs(reg["balance_events"][0]["forfeited_cu"] - 2037.0) < 0.01
    warns = colab.today_balance_warnings_unlocked(reg, t0 + 120.0)
    assert any("2037.00 CU" in w and "forfeiture" in w for w in warns)

    # (2) Active T4 (1.96 CU/hr) for 1 hr + simultaneous 2000 CU expiry -> books ONLY T4 burn (~1.96 CU), NOT 2000 CU!
    reg2 = colab._empty_registry()
    colab._record_balance_unlocked(reg2, 2500.0, t0, burn_rate_cu_h=1.96)
    colab._record_balance_unlocked(reg2, 498.04, t0 + 3600.0, burn_rate_cu_h=1.96)
    spent_active = colab.effective_daily_spent_unlocked(reg2, t0 + 3600.0, current_balance=498.04)
    assert 1.9 <= spent_active <= 2.5
    assert any(ev["kind"] == "forfeiture" and ev["forfeited_cu"] > 1995.0 for ev in reg2["balance_events"])

    # (3) Batched delayed deduction across multiple ticks while active
    reg3 = colab._empty_registry()
    colab._record_balance_unlocked(reg3, 100.0, t0, burn_rate_cu_h=4.0)
    colab._record_balance_unlocked(reg3, 100.0, t0 + 900.0, burn_rate_cu_h=4.0)   # 1.0 CU accrued, 0 deducted yet
    colab._record_balance_unlocked(reg3, 98.0, t0 + 1800.0, burn_rate_cu_h=4.0)   # 2.0 CU accrued, 2.0 deducted!
    spent_batch = colab.effective_daily_spent_unlocked(reg3, t0 + 1800.0, current_balance=98.0)
    assert abs(spent_batch - 2.0) < 0.01
    assert reg3["balance_events"] == []

    # (4) Top-up (+500 CU) -> zero negative spend, logged as top_up
    colab._record_balance_unlocked(reg3, 598.0, t0 + 1920.0, burn_rate_cu_h=0.0)
    assert colab.effective_daily_spent_unlocked(reg3, t0 + 1920.0, current_balance=598.0) >= 2.0
    assert any(ev["kind"] == "top_up" and abs(ev["delta_cu"] - 500.0) < 0.01 for ev in reg3["balance_events"])

    # (5) Multi-day UTC split
    reg4 = colab._empty_registry()
    midnight = (int(t0) // 86400 + 1) * 86400.0
    colab._record_balance_unlocked(reg4, 100.0, midnight - 1800.0, burn_rate_cu_h=2.0)
    colab._record_balance_unlocked(reg4, 98.0, midnight + 1800.0, burn_rate_cu_h=2.0)
    d0 = colab.utc_day_key(midnight - 1800.0)
    d1 = colab.utc_day_key(midnight + 1800.0)
    assert d0 != d1
    assert abs(reg4["daily_balance_spent"][d0] - 1.0) < 0.05
    assert abs(reg4["daily_balance_spent"][d1] - 1.0) < 0.05

    # (6) Clock backward skew -> no crash, no negative spend
    colab._record_balance_unlocked(reg4, 97.5, midnight + 1700.0, burn_rate_cu_h=2.0)
    assert reg4["daily_balance_spent"][d1] >= 1.0

    # (7) Unknown top-level keys (`notes`) preserved across save & load in runtimes.json!
    cfg, _, _, _ = _make_v14_cfg(tmp_path)
    colab._save_registry_unlocked(cfg.colab_runtimes_file, reg)
    reloaded = colab._load_registry_unlocked(cfg.colab_runtimes_file)
    assert reloaded.get("notes") == "operator memo preserved"
    assert len(reloaded.get("balance_events") or []) == 1


# ---------------------------------------------------------------------------- 6e. Deny globs & runtime shape recording

def test_v14_fix6e_drive_deny_globs_and_runtime_shape_recording(tmp_path: Path) -> None:
    # Deny glob matching rules
    globs = ("server:**/test_set/**", "drive:ztc-datasets/private/**", "*.secret", "forbidden_dir")
    with pytest.raises(colab.ColabPolicyError, match="ZTC_WF_DRIVE_DENY_GLOBS"):
        colab.check_drive_deny_globs("/data/uav/test_set/img.jpg", globs, target_kind="server")
    # server: prefix does not trigger on drive: target
    colab.check_drive_deny_globs("ztc-results/j1/test_set/ok.txt", ("server:**/test_set/**",), target_kind="drive")
    # drive: prefix triggers on drive target
    with pytest.raises(colab.ColabPolicyError, match="ZTC_WF_DRIVE_DENY_GLOBS"):
        colab.check_drive_deny_globs("ztc-datasets/private/x.tar", globs, target_kind="drive")
    # Unprefixed segment & filename globs trigger on both
    with pytest.raises(colab.ColabPolicyError, match="ZTC_WF_DRIVE_DENY_GLOBS"):
        colab.check_drive_deny_globs("/work/my.secret", globs, target_kind="server")
    with pytest.raises(colab.ColabPolicyError, match="ZTC_WF_DRIVE_DENY_GLOBS"):
        colab.check_drive_deny_globs("/work/forbidden_dir/file.txt", globs, target_kind="server")

    # Accelerator + shape recorded in runtimes.json, colab_runtimes.json, new/list/status, and full_result.json!
    cfg, fstate, _, _ = _make_v14_cfg(tmp_path)
    jid = "wf_20261209_150005_aa0005"
    jf, spec = _register_job(cfg, jid)
    wctx = _ctx(cfg, jid, is_worker=True)

    r_std = colab.create_runtime(cfg, wctx, accelerator="T4", high_mem=False)
    r_hm = colab.create_runtime(cfg, wctx, accelerator="L4", high_mem=True)
    assert r_std["accelerator"] == "T4" and r_std["shape"] == "Standard"
    assert r_hm["accelerator"] == "L4" and r_hm["shape"] == "High-RAM"

    # runtimes.json & job colab_runtimes.json
    reg = read_json(cfg.colab_runtimes_file)
    assert reg["runtimes"][r_std["session"]]["shape"] == "Standard"
    assert reg["runtimes"][r_hm["session"]]["shape"] == "High-RAM"
    j_rec = read_json(jf.dir / "colab_runtimes.json")
    by_s = {x["name"]: x for x in j_rec["runtimes"]}
    assert by_s[r_std["session"]]["accelerator"] == "T4" and by_s[r_std["session"]]["shape"] == "Standard"
    assert by_s[r_hm["session"]]["accelerator"] == "L4" and by_s[r_hm["session"]]["shape"] == "High-RAM"

    # colab list & status
    lv = colab.list_runtimes_view(cfg, wctx, include_live=False)
    lv_by = {x["name"]: x for x in lv["tracked"]}
    assert lv_by[r_std["session"]]["shape"] == "Standard"
    assert lv_by[r_hm["session"]]["shape"] == "High-RAM"
    _, st_snap = colab.poll_colab_status_if_stale(cfg, force=True)
    assert st_snap is not None
    assert any(r["shape"] == "High-RAM" for r in st_snap["active"])
    tbl = colab.format_colab_status_table(st_snap)
    assert "High-RAM" in tbl

    # full_result.json includes colab_runtimes!
    runner.write_full_result(
        jf,
        spec,
        {"job_id": jid, "status": "SUCCESS", "started_at": time.time() - 5.0, "finished_at": time.time()},
        None,
        {"outcome": "success", "summary": "ok"},
        "",
        {"ok": True, "flags": []},
    )
    full = read_json(jf.full_result)
    assert isinstance(full.get("colab_runtimes"), list) and len(full["colab_runtimes"]) == 2
    fr_by = {x["session"]: x for x in full["colab_runtimes"]}
    assert fr_by[r_hm["session"]]["accelerator"] == "L4" and fr_by[r_hm["session"]]["shape"] == "High-RAM"


# ---------------------------------------------------------------------------- 7. Relay v1.4 end-to-end & legacy fail-closed

def test_v14_relay_drive_ops_and_legacy_fail_closed(tmp_path: Path) -> None:
    cfg, fstate, rstate, droot = _make_v14_cfg(tmp_path, drive_worker_write="results")
    srv_root = tmp_path / "ssh_server"
    srv_root.mkdir()
    ssh_builder = make_fake_ssh_builder(srv_root)

    # Seed dataset on Drive
    ds_dir = droot / "ztc-datasets" / "relay_ds"
    ds_dir.mkdir(parents=True)
    (ds_dir / "data.tar").write_bytes(_make_tar_bytes({"sample.txt": b"RELAY_SAMPLE"}))

    jid = "wf_20261209_150006_aa0006"
    jf, spec = _register_job(cfg, jid, write_scope=["gpu-box:/work/relay_out/**"])
    wctx = _ctx(cfg, jid, is_worker=True)
    sess = colab.create_runtime(cfg, wctx, accelerator="T4")["session"]

    # (a) Legacy v1.2 heartbeat (no `capabilities`) -> worker MUST fail closed (Finding #1 + #30)!
    jf.colab_relay_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(jf.colab_relay_heartbeat, {
        "version": 1, "epoch": "legacy", "pid": os.getpid(), "seq": 1, "ts": time.time(),
    })
    assert colab_relay.relay_has_capability(jf.dir, "drive_fetch") is False
    with pytest.raises(colab.ColabPolicyError, match="v1.4\\+ runner relay"):
        colab_rclone.drive_fetch_to_runtime(cfg, wctx, session=sess, drive_path="ztc-datasets/relay_ds/data.tar", dst="/content/d")
    with pytest.raises(colab.ColabPolicyError, match="v1.4\\+ runner relay"):
        colab_rclone.drive_save_from_runtime(cfg, wctx, session=sess, src="/content/d", drive_path=f"ztc-results/{jid}/out")
    with pytest.raises(colab.ColabPolicyError, match="v1.4\\+ runner relay"):
        colab_rclone.drive_pull_to_server(cfg, wctx, drive_path="ztc-datasets/relay_ds/data.tar", host="gpu-box", dst="/work/relay_out")

    # (b) Start real v1.4 ColabExecRelay and run fetch -> save -> drive-pull from worker!
    rt_root = tmp_path / "rt_relay"
    fc = _V14RemappingExecClient(rt_root, rstate)
    # Pre-seed runtime bin & conf so bootstrap inside relay uses loopback/skip cleanly, OR test full relay!
    with FakeRcloneDownloadServer() as dl_srv:
        # Install once via direct bootstrap so relay exercises the real fetch/save path with our loopback server
        colab_rclone.ensure_runtime_rclone_and_conf(
            cfg, _ctx(cfg, jid, is_worker=False), colab.policy_from_config(cfg), fc, fc.http, sess,
            sha256_urls=(dl_srv.primary_sha_url, dl_srv.secondary_sha_url),
            download_url_override=dl_srv.zip_url,
        )
        # Worker cfg has NO rclone configured (simulates worker inside agy with stripped env!)
        cfg_worker = WorkfusionConfig(
            **{
                **cfg.__dict__,
                "rclone_cli": None,
                "rclone_command_prefix": None,
            }
        )
        relay = colab_relay.ColabExecRelay(
            cfg, jid, jf.dir, spec,
            heartbeat_interval_s=0.25, scan_interval_s=0.03,
            client_factory=lambda _c, _p: fc,
            ssh_builder=ssh_builder,
        )
        relay.start()
        try:
            hb = read_json(jf.colab_relay_heartbeat)
            assert "drive_fetch" in (hb.get("capabilities") or [])
            assert "drive_save" in (hb.get("capabilities") or [])
            assert "drive_pull" in (hb.get("capabilities") or [])

            # Worker fetch via relay!
            fr = colab_rclone.drive_fetch_to_runtime(
                cfg_worker, wctx, session=sess,
                drive_path="ztc-datasets/relay_ds/data.tar", dst="/content/fetched",
            )
            assert fr["ok"] is True
            assert (rt_root / "content" / "fetched" / "sample.txt").read_bytes() == b"RELAY_SAMPLE"

            # Worker save via relay to own namespace!
            (rt_root / "content" / "my_res").mkdir(parents=True)
            (rt_root / "content" / "my_res" / "ckpt.pt").write_bytes(b"RELAY_CKPT")
            sr = colab_rclone.drive_save_from_runtime(
                cfg_worker, wctx, session=sess,
                src="/content/my_res", drive_path=f"ztc-results/{jid}/ckpt",
            )
            assert sr["ok"] is True
            assert (droot / "ztc-results" / jid / "ckpt" / "ckpt.pt").read_bytes() == b"RELAY_CKPT"

            # Worker save outside own namespace or with --allow-datasets refused by relay!
            with pytest.raises(colab.ColabPolicyError, match="allow-datasets"):
                colab_rclone.drive_save_from_runtime(
                    cfg_worker, wctx, session=sess,
                    src="/content/my_res", drive_path="ztc-datasets/evil", allow_datasets=True,
                )
            with pytest.raises(colab.ColabPolicyError, match="workers may only write under"):
                colab_rclone.drive_save_from_runtime(
                    cfg_worker, wctx, session=sess,
                    src="/content/my_res", drive_path="ztc-results/other_job/evil",
                )

            # Worker drive-pull via relay inside write_scope!
            pr = colab_rclone.drive_pull_to_server(
                cfg_worker, wctx,
                drive_path=f"ztc-results/{jid}/ckpt", host="gpu-box", dst="/work/relay_out/ckpt",
            )
            assert pr["ok"] is True
            assert (srv_root / "work" / "relay_out" / "ckpt" / "ckpt.pt").read_bytes() == b"RELAY_CKPT"

            # Zero secrets in ANY relay response or audit log!
            for resp_f in jf.colab_relay_dir.glob("resp-*.json"):
                _assert_no_secrets(resp_f.read_text(encoding="utf-8"), label=resp_f.name)
            audit_f = cfg.colab_relay_audit_dir / jid / "audit.jsonl"
            if audit_f.is_file():
                _assert_no_secrets(audit_f.read_text(encoding="utf-8"), label="relay_audit.jsonl")
        finally:
            relay.stop(timeout=5.0)


# ---------------------------------------------------------------------------- 8. Worker Brief

def test_v14_colab_worker_brief_sections(tmp_path: Path) -> None:
    brief_on = agy_runner.build_prompt_document(
        job_id="wf_20261209_150007_aa0007",
        task_title="Colab Training",
        task_spec="Train model.",
        model="gemini-4-neon-xhigh",
        job_dir=tmp_path / "job_on",
        ssh_hosts=("gpu-box",),
        read_only=False,
        fuse_review="off",
        fuse_review_focus=None,
        fuse_mcp_name="ztc-fuse",
        max_fuse_review_calls=2,
        colab=True,
        colab_budget_cu=10.0,
        colab_daily_cu=100.0,
        colab_max_runtimes=2,
        colab_allowed=("T4", "L4"),
        colab_idle_min=20.0,
        data_drive_remote="wfdrive",
    )
    assert "fetch -s <S> --drive" in brief_on
    assert "ztc-results/wf_20261209_150007_aa0007/" in brief_on
    assert "Checkpoint / resume" in brief_on
    assert "Experiment comparison rule" in brief_on
    assert "same Colab accelerator type and shape" in brief_on
    assert "re-run that row from scratch" in brief_on
    assert "MSYS_NO_PATHCONV=1" in brief_on
    assert "Colab login account" in brief_on

    brief_off = agy_runner.build_prompt_document(
        job_id="wf_20261209_150007_bb0007",
        task_title="Local Task",
        task_spec="Inspect files.",
        model="gemini-4-neon-xhigh",
        job_dir=tmp_path / "job_off",
        ssh_hosts=(),
        read_only=True,
        fuse_review="off",
        fuse_review_focus=None,
        fuse_mcp_name="ztc-fuse",
        max_fuse_review_calls=2,
        colab=False,
    )
    assert "fetch -s <S> --drive" not in brief_off
    assert "Experiment comparison rule" not in brief_off


# ---------------------------------------------------------------------------- 9. Opus 5.5 Code Review Regressions

def test_v14_opus_code_review_regressions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression suite covering Opus 5.5 code review findings #2-#23."""
    # Finding #2 + loopback CONNECT proxy fix:
    # - CA override env vars & ambient RCLONE_* are always dropped by `_build_rclone_env`.
    # - Loopback proxy WITHOUT CA override (user's normal local proxy) is ALLOWED and proxy env passes through.
    # - Loopback proxy + CA override (agy MITM signature) is REFUSED.
    # - Active worker shell is ALWAYS REFUSED (even without proxy or CA override).
    for k in list(os.environ.keys()):
        if k.upper() in ("SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE",
                         "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY", "ZTC_WF_JOB_DIR"):
            monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:7890")
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:7890")
    monkeypatch.setenv("NO_PROXY", "localhost,127.0.0.1,::1")
    monkeypatch.setenv("RCLONE_DRIVE_TOKEN", "should_be_stripped")
    cfg, fstate, rstate, droot = _make_v14_cfg(tmp_path)
    cfg_real = WorkfusionConfig(**{**cfg.__dict__, "rclone_cli": "rclone", "rclone_command_prefix": None})

    # (a) Plain loopback CONNECT proxy without CA override -> allowed and proxy env passed to rclone!
    colab_rclone._assert_rclone_safe_env(cfg_real)
    captured_env: dict[str, str] = {}
    orig_run_sub = colab._run_subprocess

    def _capture_sub(argv: list[str], *, env: Optional[dict[str, str]] = None, **kw: Any) -> tuple[int, bytes, bytes, bool, bool]:
        captured_env.clear()
        if env:
            captured_env.update(env)
        return 0, b"rclone v1.73.5\n", b"", False, False

    monkeypatch.setattr(colab, "_run_subprocess", _capture_sub)
    try:
        rc_code, rc_out, _ = colab_rclone._run_rclone(["version"], config=cfg_real)
    finally:
        monkeypatch.setattr(colab, "_run_subprocess", orig_run_sub)
    assert rc_code == 0 and "1.73.5" in rc_out
    assert captured_env.get("HTTP_PROXY") == "http://127.0.0.1:7890"
    assert captured_env.get("HTTPS_PROXY") == "http://127.0.0.1:7890"
    assert captured_env.get("NO_PROXY") == "localhost,127.0.0.1,::1"
    assert "RCLONE_DRIVE_TOKEN" not in captured_env

    # (b) Loopback proxy + CA override (SSL_CERT_FILE / CURL_CA_BUNDLE / etc.) -> refused, and CA vars dropped from env!
    monkeypatch.setenv("SSL_CERT_FILE", "/tmp/fake-mitm.pem")
    monkeypatch.setenv("SSL_CERT_DIR", "/tmp/fake-certs")
    monkeypatch.setenv("REQUESTS_CA_BUNDLE", "/tmp/fake-req.pem")
    monkeypatch.setenv("CURL_CA_BUNDLE", "/tmp/fake-curl.pem")
    rc_env = colab_rclone._build_rclone_env(cfg)
    for k in ("SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE", "RCLONE_DRIVE_TOKEN"):
        assert k not in rc_env
    assert rc_env.get("HTTPS_PROXY") == "http://127.0.0.1:7890"
    assert rc_env.get("NO_PROXY") == "localhost,127.0.0.1,::1"
    with pytest.raises(colab.ColabPolicyError, match="loopback proxy.*CA override"):
        colab_rclone._assert_rclone_safe_env(cfg_real)
    for k in ("SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("REQUESTS_CA_BUNDLE", "/tmp/fake-req.pem")
    with pytest.raises(colab.ColabPolicyError, match="loopback proxy"):
        colab_rclone._assert_rclone_safe_env(cfg_real)
    monkeypatch.delenv("REQUESTS_CA_BUNDLE", raising=False)
    monkeypatch.delenv("HTTP_PROXY", raising=False)
    monkeypatch.delenv("HTTPS_PROXY", raising=False)
    monkeypatch.delenv("NO_PROXY", raising=False)

    # (c) Active worker shell -> always refused even with NO proxy and NO CA override!
    from ztc_workfusion.fsutil import FileLock as _FL
    wk_jid = "wf_20261209_161500_wkgd1"
    wk_jf, _ = _register_job(cfg, wk_jid)
    wk_lock = _FL(wk_jf.runner_lock)
    assert wk_lock.acquire(timeout=2.0)
    try:
        monkeypatch.setenv("ZTC_WF_JOB_DIR", str(wk_jf.dir))
        with pytest.raises(colab.ColabPolicyError, match="active worker shell"):
            colab_rclone._assert_rclone_safe_env(cfg_real)
    finally:
        monkeypatch.delenv("ZTC_WF_JOB_DIR", raising=False)
        wk_lock.release()

    # Finding #3: drive-pull early receiver exit (large multi-MB tar + insufficient_disk) returns fast without hang!
    srv_root = tmp_path / "ssh_srv_reg"
    srv_root.mkdir()
    ssh_builder = make_fake_ssh_builder(srv_root)
    big_tar = _make_tar_bytes({"big.bin": b"A" * (2 * 1024 * 1024)})
    (droot / "ztc-results" / "reg").mkdir(parents=True, exist_ok=True)
    (droot / "ztc-results" / "reg" / "big.tar").write_bytes(big_tar)
    cctx = _ctx(cfg, None, is_worker=False)
    monkeypatch.setenv("WF_FAKE_DISK_FREE_BYTES", "128")
    t_early = time.monotonic()
    with pytest.raises(colab.ColabError, match="insufficient_disk"):
        colab_rclone.drive_pull_to_server(
            cfg, cctx, drive_path="ztc-results/reg/big.tar", host="gpu-box", dst="/work/no_hang",
            timeout=120.0, ssh_builder=ssh_builder,
        )
    assert (time.monotonic() - t_early) < 15.0  # must NOT hang waiting for rclone!
    monkeypatch.delenv("WF_FAKE_DISK_FREE_BYTES", raising=False)

    # Finding #4 & #13: case-insensitive save excludes (RCLONE.CONF, SECRET.PEM) + staging --src refusal!
    jid = "wf_20261209_151001_cc0001"
    _register_job(cfg, jid)
    cfg_ci = WorkfusionConfig(**{**cfg.__dict__, "drive_deny_globs": ("*.pem", "secrets/**")})
    sess = colab.create_runtime(cfg_ci, _ctx(cfg_ci, jid, is_worker=False), accelerator="T4")["session"]
    rt_root = tmp_path / "rt_reg"
    fc = _V14RemappingExecClient(rt_root, rstate)
    sdir = rt_root / "content" / "ci_out"
    (sdir / "sub" / "SECRETS").mkdir(parents=True)
    (sdir / "sub" / "SECRETS" / "key.txt").write_text("NO", encoding="utf-8")
    (sdir / "RCLONE.CONF").write_text("NO", encoding="utf-8")
    (sdir / "MY_KEY.PEM").write_text("NO", encoding="utf-8")
    (sdir / "ok.txt").write_text("YES", encoding="utf-8")
    with FakeRcloneDownloadServer() as dl_srv:
        sr = colab_rclone.drive_save_from_runtime(
            cfg_ci, _ctx(cfg_ci, jid, is_worker=False), session=sess,
            src="/content/ci_out", drive_path=f"ztc-results/{jid}/ci_test",
            client_factory=lambda _c, _p: fc,
            _sha256_urls=(dl_srv.primary_sha_url, dl_srv.secondary_sha_url),
            _download_url_override=dl_srv.zip_url,
        )
        assert sr["ok"] is True and sr["files"] == 1
        out_drv = droot / "ztc-results" / jid / "ci_test"
        assert (out_drv / "ok.txt").is_file()
        assert not (out_drv / "RCLONE.CONF").exists()
        assert not (out_drv / "MY_KEY.PEM").exists()
        assert not (out_drv / "sub" / "SECRETS" / "key.txt").exists()

        # Finding #13: staging dir --src refused
        for bad_stage in ("/content/wf_rc_stage_1234", "/content/.wf_rc_stage_1234", "/content/wf_dtok_1234", "/content/.wf_extract_1234"):
            with pytest.raises(colab.ColabPolicyError, match="staging directory"):
                colab_rclone.drive_save_from_runtime(
                    cfg_ci, _ctx(cfg_ci, jid, is_worker=False), session=sess,
                    src=bad_stage, drive_path=f"ztc-results/{jid}/x",
                    client_factory=lambda _c, _p: fc,
                )

        # Finding #7: re-fetch into existing target refused without overwrite, replaced cleanly with overwrite=True!
        (droot / "ztc-datasets" / "ov").mkdir(parents=True, exist_ok=True)
        (droot / "ztc-datasets" / "ov" / "v1.tar").write_bytes(_make_tar_bytes({"a.txt": b"V1"}))
        (droot / "ztc-datasets" / "ov" / "v2.tar").write_bytes(_make_tar_bytes({"b.txt": b"V2"}))
        colab_rclone.drive_fetch_to_runtime(
            cfg_ci, _ctx(cfg_ci, jid, is_worker=False), session=sess,
            drive_path="ztc-datasets/ov/v1.tar", dst="/content/ov_target",
            client_factory=lambda _c, _p: fc,
            _sha256_urls=(dl_srv.primary_sha_url, dl_srv.secondary_sha_url),
            _download_url_override=dl_srv.zip_url,
        )
        assert (rt_root / "content" / "ov_target" / "a.txt").read_bytes() == b"V1"
        with pytest.raises(colab.ColabError, match="target_exists"):
            colab_rclone.drive_fetch_to_runtime(
                cfg_ci, _ctx(cfg_ci, jid, is_worker=False), session=sess,
                drive_path="ztc-datasets/ov/v2.tar", dst="/content/ov_target",
                overwrite=False,
                client_factory=lambda _c, _p: fc,
                _sha256_urls=(dl_srv.primary_sha_url, dl_srv.secondary_sha_url),
                _download_url_override=dl_srv.zip_url,
            )
        colab_rclone.drive_fetch_to_runtime(
            cfg_ci, _ctx(cfg_ci, jid, is_worker=False), session=sess,
            drive_path="ztc-datasets/ov/v2.tar", dst="/content/ov_target",
            overwrite=True,
            client_factory=lambda _c, _p: fc,
            _sha256_urls=(dl_srv.primary_sha_url, dl_srv.secondary_sha_url),
            _download_url_override=dl_srv.zip_url,
        )
        assert (rt_root / "content" / "ov_target" / "b.txt").read_bytes() == b"V2"
        assert not (rt_root / "content" / "ov_target" / "a.txt").exists()  # old stale file cleanly replaced!

        # Finding #8: gzip-compressed archive masquerading as `.tar` refused by `tar_mode='r|'`!
        gz_buf = io.BytesIO()
        with tarfile.open(fileobj=gz_buf, mode="w:gz") as gtf:
            ti = tarfile.TarInfo(name="bomb.txt")
            ti.size = 100
            gtf.addfile(ti, io.BytesIO(b"Z" * 100))
        (droot / "ztc-datasets" / "ov" / "fake_gz.tar").write_bytes(gz_buf.getvalue())
        with pytest.raises(colab.ColabError):
            colab_rclone.drive_fetch_to_runtime(
                cfg_ci, _ctx(cfg_ci, jid, is_worker=False), session=sess,
                drive_path="ztc-datasets/ov/fake_gz.tar", dst="/content/gz_reject",
                client_factory=lambda _c, _p: fc,
                _sha256_urls=(dl_srv.primary_sha_url, dl_srv.secondary_sha_url),
                _download_url_override=dl_srv.zip_url,
            )
        assert not (rt_root / "content" / "gz_reject").exists()

    # Finding #9: Parity between Python matcher, server safety preamble, and rclone excludes!
    from fake_rclone import _match_rclone_exclude
    test_cases = [
        ("secrets/**", "proj/secrets/key.txt", True),
        ("secrets/**", "secrets/key.txt", True),
        ("secrets/**", "proj/public/key.txt", False),
        ("/root_only/**", "root_only/a.txt", True),
        ("/root_only/**", "nested/root_only/a.txt", False),
        ("*.pem", "sub/a/cert.pem", True),
    ]
    for pat, sample_path, expect in test_cases:
        py_hit = colab.match_drive_deny_glob(sample_path, pat, target_kind="drive")
        rc_pats = colab_rclone._deny_globs_for_rclone_exclude([pat])
        rc_hit = _match_rclone_exclude(sample_path, rc_pats, ignore_case=True)
        assert py_hit is expect, f"Python mismatch for {pat!r} on {sample_path!r}"
        assert rc_hit is expect, f"rclone mismatch for {pat!r} ({rc_pats}) on {sample_path!r}"

    # Finding #10: framed drive-pull refuses pre-existing symlink directory inside dst!
    (droot / "ztc-results" / "reg" / "sym_tree" / "escape_dir").mkdir(parents=True, exist_ok=True)
    (droot / "ztc-results" / "reg" / "sym_tree" / "escape_dir" / "pwn.txt").write_bytes(b"NO")
    sym_dst = srv_root / "work" / "sym_dst"
    sym_dst.mkdir(parents=True, exist_ok=True)
    outside_tgt = srv_root / "outside_dir"
    outside_tgt.mkdir(parents=True, exist_ok=True)
    try:
        os.symlink(outside_tgt, sym_dst / "escape_dir", target_is_directory=True)
        with pytest.raises(colab.ColabPolicyError, match="symlink parent escape"):
            colab_rclone.drive_pull_to_server(
                cfg, cctx, drive_path="ztc-results/reg/sym_tree", host="gpu-box", dst="/work/sym_dst",
                overwrite=True, ssh_builder=ssh_builder,
            )
        assert not (outside_tgt / "pwn.txt").exists()
    except OSError:
        pass  # symlink privilege unavailable

    # Finding #14: coordinator refuses /var, /opt, and ~/.ssh!
    (droot / "ztc-results" / "reg" / "one.txt").write_bytes(b"1")
    for bad_dst in ("/var/spool/out", "/opt/app/out", "/home/tester/.ssh"):
        with pytest.raises(colab.ColabPolicyError):
            colab_rclone.drive_pull_to_server(
                cfg, cctx, drive_path="ztc-results/reg/one.txt", host="gpu-box", dst=bad_dst,
                ssh_builder=ssh_builder,
            )

    # Finding #11: CU delayed split-batch deduction after runtime stops is NOT misclassified as forfeiture!
    reg_split = colab._empty_registry()
    t0 = 1_765_000_000.0
    colab._record_balance_unlocked(reg_split, 100.0, t0, burn_rate_cu_h=5.0)
    # 1 hr active -> 5.0 CU explainable, only 2.0 CU deducted so far, runtime stops right after!
    colab._record_balance_unlocked(reg_split, 98.0, t0 + 3600.0, burn_rate_cu_h=0.0)
    # 5 min later while idle, remaining 3.0 CU arrives in delayed batch!
    colab._record_balance_unlocked(reg_split, 95.0, t0 + 3900.0, burn_rate_cu_h=0.0)
    assert abs(colab.effective_daily_spent_unlocked(reg_split, t0 + 3900.0, current_balance=95.0) - 5.0) < 0.05
    assert reg_split["balance_events"] == []  # ZERO false forfeiture events!

    # Finding #15: password/password2/pass INI redaction
    red = colab.redact_secrets("password = supersecret1\npassword2 = supersecret2\npass = supersecret3\n")
    assert "supersecret1" not in red and "supersecret2" not in red and "supersecret3" not in red

    # Finding #23: normalize_runtime_shape bounds & normalizes server shape
    assert colab.normalize_runtime_shape("highmem") == "High-RAM"
    assert colab.normalize_runtime_shape("High-RAM") == "High-RAM"
    assert colab.normalize_runtime_shape("standard") == "Standard"
    assert len(colab.normalize_runtime_shape("X" * 200)) == 32

    # Finding #5: failed restore during overwrite rollback preserves backup dir and prints WF_BAK!
    recv_src = colab_rclone._build_server_dpull_framed_files_receiver(
        canonical_dst="/dst", total_bytes=10, overwrite=True, nonce="rb1"
    )
    assert "restore_failed = True" in recv_src and "WF_BAK=" in recv_src
    assert "if not restore_failed and os.path.isdir(bak_dir):" in recv_src


# ---------------------------------------------------------------------------- v1.3 <-> v1.4 interactions (continue + quota resume)

def test_v14_continue_and_quota_resume_colab_interactions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify v1.3 continue & quota auto-wait preserve v1.4 Data Drive relay ops, rules, and Colab reaping."""
    import asyncio
    from ztc_workfusion.job_manager import _drain_colab_relay
    from ztc_workfusion.jobstore import read_status, write_status

    fake_agy_py = Path(__file__).resolve().parent / "fake_agy.py"
    probe_log = tmp_path / "relay_probes.jsonl"
    # Tiny wrapper around fake_agy.py that snapshots <job_dir>/colab_relay/heartbeat.json & worker env on every turn.
    wrapper_py = tmp_path / "agy_relay_probe.py"
    wrapper_py.write_text(
        "import json, os, subprocess, sys\n"
        "from pathlib import Path\n"
        "if len(sys.argv) >= 2 and sys.argv[1] in ('--version', 'usage', 'models', 'mcp'):\n"
        "    raise SystemExit(subprocess.call([sys.executable, sys.argv[0] + '.target'] + sys.argv[1:]))\n"
        "jdir = os.environ.get('ZTC_WF_JOB_DIR', '')\n"
        "jid = os.environ.get('ZTC_WF_JOB_ID', '')\n"
        "hb = None\n"
        "if jdir:\n"
        "    hbp = Path(jdir) / 'colab_relay' / 'heartbeat.json'\n"
        "    if hbp.is_file():\n"
        "        hb = json.loads(hbp.read_text(encoding='utf-8'))\n"
        "rec = {\n"
        "    'job_id': jid,\n"
        "    'job_dir': jdir,\n"
        "    'has_conv_flag': '--conversation' in sys.argv,\n"
        "    'hb': hb,\n"
        "    'stripped_data_drive': 'ZTC_WF_DATA_DRIVE_REMOTE' not in os.environ,\n"
        "    'stripped_rclone_cfg': 'ZTC_WF_RCLONE_CONFIG' not in os.environ,\n"
        "    'stripped_deny_globs': 'ZTC_WF_DRIVE_DENY_GLOBS' not in os.environ,\n"
        "}\n"
        "with open(os.environ['WF_PROBE_LOG'], 'a', encoding='utf-8') as fh:\n"
        "    fh.write(json.dumps(rec) + '\\n')\n"
        "# If requested, spawn a real fake_colab runtime via ztc-wf CLI inside this worker turn!\n"
        "if os.environ.get('WF_SPAWN_RT_ON_TURN') == '1' and jid and os.environ.get('ZTC_WF_STATE_DIR'):\n"
        "    subprocess.run(\n"
        "        [sys.executable, '-m', 'ztc_workfusion.cli', 'colab', 'new', '--gpu', 'T4',\n"
        "         '--state-dir', os.environ['ZTC_WF_STATE_DIR'], '--json'],\n"
        "        check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,\n"
        "    )\n"
        "raise SystemExit(subprocess.call([sys.executable, os.environ['WF_FAKE_AGY_PY']] + sys.argv[1:]))\n",
        encoding="utf-8",
    )
    # Symlink/copy target path used by --version/usage/models passthrough
    (tmp_path / "agy_relay_probe.py.target").write_text(
        fake_agy_py.read_text(encoding="utf-8"), encoding="utf-8"
    )

    monkeypatch.setenv("WF_PROBE_LOG", str(probe_log))
    monkeypatch.setenv("WF_FAKE_AGY_PY", str(fake_agy_py))
    monkeypatch.setenv("WF_SPAWN_RT_ON_TURN", "1")
    monkeypatch.setenv("ZTC_WF_DATA_DRIVE_REMOTE", "should_be_stripped")
    monkeypatch.setenv("ZTC_WF_RCLONE_CONFIG", str(tmp_path / "should_be_stripped.conf"))
    monkeypatch.setenv("ZTC_WF_DRIVE_DENY_GLOBS", "should_be_stripped/**")
    monkeypatch.setenv("FAKE_AGY_DELAY", "0.05")

    cfg, fstate, rstate, droot = _make_v14_cfg(
        tmp_path,
        agy_bin=sys.executable,
        agy_command_prefix=(sys.executable, str(wrapper_py)),
        python_exe=sys.executable,
        verify_remote=False,
        stall_seconds=1800.0,
        unattended_seconds=0.0,
        quota_poll_seconds=0.2,
        quota_max_hours=24.0,
        quota_resume_gap_seconds=0.0,
    )
    mgr = JobManager(cfg)
    ws = Path(cfg.default_workspace)

    async def _wait(jid: str, pred: Any, timeout: float = 25.0) -> dict[str, Any]:
        dl = time.monotonic() + timeout
        last: dict[str, Any] = {}
        while time.monotonic() < dl:
            _, last = mgr.snapshot(jid)
            if pred(last):
                return last
            await asyncio.sleep(0.1)
        raise AssertionError(f"Timed out waiting on {jid}; last={last}")

    # ---- Part 1: Continued colab=True job (attempt 1 -> FAILED -> continue -> attempt 2) ----
    monkeypatch.setenv("FAKE_AGY_MODE", "fail_once_then_success")

    async def _run_continue_flow() -> tuple[str, Path, dict[str, Any], dict[str, Any]]:
        sub = await mgr.submit_task(
            task_title="V14ContinueColab",
            task_spec="Run data drive experiment",
            workspace_dir=str(ws),
            model="gemini-4-neon-high",
            ssh_hosts=["gpu-box"],
            write_scope=["gpu-box:/work/out"],
            colab=True,
            colab_budget_cu=20.0,
        )
        jid = sub["job_id"]
        jdir = Path(sub["job_dir"])
        st1 = await _wait(jid, lambda s: s.get("status") == "FAILED")
        # Attempt 1's Colab runtime must be reaped & closed_jobs tombstone set
        reg1 = read_json(cfg.colab_runtimes_file)
        assert isinstance(reg1, dict) and jid in (reg1.get("closed_jobs") or {})
        rts1 = [r for r in (reg1.get("runtimes") or {}).values() if r.get("job_id") == jid]
        assert len(rts1) >= 1 and all(r.get("state") == "stopped" for r in rts1)

        # Inject v1.4 balance_events + unknown registry key to verify reopen_job_colab_lease preserves them
        reg1["balance_events"] = [{"kind": "forfeiture", "delta_cu": -12.0, "at": 1_765_000_000.0}]
        reg1["custom_v14_note"] = "keep_me_across_continue"
        atomic_write_json(cfg.colab_runtimes_file, reg1)

        # Verify prompt.md contains the v1.4 Data Drive brief
        prompt_txt = (jdir / "prompt.md").read_text(encoding="utf-8")
        assert "fetch -s" in prompt_txt and "--drive" in prompt_txt and "ztc-results/" in prompt_txt

        ok_c, cres = await mgr.supervise_task(
            jid, action="continue", message="Fix input path and finish Data Drive run."
        )
        assert ok_c is True and cres["attempt"] == 2

        # Continue doc must NOT resend the Colab brief section, while keeping prompt.md reachable!
        cfile = Path(cres["continue_file"])
        ctext = cfile.read_text(encoding="utf-8")
        assert "## Google Colab supplementary GPU backend" not in ctext
        assert "ztc-wf colab save" not in ctext
        assert "ztc-datasets/" not in ctext
        assert "prompt.md" in ctext

        # Colab lease must be reopened while preserving v1.4 registry keys & prior job_cu
        reg_reopen = read_json(cfg.colab_runtimes_file)
        assert jid not in (reg_reopen.get("closed_jobs") or {})
        assert reg_reopen.get("custom_v14_note") == "keep_me_across_continue"
        assert len(reg_reopen.get("balance_events") or []) == 1

        st2 = await _wait(jid, lambda s: s.get("status") == "SUCCESS" and int(s.get("attempt") or 1) == 2)
        return jid, jdir, st1, st2

    jid_cont, jdir_cont, _, st2_cont = asyncio.run(_run_continue_flow())
    assert st2_cont["status"] == "SUCCESS" and st2_cont["attempt"] == 2
    # Attempt 2's Colab runtime must ALSO be reaped & closed_jobs tombstone re-set!
    reg2 = read_json(cfg.colab_runtimes_file)
    assert jid_cont in (reg2.get("closed_jobs") or {})
    rts2 = [r for r in (reg2.get("runtimes") or {}).values() if r.get("job_id") == jid_cont]
    assert len(rts2) >= 2 and all(r.get("state") == "stopped" for r in rts2)

    probes_cont = [
        json.loads(ln) for ln in probe_log.read_text(encoding="utf-8").splitlines() if ln.strip()
    ]
    c_probes = [p for p in probes_cont if p["job_id"] == jid_cont]
    assert len(c_probes) == 2
    for pr in c_probes:
        assert pr["stripped_data_drive"] and pr["stripped_rclone_cfg"] and pr["stripped_deny_globs"]
        hb = pr["hb"]
        assert isinstance(hb, dict) and hb.get("stopped") is False and hb.get("version") == colab_relay.RELAY_PROTOCOL_VERSION
        caps = set(hb.get("capabilities") or [])
        assert {"drive_fetch", "drive_save", "drive_pull"}.issubset(caps)
    assert c_probes[0]["hb"]["epoch"] != c_probes[1]["hb"]["epoch"]
    assert c_probes[1]["has_conv_flag"] is True

    # ---- Part 2: Reopened job (attempt=2, same job_dir) executes real v1.4 relay ops (drive_fetch/save/pull) ----
    (droot / "ztc-datasets" / "reopen").mkdir(parents=True, exist_ok=True)
    (droot / "ztc-datasets" / "reopen" / "mini.tar").write_bytes(_make_tar_bytes({"hello.txt": b"REOPEN_OK"}))
    srv_root = tmp_path / "ssh_reopen"
    (srv_root / "work" / "out").mkdir(parents=True, exist_ok=True)
    ssh_builder = make_fake_ssh_builder(srv_root)

    # Reopen the same job_dir as attempt=2 active and run drive_fetch, drive_save, drive_pull via ColabExecRelay!
    _drain_colab_relay(jdir_cont)
    colab.reopen_job_colab_lease(cfg, jid_cont)
    fc_files = JobFiles(jdir_cont)
    spec_cont = read_json(fc_files.spec)
    assert isinstance(spec_cont, dict)
    write_status(fc_files, {
        "job_id": jid_cont, "status": "RUNNING", "attempt": 2, "continues": 1,
        "colab": True, "colab_budget_cu": 20.0,
    })
    rt_root = tmp_path / "rt_reopen"
    rt_root.mkdir()
    with FakeRcloneDownloadServer() as dl_srv:
        fc_fake = _V14RemappingExecClient(rt_root, rstate)
        # Register an active runtime owned by jid_cont for attempt=2 via fake_colab
        wctx = colab.CallerContext(is_worker=True, job_id=jid_cont, job_dir=jdir_cont, state_dir=cfg.state_dir)
        c_rt = colab.create_runtime(
            cfg, colab.CallerContext(is_worker=False, job_id=jid_cont, job_dir=jdir_cont, state_dir=cfg.state_dir),
            accelerator="T4",
        )
        sess2 = c_rt["session"]
        colab_rclone.ensure_runtime_rclone_and_conf(
            cfg, colab.CallerContext(is_worker=False, job_id=jid_cont, job_dir=jdir_cont, state_dir=cfg.state_dir),
            colab.policy_from_config(cfg), fc_fake, fc_fake.http, sess2,
            sha256_urls=(dl_srv.primary_sha_url, dl_srv.secondary_sha_url),
            download_url_override=dl_srv.zip_url,
        )
        cfg_worker = WorkfusionConfig(**{**cfg.__dict__, "rclone_cli": None, "rclone_command_prefix": None})
        relay2 = colab_relay.ColabExecRelay(
            colab.config_from_runner_rt(spec_cont["runtime"]),
            jid_cont,
            jdir_cont,
            spec_cont,
            heartbeat_interval_s=0.25,
            scan_interval_s=0.03,
            client_factory=lambda _c, _p: fc_fake,
            ssh_builder=ssh_builder,
        )
        relay2.start()
        try:
            assert colab_relay.relay_has_capability(jdir_cont, "drive_fetch")
            assert colab_relay.relay_has_capability(jdir_cont, "drive_save")
            assert colab_relay.relay_has_capability(jdir_cont, "drive_pull")

            r_df = colab_rclone.drive_fetch_to_runtime(
                cfg_worker, wctx, session=sess2, drive_path="ztc-datasets/reopen/mini.tar", dst="/content/ds_reopen"
            )
            assert r_df["ok"] is True
            assert (rt_root / "content" / "ds_reopen" / "hello.txt").read_bytes() == b"REOPEN_OK"

            (rt_root / "content" / "out_reopen").mkdir(parents=True, exist_ok=True)
            (rt_root / "content" / "out_reopen" / "pred.txt").write_bytes(b"ATTEMPT2_PRED")
            r_ds = colab_rclone.drive_save_from_runtime(
                cfg_worker, wctx, session=sess2, src="/content/out_reopen", drive_path=f"ztc-results/{jid_cont}/att2"
            )
            assert r_ds["ok"] is True

            r_dp = colab_rclone.drive_pull_to_server(
                cfg_worker, wctx, drive_path=f"ztc-results/{jid_cont}/att2", host="gpu-box", dst="/work/out/att2"
            )
            assert r_dp["ok"] is True
            assert (srv_root / "work" / "out" / "att2" / "pred.txt").read_bytes() == b"ATTEMPT2_PRED"
        finally:
            relay2.stop(timeout=5.0)
            colab.reap_job_runtimes(cfg, jid_cont, reason="test_cleanup", close_job=True)

    # ---- Part 3: Quota-resumed colab=True job (429 -> PARKED kind=quota -> wake -> v1.4 relay + reap) ----
    call_log_q = tmp_path / "quota_calls.jsonl"
    monkeypatch.setenv("FAKE_AGY_MODE", "quota_after_init_then_success")
    monkeypatch.setenv("FAKE_AGY_QUOTA_FAILS", "1")
    monkeypatch.setenv("FAKE_AGY_CALL_LOG", str(call_log_q))
    usage_file = tmp_path / "usage_ok.txt"
    usage_file.write_text(
        "Gemini Models\tWeekly Limit Remaining\t95%\t2026-12-16T13:13:49Z\n"
        "Gemini Models\tFive Hour Limit Remaining\t90%\t2026-12-09T18:13:49Z\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("FAKE_AGY_USAGE_FILE", str(usage_file))

    async def _run_quota_flow() -> tuple[str, dict[str, Any]]:
        sub_q = await mgr.submit_task(
            task_title="V14QuotaColab",
            task_spec="Run data drive job through quota pause",
            workspace_dir=str(ws),
            model="gemini-4-neon-high",
            ssh_hosts=["gpu-box"],
            write_scope=["gpu-box:/work/out_q"],
            colab=True,
            colab_budget_cu=20.0,
        )
        jid_q = sub_q["job_id"]
        st_q = await _wait(jid_q, lambda s: s.get("status") == "SUCCESS", timeout=30.0)
        return jid_q, st_q

    jid_q, st_q = asyncio.run(_run_quota_flow())
    assert st_q["status"] == "SUCCESS"
    assert int(st_q.get("quota_resumes") or 0) >= 1
    # Quota-resumed job must have reaped all its Colab runtimes & closed its lease!
    reg_q = read_json(cfg.colab_runtimes_file)
    assert jid_q in (reg_q.get("closed_jobs") or {})
    rts_q = [r for r in (reg_q.get("runtimes") or {}).values() if r.get("job_id") == jid_q]
    assert len(rts_q) >= 2 and all(r.get("state") == "stopped" for r in rts_q)

    all_probes = [
        json.loads(ln) for ln in probe_log.read_text(encoding="utf-8").splitlines() if ln.strip()
    ]
    q_probes = [p for p in all_probes if p["job_id"] == jid_q]
    assert len(q_probes) == 2
    for pr in q_probes:
        assert pr["stripped_data_drive"] and pr["stripped_rclone_cfg"] and pr["stripped_deny_globs"]
        hb = pr["hb"]
        assert isinstance(hb, dict) and hb.get("stopped") is False and hb.get("version") == colab_relay.RELAY_PROTOCOL_VERSION
        caps = set(hb.get("capabilities") or [])
        assert {"drive_fetch", "drive_save", "drive_pull"}.issubset(caps)
    assert q_probes[0]["hb"]["epoch"] != q_probes[1]["hb"]["epoch"]
    assert q_probes[1]["has_conv_flag"] is True


