"""Comprehensive test suite for v1.5.0 worker data-Drive write access & `colab drive-push`."""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import os
import sys
import tarfile
import threading
import time
import zipfile
from pathlib import Path
from typing import Any, Optional

import pytest

from ztc_workfusion import (
    __version__,
    agy_runner,
    cli,
    colab,
    colab_rclone,
    colab_relay,
)
from ztc_workfusion.config import (
    COLAB_WORKER_STRIP_PREFIXES,
    DEFAULT_DRIVE_WORKER_WRITE,
    DEFAULT_PUSH_STALL_SECONDS,
    WorkfusionConfig,
    normalize_drive_worker_write,
)
from ztc_workfusion.fsutil import atomic_write_json, read_json
from ztc_workfusion.jobstore import JobFiles

from fake_colab import make_fake_ssh_builder
from fake_rclone import (
    FAKE_ACCESS_TOKEN,
    FAKE_CLIENT_SECRET,
    FAKE_OTHER_REFRESH_TOKEN,
    FAKE_REFRESH_TOKEN,
    FakeRcloneDownloadServer,
    init_fake_rclone_state,
)
from test_colab_v14 import (
    _V14RemappingExecClient,
    _assert_no_secrets,
    _ctx,
    _make_tar_bytes,
    _make_v14_cfg,
    _register_job,
)


def _md5_bytes(data: bytes) -> str:
    return hashlib.md5(data, usedforsecurity=False).hexdigest().lower()


def _make_v15_cfg(tmp_path: Path, **overrides: Any):
    # Default drive_worker_write in v1.5 is "full"
    return _make_v14_cfg(tmp_path, **overrides)


# ---------------------------------------------------------------------------- 1. Config, version & policy precedence


def test_v15_config_version_and_policy_precedence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert tuple(int(x) for x in __version__.split(".")) >= (1, 5, 0)
    assert DEFAULT_DRIVE_WORKER_WRITE == "full"
    assert DEFAULT_PUSH_STALL_SECONDS == 600.0
    assert "ZTC_WF_PUSH_STALL_S" in COLAB_WORKER_STRIP_PREFIXES
    assert any("ZTC_WF_DRIVE_WORKER_WRITE".startswith(p) for p in COLAB_WORKER_STRIP_PREFIXES)

    assert normalize_drive_worker_write(None) == "full"
    assert normalize_drive_worker_write("FULL") == "full"
    assert normalize_drive_worker_write("results") == "results"
    with pytest.raises(ValueError, match="drive_worker_write"):
        normalize_drive_worker_write("invalid_mode")

    # Env loading: default full, explicit results, invalid value fails closed to results
    monkeypatch.delenv("ZTC_WF_DRIVE_WORKER_WRITE", raising=False)
    monkeypatch.delenv("ZTC_WF_PUSH_STALL_S", raising=False)
    c_def = WorkfusionConfig.from_env()
    assert c_def.drive_worker_write == "full"
    assert c_def.push_stall_seconds == 600.0

    monkeypatch.setenv("ZTC_WF_DRIVE_WORKER_WRITE", "results")
    monkeypatch.setenv("ZTC_WF_PUSH_STALL_S", "120")
    c_res = WorkfusionConfig.from_env()
    assert c_res.drive_worker_write == "results"
    assert c_res.push_stall_seconds == 120.0

    monkeypatch.setenv("ZTC_WF_DRIVE_WORKER_WRITE", "bogus_invalid")
    assert WorkfusionConfig.from_env().drive_worker_write == "results"
    monkeypatch.delenv("ZTC_WF_DRIVE_WORKER_WRITE", raising=False)

    # Effective policy matrix: frozen AND current, fail closed on missing/legacy/corrupt/invalid
    cfg_full, _, _, _ = _make_v15_cfg(tmp_path / "m_full", drive_worker_write="full")
    cfg_res, _, _, _ = _make_v15_cfg(tmp_path / "m_res", drive_worker_write="results")

    jid = "wf_20261211_090001_aa0001"
    _, spec_full = _register_job(cfg_full, jid)
    assert spec_full["runtime"]["colab"]["drive_worker_write"] == "full"

    wctx_full = _ctx(cfg_full, jid, is_worker=True)
    # (1) frozen full + current full -> full
    assert colab.load_effective_policy(cfg_full, wctx_full, spec_full).drive_worker_write == "full"

    # (2) frozen full + current config results -> results
    cfg_full_cur_res = WorkfusionConfig(**{**cfg_full.__dict__, "drive_worker_write": "results"})
    assert colab.load_effective_policy(cfg_full_cur_res, wctx_full, spec_full).drive_worker_write == "results"

    # (3) frozen results + current full -> results
    spec_res = json.loads(json.dumps(spec_full))
    spec_res["runtime"]["colab"]["drive_worker_write"] = "results"
    assert colab.load_effective_policy(cfg_full, wctx_full, spec_res).drive_worker_write == "results"

    # (4) legacy frozen dict WITHOUT drive_worker_write (even with legacy allow_datasets=True) -> results!
    spec_legacy = json.loads(json.dumps(spec_full))
    del spec_legacy["runtime"]["colab"]["drive_worker_write"]
    spec_legacy["runtime"]["colab"]["allow_datasets"] = True
    pol_legacy = colab.load_effective_policy(cfg_full, wctx_full, spec_legacy)
    assert pol_legacy.drive_worker_write == "results"
    assert pol_legacy.allow_datasets is False

    # (5) missing spec["runtime"]["colab"] -> results!
    spec_no_colab = {"job_id": jid, "runtime": {}}
    assert colab.load_effective_policy(cfg_full, wctx_full, spec_no_colab).drive_worker_write == "results"

    # (6) invalid ambient env tightens to results
    monkeypatch.setenv("ZTC_WF_DRIVE_WORKER_WRITE", "malformed")
    assert colab.load_effective_policy(cfg_full, wctx_full, spec_full).drive_worker_write == "results"
    monkeypatch.delenv("ZTC_WF_DRIVE_WORKER_WRITE", raising=False)

    # (7) corrupt global policy.json -> fail closed to results!
    cfg_full.colab_policy_file.write_text("{corrupt json!!!", encoding="utf-8")
    assert colab.load_effective_policy(cfg_full, wctx_full, spec_full).drive_worker_write == "results"
    assert colab.config_from_runner_rt(spec_full["runtime"]).drive_worker_write == "results"

    # Restore valid global policy.json -> full again
    colab.freeze_policy_on_submit(cfg_full, jid, 20.0)
    assert colab.config_from_runner_rt(spec_full["runtime"]).drive_worker_write == "full"

    # normalize_drive_path stray colon & trailing slash checks (read allows ':' after '/', write rejects)
    assert colab_rclone.normalize_drive_path("ztc-datasets/ckpt_12:30.pt", remote="wfdrive") == "ztc-datasets/ckpt_12:30.pt"
    with pytest.raises(colab.ColabPolicyError, match="unexpected ':'"):
        colab_rclone.normalize_drive_path("ztc-datasets/a:b", remote="wfdrive", reject_stray_colon=True)
    with pytest.raises(colab.ColabPolicyError, match="unexpected ':'"):
        colab_rclone.normalize_drive_path("wfdrive:ztc-datasets/a:b", remote="wfdrive", reject_stray_colon=True)
    with pytest.raises(colab.ColabPolicyError, match="other"):
        colab_rclone.normalize_drive_path("other_remote:ztc-datasets/a", remote="wfdrive")
    with pytest.raises(colab.ColabPolicyError, match="end with '/'"):
        colab_rclone.normalize_drive_path("ztc-datasets/a/", remote="wfdrive", reject_trailing_slash=True)
    assert colab_rclone.normalize_drive_path("wfdrive:ztc-datasets/a.tar", remote="wfdrive", reject_trailing_slash=True) == "ztc-datasets/a.tar"
    assert colab_rclone._redact_host_user("alice@gpu-box") == "gpu-box"
    assert colab_rclone._redact_host_user("gpu-box") == "gpu-box"


# ---------------------------------------------------------------------------- 2. Permission matrix (`save` & `drive-push`)


def test_v15_permission_matrix_save_and_drive_push(tmp_path: Path) -> None:
    srv_root = tmp_path / "srv"
    (srv_root / "work" / "ds").mkdir(parents=True)
    (srv_root / "work" / "ds" / "sample.txt").write_text("HELLO_MATRIX", encoding="utf-8")
    ssh_builder = make_fake_ssh_builder(srv_root)

    # --- FULL mode ---
    cfg_full, _, rstate_f, droot_f = _make_v15_cfg(tmp_path / "full", drive_worker_write="full")
    jid = "wf_20261211_090002_aa0002"
    _register_job(cfg_full, jid)
    wctx = _ctx(cfg_full, jid, is_worker=True)
    sess = colab.create_runtime(cfg_full, wctx, accelerator="T4")["session"]
    rt_root = tmp_path / "rt_full"
    fc = _V14RemappingExecClient(rt_root, rstate_f)
    (rt_root / "content" / "out").mkdir(parents=True)
    (rt_root / "content" / "out" / "a.txt").write_text("A", encoding="utf-8")

    with FakeRcloneDownloadServer() as dl_srv:
        # Worker save to ztc-datasets/, own ztc-results/, other ztc-results/ ALL succeed without --allow-datasets!
        for target in (
            "ztc-datasets/worker_ds/run1",
            f"ztc-results/{jid}/run1",
            "ztc-results/other_job/run1",
        ):
            r = colab_rclone.drive_save_from_runtime(
                cfg_full, wctx, session=sess, src="/content/out", drive_path=target,
                client_factory=lambda _c, _p: fc,
                _sha256_urls=(dl_srv.primary_sha_url, dl_srv.secondary_sha_url),
                _download_url_override=dl_srv.zip_url,
            )
            assert r["ok"] is True
            assert (droot_f / Path(*target.split("/")) / "a.txt").read_text(encoding="utf-8") == "A"

        # Passing --allow-datasets=True in full mode is accepted silently for compat
        r_compat = colab_rclone.drive_save_from_runtime(
            cfg_full, wctx, session=sess, src="/content/out", drive_path="ztc-datasets/worker_ds/compat",
            allow_datasets=True,
            client_factory=lambda _c, _p: fc,
            _sha256_urls=(dl_srv.primary_sha_url, dl_srv.secondary_sha_url),
            _download_url_override=dl_srv.zip_url,
        )
        assert r_compat["ok"] is True

    # Worker drive-push in full mode to ztc-datasets/, own ztc-results/, other ztc-results/ ALL succeed!
    for target in (
        "ztc-datasets/worker_ds/data.tar",
        f"ztc-results/{jid}/data.tar",
        "ztc-results/other_job/data.tar",
    ):
        rp = colab_rclone.drive_push_from_server(
            cfg_full, wctx, host="gpu-box", src="/work/ds", drive_path=target, ssh_builder=ssh_builder,
        )
        assert rp["ok"] is True
        assert (droot_f / Path(*target.split("/"))).is_file()

    # --- RESULTS mode ---
    cfg_res, _, rstate_r, droot_r = _make_v15_cfg(tmp_path / "results", drive_worker_write="results")
    jid_r = "wf_20261211_090003_aa0003"
    _register_job(cfg_res, jid_r)
    wctx_r = _ctx(cfg_res, jid_r, is_worker=True)
    sess_r = colab.create_runtime(cfg_res, wctx_r, accelerator="T4")["session"]
    rt_root_r = tmp_path / "rt_res"
    fc_r = _V14RemappingExecClient(rt_root_r, rstate_r)
    (rt_root_r / "content" / "out").mkdir(parents=True)
    (rt_root_r / "content" / "out" / "b.txt").write_text("B", encoding="utf-8")

    with FakeRcloneDownloadServer() as dl_srv:
        # Own results OK
        r_ok = colab_rclone.drive_save_from_runtime(
            cfg_res, wctx_r, session=sess_r, src="/content/out", drive_path=f"ztc-results/{jid_r}/own",
            client_factory=lambda _c, _p: fc_r,
            _sha256_urls=(dl_srv.primary_sha_url, dl_srv.secondary_sha_url),
            _download_url_override=dl_srv.zip_url,
        )
        assert r_ok["ok"] is True
        # ztc-datasets/ and other job's ztc-results/ REFUSED!
        for bad_t in ("ztc-datasets/denied", "ztc-results/other_job/denied"):
            with pytest.raises(colab.ColabPolicyError, match="ZTC_WF_DRIVE_WORKER_WRITE=results"):
                colab_rclone.drive_save_from_runtime(
                    cfg_res, wctx_r, session=sess_r, src="/content/out", drive_path=bad_t,
                    allow_datasets=True, client_factory=lambda _c, _p: fc_r,
                )

    # Worker drive-push in results mode: own ztc-results OK, others REFUSED!
    rp_ok = colab_rclone.drive_push_from_server(
        cfg_res, wctx_r, host="gpu-box", src="/work/ds", drive_path=f"ztc-results/{jid_r}/own.tar",
        ssh_builder=ssh_builder,
    )
    assert rp_ok["ok"] is True
    for bad_t in ("ztc-datasets/denied.tar", "ztc-results/other_job/denied.tar"):
        with pytest.raises(colab.ColabPolicyError, match="ZTC_WF_DRIVE_WORKER_WRITE=results"):
            colab_rclone.drive_push_from_server(
                cfg_res, wctx_r, host="gpu-box", src="/work/ds", drive_path=bad_t, ssh_builder=ssh_builder,
            )

    # --- READ-ONLY job refused (both worker and coordinator --job-id) ---
    jid_ro = "wf_20261211_090004_aa0004"
    _register_job(cfg_full, jid_ro, read_only=True)
    for is_w in (True, False):
        ro_ctx = _ctx(cfg_full, jid_ro, is_worker=is_w)
        with pytest.raises(colab.ColabPolicyError, match="read_only"):
            colab_rclone.drive_push_from_server(
                cfg_full, ro_ctx, host="gpu-box", src="/work/ds",
                drive_path=f"ztc-results/{jid_ro}/x.tar", ssh_builder=ssh_builder,
            )

    # Disallowed SSH host refused
    with pytest.raises(colab.ColabPolicyError, match="ssh_hosts|allowed"):
        colab_rclone.drive_push_from_server(
            cfg_full, wctx, host="evil-host", src="/work/ds",
            drive_path="ztc-datasets/x/a.tar", ssh_builder=ssh_builder,
        )

    # Disabled Data Drive refused
    cfg_off, _, _, _ = _make_v15_cfg(tmp_path / "off", data_drive_remote=None)
    with pytest.raises(colab.ColabPolicyError, match="disabled"):
        colab_rclone.drive_push_from_server(
            cfg_off, _ctx(cfg_off, None, is_worker=False),
            host="gpu-box", src="/work/ds", drive_path="ztc-datasets/x/a.tar", ssh_builder=ssh_builder,
        )


# ---------------------------------------------------------------------------- 3. `save` no-silent-overwrite & race check


def test_v15_save_no_silent_overwrite_and_race_detection(tmp_path: Path) -> None:
    cfg, _, rstate, droot = _make_v15_cfg(
        tmp_path,
        drive_worker_write="full",
        drive_deny_globs=("drive:ztc-datasets/ds1/blocked/**", "**/secret.txt"),
    )
    jid = "wf_20261211_090005_aa0005"
    _register_job(cfg, jid)
    wctx = _ctx(cfg, jid, is_worker=True)
    sess = colab.create_runtime(cfg, wctx, accelerator="T4")["session"]
    rt_root = tmp_path / "rt_ov"
    fc = _V14RemappingExecClient(rt_root, rstate)

    out_dir = rt_root / "content" / "out"
    out_dir.mkdir(parents=True)
    (out_dir / "f1.txt").write_text("V1", encoding="utf-8")

    with FakeRcloneDownloadServer() as dl_srv:
        kw = dict(
            client_factory=lambda _c, _p: fc,
            _sha256_urls=(dl_srv.primary_sha_url, dl_srv.secondary_sha_url),
            _download_url_override=dl_srv.zip_url,
        )
        # (a) Own ztc-results/<jid>/ keeps replace-on-change WITHOUT --overwrite!
        r1 = colab_rclone.drive_save_from_runtime(cfg, wctx, session=sess, src="/content/out", drive_path=f"ztc-results/{jid}/run", **kw)
        assert r1["ok"] is True
        (out_dir / "f1.txt").write_text("V2_OWN", encoding="utf-8")
        r2 = colab_rclone.drive_save_from_runtime(cfg, wctx, session=sess, src="/content/out", drive_path=f"ztc-results/{jid}/run", **kw)
        assert r2["ok"] is True
        assert (droot / "ztc-results" / jid / "run" / "f1.txt").read_text(encoding="utf-8") == "V2_OWN"

        # (b) ztc-datasets/ds1/ allows initial write + new sibling without --overwrite, REFUSES existing file!
        (out_dir / "f1.txt").write_text("DS_V1", encoding="utf-8")
        r_ds1 = colab_rclone.drive_save_from_runtime(cfg, wctx, session=sess, src="/content/out", drive_path="ztc-datasets/ds1", **kw)
        assert r_ds1["ok"] is True
        assert (droot / "ztc-datasets" / "ds1" / "f1.txt").read_text(encoding="utf-8") == "DS_V1"

        # New sibling in another local dir saves into same Drive dir cleanly!
        sib_dir = rt_root / "content" / "sib"
        sib_dir.mkdir(parents=True)
        (sib_dir / "f2.txt").write_text("SIBLING", encoding="utf-8")
        r_sib = colab_rclone.drive_save_from_runtime(cfg, wctx, session=sess, src="/content/sib", drive_path="ztc-datasets/ds1", **kw)
        assert r_sib["ok"] is True
        assert (droot / "ztc-datasets" / "ds1" / "f2.txt").read_text(encoding="utf-8") == "SIBLING"

        # Colliding existing file (including case-different `F1.TXT`) REFUSED without --overwrite!
        (out_dir / "f1.txt").write_text("DS_V2_ATTEMPT", encoding="utf-8")
        with pytest.raises(colab.ColabPolicyError, match="already exists|--overwrite"):
            colab_rclone.drive_save_from_runtime(cfg, wctx, session=sess, src="/content/out", drive_path="ztc-datasets/ds1", **kw)
        assert (droot / "ztc-datasets" / "ds1" / "f1.txt").read_text(encoding="utf-8") == "DS_V1"

        case_dir = rt_root / "content" / "case_col"
        case_dir.mkdir(parents=True)
        (case_dir / "F1.TXT").write_text("CASE_ATTEMPT", encoding="utf-8")
        with pytest.raises(colab.ColabPolicyError, match="already exists|--overwrite"):
            colab_rclone.drive_save_from_runtime(cfg, wctx, session=sess, src="/content/case_col", drive_path="ztc-datasets/ds1", **kw)

        # With overwrite=True -> replaces cleanly!
        r_ov = colab_rclone.drive_save_from_runtime(
            cfg, wctx, session=sess, src="/content/out", drive_path="ztc-datasets/ds1", overwrite=True, **kw
        )
        assert r_ov["ok"] is True
        assert (droot / "ztc-datasets" / "ds1" / "f1.txt").read_text(encoding="utf-8") == "DS_V2_ATTEMPT"

        # (c) Other job's ztc-results/<other>/ ALSO refuses overwrite without --overwrite!
        r_oth = colab_rclone.drive_save_from_runtime(cfg, wctx, session=sess, src="/content/out", drive_path="ztc-results/other_job/run", **kw)
        assert r_oth["ok"] is True
        with pytest.raises(colab.ColabPolicyError, match="already exists|--overwrite"):
            colab_rclone.drive_save_from_runtime(cfg, wctx, session=sess, src="/content/out", drive_path="ztc-results/other_job/run", **kw)

        # (d) Concurrent writer race caught by post-copy `rclone check`!
        race_dir = rt_root / "content" / "race_src"
        race_dir.mkdir(parents=True)
        (race_dir / "newfile.txt").write_text("OUR_DATA", encoding="utf-8")
        st = json.loads(rstate.read_text(encoding="utf-8"))
        st["faults"]["copy_race_create"] = {"ztc-datasets/ds_race/newfile.txt": "WINNER_DATA"}
        rstate.write_text(json.dumps(st), encoding="utf-8")
        try:
            with pytest.raises(colab.ColabPolicyError, match="concurrent|existing_object_refused"):
                colab_rclone.drive_save_from_runtime(cfg, wctx, session=sess, src="/content/race_src", drive_path="ztc-datasets/ds_race", **kw)
            assert (droot / "ztc-datasets" / "ds_race" / "newfile.txt").read_text(encoding="utf-8") == "WINNER_DATA"
        finally:
            st["faults"].pop("copy_race_create", None)
            rstate.write_text(json.dumps(st), encoding="utf-8")

        # (e) Composed Drive deny-glob check filters out `blocked/` subdir inside src!
        blk_dir = rt_root / "content" / "with_blk"
        (blk_dir / "blocked").mkdir(parents=True)
        (blk_dir / "blocked" / "x.txt").write_text("NOPE", encoding="utf-8")
        (blk_dir / "ok.txt").write_text("YES", encoding="utf-8")
        r_blk = colab_rclone.drive_save_from_runtime(cfg, wctx, session=sess, src="/content/with_blk", drive_path="ztc-datasets/ds1", **kw)
        assert r_blk["ok"] is True and r_blk["files"] == 1
        assert (droot / "ztc-datasets" / "ds1" / "ok.txt").is_file()
        assert not (droot / "ztc-datasets" / "ds1" / "blocked" / "x.txt").exists()


# ---------------------------------------------------------------------------- 4. `drive-push` modes & archive inspection


def test_v15_drive_push_modes_tar_raw_and_archive_inspection(tmp_path: Path) -> None:
    cfg, _, rstate, droot = _make_v15_cfg(
        tmp_path,
        drive_worker_write="full",
        drive_deny_globs=("**/secret_split/**", "*.secret"),
    )
    srv_root = tmp_path / "srv"
    ds_dir = srv_root / "work" / "my_ds"
    (ds_dir / "sub_a").mkdir(parents=True)
    (ds_dir / "sub_b").mkdir(parents=True)
    (ds_dir / "sub_a" / "img1.bin").write_bytes(b"IMG1" * 100)
    (ds_dir / "sub_b" / "img2.bin").write_bytes(b"IMG2" * 100)
    (ds_dir / "note.txt").write_text("NOTE_TEXT", encoding="utf-8")
    raw_file = srv_root / "work" / "weights.pt"
    raw_file.write_bytes(b"RAW_WEIGHTS_PAYLOAD_1234567890")

    # Prebuilt archives
    good_tar = srv_root / "work" / "prebuilt.tar"
    good_tar_bytes = _make_tar_bytes({"clean/a.txt": b"CLEAN_TAR"})
    good_tar.write_bytes(good_tar_bytes)

    bad_tar = srv_root / "work" / "corrupt.tar"
    bad_tar.write_bytes(b"NOT_A_VALID_TAR_AT_ALL" * 20)

    denied_tar = srv_root / "work" / "denied.tar"
    denied_tar.write_bytes(_make_tar_bytes({"secret_split/leak.txt": b"LEAK"}))

    denied_tgz = srv_root / "work" / "denied.tar.gz"
    gz_buf = io.BytesIO()
    with gzip.GzipFile(fileobj=gz_buf, mode="wb") as gz:
        gz.write(_make_tar_bytes({"foo/bar.secret": b"LEAK"}))
    denied_tgz.write_bytes(gz_buf.getvalue())

    denied_zip = srv_root / "work" / "denied.zip"
    with zipfile.ZipFile(denied_zip, "w") as zf:
        zf.writestr("nested/secret_split/x.csv", "LEAK")

    clean_zip = srv_root / "work" / "clean.zip"
    with zipfile.ZipFile(clean_zip, "w") as zf:
        zf.writestr("nested/ok.csv", "OK_CSV")

    sevenz = srv_root / "work" / "archive.7z"
    sevenz.write_bytes(b"7z\xbc\xaf\x27\x1c" + b"\x00" * 32)

    ssh_builder = make_fake_ssh_builder(srv_root)
    cctx = _ctx(cfg, None, is_worker=False)

    # (a) Dir tar mode: verifies triple MD5, zeroed uid/gid/uname/gname, int mtime
    r_dir = colab_rclone.drive_push_from_server(
        cfg, cctx, host="gpu-box", src="/work/my_ds", drive_path="ztc-datasets/m/dir.tar",
        ssh_builder=ssh_builder,
    )
    assert r_dir["ok"] is True and r_dir["mode"] == "tar" and r_dir["via"] == "data_drive"
    pushed_tar = droot / "ztc-datasets" / "m" / "dir.tar"
    assert pushed_tar.is_file()
    assert r_dir["md5"] == _md5_bytes(pushed_tar.read_bytes())
    with tarfile.open(pushed_tar, "r:") as tf:
        names = sorted(m.name for m in tf.getmembers() if m.isfile())
        assert names == ["my_ds/note.txt", "my_ds/sub_a/img1.bin", "my_ds/sub_b/img2.bin"]
        for m in tf.getmembers():
            assert m.uid == 0 and m.gid == 0 and m.uname == "" and m.gname == ""
            assert isinstance(m.mtime, int)

    # (b) Multi-name tar mode (--base + --names)
    r_multi = colab_rclone.drive_push_from_server(
        cfg, cctx, host="gpu-box", base="/work/my_ds", names=["sub_a", "note.txt"],
        drive_path="ztc-datasets/m/multi.tar", ssh_builder=ssh_builder,
    )
    assert r_multi["ok"] is True and r_multi["mode"] == "tar"
    with tarfile.open(droot / "ztc-datasets" / "m" / "multi.tar", "r:") as tf:
        mnames = sorted(m.name for m in tf.getmembers() if m.isfile())
        assert mnames == ["note.txt", "sub_a/img1.bin"]

    # Reject invalid --src/--base/--names combinations
    with pytest.raises(colab.ColabPolicyError, match="not both"):
        colab_rclone.drive_push_from_server(
            cfg, cctx, host="gpu-box", src="/work/my_ds", base="/work/my_ds", names=["sub_a"],
            drive_path="ztc-datasets/m/bad.tar", ssh_builder=ssh_builder,
        )
    with pytest.raises(colab.ColabPolicyError, match="Overlapping"):
        colab_rclone.drive_push_from_server(
            cfg, cctx, host="gpu-box", base="/work/my_ds", names=["sub_a", "sub_a/img1.bin"],
            drive_path="ztc-datasets/m/bad.tar", ssh_builder=ssh_builder,
        )
    with pytest.raises(colab.ColabPolicyError, match="Duplicate"):
        colab_rclone.drive_push_from_server(
            cfg, cctx, host="gpu-box", base="/work/my_ds", names=["note.txt", "note.txt"],
            drive_path="ztc-datasets/m/bad.tar", ssh_builder=ssh_builder,
        )
    with pytest.raises(colab.ColabPolicyError, match="Unsafe"):
        colab_rclone.drive_push_from_server(
            cfg, cctx, host="gpu-box", base="/work/my_ds", names=["../weights.pt"],
            drive_path="ztc-datasets/m/bad.tar", ssh_builder=ssh_builder,
        )

    # (c) Single-file raw mode (non-tar -> non-tar)
    r_raw = colab_rclone.drive_push_from_server(
        cfg, cctx, host="gpu-box", src="/work/weights.pt", drive_path="ztc-datasets/m/weights.pt",
        ssh_builder=ssh_builder,
    )
    assert r_raw["ok"] is True and r_raw["mode"] == "single_file"
    assert (droot / "ztc-datasets" / "m" / "weights.pt").read_bytes() == raw_file.read_bytes()
    assert r_raw["md5"] == _md5_bytes(raw_file.read_bytes())

    # (d) Single `.tar` -> `.tar` streams raw WITHOUT double-tarring!
    r_raw_tar = colab_rclone.drive_push_from_server(
        cfg, cctx, host="gpu-box", src="/work/prebuilt.tar", drive_path="ztc-datasets/m/prebuilt.tar",
        ssh_builder=ssh_builder,
    )
    assert r_raw_tar["ok"] is True and r_raw_tar["mode"] == "single_file"
    assert (droot / "ztc-datasets" / "m" / "prebuilt.tar").read_bytes() == good_tar_bytes

    # (e) Single non-tar file -> `.tar` target wraps in tar!
    r_wrap = colab_rclone.drive_push_from_server(
        cfg, cctx, host="gpu-box", src="/work/weights.pt", drive_path="ztc-datasets/m/wrapped.tar",
        ssh_builder=ssh_builder,
    )
    assert r_wrap["ok"] is True and r_wrap["mode"] == "tar"
    with tarfile.open(droot / "ztc-datasets" / "m" / "wrapped.tar", "r:") as tf:
        assert [m.name for m in tf.getmembers() if m.isfile()] == ["weights.pt"]

    # (f) Corrupt `.tar` -> `.tar` refused!
    with pytest.raises(colab.ColabPolicyError, match="corrupt|invalid|tar"):
        colab_rclone.drive_push_from_server(
            cfg, cctx, host="gpu-box", src="/work/corrupt.tar", drive_path="ztc-datasets/m/corrupt.tar",
            ssh_builder=ssh_builder,
        )

    # (g) Prebuilt archives with denied inner members refused (.tar, .tar.gz, .zip)
    for bad_arc, dst_name in (
        ("/work/denied.tar", "ztc-datasets/m/d1.tar"),
        ("/work/denied.tar.gz", "ztc-datasets/m/d2.tar.gz"),
        ("/work/denied.zip", "ztc-datasets/m/d3.zip"),
    ):
        with pytest.raises(colab.ColabPolicyError, match="deny|ZTC_WF_DRIVE_DENY_GLOBS|denied"):
            colab_rclone.drive_push_from_server(
                cfg, cctx, host="gpu-box", src=bad_arc, drive_path=dst_name, ssh_builder=ssh_builder,
            )

    # Clean zip succeeds!
    r_cz = colab_rclone.drive_push_from_server(
        cfg, cctx, host="gpu-box", src="/work/clean.zip", drive_path="ztc-datasets/m/clean.zip",
        ssh_builder=ssh_builder,
    )
    assert r_cz["ok"] is True and r_cz["mode"] == "single_file"

    # (g2) Dot-path members (.env, ./.ssh/id_rsa) & renamed tar magic-byte detection caught EVEN without deny globs!
    dot_tar = srv_root / "work" / "dot_env.tar"
    dot_tar.write_bytes(_make_tar_bytes({"./.env": b"SECRET=1"}))
    dot_ssh_zip = srv_root / "work" / "dot_ssh.zip"
    with zipfile.ZipFile(dot_ssh_zip, "w") as zf:
        zf.writestr("./.ssh/id_rsa", "PRIVATE")
    renamed_tar = srv_root / "work" / "sneaky.bin"
    renamed_tar.write_bytes(_make_tar_bytes({".env": b"SECRET=1"}))
    trav_tar = srv_root / "work" / "trav.tar"
    trav_tar.write_bytes(_make_tar_bytes({"sub/../escape.txt": b"BAD"}))

    cfg_noglob = WorkfusionConfig(**{**cfg.__dict__, "drive_deny_globs": ()})
    cctx_ng = _ctx(cfg_noglob, None, is_worker=False)
    for bad_arc, dst_name, pat in (
        ("/work/dot_env.tar", "ztc-datasets/m/de.tar", "denied|credential"),
        ("/work/dot_ssh.zip", "ztc-datasets/m/ds.zip", "denied|credential"),
        ("/work/sneaky.bin", "ztc-datasets/m/sneaky.bin", "denied|credential"),
        ("/work/trav.tar", "ztc-datasets/m/trav.tar", "traversal"),
    ):
        with pytest.raises(colab.ColabPolicyError, match=pat):
            colab_rclone.drive_push_from_server(
                cfg_noglob, cctx_ng, host="gpu-box", src=bad_arc, drive_path=dst_name, ssh_builder=ssh_builder,
            )

    # (h) Unsupported archive `.7z` refused when deny globs active, allowed when deny globs empty
    with pytest.raises(colab.ColabPolicyError, match="unsupported|archive"):
        colab_rclone.drive_push_from_server(
            cfg, cctx, host="gpu-box", src="/work/archive.7z", drive_path="ztc-datasets/m/archive.7z",
            ssh_builder=ssh_builder,
        )
    r_7z = colab_rclone.drive_push_from_server(
        cfg_noglob, cctx_ng,
        host="gpu-box", src="/work/archive.7z", drive_path="ztc-datasets/m/archive.7z",
        ssh_builder=ssh_builder,
    )
    assert r_7z["ok"] is True


# ---------------------------------------------------------------------------- 5. `drive-push` overwrite, staging, race & cleanup


def test_v15_drive_push_overwrite_staging_race_and_cleanup(tmp_path: Path) -> None:
    cfg, _, rstate, droot = _make_v15_cfg(tmp_path, drive_worker_write="full")
    srv_root = tmp_path / "srv"
    (srv_root / "work" / "p").mkdir(parents=True)
    f1 = srv_root / "work" / "p" / "v1.bin"
    f1.write_bytes(b"V1_ORIG_CONTENT" * 50)
    f2 = srv_root / "work" / "p" / "v2.bin"
    f2.write_bytes(b"V2_NEW_CONTENT_" * 50)
    ssh_builder = make_fake_ssh_builder(srv_root)
    cctx = _ctx(cfg, None, is_worker=False)

    # Initial push
    r1 = colab_rclone.drive_push_from_server(
        cfg, cctx, host="gpu-box", src="/work/p/v1.bin", drive_path="ztc-datasets/st/obj.bin",
        ssh_builder=ssh_builder,
    )
    assert r1["ok"] is True
    target_f = droot / "ztc-datasets" / "st" / "obj.bin"
    assert target_f.read_bytes() == f1.read_bytes()

    # Refuse overwriting existing file without --overwrite
    with pytest.raises(colab.ColabPolicyError, match="already exists|--overwrite"):
        colab_rclone.drive_push_from_server(
            cfg, cctx, host="gpu-box", src="/work/p/v2.bin", drive_path="ztc-datasets/st/obj.bin",
            ssh_builder=ssh_builder,
        )
    assert target_f.read_bytes() == f1.read_bytes()

    # Refuse targeting an existing directory (even with --overwrite!)
    (droot / "ztc-datasets" / "st" / "existing_dir").mkdir(parents=True)
    for ov in (False, True):
        with pytest.raises(colab.ColabPolicyError, match="directory"):
            colab_rclone.drive_push_from_server(
                cfg, cctx, host="gpu-box", src="/work/p/v2.bin", drive_path="ztc-datasets/st/existing_dir",
                overwrite=ov, ssh_builder=ssh_builder,
            )

    # Overwrite abort mid-stream leaves original file untouched AND deletes temp object!
    st = json.loads(rstate.read_text(encoding="utf-8"))
    st["faults"]["rcat_fail_after_bytes"] = 64
    rstate.write_text(json.dumps(st), encoding="utf-8")
    try:
        with pytest.raises(colab.ColabError):
            colab_rclone.drive_push_from_server(
                cfg, cctx, host="gpu-box", src="/work/p/v2.bin", drive_path="ztc-datasets/st/obj.bin",
                overwrite=True, ssh_builder=ssh_builder,
            )
        assert target_f.read_bytes() == f1.read_bytes()
        assert list((droot / "ztc-datasets" / "st").glob(".ztc-partial-*")) == []
    finally:
        st["faults"].pop("rcat_fail_after_bytes", None)
        rstate.write_text(json.dumps(st), encoding="utf-8")

    # Overwrite=True succeeds cleanly
    r2 = colab_rclone.drive_push_from_server(
        cfg, cctx, host="gpu-box", src="/work/p/v2.bin", drive_path="ztc-datasets/st/obj.bin",
        overwrite=True, ssh_builder=ssh_builder,
    )
    assert r2["ok"] is True
    assert target_f.read_bytes() == f2.read_bytes()
    assert list((droot / "ztc-datasets" / "st").glob(".ztc-partial-*")) == []

    # MD5 mismatch deletes ONLY temp object and leaves final path absent!
    st = json.loads(rstate.read_text(encoding="utf-8"))
    st["faults"]["rcat_corrupt_md5"] = True
    rstate.write_text(json.dumps(st), encoding="utf-8")
    try:
        with pytest.raises(colab.ColabError, match="MD5/size mismatch"):
            colab_rclone.drive_push_from_server(
                cfg, cctx, host="gpu-box", src="/work/p/v2.bin", drive_path="ztc-datasets/st/corrupt.bin",
                ssh_builder=ssh_builder,
            )
        assert not (droot / "ztc-datasets" / "st" / "corrupt.bin").exists()
        assert list((droot / "ztc-datasets" / "st").glob(".ztc-partial-*")) == []
    finally:
        st["faults"].pop("rcat_corrupt_md5", None)
        rstate.write_text(json.dumps(st), encoding="utf-8")

    # Concurrent race during moveto --ignore-existing: winner untouched, our temp deleted, policy error raised!
    st = json.loads(rstate.read_text(encoding="utf-8"))
    st["faults"]["moveto_race_create"] = "CONCURRENT_WINNER_BYTES"
    rstate.write_text(json.dumps(st), encoding="utf-8")
    try:
        with pytest.raises(colab.ColabPolicyError, match="concurrent|already exists"):
            colab_rclone.drive_push_from_server(
                cfg, cctx, host="gpu-box", src="/work/p/v2.bin", drive_path="ztc-datasets/st/raced.bin",
                overwrite=False, ssh_builder=ssh_builder,
            )
        assert (droot / "ztc-datasets" / "st" / "raced.bin").read_bytes() == b"CONCURRENT_WINNER_BYTES"
        assert list((droot / "ztc-datasets" / "st").glob(".ztc-partial-*")) == []
    finally:
        st["faults"].pop("moveto_race_create", None)
        rstate.write_text(json.dumps(st), encoding="utf-8")

    # Post-promote duplicate detection emits warning
    st = json.loads(rstate.read_text(encoding="utf-8"))
    st["faults"]["duplicate_names"] = {"ztc-datasets/st": ["dup.bin"]}
    rstate.write_text(json.dumps(st), encoding="utf-8")
    try:
        r_dup = colab_rclone.drive_push_from_server(
            cfg, cctx, host="gpu-box", src="/work/p/v1.bin", drive_path="ztc-datasets/st/dup.bin",
            ssh_builder=ssh_builder,
        )
        assert r_dup["ok"] is True
        assert any("dedupe" in w for w in (r_dup.get("warnings") or []))
    finally:
        st["faults"].pop("duplicate_names", None)
        rstate.write_text(json.dumps(st), encoding="utf-8")

    # Overwrite moveto failure after destination deletion preserves staged temp object for recovery!
    st = json.loads(rstate.read_text(encoding="utf-8"))
    st["faults"]["moveto_delete_then_fail"] = True
    rstate.write_text(json.dumps(st), encoding="utf-8")
    try:
        with pytest.raises(colab.ColabError, match="verified staged object preserved"):
            colab_rclone.drive_push_from_server(
                cfg, cctx, host="gpu-box", src="/work/p/v1.bin", drive_path="ztc-datasets/st/obj.bin",
                overwrite=True, ssh_builder=ssh_builder,
            )
        staged = list((droot / "ztc-datasets" / "st").glob(".ztc-partial-*"))
        assert len(staged) == 1 and staged[0].read_bytes() == f1.read_bytes()
        staged[0].unlink()
    finally:
        st["faults"].pop("moveto_delete_then_fail", None)
        rstate.write_text(json.dumps(st), encoding="utf-8")

    # Missing MD5 (e.g. hashless/crypt remote) raises clear error and cleans up temp!
    st = json.loads(rstate.read_text(encoding="utf-8"))
    # Force all paths to omit MD5 by monkeypatching _extract_stat_md5_and_size briefly
    orig_ext = colab_rclone._extract_stat_md5_and_size
    try:
        colab_rclone._extract_stat_md5_and_size = lambda _obj: (None, 750)  # type: ignore[assignment]
        with pytest.raises(colab.ColabError, match="MD5-capable"):
            colab_rclone.drive_push_from_server(
                cfg, cctx, host="gpu-box", src="/work/p/v1.bin", drive_path="ztc-datasets/st/nomd5.bin",
                ssh_builder=ssh_builder,
            )
        assert list((droot / "ztc-datasets" / "st").glob(".ztc-partial-*")) == []
    finally:
        colab_rclone._extract_stat_md5_and_size = orig_ext  # type: ignore[assignment]

    # Verify NO user-callable Drive delete command exists in CLI
    import argparse
    p_chk = argparse.ArgumentParser()
    c_sub_chk = p_chk.add_subparsers(dest="colab_cmd")
    colab_rclone.register_drive_cli(c_sub_chk)
    for forbidden in ("drive-rm", "drive-delete", "rm", "delete"):
        assert forbidden not in c_sub_chk.choices


# ---------------------------------------------------------------------------- 6. Symlinks, limits, stall watchdog & security


def test_v15_drive_push_symlinks_limits_stall_and_security(tmp_path: Path) -> None:
    cfg, _, rstate, droot = _make_v15_cfg(
        tmp_path,
        drive_worker_write="full",
        drive_deny_globs=("**/test_split/**",),
        push_max_gb=0.0001,  # ~100 KB cap
    )
    srv_root = tmp_path / "srv"
    (srv_root / "work" / "ok").mkdir(parents=True)
    (srv_root / "work" / "ok" / "a.txt").write_text("HELLO", encoding="utf-8")
    ssh_builder = make_fake_ssh_builder(srv_root)
    cctx = _ctx(cfg, None, is_worker=False)

    # Invalid timeouts rejected strictly
    for bad_to in (True, False, -1, 0.5, float("nan"), float("inf")):
        with pytest.raises(colab.ColabPolicyError, match="timeout"):
            colab_rclone.drive_push_from_server(
                cfg, cctx, host="gpu-box", src="/work/ok", drive_path="ztc-datasets/lim/x.tar",
                timeout=bad_to, ssh_builder=ssh_builder,  # type: ignore[arg-type]
            )

    # Credential paths refused
    for cred_src in ("~/.ssh", "/work/.aws", "/work/.env", "/work/id_rsa.pem"):
        with pytest.raises(colab.ColabPolicyError, match="credential|private key|Refused"):
            colab_rclone.drive_push_from_server(
                cfg, cctx, host="gpu-box", src=cred_src, drive_path="ztc-datasets/lim/cred.tar",
                ssh_builder=ssh_builder,
            )

    # Deny glob on directory member refused
    (srv_root / "work" / "with_test" / "test_split").mkdir(parents=True)
    (srv_root / "work" / "with_test" / "test_split" / "x.txt").write_text("SECRET", encoding="utf-8")
    with pytest.raises(colab.ColabPolicyError, match="deny|ZTC_WF_DRIVE_DENY_GLOBS|denied"):
        colab_rclone.drive_push_from_server(
            cfg, cctx, host="gpu-box", src="/work/with_test", drive_path="ztc-datasets/lim/t.tar",
            ssh_builder=ssh_builder,
        )

    # ZTC_WF_PUSH_MAX_GB refusal
    (srv_root / "work" / "big").mkdir(parents=True)
    (srv_root / "work" / "big" / "blob.bin").write_bytes(b"X" * 200_000)
    with pytest.raises(colab.ColabPolicyError, match="ZTC_WF_PUSH_MAX_GB"):
        colab_rclone.drive_push_from_server(
            cfg, cctx, host="gpu-box", src="/work/big", drive_path="ztc-datasets/lim/big.tar",
            ssh_builder=ssh_builder,
        )

    # rclone about free-space refusal & null_quota graceful skip
    cfg_nocap = WorkfusionConfig(**{**cfg.__dict__, "push_max_gb": 0.0})
    cctx_nc = _ctx(cfg_nocap, None, is_worker=False)
    st = json.loads(rstate.read_text(encoding="utf-8"))
    st["faults"]["about_free_bytes"] = 100
    rstate.write_text(json.dumps(st), encoding="utf-8")
    try:
        with pytest.raises(colab.ColabError, match="Insufficient free space"):
            colab_rclone.drive_push_from_server(
                cfg_nocap, cctx_nc, host="gpu-box", src="/work/ok", drive_path="ztc-datasets/lim/low.tar",
                ssh_builder=ssh_builder,
            )
    finally:
        st["faults"].pop("about_free_bytes", None)
        rstate.write_text(json.dumps(st), encoding="utf-8")

    st["faults"]["null_quota"] = True
    rstate.write_text(json.dumps(st), encoding="utf-8")
    try:
        r_nq = colab_rclone.drive_push_from_server(
            cfg_nocap, cctx_nc, host="gpu-box", src="/work/ok", drive_path="ztc-datasets/lim/nq.tar",
            ssh_builder=ssh_builder,
        )
        assert r_nq["ok"] is True and r_nq["free_space_check"] == "skipped"
    finally:
        st["faults"].pop("null_quota", None)
        rstate.write_text(json.dumps(st), encoding="utf-8")

    # Stall watchdog aborts quickly & cleans up temp (use >pipe-buffer payload so write blocks mid-stream)!
    st = json.loads(rstate.read_text(encoding="utf-8"))
    st["faults"]["rcat_stall_seconds"] = 8.0
    rstate.write_text(json.dumps(st), encoding="utf-8")
    try:
        t0 = time.monotonic()
        with pytest.raises(colab.ColabError, match="stalled|finalize_timeout"):
            colab_rclone.drive_push_from_server(
                cfg_nocap, cctx_nc, host="gpu-box", src="/work/big", drive_path="ztc-datasets/lim/stalled.tar",
                timeout=0.0, stall_seconds=0.8, ssh_builder=ssh_builder,
            )
        assert (time.monotonic() - t0) < 6.0
        assert not (droot / "ztc-datasets" / "lim" / "stalled.tar").exists()
        assert list((droot / "ztc-datasets" / "lim").glob(".ztc-partial-*")) == []
    finally:
        st["faults"].pop("rcat_stall_seconds", None)
        rstate.write_text(json.dumps(st), encoding="utf-8")

    # Symlink tests (skip gracefully if OS denies unprivileged symlink creation on Windows)
    sym_dir = srv_root / "work" / "sym_test"
    sym_dir.mkdir(parents=True)
    (sym_dir / "real.txt").write_text("REAL_TARGET", encoding="utf-8")
    can_symlink = True
    try:
        os.symlink("real.txt", sym_dir / "rel_link.txt")
    except (OSError, NotImplementedError):
        can_symlink = False

    if can_symlink:
        # Default dereference=True packs target content as regular file
        r_deref = colab_rclone.drive_push_from_server(
            cfg_nocap, cctx_nc, host="gpu-box", src="/work/sym_test", drive_path="ztc-datasets/sym/deref.tar",
            dereference=True, ssh_builder=ssh_builder,
        )
        assert r_deref["ok"] is True
        with tarfile.open(droot / "ztc-datasets" / "sym" / "deref.tar", "r:") as tf:
            m = tf.getmember("sym_test/rel_link.txt")
            assert m.isfile() and tf.extractfile(m).read() == b"REAL_TARGET"

        # --no-dereference preserves safe intra-tree relative symlink
        r_noderef = colab_rclone.drive_push_from_server(
            cfg_nocap, cctx_nc, host="gpu-box", src="/work/sym_test", drive_path="ztc-datasets/sym/noderef.tar",
            dereference=False, ssh_builder=ssh_builder,
        )
        assert r_noderef["ok"] is True
        with tarfile.open(droot / "ztc-datasets" / "sym" / "noderef.tar", "r:") as tf:
            m = tf.getmember("sym_test/rel_link.txt")
            assert m.issym() and m.linkname == "real.txt"

        # Dangling symlinks refused listing all offending links
        dang_dir = srv_root / "work" / "dang"
        dang_dir.mkdir(parents=True)
        os.symlink("missing_1.txt", dang_dir / "bad1.txt")
        os.symlink("missing_2.txt", dang_dir / "bad2.txt")
        with pytest.raises(colab.ColabPolicyError, match="dangling|bad1|bad2"):
            colab_rclone.drive_push_from_server(
                cfg_nocap, cctx_nc, host="gpu-box", src="/work/dang", drive_path="ztc-datasets/sym/dang.tar",
                dereference=True, ssh_builder=ssh_builder,
            )

        # Symlink escaping root rejected under --no-dereference
        esc_dir = srv_root / "work" / "esc"
        esc_dir.mkdir(parents=True)
        os.symlink("../ok/a.txt", esc_dir / "escape.txt")
        with pytest.raises(colab.ColabPolicyError, match="symlink|escape|outside"):
            colab_rclone.drive_push_from_server(
                cfg_nocap, cctx_nc, host="gpu-box", src="/work/esc", drive_path="ztc-datasets/sym/esc.tar",
                dereference=False, ssh_builder=ssh_builder,
            )

        # Symlink pointing to credential file refused under dereference=True!
        (srv_root / "work" / ".ssh").mkdir(parents=True)
        (srv_root / "work" / ".ssh" / "id_rsa").write_text("PRIVATE", encoding="utf-8")
        cred_sym = srv_root / "work" / "cred_sym"
        cred_sym.mkdir(parents=True)
        os.symlink("../.ssh/id_rsa", cred_sym / "innocent.txt")
        with pytest.raises(colab.ColabPolicyError, match="credential|denied|refused"):
            colab_rclone.drive_push_from_server(
                cfg_nocap, cctx_nc, host="gpu-box", src="/work/cred_sym", drive_path="ztc-datasets/sym/cs.tar",
                dereference=True, ssh_builder=ssh_builder,
            )

    # Host user redaction in output
    cfg_user = WorkfusionConfig(**{**cfg_nocap.__dict__, "allowed_ssh_hosts": ("alice@gpu-box",), "default_ssh_hosts": ("alice@gpu-box",)})
    r_red = colab_rclone.drive_push_from_server(
        cfg_user, _ctx(cfg_user, None, is_worker=False),
        host="alice@gpu-box", src="/work/ok", drive_path="ztc-datasets/lim/red.tar",
        ssh_builder=ssh_builder,
    )
    assert r_red["ok"] is True
    assert r_red["host"] == "gpu-box"
    assert "alice@" not in json.dumps(r_red)
    _assert_no_secrets(json.dumps(r_red), label="drive_push_result")


# ---------------------------------------------------------------------------- 7. Relay v1.5 roundtrip, hardening & live tightening


def test_v15_relay_drive_push_and_full_save_roundtrip(tmp_path: Path) -> None:
    cfg, _, rstate, droot = _make_v15_cfg(tmp_path, drive_worker_write="full")
    srv_root = tmp_path / "srv"
    (srv_root / "work" / "relay_ds").mkdir(parents=True)
    (srv_root / "work" / "relay_ds" / "train.bin").write_bytes(b"TRAIN_RELAY_BYTES" * 100)
    ssh_builder = make_fake_ssh_builder(srv_root)

    jid = "wf_20261211_090007_aa0007"
    jf, spec = _register_job(cfg, jid, write_scope=["gpu-box:/work/out/**"])
    wctx = _ctx(cfg, jid, is_worker=True)
    sess = colab.create_runtime(cfg, wctx, accelerator="T4")["session"]

    # (a) Legacy v1.4 heartbeat (lacks `drive_push` capability) fails closed!
    jf.colab_relay_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(jf.colab_relay_heartbeat, {
        "version": 1,
        "capabilities": ["exec", "drive_fetch", "drive_save", "drive_pull"],
        "epoch": "v14only",
        "pid": os.getpid(),
        "seq": 1,
        "updated_at": time.time(),
        "stopped": False,
    })
    assert colab_relay.relay_has_capability(jf.dir, "drive_push") is False
    with pytest.raises(colab.ColabPolicyError, match="runner relay"):
        colab_rclone.drive_push_from_server(
            cfg, wctx, host="gpu-box", src="/work/relay_ds", drive_path="ztc-datasets/r/v14fail.tar",
        )

    # (b) Start real v1.5 ColabExecRelay
    rt_root = tmp_path / "rt_relay"
    fc = _V14RemappingExecClient(rt_root, rstate)
    with FakeRcloneDownloadServer() as dl_srv:
        colab_rclone.ensure_runtime_rclone_and_conf(
            cfg, _ctx(cfg, jid, is_worker=False), colab.policy_from_config(cfg), fc, fc.http, sess,
            sha256_urls=(dl_srv.primary_sha_url, dl_srv.secondary_sha_url),
            download_url_override=dl_srv.zip_url,
        )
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
            assert "drive_push" in (hb.get("capabilities") or [])

            # Worker drive-push with timeout=0 (unlimited!) via relay -> ztc-datasets/!
            rp = colab_rclone.drive_push_from_server(
                cfg_worker, wctx, host="gpu-box", src="/work/relay_ds",
                drive_path="ztc-datasets/r/pushed.tar", timeout=0.0,
            )
            assert rp["ok"] is True and rp["mode"] == "tar"
            assert (droot / "ztc-datasets" / "r" / "pushed.tar").is_file()

            # Worker fetch of pushed tar back into Colab runtime (end-to-end MD5 roundtrip!)
            fr = colab_rclone.drive_fetch_to_runtime(
                cfg_worker, wctx, session=sess,
                drive_path="ztc-datasets/r/pushed.tar", dst="/content/got_ds",
            )
            assert fr["ok"] is True
            assert (rt_root / "content" / "got_ds" / "relay_ds" / "train.bin").read_bytes() == b"TRAIN_RELAY_BYTES" * 100

            # Worker save into ztc-datasets/ via relay (full mode) + collision refusal + overwrite!
            (rt_root / "content" / "wout").mkdir(parents=True)
            (rt_root / "content" / "wout" / "m.txt").write_text("M1", encoding="utf-8")
            sr1 = colab_rclone.drive_save_from_runtime(
                cfg_worker, wctx, session=sess, src="/content/wout", drive_path="ztc-datasets/r/saved",
            )
            assert sr1["ok"] is True
            assert (droot / "ztc-datasets" / "r" / "saved" / "m.txt").read_text(encoding="utf-8") == "M1"
            (rt_root / "content" / "wout" / "m.txt").write_text("M2", encoding="utf-8")
            with pytest.raises(colab.ColabPolicyError, match="already exists|--overwrite"):
                colab_rclone.drive_save_from_runtime(
                    cfg_worker, wctx, session=sess, src="/content/wout", drive_path="ztc-datasets/r/saved",
                )
            sr2 = colab_rclone.drive_save_from_runtime(
                cfg_worker, wctx, session=sess, src="/content/wout", drive_path="ztc-datasets/r/saved",
                overwrite=True,
            )
            assert sr2["ok"] is True
            assert (droot / "ztc-datasets" / "r" / "saved" / "m.txt").read_text(encoding="utf-8") == "M2"

            # Forged relay request with unknown extra key rejected!
            for bad_payload in (
                {"op": "drive_push", "host": "gpu-box", "src": "/work/relay_ds", "drive_path": "ztc-datasets/r/x.tar", "evil_key": 1},
                {"op": "drive_save", "session": sess, "src": "/content/wout", "drive_path": "ztc-datasets/r/x", "evil_key": 1},
            ):
                bad_resp = colab_relay._submit_relay_request(jf.dir, bad_payload, wait_after_start_s=30.0)
                assert bad_resp["ok"] is False and bad_resp["error_kind"] == "policy"
                assert "Unexpected field" in bad_resp["error"]

            # Per-target lock refuses exact AND prefix-overlapping concurrent writes!
            with relay._drive_target_lock("wfdrive", "ztc-datasets/r") as got:
                assert got is True
                with pytest.raises(colab.ColabPolicyError, match="already in progress"):
                    colab_rclone.drive_push_from_server(
                        cfg_worker, wctx, host="gpu-box", src="/work/relay_ds",
                        drive_path="ztc-datasets/r/locked.tar",
                    )

            # Live tightening via policy.json (full -> results) takes effect immediately!
            pol_data = read_json(cfg.colab_policy_file)
            assert isinstance(pol_data, dict)
            pol_data["drive_worker_write"] = "results"
            atomic_write_json(cfg.colab_policy_file, pol_data)
            with pytest.raises(colab.ColabPolicyError, match="ZTC_WF_DRIVE_WORKER_WRITE=results"):
                colab_rclone.drive_push_from_server(
                    cfg_worker, wctx, host="gpu-box", src="/work/relay_ds",
                    drive_path="ztc-datasets/r/after_tighten.tar",
                )

            # Zero secrets in relay responses and audit log
            for resp_f in jf.colab_relay_dir.glob("resp-*.json"):
                _assert_no_secrets(resp_f.read_text(encoding="utf-8"), label=resp_f.name)
            audit_f = cfg.colab_relay_audit_dir / jid / "audit.jsonl"
            assert audit_f.is_file()
            audit_txt = audit_f.read_text(encoding="utf-8")
            _assert_no_secrets(audit_txt, label="relay_audit.jsonl")
            assert '"op": "drive_push"' in audit_txt
        finally:
            relay.stop(timeout=5.0)

    # Conversely, a relay started in `results` mode NEVER loosens even if policy.json becomes `full`!
    cfg_r, _, rstate_r, _ = _make_v15_cfg(tmp_path / "no_loosen", drive_worker_write="results")
    jid_nl = "wf_20261211_090008_aa0008"
    jf_nl, spec_nl = _register_job(cfg_r, jid_nl)
    relay_nl = colab_relay.ColabExecRelay(
        cfg_r, jid_nl, jf_nl.dir, spec_nl,
        heartbeat_interval_s=0.25, scan_interval_s=0.03, ssh_builder=ssh_builder,
    )
    pol_nl = read_json(cfg_r.colab_policy_file)
    pol_nl["drive_worker_write"] = "full"
    atomic_write_json(cfg_r.colab_policy_file, pol_nl)
    assert relay_nl._effective_drive_policy().drive_worker_write == "results"


# ---------------------------------------------------------------------------- 8. CLI & Prompt preamble


def test_v15_cli_and_prompt_preamble(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    def _help_for(*argv: str) -> str:
        with pytest.raises(SystemExit) as ex:
            cli.main([*argv, "--help"])
        assert ex.value.code == 0
        out = capsys.readouterr()
        return out.out + "\n" + out.err

    colab_help = _help_for("colab")
    assert "drive-push" in colab_help
    for forbidden in ("drive-rm", "drive-delete"):
        assert forbidden not in colab_help
    dp_help = _help_for("colab", "drive-push")
    assert "--host" in dp_help and "--drive" in dp_help and "--overwrite" in dp_help and "--no-dereference" in dp_help
    assert "--base" in dp_help and "--names" in dp_help and "--timeout" in dp_help
    sv_help = _help_for("colab", "save")
    assert "--overwrite" in sv_help and "--allow-datasets" in sv_help

    # Preamble reflects actual job permission (`full` vs `results`)
    jdir = tmp_path / "job_p"
    jdir.mkdir()
    prompt_full = agy_runner.build_prompt_document(
        job_id="wf_20261211_090009_aa0009",
        task_title="Test Full",
        task_spec="Do work",
        model="gemini-4-neon-xhigh",
        job_dir=jdir,
        ssh_hosts=("gpu-box",),
        read_only=False,
        fuse_review="off",
        fuse_review_focus=None,
        fuse_mcp_name="ztc-fuse",
        max_fuse_review_calls=2,
        colab=True,
        data_drive_remote="wfdrive",
        drive_worker_write="full",
    )
    assert "worker write: `full`" in prompt_full
    assert "drive-push" in prompt_full
    assert "you may write under `ztc-datasets/` and `ztc-results/`" in prompt_full
    assert "put new data sets under `ztc-datasets/<dataset>/...`" in prompt_full
    assert "no user-callable Drive delete" in prompt_full

    prompt_res = agy_runner.build_prompt_document(
        job_id="wf_20261211_090010_aa0010",
        task_title="Test Results",
        task_spec="Do work",
        model="gemini-4-neon-xhigh",
        job_dir=jdir,
        ssh_hosts=("gpu-box",),
        read_only=False,
        fuse_review="off",
        fuse_review_focus=None,
        fuse_mcp_name="ztc-fuse",
        max_fuse_review_calls=2,
        colab=True,
        data_drive_remote="wfdrive",
        drive_worker_write="results",
    )
    assert "worker write: `results`" in prompt_res
    assert "`ztc-datasets/` is read-only and workers may only write under `ztc-results/wf_20261211_090010_aa0010/`" in prompt_res
    assert "you may write under `ztc-datasets/`" not in prompt_res

    # Omitting drive_worker_write defaults fail-closed to `results`!
    prompt_default = agy_runner.build_prompt_document(
        job_id="wf_20261211_090011_aa0011",
        task_title="Test Default",
        task_spec="Do work",
        model="gemini-4-neon-xhigh",
        job_dir=jdir,
        ssh_hosts=("gpu-box",),
        read_only=False,
        fuse_review="off",
        fuse_review_focus=None,
        fuse_mcp_name="ztc-fuse",
        max_fuse_review_calls=2,
        colab=True,
        data_drive_remote="wfdrive",
    )
    assert "worker write: `results`" in prompt_default

    # Empty worker job_id fails closed cleanly!
    bad_wctx = colab.CallerContext(is_worker=True, job_id="", job_dir=jdir, state_dir=tmp_path)
    cfg_emp, _, _, _ = _make_v15_cfg(tmp_path / "emp_w", drive_worker_write="full")
    with pytest.raises(colab.ColabPolicyError, match="missing authoritative job_id"):
        colab_rclone.drive_push_from_server(
            cfg_emp, bad_wctx, host="gpu-box", src="/work/ok", drive_path="ztc-datasets/x/a.tar",
            ssh_builder=make_fake_ssh_builder(tmp_path),
        )

    # Direct CLI handler smoke test (JSON + non-JSON stderr summary)
    import argparse
    p_drv = argparse.ArgumentParser()
    sub_drv = p_drv.add_subparsers(dest="colab_cmd", required=True)
    colab_rclone.register_drive_cli(sub_drv)

    cfg, _, _, droot = _make_v15_cfg(tmp_path / "cli_run", drive_worker_write="full")
    srv_root = tmp_path / "cli_srv"
    (srv_root / "work" / "cli_ds").mkdir(parents=True)
    (srv_root / "work" / "cli_ds" / "hello.txt").write_text("CLI_OK", encoding="utf-8")
    ssh_builder = make_fake_ssh_builder(srv_root)

    args = p_drv.parse_args([
        "drive-push",
        "--host", "gpu-box",
        "--src", "/work/cli_ds",
        "--drive", "ztc-datasets/cli/ds.tar",
        "--json",
    ])
    printed: list[dict[str, Any]] = []
    orig_push = colab_rclone.drive_push_from_server
    try:
        def _wrapped_push(*a: Any, **kw: Any) -> dict[str, Any]:
            kw["ssh_builder"] = ssh_builder
            return orig_push(*a, **kw)

        colab_rclone.drive_push_from_server = _wrapped_push  # type: ignore[assignment]
        rc = colab_rclone.handle_drive_cli(
            args, cfg, _ctx(cfg, None, is_worker=False),
            restore_path_fn=lambda s: s,
            print_json_fn=lambda obj: printed.append(obj),
        )
        assert rc == 0
        assert printed and printed[0]["ok"] is True
        assert (droot / "ztc-datasets" / "cli" / "ds.tar").is_file()

        # Non-JSON mode emits stderr summary cleanly
        args_txt = p_drv.parse_args([
            "drive-push",
            "--host", "gpu-box",
            "--src", "/work/cli_ds",
            "--drive", "ztc-datasets/cli/ds2.tar",
        ])
        rc2 = colab_rclone.handle_drive_cli(
            args_txt, cfg, _ctx(cfg, None, is_worker=False),
            restore_path_fn=lambda s: s,
            print_json_fn=lambda obj: printed.append(obj),
        )
        assert rc2 == 0
        cap = capsys.readouterr()
        assert "[drive-push]" in cap.err
    finally:
        colab_rclone.drive_push_from_server = orig_push  # type: ignore[assignment]
