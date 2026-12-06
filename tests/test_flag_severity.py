"""Tests for Feature 3: flag codes/severities, moved-path downgrade, and flag FP tracking."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from ztc_workfusion import verify as verify_mod
from ztc_workfusion.job_manager import JobManager
from ztc_workfusion.jobstore import JobFiles, read_flag_verdicts
from ztc_workfusion.process_utils import truncate_json_payload, utf8_size
from ztc_workfusion.verify import (
    FLAG_SEVERITIES,
    MAX_FLAGS,
    classify_legacy_flag,
    extract_flag_details,
    format_audit,
    load_evidence,
    verify_report,
)

from test_workfusion import REPO_ROOT, _config


def _stream(tmp_path: Path, rows: list[tuple], name: str = "stream.ndjson") -> Path:
    events = []
    for idx, tool, params, out in rows:
        events.append({
            "event": "step_update",
            "step_update": {
                "step_index": idx,
                "state": "DONE",
                "step_type": "tool",
                "tool_name": tool,
                "tool_info": {"name": tool, "parameters": params, "output": out},
            },
        })
    p = tmp_path / name
    p.write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")
    return p


def test_flag_details_blocking_first_and_backcompat(tmp_path: Path) -> None:
    f = tmp_path / "train.py"
    f.write_text("x = 1\n", encoding="utf-8")
    rows = [
        (1, "run_command", {"CommandLine": "ssh -o BatchMode=yes gpu-box 'cat /work/res.json'"},
         'Command exited with code 0.\n\n{"acc": 0.912}\n'),
        (2, "write_file", {"Path": str(f)}, None),
    ]
    report = {
        "outcome": "success",
        "numbers": [
            {"name": "acc", "value": "0.912", "source": "gpu-box:/work/other.json"},  # info: source untouched
            {"name": "bad", "value": "0.777", "source": "gpu-box:/work/res.json"},    # blocking: number not found
        ],
        "changes": [
            {"host": "local", "path": str(f), "md5": "0" * 32},                       # blocking: md5 mismatch
            {"host": "local", "path": str(tmp_path / "untouched_missing.py")},        # info untouched + blocking missing
        ],
        "checks": [{"name": "smoke", "result": "pass"}],
        "fuse_review": {"used": False, "calls": 0},
    }
    ev = load_evidence(_stream(tmp_path, rows))
    v = verify_report(
        report=report, ev=ev, job_id="wf_t1", read_only=False, fuse_mode="off",
        artifacts_dir=str(tmp_path / "artifacts"), ssh_hosts=["gpu-box"],
        launches=["ssh gpu-box 'nohup python run.py &'"], gq_root=None, remote=False,
    )
    assert v["ok"] is False
    details = v["flag_details"]
    assert v["flags_blocking"] == sum(1 for d in details if d["severity"] == "blocking") == 3
    assert v["flags_info"] == sum(1 for d in details if d["severity"] == "info") == 3
    # Blocking flags strictly precede info flags in both flag_details and flags
    sevs = [d["severity"] for d in details]
    assert sevs == ["blocking"] * 3 + ["info"] * 3
    assert v["flags"] == [d["text"] for d in details]
    codes = {d["code"] for d in details}
    assert {"number_not_found", "change_md5_mismatch", "change_missing",
            "number_source_untouched", "change_untouched", "unreported_launch"} == codes
    assert v["checked"]["numbers_unverified"] == ["bad"]
    assert v["checked"]["sources_untouched"] == ["acc"]


def test_max_flags_keeps_blocking_and_counts_totals(tmp_path: Path) -> None:
    changes = [{"host": "local", "path": str(tmp_path / f"missing_{i}.py")} for i in range(6)]
    ev = load_evidence(_stream(tmp_path, []))
    v = verify_report(
        report={"outcome": "success", "changes": changes},
        ev=ev, job_id="wf_t2", read_only=False, fuse_mode="off",
        artifacts_dir=str(tmp_path / "artifacts"), ssh_hosts=["gpu-box"],
        launches=[], gq_root=None, remote=False,
    )
    # 6 change_missing (blocking) + 6 change_untouched (info) = 12 total
    assert v["flags_blocking"] == 6 and v["flags_info"] == 6
    assert len(v["flag_details"]) == 12
    assert len(v["flags"]) == MAX_FLAGS + 1
    assert all("missing on local" in t for t in v["flags"][:6])
    assert v["flags"][-1].startswith("…4 more")


def test_truncation_drops_flag_details_before_shrinking_report() -> None:
    details = [
        {"code": "change_missing", "severity": "blocking", "text": f"reported change missing on local: D:/ws/f{i}.py " + "x" * 60}
        for i in range(8)
    ]
    ver = {
        "ok": False,
        "flags": [d["text"] for d in details],
        "flag_details": details,
        "flags_blocking": 8,
        "flags_info": 0,
        "checked": {},
    }
    report = {"outcome": "partial", "summary": "keep this full summary intact please"}
    payload = {
        "job_id": "wf_trunc",
        "status": "SUCCESS",
        "verification": ver,
        "report": report,
        "job_dir": "D:/j",
        "full_result_file": "D:/j/full_result.json",
    }
    budget = utf8_size({**payload, "verification": {k: v for k, v in ver.items() if k != "flag_details"}, "truncated": True}) + 16
    assert utf8_size(payload) > budget
    out = truncate_json_payload(payload, budget)
    assert utf8_size(out) <= budget
    assert "flag_details" not in out["verification"]
    assert out["verification"]["flags_blocking"] == 8
    assert out["verification"]["flags_info"] == 0
    assert out["report"]["summary"] == report["summary"]


def test_legacy_flag_classification_backcompat() -> None:
    legacy_ver = {
        "ok": False,
        "flags": [
            "md5 mismatch /work/a.py: reported 123456…, actual abcdef…",
            "2 number(s) not found verbatim in this job's tool outputs: ap50=0.81",
            "1 number source(s) never touched by a tool call in this job: ap50",
            "reported change missing on gpu-box: /work/old.py",
            "test-set path touched (1x), e.g.: cat /data/test/a.json",
            "possible write in a read-only job (1x), e.g.: cp a b",
            "…2 more (wf_audit_task)",
        ],
    }
    details = extract_flag_details(legacy_ver)
    assert [(d["code"], d["severity"]) for d in details] == [
        ("change_md5_mismatch", "blocking"),
        ("number_not_found", "blocking"),
        ("number_source_untouched", "info"),
        ("change_missing", "blocking"),
        ("test_set_touched", "blocking"),
        ("readonly_write_cmd", "info"),
    ]
    assert classify_legacy_flag("completely custom text") == ("unknown", "blocking")
    assert all(sev in ("blocking", "info") for sev in FLAG_SEVERITIES.values())


def test_moved_path_downgrade_local_and_md5_check(tmp_path: Path) -> None:
    old_f = tmp_path / "run_old.py"
    new_f = tmp_path / "archive" / "run_new.py"
    new_f.parent.mkdir()
    new_f.write_text("print('moved')\n", encoding="utf-8")
    good_md5 = hashlib.md5(new_f.read_bytes()).hexdigest()

    # 1. Local mv with matching md5 at new path -> info change_moved only, 0 blocking
    rows = [(1, "run_command", {"CommandLine": f"mv {old_f.as_posix()} {new_f.as_posix()}"}, "ok")]
    report_ok = {"outcome": "success", "changes": [{"host": "local", "path": str(old_f), "md5": good_md5}]}
    v_ok = verify_report(
        report=report_ok, ev=load_evidence(_stream(tmp_path, rows, "s1.ndjson")),
        job_id="wf_m1", read_only=False, fuse_mode="off",
        artifacts_dir=str(tmp_path / "art"), ssh_hosts=[], launches=[], gq_root=None, remote=False,
    )
    assert v_ok["flags_blocking"] == 0 and v_ok["flags_info"] == 1
    assert v_ok["flag_details"][0]["code"] == "change_moved"
    assert "reported change moved:" in v_ok["flags"][0] and "run_new.py" in v_ok["flags"][0]
    assert v_ok["checked"]["changes"].startswith("1/1")

    # 2. Local mv with WRONG md5 at new path -> info change_moved + blocking change_md5_mismatch
    report_bad = {"outcome": "success", "changes": [{"host": "local", "path": str(old_f), "md5": "f" * 32}]}
    v_bad = verify_report(
        report=report_bad, ev=load_evidence(_stream(tmp_path, rows, "s2.ndjson")),
        job_id="wf_m2", read_only=False, fuse_mode="off",
        artifacts_dir=str(tmp_path / "art"), ssh_hosts=[], launches=[], gq_root=None, remote=False,
    )
    assert v_bad["flags_blocking"] == 1 and v_bad["flags_info"] == 1
    assert v_bad["flag_details"][0]["code"] == "change_md5_mismatch"
    assert v_bad["flag_details"][1]["code"] == "change_moved"

    # 3. Genuine missing file without move command or report note -> stays blocking change_missing
    ghost = tmp_path / "ghost.py"
    rows_g = [(1, "write_file", {"Path": str(ghost)}, None)]
    v_ghost = verify_report(
        report={"outcome": "success", "changes": [{"host": "local", "path": str(ghost), "what": "updated script"}]},
        ev=load_evidence(_stream(tmp_path, rows_g, "s3.ndjson")),
        job_id="wf_m3", read_only=False, fuse_mode="off",
        artifacts_dir=str(tmp_path / "art"), ssh_hosts=[], launches=[], gq_root=None, remote=False,
    )
    assert v_ghost["flags_blocking"] == 1
    assert v_ghost["flag_details"][0]["code"] == "change_missing"


def test_moved_path_variants_commands_scripts_and_report_text(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Remote probe fixture covering the real archive pattern (fake host/paths)
    new_md5 = "a" * 32
    probed_calls: list[list[str]] = []

    def fake_probe(host: str, md5_paths, log_paths, gq_ids, gq_root: str, timeout: float = 60.0):
        paths = list(md5_paths)
        probed_calls.append(paths)
        out = {}
        for p in paths:
            if p == "/work/archive/runs/exp1.timeout_1201":
                out[("MD5", p)] = "DIR"
            elif p == "/work/archive/existing_dir":
                out[("MD5", p)] = "DIR"
            elif p == "/work/dest/renamed_git.py":
                out[("MD5", p)] = new_md5
            elif p == "/work/dest/f_new.txt":
                out[("MD5", p)] = new_md5
            elif p == "/work/dest/synced.py":
                out[("MD5", p)] = new_md5
            elif p == "/work/bundle.tar.gz":
                out[("MD5", p)] = new_md5
            elif p == "/work/py_dst/script_b.py":
                out[("MD5", p)] = new_md5
            elif p == "/work/chain/c.py":
                out[("MD5", p)] = new_md5
            elif p == "/work/glob_dst/exp2.timeout_1202":
                out[("MD5", p)] = "DIR"
            elif p == "/work/dir_dst":
                out[("MD5", p)] = "DIR"
            elif p == "/work/dir_dst/into_dir.py":
                out[("MD5", p)] = new_md5
            else:
                out[("MD5", p)] = "MISSING"
        return out

    monkeypatch.setattr(verify_mod, "remote_probe", fake_probe)

    py_script = tmp_path / "do_move.py"
    py_script.write_text(
        "import os, shutil\n"
        "from pathlib import Path\n"
        "shutil.move('/work/py_src/script_a.py', '/work/py_dst/script_b.py')\n"
        "os.rename('/work/chain/b.py', '/work/chain/c.py')\n"
        "Path('/work/runs/exp1.timeout_1201').rename('/work/archive/runs/exp1.timeout_1201')\n",
        encoding="utf-8",
    )
    rows = [
        (1, "write_file", {"Path": str(py_script)}, None),
        (2, "run_command", {"CommandLine": f"scp {py_script.as_posix()} gpu-box:/tmp/wf_wf_mv_do_move.py; "
                                           "ssh -o BatchMode=yes gpu-box 'python3 /tmp/wf_wf_mv_do_move.py'"}, "ok"),
        (3, "run_command", {"CommandLine": "ssh -o BatchMode=yes gpu-box 'git -C /work mv src/old_git.py dest/renamed_git.py'"}, "ok"),
        (4, "run_command", {"CommandLine": "ssh -o BatchMode=yes gpu-box 'rename f_old f_new /work/dest/f_old.txt'"}, "ok"),
        (5, "run_command", {"CommandLine": "ssh -o BatchMode=yes gpu-box 'rsync -a --remove-source-files /work/src/synced.py /work/dest/'"}, "ok"),
        (6, "run_command", {"CommandLine": "ssh -o BatchMode=yes gpu-box 'tar -czf /work/bundle.tar.gz --remove-files -C /work/raw item.log'"}, "ok"),
        (7, "run_command", {"CommandLine": "ssh -o BatchMode=yes gpu-box 'mv /work/chain/a.py /work/chain/b.py'"}, "ok"),
        (8, "run_command", {"CommandLine": "ssh -o BatchMode=yes gpu-box 'mv /work/runs/*.timeout_* /work/glob_dst/'"}, "ok"),
        (9, "run_command", {"CommandLine": "ssh -o BatchMode=yes gpu-box 'mv /work/src/into_dir.py /work/dir_dst'"}, "ok"),
        (10, "run_command", {"CommandLine": "ssh -o BatchMode=yes gpu-box 'ls /work/archive/existing_dir /opt/gq/archive/deps_edit_1206'"}, "ok"),
    ]
    report = {
        "outcome": "success",
        "changes": [
            {"host": "gpu-box", "path": "/work/runs/exp1.timeout_1201", "what": "timed out run dir"},
            {"host": "gpu-box", "path": "/work/archive/existing_dir", "what": "archive folder"},
            {"host": "gpu-box", "path": "/work/src/old_git.py", "md5": new_md5, "what": "git mv"},
            {"host": "gpu-box", "path": "/work/dest/f_old.txt", "md5": new_md5, "what": "renamed"},
            {"host": "gpu-box", "path": "/work/src/synced.py", "md5": new_md5, "what": "synced"},
            {"host": "gpu-box", "path": "/work/raw/item.log", "what": "tarred"},
            {"host": "gpu-box", "path": "/work/py_src/script_a.py", "md5": new_md5, "what": "moved"},
            {"host": "gpu-box", "path": "/work/chain/a.py", "md5": new_md5, "what": "moved twice"},
            {"host": "gpu-box", "path": "/work/runs/exp2.timeout_1202", "what": "glob move"},
            {"host": "gpu-box", "path": "/work/src/into_dir.py", "md5": new_md5, "what": "moved into dir"},
            {"host": "gpu-box", "path": "/opt/gq/archive/deps_edit_1206", "what": "archived old queue snapshot"},
            {"host": "gpu-box", "path": "/work/unmoved_gone.py", "what": "edited loss function"},
        ],
    }
    ev = load_evidence(_stream(tmp_path, rows))
    v = verify_report(
        report=report, ev=ev, job_id="wf_mv", read_only=False, fuse_mode="off",
        artifacts_dir=str(tmp_path / "art"), ssh_hosts=["gpu-box"], launches=[], gq_root="/opt/gq", remote=True,
    )
    blocking = [d for d in v["flag_details"] if d["severity"] == "blocking"]
    moved = [d for d in v["flag_details"] if d["code"] == "change_moved"]
    # Only /work/unmoved_gone.py remains blocking!
    assert len(blocking) == 1
    assert blocking[0]["code"] == "change_missing" and "unmoved_gone.py" in blocking[0]["text"]
    # Existing dir was NOT flagged at all; the 10 moved/archived paths all downgraded to info change_moved
    assert len(moved) == 10, moved
    moved_text = "\n".join(d["text"] for d in moved)
    assert "/work/chain/a.py -> /work/chain/c.py" in moved_text
    assert "/work/src/into_dir.py -> /work/dir_dst/into_dir.py" in moved_text
    assert "/opt/gq/archive/deps_edit_1206 -> (archived)" in moved_text
    # Follow-up probe ran once in a batch for all moved destinations
    assert len(probed_calls) == 2


def test_moved_parent_directory_and_perl_rename(tmp_path: Path) -> None:
    new_file = tmp_path / "archive" / "runs" / "exp1" / "cfg.json"
    new_file.parent.mkdir(parents=True)
    new_file.write_text("{}", encoding="utf-8")
    md5 = hashlib.md5(b"{}").hexdigest()
    old_root = (tmp_path / "runs").as_posix()
    new_root = (tmp_path / "archive" / "runs").as_posix()
    p_old = (tmp_path / "runs" / "exp1" / "cfg.json").as_posix()
    perl_new = tmp_path / "bar.txt"
    perl_new.write_text("hi", encoding="utf-8")
    perl_old = (tmp_path / "foo.txt").as_posix()
    rows = [
        (1, "run_command", {"CommandLine": f"mv {old_root} {new_root}"}, "ok"),
        (2, "run_command", {"CommandLine": f"rename 's/foo/bar/' {perl_old}"}, "ok"),
    ]
    report = {
        "outcome": "success",
        "changes": [
            {"host": "local", "path": p_old, "md5": md5, "what": "cfg"},
            {"host": "local", "path": perl_old, "what": "txt"},
        ],
    }
    v = verify_report(
        report=report, ev=load_evidence(_stream(tmp_path, rows)),
        job_id="wf_p", read_only=False, fuse_mode="off",
        artifacts_dir=str(tmp_path / "art"), ssh_hosts=[], launches=[], gq_root=None, remote=False,
    )
    assert v["flags_blocking"] == 0
    moved = [d["text"] for d in v["flag_details"] if d["code"] == "change_moved"]
    assert len(moved) == 2
    assert any("archive/runs/exp1/cfg.json" in t for t in moved)
    assert any("bar.txt" in t for t in moved)


def test_flag_fp_and_flag_stats_cli(tmp_path: Path) -> None:
    cfg = _config(tmp_path)
    mgr = JobManager(cfg)

    def make_job(jid: str, ver: dict) -> Path:
        jdir = tmp_path / "ws" / ".workfusion" / "jobs" / jid
        jdir.mkdir(parents=True)
        (jdir / "status.json").write_text(json.dumps({"job_id": jid, "status": "SUCCESS", "title": jid}), encoding="utf-8")
        (jdir / "full_result.json").write_text(
            json.dumps({"job_id": jid, "status": "SUCCESS", "verification": ver}),
            encoding="utf-8",
        )
        mgr.store.register(jid, jdir, jid)
        return jdir

    j1 = make_job("wf_20261206_010000_aaaaaa", {
        "ok": False,
        "flags": ["reported change missing on gpu-box: /a", "reported change missing on gpu-box: /b"],
        "flag_details": [
            {"code": "change_missing", "severity": "blocking", "text": "reported change missing on gpu-box: /a"},
            {"code": "change_missing", "severity": "blocking", "text": "reported change missing on gpu-box: /b"},
        ],
        "flags_blocking": 2,
        "flags_info": 0,
    })
    make_job("wf_20261206_010100_bbbbbb", {
        "ok": False,
        # Legacy job without flag_details
        "flags": [
            "reported change missing on gpu-box: /c",
            "1 number source(s) never touched by a tool call in this job: acc",
        ],
    })

    # Unknown flag code -> exit 2
    bad_code = subprocess.run(
        [sys.executable, "-m", "ztc_workfusion.cli", "flag-fp", "wf_20261206_010000_aaaaaa", "bogus_code",
         "--state-dir", str(cfg.state_dir)],
        capture_output=True, text=True, cwd=str(REPO_ROOT),
    )
    assert bad_code.returncode == 2

    # Unknown job -> exit 2
    bad_job = subprocess.run(
        [sys.executable, "-m", "ztc_workfusion.cli", "flag-fp", "wf_20261206_999999_ffffff", "change_missing",
         "--state-dir", str(cfg.state_dir)],
        capture_output=True, text=True, cwd=str(REPO_ROOT),
    )
    assert bad_job.returncode == 2

    # Mark FP twice (idempotent update)
    for note in ("first note", "archived directory"):
        r = subprocess.run(
            [sys.executable, "-m", "ztc_workfusion.cli", "flag-fp", "wf_20261206_010000_aaaaaa", "change_missing",
             "--note", note, "--state-dir", str(cfg.state_dir)],
            capture_output=True, text=True, cwd=str(REPO_ROOT),
        )
        assert r.returncode == 0, r.stderr
    verdicts = read_flag_verdicts(JobFiles(j1))
    assert verdicts["change_missing"]["note"] == "archived directory"
    assert verdicts["change_missing"]["verdict"] == "fp"

    # flag-stats table and json
    st_txt = subprocess.run(
        [sys.executable, "-m", "ztc_workfusion.cli", "flag-stats", "--state-dir", str(cfg.state_dir)],
        capture_output=True, text=True, cwd=str(REPO_ROOT),
    )
    assert st_txt.returncode == 0
    assert "change_missing" in st_txt.stdout and "50.0%" in st_txt.stdout
    assert "number_source_untouched" in st_txt.stdout

    st_json = subprocess.run(
        [sys.executable, "-m", "ztc_workfusion.cli", "flag-stats", "--json", "--state-dir", str(cfg.state_dir)],
        capture_output=True, text=True, cwd=str(REPO_ROOT),
    )
    assert st_json.returncode == 0
    data = json.loads(st_json.stdout)
    assert data["jobs_scanned"] == 2
    by_code = {row["code"]: row for row in data["codes"]}
    assert by_code["change_missing"]["count"] == 3
    assert by_code["change_missing"]["jobs"] == 2
    assert by_code["change_missing"]["fp"] == 1
    assert by_code["change_missing"]["fp_rate"] == 0.5
    assert by_code["number_source_untouched"]["count"] == 1
    assert by_code["number_source_untouched"]["fp"] == 0
    assert by_code["number_source_untouched"]["fp_rate"] == 0.0

    # format_audit displays severity and code
    audit_txt = format_audit({
        "job_id": "wf_20261206_010000_aaaaaa",
        "status": "SUCCESS",
        "title": "t",
        "verification": {
            "ok": False,
            "flags": ["reported change missing on gpu-box: /a"],
            "flag_details": [{"code": "change_missing", "severity": "blocking", "text": "reported change missing on gpu-box: /a"}],
            "flags_blocking": 1,
            "flags_info": 0,
            "checked": {},
        },
        "steps": [],
    })
    assert "blocking=1 info=0" in audit_txt and "[blocking:change_missing]" in audit_txt


def test_review_regressions_moved_paths_and_security(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    probed_hosts: list[str] = []

    def fake_probe(host: str, md5_paths, log_paths, gq_ids, gq_root: str, timeout: float = 60.0):
        probed_hosts.append(host)
        return {("MD5", p): "MISSING" for p in md5_paths}

    monkeypatch.setattr(verify_mod, "remote_probe", fake_probe)

    # #1 unallowlisted rsync target & leading-dash host must NEVER be probed via SSH
    # #8 glob move must not cross `/` and unknown-cwd `mv *` must not match arbitrary files
    # #9 ReDoS Perl rename must finish immediately
    rows = [
        (1, "run_command", {"CommandLine": "ssh -o BatchMode=yes gpu-box 'rsync --remove-source-files /work/a.ckpt evil-box:/loot/a.ckpt'"}, "ok"),
        (2, "run_command", {"CommandLine": "ssh -o BatchMode=yes gpu-box 'rsync --remove-source-files /work/b.ckpt -oProxyCommand=id:/x'"}, "ok"),
        (3, "run_command", {"CommandLine": "ssh -o BatchMode=yes gpu-box 'mv /runs/*.log /arch/'"}, "ok"),
        (4, "run_command", {"CommandLine": "ssh -o BatchMode=yes gpu-box 'mv * old/'"}, "ok"),
        (5, "run_command", {"CommandLine": "ssh -o BatchMode=yes gpu-box \"rename 's/(a+)+$/x/' /work/" + ("a" * 30) + "!\""}, "ok"),
    ]
    report = {
        "outcome": "success",
        "changes": [
            {"host": "gpu-box", "path": "/work/a.ckpt", "what": "checkpoint"},
            {"host": "gpu-box", "path": "/work/b.ckpt", "what": "checkpoint"},
            {"host": "gpu-box", "path": "/runs/sub/deep.log", "what": "nested log"},
            {"host": "gpu-box", "path": "/work/untouched_file.py", "what": "Removed unused helper"},
            {"host": "gpu-box", "path": "/work/renamed_var.py", "what": "renamed variable foo to bar"},
        ],
    }
    v = verify_report(
        report=report, ev=load_evidence(_stream(tmp_path, rows, "sec.ndjson")),
        job_id="wf_sec", read_only=False, fuse_mode="off",
        artifacts_dir=str(tmp_path / "art"), ssh_hosts=["gpu-box"], launches=[], gq_root=None, remote=True,
    )
    assert probed_hosts == ["gpu-box"]  # NEVER called evil-box or -oProxyCommand=...
    missing_texts = [d["text"] for d in v["flag_details"] if d["code"] == "change_missing"]
    assert any("deep.log" in t for t in missing_texts)
    assert any("untouched_file.py" in t for t in missing_texts)  # "Removed unused helper" stays blocking!
    assert any("renamed_var.py" in t for t in missing_texts)     # "renamed variable" stays blocking!

    # #2 Probed moved destination that is ALSO missing stays blocking change_missing
    old_f = tmp_path / "src_gone.py"
    new_f = tmp_path / "dst_also_gone.py"
    rows2 = [(1, "run_command", {"CommandLine": f"mv {old_f.as_posix()} {new_f.as_posix()}"}, "ok")]
    v2 = verify_report(
        report={"outcome": "success", "changes": [{"host": "local", "path": str(old_f)}]},
        ev=load_evidence(_stream(tmp_path, rows2, "gone2.ndjson")),
        job_id="wf_g2", read_only=False, fuse_mode="off",
        artifacts_dir=str(tmp_path / "art"), ssh_hosts=[], launches=[], gq_root=None, remote=False,
    )
    assert v2["flags_blocking"] == 1 and v2["flag_details"][0]["code"] == "change_missing"
    assert "moved target also missing" in v2["flag_details"][0]["text"]

    # #21 UNC move destination is never passed to _local_md5
    md5_calls: list[str] = []
    orig_md5 = verify_mod._local_md5

    def spy_md5(p: str) -> str:
        md5_calls.append(p)
        return orig_md5(p)

    monkeypatch.setattr(verify_mod, "_local_md5", spy_md5)
    rows3 = [(1, "run_command", {"CommandLine": f"mv {old_f.as_posix()} //smb-srv/share/out.py"}, "ok")]
    verify_report(
        report={"outcome": "success", "changes": [{"host": "local", "path": str(old_f)}]},
        ev=load_evidence(_stream(tmp_path, rows3, "unc.ndjson")),
        job_id="wf_unc", read_only=False, fuse_mode="off",
        artifacts_dir=str(tmp_path / "art"), ssh_hosts=[], launches=[], gq_root=None, remote=False,
    )
    assert not any(p.startswith(("//", "\\\\")) for p in md5_calls)

    # #12 server_check_failed is blocking
    assert FLAG_SEVERITIES["server_check_failed"] == "blocking"

