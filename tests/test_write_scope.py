"""Tests for Feature 1: write scope leases (parsing, overlap matrix, submit refusal/override, verification)."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import pytest

from ztc_workfusion.job_manager import JobManager
from ztc_workfusion.jobstore import JobFiles, read_status
from ztc_workfusion.scope import (
    entries_overlap,
    normalize_write_scope,
    parse_scope_entry,
    path_in_scope,
)
from ztc_workfusion.server import create_server
from ztc_workfusion.verify import load_evidence, verify_report

from test_workfusion import _config, _wait


def _ov(a: str, b: str, ws: str = "D:/ws") -> bool:
    return entries_overlap(parse_scope_entry(a, workspace_dir=ws), parse_scope_entry(b, workspace_dir=ws))


@pytest.mark.parametrize(
    "a,b,expect",
    [
        # Local Windows normalization (case-insensitive, backslash vs slash)
        (r"D:\Repo\Src", "d:/repo/src", True),
        (r"D:\Repo\Src", "d:/repo/src/model.py", True),
        ("d:/repo/src/model.py", r"D:\REPO\SRC\\", True),
        ("D:/repo/src", "D:/repo/src2", False),
        ("D:/repo/src/a.py", "D:/repo/src/a.py.bak", False),
        ("C:/repo/src", "D:/repo/src", False),
        ("D:/", "D:/anything/deep.py", True),
        ("src/module", "D:/ws/src/module/file.py", True),
        ("src/a/../b", "D:/ws/src/b/x.py", True),
        (r"\\filesrv\share\proj", "//FILESRV/SHARE/proj/sub", True),
        (r"\\filesrv\share1\proj", r"\\filesrv\share2\proj", False),
        # Host-qualified remote paths
        ("gpu-box:/data/exp1", "gpu-box:/data/exp1/ckpt", True),
        ("GPU-BOX:/data/exp1", "gpu-box:/data/exp1/ckpt", True),
        ("gpu-box:/data/exp1", "gpu-box:/data/exp10", False),
        ("gpu-box:/data/Exp1", "gpu-box:/data/exp1", False),  # remote POSIX case-sensitive
        ("gpu-box:/data/exp1", "other-box:/data/exp1", False),
        ("gpu-box:/data/exp1", "D:/data/exp1", False),
        ("gpu-box:/", "gpu-box:/var/log/a.log", True),
        ("gpu-box:~/exp1", "gpu-box:~/exp1/out", True),
        ("gpu-box:~/exp1", "gpu-box:/home/u/exp1", True),     # ~ may alias /home/u
        ("gpu-box:~/exp1", "gpu-box:/home/u/exp2", False),
        ("gpu-box:~/exp1", "gpu-box:/mnt/data/exp1", False),
        ("gpu-box:~/exp1", "gpu-box:/", True),
        # Globs: *, ?, **
        ("D:/ws/src/*.py", "D:/ws/src/train.py", True),
        ("D:/ws/src/*.py", "D:/ws/src/config.json", False),
        ("D:/ws/src/*.py", "D:/ws/src/*.json", False),
        ("D:/ws/src/train_*", "D:/ws/src/*_v2.py", True),
        ("D:/ws/src/a*b", "D:/ws/src/a*c", False),
        ("D:/ws/src/exp_?", "D:/ws/src/exp_1", True),
        ("D:/ws/src/exp_?", "D:/ws/src/exp_12", False),
        ("D:/ws/src/*.py", "D:/ws/src/sub/train.py", False),
        ("D:/ws/runs/exp_*", "D:/ws/runs/exp_1/ckpt/last.pt", True),
        ("gpu-box:/data/*", "gpu-box:/data/sub/file.pt", True),
        ("D:/ws/**/*.py", "D:/ws/a/b/train.py", True),
        ("D:/ws/**/*.py", "D:/ws/train.py", True),
        ("D:/ws/**/*.py", "D:/ws/a/b/cfg.json", True),        # literal leaf kept conservative
        ("D:/ws/**/*.py", "D:/ws/**/*.json", False),          # both wildcard file leaves
        ("D:/ws/**/*.py", "D:/ws/a/b", True),
        ("D:/ws/pkg.dir/", "D:/ws/pkg.dir/*.py", True),
        ("D:/runs/exp.backup", "D:/runs/*/ckpt", True),       # dotted directory name
        ("D:/ws/repo.git", "D:/ws/*/HEAD", True),
        ("D:/ws/v1.0", "D:/ws/**/*.py", True),
        ("D:/ws/foo.py", "D:/ws/foo.py/*", True),             # literal leaf kept conservative
        ("D:/ws/foo.py", "D:/ws/foo.py/sub", True),  # non-glob exact prefix
    ],
)
def test_scope_overlap_matrix(a: str, b: str, expect: bool) -> None:
    assert _ov(a, b) is expect, (a, b)
    assert _ov(b, a) is expect, (b, a)  # symmetry


def test_scope_validation_errors() -> None:
    with pytest.raises(ValueError, match="list of path strings"):
        normalize_write_scope("D:/ws/src", read_only=False)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-empty"):
        normalize_write_scope(["   "], read_only=False)
    with pytest.raises(ValueError, match="host:/abs/path"):
        normalize_write_scope(["gpu-box:rel/path"], read_only=False, job_hosts=["gpu-box"])
    with pytest.raises(ValueError, match="not allowed"):
        normalize_write_scope(["evil-box:/data"], read_only=False, job_hosts=["gpu-box"])
    with pytest.raises(ValueError, match="not allowed"):
        normalize_write_scope(["gpu-box:/data"], read_only=False, job_hosts=[])
    with pytest.raises(ValueError, match="absolute"):
        parse_scope_entry("C:relative.py")
    with pytest.raises(ValueError, match="Ambiguous"):
        parse_scope_entry("D:/ws/*/../other")
    with pytest.raises(ValueError, match="read_only=True"):
        normalize_write_scope(["D:/ws/src"], read_only=True)
    with pytest.raises(ValueError, match="Invalid remote"):
        parse_scope_entry("-evil:/data")
    # Long glob segment never causes RecursionError (iterative DP + cap)
    assert _ov("D:/ws/" + "a*" * 200 + "b", "D:/ws/" + "a*" * 200 + "c") is True
    assert _ov("D:/ws/" + "a*" * 80 + "b", "D:/ws/" + "a*" * 80 + "c") is False
    # Dotted directory containment under wildcard
    model_best = [parse_scope_entry("gpu-box:/data/*/model.best")]
    assert path_in_scope("gpu-box", "/data/a/model.best/w.bin", model_best) is True
    # MSYS/Git-Bash drive path normalization on Windows
    import os
    if os.name == "nt":
        assert _ov("/d/ws/src", r"D:\ws\src\a.py") is True
        assert _ov("/cygdrive/d/ws/src", "D:/ws/src/a.py") is True
    assert normalize_write_scope(None, read_only=True) == []
    assert normalize_write_scope([], read_only=True) == []
    assert normalize_write_scope(None, read_only=False) is None
    assert normalize_write_scope([], read_only=False) is None


def test_path_in_scope_containment() -> None:
    entries = [
        parse_scope_entry(r"D:\ws\src"),
        parse_scope_entry("D:/ws/cfg/*.yaml"),
        parse_scope_entry("gpu-box:/work/exp_*"),
    ]
    assert path_in_scope("local", "d:/ws/src/sub/a.py", entries) is True
    assert path_in_scope("local", "d:/ws/src2/a.py", entries) is False
    assert path_in_scope("local", "d:/ws/cfg/train.yaml", entries) is True
    assert path_in_scope("local", "d:/ws/cfg/sub/train.yaml", entries) is False
    assert path_in_scope("local", "d:/ws/cfg/train.json", entries) is False
    assert path_in_scope("local", "d:/ws/cfg/x.yaml/child.txt", entries) is False
    assert path_in_scope("gpu-box", "/work/exp_1/out/m.json", entries) is True
    assert path_in_scope("gpu-box", "/work/other/m.json", entries) is False
    assert path_in_scope("other-box", "/work/exp_1/m.json", entries) is False
    assert path_in_scope("gpu-box", "relative.txt", entries) is None


@pytest.mark.asyncio
async def test_submit_scope_refusal_override_and_metadata(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKE_AGY_DELAY", "3.0")
    ws1 = tmp_path / "ws1"
    ws2 = tmp_path / "ws2"
    ws1.mkdir()
    ws2.mkdir()
    shared = tmp_path / "shared"
    shared.mkdir()
    cfg = _config(tmp_path, default_workspace=str(ws1))
    mcp, mgr = create_server(cfg)

    # MCP tool schema exposes write_scope & allow_scope_overlap
    tools = await mcp.list_tools()
    submit_tool = next(t for t in tools if t.name == "wf_submit_task")
    props = submit_tool.input_schema.get("properties", {})
    assert "write_scope" in props and "allow_scope_overlap" in props

    # Unscoped write job receives a warning
    unscoped = await mgr.submit_task("No scope job", "do stuff", fuse_review="off")
    assert any("write_scope" in w for w in unscoped.get("warnings") or [])
    assert "write_scope" not in unscoped

    # Read-only job gets empty scope and NO write_scope warning
    ro = await mgr.submit_task("RO job", "inspect", read_only=True, fuse_review="off")
    assert ro["write_scope"] == []
    assert not any("write_scope" in w for w in ro.get("warnings") or [])
    ro_prompt = (Path(ro["job_dir"]) / "prompt.md").read_text(encoding="utf-8")
    assert "READ-ONLY" in ro_prompt

    # Scoped write job in ws1
    scope1 = [str(shared / "module"), "gpu-host:/work/exp_a"]
    s1 = await mgr.submit_task("First writer", "edit module", workspace_dir=str(ws1),
                               write_scope=scope1, fuse_review="off")
    assert len(s1["write_scope"]) == 2
    assert not any("write_scope" in w for w in s1.get("warnings") or [])
    p1 = (Path(s1["job_dir"]) / "prompt.md").read_text(encoding="utf-8")
    assert "You may create/modify/delete files only inside:" in p1
    assert "anything else is read-only" in p1
    # Persisted in spec, status, index, poll/snapshot, list_jobs
    f1 = JobFiles(Path(s1["job_dir"]))
    assert json.loads(f1.spec.read_text(encoding="utf-8"))["write_scope"] == s1["write_scope"]
    assert read_status(f1)["write_scope"] == s1["write_scope"]
    assert mgr.store.read_entry(s1["job_id"])["write_scope"] == s1["write_scope"]
    _, snap1 = mgr.snapshot(s1["job_id"])
    assert snap1["write_scope"] == s1["write_scope"]
    listed = {r["job_id"]: r for r in mgr.list_jobs(limit=20)["jobs"]}
    assert listed[s1["job_id"]]["write_scope"] == s1["write_scope"]
    assert listed[ro["job_id"]]["write_scope"] == []

    # Overlapping submit from a DIFFERENT workspace (ws2) is refused with id, title, and entries
    before_ws2 = list((ws2 / ".workfusion" / "jobs").glob("*")) if (ws2 / ".workfusion" / "jobs").exists() else []
    with pytest.raises(ValueError) as exc_info:
        await mgr.submit_task(
            "Conflicting writer", "edit inside module",
            workspace_dir=str(ws2),
            write_scope=[str(shared / "module" / "sub.py")],
            fuse_review="off",
        )
    msg = str(exc_info.value)
    assert s1["job_id"] in msg and "First writer" in msg and "allow_scope_overlap=True" in msg
    after_ws2 = list((ws2 / ".workfusion" / "jobs").glob("*")) if (ws2 / ".workfusion" / "jobs").exists() else []
    assert after_ws2 == before_ws2  # no orphan job dir created

    # Remote glob overlap refused too
    with pytest.raises(ValueError, match=s1["job_id"]):
        await mgr.submit_task(
            "Remote conflict", "touch exp_*",
            workspace_dir=str(ws2),
            write_scope=["gpu-host:/work/exp_*"],
            fuse_review="off",
        )

    # Disjoint scope succeeds
    s_ok = await mgr.submit_task(
        "Disjoint writer", "other module",
        workspace_dir=str(ws2),
        write_scope=[str(shared / "other"), "gpu-host:/work/exp_b"],
        fuse_review="off",
    )

    # Override with allow_scope_overlap=True succeeds
    s_ovr = await mgr.submit_task(
        "Override writer", "same module",
        workspace_dir=str(ws2),
        write_scope=[str(shared / "module" / "sub.py")],
        allow_scope_overlap=True,
        fuse_review="off",
    )

    # Cancel active jobs and verify terminal job no longer blocks
    for j in (unscoped, ro, s1, s_ok, s_ovr):
        await mgr.cancel_task(j["job_id"], reason="test cleanup")
    monkeypatch.setenv("FAKE_AGY_DELAY", "0.0")
    after_term = await mgr.submit_task(
        "After terminal", "reuse scope",
        workspace_dir=str(ws2),
        write_scope=[str(shared / "module")],
        fuse_review="off",
    )
    res_final = await _wait(mgr, after_term["job_id"])
    assert res_final["write_scope"] == after_term["write_scope"]


@pytest.mark.asyncio
async def test_dead_orphan_runner_does_not_hold_scope_lease(tmp_path: Path) -> None:
    cfg = _config(tmp_path)
    mgr = JobManager(cfg)
    old_id = "wf_20261206_000001_dead01"
    jdir = tmp_path / "ws" / ".workfusion" / "jobs" / old_id
    jdir.mkdir(parents=True)
    scope = [(tmp_path / "ws" / "src").as_posix()]
    (jdir / "spec.json").write_text(json.dumps({"job_id": old_id, "task_title": "Crashed", "write_scope": scope}), encoding="utf-8")
    (jdir / "status.json").write_text(json.dumps({
        "job_id": old_id, "status": "RUNNING", "title": "Crashed",
        "created_at": time.time() - 500, "runner_started_at": time.time() - 499,
        "write_scope": scope,
    }), encoding="utf-8")
    mgr.store.register(old_id, jdir, "Crashed", write_scope=scope)

    sub = await mgr.submit_task("Fresh job", "take scope", write_scope=scope, fuse_review="off")
    assert read_status(JobFiles(jdir))["status"] == "FAILED"
    await _wait(mgr, sub["job_id"])


def test_verify_write_scope_enforcement(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    inside = ws / "src"
    outside = ws / "other"
    art = ws / ".workfusion" / "jobs" / "wf_sc" / "artifacts"
    for d in (inside, outside, art):
        d.mkdir(parents=True)
    ok_file = inside / "a.py"
    ok_file.write_text("x = 1\n", encoding="utf-8")
    bad_file = outside / "b.py"
    bad_file.write_text("y = 2\n", encoding="utf-8")
    ok_md5 = hashlib.md5(ok_file.read_bytes()).hexdigest()
    script_ok = art / "helper.sh"
    script_ok.write_text("#!/bin/bash\ntouch /work/allowed/ok.txt\n", encoding="utf-8")
    script_bad = art / "sneaky.py"
    script_bad.write_text("open('/work/forbidden/out.txt', 'w').write('x')\n", encoding="utf-8")

    def mk_stream(rows: list[tuple], name: str) -> Path:
        evs = [{
            "event": "step_update",
            "step_update": {
                "step_index": i, "state": "DONE", "step_type": "tool",
                "tool_name": t, "tool_info": {"name": t, "parameters": p, "output": o},
            },
        } for i, t, p, o in rows]
        sp = tmp_path / name
        sp.write_text("\n".join(json.dumps(e) for e in evs) + "\n", encoding="utf-8")
        return sp

    scope = [str(inside), "gpu-box:/work/allowed"]

    # Clean run: writes in scope, in artifacts dir, in remote /tmp/wf_<job_id>_*, reads outside scope
    clean_rows = [
        (1, "write_file", {"Path": str(ok_file)}, None),
        (2, "write_file", {"Path": str(script_ok)}, None),
        (3, "run_command", {"CommandLine": f"cp {bad_file.as_posix()} {(inside / 'copy.py').as_posix()}"}, "ok"),
        (4, "run_command", {"CommandLine": f"scp {script_ok.as_posix()} gpu-box:/tmp/wf_wf_sc_helper.sh; "
                                           "ssh -o BatchMode=yes gpu-box 'bash /tmp/wf_wf_sc_helper.sh'"}, "ok"),
        (5, "run_command", {"CommandLine": f"scp gpu-box:/work/forbidden/read.log {inside.as_posix()}/"}, "ok"),
        (6, "run_command", {"CommandLine": "ssh -o BatchMode=yes gpu-box 'cat /work/forbidden/data.json > /dev/null'"}, "ok"),
    ]
    v_clean = verify_report(
        report={"outcome": "success", "changes": [{"host": "local", "path": str(ok_file), "md5": ok_md5}]},
        ev=load_evidence(mk_stream(clean_rows, "clean.ndjson")),
        job_id="wf_sc", read_only=False, fuse_mode="off",
        artifacts_dir=str(art), ssh_hosts=["gpu-box"], launches=[], gq_root=None,
        remote=False, workspace_dir=str(ws), write_scope=scope,
    )
    assert v_clean["ok"] is True and v_clean["flags_blocking"] == 0, v_clean
    assert v_clean["checked"]["write_scope"]

    # Violating run: change outside scope, write tool outside scope, shell cmd outside scope, remote script outside scope
    bad_rows = [
        (1, "write_file", {"Path": str(bad_file)}, None),
        (2, "write_file", {"Path": str(script_bad)}, None),
        (3, "run_command", {"CommandLine": "ssh -o BatchMode=yes gpu-box 'rm /work/forbidden/old.pt'"}, "ok"),
        (4, "run_command", {"CommandLine": f"scp {script_bad.as_posix()} gpu-box:/tmp/wf_wf_sc_sneaky.py; "
                                           "ssh -o BatchMode=yes gpu-box 'python3 /tmp/wf_wf_sc_sneaky.py'"}, "ok"),
    ]
    v_bad = verify_report(
        report={
            "outcome": "success",
            "changes": [
                {"host": "local", "path": str(bad_file)},
                {"host": "gpu-box", "path": "/work/forbidden/old.pt"},
            ],
        },
        ev=load_evidence(mk_stream(bad_rows, "bad.ndjson")),
        job_id="wf_sc", read_only=False, fuse_mode="off",
        artifacts_dir=str(art), ssh_hosts=["gpu-box"], launches=[], gq_root=None,
        remote=False, workspace_dir=str(ws), write_scope=scope,
    )
    assert v_bad["ok"] is False
    codes = [d["code"] for d in v_bad["flag_details"]]
    assert "change_outside_scope" in codes
    assert "write_outside_scope" in codes
    for d in v_bad["flag_details"]:
        if d["code"] in ("change_outside_scope", "write_outside_scope"):
            assert d["severity"] == "blocking"
    assert any("sneaky.py" in d["text"] for d in v_bad["flag_details"])
    assert any("rm /work/forbidden/old.pt" in d["text"] for d in v_bad["flag_details"])

    # Local-only scope catches relative remote write on an unscoped host
    local_only_rows = [
        (1, "run_command", {"CommandLine": "ssh -o BatchMode=yes gpu-box 'rm relative_file.txt'"}, "ok"),
    ]
    v_unscoped_host = verify_report(
        report={"outcome": "success"},
        ev=load_evidence(mk_stream(local_only_rows, "unscoped_host.ndjson")),
        job_id="wf_sc", read_only=False, fuse_mode="off",
        artifacts_dir=str(art), ssh_hosts=["gpu-box"], launches=[], gq_root=None,
        remote=False, workspace_dir=str(ws), write_scope=[str(inside)],
    )
    assert v_unscoped_host["flags_blocking"] == 1
    assert v_unscoped_host["flag_details"][0]["code"] == "write_outside_scope"

    # #3 str.replace / df.rename must NOT falsely trigger write_outside_scope; Path var.rename MUST trigger
    benign_py = art / "benign.py"
    benign_py.write_text(
        's = "a\\\\b"\n'
        't = s.replace("\\\\", "/")\n'
        'u = "hello,world".replace(",", " ")\n'
        'class DF:\n'
        '    def rename(self, x): return x\n'
        'DF().rename("col")\n',
        encoding="utf-8",
    )
    v_benign = verify_report(
        report={"outcome": "success"},
        ev=load_evidence(mk_stream([
            (1, "write_file", {"Path": str(benign_py)}, None),
            (2, "run_command", {"CommandLine": f"python {benign_py.as_posix()}"}, "ok"),
        ], "benign.ndjson")),
        job_id="wf_sc", read_only=False, fuse_mode="off",
        artifacts_dir=str(art), ssh_hosts=["gpu-box"], launches=[], gq_root=None,
        remote=False, workspace_dir=str(ws), write_scope=scope,
    )
    assert v_benign["ok"] is True and v_benign["flags_blocking"] == 0, v_benign

    pathvar_py = art / "pathvar.py"
    pathvar_py.write_text(
        "from pathlib import Path\np = Path('/work/forbidden/a.txt')\np.rename('/work/forbidden/b.txt')\n",
        encoding="utf-8",
    )
    v_pv = verify_report(
        report={"outcome": "success"},
        ev=load_evidence(mk_stream([
            (1, "write_file", {"Path": str(pathvar_py)}, None),
            (2, "run_command", {"CommandLine": f"scp {pathvar_py.as_posix()} gpu-box:/tmp/wf_wf_sc_pathvar.py; "
                                               "ssh -o BatchMode=yes gpu-box 'python3 /tmp/wf_wf_sc_pathvar.py'"}, "ok"),
        ], "pv.ndjson")),
        job_id="wf_sc", read_only=False, fuse_mode="off",
        artifacts_dir=str(art), ssh_hosts=["gpu-box"], launches=[], gq_root=None,
        remote=False, workspace_dir=str(ws), write_scope=scope,
    )
    assert v_pv["flags_blocking"] == 1 and v_pv["flag_details"][0]["code"] == "write_outside_scope"

    # #4 `rm -r <path>` must be caught (previously `-r` ate the path argument!)
    # #6 `$HOME`-relative remote write when host scope is `/work/allowed` must be caught
    # #18 `/tmp/wf_<id>_x/../../etc/passwd` traversal must NOT bypass scratch check
    for tag, cmd in (
        ("rm_r", "ssh -o BatchMode=yes gpu-box 'rm -r /work/forbidden/dir'"),
        ("home_rel", "ssh -o BatchMode=yes gpu-box 'rm -rf outputs/old'"),
        ("trav", "ssh -o BatchMode=yes gpu-box 'touch /tmp/wf_wf_sc_x/../../work/forbidden/pwn'"),
    ):
        vr = verify_report(
            report={"outcome": "success"},
            ev=load_evidence(mk_stream([(1, "run_command", {"CommandLine": cmd}, "ok")], f"{tag}.ndjson")),
            job_id="wf_sc", read_only=False, fuse_mode="off",
            artifacts_dir=str(art), ssh_hosts=["gpu-box"], launches=[], gq_root=None,
            remote=False, workspace_dir=str(ws), write_scope=scope,
        )
        assert vr["flags_blocking"] >= 1 and any(d["code"] == "write_outside_scope" for d in vr["flag_details"]), (tag, vr)

