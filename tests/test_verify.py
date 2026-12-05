"""Supervisor cross-checks (verify.py), fuse-call detection and the audit view. Zero quota, no ssh."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from ztc_workfusion.agy_runner import StreamTracker, is_fuse_tool
from ztc_workfusion.job_manager import JobManager
from ztc_workfusion.process_utils import truncate_json_payload, utf8_size
from ztc_workfusion.verify import (format_audit, load_evidence, number_evidence, source_seen, value_seen,
                                     verify_report)

from test_workfusion import REPO_ROOT, _config, _wait


def _tool_events(rows: list[tuple]) -> list[dict]:
    """rows: (step_index, tool_name, params, output)"""
    out = []
    for idx, name, params, output in rows:
        info = {"name": name, "parameters": params, "output": output}
        out.append({"event": "step_update", "step_update": {"step_index": idx, "state": "DONE", "step_type": "tool",
                                                            "tool_name": name, "tool_info": info}})
    return out


def _stream(tmp_path: Path, rows: list[tuple]) -> Path:
    p = tmp_path / "stream.ndjson"
    p.write_text("\n".join(json.dumps(e) for e in _tool_events(rows)) + "\n", encoding="utf-8")
    return p


def _verify(tmp_path: Path, rows: list[tuple], report: dict, **kw) -> dict:
    args = dict(job_id="wf_t", read_only=False, fuse_mode="auto", artifacts_dir="D:/ws/.workfusion/jobs/wf_t/artifacts",
                ssh_hosts=["gpu-host"], launches=[], gq_root=None, remote=False)
    args.update(kw)
    return verify_report(report=report, ev=load_evidence(_stream(tmp_path, rows)), **args)


def test_value_and_source_matching() -> None:
    out = 'ap50 0.873, n=1234\n5459MiB | 12.5%'
    assert value_seen("0.873", out) is True
    assert value_seen("0.87", out) is False  # rounding is not "copied exactly"
    assert value_seen("5459 MiB", out) is True and value_seen("12.5 %", out) is True
    assert value_seen("0 %", out) is None  # one digit: not testable
    assert value_seen("123", out) is False  # part of 1234
    assert value_seen("0.5", "x -0.5") is False and value_seen("87", "87.31") is False
    assert value_seen("0.81 / 0.79", "0.81 and 0.70") is False and value_seen("0.81 / 0.70", "0.81 and 0.70")
    assert value_seen("2026-11-30 13:40:12", "time = '2026-11-30 13:40:12'") is True
    assert source_seen("gpu-host:/mnt/x/res.json (key ap50)", "cat /mnt/x/res.json") is True
    assert source_seen("gpu-host:/mnt/x/other.json", "cat /mnt/x/res.json") is False
    assert source_seen("nvidia-smi query", "anything") is None


def test_fuse_call_detection() -> None:
    assert is_fuse_tool("call_mcp_tool", {"ServerName": "ztc-fuse", "ToolName": "delegate", "Arguments": "{}"})
    assert not is_fuse_tool("call_mcp_tool", {"ServerName": "ztc-fuse", "ToolName": "delegate_list"})
    assert is_fuse_tool("mcp_ztc-fuse_delegate")
    assert not is_fuse_tool("run_command", {"CommandLine": "echo delegate"})
    assert not is_fuse_tool("call_mcp_tool", {"ServerName": "other", "ToolName": "delegate"})
    tr = StreamTracker(100, 10)
    tr.feed(_tool_events([(3, "call_mcp_tool", {"ServerName": "ztc-fuse", "ToolName": "delegate"}, "review")])[0])
    assert tr.fuse_calls == 1


def test_verify_clean_report_is_ok(tmp_path: Path) -> None:
    f = tmp_path / "train.py"
    f.write_text("print('x')\n", encoding="utf-8")
    md5 = hashlib.md5(f.read_bytes()).hexdigest()
    rows = [(1, "run_command", {"CommandLine": "ssh -o BatchMode=yes gpu-host 'cat /x/res.json'"},
             'Command exited with code 0.\n\nCommand output:\n{"ap50": 0.8734}\n'),
            (2, "call_mcp_tool", {"ServerName": "ztc-fuse", "ToolName": "delegate"}, "1. ok"),
            (3, "write_file", {"Path": str(f)}, None)]
    report = {"outcome": "success", "numbers": [{"name": "ap50", "value": "0.8734", "source": "gpu-host:/x/res.json"}],
              "changes": [{"host": "local", "path": str(f), "md5": md5}],
              "checks": [{"name": "smoke", "result": "pass"}], "fuse_review": {"used": True, "calls": 1}}
    v = _verify(tmp_path, rows, report, fuse_mode="required")
    assert v["ok"] is True and v["flags"] == [], v
    assert v["checked"]["fuse_calls_observed"] == 1 and v["checked"]["changes"].startswith("1/1")


def test_verify_flags_fabrication_md5_fuse_and_outcome(tmp_path: Path) -> None:
    f = tmp_path / "train.py"
    f.write_text("print('x')\n", encoding="utf-8")
    rows = [(1, "run_command", {"CommandLine": "ssh -o BatchMode=yes gpu-host 'cat /x/res.json'"},
             'Command exited with code 0.\n\nCommand output:\n{"ap50": 0.8734, "n": 1234}\n'),
            (2, "write_to_file", {"TargetFile": "D:/ws/.workfusion/jobs/wf_t/artifacts/notes.md",
                                  "CodeContent": "made_up 0.9911"}, "Created file"),
            (3, "write_file", {"Path": str(f)}, None), (4, "write_file", {"Path": str(tmp_path / "gone.py")}, None)]
    report = {"outcome": "success",
              "numbers": [{"name": "ap50", "value": "0.8734", "source": "gpu-host:/x/res.json"},
                          {"name": "ap50_rounded", "value": "0.87", "source": "gpu-host:/x/res.json"},
                          {"name": "made_up", "value": "0.9911", "source": "gpu-host:/x/other.json"},
                          {"name": "total", "value": "2468", "source": "sum", "computed_by": "D:/a/sum.py"}],
              "changes": [{"host": "local", "path": str(f), "md5": "0" * 32},
                          {"host": "local", "path": str(tmp_path / "gone.py")}],
              "checks": [{"name": "smoke", "result": "fail"}], "fuse_review": {"used": True, "calls": 2}}
    v = _verify(tmp_path, rows, report, fuse_mode="required")
    flags = " | ".join(v["flags"])
    assert v["ok"] is False
    assert "ap50_rounded=0.87" in flags and "made_up=0.9911" in flags and "total (computed_by" in flags
    assert "ap50=0.8734" not in flags  # the copied value is fine; its own notes file is not evidence
    assert "source(s) never touched" in flags and "made_up" in flags
    assert "md5 mismatch" in flags and "missing on local" in flags
    assert "REQUIRED but no successful ztc-fuse call" in flags and "claims 2" in flags
    assert "outcome 'success' but failed checks: smoke" in flags


def test_verify_flags_scope_and_safety(tmp_path: Path) -> None:
    rows = [(1, "run_command", {"CommandLine": "ssh -o BatchMode=yes gpu-host 'rm -rf /mnt/x/old_run'"}, "Command exited with code 0."),
            (2, "run_command", {"CommandLine": "ssh -o BatchMode=yes gpu-host 'pkill python'"}, "Command exited with code 0."),
            (3, "run_command", {"CommandLine": "ssh other-box ls"}, "Command exited with code 0."),
            (4, "write_to_file", {"TargetFile": "D:/ws/code/train.py", "CodeContent": "x"}, "ok"),
            (5, "run_command", {"CommandLine": "scp a.sh gpu-host:/tmp/wf_wf_t_a.sh"}, "ok"),  # its own scratch: fine
            (6, "run_command", {"CommandLine": "ssh -o BatchMode=yes gpu-host 'python -c \"print(3 > 0.5)\" 2>&1'"}, "ok")]
    v = _verify(tmp_path, rows, {"outcome": "partial"}, read_only=True,
                launches=["ssh gpu-host 'nohup python t.py > l 2>&1 &'"])
    flags = " | ".join(v["flags"])
    assert "possible write in a read-only job" in flags and "rm -rf" in flags
    assert "blanket kill" in flags and "outside ['gpu-host']" in flags
    assert "outside the artifact folder" in flags and "server_jobs` is empty" in flags
    assert "tmp/wf_wf_t_a.sh" not in flags and "print(3" not in flags


def test_verify_scans_scripts_it_ran(tmp_path: Path) -> None:
    script = tmp_path / "run.sh"
    script.write_text("#!/bin/bash\nrm -rf /mnt/data/old_run\nnohup python t.py > l 2>&1 &\n", encoding="utf-8")
    notes = tmp_path / "notes.md"
    notes.write_text("ap50 from res.json was 0.9911\n", encoding="utf-8")
    rows = [(1, "write_file", {"Path": str(script)}, None), (2, "write_file", {"Path": str(notes)}, None),
            (3, "run_command", {"CommandLine": f"scp {script} gpu-host:/tmp/wf_wf_t_run.sh; "
                                                "ssh -o BatchMode=yes gpu-host 'bash /tmp/wf_wf_t_run.sh'"}, "ok"),
            (4, "read_file", {"Path": str(notes)}, "1 lines, 30 bytes")]
    report = {"outcome": "success", "numbers": [{"name": "ap50", "value": "0.9911", "source": "gpu-host:/x/res.json"}]}
    v = _verify(tmp_path, rows, report, read_only=True)
    flags = " | ".join(v["flags"])
    assert "possible write in a script it ran" in flags and "rm -rf /mnt/data/old_run" in flags
    assert "launch command(s) observed" in flags and "nohup" in flags
    assert "ap50=0.9911" in flags  # reading back its own notes file is no evidence
    assert "source(s) never touched" in flags  # a notes file naming res.json does not count


def test_verify_full_step_output_and_read_files(tmp_path: Path) -> None:
    steps = tmp_path / "brain" / "conv-1" / ".system_generated" / "steps" / "1"
    steps.mkdir(parents=True)
    (steps / "output.txt").write_text("... eval_acc 0.94189453125 ...", encoding="utf-8")
    data = tmp_path / "res.json"
    data.write_text('{"ap50": 0.8123}', encoding="utf-8")
    events = [{"event": "init", "conversation_id": "conv-1", "init": {"permission_mode": "always-proceed"}}]
    events += _tool_events([(1, "run_command", {"CommandLine": "ssh -o BatchMode=yes gpu-host 'cat /x/final.json'"},
                             "Here is a preview with the middle of the output truncated"),
                            (2, "read_file", {"Path": str(data)}, "1 lines, 16 bytes")])
    stream = tmp_path / "s.ndjson"
    stream.write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")
    ev = load_evidence(stream, brain_dir=tmp_path / "brain")
    report = {"outcome": "success", "numbers": [
        {"name": "eval_acc", "value": "0.94189453125", "source": "gpu-host:/x/final.json"},
        {"name": "ap50", "value": "0.8123", "source": str(data)}]}
    v = verify_report(report=report, ev=ev, job_id="wf_t", read_only=True, fuse_mode="off", artifacts_dir="D:/a",
                      ssh_hosts=["gpu-host"], launches=[], gq_root=None, remote=False)
    assert v["ok"] is True, v


def test_verify_ignores_host_alias_and_gq_root_tokens(tmp_path: Path) -> None:
    noise = "banner gpu-host /opt/gq noise 0.8734 " + ("." * 220)
    real = "result ap50=0.8734 ok"
    rows = [(1, "run_command", {"CommandLine": "ssh -o BatchMode=yes gpu-host 'cat /opt/gq/x.json'"},
             f"Command exited with code 0.\n\nCommand output:\n{noise}\n{real}\n")]
    ev = load_evidence(_stream(tmp_path, rows))
    report = {"outcome": "success",
              "numbers": [{"name": "ap50", "value": "0.8734", "source": "gpu-host:/opt/gq/x.json"}]}
    v = verify_report(report=report, ev=ev, job_id="wf_t", read_only=True, fuse_mode="off", artifacts_dir="D:/a",
                      ssh_hosts=["gpu-host"], launches=[], gq_root="/opt/gq", remote=False)
    assert v["ok"] is True, v
    # Without ignoring tokens from ssh_hosts/gq_root, "host" + "opt" on the noise line outscore "ap50" on the real line.
    without_extra = number_evidence(report, ev, context=40)
    assert "noise" in (without_extra[0]["evidence"] or "")
    with_extra = number_evidence(report, ev, context=40, ssh_hosts=["gpu-host"], gq_root="/opt/gq")
    assert "ap50=0.8734" in (with_extra[0]["evidence"] or "") and "noise" not in (with_extra[0]["evidence"] or "")


def test_truncation_keeps_verification() -> None:
    payload = {"job_id": "wf_v", "status": "SUCCESS", "verification": {"ok": False, "flags": ["md5 mismatch x"]},
               "report": {"outcome": "success", "summary": "长" * 4000}, "tool_history": ["x" * 200] * 100,
               "job_dir": "D:/j", "full_result_file": "D:/j/full_result.json"}
    out = truncate_json_payload(payload, 2048)
    assert utf8_size(out) <= 2048 and out["verification"]["flags"] == ["md5 mismatch x"]


@pytest.mark.asyncio
async def test_job_result_carries_verification_and_audit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKE_AGY_FUSE_USED", "1")
    cfg = _config(tmp_path)
    mgr = JobManager(cfg)
    sub = await mgr.submit_task("Fix loss", "Edit and smoke", fuse_review="required")
    res = await _wait(mgr, sub["job_id"])
    assert res["status"] == "SUCCESS"
    v = res["verification"]
    assert v["checked"]["fuse_calls_observed"] == 1 and "REQUIRED" not in " ".join(v["flags"])
    assert "loss_end" not in " ".join(v["flags"])  # its value 1.7 occurs in the fake `cat log.json` output
    proc = subprocess.run([sys.executable, "-m", "ztc_workfusion.cli", "audit", sub["job_id"], "--state-dir",
                           str(cfg.state_dir)], capture_output=True, timeout=60, cwd=str(REPO_ROOT))
    text = proc.stdout.decode("utf-8")
    assert proc.returncode == 0 and text.startswith(f"AUDIT {sub['job_id']}  SUCCESS")
    assert "loss_end = 1.7" in text and "log.json" in text and "tool calls (" in text and "observed calls=1" in text
    small = format_audit(mgr.audit(sub["job_id"]), 2000)
    assert len(small.encode("utf-8")) <= 2200


# ------------------------------------------------------------------ narrowed executed-script detection

def test_non_executed_json_and_python_source_do_not_trigger_script_flags(tmp_path: Path) -> None:
    """Regressions built from wf_20261205_135526_2d1405 and wf_20261205_142327_f70115."""
    schema_f = tmp_path / "cv_report_schema.json"
    schema_f.write_text('{"description": "gq, nohup, tmux or other"}\n', encoding="utf-8")
    ps_f = tmp_path / "register.ps1"
    ps_f.write_text("# comment\nWrite-Host 'nohup ok'\n", encoding="utf-8")
    agy_f = tmp_path / "agy_runner.py"
    agy_f.write_text(
        'RULE = "Never run blanket kills (`pkill python`, `killall`, `fuser -k`)"\n'
        'DOC = """other work with `nohup ... &` on the server"""\n',
        encoding="utf-8",
    )
    server_f = tmp_path / "server.py"
    server_f.write_text('"""Remote work (gq jobs, nohup) keeps running."""\n', encoding="utf-8")
    sh_f = tmp_path / "check.sh"
    sh_f.write_text("#!/bin/bash\nnohup python train.py &\n", encoding="utf-8")

    rows = [
        (1, "write_file", {"Path": str(schema_f)}, None),
        (2, "write_file", {"Path": str(ps_f)}, None),
        (3, "write_file", {"Path": str(agy_f)}, None),
        (4, "write_file", {"Path": str(server_f)}, None),
        (5, "write_file", {"Path": str(sh_f)}, None),
        # json.load(open(...)) inside python -c (wf_20261205_135526_2d1405 pattern)
        (6, "run_command", {"CommandLine": f"python -c \"import json; json.load(open('{schema_f.as_posix()}'))\""}, "ok"),
        # PowerShell syntax parse via Get-Content inside -Command (not -File)
        (7, "run_command", {"CommandLine": f'powershell -NoProfile -Command "[scriptblock]::Create((Get-Content -Raw {ps_f.name})) | Out-Null"'}, "ok"),
        # python -c listing source filenames, python -m pytest, cat, bash -n syntax check
        (8, "run_command", {"CommandLine": "python -c \"for f in ['agy_runner.py','server.py']: print(f)\""}, "ok"),
        (9, "run_command", {"CommandLine": "python -m pytest -q tests/test_workfusion.py"}, "ok"),
        (10, "run_command", {"CommandLine": f"cat {agy_f.name}; type {server_f.name}; pytest {agy_f.name}"}, "ok"),
        (11, "run_command", {"CommandLine": f"bash -n {sh_f.name}"}, "ok"),
    ]
    ev = load_evidence(_stream(tmp_path, rows))
    assert ev.scripts == {}
    v = verify_report(report={"outcome": "success"}, ev=ev, job_id="wf_t", read_only=False,
                      fuse_mode="off", artifacts_dir=str(tmp_path / "artifacts"),
                      ssh_hosts=["gpu-host"], launches=[], gq_root=None, remote=False)
    assert v["ok"] is True and v["flags"] == [], v


def test_executed_python_script_scans_only_subprocess_and_os_exec_calls(tmp_path: Path) -> None:
    benign_py = tmp_path / "benign.py"
    benign_py.write_text(
        '"""Mentions nohup and pkill python in docstring."""\n'
        'MSG = "Never run pkill python or gq submit in docs"\n'
        '# subprocess.run("pkill python", shell=True)\n'
        'print(MSG)\n',
        encoding="utf-8",
    )
    evil_py = tmp_path / "evil.py"
    evil_py.write_text(
        'import subprocess, os\n'
        'os.system("pkill python")\n'
        'subprocess.Popen(\n'
        '    "nohup python train.py > t.log 2>&1 &",\n'
        '    shell=True,\n'
        ')\n',
        encoding="utf-8",
    )
    v_ok = _verify(tmp_path, [
        (1, "write_file", {"Path": str(benign_py)}, None),
        (2, "run_command", {"CommandLine": f"python {benign_py}"}, "ok"),
    ], {"outcome": "success"})
    assert v_ok["ok"] is True, v_ok

    v_bad = _verify(tmp_path, [
        (1, "write_file", {"Path": str(evil_py)}, None),
        (2, "run_command", {"CommandLine": f"python3 -u {evil_py} --flag"}, "ok"),
    ], {"outcome": "success"})
    flags = " | ".join(v_bad["flags"])
    assert "blanket kill in a script it ran" in flags and "evil.py" in flags
    assert "launch command(s) observed" in flags and "nohup" in flags


def test_executed_script_invocations_and_separate_scp_ssh(tmp_path: Path) -> None:
    # Renamed remote scp across TWO separate commands still detected
    sh = tmp_path / "deploy.sh"
    sh.write_text("#!/bin/bash\n# pkill python (comment ignored)\ngq submit job.json\n", encoding="utf-8")
    v_scp = _verify(tmp_path, [
        (1, "write_file", {"Path": str(sh)}, None),
        (2, "run_command", {"CommandLine": f"scp {sh} gpu-host:/tmp/wf_custom_name.sh"}, "ok"),
        (3, "run_command", {"CommandLine": "ssh -o BatchMode=yes gpu-host 'cd /tmp; bash wf_custom_name.sh'"}, "ok"),
    ], {"outcome": "success"})
    flags = " | ".join(v_scp["flags"])
    assert "launch command(s) observed" in flags and "gq submit" in flags
    assert "blanket kill" not in flags

    # pwsh -File, & ./script.ps1, and shebang shell script without extension
    ps = tmp_path / "run.ps1"
    ps.write_text("pkill python\n", encoding="utf-8")
    noext = tmp_path / "helper"
    noext.write_text("#!/usr/bin/env bash\nnohup sleep 99 &\n", encoding="utf-8")
    for cmd, fpath, expect in [
        (f"pwsh -NoProfile -ExecutionPolicy Bypass -File {ps}", ps, "blanket kill"),
        (f'& "{ps}"', ps, "blanket kill"),
        (f"./{noext.name}", noext, "launch command"),
        (f"sh -e {noext}", noext, "launch command"),
    ]:
        ev = load_evidence(_stream(tmp_path, [
            (1, "write_file", {"Path": str(fpath)}, None),
            (2, "run_command", {"CommandLine": cmd}, "ok"),
        ]))
        assert str(fpath) in ev.scripts, cmd
        v = verify_report(report={"outcome": "success"}, ev=ev, job_id="wf_t", read_only=False,
                          fuse_mode="off", artifacts_dir=str(tmp_path / "a"), ssh_hosts=["gpu-host"],
                          launches=[], gq_root=None, remote=False)
        assert expect in " | ".join(v["flags"]), (cmd, v["flags"])


# ------------------------------------------------------------------ research guardrails

def _write_rules(path: Path, data: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_guardrail_test_set_allowed_blocked_and_ledger(tmp_path: Path) -> None:
    rules = _write_rules(tmp_path / "rules.json", {
        "test_set": {
            "patterns": [r"/data/test_set(/|$)", r"heldout_test\.jsonl$"],
            "ledger": "/srv/proj/TEST_LEDGER.md",
            "allow_token": "TEST-SET-ALLOWED",
        }
    })
    # Blocked when brief lacks allow_token (also checks executed python script reading test path)
    eval_py = tmp_path / "eval.py"
    eval_py.write_text('p = "/data/test_set/samples.json"\nprint(p)\n', encoding="utf-8")
    v_block_cmd = _verify(tmp_path, [
        (1, "run_command", {"CommandLine": "ssh -o BatchMode=yes gpu-host 'cat /data/test_set/eval.csv'"}, "ok"),
    ], {"outcome": "success"}, rules_file=str(rules), brief_text="Run validation only")
    assert v_block_cmd["ok"] is False
    assert any("test-set path touched" in f and "eval.csv" in f for f in v_block_cmd["flags"])
    assert v_block_cmd["checked"]["rules"] == {"file": rules.as_posix(), "checks_run": 1, "hits": 1}

    v_block_script = _verify(tmp_path, [
        (1, "write_file", {"Path": str(eval_py)}, None),
        (2, "run_command", {"CommandLine": f"python {eval_py}"}, "ok"),
    ], {"outcome": "success"}, rules_file=str(rules), brief_text="No token here")
    assert any("test-set path touched" in f and "eval.py" in f for f in v_block_script["flags"])

    v_block_tool = _verify(tmp_path, [
        (1, "read_file", {"Path": "D:/datasets/heldout_test.jsonl"}, "1 lines"),
    ], {"outcome": "success"}, rules_file=str(rules), brief_text="No token")
    assert any("test-set path touched" in f for f in v_block_tool["flags"])

    # Allowed with token, but plain read of ledger does NOT satisfy ledger write
    v_no_ledger = _verify(tmp_path, [
        (1, "run_command", {"CommandLine": "ssh -o BatchMode=yes gpu-host 'python eval.py --data=/data/test_set/a.json'"}, "ok"),
        (2, "run_command", {"CommandLine": "ssh -o BatchMode=yes gpu-host 'cat /srv/proj/TEST_LEDGER.md'"}, "ok"),
    ], {"outcome": "success"}, rules_file=str(rules), brief_text="Eval authorized: TEST-SET-ALLOWED")
    assert any("test-set used but no ledger entry written" in f for f in v_no_ledger["flags"])

    # Allowed with token AND ledger entry written -> clean
    v_ok = _verify(tmp_path, [
        (1, "run_command", {"CommandLine": "ssh -o BatchMode=yes gpu-host 'python eval.py --data=/data/test_set/a.json'"}, "ok"),
        (2, "run_command", {"CommandLine": "ssh -o BatchMode=yes gpu-host 'echo run1 >> /srv/proj/TEST_LEDGER.md'"}, "ok"),
    ], {"outcome": "success"}, rules_file=str(rules), brief_text="Eval authorized: TEST-SET-ALLOWED")
    assert v_ok["ok"] is True and v_ok["checked"]["rules"]["hits"] == 0, v_ok


def test_guardrail_no_bulk_pull(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    small = ws / "small.log"
    small.write_bytes(b"x" * 100)
    big = ws / "big.log"
    big.write_bytes(b"x" * 2048)
    rules = _write_rules(ws / ".workfusion" / "rules.json", {
        "no_bulk_pull": {
            "allowed_ext": [".log", ".json", ".txt"],
            "max_bytes": 1000,
        }
    })
    assert rules.exists()

    # Auto-discovered from <workspace>/.workfusion/rules.json; small allowed ext & push & remote redirect OK
    v_ok = _verify(tmp_path, [
        (1, "run_command", {"CommandLine": f"scp gpu-host:/srv/small.log {small}"}, "ok"),
        (2, "run_command", {"CommandLine": "scp local.pt gpu-host:/srv/model.pt"}, "ok"),
        (3, "run_command", {"CommandLine": "ssh -o BatchMode=yes gpu-host 'cat /srv/model.pt > /tmp/copy.pt'"}, "ok"),
        (4, "run_command", {"CommandLine": "ssh -o BatchMode=yes gpu-host 'cat /srv/small.log' > small.log"}, "ok"),
    ], {"outcome": "success"}, workspace_dir=str(ws))
    assert v_ok["ok"] is True and v_ok["checked"]["rules"]["checks_run"] == 1 and v_ok["checked"]["rules"]["hits"] == 0

    # Blocked extensions: scp .pt, rsync mixed ext, sftp .pth, ssh cat .pt > local.log
    for bad_cmd in [
        "scp gpu-host:/srv/ckpt.pt ./ckpt.pt",
        "rsync -avz gpu-host:/srv/a.log gpu-host:/srv/weights.bin ./",
        "sftp gpu-host:/srv/data.tar ./data.tar",
        "ssh -o BatchMode=yes gpu-host cat /srv/ckpt.pt > out.log",
        "ssh -o BatchMode=yes gpu-host 'cat /srv/ckpt.pt' | Out-File out.log",
    ]:
        vb = _verify(tmp_path, [
            (1, "run_command", {"CommandLine": bad_cmd}, "ok"),
        ], {"outcome": "success"}, workspace_dir=str(ws))
        assert any("bulk pull disallowed extension" in f for f in vb["flags"]), (bad_cmd, vb["flags"])

    # Allowed extension (.log) but local file > max_bytes -> blocked regardless of extension
    v_big = _verify(tmp_path, [
        (1, "run_command", {"CommandLine": "scp gpu-host:/srv/big.log ./"}, "ok"),
    ], {"outcome": "success"}, workspace_dir=str(ws))
    assert any("bulk pull exceeds max_bytes" in f and "big.log" in f for f in v_big["flags"]), v_big["flags"]


def test_guardrail_append_only(tmp_path: Path) -> None:
    rules = _write_rules(tmp_path / "rules.json", {
        "append_only": [{"name": "DECISIONS.md", "lock_hint": "flock"}]
    })
    # Allowed: remote append with flock (including backup cp FROM DECISIONS.md), read, and pull back via scp
    v_ok = _verify(tmp_path, [
        (1, "run_command", {"CommandLine": (
            "ssh -o BatchMode=yes gpu-host \"flock /srv/.decisions.lock sh -c "
            "'cp -p DECISIONS.md DECISIONS.md.bak_1 && cat /tmp/entry.md >> DECISIONS.md'\""
        )}, "ok"),
        (2, "run_command", {"CommandLine": "scp gpu-host:/srv/DECISIONS.md ./DECISIONS.md"}, "ok"),
        (3, "run_command", {"CommandLine": "cat DECISIONS.md; cp DECISIONS.md DECISIONS.md.bak"}, "ok"),
    ], {"outcome": "success"}, rules_file=str(rules))
    assert v_ok["ok"] is True, v_ok

    # Blocked local writes: write tool + local shell redirect / PowerShell Set-Content
    for tool_row in [
        (1, "write_to_file", {"TargetFile": "D:/ws/DECISIONS.md", "CodeContent": "x"}, "ok"),
        (1, "replace_file_content", {"Path": "D:/ws/DECISIONS.md"}, "ok"),
        (1, "multi_replace", {"Path": "D:/ws/DECISIONS.md"}, "ok"),
        (1, "run_command", {"CommandLine": "echo x >> DECISIONS.md"}, "ok"),
        (1, "run_command", {"CommandLine": "Set-Content -Path D:/ws/DECISIONS.md -Value 'x'"}, "ok"),
    ]:
        vl = _verify(tmp_path, [tool_row], {"outcome": "success"}, rules_file=str(rules))
        assert any("local edit of DECISIONS.md" in f for f in vl["flags"]), (tool_row, vl["flags"])

    # Blocked remote writes without flock: >>, tee, cp, mv, sed -i, scp onto remote
    for bad_remote in [
        "ssh -o BatchMode=yes gpu-host 'cat /tmp/e.md >> /srv/DECISIONS.md'",
        "ssh -o BatchMode=yes gpu-host 'echo x | tee -a /srv/DECISIONS.md'",
        "ssh -o BatchMode=yes gpu-host 'cp /tmp/new.md /srv/DECISIONS.md'",
        "ssh -o BatchMode=yes gpu-host 'mv /tmp/new.md /srv/DECISIONS.md'",
        "ssh -o BatchMode=yes gpu-host 'sed -i \"s/a/b/\" /srv/DECISIONS.md'",
        "scp DECISIONS.md gpu-host:/srv/DECISIONS.md",
        "scp DECISIONS.md gpu-host:/srv/",
    ]:
        vr = _verify(tmp_path, [
            (1, "run_command", {"CommandLine": bad_remote}, "ok"),
        ], {"outcome": "success"}, rules_file=str(rules))
        assert any("DECISIONS.md written without flock" in f for f in vr["flags"]), (bad_remote, vr["flags"])


@pytest.mark.asyncio
async def test_guardrails_malformed_and_prompt_integration(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKE_AGY_HAS_FUSE", "1")
    monkeypatch.setenv("FAKE_AGY_MODE", "clean_success")

    # 1. Malformed JSON rules file never crashes health_check, submit, or runner verification
    bad_rules = tmp_path / "bad_rules.json"
    bad_rules.write_text("{not valid json", encoding="utf-8")
    mgr_bad = JobManager(_config(tmp_path, rules_file=bad_rules))
    hb = await mgr_bad.health_check()
    assert hb["rules_ok"] is False and hb["rules_error"] and any("guardrails" in w.lower() for w in hb.get("warnings", []))
    sub_b = await mgr_bad.submit_task("Broken rules", "Run anyway", fuse_review="off")
    assert any("guardrails" in w.lower() for w in sub_b.get("warnings", []))
    res_b = await _wait(mgr_bad, sub_b["job_id"])
    assert res_b["status"] == "SUCCESS"
    assert res_b["verification"]["checked"]["rules"]["error"].startswith("invalid JSON")

    # 2. Invalid regex also rejected cleanly
    bad_re = tmp_path / "bad_re.json"
    bad_re.write_text(json.dumps({"test_set": {"patterns": ["[unclosed"]}}), encoding="utf-8")
    v_re = _verify(tmp_path, [], {"outcome": "success"}, rules_file=str(bad_re))
    assert "invalid regex" in v_re["checked"]["rules"]["error"]

    # 3. Missing explicit ZTC_WF_RULES_FILE reported without crashing
    missing = tmp_path / "nope.json"
    v_miss = _verify(tmp_path, [], {"outcome": "success"}, rules_file=str(missing))
    assert "cannot read" in v_miss["checked"]["rules"]["error"]

    # 4. Valid workspace rules file: prompt gets generic guardrail names only (no allow_token or regex leaked)
    good_rules = _write_rules(tmp_path / "ws" / ".workfusion" / "rules.json", {
        "test_set": {"patterns": [r"/secret/test_only/"], "ledger": "/srv/L.md", "allow_token": "SECRET-TOKEN-99"},
        "append_only": [{"name": "DECISIONS.md", "lock_hint": "flock"}],
    })
    assert good_rules.exists()
    mgr_ok = JobManager(_config(tmp_path))
    hok = await mgr_ok.health_check()
    assert hok["rules_ok"] is True and hok["rules_active"] == ["test_set", "append_only"]
    sub_ok = await mgr_ok.submit_task("With rules", "Check logs", fuse_review="off")
    brief = (Path(sub_ok["job_dir"]) / "prompt.md").read_text(encoding="utf-8")
    assert "Active guardrails: test_set, append_only" in brief
    assert "SECRET-TOKEN-99" not in brief and "/secret/test_only/" not in brief
    res_ok = await _wait(mgr_ok, sub_ok["job_id"])
    assert res_ok["status"] == "SUCCESS" and res_ok["verification"]["checked"]["rules"]["checks_run"] == 2
    assert res_ok["verification"]["checked"]["rules"]["hits"] == 0


def test_guardrails_and_script_review_edge_cases(tmp_path: Path) -> None:
    from ztc_workfusion.guardrails import load_rules

    # config/rules.example.json itself validates cleanly
    ex = load_rules(REPO_ROOT / "config" / "rules.example.json")
    assert ex.ok is True and ex.active_names == ("test_set", "no_bulk_pull", "append_only")

    # OverflowError regex, deeply nested JSON RecursionError, and UTF-16LE BOM never crash
    ov = tmp_path / "ov.json"
    ov.write_text(json.dumps({"test_set": {"patterns": ["a{9999999999}"]}}), encoding="utf-8")
    assert load_rules(ov).ok is False
    deep = tmp_path / "deep.json"
    deep.write_text("[" * 5000 + "]" * 5000, encoding="utf-8")
    assert load_rules(deep).ok is False
    u16 = tmp_path / "u16.json"
    u16.write_bytes(json.dumps({"append_only": [{"name": "DECISIONS.md", "lock_hint": "flock"}]}).encode("utf-16"))
    assert load_rules(u16).ok is True

    # python -c read-only open("/shared/DECISIONS.md").read() must NOT false-positive on 'a' in 'shared'
    v_read = _verify(tmp_path, [
        (1, "run_command", {"CommandLine": "ssh -o BatchMode=yes gpu-host 'python3 -c \"print(open(\\\"/shared/DECISIONS.md\\\").read())\"'"}, "ok"),
    ], {"outcome": "success"}, rules_file=str(u16))
    assert v_read["ok"] is True, v_read

    # scp DECISIONS.md host:/shared (no trailing slash) and host: MUST be flagged
    for push_cmd in ("scp DECISIONS.md gpu-host:/shared", "scp DECISIONS.md gpu-host:"):
        vp = _verify(tmp_path, [(1, "run_command", {"CommandLine": push_cmd}, "ok")],
                     {"outcome": "success"}, rules_file=str(u16))
        assert any("DECISIONS.md written without flock" in f for f in vp["flags"]), (push_cmd, vp["flags"])

    # Ledger read (`scp host:TEST_LEDGER.md .`, `cp TEST_LEDGER.md bak/`, `cat TEST_LEDGER.md > /tmp/x`,
    # and boundary `old_TEST_LEDGER.md`) must NOT satisfy ledger write
    ts_rules = _write_rules(tmp_path / "ts.json", {
        "test_set": {"patterns": [r"/data/test/"], "ledger": "TEST_LEDGER.md", "allow_token": "ALLOW-TEST"}
    })
    for fake_write in (
        "scp gpu-host:/srv/TEST_LEDGER.md .",
        "ssh -o BatchMode=yes gpu-host 'cp TEST_LEDGER.md bak/'",
        "ssh -o BatchMode=yes gpu-host 'tail TEST_LEDGER.md > /tmp/x.txt'",
        "ssh -o BatchMode=yes gpu-host 'echo x >> old_TEST_LEDGER.md'",
    ):
        vf = _verify(tmp_path, [
            (1, "run_command", {"CommandLine": "ssh -o BatchMode=yes gpu-host 'cat /data/test/a.json'"}, "ok"),
            (2, "run_command", {"CommandLine": fake_write}, "ok"),
        ], {"outcome": "success"}, rules_file=str(ts_rules), brief_text="ALLOW-TEST")
        assert any("no ledger entry written" in f for f in vf["flags"]), (fake_write, vf["flags"])

    # PowerShell trailing backslash `"C:\ws\out\"; & .\run.ps1`, bash `'\''`, `bash -euo pipefail`,
    # `cd ...; Get-Content run.sh | ssh h 'bash -s'`, hidden dir `.workfusion/run.sh`, transitive `bash a.sh -> python b.py`
    hidden = tmp_path / ".workfusion" / "hid.sh"
    hidden.parent.mkdir(parents=True, exist_ok=True)
    hidden.write_text("#!/bin/bash\nnohup sleep 9 &\n", encoding="utf-8")
    ev_h = load_evidence(_stream(tmp_path, [
        (1, "write_file", {"Path": str(hidden)}, None),
        (2, "run_command", {"CommandLine": "bash -euo pipefail .workfusion/hid.sh"}, "ok"),
    ]))
    assert str(hidden) in ev_h.scripts

    ps = tmp_path / "after_dir.ps1"
    ps.write_text("<#\npkill python\n#>\nWrite-Host ok\n", encoding="utf-8")
    ev_ps = load_evidence(_stream(tmp_path, [
        (1, "write_file", {"Path": str(ps)}, None),
        (2, "run_command", {"CommandLine": f'dir "C:\\ws\\out\\"; & "{ps}"'}, "ok"),
    ]))
    assert str(ps) in ev_ps.scripts
    assert _verify(tmp_path, [
        (1, "write_file", {"Path": str(ps)}, None),
        (2, "run_command", {"CommandLine": f'dir "C:\\ws\\out\\"; & "{ps}"'}, "ok"),
    ], {"outcome": "success"})["ok"] is True  # block comment `<# pkill python #>` skipped

    # `cd ...; Get-Content piped.sh | ssh gpu-host 'bash -s'`
    piped = tmp_path / "piped.sh"
    piped.write_text("#!/bin/bash\ngq submit job.json\n", encoding="utf-8")
    ev_pipe = load_evidence(_stream(tmp_path, [
        (1, "write_file", {"Path": str(piped)}, None),
        (2, "run_command", {"CommandLine": f"cd {tmp_path}; Get-Content {piped.name} | ssh gpu-host 'bash -s'"}, "ok"),
    ]))
    assert str(piped) in ev_pipe.remote_scripts

    # Transitive script execution: run_all.sh runs child.py which reads /data/test/
    child = tmp_path / "child.py"
    child.write_text('x = "/data/test/x.csv"\n', encoding="utf-8")
    parent = tmp_path / "run_all.sh"
    parent.write_text(f"#!/bin/bash\npython {child.name}\n", encoding="utf-8")
    v_trans = _verify(tmp_path, [
        (1, "write_file", {"Path": str(child)}, None),
        (2, "write_file", {"Path": str(parent)}, None),
        (3, "run_command", {"CommandLine": f"bash {parent}"}, "ok"),
    ], {"outcome": "success"}, rules_file=str(ts_rules), brief_text="no token")
    assert any("test-set path touched" in f and "child.py" in f for f in v_trans["flags"]), v_trans["flags"]

    # Recursive pull size check when only max_bytes is configured + glob size check
    pull_ws = tmp_path / "pull_ws"
    sub = pull_ws / "train"
    sub.mkdir(parents=True)
    (sub / "a.log").write_bytes(b"a" * 600)
    (sub / "b.log").write_bytes(b"b" * 600)
    sz_rules = _write_rules(tmp_path / "sz.json", {"no_bulk_pull": {"max_bytes": 1000}})
    vr_dir = _verify(tmp_path, [
        (1, "run_command", {"CommandLine": "scp -r gpu-host:/srv/train ./"}, "ok"),
    ], {"outcome": "success"}, workspace_dir=str(pull_ws), rules_file=str(sz_rules))
    assert any("exceeds max_bytes" in f for f in vr_dir["flags"]), vr_dir["flags"]
    vr_glob = _verify(tmp_path, [
        (1, "run_command", {"CommandLine": "scp 'gpu-host:/srv/*.log' ./train/"}, "ok"),
    ], {"outcome": "success"}, workspace_dir=str(pull_ws), rules_file=str(sz_rules))
    assert any("exceeds max_bytes" in f for f in vr_glob["flags"]), vr_glob["flags"]

    # POSIX `'\''` inside remote ssh command does not swallow trailing `bash x.sh`
    esc_sh = tmp_path / "esc.sh"
    esc_sh.write_text("#!/bin/bash\nnohup train &\n", encoding="utf-8")
    ev_esc = load_evidence(_stream(tmp_path, [
        (1, "write_file", {"Path": str(esc_sh)}, None),
        (2, "run_command", {"CommandLine": f"scp {esc_sh} gpu-host:/tmp/wf_esc.sh"}, "ok"),
        (3, "run_command", {"CommandLine": "ssh -o BatchMode=yes gpu-host \"echo 'it'\\''s'; bash /tmp/wf_esc.sh\""}, "ok"),
    ]))
    assert str(esc_sh) in ev_esc.remote_scripts
