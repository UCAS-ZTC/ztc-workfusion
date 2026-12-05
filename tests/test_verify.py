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
