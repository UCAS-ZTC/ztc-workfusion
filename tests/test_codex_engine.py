"""v1.6 second engine: OpenAI Codex CLI (fake) next to agy (fake) — selection, command line, event normalization,
token accounting, resume, quota park, auth retry, report repair, engine handover (incl. from a quota park) and back,
Colab runtimes untouched by the switch, separate slot pools, health check without secrets."""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from ztc_workfusion import colab as colab_mod
from ztc_workfusion import digest as digest_mod
from ztc_workfusion.agy_runner import StreamTracker, classify_failure
from ztc_workfusion.codex_runner import (CodexEventTranslator, build_codex_command, build_fuse_overrides,
                                         classify_codex_failure, compose_codex_input, extract_hard_rules,
                                         parse_codex_login_status, parse_codex_report, toml_str,
                                         unwrap_shell_command)
from ztc_workfusion.config import WorkfusionConfig
from ztc_workfusion.engines import (DEFAULT_CODEX_EFFORT, DEFAULT_CODEX_MODELS, RECOMMENDED_CODEX_MODEL,
                                   engine_for_model, normalize_attempts, parse_codex_models, split_codex_model,
                                   status_models)
from ztc_workfusion.fsutil import atomic_write_json, read_json
from ztc_workfusion.job_manager import JobManager
from ztc_workfusion.jobstore import JobFiles, read_status
from ztc_workfusion.models import JobStatus
from ztc_workfusion.quota import (codex_backoff_seconds, format_quota_summary, parse_agy_usage,
                                  parse_codex_reset_epoch, read_codex_quota_state, record_codex_quota_event)
from ztc_workfusion.session_store import SessionStore
from ztc_workfusion.verify import load_evidence

REPO_ROOT = Path(__file__).resolve().parents[1]
FAKE_AGY = REPO_ROOT / "tests" / "fake_agy.py"
FAKE_CODEX = REPO_ROOT / "tests" / "fake_codex.py"
GPT_H = "gpt-6.2-sol-high"
GPT_X = "gpt-6.3-astra-xhigh"
TID = "0199a213-81c0-7800-8aa1-bbab2a035a53"


def _make_config(tmp_path: Path, **overrides: Any) -> WorkfusionConfig:
    ws = tmp_path / "ws"
    ws.mkdir(exist_ok=True)
    defaults: dict[str, Any] = dict(
        agy_bin=sys.executable,
        agy_command_prefix=(sys.executable, str(FAKE_AGY)),
        codex_bin=None,
        codex_command_prefix=(sys.executable, str(FAKE_CODEX)),
        codex_models=(GPT_H, GPT_X),
        codex_max_concurrent=1,
        python_exe=sys.executable,
        allowed_ssh_hosts=(),
        default_ssh_hosts=(),
        default_workspace=str(ws),
        state_dir=tmp_path / "state",
        schema_path=REPO_ROOT / "schemas" / "cv_report_schema.json",
        agy_settings_path=REPO_ROOT / "config" / "agy_worker_settings.json",
        agy_mcp_config=tmp_path / "no_mcp.json",
        verify_remote=False,
        stall_seconds=1800.0,
        unattended_seconds=0.0,
        max_concurrent_jobs=2,
        reserved_slots=0,
        max_continues=5,
        quota_poll_seconds=300,
        quota_max_hours=24.0,
        quota_resume_gap_seconds=0.0,
    )
    defaults.update(overrides)
    return WorkfusionConfig(**defaults)


def _fast_runtime(mgr: JobManager, monkeypatch: pytest.MonkeyPatch, **extra: Any) -> None:
    orig_rt = mgr._runtime
    monkeypatch.setattr(mgr, "_runtime", lambda: {**orig_rt(), "quota_poll_seconds": 0.15,
                                                  "quota_resume_gap_seconds": 0.0, **extra})


async def _wait_status(mgr: JobManager, job_id: str, pred: Any, *, timeout: float = 20.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    last: dict[str, Any] = {}
    while time.monotonic() < deadline:
        _, last = mgr.snapshot(job_id)
        if pred(last):
            return last
        await asyncio.sleep(0.1)
    raise AssertionError(f"Timed out waiting on {job_id}; last snapshot: {last}")


def _calls(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _agy_conv_in(argv_log: Path) -> str:
    """`--conversation` of the last fake agy chat call (FAKE_AGY_ARGV_LOG)."""
    argvs = [a for a in _calls(argv_log) if isinstance(a, list) and "--model" in a]
    last = argvs[-1]
    return last[last.index("--conversation") + 1] if "--conversation" in last else ""


@pytest.fixture()
def codex_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    """Fake codex wiring + an isolated home: proves the tool itself never writes into ~/.codex."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("CODEX_HOME", str(home / ".codex"))
    log = tmp_path / "codex_calls.jsonl"
    monkeypatch.setenv("FAKE_CODEX_CALL_LOG", str(log))
    monkeypatch.setenv("FAKE_CODEX_COUNTER", str(tmp_path / "codex_counter.txt"))
    monkeypatch.setenv("FAKE_CODEX_MODE", "success")
    monkeypatch.setenv("ZTC_WF_CODEX_AUTH_RETRY_S", "0.2")
    # Secrets that must never reach the codex worker shell.
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-should-not-leak")
    monkeypatch.setenv("CLAUDECODE", "1")
    return {"home": home, "log": log}


# ==============================================================================================================
# Unit tests
# ==============================================================================================================

def test_engine_selection_and_whitelist(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert split_codex_model("gpt-5.5-xhigh") == ("gpt-5.5", "xhigh")
    assert split_codex_model("gpt-5.5-high") == ("gpt-5.5", "high")
    assert split_codex_model("gpt-5.5") == ("gpt-5.5", None)
    assert engine_for_model("gemini-4-neon-high") == "agy"
    assert engine_for_model("gpt-5.5-high") == "codex"
    assert engine_for_model("my-model", codex_models=("my-model",)) == "codex"
    # model floor: only gpt-6.3-astra / gpt-6.2-sol with effort high / xhigh; default allows ONLY gpt-6.3-astra-xhigh
    assert DEFAULT_CODEX_MODELS == ("gpt-6.3-astra-xhigh",)
    assert RECOMMENDED_CODEX_MODEL == "gpt-6.3-astra-xhigh"
    assert DEFAULT_CODEX_EFFORT == "xhigh"
    assert parse_codex_models(None) == ("gpt-6.3-astra-xhigh",)
    assert parse_codex_models(" gpt-6.2-sol-high, ,gpt-6.2-sol-high,b x,gpt-6.3-astra-xhigh,gpt-6-luna-high,"
                              "gpt-6.3-astra-low,gpt-6.3-astra ", default=()) == ("gpt-6.2-sol-high",
                                                                                  "gpt-6.3-astra-xhigh")
    assert WorkfusionConfig.__dataclass_fields__["codex_models"].default == ("gpt-6.3-astra-xhigh",)
    # Default config (with codex enabled) refuses gpt-6.3-astra-high with a clear message naming the allowed id.
    monkeypatch.setenv("ZTC_WF_CODEX", str(FAKE_CODEX))
    default_cfg = WorkfusionConfig.from_env()
    monkeypatch.setenv("ZTC_WF_CODEX", "off")
    assert default_cfg.codex_models == ("gpt-6.3-astra-xhigh",)
    assert default_cfg.all_models == ("gemini-4-neon-high", "gemini-4-neon-xhigh", "gpt-6.3-astra-xhigh")
    assert default_cfg.validate_model("gpt-6.3-astra-xhigh") == "gpt-6.3-astra-xhigh"
    with pytest.raises(ValueError, match="gpt-6.3-astra-xhigh"):
        default_cfg.validate_model("gpt-6.3-astra-high")
    # Env widening still works within the floor, and still drops below-floor ids.
    monkeypatch.setenv("ZTC_WF_CODEX_MODELS", "gpt-6.3-astra-high,gpt-6.3-astra-xhigh,gpt-6.2-sol-high,gpt-6-luna-high")
    widened_cfg = WorkfusionConfig.from_env()
    assert widened_cfg.codex_models == ("gpt-6.3-astra-high", "gpt-6.3-astra-xhigh", "gpt-6.2-sol-high")
    assert widened_cfg.validate_model("gpt-6.3-astra-high") == "gpt-6.3-astra-high"
    with pytest.raises(ValueError, match="strictly allows only"):
        widened_cfg.validate_model("gpt-6-luna-high")
    monkeypatch.delenv("ZTC_WF_CODEX_MODELS", raising=False)
    weak = _make_config(tmp_path, codex_models=("gpt-6-luna-high", GPT_H))
    assert weak.codex_models == (GPT_H,)
    with pytest.raises(ValueError):
        weak.validate_model("gpt-6-luna-high")
    cfg = _make_config(tmp_path)
    assert cfg.engine_for(GPT_H) == "codex" and cfg.engine_for("gemini-4-neon-xhigh") == "agy"
    assert cfg.validate_model(GPT_X) == GPT_X
    with pytest.raises(ValueError, match="strictly allows only"):
        cfg.validate_model("gpt-not-listed")
    no_cdx = _make_config(tmp_path, codex_models=())
    with pytest.raises(ValueError, match="ZTC_WF_CODEX_MODELS"):
        no_cdx.validate_model(GPT_H)
    monkeypatch.setenv("ZTC_WF_CODEX_MODELS", f"{GPT_H},gemini-4-neon-high")
    monkeypatch.setenv("ZTC_WF_CODEX_MAX_CONCURRENT", "9")
    env_cfg = WorkfusionConfig.from_env()
    assert env_cfg.codex_models == (GPT_H,)  # Gemini ids never become codex ids
    assert env_cfg.codex_max_concurrent == 1  # hard cap: codex never runs concurrently
    assert env_cfg.codex_bin is None  # ZTC_WF_CODEX=off in tests


def test_codex_command_line_isolation_and_resume_guard(tmp_path: Path) -> None:
    mcp_cfg = tmp_path / "mcp_config.json"
    mcp_cfg.write_text(json.dumps({"mcpServers": {"ztc-fuse": {
        "command": "C:\\Program Files\\nodejs\\node.exe", "args": ["C:\\x\\launcher.js"],
        "env": {"CLAUDE_CONFIG_DIR": "C:\\cfg \"q\""}, "timeoutSeconds": 960}}}), encoding="utf-8")
    fuse = build_fuse_overrides(mcp_cfg, "ztc-fuse")
    joined = " ".join(fuse)
    assert 'mcp_servers.ztc-fuse.command="C:\\\\Program Files\\\\nodejs\\\\node.exe"' in joined
    assert 'mcp_servers.ztc-fuse.tool_timeout_sec=960' in joined
    assert "HTTPS_PROXY" in joined and "env_vars" in joined
    assert '\\"q\\"' in joined  # TOML basic-string escaping
    ws = tmp_path / "ws"
    new = build_codex_command(codex_argv=["codex.exe"], model="gpt-6.3-astra-xhigh", workspace_dir=ws,
                              resume_thread_id=None, fuse_overrides=fuse)
    assert new[:2] == ["codex.exe", "exec"] and new[2] != "resume"
    for flag in ("--json", "--ignore-user-config", "--ignore-rules", "--skip-git-repo-check",
                 "--dangerously-bypass-approvals-and-sandbox"):
        assert flag in new
    assert new[new.index("--disable") + 1] == "hooks"
    assert new[new.index("-m") + 1] == "gpt-6.3-astra"
    disabled = [new[i + 1] for i, t in enumerate(new) if t == "--disable"]
    assert set(disabled) >= {"hooks", "plugins", "apps", "remote_plugin"}  # no account connectors/plugins
    trust = [new[i + 1] for i, t in enumerate(new) if t == "-c" and new[i + 1].startswith("projects=")]
    assert trust and 'trust_level = "trusted"' in trust[0] and "--trust" not in new  # nothing persisted
    assert 'model_reasoning_effort="xhigh"' in new
    assert new[-3:] == ["-C", str(ws), "-"]
    assert "--last" not in new and "--dangerously-bypass-hook-trust" not in new
    res = build_codex_command(codex_argv=["codex.exe"], model="gpt-6.2-sol-high", workspace_dir=ws,
                              resume_thread_id=TID)
    assert res[:3] == ["codex.exe", "exec", "resume"] and res[-2:] == [TID, "-"]
    assert "-C" not in res and 'model_reasoning_effort="high"' in res
    with pytest.raises(ValueError):
        build_codex_command(codex_argv=["codex.exe"], model="gpt-6.2-sol-high", workspace_dir=ws,
                            resume_thread_id="--last")
    for weak in ("gpt-6.3-astra", "gpt-6-luna-high", "gpt-6.2-sol-low"):  # the floor holds at run time too
        with pytest.raises(ValueError, match="floor"):
            build_codex_command(codex_argv=["codex.exe"], model=weak, workspace_dir=ws, resume_thread_id=None)
    assert toml_str('a"b\\c\n') == '"a\\"b\\\\c\\n"'
    assert build_fuse_overrides(None, "ztc-fuse") == []


def test_translator_normalizes_events_numbers_and_tokens(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    tr = CodexEventTranslator(requested_model=GPT_H, workspace_dir=ws)
    raw = [
        {"type": "thread.started", "thread_id": TID},
        {"type": "turn.started"},
        {"type": "item.started", "item": {"id": "item_1", "type": "command_execution",
                                          "command": '"C:\\\\PS\\\\powershell.exe" -Command "python eval.py"',
                                          "aggregated_output": "", "exit_code": None, "status": "in_progress"}},
        {"type": "item.completed", "item": {"id": "item_1", "type": "command_execution",
                                            "command": '"C:\\\\PS\\\\powershell.exe" -Command "python eval.py"',
                                            "aggregated_output": "mAP50=0.6123\n", "exit_code": 0,
                                            "status": "completed"}},
        {"type": "item.completed", "item": {"id": "item_2", "type": "command_execution", "command": "bash -lc 'false'",
                                            "aggregated_output": "", "exit_code": 2, "status": "failed"}},
        {"type": "item.completed", "item": {"id": "item_3", "type": "file_change", "status": "completed",
                                            "changes": [{"path": "out/a.txt", "kind": "add"}]}},
        {"type": "item.completed", "item": {"id": "item_4", "type": "mcp_tool_call", "server": "ztc-fuse",
                                            "tool": "delegate", "arguments": {"prompt": "review"},
                                            "result": {"content": [{"type": "text", "text": "LGTM"}]},
                                            "status": "completed"}},
        {"type": "error", "message": "Reconnecting... 1/5"},
        {"type": "item.completed", "item": {"id": "item_5", "type": "agent_message",
                                            "text": 'Done.\n```json\n{"outcome": "success", "summary": "ok"}\n```'}},
        {"type": "turn.completed", "usage": {"input_tokens": 1000, "cached_input_tokens": 400, "output_tokens": 50,
                                             "reasoning_output_tokens": 7}},
    ]
    out: list[dict[str, Any]] = []
    for r in raw:
        out.extend(tr.feed(r))
    stream = tmp_path / "stream.ndjson"
    stream.write_text("".join(json.dumps(e) + "\n" for e in out), encoding="utf-8")
    assert out[0]["event"] == "init" and out[0]["conversation_id"] == TID
    tracker = StreamTracker(100, 10, fuse_name="ztc-fuse")
    for e in out:
        assert tracker.feed(e) is None
    assert tracker.conversation_id == TID
    assert tracker.tool_calls == 4 and tracker.fuse_calls == 1
    assert tracker.tokens == 600 + 400 + 50  # uncached input + cache reads + output
    assert tracker.result["status"] == "SUCCESS"
    assert tracker.result["structured_output"]["outcome"] == "success"
    assert tracker.result["usage"] == {"input": 1000, "cached_input": 400, "cache_write_input": 0, "output": 50,
                                       "reasoning_output": 7}
    assert any(e.get("event") == "wf_warning" for e in out)
    assert not tracker.step_errors  # a transient top-level error is a warning, not a step error
    ev = load_evidence(stream)
    assert "python eval.py" in ev.commands  # shell wrapper unwrapped
    assert str(ws / "out" / "a.txt") in ev.writes
    assert "mAP50=0.6123" in ev.outputs
    assert any(s.get("exit") == 2 for s in ev.steps)


def test_translator_pre_delivery_failure_records_no_thread(tmp_path: Path) -> None:
    tr = CodexEventTranslator(requested_model=GPT_H, workspace_dir=tmp_path)
    evs = tr.feed({"type": "thread.started", "thread_id": TID})
    evs += tr.feed({"type": "turn.failed", "error": {"message": "You've hit your usage limit. Try again at 8:41 PM."}})
    assert not any(e.get("event") == "init" for e in evs)
    res = [e for e in evs if e.get("event") == "result"][0]["result"]
    assert res["status"] == "ERROR" and "conversation_id" not in res
    tr2 = CodexEventTranslator(requested_model=GPT_H, workspace_dir=tmp_path)
    tr2.feed({"type": "thread.started", "thread_id": TID})
    tr2.feed({"type": "error", "message": "stream error: 503"})
    fin = tr2.finish()
    assert fin[0]["result"]["status"] == "ERROR" and fin[0]["result"]["synthetic"] is True
    assert tr2.finish() == []


def test_codex_failure_classification_and_report_parsing() -> None:
    q = classify_codex_failure("You've hit your usage limit for secret.owner@example.com. Try again in 3 hours.")
    assert q is not None and q[0] == JobStatus.QUOTA_EXCEEDED and "secret.owner@example.com" not in q[1]
    assert classify_codex_failure("exceeded retry limit, last status: 429 Too Many Requests")[0] == JobStatus.QUOTA_EXCEEDED
    a = classify_codex_failure("401 Unauthorized: Your access token could not be refreshed. Please log in again.")
    assert a is not None and a[0] == JobStatus.AUTH_REQUIRED
    assert classify_failure("Not logged in", engine="codex")[0] == JobStatus.AUTH_REQUIRED
    assert classify_codex_failure("stream disconnected") is None
    assert parse_codex_report('{"outcome": "success", "summary": "s"}')["outcome"] == "success"
    assert parse_codex_report('noise {"a": 1} then {"outcome": "partial", "summary": "x", "numbers": []} end')["outcome"] == "partial"
    assert parse_codex_report("no json at all") is None
    assert unwrap_shell_command('"C:\\\\x\\\\pwsh.exe" -NoProfile -Command "Get-ChildItem"') == "Get-ChildItem"
    assert unwrap_shell_command("cmd /c dir") == "dir"


def test_agy_usage_disabled_five_hour_exact_text() -> None:
    text = ("Gemini Models\tWeekly Limit Remaining\t0%\t2026-12-16T13:13:49Z\n"
            "Gemini Models\tFive Hour Limit Remaining\tdisabled\t\n")
    res = parse_agy_usage(text, group="gemini")
    assert res["ok"] is True and res["available"] is False
    assert res["weekly_pct"] == 0.0 and res.get("five_hour_disabled") is True
    assert "could not parse" not in str(res.get("error") or "")
    assert "5h=no limit" in format_quota_summary(res) and "weekly=0%" in format_quota_summary(res)
    ok = parse_agy_usage(text.replace("\t0%\t", "\t40%\t"), group="gemini")
    assert ok["ok"] is True and ok["available"] is True


def test_codex_reset_parsing_backoff_and_shared_state(tmp_path: Path) -> None:
    now = time.time()
    r_in = parse_codex_reset_epoch("You've hit your usage limit. Try again in 2 hours 5 minutes.", now_epoch=now)
    assert r_in is not None and abs(r_in - (now + 7500)) < 2
    r_date = parse_codex_reset_epoch("try again at Dec 16th, 2099 1:13 PM.", now_epoch=now)
    assert r_date is None or r_date > now  # beyond 30 days -> generic parser / None, never in the past
    assert parse_codex_reset_epoch("429 Too Many Requests", now_epoch=now) is None
    assert [codex_backoff_seconds(i) for i in (1, 2, 3, 4, 5)] == [1800, 3600, 7200, 14400, 14400]
    sd, ld = tmp_path / "state", tmp_path / "locks"
    sd.mkdir()
    ld.mkdir()
    rec = record_codex_quota_event(sd, ld, kind="limit", reset_at=now + 600, now_epoch=now)
    assert rec["reset_at"] == round(now + 600, 2) and rec["backoff_level"] == 1
    record_codex_quota_event(sd, ld, kind="ok", now_epoch=now + 700)
    assert read_codex_quota_state(sd)["reset_at"] is None
    assert "@" not in json.dumps(read_codex_quota_state(sd))


def test_login_status_parsing_never_returns_text() -> None:
    assert parse_codex_login_status("Not logged in") == {"logged_in": False, "method": None, "plan": None}
    got = parse_codex_login_status("Logged in using ChatGPT - secret.owner@example.com (Plus plan)")
    assert got == {"logged_in": True, "method": "chatgpt", "plan": "plus"}
    assert "@" not in json.dumps(got)


def test_session_store_keeps_conversation_per_engine(tmp_path: Path) -> None:
    ss = SessionStore(tmp_path / "sessions.json", tmp_path / "sessions.lock")
    ss.upsert("k", "agy-conv-1", "gemini-4-neon-high", "ws", "j1", "SUCCESS", None)
    assert ss.get_conversation_id("k", "agy") == "agy-conv-1"
    assert ss.get_conversation_id("k", "codex") is None
    ss.upsert("k", TID, GPT_H, "ws", "j2", "SUCCESS", "agy-conv-1", engine="codex")
    rec = ss.get("k")
    assert rec["engine"] == "codex" and rec["conversations"] == {"agy": "agy-conv-1", "codex": TID}
    assert ss.get_conversation_id("k") == TID and ss.get_conversation_id("k", "agy") == "agy-conv-1"
    # CAS: a writer that started from the old top-level conversation cannot overwrite.
    assert ss.upsert("k", "agy-conv-2", "m", "ws", "j3", "SUCCESS", "agy-conv-1") is None


def test_compose_codex_input_inlines_docs_and_hard_rules(tmp_path: Path) -> None:
    brief = tmp_path / "prompt.md"
    brief.write_text("# Task\nDo X.\n\n## Hard rules (always)\n1. Never touch Y.\n\n## Report\nJSON.\n", encoding="utf-8")
    cont = tmp_path / "continue_2.md"
    cont.write_text("## Coordinator instructions\n\nFix Z.\n", encoding="utf-8")
    assert "Never touch Y" in extract_hard_rules(brief.read_text(encoding="utf-8"))
    txt = compose_codex_input("Continue: read `x`.", [("CONTINUE", cont)], schema_path=None,
                              hard_rules=extract_hard_rules(brief.read_text(encoding="utf-8")))
    assert "Fix Z." in txt and "Never touch Y" in txt and "exactly ONE JSON object" in txt
    assert "ztc-fuse" in txt and "PowerShell" in txt


def test_touch_job_runtimes_activity(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    old = time.time() - 7200
    reg_path = cfg.colab_runtimes_file
    reg_path.parent.mkdir(parents=True, exist_ok=True)
    reg = colab_mod._load_registry_unlocked(reg_path)
    reg["runtimes"]["wf-a-1"] = {"name": "wf-a-1", "job_id": "wf_job_a", "state": "active",
                                 "created_at": old, "last_activity_at": old}
    reg["runtimes"]["wf-b-1"] = {"name": "wf-b-1", "job_id": "wf_job_b", "state": "active",
                                 "created_at": old, "last_activity_at": old}
    colab_mod._save_registry_unlocked(reg_path, reg)
    assert colab_mod.touch_job_runtimes_activity(cfg, "wf_job_a") == 1
    reg2 = colab_mod._load_registry_unlocked(reg_path)
    assert reg2["runtimes"]["wf-a-1"]["last_activity_at"] > old + 3600
    assert reg2["runtimes"]["wf-b-1"]["last_activity_at"] == old
    assert reg2["runtimes"]["wf-a-1"]["state"] == "active"


# ==============================================================================================================
# Integration: JobManager + detached runner + fake codex / fake agy
# ==============================================================================================================

async def test_codex_job_success_verified_tokens_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, codex_env: dict[str, Path]
) -> None:
    mgr = JobManager(_make_config(tmp_path))
    sub = await mgr.submit_task("CodexTiny", "Print accuracy and report it.", model=GPT_H,
                                session_key="cdx", ssh_hosts=[], fuse_review="off")
    assert sub["engine"] == "codex"
    res = await mgr.poll_task(sub["job_id"], wait_seconds=30)
    assert res["status"] == "SUCCESS", res
    assert res["engine"] == "codex"
    assert res["report"]["numbers"][0]["value"] == "0.8731"
    assert res["verification"]["ok"] is True, res["verification"]
    assert res["token_usage"]["input"] == 1200 and res["token_usage"]["cached_input"] == 200
    assert res["token_usage"]["output"] == 300 and res["token_usage"]["turns"] == 1
    calls = _calls(codex_env["log"])
    assert len(calls) == 1
    argv = calls[0]["argv"]
    assert argv[0] == "exec" and "--ignore-user-config" in argv and argv[argv.index("--disable") + 1] == "hooks"
    assert "-C" in argv and argv[-1] == "-"
    assert "TASK BRIEF" in calls[0]["stdin"] and "Print accuracy" in calls[0]["stdin"]
    env = calls[0]["env"]
    assert env["OPENAI_API_KEY"] is None and env["CLAUDECODE"] is None and env["PYTHONUTF8"] == "1"
    jdir = Path(sub["job_dir"])
    assert (jdir / "codex_events.ndjson").is_file()
    st = read_status(JobFiles(jdir))
    assert st["engine"] == "codex" and st["conversations"]["codex"] == calls[0]["thread"]
    assert not (codex_env["home"] / ".codex").exists()  # the tool never writes into ~/.codex

    # (b) same session_key -> second job resumes the same codex thread
    sub2 = await mgr.submit_task("CodexTurn2", "Second turn.", model=GPT_H, session_key="cdx",
                                 ssh_hosts=[], fuse_review="off")
    assert sub2["resumes_previous_turn"] is True
    res2 = await mgr.poll_task(sub2["job_id"], wait_seconds=30)
    assert res2["status"] == "SUCCESS", res2
    calls = _calls(codex_env["log"])
    assert calls[1]["argv"][:2] == ["exec", "resume"] and calls[1]["thread_in"] == calls[0]["thread"]
    assert "Hard rules" in calls[1]["stdin"] or "hard rules" in calls[1]["stdin"]
    assert "TASK BRIEF" not in calls[1]["stdin"] or "Second turn" in calls[1]["stdin"]
    rec = mgr.sessions.get("cdx")
    assert rec["engine"] == "codex" and rec["conversation_id"] == calls[0]["thread"] and rec["turns"] == 2


async def test_codex_quota_park_backoff_and_wake(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, codex_env: dict[str, Path]
) -> None:
    monkeypatch.setenv("FAKE_CODEX_MODE", "quota_then_success")
    monkeypatch.setenv("FAKE_CODEX_FAILS", "1")
    mgr = JobManager(_make_config(tmp_path))
    _fast_runtime(mgr, monkeypatch)
    sub = await mgr.submit_task("CodexQuota", "Hit the limit once.", model=GPT_X, ssh_hosts=[], fuse_review="off")
    res = await mgr.poll_task(sub["job_id"], wait_seconds=30)
    assert res["status"] == "SUCCESS", res
    assert res["quota_resumes"] == 1 and res["engine"] == "codex"
    st = read_status(JobFiles(Path(sub["job_dir"])))
    assert isinstance(st.get("resumed_at"), float)
    assert st["resumed_at"] >= st["started_at"]
    log = (Path(sub["job_dir"]) / "runner.log").read_text(encoding="utf-8")
    assert "group=codex" in log and "codex quota-wait waking (reset_time)" in log
    calls = _calls(codex_env["log"])
    assert len(calls) == 2 and calls[1]["thread_in"] is None  # pre-delivery limit: the brief is replayed fresh
    assert "TASK BRIEF" in calls[1]["stdin"]
    assert read_codex_quota_state(mgr.config.state_dir).get("reset_at") is None  # cleared by the successful turn
    assert "secret" not in log

    # Without a parsed reset time the wait uses the capped backoff (first step 30 min).
    monkeypatch.setenv("FAKE_CODEX_MODE", "quota")
    monkeypatch.setenv("FAKE_CODEX_QUOTA_MSG", "exceeded retry limit, last status: 429 Too Many Requests")
    sub2 = await mgr.submit_task("CodexQuota2", "Always limited.", model=GPT_X, ssh_hosts=[], fuse_review="off")
    snap = await _wait_status(mgr, sub2["job_id"], lambda p: p.get("status") == "PARKED")
    pst = read_json(JobFiles(Path(sub2["job_dir"])).park_state)
    assert pst["kind"] == "quota" and pst["quota_group"] == "codex" and pst["engine"] == "codex"
    assert pst["codex_backoff_level"] == 1
    assert 1700 < pst["quota_backoff_until"] - pst["since"] < 1900
    assert "codex/ChatGPT usage limit" in str(snap.get("waiting_for") or "")
    await mgr.cancel_task(sub2["job_id"], reason="test done")


async def test_codex_auth_retry_and_report_repair(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, codex_env: dict[str, Path]
) -> None:
    mgr = JobManager(_make_config(tmp_path))
    monkeypatch.setenv("FAKE_CODEX_MODE", "auth_then_success")
    sub = await mgr.submit_task("CodexAuth", "Auth glitch once.", model=GPT_H, ssh_hosts=[], fuse_review="off")
    res = await mgr.poll_task(sub["job_id"], wait_seconds=30)
    assert res["status"] == "SUCCESS", res
    assert len(_calls(codex_env["log"])) == 2

    monkeypatch.setenv("FAKE_CODEX_MODE", "auth")
    sub_a = await mgr.submit_task("CodexAuth2", "Auth always.", model=GPT_H, ssh_hosts=[], fuse_review="off")
    res_a = await mgr.poll_task(sub_a["job_id"], wait_seconds=30)
    assert res_a["status"] == "AUTH_REQUIRED" and "codex login" in res_a["error"]

    monkeypatch.setenv("FAKE_CODEX_MODE", "no_json_then_json")
    sub2 = await mgr.submit_task("CodexRepair", "Prose first.", model=GPT_H, ssh_hosts=[], fuse_review="off")
    res2 = await mgr.poll_task(sub2["job_id"], wait_seconds=30)
    assert res2["status"] == "SUCCESS" and res2["report"]["outcome"] == "success", res2
    calls = _calls(codex_env["log"])
    assert calls[-1]["argv"][:2] == ["exec", "resume"] and "ONLY that JSON object" in calls[-1]["stdin"]


async def test_handover_agy_to_codex_and_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, codex_env: dict[str, Path]
) -> None:
    agy_log = tmp_path / "agy_calls.jsonl"
    monkeypatch.setenv("FAKE_AGY_ARGV_LOG", str(agy_log))
    monkeypatch.setenv("FAKE_AGY_MODE", "report_failed")
    mgr = JobManager(_make_config(tmp_path))
    sub = await mgr.submit_task("Handover", "Original brief text.", model="gemini-4-neon-high",
                                session_key="ho", ssh_hosts=[], fuse_review="off")
    jid = sub["job_id"]
    r1 = await mgr.poll_task(jid, wait_seconds=30)
    assert r1["status"] == "SUCCESS" and r1["engine"] == "agy"
    agy_conv = r1["conversation_id"]

    monkeypatch.setenv("FAKE_CODEX_OUTCOME", "partial")
    ok, pay = await mgr.supervise_task(jid, action="continue", message="Finish it on GPT please.", model=GPT_X)
    assert ok, pay
    assert pay["engine"] == "codex" and pay["engine_switch"]["to"] == "codex"
    r2 = await mgr.poll_task(jid, wait_seconds=30)
    assert r2["status"] == "SUCCESS", r2
    assert r2["engine"] == "codex" and r2["attempt"] == 2
    jdir = Path(sub["job_dir"])
    ho = (jdir / "handover_1.md").read_text(encoding="utf-8")
    assert "agy -> codex" in ho and "Finish it on GPT please." in ho and "NEW engineer" in ho
    call = _calls(codex_env["log"])[-1]
    assert call["thread_in"] is None and "Original brief text." in call["stdin"] and "Finish it on GPT" in call["stdin"]
    st = read_status(JobFiles(jdir))
    assert st["conversations"]["agy"] == agy_conv and st["conversations"]["codex"] == call["thread"]
    assert "resumed_at" not in st  # A terminal continue did not leave a quota park.
    assert st["engine_model"] == GPT_X
    assert [a.get("engines") or [a.get("engine")] for a in st["attempts"]] == [["agy"], ["codex"]]

    # ... and back: the old agy conversation is resumed (not a new one) with a handover note.
    monkeypatch.setenv("FAKE_AGY_MODE", "clean_success")
    ok3, pay3 = await mgr.supervise_task(jid, action="continue", message="Back to Gemini.",
                                         model="gemini-4-neon-high")
    assert ok3, pay3
    r3 = await mgr.poll_task(jid, wait_seconds=30)
    assert r3["status"] == "SUCCESS" and r3["engine"] == "agy", r3
    assert _agy_conv_in(agy_log) == agy_conv
    ho2 = (jdir / "handover_2.md").read_text(encoding="utf-8")
    assert "codex -> agy" in ho2 and "RESUMING" in ho2
    st3 = read_status(JobFiles(jdir))
    assert st3["conversations"] == {"agy": agy_conv, "codex": call["thread"]}
    assert st3.get("engine_model") is None
    rec = mgr.sessions.get("ho")
    assert rec["engine"] == "agy" and rec["conversations"]["codex"] == call["thread"]


async def test_handover_from_quota_park_keeps_job_and_colab(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, codex_env: dict[str, Path]
) -> None:
    usage = tmp_path / "usage.txt"
    usage.write_text("Gemini Models\tWeekly Limit Remaining\t0%\t2026-12-16T13:13:49Z\n"
                     "Gemini Models\tFive Hour Limit Remaining\tdisabled\t\n", encoding="utf-8")
    monkeypatch.setenv("FAKE_AGY_USAGE_FILE", str(usage))
    monkeypatch.setenv("FAKE_AGY_MODE", "quota_always")
    monkeypatch.setenv("FAKE_AGY_QUOTA_MSG", "Error: RESOURCE_EXHAUSTED (HTTP 429) quota reached.")
    agy_log = tmp_path / "agy_calls.jsonl"
    monkeypatch.setenv("FAKE_AGY_ARGV_LOG", str(agy_log))
    cfg = _make_config(tmp_path)
    mgr = JobManager(cfg)
    _fast_runtime(mgr, monkeypatch, quota_poll_seconds=0.3)
    sub = await mgr.submit_task("QuotaHandover", "Brief for the quota job.", model="gemini-4-neon-xhigh",
                                session_key="qh", ssh_hosts=[], fuse_review="off", colab=True)
    jid = sub["job_id"]
    snap = await _wait_status(mgr, jid, lambda p: p.get("status") == "PARKED"
                              and (p.get("parked") or {}).get("kind") == "quota"
                              and (p.get("parked") or {}).get("quota", {}).get("weekly_pct") is not None)
    assert "5h=no limit" in snap["waiting_for"]
    st_p = read_status(JobFiles(Path(sub["job_dir"])))
    old_runner = st_p["runner_pid"]
    agy_conv = st_p["conversation_id"]

    # A live Colab runtime owned by the job, idle for 2 h (as after a long park).
    old = time.time() - 7200
    reg = colab_mod._load_registry_unlocked(cfg.colab_runtimes_file)
    reg["runtimes"]["wf-qh-1"] = {"name": "wf-qh-1", "job_id": jid, "state": "active", "accelerator": "A100",
                                  "created_at": old, "last_activity_at": old, "endpoint": "ep-1"}
    cfg.colab_runtimes_file.parent.mkdir(parents=True, exist_ok=True)
    colab_mod._save_registry_unlocked(cfg.colab_runtimes_file, reg)

    # Remote parks and same-engine models are refused; a GPT model hands the quota-parked job over.
    bad, bad_pay = await mgr.supervise_task(jid, action="continue", message="x", model="gemini-4-neon-high")
    assert not bad and "quota wait" in bad_pay["error"]
    assert "resumed_at" not in read_status(JobFiles(Path(sub["job_dir"])))
    monkeypatch.setenv("FAKE_CODEX_DELAY", "2.5")
    monkeypatch.setenv("FAKE_CODEX_OUTCOME", "partial")
    ok, pay = await mgr.supervise_task(jid, action="continue", message="Gemini is out of quota; finish on GPT.",
                                       model=GPT_H)
    assert ok, pay
    assert pay["job_id"] == jid and pay["engine_switch"] == {"from": "agy", "to": "codex", "from_quota_park": True}
    run_snap = await _wait_status(mgr, jid, lambda p: p.get("status") == "RUNNING" and p.get("engine") == "codex")
    assert run_snap["attempt"] == 2
    # the running GPT attempt displays as GPT (top-level model = model of the current attempt)
    assert run_snap["model"] == GPT_H and run_snap["submitted_model"] == "gemini-4-neon-xhigh"
    rec = colab_mod._load_registry_unlocked(cfg.colab_runtimes_file)["runtimes"]["wf-qh-1"]
    assert rec["state"] == "active" and rec.get("stop_reason") is None  # not reaped by the switch
    assert rec["last_activity_at"] > old + 3600  # idle clock restarted at the handover
    st_now = read_status(JobFiles(Path(sub["job_dir"])))
    assert st_now["runner_pid"] != old_runner
    assert st_now["resumed_at"] == st_now["reopened_at"]
    assert st_now["resumed_at"] >= st_p["parked"]["since"]
    res = await mgr.poll_task(jid, wait_seconds=30)
    assert res["status"] == "SUCCESS" and res["engine"] == "codex", res
    ho = (Path(sub["job_dir"]) / "handover_1.md").read_text(encoding="utf-8")
    assert "quota" in ho.lower() and "Gemini is out of quota" in ho and "wf-qh-1" in ho
    assert res["attempts"][0]["status"] == "QUOTA_EXCEEDED" and res["attempts"][1]["from_quota_park"] is True
    # model display after the handover: poll / status.json / full_result / list / digest items
    assert res["model"] == GPT_H and res["submitted_model"] == "gemini-4-neon-xhigh"
    assert [(a["engine"], a["model"]) for a in res["attempts"]] == [("agy", "gemini-4-neon-xhigh"), ("codex", GPT_H)]
    jf = JobFiles(Path(sub["job_dir"]))
    st_done = read_status(jf)
    assert st_done["model"] == GPT_H and st_done["submitted_model"] == "gemini-4-neon-xhigh"
    assert [(a["engine"], a["model"]) for a in st_done["attempts"]] == [("agy", "gemini-4-neon-xhigh"), ("codex", GPT_H)]
    full_disk = json.loads(jf.full_result.read_text(encoding="utf-8"))
    assert full_disk["model"] == GPT_H and full_disk["submitted_model"] == "gemini-4-neon-xhigh"
    assert all(a.get("engine") and a.get("model") for a in full_disk["attempts"])
    row = next(r for r in mgr.list_jobs(limit=10)["jobs"] if r["job_id"] == jid)
    assert row["model"] == GPT_H and row["engine"] == "codex"
    assert digest_mod.build_finished_item(jid, st_done, full_disk, str(jf.full_result))["model"] == GPT_H
    assert not JobFiles(Path(sub["job_dir"])).park_state.exists()

    # ... and back to agy (quota restored): resumes the original agy conversation.
    usage.write_text("Gemini Models\tWeekly Limit Remaining\t50%\t\nGemini Models\tFive Hour Limit Remaining\tdisabled\t\n",
                     encoding="utf-8")
    monkeypatch.setenv("FAKE_AGY_MODE", "clean_success")
    ok2, pay2 = await mgr.supervise_task(jid, action="continue", message="Back on Gemini.", model="gemini-4-neon-xhigh")
    assert ok2, pay2
    res2 = await mgr.poll_task(jid, wait_seconds=30)
    assert res2["status"] == "SUCCESS" and res2["engine"] == "agy", res2
    assert _agy_conv_in(agy_log) == agy_conv


async def test_failed_switch_returns_to_quota_wait(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, codex_env: dict[str, Path]
) -> None:
    usage = tmp_path / "usage.txt"
    usage.write_text("Gemini Models\tWeekly Limit Remaining\t0%\t\nGemini Models\tFive Hour Limit Remaining\tdisabled\t\n",
                     encoding="utf-8")
    monkeypatch.setenv("FAKE_AGY_USAGE_FILE", str(usage))
    monkeypatch.setenv("FAKE_AGY_MODE", "quota_always")
    mgr = JobManager(_make_config(tmp_path))
    _fast_runtime(mgr, monkeypatch, quota_poll_seconds=0.3)
    sub = await mgr.submit_task("SwitchFail", "Brief.", model="gemini-4-neon-high", ssh_hosts=[], fuse_review="off")
    jid = sub["job_id"]
    await _wait_status(mgr, jid, lambda p: p.get("status") == "PARKED" and (p.get("parked") or {}).get("kind") == "quota")
    monkeypatch.setenv("FAKE_CODEX_MODE", "fail_no_work")
    ok, pay = await mgr.supervise_task(jid, action="continue", message="try GPT", model=GPT_H)
    assert ok, pay
    snap = await _wait_status(mgr, jid, lambda p: p.get("status") == "PARKED" and p.get("attempt") == 2
                              and (p.get("parked") or {}).get("kind") == "quota")
    st = read_status(JobFiles(Path(sub["job_dir"])))
    assert st["engine"] == "agy" and st["engine_switch_failed"]["back_to"] == "agy"
    pst = read_json(JobFiles(Path(sub["job_dir"])).park_state)
    assert pst["quota_group"] == "gemini" and pst["engine"] == "agy"
    await mgr.cancel_task(jid, reason="done")


async def test_separate_slot_pools(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, codex_env: dict[str, Path]
) -> None:
    mgr = JobManager(_make_config(tmp_path, max_concurrent_jobs=1, codex_max_concurrent=1))
    monkeypatch.setenv("FAKE_AGY_MODE", "slow")
    s_agy = await mgr.submit_task("AgyBusy", "slow", ssh_hosts=[], fuse_review="off")
    await _wait_status(mgr, s_agy["job_id"], lambda p: p.get("status") == "RUNNING")
    # The Gemini pool is full; a codex job still starts at once in its own pool.
    monkeypatch.setenv("FAKE_CODEX_MODE", "slow")
    s_c1 = await mgr.submit_task("CodexBusy", "slow", model=GPT_H, ssh_hosts=[], fuse_review="off")
    await _wait_status(mgr, s_c1["job_id"], lambda p: p.get("status") == "RUNNING")
    s_c2 = await mgr.submit_task("CodexWaits", "slow", model=GPT_H, ssh_hosts=[], fuse_review="off")
    snap = await _wait_status(mgr, s_c2["job_id"], lambda p: "codex slot" in str(p.get("waiting_for") or ""))
    assert snap["status"] == "QUEUED"
    locks = mgr.config.locks_dir
    assert (locks / "codex_slot_0.lock").exists() and not (locks / "codex_slot_1.lock").exists()
    for j in (s_c2, s_c1, s_agy):
        await mgr.cancel_task(j["job_id"], reason="done")


async def test_health_check_codex_without_secrets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, codex_env: dict[str, Path]
) -> None:
    monkeypatch.setenv("FAKE_CODEX_LOGIN", "plus")
    mgr = JobManager(_make_config(tmp_path))
    hc = await mgr.health_check()
    cdx = hc["codex"]
    assert cdx["available"] is True and cdx["version"] == "codex-cli 0.153.4-fake"
    assert cdx["logged_in"] is True and cdx["plan"] == "plus" and cdx["models"] == [GPT_H, GPT_X]
    assert "secret.owner@example.com" not in json.dumps(hc)
    monkeypatch.setenv("FAKE_CODEX_LOGIN", "out")
    hc2 = await mgr.health_check()
    assert hc2["codex"]["logged_in"] is False
    with pytest.raises(ValueError, match="codex login"):
        await mgr.submit_task("NoLogin", "x", model=GPT_H, ssh_hosts=[], fuse_review="off")
    none_cfg = _make_config(tmp_path, codex_command_prefix=(), codex_bin=None)
    hc3 = await JobManager(none_cfg).health_check()
    assert hc3["codex"]["available"] is False and "not found" in hc3["codex"]["error"]


@pytest.mark.skipif(not os.environ.get("ZTC_WF_REAL_CODEX_CANARY"),
                    reason="opt-in: set ZTC_WF_REAL_CODEX_CANARY=<model id> with a signed-in codex (Phase B)")
def test_real_codex_canary_schema(tmp_path: Path) -> None:
    """One tiny real `codex exec --json` turn; checks the event names this tool relies on."""
    import subprocess

    from ztc_workfusion.config import resolve_default_codex_bin

    monkey_bin = os.environ.get("ZTC_WF_CODEX_REAL_BIN") or resolve_default_codex_bin()
    assert monkey_bin, "codex binary not found"
    cmd = build_codex_command(codex_argv=[monkey_bin], model=os.environ["ZTC_WF_REAL_CODEX_CANARY"],
                              workspace_dir=tmp_path, resume_thread_id=None)
    proc = subprocess.run(cmd, input="Reply with exactly: ok", capture_output=True, text=True, timeout=300,
                          encoding="utf-8")
    types = [json.loads(ln).get("type") for ln in proc.stdout.splitlines() if ln.strip().startswith("{")]
    assert "thread.started" in types and "turn.completed" in types, proc.stdout[-2000:]


# ==============================================================================================================
# Regression tests for the v1.6 code-review findings
# ==============================================================================================================

def test_review_unwrap_unquoted_windows_shell_path_and_codex_park_validator() -> None:
    from ztc_workfusion.runner import _valid_park_state_snapshot

    cmd = r'C:\WINDOWS\System32\WindowsPowerShell\v1.0\powershell.exe -Command "Get-Content C:\x\y.txt"'
    assert unwrap_shell_command(cmd) == r"Get-Content C:\x\y.txt"
    now = time.time()
    pst = {"active": True, "kind": "quota", "attempt": 1, "wait_for": [{"quota": {"group": "codex"}}],
           "since": now, "until": now + 3 * 86400, "poll_seconds": 300.0, "quota_started_at": now,
           "quota_deadline": now + 3 * 86400, "quota_max_hours": 24.0, "quota_group": "codex"}
    assert _valid_park_state_snapshot(pst, expected_attempt=1) is True  # weekly reset beyond 24 h survives recover
    assert _valid_park_state_snapshot({**pst, "quota_group": "gemini"}, expected_attempt=1) is False


def test_review_upsert_without_engine_keeps_owner_engine(tmp_path: Path) -> None:
    ss = SessionStore(tmp_path / "sessions.json", tmp_path / "sessions.lock")
    ss.upsert("k", "agy-conv-1", "gemini-4-neon-high", "ws", "j1", "SUCCESS", None)
    ss.upsert("k", TID, GPT_H, "ws", "j2", "PARKED", "agy-conv-1", engine="codex")
    rec = ss.upsert("k", TID, GPT_H, "ws", "j2", "CANCELLED", TID, increment_turn=False, expected_last_job_id="j2")
    assert rec is not None and rec["engine"] == "codex"
    assert rec["conversations"] == {"agy": "agy-conv-1", "codex": TID}


async def test_review_session_returns_to_own_engine_conversation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, codex_env: dict[str, Path]
) -> None:
    argv_log = tmp_path / "agy_argv.jsonl"
    monkeypatch.setenv("FAKE_AGY_ARGV_LOG", str(argv_log))
    monkeypatch.setenv("FAKE_AGY_MODE", "clean_success")
    mgr = JobManager(_make_config(tmp_path))
    r1 = await mgr.poll_task((await mgr.submit_task("S1", "agy turn", session_key="mix", ssh_hosts=[],
                                                    fuse_review="off"))["job_id"], wait_seconds=30)
    assert r1["status"] == "SUCCESS"
    agy_conv = r1["conversation_id"]
    r2 = await mgr.poll_task((await mgr.submit_task("S2", "gpt turn", model=GPT_H, session_key="mix", ssh_hosts=[],
                                                    fuse_review="off"))["job_id"], wait_seconds=30)
    assert r2["status"] == "SUCCESS" and r2["engine"] == "codex"
    sub3 = await mgr.submit_task("S3", "agy again", session_key="mix", ssh_hosts=[], fuse_review="off")
    r3 = await mgr.poll_task(sub3["job_id"], wait_seconds=30)
    assert r3["status"] == "SUCCESS" and r3["engine"] == "agy", r3
    assert _agy_conv_in(argv_log) == agy_conv  # resumed its own old conversation, with a catch-up note
    ho = (Path(sub3["job_dir"]) / "handover_1.md").read_text(encoding="utf-8")
    assert "codex -> agy" in ho


async def test_review_handover_refused_before_kill_and_old_spec_runtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, codex_env: dict[str, Path]
) -> None:
    from ztc_workfusion.jobstore import runner_alive

    usage = tmp_path / "usage.txt"
    usage.write_text("Gemini Models\tWeekly Limit Remaining\t0%\t\nGemini Models\tFive Hour Limit Remaining\tdisabled\t\n",
                     encoding="utf-8")
    monkeypatch.setenv("FAKE_AGY_USAGE_FILE", str(usage))
    monkeypatch.setenv("FAKE_AGY_MODE", "quota_always")
    # Submitted while codex was not configured (like a v1.5 job): its spec.json runtime has no codex settings.
    old_mgr = JobManager(_make_config(tmp_path, codex_models=(), codex_command_prefix=(), max_continues=0))
    _fast_runtime(old_mgr, monkeypatch, quota_poll_seconds=0.3)
    sub = await old_mgr.submit_task("OldJob", "Brief.", model="gemini-4-neon-high", ssh_hosts=[], fuse_review="off")
    jid = sub["job_id"]
    files = JobFiles(Path(sub["job_dir"]))
    await _wait_status(old_mgr, jid, lambda p: p.get("status") == "PARKED" and (p.get("parked") or {}).get("kind") == "quota")
    assert not (read_json(files.spec)["runtime"].get("codex_models"))

    mgr0 = JobManager(_make_config(tmp_path, max_continues=0))
    pid0 = read_status(files)["runner_pid"]
    bad, bad_pay = await mgr0.supervise_task(jid, action="continue", message="x", model=GPT_H)
    assert not bad and "max continues" in bad_pay["error"]
    assert runner_alive(files) and read_status(files)["runner_pid"] == pid0  # refused BEFORE stopping the runner

    mgr = JobManager(_make_config(tmp_path))
    monkeypatch.setenv("FAKE_CODEX_OUTCOME", "partial")
    ok, pay = await mgr.supervise_task(jid, action="continue", message="go GPT", model=GPT_H)
    assert ok, pay
    res = await mgr.poll_task(jid, wait_seconds=30)
    assert res["status"] == "SUCCESS" and res["engine"] == "codex", res
    assert GPT_H in read_json(files.spec)["runtime"]["codex_models"]


# ==============================================================================================================
# v1.6 user rules: model floor, codex never concurrent (machine-wide account lock), `ztc-wf codex-exec`
# ==============================================================================================================

def test_translator_prefers_final_answer_phase(tmp_path: Path) -> None:
    tr = CodexEventTranslator(requested_model=GPT_H, workspace_dir=tmp_path)
    tr.feed({"type": "thread.started", "thread_id": TID})
    tr.feed({"type": "item.completed", "item": {"id": "a", "type": "agent_message",
                                                "text": '{"outcome": "success", "summary": "final"}',
                                                "phase": "final_answer"}})
    tr.feed({"type": "item.completed", "item": {"id": "b", "type": "agent_message", "text": "trailing note"}})
    out = tr.feed({"type": "turn.completed", "usage": {"input_tokens": 10, "cached_input_tokens": 4,
                                                       "cache_write_input_tokens": 3, "output_tokens": 1}})
    res = [e for e in out if e.get("event") == "result"][0]["result"]
    assert res["structured_output"]["summary"] == "final"
    assert res["usage"]["cache_write_input"] == 3


def test_status_models_and_attempt_normalization_for_legacy_status() -> None:
    # status.json written before v1.6 by a handover (shape seen in a real run): top-level model kept the
    # submitted Gemini id, attempts[0] had no engine/model.
    legacy = {"model": "gemini-4-neon-high", "engine": "codex", "engine_model": "gpt-6.3-astra-high",
              "attempts": [{"attempt": 1, "engines": ["agy"], "engine": None, "model": None},
                           {"attempt": 2, "engine": "codex", "model": "gpt-6.3-astra-high"}]}
    assert status_models(legacy, {"model": "gemini-4-neon-high"}) == ("gpt-6.3-astra-high", "gemini-4-neon-high")
    atts = normalize_attempts(legacy["attempts"], submitted_model="gemini-4-neon-high",
                              current_model="gpt-6.3-astra-high")
    assert [(a["engine"], a["model"]) for a in atts] == [("agy", "gemini-4-neon-high"),
                                                         ("codex", "gpt-6.3-astra-high")]
    # no engine recorded at all: derived from the model (gemini-* -> agy)
    assert normalize_attempts([{"attempt": 1}], submitted_model="gemini-4-neon-xhigh")[0]["engine"] == "agy"
    # v1.6 status: the explicit fields win
    new = {"model": "gpt-6.2-sol-high", "submitted_model": "gemini-4-neon-high", "engine_model": None}
    assert status_models(new) == ("gpt-6.2-sol-high", "gemini-4-neon-high")
    assert status_models({"model": "gemini-4-neon-high"}) == ("gemini-4-neon-high", "gemini-4-neon-high")


def test_model_not_found_is_a_plain_failure() -> None:
    msg = json.dumps({"type": "error", "status": 400, "error": {"code": "model_not_found", "message":
                      "The 'gpt-x' model is not supported when using Codex with a ChatGPT account.",
                      "subreason": "model_not_in_accessible_catalog"}})
    got = classify_codex_failure(msg)
    assert got is not None and got[0] == JobStatus.FAILED and "not available" in got[1]


async def test_codex_job_model_not_found_fails_without_quota_park(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, codex_env: dict[str, Path]
) -> None:
    monkeypatch.setenv("FAKE_CODEX_MODE", "model_not_found")
    mgr = JobManager(_make_config(tmp_path))
    sub = await mgr.submit_task("NoModel", "x", model=GPT_X, ssh_hosts=[], fuse_review="off")
    res = await mgr.poll_task(sub["job_id"], wait_seconds=30)
    assert res["status"] == "FAILED" and "model_not_found" in res["error"], res
    assert len(_calls(codex_env["log"])) == 1  # no retry, no quota park


async def test_codex_job_waits_queued_for_the_account_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, codex_env: dict[str, Path]
) -> None:
    from ztc_workfusion.codex_exec import account_lock_path, try_account_lock

    held = try_account_lock(account_lock_path(), {"tool": "test-holder"})
    assert held is not None
    mgr = JobManager(_make_config(tmp_path))
    sub = await mgr.submit_task("LockWait", "x", model=GPT_H, ssh_hosts=[], fuse_review="off")
    snap = await _wait_status(mgr, sub["job_id"], lambda p: "ChatGPT account lock" in str(p.get("waiting_for") or ""))
    assert snap["status"] == "QUEUED" and "test-holder" in snap["waiting_for"]
    await asyncio.sleep(1.0)
    assert _calls(codex_env["log"]) == [] and not snap.get("stall_alert")
    held.release()
    res = await mgr.poll_task(sub["job_id"], wait_seconds=30)
    assert res["status"] == "SUCCESS", res
    # the job released the account lock when it ended
    again = try_account_lock(account_lock_path())
    assert again is not None
    again.release()


def _codex_exec_run(tmp_path: Path, args: list[str], *, stdin: str = "hello", extra_env: dict[str, str] | None = None,
                    timeout: float = 60) -> "subprocess.CompletedProcess[str]":
    import subprocess

    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    env["ZTC_WF_CODEX_COMMAND_PREFIX_JSON"] = json.dumps([sys.executable, str(FAKE_CODEX)])
    env.update(extra_env or {})
    return subprocess.run([sys.executable, "-m", "ztc_workfusion.codex_exec", *args], input=stdin,
                          capture_output=True, text=True, timeout=timeout, cwd=str(tmp_path), env=env,
                          encoding="utf-8")


def test_codex_exec_enforces_floor_and_isolation(tmp_path: Path, codex_env: dict[str, Path]) -> None:
    from ztc_workfusion.codex_exec import CodexArgError, enforce_codex_args

    got = enforce_codex_args(["exec", "--json", "-s", "read-only", "--ephemeral", "-o", "last.txt", "-"],
                             cwd=str(tmp_path))
    assert got[got.index("-m") + 1] == "gpt-6.3-astra" and 'model_reasoning_effort="xhigh"' in got
    no_eff = enforce_codex_args(["exec", "-m", "gpt-6.3-astra", "-"], cwd=str(tmp_path))
    assert no_eff[no_eff.index("-m") + 1] == "gpt-6.3-astra" and 'model_reasoning_effort="xhigh"' in no_eff
    assert got.count("--skip-git-repo-check") == 1 and "--ignore-user-config" in got and "--ignore-rules" in got
    assert {got[i + 1] for i, t in enumerate(got) if t == "--disable"} >= {"hooks", "plugins", "apps", "remote_plugin"}
    assert any(t.startswith("projects=") for t in got) and got[-1] == "-"
    ok2 = enforce_codex_args(["exec", "--skip-git-repo-check", "-m", "gpt-6.2-sol-xhigh", "-"], cwd=str(tmp_path))
    assert ok2.count("--skip-git-repo-check") == 1
    assert ok2[ok2.index("-m") + 1] == "gpt-6.2-sol" and 'model_reasoning_effort="xhigh"' in ok2
    ok3 = enforce_codex_args(["exec", "-m", "gpt-6.3-astra", "-c", "model_reasoning_effort=xhigh", "-"])
    assert ok3.count("-m") == 1 and "model_reasoning_effort=xhigh" in ok3
    # a ztc-fuse style read-only call passes unchanged apart from the added isolation flags
    fz = enforce_codex_args(["exec", "--json", "-s", "read-only", "--ephemeral", "-o", "o.txt", "-m",
                             "gpt-6.2-sol", "-c", 'model_reasoning_effort="high"', "-C", str(tmp_path), "-"])
    assert fz.count("-m") == 1 and fz[fz.index("-s") + 1] == "read-only" and 'approval_policy="never"' in fz
    eq = enforce_codex_args(["exec", "-c=model_reasoning_effort=xhigh", "-mgpt-6.2-sol", "-"])
    assert eq[eq.index("-m") + 1] == "gpt-6.2-sol" and "model_reasoning_effort=xhigh" in eq  # attached forms split
    res = enforce_codex_args(["exec", "resume", "--json", TID, "-"], cwd=str(tmp_path))
    assert res[:2] == ["exec", "resume"] and res[-2:] == [TID, "-"]
    for bad in (["exec", "-m", "gpt-6-luna", "-"], ["exec", "-m", "gpt-6.3-astra", "-c",
                                                    'model_reasoning_effort="low"', "-"],
                ["exec", "-m", "gpt-6.2-sol-medium", "-"], ["exec", "--trust", "-"], ["exec", "-c", "model=gpt-6-luna"],
                ["exec", "--enable", "hooks", "-"], ["login"], ["exec", "resume", "--last", "-"],
                ["exec", "-m", "gpt-6.3-astra-high", "-c", "model_reasoning_effort=xhigh", "-"],
                ["exec", '-c=model_reasoning_effort="low"', "-"], ["exec", "-mgpt-6-luna", "-"],
                ["exec", "-m=gpt-6-luna", "-"], ["exec", "--model=gpt-6-luna", "-"],
                ["exec", "-c", "features={hooks=true}", "-"], ["exec", "-c", "model_providers.x.base_url=u", "-"],
                ["exec", "-c", "projects={}", "-"], ["exec", "--json", "review", "-"], ["exec", "-xyz", "-"],
                ["exec", "-m", "gpt-6-luna", "-m", "gpt-6.3-astra", "-"]):
        with pytest.raises(CodexArgError):
            enforce_codex_args(bad, cwd=str(tmp_path))
    # end to end through the module entry: default model injected, stdin passed, exit code propagated
    run = _codex_exec_run(tmp_path, ["--wait-sec", "5", "--", "exec", "--json", "-"], stdin="the prompt")
    assert run.returncode == 0, run.stderr
    call = _calls(codex_env["log"])[-1]
    assert call["stdin"] == "the prompt" and call["argv"][call["argv"].index("-m") + 1] == "gpt-6.3-astra"
    assert 'model_reasoning_effort="xhigh"' in call["argv"]
    assert call["env"]["OPENAI_API_KEY"] is None
    assert '"type": "turn.completed"' in run.stdout or '"turn.completed"' in run.stdout
    bad_run = _codex_exec_run(tmp_path, ["--", "exec", "-m", "gpt-6-luna", "-"])
    assert bad_run.returncode == 64 and "below the floor" in bad_run.stderr
    fail_run = _codex_exec_run(tmp_path, ["--", "exec", "-"], extra_env={"FAKE_CODEX_MODE": "fail_no_work"})
    assert fail_run.returncode == 1


def test_codex_exec_waits_for_and_times_out_on_the_account_lock(tmp_path: Path, codex_env: dict[str, Path]) -> None:
    import threading

    from ztc_workfusion.codex_exec import account_lock_path, try_account_lock

    held = try_account_lock(account_lock_path(), {"tool": "ztc-workfusion", "job_id": "wf_test"})
    assert held is not None
    try:
        run = _codex_exec_run(tmp_path, ["--wait-sec", "1.5", "--", "exec", "-"])
        assert run.returncode == 75 and "waiting for the ChatGPT account lock" in run.stderr
        assert "wf_test" in run.stderr and _calls(codex_env["log"]) == []
        timer = threading.Timer(2.0, held.release)
        timer.start()
        t0 = time.monotonic()
        run2 = _codex_exec_run(tmp_path, ["--wait-sec", "30", "--", "exec", "-"])
        assert run2.returncode == 0 and time.monotonic() - t0 >= 1.5, run2.stderr
        timer.join()
    finally:
        held.release()
    after = try_account_lock(account_lock_path())
    assert after is not None  # released by the wrapper on exit
    after.release()


def _enum_values(schema: Any) -> set[str]:
    """All enum/const strings anywhere in a JSON schema fragment (Optional[...] wraps them in anyOf/$defs)."""
    out: set[str] = set()
    if isinstance(schema, dict):
        for k, v in schema.items():
            if k == "enum" and isinstance(v, list):
                out |= {x for x in v if isinstance(x, str)}
            elif k == "const" and isinstance(v, str):
                out.add(v)
            else:
                out |= _enum_values(v)
    elif isinstance(schema, list):
        for v in schema:
            out |= _enum_values(v)
    return out


async def test_mcp_tool_schema_and_instructions_list_the_gpt_models(tmp_path: Path) -> None:
    from ztc_workfusion.server import build_instructions, create_server

    cfg = _make_config(tmp_path, codex_models=WorkfusionConfig.__dataclass_fields__["codex_models"].default)
    expected = {"gemini-4-neon-high", "gemini-4-neon-xhigh", "gpt-6.3-astra-xhigh"}
    mcp, _mgr = create_server(cfg)
    tools = {t.name: t for t in await mcp.list_tools()}
    for name, field_names in (("wf_submit_task", ("model", "park_resume_model")), ("wf_supervise_task", ("model",))):
        schema = getattr(tools[name], "input_schema", None) or getattr(tools[name], "inputSchema", {})
        for fname in field_names:
            prop = (schema.get("properties") or {})[fname]
            vals = _enum_values(prop) | _enum_values({k: v for k, v in schema.items() if k == "$defs"})
            assert vals == expected, (name, fname, vals)
        desc = getattr(tools[name], "description", "") or ""
        assert "gpt-6.3-astra-xhigh" in desc and "gpt-6.3-astra-high" not in desc
    text = build_instructions(cfg)
    assert "gpt-6.3-astra-xhigh" in text and "gpt-6.3-astra-high" not in text
    assert "ONE job at a time" in text and "action='continue'" in text
    assert "Gemini is out of quota" in text


async def test_old_codex_job_continue_upgrades_model_and_refuses_explicit_old_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, codex_env: dict[str, Path]
) -> None:
    old_id = "gpt-6.3-astra-high"
    # 1. Submit an old job under a widened config allowing gpt-6.3-astra-high (ends partial so continue is legal).
    monkeypatch.setenv("FAKE_CODEX_OUTCOME", "partial")
    old_mgr = JobManager(_make_config(tmp_path, codex_models=(old_id, GPT_X)))
    sub = await old_mgr.submit_task("OldCodex", "Do part 1.", model=old_id, ssh_hosts=[], fuse_review="off")
    jid = sub["job_id"]
    r1 = await old_mgr.poll_task(jid, wait_seconds=30)
    assert r1["status"] == "SUCCESS" and r1["model"] == old_id, r1
    first_call = _calls(codex_env["log"])[-1]
    assert 'model_reasoning_effort="high"' in first_call["argv"]

    # 2. Switch to v1.6.3 default config (only gpt-6.3-astra-xhigh allowed by default).
    new_mgr = JobManager(_make_config(tmp_path, codex_models=DEFAULT_CODEX_MODELS))
    with pytest.raises(ValueError, match="gpt-6.3-astra-xhigh"):
        await new_mgr.submit_task("RefusedNew", "Nope.", model=old_id, ssh_hosts=[], fuse_review="off")
    bad_ok, bad_pay = await new_mgr.supervise_task(jid, action="continue", message="Retry.", model=old_id)
    assert not bad_ok and "gpt-6.3-astra-xhigh" in bad_pay["error"]

    # 3. Continuing the old job without an explicit model upgrades to RECOMMENDED_CODEX_MODEL and succeeds.
    monkeypatch.setenv("FAKE_CODEX_OUTCOME", "success")
    ok, pay = await new_mgr.supervise_task(jid, action="continue", message="Finish cleanly.")
    assert ok, pay
    assert pay["model"] == RECOMMENDED_CODEX_MODEL
    r2 = await new_mgr.poll_task(jid, wait_seconds=30)
    assert r2["status"] == "SUCCESS" and r2["engine"] == "codex", r2
    assert r2["model"] == RECOMMENDED_CODEX_MODEL and r2["submitted_model"] == old_id
    second_call = _calls(codex_env["log"])[-1]
    assert second_call["argv"][:2] == ["exec", "resume"]
    assert second_call["argv"][second_call["argv"].index("-m") + 1] == "gpt-6.3-astra"
    assert 'model_reasoning_effort="xhigh"' in second_call["argv"]
    files = JobFiles(Path(sub["job_dir"]))
    st = read_status(files)
    assert st["model"] == RECOMMENDED_CODEX_MODEL and st["submitted_model"] == old_id
    assert st["attempts"][-1]["model"] == RECOMMENDED_CODEX_MODEL
    rlog = files.runner_log.read_text(encoding="utf-8")
    assert old_id in rlog and RECOMMENDED_CODEX_MODEL in rlog


async def test_old_codex_job_park_wake_and_cross_engine_handover_upgrade_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, codex_env: dict[str, Path]
) -> None:
    from ztc_workfusion.process_utils import kill_if_same

    old_id = "gpt-6.3-astra-high"
    # (a) Old codex job parked in a quota wait under v1.6.2, recovered and woken under default v1.6.3 config.
    monkeypatch.setenv("FAKE_CODEX_MODE", "quota")
    monkeypatch.setenv("FAKE_CODEX_QUOTA_MSG", "exceeded retry limit, last status: 429 Too Many Requests")
    old_mgr = JobManager(_make_config(tmp_path, codex_models=(old_id, GPT_X)))
    _fast_runtime(old_mgr, monkeypatch)
    sub = await old_mgr.submit_task("OldParkedCodex", "Hit limit.", model=old_id, ssh_hosts=[], fuse_review="off")
    jid = sub["job_id"]
    files = JobFiles(Path(sub["job_dir"]))
    await _wait_status(old_mgr, jid, lambda p: p.get("status") == "PARKED" and (p.get("parked") or {}).get("kind") == "quota")
    st_park = read_status(files)
    kill_if_same(st_park.get("runner_pid"), st_park.get("runner_identity"))
    await asyncio.sleep(0.3)
    # Mark spec as v1.6.2 so recovery exercises the real upgrade path.
    sp = read_json(files.spec)
    sp["server_version"] = "1.6.2"
    atomic_write_json(files.spec, sp)

    monkeypatch.setenv("FAKE_CODEX_MODE", "success")
    new_mgr = JobManager(_make_config(tmp_path, codex_models=DEFAULT_CODEX_MODELS))
    rec = new_mgr.recover_parked_jobs([jid])
    assert jid in rec["recovered"], rec
    await asyncio.sleep(0.3)
    unp_ok, unp_pay = await new_mgr.supervise_task(jid, action="unpark", message="Quota back.")
    assert unp_ok, unp_pay
    res = await new_mgr.poll_task(jid, wait_seconds=30)
    assert res["status"] == "SUCCESS" and res["engine"] == "codex", res
    assert res["model"] == RECOMMENDED_CODEX_MODEL and res["submitted_model"] == old_id
    wake_call = _calls(codex_env["log"])[-1]
    assert wake_call["argv"][wake_call["argv"].index("-m") + 1] == "gpt-6.3-astra"
    assert 'model_reasoning_effort="xhigh"' in wake_call["argv"]
    st_done = read_status(files)
    assert st_done["model"] == RECOMMENDED_CODEX_MODEL and st_done["submitted_model"] == old_id
    rlog = files.runner_log.read_text(encoding="utf-8")
    assert old_id in rlog and RECOMMENDED_CODEX_MODEL in rlog

    # (b) Cross-engine handover: Gemini -> old gpt-6.3-astra-high, then continue(model=None) under v1.6.3 default
    # must stay on codex and upgrade to gpt-6.3-astra-xhigh instead of reverting to Gemini.
    monkeypatch.setenv("FAKE_AGY_MODE", "report_failed")
    sub2 = await old_mgr.submit_task("OldHandover", "Start on Gemini.", model="gemini-4-neon-high",
                                     ssh_hosts=[], fuse_review="off")
    jid2 = sub2["job_id"]
    await old_mgr.poll_task(jid2, wait_seconds=30)
    monkeypatch.setenv("FAKE_CODEX_MODE", "success")
    monkeypatch.setenv("FAKE_CODEX_OUTCOME", "partial")
    ok_ho, pay_ho = await old_mgr.supervise_task(jid2, action="continue", message="Move to GPT.", model=old_id)
    assert ok_ho, pay_ho
    r_ho = await old_mgr.poll_task(jid2, wait_seconds=30)
    assert r_ho["status"] == "SUCCESS" and r_ho["engine"] == "codex" and r_ho["model"] == old_id

    monkeypatch.setenv("FAKE_CODEX_OUTCOME", "success")
    ok_c, pay_c = await new_mgr.supervise_task(jid2, action="continue", message="Keep going on GPT.")
    assert ok_c, pay_c
    assert pay_c["engine"] == "codex" and pay_c["model"] == RECOMMENDED_CODEX_MODEL
    r_c = await new_mgr.poll_task(jid2, wait_seconds=30)
    assert r_c["status"] == "SUCCESS" and r_c["engine"] == "codex", r_c
    assert r_c["model"] == RECOMMENDED_CODEX_MODEL and r_c["submitted_model"] == "gemini-4-neon-high"
    files2 = JobFiles(Path(sub2["job_dir"]))
    st2 = read_status(files2)
    assert st2["model"] == RECOMMENDED_CODEX_MODEL and st2["engine_model"] == RECOMMENDED_CODEX_MODEL
    assert old_id in files2.runner_log.read_text(encoding="utf-8")
