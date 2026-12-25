"""Unit tests for v1.7.0 Track A: dual-host config, anti-recursion, env scrubbing, agy/codex runners, schema, and engineering brief."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import pytest

from ztc_workfusion import config as cfg_mod
from ztc_workfusion.agy_runner import (
    StreamTracker,
    build_agy_command,
    build_clean_worker_env,
    build_effective_agy_settings,
    build_prompt_document,
)
from ztc_workfusion.brief_templates import BUILTIN_BRIEFS_DIR, BUILTIN_TEMPLATE_NAMES, expand_brief_template
from ztc_workfusion.codex_runner import build_codex_command, final_answer_rule
from ztc_workfusion.config import (
    DEFAULT_CODEX_HOST_MAX_RETURN_BYTES,
    DEFAULT_CODEX_HOST_MODEL,
    DEFAULT_CODEX_HOST_POLL_MAX_SEC,
    MAX_RETURN_BYTES_CAP,
    WorkfusionConfig,
    detect_host_client,
    resolve_default_codex_bin,
)
from ztc_workfusion.engines import (
    AGY_EXTRA_ALLOWED_MODELS,
    ENGINE_AGY,
    ENGINE_CODEX,
    agy_model_allowed,
    agy_model_has_effort_suffix,
    parse_agy_extra_models,
    parse_allowed_engines,
)
from ztc_workfusion.process_utils import truncate_json_payload, utf8_size

REPO_ROOT = Path(__file__).resolve().parents[1]


# ==============================================================================
# Engines & Gemini-only Luma Fence
# ==============================================================================

def test_agy_model_allowed_blocks_claude_and_gpt() -> None:
    assert agy_model_allowed("gemini-4-neon-high") is True
    assert agy_model_allowed("gemini-4-neon-xhigh") is True
    assert agy_model_allowed("gemini-4-hydrogen-xhigh") is True
    assert agy_model_allowed("gemini-pro-orchestrator-neon") is True
    for bad in (
        "claude-opus-5-5",
        "claude-sonnet-5-5-high",
        "gemini-claude-hybrid",
        "gemini-opus-test",
        "gpt-6.3-astra-xhigh",
        "codex-1",
        "",
        "../bad",
    ):
        assert agy_model_allowed(bad) is False, bad


def test_agy_effort_suffix_and_extra_models_parsing() -> None:
    assert agy_model_has_effort_suffix("gemini-4-neon-xhigh") is True
    assert agy_model_has_effort_suffix("gemini-4-neon-high") is True
    assert agy_model_has_effort_suffix("gemini-4-hydrogen-low") is True
    assert agy_model_has_effort_suffix("gemini-pro-orchestrator-neon") is False
    assert agy_model_has_effort_suffix("gemini-pro-orchestrator") is False

    extra = parse_agy_extra_models(
        "gemini-4-hydrogen-xhigh, claude-opus-5-5, gemini-pro-orchestrator-neon, "
        "gemini-4-hydrogen-xhigh, gpt-6.3-astra-xhigh, unknown-gemini-99"
    )
    assert extra == ("gemini-4-hydrogen-xhigh", "gemini-pro-orchestrator-neon")
    assert all(m in AGY_EXTRA_ALLOWED_MODELS for m in extra)


def test_parse_allowed_engines() -> None:
    assert parse_allowed_engines(None) == (ENGINE_AGY, ENGINE_CODEX)
    assert parse_allowed_engines("agy") == (ENGINE_AGY,)
    assert parse_allowed_engines("codex, agy, codex") == (ENGINE_CODEX, ENGINE_AGY)
    with pytest.raises(ValueError, match="Unsupported engine"):
        parse_allowed_engines("agy,bogus")


# ==============================================================================
# Dual-Host Config, Anti-Recursion & Defaults
# ==============================================================================

def test_codex_host_hard_disables_codex_engine_and_sets_thorough_defaults(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ZTC_WF_HOST_CLIENT", "codex")
    # Even if env tries to enable codex engine and models, Codex host MUST fail closed to agy only.
    monkeypatch.setenv("ZTC_WF_ALLOWED_ENGINES", "agy,codex")
    monkeypatch.setenv("ZTC_WF_CODEX_MODELS", "gpt-6.3-astra-xhigh")
    monkeypatch.setenv("ZTC_WF_CODEX", sys.executable)
    monkeypatch.delenv("ZTC_WF_DEFAULT_MODEL", raising=False)
    monkeypatch.delenv("ZTC_WF_MAX_RETURN_BYTES", raising=False)
    monkeypatch.delenv("ZTC_WF_POLL_MAX_SEC", raising=False)
    monkeypatch.delenv("ZTC_WF_SHELL", raising=False)

    cfg = WorkfusionConfig.from_env()
    assert cfg.host_client == "codex"
    assert cfg.allowed_engines == (ENGINE_AGY,)
    assert cfg.engine_allowed(ENGINE_AGY) is True
    assert cfg.engine_allowed(ENGINE_CODEX) is False
    assert cfg.codex_models == ()
    assert cfg.codex_bin is None
    assert cfg.all_models == ("gemini-4-neon-high", "gemini-4-neon-xhigh")
    assert cfg.default_model == DEFAULT_CODEX_HOST_MODEL == "gemini-4-neon-xhigh"
    assert cfg.max_return_bytes == DEFAULT_CODEX_HOST_MAX_RETURN_BYTES == 16384
    assert cfg.max_poll_wait_seconds == DEFAULT_CODEX_HOST_POLL_MAX_SEC == 55
    assert cfg.resolved_shell() == ("pwsh" if os.name == "nt" else "bash")

    with pytest.raises(ValueError, match="anti-recursion"):
        cfg.validate_model("gpt-6.3-astra-xhigh")


def test_codex_host_direct_constructor_anti_recursion(tmp_path: Path) -> None:
    cfg = WorkfusionConfig(
        host_client="gpt",  # alias -> codex
        allowed_engines=("agy", "codex"),
        codex_models=("gpt-6.3-astra-xhigh",),
        codex_command_prefix=(sys.executable, "fake_codex.py"),
        state_dir=tmp_path / "state",
    )
    assert cfg.host_client == "codex"
    assert cfg.allowed_engines == (ENGINE_AGY,)
    assert cfg.codex_models == ()
    assert cfg.codex_bin is None
    assert cfg.codex_command_prefix is None
    assert cfg.all_models == ("gemini-4-neon-high", "gemini-4-neon-xhigh")


def test_claude_host_ztc_wf_codex_off_clears_codex_models_unless_explicit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ZTC_WF_HOST_CLIENT", "claude")
    monkeypatch.setenv("ZTC_WF_CODEX", "off")
    monkeypatch.delenv("ZTC_WF_CODEX_MODELS", raising=False)
    cfg = WorkfusionConfig.from_env()
    assert cfg.codex_bin is None
    assert cfg.codex_models == ()
    assert cfg.all_models == ("gemini-4-neon-high", "gemini-4-neon-xhigh")
    assert cfg.default_model == "gemini-4-neon-high"
    assert cfg.max_return_bytes == 4096
    assert cfg.resolved_shell() == "bash"


def test_config_rejects_claude_model_in_agy_allowed_models(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Gemini models only"):
        WorkfusionConfig(allowed_models=("gemini-4-neon-high", "claude-opus-5-5"), state_dir=tmp_path / "s")


def test_max_return_bytes_cap_and_extra_agy_models_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ZTC_WF_HOST_CLIENT", "codex")
    monkeypatch.setenv("ZTC_WF_MAX_RETURN_BYTES", "999999")
    monkeypatch.setenv("ZTC_WF_AGY_EXTRA_MODELS", "gemini-4-hydrogen-xhigh,claude-opus-5-5")
    monkeypatch.setenv("ZTC_WF_DEFAULT_MODEL", "gemini-4-hydrogen-xhigh")
    monkeypatch.setenv("ZTC_WF_AGY_NO_SERVER", "1")
    monkeypatch.setenv("ZTC_WF_AGY_EFFORT", "max")
    monkeypatch.setenv("ZTC_WF_AGY_PRINT_TIMEOUT", "0s")
    monkeypatch.setenv("ZTC_WF_SHELL", "bash")

    cfg = WorkfusionConfig.from_env()
    assert cfg.max_return_bytes == MAX_RETURN_BYTES_CAP == 65536
    assert cfg.allowed_models == ("gemini-4-neon-high", "gemini-4-neon-xhigh", "gemini-4-hydrogen-xhigh")
    assert cfg.default_model == "gemini-4-hydrogen-xhigh"
    assert cfg.agy_no_server is True
    assert cfg.agy_effort == "max"
    assert cfg.agy_print_timeout == "0s"
    assert cfg.resolved_shell() == "bash"


def test_detect_host_client_auto_precedence(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ZTC_WF_HOST_CLIENT", raising=False)
    monkeypatch.delenv("CLAUDE_PID", raising=False)
    monkeypatch.delenv("CLAUDE_CODE_SESSION_ID", raising=False)
    monkeypatch.delenv("CODEX_THREAD_ID", raising=False)
    monkeypatch.setattr(cfg_mod, "_windows_ancestor_has_codex", lambda: False)

    assert detect_host_client("codex") == "codex"
    assert detect_host_client("gpt") == "codex"
    assert detect_host_client("claude") == "claude"
    with pytest.raises(ValueError, match="Unsupported host_client"):
        detect_host_client("invalid-host")

    monkeypatch.setenv("CODEX_THREAD_ID", "0199a213-81c0-7800-8aa1-bbab2a035a53")
    assert detect_host_client("auto") == "codex"

    monkeypatch.setenv("CLAUDE_CODE_SESSION_ID", "sess-123")
    assert detect_host_client("auto") == "claude"  # Claude env wins when both set


def test_resolve_default_codex_bin_prefers_min_version_over_stale_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("ZTC_WF_CODEX", raising=False)
    old_exe = tmp_path / "old" / "codex.exe"
    new_exe = tmp_path / "new" / "codex.exe"
    old_exe.parent.mkdir()
    new_exe.parent.mkdir()
    old_exe.write_bytes(b"MZ")
    new_exe.write_bytes(b"MZ")

    monkeypatch.setattr(cfg_mod, "_default_ztc_codex_candidate", lambda: str(new_exe))
    monkeypatch.setattr(cfg_mod.shutil, "which", lambda name: str(old_exe) if name == "codex.exe" else None)
    monkeypatch.setattr(cfg_mod, "resolve_native_codex", lambda p: str(p))
    monkeypatch.setattr(
        cfg_mod,
        "_probe_codex_bin_version_cached",
        lambda p: (0, 177, 3) if Path(p) == new_exe else (0, 153, 4),
    )
    assert resolve_default_codex_bin() == str(new_exe)

    # Even if PATH returns old first and ztc-codex returns None, old is still returned as single candidate.
    monkeypatch.setattr(cfg_mod, "_default_ztc_codex_candidate", lambda: None)
    assert resolve_default_codex_bin() == str(old_exe)


# ==============================================================================
# Engine-Aware Env Scrubbing & agy Settings / Command
# ==============================================================================

def test_engine_aware_env_scrubbing() -> None:
    dirty = {
        "PATH": r"C:\Windows\System32",
        "HTTP_PROXY": "http://127.0.0.1:7890",
        "CODEX_HOME": r"C:\Users\me\.codex",
        "CODEX_THREAD_ID": "tid-123",
        "CODEX_SESSION_ID": "sid-123",
        "CODEX_CI": "1",
        "CODEX_SANDBOX_NETWORK_DISABLED": "1",
        "CODEX_INTERNAL_ORIGINATOR_OVERRIDE": "codex",
        "CODEX_MANAGED_BY_NPM": "1",
        "CODEX_API_KEY": "sk-cdx",
        "OPENAI_API_KEY": "sk-oai",
        "OPENAI_ORG_ID": "org-123",
        "OPENAI_BASE_URL": "https://evil.example",
        "CLAUDECODE": "1",
        "ZTC_WF_JOB_ID": "wf_1",
    }
    # agy worker: strips ALL CODEX_* (including CODEX_HOME) and ALL OPENAI_*
    agy_env = build_clean_worker_env(dirty, engine="agy")
    assert agy_env["HTTP_PROXY"] == dirty["HTTP_PROXY"]
    assert agy_env["ZTC_WF_JOB_ID"] == "wf_1"
    for gone in (
        "CODEX_HOME", "CODEX_THREAD_ID", "CODEX_SESSION_ID", "CODEX_CI",
        "CODEX_SANDBOX_NETWORK_DISABLED", "CODEX_INTERNAL_ORIGINATOR_OVERRIDE",
        "CODEX_MANAGED_BY_NPM", "CODEX_API_KEY",
        "OPENAI_API_KEY", "OPENAI_ORG_ID", "OPENAI_BASE_URL", "CLAUDECODE",
    ):
        assert gone not in agy_env, gone

    # codex worker: keeps ONLY CODEX_HOME; strips parent session/sandbox/API vars
    cdx_env = build_clean_worker_env(dirty, engine="codex")
    assert cdx_env["CODEX_HOME"] == dirty["CODEX_HOME"]
    for gone in (
        "CODEX_THREAD_ID", "CODEX_SESSION_ID", "CODEX_CI",
        "CODEX_SANDBOX_NETWORK_DISABLED", "CODEX_INTERNAL_ORIGINATOR_OVERRIDE",
        "CODEX_MANAGED_BY_NPM", "CODEX_API_KEY",
        "OPENAI_API_KEY", "OPENAI_ORG_ID", "OPENAI_BASE_URL", "CLAUDECODE",
    ):
        assert gone not in cdx_env, gone


def test_build_effective_agy_settings_denies_fuse_when_off(tmp_path: Path) -> None:
    base = REPO_ROOT / "config" / "agy_worker_settings.json"
    jdir = tmp_path / "job"
    jdir.mkdir()

    # fuse_mode="auto" -> returns base unchanged without creating extra file
    p_auto = build_effective_agy_settings(base, jdir, fuse_mode="auto", fuse_mcp_name="ztc-fuse")
    assert p_auto == base
    assert not (jdir / "agy_settings.json").exists()

    # fuse_mode="off" -> writes per-job settings with permissions.deny=["mcp(ztc-fuse/*)"]
    p_off = build_effective_agy_settings(base, jdir, fuse_mode="off", fuse_mcp_name="ztc-fuse")
    assert p_off == jdir / "agy_settings.json"
    data = json.loads(p_off.read_text(encoding="utf-8"))
    assert data["toolPermission"] == "always-proceed"
    assert "mcp(ztc-fuse/*)" in data["permissions"]["deny"]
    assert not any(k.startswith("$") for k in data)
    # Repo base file untouched
    assert "permissions" not in json.loads(base.read_text(encoding="utf-8"))


def test_build_agy_command_effort_conflict_guard_and_flags(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    jd = tmp_path / "job"
    jd.mkdir()
    prompt = jd / "prompt.md"
    prompt.write_text("hi", encoding="utf-8")

    # Model WITH effort suffix (-xhigh): MUST NOT emit --effort (prevents agy 1.6.1 RC=1 conflict!)
    cmd_suffixed = build_agy_command(
        agy_argv=["agy.exe"], prompt_file=prompt, model="gemini-4-neon-xhigh",
        workspace_dir=ws, job_dir=jd, schema_path=None, settings_path=None,
        disable_slash_commands=True, skip_permissions=False, resume_conversation_id=None,
        effort="max", no_server=True, print_timeout="0s",
    )
    assert "--effort" not in cmd_suffixed
    assert "--no-server" in cmd_suffixed
    assert cmd_suffixed[cmd_suffixed.index("--print-timeout") + 1] == "0s"

    # Model WITHOUT effort suffix: emits --effort
    cmd_unsuffixed = build_agy_command(
        agy_argv=["agy.exe"], prompt_file=prompt, model="gemini-pro-orchestrator-neon",
        workspace_dir=ws, job_dir=jd, schema_path=None, settings_path=None,
        disable_slash_commands=True, skip_permissions=False, resume_conversation_id=None,
        effort="xhigh", no_server=False, print_timeout=None,
    )
    assert cmd_unsuffixed[cmd_unsuffixed.index("--effort") + 1] == "xhigh"
    assert "--no-server" not in cmd_unsuffixed
    assert "--print-timeout" not in cmd_unsuffixed


def test_codex_command_keeps_ignore_user_config_without_mcp_stub(tmp_path: Path) -> None:
    cmd = build_codex_command(
        codex_argv=["codex.exe"], model="gpt-6.3-astra-xhigh", workspace_dir=tmp_path, resume_thread_id=None
    )
    assert "--ignore-user-config" in cmd
    # Verified in live probe: `-c mcp_servers.ztc_workfusion.enabled=false` crashes with --ignore-user-config
    assert not any("ztc_workfusion" in tok or "ztc-workfusion" in tok for tok in cmd)
    assert "details" in final_answer_rule(None)


def test_stream_tracker_records_thinking_tokens_and_usage() -> None:
    tr = StreamTracker(100, 10)
    tr.feed({
        "event": "step_update",
        "step_update": {
            "step_index": 1, "state": "DONE", "step_type": "agent_response",
            "usage": {"input_tokens": 500, "output_tokens": 120, "thinking_tokens": 3400, "cache_read_tokens": 100},
        },
    })
    assert tr.tokens == 720  # unchanged semantics (input + output + cache_read)
    assert tr.thinking_tokens == 3400

    tr.feed({
        "event": "result",
        "result": {
            "conversation_id": "conv-1", "status": "SUCCESS",
            "usage": {
                "input_tokens": 1200, "output_tokens": 450, "thinking_tokens": 5200,
                "cache_read_tokens": 300, "total_tokens": 7150,
            },
        },
    })
    assert tr.thinking_tokens == 5200
    assert tr.result_usage == {
        "input_tokens": 1200, "output_tokens": 450, "thinking_tokens": 5200,
        "cache_read_tokens": 300, "total_tokens": 7150,
    }
    snap = tr.to_snapshot()
    assert snap["thinking_tokens"] == 5200
    tr2 = StreamTracker(100, 10)
    tr2.restore_snapshot(snap)
    assert tr2.thinking_tokens == 5200


# ==============================================================================
# Schema, Brief Template, Prompt Framing & Truncation Hint
# ==============================================================================

def test_schema_and_engineering_brief_template(tmp_path: Path) -> None:
    schema = json.loads((REPO_ROOT / "schemas" / "cv_report_schema.json").read_text(encoding="utf-8"))
    assert schema["required"] == ["outcome", "summary"]
    assert "details" in schema["properties"]
    assert schema["properties"]["details"]["type"] == "string"

    assert "engineering" in BUILTIN_TEMPLATE_NAMES
    eng_path = BUILTIN_BRIEFS_DIR / "engineering.md"
    raw = eng_path.read_bytes()
    assert len(raw) <= 2500
    res = expand_brief_template("engineering", "Implement feature X with full tests.", workspace_dir=tmp_path)
    assert "Implement feature X with full tests." in res.expanded
    assert "quality over speed" in res.expanded.lower()


def test_local_prompt_omits_remote_gq_clutter_and_blocks_codex_fuse(tmp_path: Path) -> None:
    doc_local = build_prompt_document(
        job_id="wf_20261224_000000_aaaaaa", task_title="Local Refactor", task_spec="Refactor foo.py",
        model="gemini-4-neon-xhigh", job_dir=tmp_path, ssh_hosts=(), read_only=False,
        fuse_review="auto", fuse_review_focus=None, fuse_mcp_name="ztc-fuse", max_fuse_review_calls=2,
        host_client="codex",
    )
    assert 'NEVER invoke `ztc-fuse` with backend "codex"' in doc_local
    assert "Never truncate fact-gathering" in doc_local
    assert "AGENTS.md" in doc_local
    assert "server_jobs" not in doc_local  # local-only job omits remote gq/server_jobs rule
    assert "Run local build, test, and verification commands thoroughly" in doc_local


def test_truncate_json_payload_drops_details_first_and_adds_hint() -> None:
    payload: dict[str, Any] = {
        "job_id": "wf_20261224_000000_bbbbbb",
        "status": "SUCCESS",
        "attempt": 1,
        "verification": {"ok": True, "flags": []},
        "full_result_file": "D:/ws/.workfusion/jobs/wf_20261224_000000_bbbbbb/full_result.json",
        "job_dir": "D:/ws/.workfusion/jobs/wf_20261224_000000_bbbbbb",
        "report": {
            "outcome": "success",
            "summary": "Core summary kept intact.",
            "details": "Detailed walkthrough. " * 300,
            "checks": [{"name": "pytest", "result": "pass", "detail": "42 passed"}],
        },
    }
    # Under generous Codex budget (16 KB), full details survive untouched.
    generous = truncate_json_payload(payload, 16384)
    assert generous is payload and "truncated" not in generous

    # Under tight Claude budget (4 KB), details is dropped first while summary and checks survive intact!
    tight = truncate_json_payload(payload, 4096)
    assert utf8_size(tight) <= 4096
    assert tight["truncated"] is True
    assert "wf_read_artifact" in tight.get("truncated_hint", "")
    assert tight["report"]["summary"] == "Core summary kept intact."
    assert tight["report"]["checks"] == [{"name": "pytest", "result": "pass", "detail": "42 passed"}]
    assert "details" not in tight["report"]


# ==============================================================================
# Red-Team Regression Tests (P1 #4A, P2 #5)
# ==============================================================================

def test_build_effective_agy_settings_fail_closed_and_validates(tmp_path: Path) -> None:
    # 1. None base_settings_path with fuse_mode="off" synthesizes per-job settings (fail closed)
    j1 = tmp_path / "j1"
    j1.mkdir()
    p1 = build_effective_agy_settings(None, j1, fuse_mode="off", fuse_mcp_name="ztc-fuse")
    assert p1 == j1 / "agy_settings.json"
    d1 = json.loads(p1.read_text(encoding="utf-8"))
    assert d1["permissions"]["deny"] == ["mcp(ztc-fuse/*)"]

    # 2. Missing / malformed JSON base settings with fuse_mode="off" fails closed
    j2 = tmp_path / "j2"
    j2.mkdir()
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    p2 = build_effective_agy_settings(bad_json, j2, fuse_mode="off", fuse_mcp_name="ztc-fuse")
    assert p2 == j2 / "agy_settings.json"
    assert json.loads(p2.read_text(encoding="utf-8"))["permissions"]["deny"] == ["mcp(ztc-fuse/*)"]

    # 3. Non-list string permissions.deny is NOT iterated character-by-character
    j3 = tmp_path / "j3"
    j3.mkdir()
    str_deny = tmp_path / "str_deny.json"
    str_deny.write_text(json.dumps({"toolPermission": "always-proceed", "permissions": {"deny": "mcp(other/*)"}}), encoding="utf-8")
    p3 = build_effective_agy_settings(str_deny, j3, fuse_mode="off", fuse_mcp_name="ztc-fuse")
    assert p3 == j3 / "agy_settings.json"
    d3 = json.loads(p3.read_text(encoding="utf-8"))
    assert d3["permissions"]["deny"] == ["mcp(ztc-fuse/*)"]

    # 4. Malformed fuse_mcp_name raises ValueError
    with pytest.raises(ValueError, match="Invalid fuse_mcp_name"):
        build_effective_agy_settings(None, j3, fuse_mode="off", fuse_mcp_name="ztc-fuse) bad")
    with pytest.raises(ValueError, match="Invalid fuse_mcp_name"):
        build_effective_agy_settings(None, j3, fuse_mode="off", fuse_mcp_name="")


def test_codex_exec_anti_recursion_guards(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    from ztc_workfusion import codex_exec

    lock_called = False

    def _forbid_lock(*_a: Any, **_k: Any) -> Any:
        nonlocal lock_called
        lock_called = True
        raise AssertionError("acquire_account_lock must NOT be called when anti-recursion blocks")

    monkeypatch.setattr(codex_exec, "acquire_account_lock", _forbid_lock)

    # 1. ZTC_WF_JOB_ID set -> refused before lock
    monkeypatch.setenv("ZTC_WF_JOB_ID", "wf_outer_1")
    monkeypatch.delenv("ZTC_WF_HOST_CLIENT", raising=False)
    monkeypatch.delenv("ZTC_WF_ALLOWED_ENGINES", raising=False)
    assert codex_exec.run_codex_exec(["exec", "hi"]) == codex_exec.EXIT_USAGE
    assert "ZTC_WF_JOB_ID" in capsys.readouterr().err
    assert lock_called is False

    # 2. ZTC_WF_HOST_CLIENT=codex -> refused before lock
    monkeypatch.delenv("ZTC_WF_JOB_ID", raising=False)
    monkeypatch.setenv("ZTC_WF_HOST_CLIENT", "codex")
    assert codex_exec.run_codex_exec(["exec", "hi"]) == codex_exec.EXIT_USAGE
    assert "ZTC_WF_HOST_CLIENT" in capsys.readouterr().err
    assert lock_called is False

    # 3. ZTC_WF_ALLOWED_ENGINES=agy -> refused before lock
    monkeypatch.delenv("ZTC_WF_HOST_CLIENT", raising=False)
    monkeypatch.setenv("ZTC_WF_ALLOWED_ENGINES", "agy")
    assert codex_exec.run_codex_exec(["exec", "hi"]) == codex_exec.EXIT_USAGE
    assert "ZTC_WF_ALLOWED_ENGINES" in capsys.readouterr().err
    assert lock_called is False

