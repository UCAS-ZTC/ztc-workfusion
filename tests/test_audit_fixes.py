"""Regression tests for security, reliability, and hygiene audit fixes."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from ztc_workfusion import colab_drive, colab_relay, fsutil, server
from ztc_workfusion.agy_runner import build_agy_command, build_clean_worker_env
from ztc_workfusion.codex_exec import CodexArgError, enforce_codex_args
from ztc_workfusion.codex_runner import build_codex_command
from ztc_workfusion.config import COLAB_WORKER_STRIP_PREFIXES, WorkfusionConfig
from ztc_workfusion.job_manager import JobManager
from ztc_workfusion.jobstore import JobFiles, append_supervisor_decision, record_flag_verdict
from ztc_workfusion.session_store import SessionStore

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_cfg(tmp_path: Path, **overrides: Any) -> WorkfusionConfig:
    ws = tmp_path / "ws"
    ws.mkdir(parents=True, exist_ok=True)
    defaults: dict[str, Any] = dict(
        agy_bin=sys.executable,
        python_exe=sys.executable,
        allowed_ssh_hosts=(),
        default_ssh_hosts=(),
        default_workspace=str(ws),
        state_dir=tmp_path / "state",
        schema_path=REPO_ROOT / "schemas" / "cv_report_schema.json",
        agy_settings_path=REPO_ROOT / "config" / "agy_worker_settings.json",
        agy_mcp_config=tmp_path / "no_mcp.json",
        verify_remote=False,
        codex_models=("gpt-6.3-astra-xhigh",),
    )
    defaults.update(overrides)
    return WorkfusionConfig(**defaults)


def test_clean_worker_env_scrubs_cross_engine_and_cloud_secrets() -> None:
    dirty = {
        "PATH": r"C:\Windows\System32",
        "USERPROFILE": r"C:\Users\me",
        "HTTP_PROXY": "http://127.0.0.1:7890",
        "HTTPS_PROXY": "http://127.0.0.1:7890",
        "CODEX_HOME": r"C:\Users\me\.codex",
        "ZTC_WF_JOB_ID": "wf_123",
        "ZTC_WF_JOB_DIR": r"D:\jobs\wf_123",
        "ZTC_WF_STATE_DIR": r"D:\state",
        # Must ALL be scrubbed across ALL engines:
        "CLAUDECODE": "1",
        "ANTHROPIC_API_KEY": "sk-ant-x",
        "GEMINI_API_KEY": "gem-x",
        "GOOGLE_API_KEY": "goog-x",
        "GOOGLE_APPLICATION_CREDENTIALS": r"C:\creds.json",
        "ZTC_FUSE_TOKEN": "fuse-x",
        "GITHUB_TOKEN": "ghp_x",
        "HF_TOKEN": "hf_x",
        "HUGGING_FACE_HUB_TOKEN": "hf2_x",
        "AWS_SECRET_ACCESS_KEY": "aws-x",
        "AWS_ACCESS_KEY_ID": "akia-x",
        "OPENAI_API_KEY": "sk-oai-x",
        "CODEX_API_KEY": "sk-cdx-x",
        "OPENAI_BASE_URL": "https://evil.example",
        "ZTC_WF_COLAB_QUOTA_PROJECT": "proj",
        "ZTC_WF_DRIVE_WORKER_WRITE": "full",
        "ZTC_WF_DATA_DRIVE_REMOTE": "wfdrive",
        "ZTC_WF_RCLONE": "rclone.exe",
        "ZTC_WF_PUSH_MAX_GB": "10",
        "ZTC_WF_PUSH_STALL_S": "60",
        "RCLONE_CONFIG_PASS": "secret",
    }
    cleaned = build_clean_worker_env(dirty)
    for kept in ("PATH", "USERPROFILE", "HTTP_PROXY", "HTTPS_PROXY", "CODEX_HOME",
                 "ZTC_WF_JOB_ID", "ZTC_WF_JOB_DIR", "ZTC_WF_STATE_DIR"):
        assert cleaned[kept] == dirty[kept], kept
    for gone in (
        "CLAUDECODE", "ANTHROPIC_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY",
        "GOOGLE_APPLICATION_CREDENTIALS", "ZTC_FUSE_TOKEN", "GITHUB_TOKEN", "HF_TOKEN",
        "HUGGING_FACE_HUB_TOKEN", "AWS_SECRET_ACCESS_KEY", "AWS_ACCESS_KEY_ID",
        "OPENAI_API_KEY", "CODEX_API_KEY", "OPENAI_BASE_URL",
        "ZTC_WF_COLAB_QUOTA_PROJECT", "ZTC_WF_DRIVE_WORKER_WRITE", "ZTC_WF_DATA_DRIVE_REMOTE",
        "ZTC_WF_RCLONE", "ZTC_WF_PUSH_MAX_GB", "ZTC_WF_PUSH_STALL_S", "RCLONE_CONFIG_PASS",
    ):
        assert gone not in cleaned, gone
    assert all(any(k.startswith(p) for p in COLAB_WORKER_STRIP_PREFIXES) for k in ("ZTC_WF_COLAB_X", "RCLONE_Y"))


def test_codex_command_env_policy_and_sandbox_modes(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    tid = "0199a213-81c0-7800-8aa1-bbab2a035a53"

    # Default write job: re-enables default secret excludes and does NOT force inherit="all"
    wr = build_codex_command(
        codex_argv=["codex.exe"], model="gpt-6.3-astra-xhigh", workspace_dir=ws, resume_thread_id=None
    )
    assert "shell_environment_policy.ignore_default_excludes=false" in wr
    assert not any("ignore_default_excludes=true" in t for t in wr)
    assert not any("shell_environment_policy.inherit" in t for t in wr)
    assert "--dangerously-bypass-approvals-and-sandbox" in wr

    # Write job with bypass disabled: workspace-write + approval_policy="never"
    wr_sb = build_codex_command(
        codex_argv=["codex.exe"], model="gpt-6.3-astra-xhigh", workspace_dir=ws,
        resume_thread_id=None, bypass_sandbox=False,
    )
    assert "--dangerously-bypass-approvals-and-sandbox" not in wr_sb
    assert wr_sb[wr_sb.index("-s") + 1] == "workspace-write"
    assert 'approval_policy="never"' in wr_sb

    # Read-only new job: ALWAYS read-only sandbox even if bypass_sandbox=True
    ro = build_codex_command(
        codex_argv=["codex.exe"], model="gpt-6.3-astra-xhigh", workspace_dir=ws,
        resume_thread_id=None, read_only=True, bypass_sandbox=True,
    )
    assert "--dangerously-bypass-approvals-and-sandbox" not in ro
    assert ro[ro.index("-s") + 1] == "read-only"
    assert 'approval_policy="never"' in ro

    # Read-only resume job: uses -c sandbox_mode="read-only" (resume has no -s)
    ro_res = build_codex_command(
        codex_argv=["codex.exe"], model="gpt-6.3-astra-xhigh", workspace_dir=ws,
        resume_thread_id=tid, read_only=True, bypass_sandbox=True,
    )
    assert "--dangerously-bypass-approvals-and-sandbox" not in ro_res
    assert "-s" not in ro_res
    assert 'sandbox_mode="read-only"' in ro_res
    assert 'approval_policy="never"' in ro_res


def test_codex_exec_refuses_bypass_with_read_only_and_enables_default_excludes(tmp_path: Path) -> None:
    got = enforce_codex_args(["exec", "-s", "read-only", "-"], cwd=str(tmp_path))
    assert "shell_environment_policy.ignore_default_excludes=false" in got
    with pytest.raises(CodexArgError, match="read-only"):
        enforce_codex_args(
            ["exec", "--dangerously-bypass-approvals-and-sandbox", "-s", "read-only", "-"],
            cwd=str(tmp_path),
        )
    with pytest.raises(CodexArgError, match="read-only"):
        enforce_codex_args(
            ["exec", "--dangerously-bypass-approvals-and-sandbox", "-c", 'sandbox_mode="read-only"', "-"],
            cwd=str(tmp_path),
        )


def test_agy_command_read_only_suppresses_skip_permissions(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    jd = tmp_path / "job"
    jd.mkdir()
    prompt = jd / "prompt.md"
    prompt.write_text("hi", encoding="utf-8")

    wr = build_agy_command(
        agy_argv=["agy.exe"], prompt_file=prompt, model="gemini-4-neon-high",
        workspace_dir=ws, job_dir=jd, schema_path=None, settings_path=None,
        disable_slash_commands=True, skip_permissions=True, resume_conversation_id=None,
        read_only=False,
    )
    assert "--dangerously-skip-permissions" in wr
    assert "--sandbox" not in wr

    ro = build_agy_command(
        agy_argv=["agy.exe"], prompt_file=prompt, model="gemini-4-neon-high",
        workspace_dir=ws, job_dir=jd, schema_path=None, settings_path=None,
        disable_slash_commands=True, skip_permissions=True, resume_conversation_id=None,
        read_only=True, sandbox_read_only=False,
    )
    assert "--dangerously-skip-permissions" not in ro
    assert "--sandbox" not in ro

    ro_sb = build_agy_command(
        agy_argv=["agy.exe"], prompt_file=prompt, model="gemini-4-neon-high",
        workspace_dir=ws, job_dir=jd, schema_path=None, settings_path=None,
        disable_slash_commands=True, skip_permissions=True, resume_conversation_id=None,
        read_only=True, sandbox_read_only=True,
    )
    assert "--dangerously-skip-permissions" not in ro_sb
    assert "--sandbox" in ro_sb


def test_fsutil_fsync_cleanup_and_strict_read_json(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    target = tmp_path / "data.json"
    fsync_calls: list[int] = []
    real_fsync = os.fsync
    monkeypatch.setattr(os, "fsync", lambda fd: (fsync_calls.append(fd), real_fsync(fd))[1])

    fsutil.atomic_write_json(target, {"ok": True})
    assert json.loads(target.read_text(encoding="utf-8")) == {"ok": True}
    assert len(fsync_calls) == 1

    txt = tmp_path / "note.txt"
    fsutil.atomic_write_text(txt, "hello")
    assert txt.read_text(encoding="utf-8") == "hello"
    assert len(fsync_calls) == 2

    # Unserializable JSON must clean up temp file
    bad = tmp_path / "bad.json"
    with pytest.raises(TypeError):
        fsutil.atomic_write_json(bad, {"x": object()})
    assert not list(tmp_path.glob("bad.json.*.tmp"))

    # Missing file returns default even in strict mode
    assert fsutil.read_json(tmp_path / "missing.json", default={"m": 1}, strict=True) == {"m": 1}

    # Corrupt file returns default when strict=False, raises when strict=True
    corrupt = tmp_path / "corrupt.json"
    corrupt.write_text("{not valid json", encoding="utf-8")
    monkeypatch.setattr(fsutil.time, "sleep", lambda _s: None)
    assert fsutil.read_json(corrupt, default={"d": 1}, strict=False) == {"d": 1}
    with pytest.raises(json.JSONDecodeError):
        fsutil.read_json(corrupt, default={"d": 1}, strict=True)


def test_rmw_stores_fail_closed_on_corrupt_json(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fsutil.time, "sleep", lambda _s: None)

    # SessionStore.upsert / reset must NOT wipe corrupt sessions.json
    sfile = tmp_path / "sessions.json"
    slock = tmp_path / "sessions.lock"
    sfile.write_text("{broken", encoding="utf-8")
    store = SessionStore(sfile, slock)
    with pytest.raises(json.JSONDecodeError):
        store.upsert("k1", "conv1", "gemini-4-neon-high", str(tmp_path), "wf_1", "SUCCESS")
    with pytest.raises(json.JSONDecodeError):
        store.reset("k1")
    assert sfile.read_text(encoding="utf-8") == "{broken"

    # append_supervisor_decision must NOT wipe corrupt supervisor.json
    jf = JobFiles(tmp_path / "job")
    jf.dir.mkdir()
    jf.supervisor.write_text("{broken", encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        append_supervisor_decision(jf, action="wait", by="coordinator")
    assert jf.supervisor.read_text(encoding="utf-8") == "{broken"

    # record_flag_verdict must NOT wipe corrupt flag_verdicts.json
    jf.flag_verdicts.write_text("{broken", encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        record_flag_verdict(jf, code="sample_flag", verdict="fp")
    assert jf.flag_verdicts.read_text(encoding="utf-8") == "{broken"


def test_spawn_runner_refuses_silent_undetached_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    if os.name != "nt":
        pytest.skip("Windows CREATE_BREAKAWAY_FROM_JOB behavior")
    jd = tmp_path / "job"
    jd.mkdir()
    breakaway = getattr(subprocess, "CREATE_BREAKAWAY_FROM_JOB", 0)
    calls: list[int] = []

    class _DummyProc:
        def poll(self) -> None:
            return None

    def _fake_popen(_cmd: list[str], **kw: Any) -> _DummyProc:
        flags = int(kw.get("creationflags", 0))
        calls.append(flags)
        if flags & breakaway:
            raise PermissionError("breakaway denied")
        return _DummyProc()

    monkeypatch.setattr(subprocess, "Popen", _fake_popen)

    # Default: fails loudly instead of silently returning detached=False
    mgr_strict = JobManager(_make_cfg(tmp_path / "s", allow_undetached_runner=False))
    with pytest.raises(OSError, match="ZTC_WF_ALLOW_UNDETACHED_RUNNER"):
        mgr_strict._spawn_runner(jd)
    assert len(calls) == 1

    # Explicit opt-in: falls back and returns False
    calls.clear()
    mgr_allow = JobManager(_make_cfg(tmp_path / "a", allow_undetached_runner=True))
    assert mgr_allow._spawn_runner(jd) is False
    assert len(calls) == 2


async def test_create_server_does_not_mutate_global_model_id(tmp_path: Path) -> None:
    orig_global = server.ModelId
    cfg_a = _make_cfg(tmp_path / "a", codex_models=())
    cfg_b = _make_cfg(tmp_path / "b", codex_models=("gpt-6.3-astra-xhigh",))
    mcp_a, _ = server.create_server(cfg_a)
    mcp_b, _ = server.create_server(cfg_b)
    assert server.ModelId == orig_global

    def _enum_vals(obj: Any) -> set[str]:
        out: set[str] = set()
        if isinstance(obj, dict):
            if isinstance(obj.get("enum"), list):
                out.update(str(x) for x in obj["enum"])
            if "const" in obj:
                out.add(str(obj["const"]))
            for v in obj.values():
                out |= _enum_vals(v)
        elif isinstance(obj, list):
            for v in obj:
                out |= _enum_vals(v)
        return out

    tools_a = {t.name: t for t in await mcp_a.list_tools()}
    tools_b = {t.name: t for t in await mcp_b.list_tools()}
    sa = getattr(tools_a["wf_submit_task"], "input_schema", None) or getattr(tools_a["wf_submit_task"], "inputSchema", {})
    sb = getattr(tools_b["wf_submit_task"], "input_schema", None) or getattr(tools_b["wf_submit_task"], "inputSchema", {})
    assert _enum_vals(sa["properties"]["model"]) == {"gemini-4-neon-high", "gemini-4-neon-xhigh"}
    assert _enum_vals(sb["properties"]["model"]) == {"gemini-4-neon-high", "gemini-4-neon-xhigh", "gpt-6.3-astra-xhigh"}


def test_restrict_file_to_current_user_windows_icacls_and_hmac_key(tmp_path: Path) -> None:
    key_cfg = _make_cfg(tmp_path)
    seen_cmds: list[list[str]] = []

    def _fake_run(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[bytes]:
        seen_cmds.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, b"", b"")

    if os.name == "nt":
        with patch.object(fsutil, "_current_windows_user_sid", return_value="S-1-5-21-1-2-3-1001"), \
             patch.object(subprocess, "run", side_effect=_fake_run):
            kb = colab_drive.load_or_create_hmac_key(key_cfg)
        assert len(kb) == 32
        assert len(seen_cmds) == 1
        cmd = seen_cmds[0]
        assert cmd[0] == "icacls"
        assert "/inheritance:r" in cmd
        assert "*S-1-5-21-1-2-3-1001:F" in cmd
        assert "*S-1-5-18:F" in cmd
        assert "*S-1-5-32-544:F" in cmd
    else:
        kb = colab_drive.load_or_create_hmac_key(key_cfg)
        assert len(kb) == 32


def test_is_reparse_point_win_fails_closed_on_unexpected_exception(tmp_path: Path) -> None:
    if os.name != "nt":
        pytest.skip("Windows Win32 probe")
    import ctypes

    p = tmp_path / "regular.txt"
    p.write_text("ok", encoding="utf-8")
    with patch.object(ctypes, "WinDLL", side_effect=RuntimeError("boom")):
        assert colab_relay._is_reparse_point_win(p) is True
