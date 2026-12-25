"""v1.7.0 MCP protocol, Codex host, anti-recursion, wf_read_artifact, and PowerShell tests.

All tests are zero-quota (using tests/fake_agy.py) and verify both Claude and Codex host modes.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

import ztc_workfusion
from ztc_workfusion.cli import main as cli_main
from ztc_workfusion.config import WorkfusionConfig
from ztc_workfusion.job_manager import JobManager
from ztc_workfusion.jobstore import read_status
from ztc_workfusion.server import build_instructions, create_server

REPO_ROOT = Path(__file__).resolve().parents[1]
FAKE_AGY = REPO_ROOT / "tests" / "fake_agy.py"

EXPECTED_TOOLS = {
    "wf_submit_task",
    "wf_supervise_task",
    "wf_poll_task",
    "wf_cancel_task",
    "wf_list_jobs",
    "wf_digest",
    "wf_notes",
    "wf_workstreams",
    "wf_manage_sessions",
    "wf_health_check",
    "wf_audit_task",
    "wf_read_artifact",
}
TEXT_ONLY_TOOLS = {"wf_audit_task", "wf_digest", "wf_workstreams"}


def _config(tmp_path: Path, **overrides: Any) -> WorkfusionConfig:
    ws = tmp_path / "ws"
    ws.mkdir(parents=True, exist_ok=True)
    defaults: dict[str, Any] = dict(
        agy_bin=sys.executable,
        agy_command_prefix=(sys.executable, str(FAKE_AGY)),
        python_exe=sys.executable,
        allowed_ssh_hosts=("gpu-host",),
        default_ssh_hosts=(),
        state_dir=tmp_path / "state",
        default_workspace=str(ws),
        verify_remote=False,
        agy_mcp_config=tmp_path / "mcp_config.json",
        colab_poll_seconds=0,
    )
    defaults.update(overrides)
    return WorkfusionConfig(**defaults)


def _make_fake_agy_cmd(tmp_path: Path) -> Path:
    """Create a Windows .cmd wrapper (or POSIX script) invoking fake_agy.py for stdio MCP tests."""
    if os.name == "nt":
        wrapper = tmp_path / "fake_agy.cmd"
        wrapper.write_text(f'@echo off\r\n"{sys.executable}" "{FAKE_AGY}" %*\r\n', encoding="utf-8")
        return wrapper
    wrapper = tmp_path / "fake_agy.sh"
    wrapper.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{FAKE_AGY}" "$@"\n', encoding="utf-8")
    wrapper.chmod(0o755)
    return wrapper


def _dict_nesting_depth(obj: Any, depth: int = 0) -> int:
    if isinstance(obj, dict):
        if not obj:
            return depth
        return max(
            (_dict_nesting_depth(v, depth + 1) if isinstance(v, dict) else depth)
            for v in obj.values()
        )
    return depth


def _find_keys(obj: Any, targets: set[str]) -> set[str]:
    found: set[str] = set()
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in targets:
                found.add(k)
            found |= _find_keys(v, targets)
    elif isinstance(obj, list):
        for v in obj:
            found |= _find_keys(v, targets)
    return found


# ------------------------------------------------------------------------------ 1. Tool schemas


@pytest.mark.asyncio
@pytest.mark.parametrize("host_client", ["claude", "codex"])
async def test_all_12_tool_schemas_codex_and_claude(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, host_client: str
) -> None:
    monkeypatch.setenv("ZTC_WF_HOST_CLIENT", host_client)
    monkeypatch.setenv("ZTC_WF_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("ZTC_WF_DEFAULT_WORKSPACE", str(tmp_path))
    if host_client == "claude":
        monkeypatch.setenv("ZTC_WF_CODEX_MODELS", "gpt-6.3-astra-xhigh")
    else:
        monkeypatch.delenv("ZTC_WF_CODEX_MODELS", raising=False)

    cfg = WorkfusionConfig.from_env()
    srv, _ = create_server(cfg)
    tools = await srv.list_tools()

    assert {t.name for t in tools} == EXPECTED_TOOLS
    inst = build_instructions(cfg)
    if host_client == "codex":
        assert "gpt-6.3-astra-xhigh" not in inst
        assert "wf_read_artifact" in inst
        assert cfg.allowed_engines == ("agy",)
    else:
        assert "gpt-6.3-astra-xhigh" in inst

    for t in tools:
        dumped = t.model_dump(by_alias=True, exclude_none=True)
        inp = dumped["inputSchema"]
        raw = json.dumps(inp, ensure_ascii=False)
        assert len(raw.encode("utf-8")) < 4000, f"{t.name} schema too large: {len(raw.encode('utf-8'))} B"
        assert inp.get("additionalProperties") is False, f"{t.name} missing additionalProperties: false"
        bad_keys = _find_keys(inp, {"anyOf", "$defs", "$ref", "title"})
        assert not bad_keys, f"{t.name} contains forbidden schema keys: {bad_keys}"
        assert _dict_nesting_depth(inp) <= 3, f"{t.name} dict depth exceeded 3"

        props = inp.get("properties", {})
        for pname, pdef in props.items():
            assert isinstance(pdef, dict) and str(pdef.get("description") or "").strip(), (
                f"{t.name}.{pname} missing description"
            )

        if t.name in TEXT_ONLY_TOOLS:
            assert dumped.get("outputSchema") is None
        else:
            assert isinstance(dumped.get("outputSchema"), dict)

        if host_client == "codex":
            serialized = json.dumps(dumped, ensure_ascii=False).lower()
            assert "gpt-6.3" not in serialized, f"{t.name} leaked gpt model in codex host mode"
            assert "gpt-5" not in serialized, f"{t.name} leaked gpt model in codex host mode"

    health_tool = next(t for t in tools if t.name == "wf_health_check")
    health_props = health_tool.model_dump(by_alias=True, exclude_none=True)["inputSchema"]["properties"]
    assert list(health_props.keys()) == ["deep"]  # injected Context must be hidden from schema


# ------------------------------------------------------------------------------ 2. Dead-default fixes


@pytest.mark.asyncio
async def test_mcp_dead_defaults_honor_env_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    argv_log = tmp_path / "argv.log"
    monkeypatch.setenv("FAKE_AGY_ARGV_LOG", str(argv_log))
    monkeypatch.setenv("ZTC_WF_HOST_CLIENT", "codex")
    monkeypatch.setenv("ZTC_WF_DEFAULT_MODEL", "gemini-4-neon-xhigh")
    monkeypatch.setenv("ZTC_WF_POLL_DEFAULT_SEC", "2")

    cfg = _config(
        tmp_path,
        host_client="codex",
        allowed_engines=("agy",),
        default_model="gemini-4-neon-xhigh",
        default_poll_wait_seconds=2,
        max_poll_wait_seconds=55,
    )
    srv, mgr = create_server(cfg)

    # Call wf_submit_task via MCP server omitting `model`
    sub_res = await srv.call_tool(
        "wf_submit_task",
        {"task_title": "Default model check", "task_spec": "verify default model", "fuse_review": "off"},
    )
    sub = sub_res.structured_content
    assert isinstance(sub, dict) and sub["model"] == "gemini-4-neon-xhigh"
    jid = sub["job_id"]

    # Call wf_poll_task via MCP server omitting `wait_seconds` -> uses default_poll_wait_seconds=2 (blocks until done)
    poll_res = await srv.call_tool("wf_poll_task", {"job_id": jid})
    polled = poll_res.structured_content
    assert isinstance(polled, dict) and polled["status"] == "SUCCESS"

    logged_argvs = [json.loads(ln) for ln in argv_log.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert logged_argvs, "fake_agy was not invoked"
    cmd = logged_argvs[0]
    assert "--model" in cmd and cmd[cmd.index("--model") + 1] == "gemini-4-neon-xhigh"
    # Never pass --effort when model slug already carries an effort suffix (P3 conflict guard)
    assert "--effort" not in cmd


# ------------------------------------------------------------------------------ 3. Anti-recursion + settings


@pytest.mark.asyncio
async def test_codex_anti_recursion_and_hard_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    argv_log = tmp_path / "argv.log"
    monkeypatch.setenv("FAKE_AGY_ARGV_LOG", str(argv_log))
    monkeypatch.setenv("CODEX_HOME", "C:/fake/codex_home")
    monkeypatch.setenv("CODEX_THREAD_ID", "thread-should-not-leak")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-should-not-leak")

    cfg = _config(
        tmp_path,
        host_client="codex",
        allowed_engines=("agy",),
        codex_models=("gpt-6.3-astra-xhigh",),
        default_model="gemini-4-neon-xhigh",
        agy_no_server=True,
    )
    srv, mgr = create_server(cfg)

    # 3a. Submitting a GPT/codex model on a Codex host must be refused (schema + manager anti-recursion)
    from mcp.server.mcpserver.exceptions import ToolError

    with pytest.raises(ToolError, match="gemini-4-neon"):
        await srv.call_tool(
            "wf_submit_task",
            {"task_title": "No recursion", "task_spec": "bad", "model": "gpt-6.3-astra-xhigh"},
        )
    with pytest.raises(ValueError, match="anti-recursion|disabled"):
        await mgr.submit_task(task_title="No recursion", task_spec="bad", model="gpt-6.3-astra-xhigh")

    # 3b. Valid Gemini job with fuse_review='off' writes per-job agy_settings.json denying ztc-fuse/*
    sub = await mgr.submit_task(
        task_title="Hardened Gemini job",
        task_spec="Check settings and env",
        fuse_review="off",
        brief_template="engineering",
    )
    polled = await mgr.poll_task(sub["job_id"], wait_seconds=20)
    assert polled["status"] == "SUCCESS"
    assert polled.get("host_client") == "codex"

    job_dir = Path(sub["job_dir"])
    eff_settings = job_dir / "agy_settings.json"
    assert eff_settings.exists()
    settings_data = json.loads(eff_settings.read_text(encoding="utf-8"))
    assert "mcp(ztc-fuse/*)" in settings_data.get("permissions", {}).get("deny", [])

    logged_argvs = [json.loads(ln) for ln in argv_log.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert logged_argvs
    cmd = logged_argvs[0]
    assert "--settings" in cmd and Path(cmd[cmd.index("--settings") + 1]) == eff_settings
    assert "--no-server" in cmd

    # 3c. supervise_task(continue) with GPT model on Codex host must be refused
    # First mark job as FAILED so continue reaches model/engine validation cleanly
    status_path = job_dir / "status.json"
    st = json.loads(status_path.read_text(encoding="utf-8"))
    st["status"] = "FAILED"
    status_path.write_text(json.dumps(st), encoding="utf-8")

    ok, cont_payload = await mgr.supervise_task(
        sub["job_id"], action="continue", message="try codex", model="gpt-6.3-astra-xhigh"
    )
    assert ok is False
    assert "not allowed" in cont_payload["error"].lower() or "engine" in cont_payload["error"].lower()

    # 3d. Nested ZTC_WF_JOB_ID env guard refuses re-entrant submit_task
    monkeypatch.setenv("ZTC_WF_JOB_ID", "wf_outer_999")
    with pytest.raises(ValueError, match="Anti-recursion refusal.*ZTC_WF_JOB_ID"):
        await mgr.submit_task(task_title="Nested", task_spec="should fail")
    monkeypatch.delenv("ZTC_WF_JOB_ID", raising=False)

    # 3e. Runner-level defense-in-depth: even if spec.json is tampered to request a disallowed engine,
    # runner refuses before spawning the worker.
    tampered_id = "wf_20261225_000001_tamper"
    tampered_dir = Path(cfg.default_workspace) / ".workfusion" / "jobs" / tampered_id
    tampered_dir.mkdir(parents=True, exist_ok=True)
    mgr.store.register(tampered_id, tampered_dir, "Tampered engine test")
    from ztc_workfusion.jobstore import JobFiles, write_status
    from ztc_workfusion.runner import run_job

    tfiles = JobFiles(tampered_dir)
    spec_obj = {
        "job_id": tampered_id,
        "title": "Tampered",
        "task_spec": "bad",
        "workspace_dir": str(cfg.default_workspace),
        "model": "gpt-6.3-astra-xhigh",
        "engine": "codex",
        "ssh_hosts": [],
        "fuse_review": "off",
        "read_only": False,
        "runtime": {
            **mgr._runtime(),
            "allowed_engines": ["agy"],
            "host_client": "codex",
        },
    }
    tfiles.spec.write_text(json.dumps(spec_obj), encoding="utf-8")
    write_status(tfiles, {"job_id": tampered_id, "status": "QUEUED", "title": "Tampered", "model": "gpt-6.3-astra-xhigh", "engine": "codex"})
    run_job(tampered_dir)
    tst = read_status(tfiles)
    assert tst["status"] == "FAILED"
    assert "not allowed" in str(tst.get("error") or "").lower() or "engine" in str(tst.get("error") or "").lower()


# ------------------------------------------------------------------------------ 4. wf_read_artifact + CLI


@pytest.mark.asyncio
async def test_read_artifact_named_targets_pagination_redaction_and_security(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg = _config(tmp_path, host_client="codex", allowed_engines=("agy",))
    srv, mgr = create_server(cfg)

    sub = await mgr.submit_task("Artifact test", "Generate outputs", fuse_review="off")
    jid = sub["job_id"]
    polled = await mgr.poll_task(jid, wait_seconds=20)
    assert polled["status"] == "SUCCESS"

    job_dir = Path(sub["job_dir"])
    nested = job_dir / "artifacts" / "sub" / "notes.md"
    nested.parent.mkdir(parents=True, exist_ok=True)
    fake_oauth = "ya" + "29." + "a0AfH6SMC_fake_oauth_token_123456"
    fake_sk_proj = "sk-" + "proj-" + "abcdef1234567890XYZ"
    fake_sk_ant = "sk-" + "ant-" + "api03-abcdef1234567890"
    fake_ghp = "gh" + "p_" + "1234567890abcdefghij1234567890"
    fake_aws = "AK" + "IA" + "1234567890ABCDEF"
    fake_aiza = "AI" + "za" + "SyDummyKey1234567890abcdef"
    fake_kv = "CUSTOM_API_KEY=" + "super_secret_key_value_987654"
    secret_body = (
        "Header line with email leak.user@example.com and Authorization: Bearer super_secret_bearer_token_999999 "
        f"and oauth {fake_oauth} {fake_sk_proj} {fake_sk_ant} {fake_ghp} {fake_aws} {fake_aiza} {fake_kv}.\n"
        + ("0123456789abcdef\n" * 40)
    )
    nested.write_text(secret_body, encoding="utf-8")

    # Named targets
    for target in ("full_result", "status", "prompt", "runner_log", "stderr", "stream_tail"):
        ok, payload = mgr.read_artifact(jid, target=target)
        assert ok is True, f"target={target} failed: {payload}"
        assert payload["job_id"] == jid and payload["target"] == target
        assert isinstance(payload["content"], str)

    # list_artifacts
    ok, listing = mgr.read_artifact(jid, target="list_artifacts")
    assert ok is True
    rel_paths = [a["path"] for a in listing["artifacts"]]
    assert "artifacts/sub/notes.md" in rel_paths
    assert all("spec.json" not in p and "colab_relay" not in p for p in rel_paths)

    # Paginated reading + redaction
    chunks: list[str] = []
    offset = 0
    pages = 0
    while True:
        ok, page = mgr.read_artifact(jid, target="artifacts/sub/notes.md", offset_bytes=offset, max_bytes=256)
        assert ok is True
        chunks.append(page["content"])
        pages += 1
        if page["eof"]:
            break
        assert page["next_offset_bytes"] > offset
        offset = page["next_offset_bytes"]
        assert pages < 20
    assert pages >= 3
    joined = "".join(chunks)
    assert "leak.user@example.com" not in joined
    assert "super_secret_bearer_token_999999" not in joined
    assert fake_oauth not in joined
    assert fake_sk_proj not in joined
    assert fake_sk_ant not in joined
    assert fake_ghp not in joined
    assert fake_aws not in joined
    assert fake_aiza not in joined
    assert "super_secret_key_value_987654" not in joined
    assert "0123456789abcdef" in joined

    # P3 #12: artifacts/spec.json is a valid artifact under artifacts/, while top-level spec.json stays blocked
    art_spec = job_dir / "artifacts" / "spec.json"
    art_spec.write_text('{"artifact": true}\n', encoding="utf-8")
    ok_as, as_payload = mgr.read_artifact(jid, target="artifacts/spec.json")
    assert ok_as is True and '"artifact": true' in as_payload["content"]

    # P2 #8: hardlink inside artifacts/ is rejected and excluded from list_artifacts
    hl_src = tmp_path / "outside_secret.txt"
    hl_src.write_text("outside secret", encoding="utf-8")
    hl_dst = job_dir / "artifacts" / "hardlinked.txt"
    try:
        os.link(hl_src, hl_dst)
    except OSError:
        hl_dst = None
    if hl_dst is not None:
        ok_hl, err_hl = mgr.read_artifact(jid, target="artifacts/hardlinked.txt")
        assert ok_hl is False and "hardlink" in err_hl["error"].lower()
        ok_lst2, lst2 = mgr.read_artifact(jid, target="list_artifacts")
        assert ok_lst2 is True
        assert all(a["path"] != "artifacts/hardlinked.txt" for a in lst2["artifacts"])

    # Security containment: traversal, forbidden files, drive/abs paths, bad job_id
    for bad_target in (
        "spec.json",
        "../spec.json",
        "artifacts/../../spec.json",
        "colab_relay/secret.txt",
        "C:/Windows/win.ini",
        "/etc/passwd",
        "artifacts/does_not_exist.txt",
    ):
        ok, err = mgr.read_artifact(jid, target=bad_target)
        assert ok is False, f"expected failure for target={bad_target!r}"
        assert "error" in err

    ok, err = mgr.read_artifact("../escape", target="status")
    assert ok is False and "invalid job_id" in err["error"].lower()

    # Windows reparse-point / symlink refusal (leaf artifact AND job directory on named targets)
    monkeypatch.setattr("ztc_workfusion.job_manager._is_reparse_point_win", lambda _p: True)
    ok, err = mgr.read_artifact(jid, target="artifacts/sub/notes.md")
    assert ok is False and "reparse" in err["error"].lower()
    ok_dir, err_dir = mgr.read_artifact(jid, target="status")
    assert ok_dir is False and "reparse" in err_dir["error"].lower()
    monkeypatch.undo()

    # MCP tool call error path sets is_error=True
    res_err = await srv.call_tool("wf_read_artifact", {"job_id": jid, "target": "../spec.json"})
    assert res_err.is_error is True

    # CLI `ztc-wf read` subcommand — BOTH with ZTC_WF_STATE_DIR and with post-subcommand `--state-dir` (P2 #6)
    monkeypatch.delenv("ZTC_WF_STATE_DIR", raising=False)
    rc_sub = cli_main(["read", jid, "--target", "list_artifacts", "--state-dir", str(cfg.state_dir), "--json"])
    assert rc_sub == 0
    out_json = json.loads(capsys.readouterr().out)
    assert any(a["path"] == "artifacts/sub/notes.md" for a in out_json["artifacts"])


# ------------------------------------------------------------------------------ 5. PowerShell wait_command


@pytest.mark.asyncio
async def test_codex_powershell_wait_command_executes_in_shell(tmp_path: Path) -> None:
    # P2 #7: Include `$env_test` in state_dir to verify PowerShell single-quoting prevents $var expansion
    dollar_root = tmp_path / "dir$env_test"
    cfg_codex = _config(dollar_root, host_client="codex", allowed_engines=("agy",))
    mgr_codex = JobManager(cfg_codex)
    sub = await mgr_codex.submit_task("PowerShell wait check", "say hi", fuse_review="off")
    wait_cmd = sub["wait_command"]

    assert "$env:PYTHONPATH='" in wait_cmd
    assert "& '" in wait_cmd
    assert "-m ztc_workfusion.cli wait" in wait_cmd
    assert "--state-dir '" in wait_cmd
    assert "dir$env_test" in wait_cmd

    if os.name == "nt":
        shell_exe = shutil.which("pwsh") or shutil.which("powershell")
        assert shell_exe is not None, "Expected pwsh or powershell on Windows"
        proc = subprocess.run(
            [shell_exe, "-NoProfile", "-Command", wait_cmd],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=30,
        )
        assert proc.returncode == 0, f"pwsh wait failed rc={proc.returncode} stderr={proc.stderr!r}"
        data = json.loads(proc.stdout)
        assert data["job_id"] == sub["job_id"]
        assert data["status"] == "SUCCESS"
    else:
        await mgr_codex.poll_task(sub["job_id"], wait_seconds=20)

    # Claude host still receives POSIX bash wait_command
    cfg_claude = _config(tmp_path / "claude", host_client="claude")
    mgr_claude = JobManager(cfg_claude)
    sub_c = await mgr_claude.submit_task("Bash wait check", "say hi", fuse_review="off")
    assert sub_c["wait_command"].startswith("PYTHONPATH=")
    await mgr_claude.poll_task(sub_c["job_id"], wait_seconds=20)


# ------------------------------------------------------------------------------ 6. Poll clamping


@pytest.mark.asyncio
async def test_codex_poll_wait_clamping(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKE_AGY_MODE", "slow")
    cfg = _config(
        tmp_path,
        host_client="codex",
        allowed_engines=("agy",),
        max_poll_wait_seconds=2,
        default_poll_wait_seconds=1,
    )
    mgr = JobManager(cfg)
    sub = await mgr.submit_task("Slow job for clamp", "sleep", fuse_review="off")
    jid = sub["job_id"]
    try:
        t0 = time.monotonic()
        polled = await mgr.poll_task(jid, wait_seconds=120)
        elapsed = time.monotonic() - t0
        assert elapsed < 10.0, f"poll_task did not clamp wait_seconds: elapsed={elapsed:.2f}s"
        assert polled["clamped_wait_seconds"] == 2
        assert polled["status"] in ("QUEUED", "RUNNING")
    finally:
        await mgr.cancel_task(jid, reason="test_cleanup")


# ------------------------------------------------------------------------------ 7. _fuse_registered parsing


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("stdout_text", "expected"),
    [
        ("ztc-fuse  stdio  enabled\n", True),
        ("ztc-fuse  stdio  disabled\n", False),
        ("ztc-fuse  stdio  off\n", False),
        ("other-server  stdio  enabled\n", False),
        ("No MCP servers configured.\n", False),
    ],
)
async def test_fuse_registered_handles_disabled_and_enabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stdout_text: str, expected: bool
) -> None:
    cfg = _config(tmp_path)
    mgr = JobManager(cfg)

    async def fake_run(argv: list[str], timeout: float = 15.0, *, engine: str | None = None) -> tuple[int, str, str]:
        return 0, stdout_text, ""

    monkeypatch.setattr(mgr, "_run", fake_run)
    assert await mgr._fuse_registered() is expected


# ------------------------------------------------------------------------------ 8. Parallel health + mismatch


@pytest.mark.asyncio
async def test_health_check_parallel_codex_skip_and_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 8a. Codex host skips codex probe & runs health probes concurrently
    cfg_codex = _config(
        tmp_path / "codex",
        host_client="codex",
        allowed_engines=("agy",),
        max_return_bytes=16384,
    )
    mgr_codex = JobManager(cfg_codex)
    codex_called = False

    def slow_agy_version(_argv: list[str], _timeout: float = 15.0) -> tuple[bool, str, str]:
        time.sleep(0.15)
        return True, "1.6.1-fake", ""

    def slow_drive(_cfg: Any, *, timeout: float = 12.0) -> dict[str, Any]:
        time.sleep(0.15)
        return {"ok": True}

    def slow_servers() -> dict[str, Any]:
        time.sleep(0.15)
        return {"servers": [], "live_count": 0, "outdated_count": 0, "on_disk_version": ztc_workfusion.__version__}

    async def fast_fuse() -> bool:
        return True

    async def forbid_codex() -> dict[str, Any]:
        nonlocal codex_called
        codex_called = True
        return {"available": True}

    monkeypatch.setattr("ztc_workfusion.job_manager.probe_agy_version", slow_agy_version)
    monkeypatch.setattr("ztc_workfusion.job_manager.check_data_drive_health", slow_drive)
    monkeypatch.setattr(mgr_codex, "list_servers", slow_servers)
    monkeypatch.setattr(mgr_codex, "_fuse_registered", fast_fuse)
    monkeypatch.setattr(mgr_codex, "_codex_health", forbid_codex)

    t0 = time.monotonic()
    h = await mgr_codex.health_check(deep=False)
    elapsed = time.monotonic() - t0
    assert codex_called is False
    assert h["host_client"] == "codex"
    assert h["allowed_engines"] == ["agy"]
    assert h["shell_kind"] == "pwsh"
    assert h["max_return_bytes"] == 16384
    assert h["codex"]["enabled"] is False
    assert h["codex"]["available"] is False
    assert "anti-recursion" in (h["codex"].get("note") or "").lower()
    assert elapsed < 0.38, f"health_check probes did not run concurrently (elapsed={elapsed:.2f}s)"

    # 8b. Client mismatch warning on Claude server contacted by codex-mcp-client
    cfg_claude = _config(tmp_path / "claude", host_client="claude")
    fake_ctx = SimpleNamespace(
        session=SimpleNamespace(
            client_params=SimpleNamespace(clientInfo=SimpleNamespace(name="codex-mcp-client"))
        )
    )
    from ztc_workfusion.server import _detect_client_mismatch

    warn = _detect_client_mismatch(fake_ctx, cfg_claude)  # type: ignore[arg-type]
    assert warn is not None and "ZTC_WF_HOST_CLIENT=codex" in warn
    assert _detect_client_mismatch(fake_ctx, cfg_codex) is None  # type: ignore[arg-type]

    h_warn = await JobManager(cfg_claude).health_check(deep=False, client_mismatch_warning=warn)
    assert warn in (h_warn.get("warnings") or [])


# ------------------------------------------------------------------------------ 9. Codex digest isolation


@pytest.mark.asyncio
async def test_codex_digest_session_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _config(tmp_path, host_client="codex", allowed_engines=("agy",))
    mgr = JobManager(cfg)

    def _fake_origin(sid: str):
        return {
            "host": "codex",
            "session_id": sid,
            "pid": os.getpid(),
            "cwd": str(cfg.default_workspace),
            "title": f"Codex ({sid})",
        }

    # Job 1 in Codex session A
    monkeypatch.setattr("ztc_workfusion.claude_origin.find_host_origin", lambda *a, **k: _fake_origin("sid-A"))
    sub_a = await mgr.submit_task("Codex Job A", "task A", fuse_review="off")
    await mgr.poll_task(sub_a["job_id"], wait_seconds=20)

    # Job 2 in Codex session B
    monkeypatch.setattr("ztc_workfusion.claude_origin.find_host_origin", lambda *a, **k: _fake_origin("sid-B"))
    sub_b = await mgr.submit_task("Codex Job B", "task B", fuse_review="off")
    await mgr.poll_task(sub_b["job_id"], wait_seconds=20)

    # Digest for session A sees ONLY Job A
    monkeypatch.setattr("ztc_workfusion.claude_origin.find_host_origin", lambda *a, **k: _fake_origin("sid-A"))
    dig_a = mgr.digest(scope="this_session", mark_seen=True)
    assert "DIGEST (codex:sid-A)" in dig_a
    assert sub_a["job_id"] in dig_a
    assert sub_b["job_id"] not in dig_a

    # Second digest for session A has no unseen jobs; session B still sees Job B
    dig_a2 = mgr.digest(scope="this_session", mark_seen=True)
    assert sub_a["job_id"] not in dig_a2

    monkeypatch.setattr("ztc_workfusion.claude_origin.find_host_origin", lambda *a, **k: _fake_origin("sid-B"))
    dig_b = mgr.digest(scope="this_session", mark_seen=True)
    assert sub_b["job_id"] in dig_b
    assert sub_a["job_id"] not in dig_b


# ------------------------------------------------------------------------------ 10. End-to-end MCP stdio


@pytest.mark.asyncio
@pytest.mark.parametrize("host_client", ["codex", "claude"])
async def test_mcp_stdio_codex_and_claude_end_to_end(tmp_path: Path, host_client: str) -> None:
    fake_bin = _make_fake_agy_cmd(tmp_path)
    state_dir = tmp_path / f"state_{host_client}"
    ws_dir = tmp_path / f"ws_{host_client}"
    ws_dir.mkdir(parents=True, exist_ok=True)

    env = {
        **os.environ,
        "PYTHONUTF8": "1",
        "ZTC_WF_HOST_CLIENT": host_client,
        "ZTC_WF_AGY_BIN": str(fake_bin),
        "ZTC_WF_STATE_DIR": str(state_dir),
        "ZTC_WF_DEFAULT_WORKSPACE": str(ws_dir),
        "ZTC_WF_ALLOWED_SSH_HOSTS": "",
        "ZTC_WF_DEFAULT_SSH_HOSTS": "",
        "ZTC_WF_COLAB_POLL_SEC": "0",
        "ZTC_WF_VERIFY_REMOTE": "0",
        "ZTC_WF_AGY_MCP_CONFIG": str(tmp_path / "no_mcp_config.json"),
    }
    if host_client == "codex":
        env["ZTC_WF_DEFAULT_MODEL"] = "gemini-4-neon-xhigh"
    else:
        env.pop("ZTC_WF_DEFAULT_MODEL", None)

    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "ztc_workfusion.server"],
        cwd=str(REPO_ROOT),
        env=env,
    )
    async with stdio_client(params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            init_res = await session.initialize()
            assert init_res.instructions
            if host_client == "codex":
                assert "gpt-6.3-astra-xhigh" not in init_res.instructions
                assert "Producer != Verifier" in init_res.instructions
            else:
                assert "ztc-workfusion runs engineering work" in init_res.instructions

            tools_res = await session.list_tools()
            assert {t.name for t in tools_res.tools} == EXPECTED_TOOLS

            # Health check returns BOTH valid JSON text content AND structured_content
            hc = await session.call_tool("wf_health_check", {})
            assert not hc.is_error
            hc_text = json.loads(hc.content[0].text)
            assert isinstance(hc.structured_content, dict)
            assert hc_text["host_client"] == host_client
            assert hc.structured_content["host_client"] == host_client
            assert hc_text["version"] == ztc_workfusion.__version__
            if host_client == "codex":
                assert hc_text["max_return_bytes"] == 16384
                assert hc_text["allowed_engines"] == ["agy"]
                assert hc_text["shell_kind"] == "pwsh"
            else:
                assert hc_text["max_return_bytes"] == 4096
                assert hc_text["shell_kind"] == "bash"

            # ServerHeartbeat Option A check on disk while server is alive
            server_files = list((state_dir / "servers").glob("*.json"))
            assert len(server_files) == 1
            hb_disk = json.loads(server_files[0].read_text(encoding="utf-8"))
            if host_client == "codex":
                assert hb_disk.get("host_client") == "codex"
            else:
                assert "host_client" not in hb_disk
                assert len(hb_disk) == 11

            # Anti-recursion error path returns is_error=True on Codex host
            if host_client == "codex":
                bad = await session.call_tool(
                    "wf_submit_task",
                    {"task_title": "bad", "task_spec": "x", "model": "gpt-6.3-astra-xhigh"},
                )
                assert bad.is_error is True

            # Submit -> poll -> read_artifact -> audit_task end-to-end
            sub = await session.call_tool(
                "wf_submit_task",
                {
                    "task_title": f"{host_client} E2E",
                    "task_spec": "Verify end-to-end flow",
                    "brief_template": "engineering",
                    "ssh_hosts": [],
                    "fuse_review": "off",
                },
            )
            assert not sub.is_error
            sub_data = json.loads(sub.content[0].text)
            assert sub.structured_content == sub_data
            jid = sub_data["job_id"]
            if host_client == "codex":
                assert sub_data["model"] == "gemini-4-neon-xhigh"
                assert "$env:PYTHONPATH='" in sub_data["wait_command"]
            else:
                assert sub_data["wait_command"].startswith("PYTHONPATH=")

            polled = await session.call_tool("wf_poll_task", {"job_id": jid, "wait_seconds": 30})
            assert not polled.is_error
            poll_data = json.loads(polled.content[0].text)
            assert poll_data["status"] == "SUCCESS"
            assert polled.structured_content["status"] == "SUCCESS"

            # wf_read_artifact reads full_result cleanly
            art = await session.call_tool(
                "wf_read_artifact", {"job_id": jid, "target": "full_result"}
            )
            assert not art.is_error
            art_data = json.loads(art.content[0].text)
            assert art_data["target"] == "full_result" and art_data["eof"] is True
            assert json.loads(art_data["content"])["job_id"] == jid

            # wf_audit_task returns plain text (no structured_content)
            aud = await session.call_tool("wf_audit_task", {"job_id": jid})
            assert not aud.is_error
            assert aud.structured_content is None
            assert jid in aud.content[0].text


# ------------------------------------------------------------------------------ 11. Red-team regression tests (P1 #2, #3, #4B, #4C)


@pytest.mark.asyncio
async def test_codex_continue_preserves_origin_session_and_digest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _config(tmp_path, host_client="codex", allowed_engines=("agy",))
    mgr = JobManager(cfg)
    origin_rec = {
        "host": "codex",
        "session_id": "sid-continue-1",
        "pid": os.getpid(),
        "cwd": str(cfg.default_workspace),
        "title": "Codex (continue test)",
    }
    monkeypatch.setattr("ztc_workfusion.claude_origin.find_host_origin", lambda *a, **k: origin_rec)

    # Attempt 1
    sub = await mgr.submit_task("Codex Continue Origin", "first pass", fuse_review="off")
    jid = sub["job_id"]
    polled1 = await mgr.poll_task(jid, wait_seconds=20)
    assert polled1["status"] == "SUCCESS"

    # Global index stores origin_session & host_client for Codex jobs
    idx_ent = mgr.store.read_entry(jid)
    assert idx_ent is not None
    assert idx_ent.get("host_client") == "codex"
    assert idx_ent.get("origin_session", {}).get("session_id") == "sid-continue-1"

    # list_jobs surfaces origin_session & host_client
    rows = mgr.list_jobs(limit=10)["jobs"]
    row = next(r for r in rows if r["job_id"] == jid)
    assert row.get("host_client") == "codex"
    assert row.get("origin_session", {}).get("session_id") == "sid-continue-1"

    # Mark attempt 1 digest as seen, then mark FAILED to reopen via continue (attempt 2)
    dig1 = mgr.digest(scope="this_session", mark_seen=True)
    assert jid in dig1 and "DIGEST (codex:sid-continue-1)" in dig1

    job_dir = Path(sub["job_dir"])
    st_path = job_dir / "status.json"
    st1 = json.loads(st_path.read_text(encoding="utf-8"))
    st1["status"] = "FAILED"
    st_path.write_text(json.dumps(st1), encoding="utf-8")

    ok, cont = await mgr.supervise_task(jid, action="continue", message="finish second pass")
    assert ok is True, cont
    assert cont["attempt"] == 2

    polled2 = await mgr.poll_task(jid, wait_seconds=20)
    assert polled2["status"] == "SUCCESS"
    st2 = read_status(mgr._files(jid))  # type: ignore[arg-type]
    assert st2.get("host_client") == "codex"
    assert st2.get("origin_session", {}).get("session_id") == "sid-continue-1"

    # Attempt 2 must appear in Codex session digest (not lost!)
    dig2 = mgr.digest(scope="this_session", mark_seen=True)
    assert "DIGEST (codex:sid-continue-1)" in dig2
    assert jid in dig2

    # Claude job index backward-compatibility: host_client omitted on Claude entries
    cfg_claude = _config(tmp_path / "claude_idx", host_client="claude")
    mgr_claude = JobManager(cfg_claude)
    sub_c = await mgr_claude.submit_task("Claude index compat", "hi", fuse_review="off")
    await mgr_claude.poll_task(sub_c["job_id"], wait_seconds=20)
    idx_c = mgr_claude.store.read_entry(sub_c["job_id"])
    assert idx_c is not None and "host_client" not in idx_c


@pytest.mark.asyncio
async def test_read_artifact_multibyte_utf8_pagination_and_stream_tail(tmp_path: Path) -> None:
    cfg = _config(tmp_path, host_client="codex", allowed_engines=("agy",))
    mgr = JobManager(cfg)
    sub = await mgr.submit_task("UTF-8 Pagination", "hi", fuse_review="off")
    jid = sub["job_id"]
    await mgr.poll_task(jid, wait_seconds=20)

    job_dir = Path(sub["job_dir"])
    cn_file = job_dir / "artifacts" / "chinese_report.txt"
    cn_file.parent.mkdir(parents=True, exist_ok=True)
    # 300 3-byte Chinese chars = 900 bytes; 256 % 3 == 1 forces a mid-character cut on every page!
    original = "中文测试报告内容示例" * 30
    assert len(original.encode("utf-8")) == 900
    cn_file.write_text(original, encoding="utf-8")

    chunks: list[str] = []
    off = 0
    pages = 0
    while True:
        ok, page = mgr.read_artifact(jid, target="artifacts/chinese_report.txt", offset_bytes=off, max_bytes=256)
        assert ok is True, page
        assert "\ufffd" not in page["content"], f"UTF-8 corruption on page {pages}: {page['content']!r}"
        chunks.append(page["content"])
        pages += 1
        if page["eof"]:
            break
        assert page["next_offset_bytes"] > off
        off = page["next_offset_bytes"]
        assert pages < 10
    assert "".join(chunks) == original

    # Explicit mid-character offset_bytes=1 skips continuation bytes cleanly without U+FFFD
    ok_mid, mid_page = mgr.read_artifact(jid, target="artifacts/chinese_report.txt", offset_bytes=1, max_bytes=256)
    assert ok_mid is True
    assert mid_page["offset_bytes"] == 3
    assert "\ufffd" not in mid_page["content"]
    assert mid_page["content"].startswith("文测试")

    # stream_tail on multi-byte UTF-8 stream (total=900, max_bytes=256 -> start=644 mid-char)
    (job_dir / "stream.ndjson").write_text(original, encoding="utf-8")
    ok_tail, tail_page = mgr.read_artifact(jid, target="stream_tail", max_bytes=256)
    assert ok_tail is True
    assert "\ufffd" not in tail_page["content"]
    assert tail_page["offset_bytes"] == 645
    assert tail_page["returned_bytes"] == 255
    assert tail_page["content"] == original[-85:]


@pytest.mark.asyncio
async def test_runner_fail_closed_engine_gate_before_locks_and_supervise_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ztc_workfusion import runner as wf_runner
    from ztc_workfusion.jobstore import JobFiles, write_status

    cfg = _config(tmp_path, host_client="codex", allowed_engines=("agy",))
    mgr = JobManager(cfg)

    lock_called = False

    def _forbid_locks(*_a: Any, **_k: Any) -> Any:
        nonlocal lock_called
        lock_called = True
        raise AssertionError("_wait_for_locks must NOT be called when engine policy refuses")

    monkeypatch.setattr(wf_runner, "_wait_for_locks", _forbid_locks)

    # All 3 bypass scenarios from red-team #33 4B:
    cases = [
        ("wf_20261225_000010_empty1", "gemini-4-neon-high", {"allowed_engines": [], "host_client": "claude"}),
        ("wf_20261225_000011_miss01", "gpt-6.3-astra-xhigh", {"host_client": "codex"}),
        ("wf_20261225_000012_both01", "gpt-6.3-astra-xhigh", {"allowed_engines": ["agy", "codex"], "host_client": "codex"}),
    ]
    base_rt = mgr._runtime()
    for jid, model, rt_override in cases:
        jdir = Path(cfg.default_workspace) / ".workfusion" / "jobs" / jid
        jdir.mkdir(parents=True, exist_ok=True)
        mgr.store.register(jid, jdir, f"Bypass {jid}")
        jf = JobFiles(jdir)
        rt_case = {k: v for k, v in base_rt.items() if k not in ("allowed_engines", "host_client")}
        rt_case.update(rt_override)
        spec_obj = {
            "job_id": jid,
            "title": f"Bypass {jid}",
            "task_spec": "bad",
            "workspace_dir": str(cfg.default_workspace),
            "model": model,
            "host_client": rt_override.get("host_client", "codex"),
            "ssh_hosts": [],
            "fuse_review": "off",
            "read_only": False,
            "runtime": rt_case,
        }
        jf.spec.write_text(json.dumps(spec_obj), encoding="utf-8")
        write_status(jf, {"job_id": jid, "status": "QUEUED", "title": spec_obj["title"], "model": model})
        wf_runner.run_job(jdir)
        st = read_status(jf)
        assert st["status"] == "FAILED", f"{jid} was not refused: {st}"
        assert lock_called is False, f"{jid} acquired locks before engine check!"

    # P1 #4C: supervise_task refuses ALL mutating actions when ZTC_WF_JOB_ID is set
    monkeypatch.setenv("ZTC_WF_JOB_ID", "wf_outer_worker_123")
    for act in ("wait", "set_stall", "nudge", "cancel", "unpark", "continue"):
        ok_sup, sup_payload = await mgr.supervise_task(
            "wf_20261225_000010_empty1",
            action=act,
            message="hi" if act in ("continue", "nudge") else None,
        )
        assert ok_sup is False
        assert "ZTC_WF_JOB_ID" in sup_payload["error"]

