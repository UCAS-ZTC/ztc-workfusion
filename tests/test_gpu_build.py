"""Unit and integration tests for optional GPU remote build offload (`gpu_build`)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

from ztc_workfusion.agy_runner import build_prompt_document
from ztc_workfusion.codex_runner import CODEX_ENGINE_NOTES, compose_codex_input
from ztc_workfusion.config import (
    DEFAULT_GPU_BUILD_HOST,
    DEFAULT_GPU_BUILD_ROOT,
    WorkfusionConfig,
    normalize_gpu_build_host,
    normalize_gpu_build_root,
)
from ztc_workfusion.job_manager import JobManager
from ztc_workfusion.jobstore import read_status
from ztc_workfusion.server import build_instructions, create_server

REPO_ROOT = Path(__file__).resolve().parents[1]
FAKE_AGY = REPO_ROOT / "tests" / "fake_agy.py"


def _config(tmp_path: Path, **overrides: Any) -> WorkfusionConfig:
    ws = tmp_path / "ws"
    ws.mkdir(parents=True, exist_ok=True)
    defaults: dict[str, Any] = dict(
        agy_bin=sys.executable,
        agy_command_prefix=(sys.executable, str(FAKE_AGY)),
        python_exe=sys.executable,
        state_dir=tmp_path / "state",
        default_workspace=str(ws),
        allowed_ssh_hosts=("GPU-CRSC", "opi5plus"),
        default_ssh_hosts=("GPU-CRSC",),
        gpu_poll_seconds=0,
        colab_poll_seconds=0,
        data_drive_remote=None,
        agy_no_server=True,
        gpu_build_script=None,
    )
    defaults.update(overrides)
    return WorkfusionConfig(**defaults)


def test_gpu_build_config_defaults_env_and_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ZTC_WF_LOCAL_ENV", "off")
    for k in (
        "ZTC_WF_GPU_BUILD_HOST",
        "ZTC_WF_GPU_BUILD_ROOT",
        "ZTC_WF_GPU_BUILD_SCRIPT",
        "ZTC_WF_GPU_BUILD_JUMP_FALLBACK",
    ):
        monkeypatch.delenv(k, raising=False)

    cfg = WorkfusionConfig.from_env()
    assert cfg.gpu_build_host == DEFAULT_GPU_BUILD_HOST
    assert cfg.gpu_build_root == DEFAULT_GPU_BUILD_ROOT
    assert cfg.gpu_build_jump_fallback is True

    script = tmp_path / "remote-build.ps1"
    script.write_text("# stub\n", encoding="utf-8")
    monkeypatch.setenv("ZTC_WF_GPU_BUILD_HOST", "build-box_1.local")
    monkeypatch.setenv("ZTC_WF_GPU_BUILD_ROOT", "/opt/ztc-build/")
    monkeypatch.setenv("ZTC_WF_GPU_BUILD_SCRIPT", str(script))
    monkeypatch.setenv("ZTC_WF_GPU_BUILD_JUMP_FALLBACK", "0")
    cfg2 = WorkfusionConfig.from_env()
    assert cfg2.gpu_build_host == "build-box_1.local"
    assert cfg2.gpu_build_root == "/opt/ztc-build"
    assert cfg2.gpu_build_script == str(script)
    assert cfg2.gpu_build_jump_fallback is False

    monkeypatch.setenv("ZTC_WF_GPU_BUILD_SCRIPT", "off")
    cfg3 = WorkfusionConfig.from_env()
    assert cfg3.gpu_build_script is None

    for bad_host in ("", "bad host", "host;rm", "-flag", "a/b"):
        with pytest.raises(ValueError, match="Invalid gpu_build_host"):
            normalize_gpu_build_host(bad_host)

    for bad_root in ("", "/", "relative/path", "/bad path", "/a/../b", "/a;rm"):
        with pytest.raises(ValueError, match="Invalid gpu_build_root"):
            normalize_gpu_build_root(bad_root)

    with pytest.raises(ValueError, match="gpu_build_jump_fallback must be a boolean"):
        _config(tmp_path, gpu_build_jump_fallback="yes")  # type: ignore[arg-type]


def test_prompt_and_codex_notes_gpu_build_sections(tmp_path: Path) -> None:
    jd = tmp_path / "job"
    base_kwargs: dict[str, Any] = dict(
        job_id="j1",
        task_title="Build app",
        task_spec="Compile and test.",
        model="gemini-4-neon-xhigh",
        job_dir=jd,
        ssh_hosts=("GPU-CRSC",),
        read_only=False,
        fuse_review="off",
        fuse_review_focus=None,
        fuse_mcp_name="ztc-fuse",
        max_fuse_review_calls=2,
    )
    p_off = build_prompt_document(**base_kwargs)
    assert "GPU remote build backend" not in p_off
    assert "gpu-remote-build" in p_off

    p_script = build_prompt_document(
        **base_kwargs,
        gpu_build=True,
        gpu_build_host="GPU-CRSC",
        gpu_build_root="/mnt/data2/zhangtiancong/engine/build",
        gpu_build_script=r"D:\tools\remote-build.ps1",
        gpu_build_jump_fallback=True,
    )
    assert "- GPU remote build backend: ENABLED" in p_script
    assert "## GPU remote build backend (optional offload)" in p_script
    assert "/mnt/data2/zhangtiancong/engine/build/bin/ztc-build" in p_script
    assert r'& "D:\tools\remote-build.ps1"' in p_script
    assert "[-JumpFallback]" in p_script
    assert "MSVC/Win32" in p_script
    assert "node-current" in p_script

    p_no_script = build_prompt_document(
        **base_kwargs,
        gpu_build=True,
        gpu_build_host="GPU-CRSC",
        gpu_build_root="/custom/build",
        gpu_build_script=None,
        gpu_build_jump_fallback=False,
    )
    assert "no local helper script is configured" in p_no_script
    assert "/custom/build/bin/ztc-build" in p_no_script
    assert "jump fallback: `off`" in p_no_script
    assert "[-JumpFallback]" not in p_no_script

    assert "gpu_build" in CODEX_ENGINE_NOTES
    assert "gpu-remote-build" in CODEX_ENGINE_NOTES
    prompt_path = tmp_path / "prompt.md"
    prompt_path.write_text(p_script, encoding="utf-8")
    codex_in = compose_codex_input("Run task", [("TASK BRIEF", prompt_path)])
    assert "## GPU remote build backend (optional offload)" in codex_in
    assert "ztc-build" in codex_in


@pytest.mark.asyncio
async def test_submit_task_gpu_build_happy_path_and_default_off(tmp_path: Path) -> None:
    script = tmp_path / "remote-build.ps1"
    script.write_text("# stub\n", encoding="utf-8")

    # Default off leaves prompt and payloads untouched
    cfg_def = _config(tmp_path / "def", gpu_build_script=str(script))
    mgr_def = JobManager(cfg_def)
    sub_off = await mgr_def.submit_task(
        task_title="Local style task",
        task_spec="Do work",
        fuse_review="off",
    )
    assert "gpu_build" not in sub_off
    assert "GPU remote build backend" not in (Path(sub_off["job_dir"]) / "prompt.md").read_text(encoding="utf-8")

    # Auto-includes GPU-CRSC when ssh_hosts=None and default_ssh_hosts omits it
    cfg_on = _config(
        tmp_path / "on",
        allowed_ssh_hosts=("opi5plus", "GPU-CRSC"),
        default_ssh_hosts=("opi5plus",),
        gpu_build_script=str(script),
    )
    mgr_on = JobManager(cfg_on)
    sub_on = await mgr_on.submit_task(
        task_title="Remote compile task",
        task_spec="Run remote build and tests",
        fuse_review="off",
        gpu_build=True,
    )
    assert sub_on["gpu_build"] is True
    assert sub_on["gpu_build_host"] == "GPU-CRSC"
    assert sub_on["gpu_build_root"] == DEFAULT_GPU_BUILD_ROOT
    assert "GPU-CRSC" in sub_on["ssh_hosts"]
    assert "opi5plus" in sub_on["ssh_hosts"]

    job_dir = Path(sub_on["job_dir"])
    spec = json.loads((job_dir / "spec.json").read_text(encoding="utf-8"))
    assert spec["gpu_build"] is True
    assert spec["gpu_build_host"] == "GPU-CRSC"
    assert spec["gpu_build_root"] == DEFAULT_GPU_BUILD_ROOT
    prompt_txt = (job_dir / "prompt.md").read_text(encoding="utf-8")
    assert "## GPU remote build backend (optional offload)" in prompt_txt
    assert str(script) in prompt_txt

    st_init = read_status(mgr_on._files(sub_on["job_id"]))  # noqa: SLF001
    assert st_init is not None and st_init["gpu_build"] is True and st_init["gpu_build_host"] == "GPU-CRSC"

    listed = mgr_on.list_jobs(limit=10)["jobs"]
    row = next(r for r in listed if r["job_id"] == sub_on["job_id"])
    assert row["gpu_build"] is True
    assert row["gpu_build_host"] == "GPU-CRSC"

    polled = await mgr_on.poll_task(sub_on["job_id"], wait_seconds=20)
    assert polled["status"] == "SUCCESS"
    assert polled["gpu_build"] is True
    assert polled["gpu_build_host"] == "GPU-CRSC"

    full = json.loads((job_dir / "full_result.json").read_text(encoding="utf-8"))
    assert full["gpu_build"] is True
    assert full["gpu_build_host"] == "GPU-CRSC"
    assert full["gpu_build_root"] == DEFAULT_GPU_BUILD_ROOT


@pytest.mark.asyncio
async def test_submit_task_gpu_build_missing_script_warns_and_validation_errors(
    tmp_path: Path,
) -> None:
    missing_script = str(tmp_path / "does-not-exist.ps1")
    mgr = JobManager(_config(tmp_path / "a", gpu_build_script=missing_script))

    with pytest.raises(ValueError, match="gpu_build must be a boolean"):
        await mgr.submit_task(task_title="t", task_spec="s", gpu_build="yes")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="requires 'GPU-CRSC' in ssh_hosts"):
        await mgr.submit_task(task_title="t", task_spec="s", ssh_hosts=[], gpu_build=True)

    with pytest.raises(ValueError, match="requires 'GPU-CRSC' in ssh_hosts"):
        await mgr.submit_task(task_title="t", task_spec="s", ssh_hosts=["opi5plus"], gpu_build=True)

    mgr_no_host = JobManager(_config(tmp_path / "b", allowed_ssh_hosts=("opi5plus",), default_ssh_hosts=("opi5plus",)))
    with pytest.raises(ValueError, match="ZTC_WF_ALLOWED_SSH_HOSTS"):
        await mgr_no_host.submit_task(task_title="t", task_spec="s", gpu_build=True)

    sub = await mgr.submit_task(
        task_title="No script fallback",
        task_spec="Use direct ztc-build",
        fuse_review="off",
        gpu_build=True,
    )
    assert any("helper script not found" in w for w in sub.get("warnings") or [])
    prompt_txt = (Path(sub["job_dir"]) / "prompt.md").read_text(encoding="utf-8")
    assert "no local helper script is configured" in prompt_txt


@pytest.mark.asyncio
async def test_health_check_gpu_build_and_deep_probe(tmp_path: Path) -> None:
    script = tmp_path / "remote-build.ps1"
    script.write_text("# stub\n", encoding="utf-8")
    mgr = JobManager(_config(tmp_path, gpu_build_script=str(script)))

    hc = await mgr.health_check(deep=False)
    gb = hc["gpu_build"]
    assert gb == {
        "host": "GPU-CRSC",
        "root": DEFAULT_GPU_BUILD_ROOT,
        "host_allowed": True,
        "script_path": str(script),
        "script_available": True,
        "jump_fallback": True,
    }

    calls: list[list[str]] = []

    async def fake_run(cmd: list[str], timeout: float, engine: str | None = None) -> tuple[int, str, str]:
        calls.append(cmd)
        if "test -x" in cmd[-1]:
            return 0, "READY\n", ""
        if cmd[-1] == "hostname":
            return 0, "crscuav\n", ""
        return 0, "gemini-4-neon-high\ngemini-4-neon-xhigh\n", ""

    mgr._run = fake_run  # type: ignore[method-assign]
    hc_deep = await mgr.health_check(deep=True)
    assert hc_deep["gpu_build"]["ztc_build_ready"] is True
    assert hc_deep["gpu_build"]["probe"] == "READY"
    assert any("test -x /mnt/data2/zhangtiancong/engine/build/bin/ztc-build" in c[-1] for c in calls)

    async def fake_run_missing(cmd: list[str], timeout: float, engine: str | None = None) -> tuple[int, str, str]:
        if "test -x" in cmd[-1]:
            return 0, "MISSING\n", ""
        if cmd[-1] == "hostname":
            return 0, "crscuav\n", ""
        return 0, "gemini-4-neon-high\ngemini-4-neon-xhigh\n", ""

    mgr._run = fake_run_missing  # type: ignore[method-assign]
    hc_missing = await mgr.health_check(deep=True)
    assert hc_missing["gpu_build"]["ztc_build_ready"] is False
    assert hc_missing["gpu_build"]["probe"] == "MISSING"


@pytest.mark.asyncio
@pytest.mark.parametrize("host_client", ["claude", "codex", "agy"])
async def test_instructions_and_mcp_schema_all_hosts(tmp_path: Path, host_client: str) -> None:
    kwargs: dict[str, Any] = dict(host_client=host_client)
    if host_client == "agy":
        kwargs["allowed_engines"] = ("gemini_web",)
        kwargs["gemini_web_models"] = ("gemini-web-neon-task-high",)
        kwargs["default_model"] = "gemini-web-neon-task-high"
    elif host_client == "codex":
        kwargs["allowed_engines"] = ("agy",)
    else:
        kwargs["allowed_engines"] = ("agy", "codex")
        kwargs["codex_models"] = ("gpt-6.3-astra-xhigh",)

    cfg = _config(tmp_path / host_client, **kwargs)
    inst = build_instructions(cfg)
    assert "gpu_build=true" in inst
    assert "GPU-CRSC" in inst

    srv, _ = create_server(cfg)
    tools = await srv.list_tools()
    submit = next(t for t in tools if t.name == "wf_submit_task")
    inp = submit.model_dump(by_alias=True, exclude_none=True)["inputSchema"]
    raw_bytes = len(json.dumps(inp, ensure_ascii=False).encode("utf-8"))
    assert raw_bytes < 4000, f"{host_client} wf_submit_task schema {raw_bytes} B >= 4000 B"
    assert inp["additionalProperties"] is False
    gb_prop = inp["properties"]["gpu_build"]
    assert gb_prop["type"] == "boolean"
    assert gb_prop["default"] is False
    assert "description" in gb_prop and gb_prop["description"].strip()
