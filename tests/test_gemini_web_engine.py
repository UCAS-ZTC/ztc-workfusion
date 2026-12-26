"""Unit tests for the opt-in `gemini_web` engine (zero network/quota calls)."""

from __future__ import annotations

from pathlib import Path

import pytest

from ztc_workfusion.agy_runner import classify_failure
from ztc_workfusion.config import WorkfusionConfig
from ztc_workfusion.engines import (
    DEFAULT_ENGINES,
    ENGINE_AGY,
    ENGINE_CODEX,
    ENGINE_GEMINI_WEB,
    engine_for_model,
    engine_label,
    gemini_web_model_allowed,
    parse_allowed_engines,
    parse_gemini_web_models,
    split_gemini_web_model,
    uses_codex_protocol,
)
from ztc_workfusion.gemini_web_runner import (
    build_gemini_web_command,
    gemini_web_env,
    normalize_gwb_base_url,
)
from ztc_workfusion.models import JobStatus


def test_gemini_web_model_parsing_and_routing() -> None:
    assert parse_allowed_engines(None) == DEFAULT_ENGINES == (ENGINE_AGY, ENGINE_CODEX)
    assert parse_allowed_engines("agy,gemini_web") == (ENGINE_AGY, ENGINE_GEMINI_WEB)
    assert parse_allowed_engines("gemini_web") == (ENGINE_GEMINI_WEB,)

    assert gemini_web_model_allowed("gemini-web-neon-task-high") is True
    assert gemini_web_model_allowed("gemini-web-carbon-task-low") is True
    assert gemini_web_model_allowed("gemini-web-helium-task-medium") is True
    assert gemini_web_model_allowed("gemini-web-3.5-flash-lite") is True
    assert gemini_web_model_allowed("gemini-web-auto") is True
    # Non-task stalling models or mismatched efforts are rejected.
    assert gemini_web_model_allowed("gemini-web-neon-high") is False
    assert gemini_web_model_allowed("gemini-web-3.5-flash-lite-high") is False
    assert gemini_web_model_allowed("gemini-4-neon-xhigh") is False

    assert split_gemini_web_model("gemini-web-neon-task-high") == ("gemini-neon-task", "high")
    assert split_gemini_web_model("gemini-web-3.5-flash-lite") == ("gemini-3.5-flash-lite", None)
    assert engine_for_model("gemini-web-neon-task-high") == ENGINE_GEMINI_WEB
    assert engine_for_model("gemini-4-neon-xhigh") == ENGINE_AGY
    assert uses_codex_protocol(ENGINE_CODEX) is True
    assert uses_codex_protocol(ENGINE_GEMINI_WEB) is True
    assert uses_codex_protocol(ENGINE_AGY) is False
    assert "Gemini Web" in engine_label(ENGINE_GEMINI_WEB)


def test_config_anti_recursion_for_codex_and_agy_hosts(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("ZTC_WF_HOST_CLIENT", "codex")
    monkeypatch.setenv("ZTC_WF_ALLOWED_ENGINES", "agy,codex,gemini_web")
    monkeypatch.setenv("ZTC_WF_LOCAL_ENV", "off")
    cfg_codex = WorkfusionConfig.from_env()
    assert cfg_codex.allowed_engines == (ENGINE_AGY, ENGINE_GEMINI_WEB)
    assert cfg_codex.engine_allowed(ENGINE_CODEX) is False
    assert cfg_codex.engine_allowed(ENGINE_GEMINI_WEB) is True
    assert "gemini-web-neon-task-high" in cfg_codex.all_models
    assert cfg_codex.validate_model("gemini-web-neon-task-high") == "gemini-web-neon-task-high"

    monkeypatch.setenv("ZTC_WF_HOST_CLIENT", "agy")
    monkeypatch.setenv("ZTC_WF_ALLOWED_ENGINES", "agy,gemini_web")
    cfg_agy = WorkfusionConfig.from_env()
    assert cfg_agy.allowed_engines == (ENGINE_GEMINI_WEB,)
    assert cfg_agy.engine_allowed(ENGINE_AGY) is False
    assert cfg_agy.default_model.startswith("gemini-web-")
    with pytest.raises(ValueError, match="anti-recursion"):
        cfg_agy.validate_model("gemini-4-neon-xhigh")


def test_gemini_web_command_env_and_failure_classification(tmp_path: Path) -> None:
    cmd = build_gemini_web_command(
        node_exe=r"C:\node24\node.exe",
        codex_exe=r"C:\codex\codex.exe",
        workspace_dir=tmp_path,
        resume_thread_id=None,
        read_only=True,
    )
    assert cmd[0].endswith("node.exe")
    assert cmd[1].endswith("gwb_codex_exec.mjs")
    assert cmd[2] == "--"
    assert cmd[3].endswith("codex.exe")
    assert "--ignore-user-config" in cmd
    assert "--json" in cmd
    assert "-s" in cmd and "read-only" in cmd
    assert "-m" not in cmd  # injected by gwb_codex_exec.mjs after ephemeral gateway starts

    env = gemini_web_env(bridge_dir=r"C:\bridge", base_url="http://127.0.0.1:8007", model="gemini-web-neon-task-high")
    assert env == {
        "GWB_BRIDGE_DIR": r"C:\bridge",
        "GWB_BASE_URL": "http://127.0.0.1:8007/v1",
        "GWB_MODEL": "gemini-neon-task",
        "GWB_EFFORT": "high",
    }
    with pytest.raises(ValueError, match="loopback"):
        normalize_gwb_base_url("https://evil.example.com/v1")

    assert classify_failure("ECONNREFUSED 127.0.0.1:8007", ENGINE_GEMINI_WEB)[0] == JobStatus.FAILED
    assert classify_failure("no available account in Gemini-Web2API", ENGINE_GEMINI_WEB)[0] == JobStatus.AUTH_REQUIRED
    assert classify_failure("HTTP 429 rate limit cooldown", ENGINE_GEMINI_WEB)[0] == JobStatus.QUOTA_EXCEEDED


def test_extract_data_uris_and_generate_validation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import base64
    from ztc_workfusion.gemini_web_runner import extract_and_save_data_uris, run_gemini_web_generate
    from ztc_workfusion.server import create_server

    raw_img = b"\xff\xd8\xff\xe0TESTJPEGDATA1234567890"
    b64 = base64.b64encode(raw_img).decode("ascii")
    md = f"Here is your image:\n![[Generated Image 1]](data:image/jpeg;base64,{b64})\nDone."
    cleaned, saved = extract_and_save_data_uris(md, tmp_path / "out", prefix="img")
    assert "data:image/jpeg" not in cleaned
    assert len(saved) == 1
    saved_path = Path(saved[0]["path"])
    assert saved_path.is_file()
    assert saved_path.suffix == ".jpg"
    assert saved_path.read_bytes() == raw_img

    with pytest.raises(ValueError, match="Unsupported Gemini Web specialty model"):
        run_gemini_web_generate(prompt="hi", model="gemini-4-neon-xhigh")
    with pytest.raises(ValueError, match="loopback"):
        run_gemini_web_generate(prompt="hi", model="gemini-3.1-flash-image", base_url="https://example.com/v1")

    monkeypatch.setenv("ZTC_WF_HOST_CLIENT", "agy")
    monkeypatch.setenv("ZTC_WF_ALLOWED_ENGINES", "gemini_web")
    monkeypatch.setenv("ZTC_WF_LOCAL_ENV", "off")
    srv = create_server(WorkfusionConfig.from_env())
    assert srv is not None


def test_ensure_gemini_web_backend_autostart(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import ztc_workfusion.gemini_web_runner as gwr

    fake_exe = tmp_path / "backend" / "gemini-web2api-v0.2.4" / "gemini-web2api.exe"
    fake_exe.parent.mkdir(parents=True, exist_ok=True)
    fake_exe.write_bytes(b"fake")
    monkeypatch.setenv("ZTC_WF_GWB_BACKEND_BIN", str(fake_exe))
    monkeypatch.setenv("ZTC_WF_GWB_AUTOSTART", "1")

    calls = {"probe": 0, "spawn": 0}

    def fake_fetch(url: str, timeout: float = 2.0) -> list[str]:
        calls["probe"] += 1
        if calls["spawn"] == 0:
            raise OSError("connection refused")
        return ["gemini-neon-task", "gemini-3.5-flash-lite"]

    def fake_spawn(exe: Path, host: str, port: int) -> None:
        calls["spawn"] += 1
        assert exe == fake_exe
        assert host == "127.0.0.1"
        assert port == 8007

    monkeypatch.setattr(gwr, "_fetch_backend_models", fake_fetch)
    monkeypatch.setattr(gwr, "_spawn_detached_backend", fake_spawn)
    res = gwr.ensure_gemini_web_backend(base_url="http://127.0.0.1:8007/v1", state_dir=tmp_path / "state")
    assert res["reachable"] is True
    assert res["auto_started"] is True
    assert calls["spawn"] == 1
    assert "gemini-neon-task" in res["models"]
