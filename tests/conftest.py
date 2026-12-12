"""Shared test setup."""

from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def _ignore_machine_local_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    # A developer's untracked local.env (real host aliases, queue root) must not leak into tests that
    # check the built-in defaults. Tests of the loader point ZTC_WF_LOCAL_ENV at their own file.
    monkeypatch.setenv("ZTC_WF_LOCAL_ENV", "off")
    # Isolate tests from any real ~/.claude sessions or transcripts on the developer's machine.
    monkeypatch.setenv("ZTC_WF_CLAUDE_CONFIG_DIR", str(tmp_path / "_no_claude_config"))
    # Tests may themselves run under Claude Code, which exports its pid and session id.
    monkeypatch.delenv("CLAUDE_PID", raising=False)
    monkeypatch.delenv("CLAUDE_CODE_SESSION_ID", raising=False)
    # Isolate tests from any real ~/.config/colab-cli sessions.json or operator Colab/rclone env vars.
    monkeypatch.setenv("ZTC_WF_COLAB_CLI_CONFIG", str(tmp_path / "_no_colab_sessions.json"))
    monkeypatch.setenv("ZTC_WF_RCLONE", "off")
    # Never reach a real OpenAI Codex CLI from the tests (codex tests pass a fake via codex_command_prefix).
    monkeypatch.setenv("ZTC_WF_CODEX", "off")
    # Never take the real machine-wide ChatGPT account lock from the tests.
    monkeypatch.setenv("ZTC_WF_CODEX_ACCOUNT_LOCK", str(tmp_path / "_codex_account.lock"))
    for _ck in ("ZTC_WF_CODEX_MODELS", "ZTC_WF_CODEX_MAX_CONCURRENT", "ZTC_WF_CODEX_AUTH_RETRY_S",
                "OPENAI_API_KEY", "CODEX_API_KEY"):
        monkeypatch.delenv(_ck, raising=False)
    for _k in (
        "ZTC_WF_COLAB_CLI",
        "ZTC_WF_COLAB_PYTHON",
        "ZTC_WF_COLAB_AUTH",
        "ZTC_WF_COLAB_QUOTA_PROJECT",
        "ZTC_WF_COLAB_DAILY_CU",
        "ZTC_WF_COLAB_MAX_RUNTIMES",
        "ZTC_WF_COLAB_ALLOWED",
        "ZTC_WF_COLAB_IDLE_MIN",
        "ZTC_WF_COLAB_RESUME_GRACE_MIN",
        "ZTC_WF_COLAB_POLL_SEC",
        "ZTC_WF_COLAB_ALLOW_LOOPBACK",
        "ZTC_WF_DRIVE_CACHE_GB",
        "ZTC_WF_DATA_DRIVE_REMOTE",
        "ZTC_WF_RCLONE_CONFIG",
        "ZTC_WF_DRIVE_DENY_GLOBS",
        "ZTC_WF_PUSH_MAX_GB",
        "ZTC_WF_JOB_ID",
        "ZTC_WF_JOB_DIR",
        "ZTC_WF_STATE_DIR",
    ):
        monkeypatch.delenv(_k, raising=False)
