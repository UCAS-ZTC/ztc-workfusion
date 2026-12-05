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
