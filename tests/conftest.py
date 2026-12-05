"""Shared test setup."""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _ignore_machine_local_env(monkeypatch: pytest.MonkeyPatch) -> None:
    # A developer's untracked local.env (real host aliases, queue root) must not leak into tests that
    # check the built-in defaults. Tests of the loader point ZTC_WF_LOCAL_ENV at their own file.
    monkeypatch.setenv("ZTC_WF_LOCAL_ENV", "off")
