"""Runtime configuration and safety constraints for ztc-workfusion."""

from __future__ import annotations

import os
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

# <repo>/src/ztc_workfusion/config.py -> parents[2] is <repo>
PACKAGE_ROOT = Path(__file__).resolve().parents[2]

# Model ids verified with `agy models` (agy 1.5.21, 2026-12-05).
ALLOWED_MODELS: tuple[str, ...] = ("gemini-4-neon-high", "gemini-4-neon-xhigh")
DEFAULT_MODEL: str = "gemini-4-neon-high"

# Hosts a task may name; empty by default (configure via ZTC_WF_ALLOWED_SSH_HOSTS / ZTC_WF_DEFAULT_SSH_HOSTS).
ALLOWED_SSH_HOSTS: tuple[str, ...] = ()
DEFAULT_SSH_HOSTS: tuple[str, ...] = ()

DEFAULT_FUSE_MCP_NAME: str = "ztc-fuse"
# Default install location of the Antigravity CLI on Windows (%LOCALAPPDATA%\agy\bin\agy.exe).
DEFAULT_WINDOWS_AGY_PATH: str = str(Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
                                    / "agy" / "bin" / "agy.exe")
# agy's global MCP registry. agy cuts an MCP tool call off after 180 s unless the server entry sets
# `timeoutSeconds`; an Opus xhigh review through ztc-fuse takes 5-6 min (measured 2026-12-05), so the ztc-fuse
# entry needs at least FUSE_MIN_TIMEOUT_S (setup/register_ztc_fuse_to_agy.ps1 writes 960).
DEFAULT_AGY_MCP_CONFIG: Path = Path.home() / ".gemini" / "config" / "mcp_config.json"
AGY_DEFAULT_MCP_TIMEOUT_S: int = 180
FUSE_MIN_TIMEOUT_S: int = 900


def _env_str(name: str, default: str) -> str:
    raw = os.environ.get(name, "").strip()
    return raw or default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int, minimum: int, maximum: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        val = int(raw.strip())
    except ValueError:
        return default
    return max(minimum, min(val, maximum))


def _env_tuple(name: str, default: tuple[str, ...]) -> tuple[str, ...]:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    items = tuple(x.strip() for x in raw.split(",") if x.strip())
    return items or default


# Server-side gq queue root for verification cross-checks; off (None) unless ZTC_WF_GQ_ROOT is set.
DEFAULT_GQ_ROOT: Optional[str] = None


def _gq_root_from_env() -> Optional[str]:
    raw = os.environ.get("ZTC_WF_GQ_ROOT", "").strip()
    if not raw or raw.lower() in {"off", "none", "-"}:
        return None
    return raw


def resolve_default_agy_bin() -> str:
    """Resolve the unmodified local Antigravity CLI executable."""
    env_bin = os.environ.get("ZTC_WF_AGY_BIN", "").strip()
    if env_bin:
        return env_bin
    if Path(DEFAULT_WINDOWS_AGY_PATH).exists():
        return DEFAULT_WINDOWS_AGY_PATH
    return shutil.which("agy") or "agy"


@dataclass(frozen=True)
class WorkfusionConfig:
    """Immutable server configuration. Runners receive the parts they need through spec.json."""

    agy_bin: str = field(default_factory=resolve_default_agy_bin)
    # argv prefix replacing agy_bin; used by the tests ([python, fake_agy.py]).
    agy_command_prefix: Optional[tuple[str, ...]] = None
    # Interpreter for detached runners and the `wait` CLI (the venv python when launched by uv).
    python_exe: str = field(default_factory=lambda: sys.executable)
    allowed_models: tuple[str, ...] = ALLOWED_MODELS
    default_model: str = DEFAULT_MODEL
    allowed_ssh_hosts: tuple[str, ...] = ALLOWED_SSH_HOSTS
    default_ssh_hosts: tuple[str, ...] = DEFAULT_SSH_HOSTS
    fuse_mcp_name: str = DEFAULT_FUSE_MCP_NAME
    max_fuse_review_calls: int = 2
    agy_mcp_config: Path = DEFAULT_AGY_MCP_CONFIG
    schema_path: Path = field(default_factory=lambda: PACKAGE_ROOT / "schemas" / "cv_report_schema.json")
    agy_settings_path: Path = field(default_factory=lambda: PACKAGE_ROOT / "config" / "agy_worker_settings.json")
    state_dir: Path = field(default_factory=lambda: PACKAGE_ROOT / "state")
    default_workspace: Optional[str] = None
    max_return_bytes: int = 4096
    max_tool_calls: int = 300
    max_consecutive_failures: int = 8
    default_timeout_minutes: int = 60
    max_timeout_minutes: int = 240
    default_poll_wait_seconds: int = 0
    max_poll_wait_seconds: int = 600
    max_concurrent_jobs: int = 4
    disable_slash_commands: bool = True
    skip_permissions: bool = False
    # Supervisor cross-checks after each job (verify.py): queue records live in <gq_root>/{pending,running,...}.
    gq_root: Optional[str] = DEFAULT_GQ_ROOT
    verify_remote: bool = True

    # ---- derived paths -------------------------------------------------
    @property
    def sessions_file(self) -> Path:
        return self.state_dir / "sessions.json"

    @property
    def locks_dir(self) -> Path:
        return self.state_dir / "locks"

    @property
    def jobs_index_dir(self) -> Path:
        return self.state_dir / "jobs"

    def agy_argv(self) -> list[str]:
        return list(self.agy_command_prefix) if self.agy_command_prefix else [self.agy_bin]

    # ---- validation ----------------------------------------------------
    def validate_model(self, model: Optional[str]) -> str:
        chosen = (model or self.default_model).strip()
        if chosen not in self.allowed_models:
            raise ValueError(
                f"Unsupported model '{chosen}'. ztc-workfusion strictly allows only: "
                f"{', '.join(self.allowed_models)}."
            )
        return chosen

    def validate_ssh_hosts(self, hosts: Optional[list[str]]) -> tuple[str, ...]:
        if not hosts:
            return self.default_ssh_hosts
        cleaned: list[str] = []
        for h in hosts:
            h = (h or "").strip()
            if not h:
                continue
            if h not in self.allowed_ssh_hosts:
                allowed = ", ".join(self.allowed_ssh_hosts) or "(none configured; set ZTC_WF_ALLOWED_SSH_HOSTS)"
                raise ValueError(
                    f"SSH host '{h}' is not allowed. Allowed: {allowed}."
                )
            if h not in cleaned:
                cleaned.append(h)
        return tuple(cleaned) or self.default_ssh_hosts

    def clamp_timeout_minutes(self, timeout_minutes: Optional[int]) -> int:
        val = self.default_timeout_minutes if timeout_minutes is None else int(timeout_minutes)
        return max(1, min(val, self.max_timeout_minutes))

    def clamp_poll_wait_seconds(self, wait_seconds: Optional[int]) -> int:
        val = self.default_poll_wait_seconds if wait_seconds is None else int(wait_seconds)
        return max(0, min(val, self.max_poll_wait_seconds))

    @classmethod
    def from_env(cls) -> "WorkfusionConfig":
        default_model = _env_str("ZTC_WF_DEFAULT_MODEL", DEFAULT_MODEL)
        if default_model not in ALLOWED_MODELS:
            default_model = DEFAULT_MODEL
        allowed_hosts = _env_tuple("ZTC_WF_ALLOWED_SSH_HOSTS", ALLOWED_SSH_HOSTS)
        default_hosts = tuple(
            h for h in _env_tuple("ZTC_WF_DEFAULT_SSH_HOSTS", DEFAULT_SSH_HOSTS) if h in allowed_hosts
        ) or allowed_hosts[:1]
        schema_env = os.environ.get("ZTC_WF_SCHEMA_PATH", "").strip()
        settings_env = os.environ.get("ZTC_WF_SETTINGS_PATH", "").strip()
        state_env = os.environ.get("ZTC_WF_STATE_DIR", "").strip()
        workspace_env = os.environ.get("ZTC_WF_DEFAULT_WORKSPACE", "").strip()
        mcp_cfg_env = os.environ.get("ZTC_WF_AGY_MCP_CONFIG", "").strip()
        return cls(
            agy_bin=resolve_default_agy_bin(),
            default_model=default_model,
            allowed_ssh_hosts=allowed_hosts,
            default_ssh_hosts=default_hosts,
            fuse_mcp_name=_env_str("ZTC_WF_FUSE_MCP_NAME", DEFAULT_FUSE_MCP_NAME),
            max_fuse_review_calls=_env_int("ZTC_WF_MAX_FUSE_CALLS", 2, 1, 5),
            agy_mcp_config=Path(mcp_cfg_env) if mcp_cfg_env else DEFAULT_AGY_MCP_CONFIG,
            schema_path=Path(schema_env) if schema_env else PACKAGE_ROOT / "schemas" / "cv_report_schema.json",
            agy_settings_path=(
                Path(settings_env) if settings_env else PACKAGE_ROOT / "config" / "agy_worker_settings.json"
            ),
            state_dir=Path(state_env) if state_env else PACKAGE_ROOT / "state",
            default_workspace=workspace_env or None,
            max_return_bytes=_env_int("ZTC_WF_MAX_RETURN_BYTES", 4096, 1024, 32768),
            max_tool_calls=_env_int("ZTC_WF_MAX_TOOL_CALLS", 300, 10, 2000),
            max_consecutive_failures=_env_int("ZTC_WF_MAX_CONSECUTIVE_FAILURES", 8, 2, 50),
            default_timeout_minutes=_env_int("ZTC_WF_DEFAULT_TIMEOUT_MIN", 60, 1, 480),
            max_timeout_minutes=_env_int("ZTC_WF_MAX_TIMEOUT_MIN", 240, 2, 480),
            default_poll_wait_seconds=_env_int("ZTC_WF_POLL_DEFAULT_SEC", 0, 0, 600),
            max_poll_wait_seconds=_env_int("ZTC_WF_POLL_MAX_SEC", 600, 5, 3000),
            max_concurrent_jobs=_env_int("ZTC_WF_MAX_CONCURRENT", 4, 1, 16),
            disable_slash_commands=_env_bool("ZTC_WF_DISABLE_SLASH_COMMANDS", True),
            skip_permissions=_env_bool("ZTC_WF_SKIP_PERMISSIONS", False),
            gq_root=_gq_root_from_env(),
            verify_remote=_env_bool("ZTC_WF_VERIFY_REMOTE", True),
        )
