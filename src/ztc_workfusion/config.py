"""Runtime configuration and safety constraints for ztc-workfusion."""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from .engines import (AGY_EFFORTS, DEFAULT_CODEX_MAX_CONCURRENT, DEFAULT_CODEX_MODELS, DEFAULT_ENGINES,
                      DEFAULT_GEMINI_WEB_MAX_CONCURRENT, DEFAULT_GEMINI_WEB_MODELS, ENGINE_AGY, ENGINE_CODEX,
                      ENGINE_GEMINI_WEB, ENGINES, MAX_CODEX_CONCURRENT_CAP, MAX_GEMINI_WEB_CONCURRENT_CAP,
                      MIN_CODEX_VERSION, agy_model_allowed, engine_for_model, parse_agy_extra_models,
                      parse_allowed_engines, parse_codex_models, parse_gemini_web_models)

# <repo>/src/ztc_workfusion/config.py -> parents[2] is <repo>
PACKAGE_ROOT = Path(__file__).resolve().parents[2]

# Machine-specific settings (host aliases, queue root) can live in an untracked `local.env` next to
# pyproject.toml, as KEY=VALUE lines. MCP hosts restart a server without re-reading their own config
# (`/mcp` reconnect keeps the env it started with), so a file the server reads itself takes effect on a
# reconnect. Only ZTC_WF_* keys are read; a variable already set in the environment wins.
LOCAL_ENV_FILE: Path = PACKAGE_ROOT / "local.env"
LOCAL_ENV_STATE: dict[str, object] = {"file": None, "keys": [], "error": None}


def load_local_env() -> dict[str, object]:
    """Load ZTC_WF_* defaults from the local env file into os.environ (setdefault). Never raises."""
    raw = os.environ.get("ZTC_WF_LOCAL_ENV", "").strip()
    if raw.lower() in {"off", "none", "-"}:
        LOCAL_ENV_STATE.update(file=None, keys=[], error=None)
        return LOCAL_ENV_STATE
    path = Path(raw) if raw else LOCAL_ENV_FILE
    if not path.is_file():
        LOCAL_ENV_STATE.update(file=None, keys=[], error=None)
        return LOCAL_ENV_STATE
    keys: list[str] = []
    try:
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            s = line.strip()
            if not s or s.startswith("#") or "=" not in s:
                continue
            key, value = (p.strip() for p in s.split("=", 1))
            if not key.startswith("ZTC_WF_") or key == "ZTC_WF_LOCAL_ENV":
                continue
            if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
                value = value[1:-1]
            if key not in os.environ:
                os.environ[key] = value
                keys.append(key)
        LOCAL_ENV_STATE.update(file=str(path), keys=keys, error=None)
    except (OSError, UnicodeDecodeError) as exc:
        LOCAL_ENV_STATE.update(file=str(path), keys=keys, error=f"{type(exc).__name__}: {exc}")
    return LOCAL_ENV_STATE

# Model ids verified with `agy models` (agy 1.5.21 / 1.6.1).
ALLOWED_MODELS: tuple[str, ...] = ("gemini-4-neon-high", "gemini-4-neon-xhigh")
DEFAULT_MODEL: str = "gemini-4-neon-high"
DEFAULT_CODEX_HOST_MODEL: str = "gemini-4-neon-xhigh"

# Multi-host orchestrator defaults (v1.7.0+: Claude Code, OpenAI Codex, and Antigravity `agy`).
VALID_HOST_CLIENTS: tuple[str, ...] = ("claude", "codex", "agy")
VALID_SHELL_KINDS: tuple[str, ...] = ("bash", "pwsh")
DEFAULT_MAX_RETURN_BYTES: int = 4096
DEFAULT_CODEX_HOST_MAX_RETURN_BYTES: int = 16384
MAX_RETURN_BYTES_CAP: int = 65536
DEFAULT_CODEX_HOST_POLL_MAX_SEC: int = 55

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
MCP_STALL_GRACE_S: int = 120
DEFAULT_STALL_MINUTES: int = 30
MIN_STALL_MINUTES: int = 3
MAX_STALL_MINUTES: int = 720
DEFAULT_STALL_SECONDS: int = DEFAULT_STALL_MINUTES * 60
MAX_CONCURRENT_CAP: int = 4
MAX_RESERVED_SLOTS: int = 1
DEFAULT_RESERVED_SLOTS: int = 1  # additive extra slot(s) on top of max_concurrent_jobs (4 normal + 1 high <= 5)
VALID_PRIORITIES: tuple[str, ...] = ("normal", "high")
DEFAULT_PRIORITY: str = "normal"
DEFAULT_UNATTENDED_MINUTES: int = 120
MAX_UNATTENDED_MINUTES: int = 10080
DEFAULT_UNATTENDED_SECONDS: int = DEFAULT_UNATTENDED_MINUTES * 60
BACKSTOP_MAX_NUDGES: int = 2
BACKSTOP_CPU_WINDOW_S: float = 1800.0
BACKSTOP_CPU_THRESHOLD_S: float = 1.0
DEFAULT_GPU_POLL_SEC: int = 60
MAX_GPU_POLL_SEC: int = 86400

# Continue-in-place and automatic quota-wait settings (v1.3.0+).
DEFAULT_MAX_CONTINUES: int = 5
MAX_CONTINUES_CAP: int = 50
DEFAULT_AGY_404_RETRIES: int = 1
MAX_AGY_404_RETRIES: int = 2
DEFAULT_AGY_404_RETRY_DELAY_S: float = 60.0
DEFAULT_QUOTA_POLL_SEC: int = 300
MIN_QUOTA_POLL_SEC: int = 10
MAX_QUOTA_POLL_SEC: int = 3600
DEFAULT_QUOTA_MAX_HOURS: float = 24.0
MAX_QUOTA_MAX_HOURS: float = 168.0
DEFAULT_QUOTA_RESUME_GAP_SEC: float = 60.0
MAX_QUOTA_RESUME_GAP_SEC: float = 600.0

# Optional Google Colab supplementary GPU backend (v1.1.0+).
DEFAULT_COLAB_BUDGET_CU: float = 20.0
MAX_COLAB_BUDGET_CU: float = 10000.0
DEFAULT_COLAB_DAILY_CU: float = 100.0
MAX_COLAB_DAILY_CU: float = 100000.0
DEFAULT_COLAB_MAX_RUNTIMES: int = 2
MAX_COLAB_RUNTIMES_CAP: int = 20
KNOWN_COLAB_GPU_ACCELERATORS: tuple[str, ...] = ("T4", "L4", "G4", "A100", "H100")
KNOWN_COLAB_TPU_ACCELERATORS: tuple[str, ...] = ("V5E1", "V6E1")
KNOWN_COLAB_ACCELERATORS: frozenset[str] = frozenset(
    KNOWN_COLAB_GPU_ACCELERATORS + KNOWN_COLAB_TPU_ACCELERATORS + ("CPU",)
)
DEFAULT_COLAB_ALLOWED: tuple[str, ...] = ("T4", "L4", "G4", "A100", "H100")
DEFAULT_COLAB_IDLE_MIN: float = 20.0
MAX_COLAB_IDLE_MIN: float = 1440.0
# Grace (minutes) after an owner job leaves a park / quota wait or its runner (re)starts, before the
# idle reaper may stop its runtimes. A negative value means "same as the idle limit".
DEFAULT_COLAB_RESUME_GRACE_MIN: float = -1.0
DEFAULT_COLAB_POLL_SEC: int = 120
MAX_COLAB_POLL_SEC: int = 86400
DEFAULT_DRIVE_CACHE_GB: float = 2000.0
MAX_DRIVE_CACHE_GB: float = 100000.0
DEFAULT_DATA_DRIVE_REMOTE: str = "wfdrive"
DATA_DRIVE_REMOTE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
VALID_DRIVE_WORKER_WRITE: tuple[str, ...] = ("full", "results")
# Kept at "full" to preserve documented v1.5.0 behavior and existing contracts; set
# ZTC_WF_DRIVE_WORKER_WRITE=results to confine workers strictly to ztc-results/<own_job_id>/**.
DEFAULT_DRIVE_WORKER_WRITE: str = "full"
DEFAULT_PUSH_MAX_GB: float = 0.0  # 0 = unlimited
MAX_PUSH_MAX_GB: float = 100000.0
DEFAULT_PUSH_STALL_SECONDS: float = 600.0
MAX_PUSH_STALL_SECONDS: float = 86400.0
# Optional GPU-CRSC remote build offload backend (opt-in via wf_submit_task(gpu_build=True)).
DEFAULT_GPU_BUILD_HOST: str = "GPU-CRSC"
DEFAULT_GPU_BUILD_ROOT: str = "/mnt/data2/zhangtiancong/engine/build"
DEFAULT_GPU_BUILD_SCRIPT: Path = Path(r"D:\Desktop\ztc-服务器管理\project\tools\remote-build.ps1")
GPU_BUILD_HOST_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
GPU_BUILD_ROOT_RE = re.compile(r"^/[A-Za-z0-9._/-]+$")
COLAB_WORKER_STRIP_PREFIXES: tuple[str, ...] = (
    "ZTC_WF_COLAB_",
    "ZTC_WF_DRIVE_",
    "ZTC_WF_DATA_DRIVE_",
    "ZTC_WF_RCLONE",
    "ZTC_WF_PUSH_MAX_GB",
    "ZTC_WF_PUSH_STALL_S",
    "RCLONE_",
)
# Cross-engine and sensitive ambient environment variables stripped from ALL worker processes
# (both agy and codex, regardless of colab=True). Legitimate engine auth uses CLI home/keychain
# files, and proxy / job-relay variables (HTTP_PROXY, ZTC_WF_JOB_*, etc.) remain intact.
WORKER_SCRUBBED_ENV_PREFIXES: tuple[str, ...] = (
    "CLAUDE",
    "ANTHROPIC_",
    "GEMINI_",
    "GOOGLE_",
    "ZTC_FUSE_",
    "GITHUB_",
    "HF_",
    "AWS_",
    "OPENAI_",
    "CODEX_SANDBOX",
    "CODEX_INTERNAL_",
    "CODEX_MANAGED_",
) + COLAB_WORKER_STRIP_PREFIXES
WORKER_SCRUBBED_ENV_NAMES: frozenset[str] = frozenset({
    "PYTHONPATH",
    "PYTHONHOME",
    "VIRTUAL_ENV",
    "VIRTUAL_ENV_PROMPT",
    "UV_PROJECT_ENVIRONMENT",
    "UV_RUN_RECURSION_DEPTH",
    "OPENAI_API_KEY",
    "CODEX_API_KEY",
    "OPENAI_BASE_URL",
    "ANTHROPIC_API_KEY",
    "HUGGING_FACE_HUB_TOKEN",
    "CODEX_THREAD_ID",
    "CODEX_SESSION_ID",
    "CODEX_CI",
})
# Additional prefixes stripped strictly from `agy` (Gemini) workers so parent Codex host settings
# (including CODEX_HOME) never leak into agy or its child MCP servers.
AGY_EXTRA_SCRUBBED_ENV_PREFIXES: tuple[str, ...] = ("CODEX_",)
VALID_COLAB_AUTH: tuple[str, ...] = ("oauth2", "adc")
_DISALLOWED_WIN_SHIM_EXTS: frozenset[str] = frozenset({".bat", ".cmd", ".com", ".vbs", ".js", ".ps1"})


def read_mcp_servers(mcp_config: Path) -> Optional[dict[str, dict[str, object]]]:
    """Read `mcpServers` from agy's MCP registry (tolerates UTF-8 BOM). None if unreadable."""
    try:
        data = json.loads(Path(mcp_config).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None
    servers = data.get("mcpServers") if isinstance(data, dict) else None
    if not isinstance(servers, dict):
        return None
    return {str(k): v for k, v in servers.items() if isinstance(v, dict)}


def mcp_timeout_from_servers(
    servers: Optional[dict[str, dict[str, object]]], server_name: str
) -> Optional[int]:
    """Look up `timeoutSeconds` in an already-loaded `mcpServers` dict (case-insensitive fallback)."""
    if servers is None or not server_name:
        return None
    entry = servers.get(server_name)
    if entry is None:
        target = server_name.lower()
        entry = next((v for k, v in servers.items() if k.lower() == target), None)
    if not isinstance(entry, dict):
        return None
    raw = entry.get("timeoutSeconds")
    if raw is None or isinstance(raw, bool):
        return AGY_DEFAULT_MCP_TIMEOUT_S
    try:
        val = int(raw)
    except (TypeError, ValueError):
        return AGY_DEFAULT_MCP_TIMEOUT_S
    return val if val > 0 else AGY_DEFAULT_MCP_TIMEOUT_S


def read_mcp_timeout(mcp_config: Path, server_name: str) -> Optional[int]:
    """Return `timeoutSeconds` for `server_name` in agy's MCP registry, or AGY_DEFAULT_MCP_TIMEOUT_S when the
    entry exists without a valid positive key. None if the registry is unreadable or has no such entry."""
    return mcp_timeout_from_servers(read_mcp_servers(mcp_config), server_name)


def clamp_stall_minutes(minutes: float) -> float:
    """Validate finite non-bool `minutes` and clamp to `[MIN_STALL_MINUTES, MAX_STALL_MINUTES]`."""
    if isinstance(minutes, bool):
        raise ValueError(f"stall_minutes must be a number, got {minutes!r}.")
    try:
        val = float(minutes)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid stall_minutes value: {minutes!r}.") from exc
    if not math.isfinite(val):
        raise ValueError(f"stall_minutes must be finite, got {minutes!r}.")
    clamped = max(float(MIN_STALL_MINUTES), min(val, float(MAX_STALL_MINUTES)))
    return round(clamped, 2)


def effective_unattended_seconds(unattended_seconds: float, stall_seconds: float) -> float:
    """Per-job unattended backstop window: `0` stays disabled; otherwise `max(unattended, 2 * stall_seconds)`."""
    u = float(unattended_seconds)
    if u <= 0.0:
        return 0.0
    s = max(0.0, float(stall_seconds))
    return max(u, 2.0 * s)


def normalize_priority(value: object, *, default: str = DEFAULT_PRIORITY) -> str:
    """Validate task priority (`'normal'` or `'high'`). Raises `ValueError` on invalid input."""
    if value is None:
        return default
    if isinstance(value, bool):
        raise ValueError(f"priority must be one of {VALID_PRIORITIES}, got {value!r}.")
    if not isinstance(value, str):
        raise ValueError(f"priority must be one of {VALID_PRIORITIES}, got {value!r}.")
    v = value.strip().lower()
    if not v:
        return default
    if v not in VALID_PRIORITIES:
        raise ValueError(f"priority must be one of {VALID_PRIORITIES}, got {value!r}.")
    return v


def normalize_priority_safe(value: object) -> str:
    """Lossless fallback reader for status/spec records: `'high'` only when explicit, else `'normal'`."""
    return "high" if isinstance(value, str) and value.strip().lower() == "high" else DEFAULT_PRIORITY


def effective_reserved_slots(reserved: object) -> int:
    """Clamp additive extra high-priority slot count to `0 .. MAX_RESERVED_SLOTS`.

    Reserved slots are added on top of `max_concurrent_jobs` (not carved out of it), so normal
    jobs always retain slots `0 .. cap - 1` and clamping does not depend on `cap`.
    Back-compat: every spec written before v1.0.1 has `reserved_slots` absent or `0`, which maps
    to `0` (no extra slot) under both the old carved-out and new additive semantics.
    """
    if reserved is None or isinstance(reserved, bool):
        return 0
    try:
        val = int(reserved)  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError):
        return 0
    return max(0, min(val, MAX_RESERVED_SLOTS))


def allowed_slot_indices(cap: int, reserved: object, priority: object) -> list[int]:
    """Ordered slot indices a job with `priority` may acquire under `(cap, reserved)`.

    `reserved` is additive on top of `cap` (total agy processes <= `cap + r` <=
    `MAX_CONCURRENT_CAP + MAX_RESERVED_SLOTS`):
    - `'normal'`: `0 .. cap - 1`.
    - `'high'`: extra reserved slots `cap .. cap + r - 1` first, then normal slots `0 .. cap - 1`,
      so a single high-priority job avoids consuming a normal slot while an extra reserved slot is idle.
    """
    c = max(1, min(int(cap), MAX_CONCURRENT_CAP))
    r = effective_reserved_slots(reserved)
    if normalize_priority_safe(priority) == "high":
        return list(range(c, c + r)) + list(range(0, c))
    return list(range(0, c))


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


def _env_float(name: str, default: float, minimum: float, maximum: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        val = float(raw.strip())
    except ValueError:
        return default
    if not math.isfinite(val):
        return default
    return max(minimum, min(val, maximum))


def _env_tuple(name: str, default: tuple[str, ...]) -> tuple[str, ...]:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    items = tuple(x.strip() for x in raw.split(",") if x.strip())
    return items or default


def normalize_colab_allowed(items: tuple[str, ...] | list[str]) -> tuple[str, ...]:
    """Normalize accelerator names to uppercase unique known identifiers."""
    out: list[str] = []
    for raw in items:
        s = str(raw or "").strip().upper()
        if s == "NONE":
            s = "CPU"
        if s in KNOWN_COLAB_ACCELERATORS and s not in out:
            out.append(s)
    return tuple(out)


def validate_colab_budget_cu(value: object, *, default: float = DEFAULT_COLAB_BUDGET_CU) -> float:
    """Validate finite positive non-bool per-job Colab CU budget."""
    if value is None:
        return float(default)
    if isinstance(value, bool):
        raise ValueError(f"colab_budget_cu must be a positive number, got {value!r}.")
    try:
        val = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid colab_budget_cu value: {value!r}.") from exc
    if not math.isfinite(val) or val <= 0.0 or val > MAX_COLAB_BUDGET_CU:
        raise ValueError(
            f"colab_budget_cu must be finite and in (0, {MAX_COLAB_BUDGET_CU:g}], got {value!r}."
        )
    return round(val, 4)


def resolve_default_colab_cli(raw: Optional[str] = None) -> Optional[str]:
    """Resolve `colab` CLI to an absolute path, excluding CWD on Windows and rejecting .bat/.cmd shims.

    Returns `None` if unavailable or disallowed (fail closed; never returns a bare executable name).
    """
    spec = (raw if raw is not None else os.environ.get("ZTC_WF_COLAB_CLI", "")).strip()
    if spec.lower() in {"off", "none", "-"}:
        return None
    if spec:
        has_sep = ("/" in spec) or ("\\" in spec) or (os.name == "nt" and len(spec) >= 2 and spec[1] == ":")
        if has_sep:
            cand = Path(spec).expanduser()
            if os.name == "nt" and cand.suffix.lower() in _DISALLOWED_WIN_SHIM_EXTS:
                return None
            try:
                if cand.is_file():
                    return str(cand.resolve())
            except OSError:
                return None
            return None
        name = spec
    else:
        name = "colab"

    if os.name == "nt" and Path(name).suffix.lower() in _DISALLOWED_WIN_SHIM_EXTS:
        return None

    path_env = os.environ.get("PATH", "")
    if not path_env:
        return None
    try:
        cwd_norm = os.path.normcase(os.path.normpath(os.getcwd()))
    except OSError:
        cwd_norm = ""

    suffixes = ("",) if (os.name != "nt" or Path(name).suffix) else (".exe",)
    for entry in path_env.split(os.pathsep):
        d = entry.strip().strip('"')
        if not d or d == ".":
            continue
        if os.name == "nt":
            try:
                d_norm = os.path.normcase(os.path.normpath(os.path.abspath(d)))
            except OSError:
                continue
            if cwd_norm and d_norm == cwd_norm:
                continue
        for ext in suffixes:
            cand = Path(d) / f"{name}{ext}"
            if os.name == "nt" and cand.suffix.lower() in _DISALLOWED_WIN_SHIM_EXTS:
                continue
            try:
                if cand.is_file() and (os.name == "nt" or os.access(cand, os.X_OK)):
                    return str(cand.resolve())
            except OSError:
                continue
    return None


def resolve_default_rclone(raw: Optional[str] = None) -> Optional[str]:
    """Resolve `rclone` executable to an absolute path, excluding CWD on Windows and rejecting script shims.

    Checks `ZTC_WF_RCLONE` (or `raw`), then `PATH` (skipping `.`/CWD on Windows), then Windows
    WinGet Links (`%LOCALAPPDATA%/Microsoft/WinGet/Links/rclone.exe`). Returns `None` if disabled/missing.
    """
    spec = (raw if raw is not None else os.environ.get("ZTC_WF_RCLONE", "")).strip()
    if spec.lower() in {"off", "none", "-"}:
        return None
    if spec:
        has_sep = ("/" in spec) or ("\\" in spec) or (os.name == "nt" and len(spec) >= 2 and spec[1] == ":")
        if has_sep:
            cand = Path(spec).expanduser()
            if os.name == "nt" and cand.suffix.lower() in _DISALLOWED_WIN_SHIM_EXTS:
                return None
            try:
                if cand.is_file():
                    return str(cand.resolve())
            except OSError:
                return None
            return None
        name = spec
    else:
        name = "rclone"

    if os.name == "nt" and Path(name).suffix.lower() in _DISALLOWED_WIN_SHIM_EXTS:
        return None

    path_env = os.environ.get("PATH", "")
    try:
        cwd_norm = os.path.normcase(os.path.normpath(os.getcwd()))
    except OSError:
        cwd_norm = ""

    suffixes = ("",) if (os.name != "nt" or Path(name).suffix) else (".exe",)
    if path_env:
        for entry in path_env.split(os.pathsep):
            d = entry.strip().strip('"')
            if not d or d == ".":
                continue
            if os.name == "nt":
                try:
                    d_norm = os.path.normcase(os.path.normpath(os.path.abspath(d)))
                except OSError:
                    continue
                if cwd_norm and d_norm == cwd_norm:
                    continue
            for ext in suffixes:
                cand = Path(d) / f"{name}{ext}"
                if os.name == "nt" and cand.suffix.lower() in _DISALLOWED_WIN_SHIM_EXTS:
                    continue
                try:
                    if cand.is_file() and (os.name == "nt" or os.access(cand, os.X_OK)):
                        return str(cand.resolve())
                except OSError:
                    continue

    # Windows fallback: standard WinGet Links directory when PATH was not refreshed.
    if os.name == "nt" and not spec:
        local_app = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        winget_cand = Path(local_app) / "Microsoft" / "WinGet" / "Links" / "rclone.exe"
        try:
            if winget_cand.is_file():
                return str(winget_cand.resolve())
        except OSError:
            pass
    return None


def normalize_data_drive_remote(raw: Optional[str], *, default: Optional[str] = DEFAULT_DATA_DRIVE_REMOTE) -> Optional[str]:
    """Validate and normalize an rclone remote name (or `None` when disabled via off/none/-)."""
    if raw is None:
        return default
    s = str(raw).strip().rstrip(":")
    if not s:
        return default
    if s.lower() in {"off", "none", "-"}:
        return None
    if not DATA_DRIVE_REMOTE_RE.match(s):
        raise ValueError(
            f"Invalid ZTC_WF_DATA_DRIVE_REMOTE {raw!r}: must match {DATA_DRIVE_REMOTE_RE.pattern}."
        )
    return s


def _data_drive_remote_from_env() -> Optional[str]:
    raw = os.environ.get("ZTC_WF_DATA_DRIVE_REMOTE")
    if raw is None or not raw.strip():
        return DEFAULT_DATA_DRIVE_REMOTE
    s = raw.strip().rstrip(":")
    if s.lower() in {"off", "none", "-"}:
        return None
    return s if DATA_DRIVE_REMOTE_RE.match(s) else None


def normalize_gpu_build_host(raw: str) -> str:
    """Validate an SSH host alias used for optional GPU remote build offload."""
    s = str(raw or "").strip()
    if not s or not GPU_BUILD_HOST_RE.match(s):
        raise ValueError(
            f"Invalid gpu_build_host {raw!r}: must match {GPU_BUILD_HOST_RE.pattern}."
        )
    return s


def normalize_gpu_build_root(raw: str) -> str:
    """Validate an absolute POSIX path used as the remote GPU build root."""
    s = str(raw or "").strip().rstrip("/")
    if not s or ".." in s.split("/") or not GPU_BUILD_ROOT_RE.match(s):
        raise ValueError(
            f"Invalid gpu_build_root {raw!r}: must be an absolute POSIX path matching "
            f"{GPU_BUILD_ROOT_RE.pattern} without '..'."
        )
    return s


def resolve_default_gpu_build_script() -> Optional[str]:
    """Resolve optional local helper script for GPU remote builds (ZTC_WF_GPU_BUILD_SCRIPT)."""
    raw = os.environ.get("ZTC_WF_GPU_BUILD_SCRIPT")
    if raw is not None:
        s = raw.strip()
        if not s or s.lower() in {"off", "none", "-"}:
            return None
        return s
    return str(DEFAULT_GPU_BUILD_SCRIPT) if DEFAULT_GPU_BUILD_SCRIPT.is_file() else None


def normalize_drive_worker_write(
    value: object, *, default: str = DEFAULT_DRIVE_WORKER_WRITE
) -> str:
    """Validate `drive_worker_write` (`'full'` or `'results'`). Raises `ValueError` on invalid input."""
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, str):
        raise ValueError(
            f"drive_worker_write must be one of {VALID_DRIVE_WORKER_WRITE}, got {value!r}."
        )
    v = value.strip().lower()
    if not v:
        return default
    if v not in VALID_DRIVE_WORKER_WRITE:
        raise ValueError(
            f"drive_worker_write must be one of {VALID_DRIVE_WORKER_WRITE}, got {value!r}."
        )
    return v


def _drive_worker_write_from_env() -> str:
    """Read `ZTC_WF_DRIVE_WORKER_WRITE` from env (default `'full'`; invalid values fail closed to `'results'`)."""
    raw = os.environ.get("ZTC_WF_DRIVE_WORKER_WRITE")
    if raw is None or not raw.strip():
        return DEFAULT_DRIVE_WORKER_WRITE
    v = raw.strip().lower()
    if v in VALID_DRIVE_WORKER_WRITE:
        return v
    return "results"


def normalize_drive_deny_globs(items: tuple[str, ...] | list[str] | str | None) -> tuple[str, ...]:
    """Normalize comma-separated or sequence Drive/server upload deny globs."""
    if items is None:
        return ()
    if isinstance(items, str):
        raw_list = items.split(",")
    else:
        raw_list = list(items)
    out: list[str] = []
    for raw in raw_list:
        s = str(raw or "").strip()
        if s and s not in out:
            out.append(s)
    return tuple(out)


def _colab_auth_from_env() -> Optional[str]:
    raw = os.environ.get("ZTC_WF_COLAB_AUTH", "").strip().lower()
    if not raw or raw in {"off", "none", "-"}:
        return None
    return raw if raw in VALID_COLAB_AUTH else None


def _colab_quota_project_from_env() -> Optional[str]:
    raw = os.environ.get("ZTC_WF_COLAB_QUOTA_PROJECT", "").strip()
    if not raw or raw.lower() in {"off", "none", "-"}:
        return None
    return raw


# Server-side gq queue root for verification cross-checks; off (None) unless ZTC_WF_GQ_ROOT is set.
DEFAULT_GQ_ROOT: Optional[str] = None


def _gq_root_from_env() -> Optional[str]:
    raw = os.environ.get("ZTC_WF_GQ_ROOT", "").strip()
    if not raw or raw.lower() in {"off", "none", "-"}:
        return None
    return raw


def _optional_path_from_env(name: str) -> Optional[Path]:
    raw = os.environ.get(name, "").strip()
    if not raw or raw.lower() in {"off", "none", "-"}:
        return None
    return Path(raw).expanduser()


def resolve_native_codex(candidate: Optional[str]) -> Optional[str]:
    """Resolve a `codex` path to the native executable.

    On Windows the npm install exposes shims (`codex`, `codex.cmd`, `codex.ps1`) that start node, which starts
    `vendor/<triple>/bin/codex.exe`. Running the native binary directly keeps the worker pid = the agent process
    and avoids cmd.exe re-parsing arguments. Returns None when nothing usable is found.
    """
    if not candidate:
        return None
    p = Path(candidate)
    if p.suffix.lower() == ".exe" or (os.name != "nt" and p.suffix == "" and p.is_file()
                                       and not _looks_like_node_shim(p)):
        return str(p) if p.exists() else None
    if p.suffix.lower() == ".py":
        return str(p)
    base = p.parent
    arch = "arm64" if "arm" in (os.environ.get("PROCESSOR_ARCHITECTURE", "") or "").lower() else "x64"
    triple = "aarch64-pc-windows-msvc" if arch == "arm64" else "x86_64-pc-windows-msvc"
    if os.name != "nt":  # pragma: no cover - this tool runs on Windows; keep a simple POSIX fallback
        return str(p) if p.exists() else None
    pkg = base / "node_modules" / "@openai" / "codex"
    for vendor in (pkg / "node_modules" / "@openai" / f"codex-win32-{arch}" / "vendor",
                   pkg / "vendor"):
        exe = vendor / triple / "bin" / "codex.exe"
        if exe.is_file():
            return str(exe)
    return None


def _looks_like_node_shim(p: Path) -> bool:
    try:
        head = p.read_bytes()[:256]
    except OSError:
        return False
    return head.startswith(b"#!") and (b"node" in head or b"basedir" in head)


_CODEX_BIN_VERSION_CACHE: dict[str, Optional[tuple[int, int, int]]] = {}


def _probe_codex_bin_version_cached(exe_path: str) -> Optional[tuple[int, int, int]]:
    if exe_path in _CODEX_BIN_VERSION_CACHE:
        return _CODEX_BIN_VERSION_CACHE[exe_path]
    try:
        from .codex_runner import codex_version_tuple, probe_codex_version

        ok, ver, _ = probe_codex_version([exe_path], timeout=5.0)
        parsed = codex_version_tuple(ver) if ok else None
    except Exception:  # noqa: BLE001
        parsed = None
    _CODEX_BIN_VERSION_CACHE[exe_path] = parsed
    return parsed


def _default_ztc_codex_candidate() -> Optional[str]:
    if os.name != "nt":
        return None
    base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
    shim = Path(base) / "ztc-codex" / "node_modules" / ".bin" / "codex.cmd"
    if shim.is_file():
        return resolve_native_codex(str(shim))
    return None


def resolve_default_codex_bin() -> Optional[str]:
    """`ZTC_WF_CODEX` -> dedicated `%LOCALAPPDATA%\\ztc-codex` / `codex` on PATH (preferring >= MIN_CODEX_VERSION)."""
    env_bin = os.environ.get("ZTC_WF_CODEX", "").strip()
    if env_bin.lower() in {"off", "none", "-"}:
        return None
    if env_bin:
        # Never run an npm .cmd/.ps1 shim on Windows: cmd.exe would re-parse the argv (quotes, `&` in paths) and
        # the job object would hold cmd.exe instead of codex. No native binary found = codex unavailable.
        return resolve_native_codex(env_bin) or (env_bin if os.name != "nt" else None)

    candidates: list[str] = []
    seen: set[str] = set()

    def _add(cand: Optional[str]) -> None:
        if not cand:
            return
        norm = os.path.normcase(os.path.normpath(cand))
        if norm not in seen:
            seen.add(norm)
            candidates.append(cand)

    _add(_default_ztc_codex_candidate())
    for name in ("codex.cmd", "codex.exe", "codex"):
        found = shutil.which(name)
        if found:
            _add(resolve_native_codex(found))
    if not candidates:
        return None
    if len(candidates) == 1:
        return candidates[0]
    best_path: Optional[str] = None
    best_ver: Optional[tuple[int, int, int]] = None
    for cand in candidates:
        ver = _probe_codex_bin_version_cached(cand)
        if ver is not None and ver >= MIN_CODEX_VERSION:
            if best_ver is None or ver > best_ver:
                best_ver = ver
                best_path = cand
    return best_path or candidates[0]


def normalize_host_client(value: Optional[str]) -> str:
    """Normalize explicit host client (`claude` | `codex` | `agy`; alias `gpt` -> `codex`)."""
    raw = str(value or "claude").strip().lower()
    if raw in ("codex", "gpt", "openai", "astra"):
        return "codex"
    if raw in ("claude", "claude-code", "anthropic"):
        return "claude"
    if raw in ("agy", "antigravity"):
        return "agy"
    raise ValueError(f"Unsupported host_client {value!r}. Expected 'auto', 'claude', 'codex', or 'agy'.")


def _windows_ancestor_has_codex(start_pid: Optional[int] = None, max_depth: int = 12) -> bool:
    """Best-effort Windows Toolhelp ancestor scan for `codex.exe` when Track B helper is absent."""
    if os.name != "nt":
        return False
    try:
        import ctypes
        from ctypes import wintypes

        class _PE32W(ctypes.Structure):
            _fields_ = [
                ("dwSize", wintypes.DWORD),
                ("cntUsage", wintypes.DWORD),
                ("th32ProcessID", wintypes.DWORD),
                ("th32DefaultHeapID", ctypes.c_size_t),
                ("th32ModuleID", wintypes.DWORD),
                ("cntThreads", wintypes.DWORD),
                ("th32ParentProcessID", wintypes.DWORD),
                ("pcPriClassBase", ctypes.c_long),
                ("dwFlags", wintypes.DWORD),
                ("szExeFile", wintypes.WCHAR * 260),
            ]

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        snap = k32.CreateToolhelp32Snapshot(0x00000002, 0)
        if snap in (None, 0, wintypes.HANDLE(-1).value):
            return False
        ppids: dict[int, int] = {}
        names: dict[int, str] = {}
        try:
            entry = _PE32W()
            entry.dwSize = ctypes.sizeof(_PE32W)
            ok = k32.Process32FirstW(snap, ctypes.byref(entry))
            while ok:
                pid = int(entry.th32ProcessID)
                ppids[pid] = int(entry.th32ParentProcessID)
                names[pid] = str(entry.szExeFile or "").lower()
                ok = k32.Process32NextW(snap, ctypes.byref(entry))
        finally:
            k32.CloseHandle(snap)
        cur = int(os.getpid() if start_pid is None else start_pid)
        visited: set[int] = set()
        for _ in range(max_depth + 1):
            if cur <= 0 or cur in visited:
                break
            visited.add(cur)
            if names.get(cur) == "codex.exe":
                return True
            nxt = ppids.get(cur)
            if not nxt or nxt == cur:
                break
            cur = nxt
    except Exception:  # noqa: BLE001
        return False
    return False


def detect_host_client(explicit: Optional[str] = None) -> str:
    """Resolve active host client (`claude` or `codex`) from explicit config, env, or ancestor processes."""
    raw = (explicit if explicit is not None else os.environ.get("ZTC_WF_HOST_CLIENT", "")).strip().lower()
    if raw and raw != "auto":
        return normalize_host_client(raw)
    if os.environ.get("CLAUDE_PID", "").strip() or os.environ.get("CLAUDE_CODE_SESSION_ID", "").strip():
        return "claude"
    try:
        from . import claude_origin

        if claude_origin.find_claude_session() is not None:
            return "claude"
        if os.environ.get("CODEX_THREAD_ID", "").strip():
            return "codex"
        find_cdx = getattr(claude_origin, "find_codex_host_pid", None)
        if callable(find_cdx):
            if find_cdx() is not None:
                return "codex"
        elif _windows_ancestor_has_codex():
            return "codex"
    except Exception:  # noqa: BLE001
        if os.environ.get("CODEX_THREAD_ID", "").strip():
            return "codex"
    return "claude"


def _codex_account_lock_default() -> Path:
    from .codex_exec import account_lock_path

    return account_lock_path()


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
    # Dual-host identity & engine policy (v1.7.0+): 'claude' or 'codex'. When 'codex', GPT/codex worker
    # delegation is hard-disabled to prevent self-recursion and ChatGPT single-account contention.
    host_client: str = "claude"
    allowed_engines: tuple[str, ...] = ENGINES
    shell_kind: str = "auto"
    agy_effort: Optional[str] = None
    agy_no_server: bool = False
    agy_print_timeout: Optional[str] = None
    # Second engine (v1.6.0+): OpenAI Codex CLI (ChatGPT sign-in). None = not installed / disabled.
    codex_bin: Optional[str] = field(default_factory=resolve_default_codex_bin)
    # argv prefix replacing codex_bin; used by the tests ([python, fake_codex.py]).
    codex_command_prefix: Optional[tuple[str, ...]] = None
    codex_models: tuple[str, ...] = DEFAULT_CODEX_MODELS
    codex_max_concurrent: int = DEFAULT_CODEX_MAX_CONCURRENT
    # Machine-wide ChatGPT account lock shared with other tools (ztc-fuse via `ztc-wf codex-exec`).
    codex_account_lock: Path = field(default_factory=lambda: _codex_account_lock_default())
    # Third engine (opt-in): Gemini Web Ultra via local `gemini-web-bridge` + `Gemini-Web2API`.
    gemini_web_node: Optional[str] = None
    gemini_web_bridge_dir: Optional[str] = None
    gemini_web_base_url: str = "http://127.0.0.1:8007/v1"
    gemini_web_codex_bin: Optional[str] = None
    gemini_web_models: tuple[str, ...] = ()
    gemini_web_max_concurrent: int = DEFAULT_GEMINI_WEB_MAX_CONCURRENT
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
    briefs_dir: Path = field(default_factory=lambda: PACKAGE_ROOT / "templates" / "briefs")
    state_dir: Path = field(default_factory=lambda: PACKAGE_ROOT / "state")
    default_workspace: Optional[str] = None
    max_return_bytes: int = 4096
    max_tool_calls: int = 2000
    max_consecutive_failures: int = 12
    stall_seconds: float = float(DEFAULT_STALL_SECONDS)
    unattended_seconds: float = float(DEFAULT_UNATTENDED_SECONDS)
    default_poll_wait_seconds: int = 0
    max_poll_wait_seconds: int = 600
    max_concurrent_jobs: int = MAX_CONCURRENT_CAP
    reserved_slots: int = DEFAULT_RESERVED_SLOTS
    disable_slash_commands: bool = True
    skip_permissions: bool = False
    agy_sandbox_read_only: bool = False
    codex_bypass_sandbox: bool = True
    allow_undetached_runner: bool = False
    # Supervisor cross-checks after each job (verify.py): queue records live in <gq_root>/{pending,running,...}.
    gq_root: Optional[str] = DEFAULT_GQ_ROOT
    verify_remote: bool = True
    # Optional research guardrails JSON file (ZTC_WF_RULES_FILE; else <workspace>/.workfusion/rules.json if present).
    rules_file: Optional[Path] = None
    # Background GPU/queue status poller interval in seconds (0 disables; also off when no default ssh host).
    gpu_poll_seconds: int = DEFAULT_GPU_POLL_SEC
    # Optional Google Colab supplementary GPU backend settings (v1.1.0+).
    colab_cli: Optional[str] = field(default_factory=resolve_default_colab_cli)
    colab_cli_explicit: bool = False
    colab_command_prefix: Optional[tuple[str, ...]] = None
    colab_python: Optional[str] = None
    colab_cli_config: Optional[Path] = None
    colab_auth: Optional[str] = None
    colab_quota_project: Optional[str] = field(default=None, repr=False)
    colab_daily_cu: float = DEFAULT_COLAB_DAILY_CU
    colab_max_runtimes: int = DEFAULT_COLAB_MAX_RUNTIMES
    colab_allowed: tuple[str, ...] = DEFAULT_COLAB_ALLOWED
    colab_idle_min: float = DEFAULT_COLAB_IDLE_MIN
    colab_resume_grace_min: float = DEFAULT_COLAB_RESUME_GRACE_MIN
    colab_poll_seconds: int = DEFAULT_COLAB_POLL_SEC
    allow_loopback_colab_url: bool = False
    # Google Drive data cache cap in decimal GB (v1.2.0+; ZTC_WF_DRIVE_CACHE_GB, default 2000).
    drive_cache_gb: float = DEFAULT_DRIVE_CACHE_GB
    # Continue-in-place & automatic quota-wait settings (v1.3.0+).
    max_continues: int = DEFAULT_MAX_CONTINUES
    agy_404_retries: int = DEFAULT_AGY_404_RETRIES
    quota_poll_seconds: float = float(DEFAULT_QUOTA_POLL_SEC)
    quota_max_hours: float = DEFAULT_QUOTA_MAX_HOURS
    quota_resume_gap_seconds: float = DEFAULT_QUOTA_RESUME_GAP_SEC
    # Dedicated data Drive via rclone (v1.4.0+ / v1.5.0+; ZTC_WF_DATA_DRIVE_REMOTE, ZTC_WF_DRIVE_WORKER_WRITE, ...).
    data_drive_remote: Optional[str] = DEFAULT_DATA_DRIVE_REMOTE
    drive_worker_write: str = DEFAULT_DRIVE_WORKER_WRITE
    rclone_cli: Optional[str] = field(default_factory=resolve_default_rclone)
    rclone_command_prefix: Optional[tuple[str, ...]] = None
    rclone_config: Optional[Path] = None
    drive_deny_globs: tuple[str, ...] = ()
    push_max_gb: float = DEFAULT_PUSH_MAX_GB
    push_stall_seconds: float = DEFAULT_PUSH_STALL_SECONDS
    # Optional GPU-CRSC remote build offload backend (ZTC_WF_GPU_BUILD_*).
    gpu_build_host: str = DEFAULT_GPU_BUILD_HOST
    gpu_build_root: str = DEFAULT_GPU_BUILD_ROOT
    gpu_build_script: Optional[str] = field(default_factory=resolve_default_gpu_build_script)
    gpu_build_jump_fallback: bool = True
    # Test-only Drive endpoint overrides (dataclass-only, never read from env).
    drive_api_base: Optional[str] = None
    drive_upload_base: Optional[str] = None
    drive_token_uri: Optional[str] = None

    def __post_init__(self) -> None:
        host = normalize_host_client(self.host_client)
        object.__setattr__(self, "host_client", host)
        # Hard Luma invariant: agy allowed_models may ONLY contain Gemini models (never Claude/Anthropic/GPT).
        clean_agy_models: list[str] = []
        for m in self.allowed_models:
            ms = str(m or "").strip()
            if not agy_model_allowed(ms):
                raise ValueError(
                    f"Disallowed agy model {m!r}: agy strictly allows Gemini models only (never Claude/GPT)."
                )
            if ms not in clean_agy_models:
                clean_agy_models.append(ms)
        if not clean_agy_models:
            clean_agy_models = list(ALLOWED_MODELS)
        object.__setattr__(self, "allowed_models", tuple(clean_agy_models))

        # Normalize allowed_engines and enforce hard anti-recursion per host.
        norm_engines = parse_allowed_engines(",".join(self.allowed_engines), default=DEFAULT_ENGINES)
        if host == "codex":
            norm_engines = tuple(e for e in norm_engines if e != ENGINE_CODEX) or (ENGINE_AGY,)
        elif host == "agy":
            norm_engines = tuple(e for e in norm_engines if e != ENGINE_AGY) or (ENGINE_GEMINI_WEB,)
        object.__setattr__(self, "allowed_engines", norm_engines)

        sk = str(self.shell_kind or "auto").strip().lower()
        if sk not in ("auto",) + VALID_SHELL_KINDS:
            raise ValueError(f"shell_kind must be 'auto', 'bash', or 'pwsh', got {self.shell_kind!r}.")
        object.__setattr__(self, "shell_kind", sk)

        if self.agy_effort is not None:
            eff = str(self.agy_effort).strip().lower()
            if not eff:
                object.__setattr__(self, "agy_effort", None)
            elif eff not in AGY_EFFORTS:
                raise ValueError(f"agy_effort must be one of {AGY_EFFORTS}, got {self.agy_effort!r}.")
            else:
                object.__setattr__(self, "agy_effort", eff)

        if self.agy_print_timeout is not None:
            pt = str(self.agy_print_timeout).strip()
            object.__setattr__(self, "agy_print_timeout", pt or None)

        clamped = max(1, min(int(self.max_concurrent_jobs), MAX_CONCURRENT_CAP))
        object.__setattr__(self, "max_concurrent_jobs", clamped)
        object.__setattr__(
            self, "codex_max_concurrent", max(1, min(int(self.codex_max_concurrent), MAX_CODEX_CONCURRENT_CAP))
        )
        if ENGINE_CODEX not in norm_engines:
            object.__setattr__(self, "codex_models", ())
            object.__setattr__(self, "codex_bin", None)
            object.__setattr__(self, "codex_command_prefix", None)
        else:
            cdx = tuple(
                m for m in parse_codex_models(",".join(self.codex_models), default=()) if m not in self.allowed_models
            )
            object.__setattr__(self, "codex_models", cdx)
        object.__setattr__(
            self, "gemini_web_max_concurrent",
            max(1, min(int(self.gemini_web_max_concurrent), MAX_GEMINI_WEB_CONCURRENT_CAP)),
        )
        if ENGINE_GEMINI_WEB not in norm_engines:
            object.__setattr__(self, "gemini_web_models", ())
            object.__setattr__(self, "gemini_web_node", None)
            object.__setattr__(self, "gemini_web_bridge_dir", None)
            object.__setattr__(self, "gemini_web_codex_bin", None)
        else:
            gwb_m = tuple(
                m for m in parse_gemini_web_models(",".join(self.gemini_web_models), default=())
                if m not in self.allowed_models
            )
            object.__setattr__(self, "gemini_web_models", gwb_m)
        if self.default_model not in self.all_models:
            if ENGINE_AGY in norm_engines:
                object.__setattr__(self, "default_model", self.allowed_models[0])
            elif self.all_models:
                object.__setattr__(self, "default_model", self.all_models[0])
        if isinstance(self.reserved_slots, bool):
            raise ValueError(f"reserved_slots must be a non-negative integer, got {self.reserved_slots!r}.")
        try:
            raw_res = int(self.reserved_slots)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"reserved_slots must be a non-negative integer, got {self.reserved_slots!r}.") from exc
        object.__setattr__(self, "reserved_slots", max(0, min(raw_res, MAX_RESERVED_SLOTS)))
        stall = float(self.stall_seconds)
        if not math.isfinite(stall) or stall <= 0:
            raise ValueError(f"stall_seconds must be a finite positive number, got {self.stall_seconds!r}.")
        object.__setattr__(self, "stall_seconds", stall)
        unatt = float(self.unattended_seconds)
        if not math.isfinite(unatt) or unatt < 0:
            raise ValueError(
                f"unattended_seconds must be a finite non-negative number (0 = off), got {self.unattended_seconds!r}."
            )
        object.__setattr__(self, "unattended_seconds", unatt)
        gp = int(self.gpu_poll_seconds)
        if gp < 0:
            raise ValueError(f"gpu_poll_seconds must be a non-negative integer (0 = off), got {self.gpu_poll_seconds!r}.")
        object.__setattr__(self, "gpu_poll_seconds", min(gp, MAX_GPU_POLL_SEC))
        cd = float(self.colab_daily_cu)
        if not math.isfinite(cd) or cd < 0.0:
            raise ValueError(f"colab_daily_cu must be a finite non-negative number, got {self.colab_daily_cu!r}.")
        object.__setattr__(self, "colab_daily_cu", min(cd, MAX_COLAB_DAILY_CU))
        cm = int(self.colab_max_runtimes)
        if isinstance(self.colab_max_runtimes, bool) or cm < 0:
            raise ValueError(
                f"colab_max_runtimes must be a non-negative integer, got {self.colab_max_runtimes!r}."
            )
        object.__setattr__(self, "colab_max_runtimes", min(cm, MAX_COLAB_RUNTIMES_CAP))
        object.__setattr__(self, "colab_allowed", normalize_colab_allowed(self.colab_allowed))
        ci = float(self.colab_idle_min)
        if not math.isfinite(ci) or ci < 0.0:
            raise ValueError(f"colab_idle_min must be a finite non-negative number, got {self.colab_idle_min!r}.")
        object.__setattr__(self, "colab_idle_min", min(ci, MAX_COLAB_IDLE_MIN))
        cg = float(self.colab_resume_grace_min)
        if not math.isfinite(cg):
            raise ValueError(
                f"colab_resume_grace_min must be a finite number (negative = idle limit), got {self.colab_resume_grace_min!r}."
            )
        object.__setattr__(self, "colab_resume_grace_min", -1.0 if cg < 0.0 else min(cg, MAX_COLAB_IDLE_MIN))
        object.__setattr__(self, "gpu_build_host", normalize_gpu_build_host(self.gpu_build_host))
        object.__setattr__(self, "gpu_build_root", normalize_gpu_build_root(self.gpu_build_root))
        if self.gpu_build_script is not None:
            gbs = str(self.gpu_build_script).strip()
            object.__setattr__(self, "gpu_build_script", gbs or None)
        if not isinstance(self.gpu_build_jump_fallback, bool):
            raise ValueError(
                f"gpu_build_jump_fallback must be a boolean, got {self.gpu_build_jump_fallback!r}."
            )
        cp = int(self.colab_poll_seconds)
        if isinstance(self.colab_poll_seconds, bool) or cp < 0:
            raise ValueError(
                f"colab_poll_seconds must be a non-negative integer (0 = off), got {self.colab_poll_seconds!r}."
            )
        object.__setattr__(self, "colab_poll_seconds", min(cp, MAX_COLAB_POLL_SEC))
        if self.colab_auth is not None:
            auth_clean = str(self.colab_auth).strip().lower()
            if auth_clean not in VALID_COLAB_AUTH:
                raise ValueError(f"colab_auth must be one of {VALID_COLAB_AUTH}, got {self.colab_auth!r}.")
            object.__setattr__(self, "colab_auth", auth_clean)
        if isinstance(self.max_continues, bool):
            raise ValueError(f"max_continues must be a non-negative integer, got {self.max_continues!r}.")
        mc = int(self.max_continues)
        if mc < 0:
            raise ValueError(f"max_continues must be a non-negative integer, got {self.max_continues!r}.")
        object.__setattr__(self, "max_continues", min(mc, MAX_CONTINUES_CAP))
        if isinstance(self.agy_404_retries, bool):
            raise ValueError(f"agy_404_retries must be a non-negative integer, got {self.agy_404_retries!r}.")
        r404 = int(self.agy_404_retries)
        if r404 < 0:
            raise ValueError(f"agy_404_retries must be a non-negative integer, got {self.agy_404_retries!r}.")
        object.__setattr__(self, "agy_404_retries", min(r404, MAX_AGY_404_RETRIES))
        qp = float(self.quota_poll_seconds)
        if isinstance(self.quota_poll_seconds, bool) or not math.isfinite(qp) or qp <= 0.0:
            raise ValueError(
                f"quota_poll_seconds must be a finite positive number, got {self.quota_poll_seconds!r}."
            )
        object.__setattr__(self, "quota_poll_seconds", min(qp, float(MAX_QUOTA_POLL_SEC)))
        qm = float(self.quota_max_hours)
        if isinstance(self.quota_max_hours, bool) or not math.isfinite(qm) or qm < 0.0:
            raise ValueError(
                f"quota_max_hours must be a finite non-negative number (0 = off), got {self.quota_max_hours!r}."
            )
        object.__setattr__(self, "quota_max_hours", min(qm, MAX_QUOTA_MAX_HOURS))
        qg = float(self.quota_resume_gap_seconds)
        if isinstance(self.quota_resume_gap_seconds, bool) or not math.isfinite(qg) or qg < 0.0:
            raise ValueError(
                f"quota_resume_gap_seconds must be a finite non-negative number, got {self.quota_resume_gap_seconds!r}."
            )
        object.__setattr__(self, "quota_resume_gap_seconds", min(qg, MAX_QUOTA_RESUME_GAP_SEC))
        if self.data_drive_remote is not None:
            object.__setattr__(
                self, "data_drive_remote", normalize_data_drive_remote(self.data_drive_remote, default=None)
            )
        object.__setattr__(
            self, "drive_worker_write", normalize_drive_worker_write(self.drive_worker_write)
        )
        object.__setattr__(self, "drive_deny_globs", normalize_drive_deny_globs(self.drive_deny_globs))
        pm = float(self.push_max_gb)
        if not math.isfinite(pm) or pm < 0.0:
            raise ValueError(f"push_max_gb must be a finite non-negative number, got {self.push_max_gb!r}.")
        object.__setattr__(self, "push_max_gb", min(pm, MAX_PUSH_MAX_GB))
        ps = float(self.push_stall_seconds)
        if isinstance(self.push_stall_seconds, bool) or not math.isfinite(ps) or ps < 0.0:
            raise ValueError(
                f"push_stall_seconds must be a finite non-negative number (0 = off), got {self.push_stall_seconds!r}."
            )
        object.__setattr__(self, "push_stall_seconds", min(ps, MAX_PUSH_STALL_SECONDS))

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

    @property
    def known_good_file(self) -> Path:
        return self.state_dir / "agy_known_good.json"

    @property
    def gpu_status_file(self) -> Path:
        return self.state_dir / "gpu_status.json"

    @property
    def gpu_poll_lock(self) -> Path:
        return self.locks_dir / "gpu_status.lock"

    @property
    def digest_seen_file(self) -> Path:
        return self.state_dir / "digest_seen.json"

    @property
    def digest_seen_lock(self) -> Path:
        return self.locks_dir / "digest_seen.lock"

    @property
    def workstreams_dir(self) -> Path:
        return self.state_dir / "workstreams"

    @property
    def servers_dir(self) -> Path:
        return self.state_dir / "servers"

    @property
    def quota_probe_file(self) -> Path:
        return self.state_dir / "quota_probe.json"

    @property
    def quota_probe_lock(self) -> Path:
        return self.locks_dir / "quota_probe.lock"

    @property
    def quota_resume_gate_file(self) -> Path:
        return self.state_dir / "quota_resume_gate.json"

    @property
    def quota_resume_lock(self) -> Path:
        return self.locks_dir / "quota_resume.lock"

    @property
    def colab_dir(self) -> Path:
        return self.state_dir / "colab"

    @property
    def colab_runtimes_file(self) -> Path:
        return self.colab_dir / "runtimes.json"

    @property
    def colab_policy_file(self) -> Path:
        return self.colab_dir / "policy.json"

    @property
    def colab_runtimes_lock(self) -> Path:
        return self.locks_dir / "colab_runtimes.lock"

    @property
    def colab_create_lock(self) -> Path:
        return self.locks_dir / "colab_create.lock"

    @property
    def colab_status_file(self) -> Path:
        return self.state_dir / "colab_status.json"

    @property
    def colab_status_lock(self) -> Path:
        return self.locks_dir / "colab_status.lock"

    @property
    def colab_drive_cache_file(self) -> Path:
        return self.colab_dir / "drive_cache.json"

    @property
    def colab_drive_cache_lock(self) -> Path:
        return self.locks_dir / "colab_drive_cache.lock"

    @property
    def colab_drive_hmac_key_file(self) -> Path:
        return self.colab_dir / "cache_hmac.key"

    @property
    def colab_relay_locks_dir(self) -> Path:
        return self.locks_dir / "colab_relay"

    @property
    def colab_relay_audit_dir(self) -> Path:
        return self.colab_dir / "relay"

    @property
    def colab_relay_work_dir(self) -> Path:
        return self.colab_dir / "relay_work"

    @property
    def colab_rclone_sha256_cache_file(self) -> Path:
        return self.colab_dir / "rclone_sha256_cache.json"

    def rclone_argv(self) -> Optional[list[str]]:
        """Base argv prefix for invoking `rclone` (None if unresolved or disallowed; never bare name)."""
        if self.rclone_command_prefix:
            return list(self.rclone_command_prefix)
        if not self.rclone_cli:
            return None
        p = Path(self.rclone_cli)
        if os.name == "nt" and p.suffix.lower() in _DISALLOWED_WIN_SHIM_EXTS:
            return None
        if not p.is_absolute():
            resolved = resolve_default_rclone(self.rclone_cli)
            if not resolved:
                return None
            p = Path(resolved)
        if p.suffix.lower() == ".py":
            return [self.python_exe, str(p)]
        return [str(p)]

    def colab_argv(self) -> Optional[list[str]]:
        """Base argv prefix for invoking the Colab CLI (None if unresolved or disallowed)."""
        if self.colab_command_prefix:
            return list(self.colab_command_prefix)
        if not self.colab_cli:
            return None
        p = Path(self.colab_cli)
        if os.name == "nt" and p.suffix.lower() in _DISALLOWED_WIN_SHIM_EXTS:
            return None
        if not p.is_absolute():
            resolved = resolve_default_colab_cli(self.colab_cli)
            if not resolved:
                return None
            p = Path(resolved)
        if p.suffix.lower() == ".py":
            return [self.python_exe, str(p)]
        return [str(p)]

    def colab_public_api_headers(self) -> dict[str, str]:
        """Optional headers for hosted Colab REST API calls (never log returned values)."""
        if self.colab_quota_project:
            return {"x-goog-user-project": self.colab_quota_project}
        return {}

    def agy_argv(self) -> list[str]:
        return list(self.agy_command_prefix) if self.agy_command_prefix else [self.agy_bin]

    def codex_argv(self) -> Optional[list[str]]:
        if self.codex_command_prefix:
            return list(self.codex_command_prefix)
        if not self.codex_bin:
            return None
        p = Path(self.codex_bin)
        if p.suffix.lower() == ".py":
            return [self.python_exe, str(p)]
        return [str(p)]

    @property
    def all_models(self) -> tuple[str, ...]:
        """Every accepted model id across currently allowed engines."""
        out: list[str] = []
        if ENGINE_AGY in self.allowed_engines:
            out.extend(self.allowed_models)
        if ENGINE_CODEX in self.allowed_engines:
            out.extend(m for m in self.codex_models if m not in out)
        if ENGINE_GEMINI_WEB in self.allowed_engines:
            out.extend(m for m in self.gemini_web_models if m not in out)
        return tuple(out)

    def engine_for(self, model: Optional[str]) -> str:
        return engine_for_model(
            model or self.default_model,
            agy_models=self.allowed_models,
            codex_models=self.codex_models,
            gemini_web_models=self.gemini_web_models,
        )

    def engine_allowed(self, engine: str) -> bool:
        return str(engine or "").strip().lower() in self.allowed_engines

    def resolved_shell(self) -> str:
        """Concrete shell syntax for CLI commands returned to the host ('bash' or 'pwsh')."""
        if self.shell_kind in VALID_SHELL_KINDS:
            return self.shell_kind
        if self.host_client == "codex" and os.name == "nt":
            return "pwsh"
        return "bash"

    # ---- validation ----------------------------------------------------
    def validate_model(self, model: Optional[str]) -> str:
        chosen = (model or self.default_model).strip()
        eng = self.engine_for(chosen)
        if not self.engine_allowed(eng):
            if self.host_client == "codex" and eng == ENGINE_CODEX:
                raise ValueError(
                    f"Engine 'codex' is disabled for host_client='codex' (anti-recursion: delegate "
                    f"engineering work to Gemini models: {', '.join(self.all_models)})."
                )
            if self.host_client == "agy" and eng == ENGINE_AGY:
                raise ValueError(
                    f"Engine 'agy' is disabled for host_client='agy' (anti-recursion: delegate "
                    f"work to allowed models: {', '.join(self.all_models)})."
                )
            raise ValueError(
                f"Engine '{eng}' is disabled by ZTC_WF_ALLOWED_ENGINES ({', '.join(self.allowed_engines)}). "
                f"Allowed models: {', '.join(self.all_models)}."
            )
        if chosen not in self.all_models:
            hint = "" if self.codex_models else " (GPT/codex models are enabled via ZTC_WF_CODEX_MODELS)"
            raise ValueError(
                f"Unsupported model '{chosen}'. ztc-workfusion strictly allows only: "
                f"{', '.join(self.all_models)}{hint}."
            )
        return chosen

    def validate_ssh_hosts(self, hosts: Optional[list[str]]) -> tuple[str, ...]:
        if hosts is None:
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
        return tuple(cleaned)

    def clamp_poll_wait_seconds(self, wait_seconds: Optional[int]) -> int:
        val = self.default_poll_wait_seconds if wait_seconds is None else int(wait_seconds)
        return max(0, min(val, self.max_poll_wait_seconds))

    @classmethod
    def from_env(cls) -> "WorkfusionConfig":
        load_local_env()
        host_client = detect_host_client(os.environ.get("ZTC_WF_HOST_CLIENT"))
        default_engines = (
            (ENGINE_AGY,) if host_client == "codex"
            else (ENGINE_GEMINI_WEB,) if host_client == "agy"
            else DEFAULT_ENGINES
        )
        allowed_engines = parse_allowed_engines(os.environ.get("ZTC_WF_ALLOWED_ENGINES"), default=default_engines)
        if host_client == "codex":
            allowed_engines = tuple(e for e in allowed_engines if e != ENGINE_CODEX) or (ENGINE_AGY,)
        elif host_client == "agy":
            allowed_engines = tuple(e for e in allowed_engines if e != ENGINE_AGY) or (ENGINE_GEMINI_WEB,)
        extra_agy = parse_agy_extra_models(os.environ.get("ZTC_WF_AGY_EXTRA_MODELS"))
        allowed_models = ALLOWED_MODELS + tuple(m for m in extra_agy if m not in ALLOWED_MODELS)

        raw_codex_env = os.environ.get("ZTC_WF_CODEX", "").strip().lower()
        raw_codex_models = os.environ.get("ZTC_WF_CODEX_MODELS")
        if ENGINE_CODEX not in allowed_engines:
            codex_bin = None
            codex_models: tuple[str, ...] = ()
        else:
            codex_bin = resolve_default_codex_bin()
            if raw_codex_env in {"off", "none", "-"} and raw_codex_models is None:
                codex_models = ()
            else:
                codex_models = parse_codex_models(raw_codex_models)

        if ENGINE_GEMINI_WEB in allowed_engines:
            from .gemini_web_runner import (
                DEFAULT_GWB_BASE_URL, normalize_gwb_base_url, resolve_default_gwb_bridge_dir,
                resolve_default_gwb_node,
            )
            gemini_web_node = resolve_default_gwb_node()
            gemini_web_bridge_dir = resolve_default_gwb_bridge_dir()
            raw_gwb_url = os.environ.get("ZTC_WF_GWB_BASE_URL", DEFAULT_GWB_BASE_URL).strip()
            gemini_web_base_url = normalize_gwb_base_url(raw_gwb_url)
            gemini_web_codex_bin = resolve_default_codex_bin()
            gemini_web_models = parse_gemini_web_models(os.environ.get("ZTC_WF_GEMINI_WEB_MODELS"))
        else:
            gemini_web_node = None
            gemini_web_bridge_dir = None
            gemini_web_base_url = "http://127.0.0.1:8007/v1"
            gemini_web_codex_bin = None
            gemini_web_models = ()

        fallback_default_model = (
            DEFAULT_CODEX_HOST_MODEL if host_client == "codex"
            else (gemini_web_models[0] if host_client == "agy" and gemini_web_models else DEFAULT_MODEL)
        )
        default_model = _env_str("ZTC_WF_DEFAULT_MODEL", fallback_default_model)
        valid_defaults = (
            (allowed_models if ENGINE_AGY in allowed_engines else ())
            + (codex_models if ENGINE_CODEX in allowed_engines else ())
            + (gemini_web_models if ENGINE_GEMINI_WEB in allowed_engines else ())
        )
        if valid_defaults and default_model not in valid_defaults:
            default_model = fallback_default_model if fallback_default_model in valid_defaults else valid_defaults[0]

        allowed_hosts = _env_tuple("ZTC_WF_ALLOWED_SSH_HOSTS", ALLOWED_SSH_HOSTS)
        default_hosts = tuple(
            h for h in _env_tuple("ZTC_WF_DEFAULT_SSH_HOSTS", DEFAULT_SSH_HOSTS) if h in allowed_hosts
        ) or allowed_hosts[:1]
        schema_env = os.environ.get("ZTC_WF_SCHEMA_PATH", "").strip()
        settings_env = os.environ.get("ZTC_WF_SETTINGS_PATH", "").strip()
        state_env = os.environ.get("ZTC_WF_STATE_DIR", "").strip()
        workspace_env = os.environ.get("ZTC_WF_DEFAULT_WORKSPACE", "").strip()
        mcp_cfg_env = os.environ.get("ZTC_WF_AGY_MCP_CONFIG", "").strip()
        raw_shell = _env_str("ZTC_WF_SHELL", "auto").lower()
        raw_effort = os.environ.get("ZTC_WF_AGY_EFFORT", "").strip().lower() or None
        raw_print_to = os.environ.get("ZTC_WF_AGY_PRINT_TIMEOUT", "").strip() or None
        default_ret_bytes = (
            DEFAULT_CODEX_HOST_MAX_RETURN_BYTES if host_client == "codex" else DEFAULT_MAX_RETURN_BYTES
        )
        default_poll_max = DEFAULT_CODEX_HOST_POLL_MAX_SEC if host_client == "codex" else 600
        return cls(
            agy_bin=resolve_default_agy_bin(),
            host_client=host_client,
            allowed_engines=allowed_engines,
            shell_kind=raw_shell,
            agy_effort=raw_effort,
            agy_no_server=_env_bool("ZTC_WF_AGY_NO_SERVER", False),
            agy_print_timeout=raw_print_to,
            codex_bin=codex_bin,
            codex_models=codex_models,
            codex_max_concurrent=_env_int("ZTC_WF_CODEX_MAX_CONCURRENT", DEFAULT_CODEX_MAX_CONCURRENT, 1,
                                          MAX_CODEX_CONCURRENT_CAP),
            gemini_web_node=gemini_web_node,
            gemini_web_bridge_dir=gemini_web_bridge_dir,
            gemini_web_base_url=gemini_web_base_url,
            gemini_web_codex_bin=gemini_web_codex_bin,
            gemini_web_models=gemini_web_models,
            gemini_web_max_concurrent=_env_int("ZTC_WF_GWB_MAX_CONCURRENT", DEFAULT_GEMINI_WEB_MAX_CONCURRENT, 1,
                                               MAX_GEMINI_WEB_CONCURRENT_CAP),
            allowed_models=allowed_models,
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
            max_return_bytes=_env_int("ZTC_WF_MAX_RETURN_BYTES", default_ret_bytes, 1024, MAX_RETURN_BYTES_CAP),
            max_tool_calls=_env_int("ZTC_WF_MAX_TOOL_CALLS", 2000, 10, 5000),
            max_consecutive_failures=_env_int("ZTC_WF_MAX_CONSECUTIVE_FAILURES", 12, 2, 50),
            stall_seconds=float(_env_int("ZTC_WF_STALL_MIN", DEFAULT_STALL_MINUTES,
                                         MIN_STALL_MINUTES, MAX_STALL_MINUTES) * 60),
            unattended_seconds=float(_env_int("ZTC_WF_UNATTENDED_MIN", DEFAULT_UNATTENDED_MINUTES,
                                              0, MAX_UNATTENDED_MINUTES) * 60),
            default_poll_wait_seconds=_env_int("ZTC_WF_POLL_DEFAULT_SEC", 0, 0, 600),
            max_poll_wait_seconds=_env_int("ZTC_WF_POLL_MAX_SEC", default_poll_max, 5, 3000),
            max_concurrent_jobs=_env_int("ZTC_WF_MAX_CONCURRENT", MAX_CONCURRENT_CAP, 1, MAX_CONCURRENT_CAP),
            reserved_slots=_env_int("ZTC_WF_RESERVED_SLOTS", DEFAULT_RESERVED_SLOTS, 0, MAX_RESERVED_SLOTS),
            disable_slash_commands=_env_bool("ZTC_WF_DISABLE_SLASH_COMMANDS", True),
            skip_permissions=_env_bool("ZTC_WF_SKIP_PERMISSIONS", False),
            agy_sandbox_read_only=_env_bool("ZTC_WF_AGY_SANDBOX_READ_ONLY", False),
            codex_bypass_sandbox=_env_bool("ZTC_WF_CODEX_BYPASS_SANDBOX", True),
            allow_undetached_runner=_env_bool("ZTC_WF_ALLOW_UNDETACHED_RUNNER", False),
            gq_root=_gq_root_from_env(),
            verify_remote=_env_bool("ZTC_WF_VERIFY_REMOTE", True),
            rules_file=_optional_path_from_env("ZTC_WF_RULES_FILE"),
            gpu_poll_seconds=_env_int("ZTC_WF_GPU_POLL_SEC", DEFAULT_GPU_POLL_SEC, 0, MAX_GPU_POLL_SEC),
            colab_cli=resolve_default_colab_cli(),
            colab_cli_explicit=bool(os.environ.get("ZTC_WF_COLAB_CLI", "").strip()),
            colab_python=(os.environ.get("ZTC_WF_COLAB_PYTHON", "").strip() or None),
            colab_cli_config=_optional_path_from_env("ZTC_WF_COLAB_CLI_CONFIG"),
            colab_auth=_colab_auth_from_env(),
            colab_quota_project=_colab_quota_project_from_env(),
            colab_daily_cu=_env_float("ZTC_WF_COLAB_DAILY_CU", DEFAULT_COLAB_DAILY_CU, 0.0, MAX_COLAB_DAILY_CU),
            colab_max_runtimes=_env_int(
                "ZTC_WF_COLAB_MAX_RUNTIMES", DEFAULT_COLAB_MAX_RUNTIMES, 0, MAX_COLAB_RUNTIMES_CAP
            ),
            colab_allowed=normalize_colab_allowed(_env_tuple("ZTC_WF_COLAB_ALLOWED", DEFAULT_COLAB_ALLOWED)),
            colab_idle_min=_env_float("ZTC_WF_COLAB_IDLE_MIN", DEFAULT_COLAB_IDLE_MIN, 0.0, MAX_COLAB_IDLE_MIN),
            colab_resume_grace_min=_env_float(
                "ZTC_WF_COLAB_RESUME_GRACE_MIN", DEFAULT_COLAB_RESUME_GRACE_MIN, -1.0, MAX_COLAB_IDLE_MIN,
            ),
            colab_poll_seconds=_env_int("ZTC_WF_COLAB_POLL_SEC", DEFAULT_COLAB_POLL_SEC, 0, MAX_COLAB_POLL_SEC),
            allow_loopback_colab_url=_env_bool("ZTC_WF_COLAB_ALLOW_LOOPBACK", False),
            drive_cache_gb=_env_float("ZTC_WF_DRIVE_CACHE_GB", DEFAULT_DRIVE_CACHE_GB, 0.0, MAX_DRIVE_CACHE_GB),
            max_continues=_env_int("ZTC_WF_MAX_CONTINUES", DEFAULT_MAX_CONTINUES, 0, MAX_CONTINUES_CAP),
            agy_404_retries=_env_int(
                "ZTC_WF_AGY_404_RETRIES", DEFAULT_AGY_404_RETRIES, 0, MAX_AGY_404_RETRIES,
            ),
            quota_poll_seconds=float(_env_int(
                "ZTC_WF_QUOTA_POLL_SEC", DEFAULT_QUOTA_POLL_SEC, MIN_QUOTA_POLL_SEC, MAX_QUOTA_POLL_SEC,
            )),
            quota_max_hours=_env_float(
                "ZTC_WF_QUOTA_MAX_HOURS", DEFAULT_QUOTA_MAX_HOURS, 0.0, MAX_QUOTA_MAX_HOURS,
            ),
            quota_resume_gap_seconds=_env_float(
                "ZTC_WF_QUOTA_RESUME_GAP_SEC", DEFAULT_QUOTA_RESUME_GAP_SEC, 1.0, MAX_QUOTA_RESUME_GAP_SEC,
            ),
            data_drive_remote=_data_drive_remote_from_env(),
            drive_worker_write=_drive_worker_write_from_env(),
            rclone_cli=resolve_default_rclone(),
            rclone_config=_optional_path_from_env("ZTC_WF_RCLONE_CONFIG"),
            drive_deny_globs=normalize_drive_deny_globs(os.environ.get("ZTC_WF_DRIVE_DENY_GLOBS", "")),
            push_max_gb=_env_float("ZTC_WF_PUSH_MAX_GB", DEFAULT_PUSH_MAX_GB, 0.0, MAX_PUSH_MAX_GB),
            push_stall_seconds=_env_float(
                "ZTC_WF_PUSH_STALL_S", DEFAULT_PUSH_STALL_SECONDS, 0.0, MAX_PUSH_STALL_SECONDS
            ),
            gpu_build_host=_env_str("ZTC_WF_GPU_BUILD_HOST", DEFAULT_GPU_BUILD_HOST),
            gpu_build_root=_env_str("ZTC_WF_GPU_BUILD_ROOT", DEFAULT_GPU_BUILD_ROOT),
            gpu_build_script=resolve_default_gpu_build_script(),
            gpu_build_jump_fallback=_env_bool("ZTC_WF_GPU_BUILD_JUMP_FALLBACK", True),
        )
