"""Dedicated Data Drive transfer backend via rclone (v1.4.0).

Separates large-dataset & experiment-result storage (dedicated data Drive remote, default `wfdrive`)
from the Colab login account's Drive (`ztc-wf-cache`):

- **Runtime bootstrap & credentials**: delivers a minimal `rclone.conf` containing ONLY the configured
  data-Drive remote section over HTTPS Jupyter Contents API into a `0700`/`0600` staging slot, moves it
  atomically to `/tmp/.wf/rclone.conf` (`0600`) with canonical refresh-token idempotency, wipes the
  staging directory, and installs an official linux-amd64 `rclone` binary pinned to the PC's exact
  `vX.Y.Z` version and verified against agreeing `SHA256SUMS` from both `downloads.rclone.org` and
  GitHub releases.
- **Credential safety inside `agy` workers**: never runs credential-bearing `rclone` inside an `agy`
  worker shell (which has a local MITM HTTPS proxy) and never derives `--ca-cert` from ambient
  `SSL_CERT_FILE`. Worker `fetch --drive`, `save`, and `drive-pull` strictly route through the v1.4
  runner relay outside `agy`, failing closed if the supervising runner lacks the capability.
- **Streaming `fetch --drive`**: single `.tar` streams `rclone cat` -> MD5 + CVE-2025-4517-safe
  extractor (deletes staged partial files on MD5 mismatch); folder mode extracts each top-level `.tar`
  into `--map <tarname>=<dir>` or `<dst>/<stem>/` (never blindly merging) and copies non-tar files
  with `rclone copy --checksum --exclude '/*.tar'`. Pre-flights runtime disk space (+10% margin) and
  guards mid-stream disk/inode exhaustion.
- **Safe `save`**: uploads runtime outputs via `rclone copy --checksum`, excludes `.wf/`, `rclone.conf`,
  staging dirs, and `ZTC_WF_DRIVE_DENY_GLOBS`. Under `ZTC_WF_DRIVE_WORKER_WRITE="full"` (v1.5.0 default,
  documented for shared Data Drive workflows), workers may write anywhere on the configured Data Drive
  that a coordinator may (including `ztc-datasets/`); under `ZTC_WF_DRIVE_WORKER_WRITE="results"` (hardened
  mode), workers are restricted strictly to `ztc-results/<own_job_id>/**` and coordinator `save` refuses
  `ztc-datasets/` unless `--allow-datasets`.
- **Zero-PC-disk `drive-pull`**: streams `rclone cat` on PC through RAM into a single SSH session
  (4-byte length-prefixed `-c` receiver bootstrap) with dual-end MD5 verification, server disk
  pre-flight (+10%), and `write_scope` enforcement.
"""

from __future__ import annotations

import argparse
import base64
import contextlib
import dataclasses
import hashlib
import json
import math
import os
import posixpath
import re
import shlex
import ssl
import struct
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

from .config import (
    DATA_DRIVE_REMOTE_RE,
    DEFAULT_PUSH_STALL_SECONDS,
    WorkfusionConfig,
    normalize_data_drive_remote,
    resolve_default_rclone,
)
from .fsutil import atomic_write_json, read_json
from .jobstore import JobFiles, is_terminal_value, read_status, runner_alive
from .process_utils import KillOnCloseJob, kill_process_tree

RCLONE_VERSION_RE = re.compile(r"^rclone\s+(v\d+\.\d+\.\d+)\b", re.IGNORECASE | re.MULTILINE)
STRICT_RCLONE_VER_RE = re.compile(r"^v\d+\.\d+\.\d+$")
_MD5_HEX_RE = re.compile(r"^[0-9a-f]{32}$")
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_CTRL_RE = re.compile(r"[\x00-\x1f\x7f]")

RCLONE_DOWNLOAD_BASE = "https://downloads.rclone.org"
RCLONE_GITHUB_RELEASE_BASE = "https://github.com/rclone/rclone/releases/download"
RCLONE_USER_AGENT = "ztc-workfusion/1.4.0"

_ALLOWED_PRIMARY_SUM_HOSTS = frozenset({"downloads.rclone.org"})
_ALLOWED_GITHUB_SUM_HOSTS = frozenset({
    "github.com",
    "objects.githubusercontent.com",
    "release-assets.githubusercontent.com",
    "github-releases.githubusercontent.com",
})
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})

RUNTIME_RCLONE_BIN = "/content/.wf/rclone"
RUNTIME_RCLONE_CONF = "/tmp/.wf/rclone.conf"
RUNTIME_RCLONE_CONF_ID = "/tmp/.wf/rclone.conf.id"
_FORBIDDEN_SAVE_SRC_EXACT = frozenset({"/", "/content", "/tmp", "/content/drive", "/content/.wf", "/tmp/.wf"})
_FORBIDDEN_PULL_SYSTEM_ROOTS = frozenset({
    "/", "/etc", "/usr", "/bin", "/sbin", "/lib", "/lib64",
    "/boot", "/dev", "/proc", "/sys", "/root", "/var", "/opt",
})
_FIXED_SAVE_EXCLUDES: tuple[str, ...] = (
    ".wf/**",
    "**/.wf/**",
    "rclone.conf",
    "**/rclone.conf",
    "wf_dtok_*/**",
    "wf_rc_stage_*/**",
    ".wf_rc_stage_*/**",
    ".wf_fetch_*/**",
    ".wf_extract_*/**",
    "wf_fetch_*.status.json",
    "wf_save_*.status.json",
)
_FORBIDDEN_SAVE_SEG_PREFIXES: tuple[str, ...] = (
    "wf_rc_stage_",
    ".wf_rc_stage_",
    "wf_dtok_",
    ".wf_extract_",
)
_QUOTA_ERR_RE = re.compile(
    r"downloadQuotaExceeded|userRateLimitExceeded|rateLimitExceeded|quota|403 Forbidden.*limit",
    re.IGNORECASE,
)
_INVALID_GRANT_RE = re.compile(
    r"invalid_grant|token has been expired|token expired|couldn't fetch token|oauth2:",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------- sanitized PC rclone helpers

def _resolve_rclone_argv(config: WorkfusionConfig, policy: Optional[Any] = None) -> list[str]:
    from .colab import ColabPolicyError

    if policy is not None and getattr(policy, "rclone_command_prefix", None):
        return list(policy.rclone_command_prefix)
    if config.rclone_command_prefix:
        return list(config.rclone_command_prefix)
    cli = (
        getattr(policy, "rclone_cli", None)
        if (policy is not None and getattr(policy, "rclone_cli", None))
        else config.rclone_cli
    )
    if not cli:
        cli = resolve_default_rclone()
    if not cli:
        raise ColabPolicyError(
            "rclone CLI not found (or disabled via ZTC_WF_RCLONE=off). Install rclone or set ZTC_WF_RCLONE."
        )
    resolved = resolve_default_rclone(cli) if not Path(cli).is_absolute() else cli
    if not resolved:
        raise ColabPolicyError(f"rclone CLI could not be resolved safely: {cli!r}.")
    p = Path(resolved)
    if p.suffix.lower() == ".py":
        return [config.python_exe, str(p)]
    return [str(p)]


def _resolve_rclone_config_path(config: WorkfusionConfig, policy: Optional[Any] = None) -> Optional[str]:
    if policy is not None and getattr(policy, "rclone_config", None):
        return str(policy.rclone_config)
    if config.rclone_config is not None:
        return str(config.rclone_config)
    return None


def _require_data_drive_remote(config: WorkfusionConfig, policy: Optional[Any] = None) -> str:
    from .colab import ColabPolicyError

    if policy is not None:
        raw = getattr(policy, "data_drive_remote", None)
    else:
        raw = config.data_drive_remote
    if raw is None:
        raise ColabPolicyError(
            "Dedicated Data Drive is disabled (ZTC_WF_DATA_DRIVE_REMOTE is off or absent in frozen policy)."
        )
    remote = normalize_data_drive_remote(str(raw), default=None)
    if not remote or not DATA_DRIVE_REMOTE_RE.match(remote):
        raise ColabPolicyError(f"Invalid ZTC_WF_DATA_DRIVE_REMOTE: {raw!r}.")
    return remote


_CA_OVERRIDE_ENV_KEYS: frozenset[str] = frozenset({
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "REQUESTS_CA_BUNDLE",
    "CURL_CA_BUNDLE",
})
_PROXY_ENV_KEYS: tuple[str, ...] = (
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "http_proxy",
    "https_proxy",
    "all_proxy",
)
_PROXY_ENV_KEYS_UPPER: frozenset[str] = frozenset(k.upper() for k in _PROXY_ENV_KEYS)


def _proxy_points_to_loopback(raw_val: str) -> bool:
    s = str(raw_val or "").strip()
    if not s:
        return False
    parsed = urllib.parse.urlsplit(s if "://" in s else f"http://{s}")
    host = (parsed.hostname or "").strip().lower()
    return host in _LOOPBACK_HOSTS or host.startswith("127.")


def _ambient_ca_override_keys() -> list[str]:
    return sorted(
        k for k, v in os.environ.items()
        if k.upper() in _CA_OVERRIDE_ENV_KEYS and str(v or "").strip()
    )


def _assert_rclone_safe_env(config: WorkfusionConfig, policy: Optional[Any] = None) -> None:
    """Fail closed if real PC-side rclone would execute inside a worker shell or under agy's MITM proxy.

    A plain loopback CONNECT proxy (e.g. a user's normal local system proxy without CA overrides) is
    allowed: a MITM proxy can only decrypt rclone TLS if rclone trusts its CA, and `_build_rclone_env`
    already strips all CA override variables. Refusing loopback proxy + ambient CA override catches
    `agy`'s MITM signature while letting normal local proxies pass through.
    """
    from .colab import ColabPolicyError

    has_test_prefix = bool(
        (policy is not None and getattr(policy, "rclone_command_prefix", None))
        or config.rclone_command_prefix
    )
    if has_test_prefix:
        return
    if _in_worker_shell_heuristic():
        raise ColabPolicyError(
            "Refused to run PC-side rclone directly inside an active worker shell (use the v1.4+ runner relay)."
        )
    ca_keys = _ambient_ca_override_keys()
    if not ca_keys:
        return
    for k, v in os.environ.items():
        if k.upper() in _PROXY_ENV_KEYS_UPPER and _proxy_points_to_loopback(v):
            raise ColabPolicyError(
                f"Refused to run credential-bearing rclone while {k} points to a loopback proxy "
                f"together with CA override {ca_keys[0]} "
                "(run outside agy's MITM proxy or route through a v1.4+ runner relay)."
            )


def _build_rclone_env(config: WorkfusionConfig, policy: Optional[Any] = None) -> dict[str, str]:
    """Sanitized allowlist env for PC-side rclone. Drops ambient `RCLONE_*` and CA bundle overrides."""
    from .colab_relay import build_clean_runner_subprocess_env

    env = build_clean_runner_subprocess_env()
    for k in list(env.keys()):
        ku = k.upper()
        if ku.startswith("RCLONE_") or ku in _CA_OVERRIDE_ENV_KEYS:
            env.pop(k, None)
    rc_cfg = _resolve_rclone_config_path(config, policy)
    if rc_cfg:
        env["RCLONE_CONFIG"] = rc_cfg
    return env


def _run_rclone(
    args: list[str],
    *,
    config: WorkfusionConfig,
    policy: Optional[Any] = None,
    timeout: float = 60.0,
    extra_secrets: Iterable[str] = (),
    tick_cb: Optional[Callable[[], bool]] = None,
) -> tuple[int, str, str]:
    from .colab import ColabError, _run_subprocess, redact_secrets, sanitize_diagnostic

    _assert_rclone_safe_env(config, policy)
    argv = _resolve_rclone_argv(config, policy) + ["--ask-password=false"] + list(args)
    env = _build_rclone_env(config, policy)
    try:
        rc, out_b, err_b, timed_out, aborted = _run_subprocess(
            argv, timeout=timeout, env=env, tick_cb=tick_cb
        )
    except OSError as exc:
        raise ColabError(
            f"Failed to launch rclone: {sanitize_diagnostic(exc, extra_secrets=extra_secrets)}"
        ) from None
    if aborted:
        raise ColabError("rclone command aborted.")
    if timed_out:
        raise ColabError(f"rclone command timed out after {timeout:.0f}s.")
    stdout = out_b.decode("utf-8", "replace")
    stderr = redact_secrets(err_b.decode("utf-8", "replace"), extra_secrets=extra_secrets)
    return (1 if rc is None else int(rc)), stdout, stderr


def _format_rclone_err(prefix: str, rc: int, stderr: str, remote: str, extra_secrets: Iterable[str] = ()) -> str:
    from .colab import sanitize_diagnostic

    clean = sanitize_diagnostic(stderr, limit=240, extra_secrets=extra_secrets)
    if _INVALID_GRANT_RE.search(stderr):
        return f"{prefix}: OAuth token expired/invalid for '{remote}:' — run `rclone config reconnect {remote}:` ({clean})"
    if _QUOTA_ERR_RE.search(stderr):
        return f"{prefix}: Google Drive quota/rate limit reached ({clean})"
    return f"{prefix} (rc={rc}): {clean or 'rclone error'}"


# ---------------------------------------------------------------------------- version, config dump, health check

def get_rclone_version(
    config: WorkfusionConfig,
    policy: Optional[Any] = None,
    *,
    timeout: float = 15.0,
) -> str:
    """Return strict `vX.Y.Z` version of the configured PC rclone binary."""
    from .colab import ColabError, sanitize_diagnostic

    rc, out, err = _run_rclone(["version"], config=config, policy=policy, timeout=timeout)
    if rc != 0:
        raise ColabError(f"rclone version failed (rc={rc}): {sanitize_diagnostic(err or out, limit=180)}")
    m = RCLONE_VERSION_RE.search(out)
    if not m or not STRICT_RCLONE_VER_RE.match(m.group(1)):
        raise ColabError(
            f"Could not parse strict rclone version (expected vX.Y.Z) from: {sanitize_diagnostic(out, limit=120)}"
        )
    return m.group(1)


def extract_minimal_rclone_conf(
    config: WorkfusionConfig,
    policy: Optional[Any] = None,
    *,
    timeout: float = 20.0,
) -> tuple[str, str, str, tuple[str, ...]]:
    """Extract ONLY the configured data-Drive remote section via `rclone config dump` (JSON).

    Returns `(remote_name, minimal_ini_text, canonical_conf_id, extra_secrets_for_redaction)`.
    Canonical `conf_id` hashes all section keys EXCEPT `token` plus `refresh_token` parsed from
    the token JSON, so independent `access_token` refreshes on PC vs VM do not cause churn.
    """
    from .colab import ColabError, ColabPolicyError, sanitize_diagnostic

    remote = _require_data_drive_remote(config, policy)
    rc, out, err = _run_rclone(["config", "dump"], config=config, policy=policy, timeout=timeout)
    if rc != 0:
        raise ColabError(_format_rclone_err("rclone config dump failed", rc, err, remote))
    try:
        dump = json.loads(out)
    except ValueError:
        raise ColabError("rclone config dump did not return valid JSON.") from None
    if not isinstance(dump, dict) or remote not in dump or not isinstance(dump[remote], dict):
        raise ColabPolicyError(
            f"rclone remote '{remote}' is not configured in rclone config "
            f"(available remotes: {', '.join(sorted(str(k) for k in dump.keys())) if isinstance(dump, dict) else 'none'}). "
            f"Run `rclone config` to configure '{remote}'."
        )

    sec_raw = dump[remote]
    if not sec_raw:
        raise ColabPolicyError(f"rclone remote '{remote}' section is empty.")

    lines = [f"[{remote}]"]
    extra_secrets: list[str] = []
    canonical_items: dict[str, str] = {"__remote__": remote}
    for k in sorted(sec_raw.keys()):
        ks = str(k)
        vs = str(sec_raw[k])
        if _CTRL_RE.search(ks) or _CTRL_RE.search(vs) or "=" in ks or "[" in ks or "]" in ks:
            raise ColabPolicyError(f"Refused malformed key/value in rclone remote '{remote}' (control characters).")
        lines.append(f"{ks} = {vs}")
        klow = ks.lower()
        if klow in ("client_secret", "token", "service_account_credentials", "password", "password2", "pass"):
            if len(vs) >= 6:
                extra_secrets.append(vs)
        if klow == "token":
            try:
                tok_obj = json.loads(vs)
                if isinstance(tok_obj, dict):
                    for tk in ("access_token", "refresh_token", "id_token"):
                        tv = tok_obj.get(tk)
                        if isinstance(tv, str) and len(tv) >= 6:
                            extra_secrets.append(tv)
                    rt = tok_obj.get("refresh_token")
                    if isinstance(rt, str) and rt:
                        canonical_items["__refresh_token__"] = rt
            except ValueError:
                canonical_items["__token_hash__"] = hashlib.sha256(vs.encode("utf-8")).hexdigest()
        else:
            canonical_items[ks] = vs

    conf_text = "\n".join(lines) + "\n"
    conf_id = hashlib.sha256(
        json.dumps(canonical_items, sort_keys=True, ensure_ascii=True).encode("utf-8")
    ).hexdigest()
    return remote, conf_text, conf_id, tuple(dict.fromkeys(extra_secrets))


def _in_worker_shell_heuristic() -> bool:
    """True when invoked inside an active worker job shell (`ZTC_WF_JOB_DIR` points to a live runner)."""
    env_jd = os.environ.get("ZTC_WF_JOB_DIR", "").strip()
    if not env_jd:
        return False
    try:
        jd = Path(env_jd).expanduser().resolve()
        if not jd.is_dir():
            return False
        files = JobFiles(jd)
        st = read_status(files)
        return bool(st and not is_terminal_value(st.get("status")) and runner_alive(files))
    except OSError:
        return False


def check_data_drive_health(
    config: WorkfusionConfig,
    *,
    timeout: float = 15.0,
    is_worker: Optional[bool] = None,
) -> dict[str, Any]:
    """Bounded read-only health check for the dedicated Data Drive remote (`wf_health_check`).

    Never leaks secrets. Skips credential-bearing rclone probes if called inside a worker shell.
    """
    from .colab import ColabError, ColabPolicyError, sanitize_diagnostic

    worker_flag = _in_worker_shell_heuristic() if is_worker is None else bool(is_worker)
    if worker_flag:
        return {
            "configured": config.data_drive_remote is not None,
            "remote": config.data_drive_remote,
            "ok": None,
            "skipped": "worker",
            "note": "Skipped rclone probe inside worker shell (credential safety).",
        }
    if config.data_drive_remote is None:
        return {
            "configured": False,
            "remote": None,
            "ok": False,
            "note": "Disabled (ZTC_WF_DATA_DRIVE_REMOTE=off).",
        }
    remote = config.data_drive_remote
    if config.rclone_argv() is None:
        return {
            "configured": True,
            "remote": remote,
            "rclone_available": False,
            "ok": False,
            "error": "rclone CLI not found (install rclone or set ZTC_WF_RCLONE).",
        }

    out: dict[str, Any] = {
        "configured": True,
        "remote": remote,
        "rclone_available": True,
        "rclone_version": None,
        "ok": False,
    }
    try:
        ver = get_rclone_version(config, timeout=min(10.0, timeout))
        out["rclone_version"] = ver
    except (ColabError, ColabPolicyError) as exc:
        out["error"] = sanitize_diagnostic(exc, limit=200)
        return out

    # Probe `rclone about <remote>: --json` (tolerate null quota fields on Shared Drives / team_drive)
    # and `rclone lsd <remote>:` to verify live readability.
    t0 = time.monotonic()
    quota_info: dict[str, Any] = {}
    about_err: Optional[str] = None
    try:
        rc_a, out_a, err_a = _run_rclone(
            ["about", f"{remote}:", "--json"], config=config, timeout=max(5.0, timeout * 0.5)
        )
        if rc_a == 0 and out_a.strip():
            with contextlib.suppress(ValueError):
                parsed = json.loads(out_a)
                if isinstance(parsed, dict):
                    for k in ("total", "used", "free", "trashed"):
                        val = parsed.get(k)
                        if isinstance(val, (int, float)) and not isinstance(val, bool):
                            quota_info[f"{k}_gb"] = round(float(val) / 1e9, 2)
        elif rc_a != 0:
            about_err = _format_rclone_err("rclone about failed", rc_a, err_a, remote)
    except (ColabError, ColabPolicyError) as exc:
        about_err = sanitize_diagnostic(exc, limit=200)

    if quota_info:
        out["quota"] = quota_info

    try:
        rem = max(5.0, timeout - (time.monotonic() - t0))
        rc_l, out_l, err_l = _run_rclone(["lsd", f"{remote}:"], config=config, timeout=rem)
        if rc_l != 0:
            out["error"] = _format_rclone_err("rclone lsd failed", rc_l, err_l, remote)
            return out
        dirs = []
        for ln in out_l.splitlines():
            parts = ln.strip().split(None, 4)
            if len(parts) == 5:
                dirs.append(parts[4].strip())
        out["top_dirs"] = dirs[:20]
        out["ok"] = True
        if about_err:
            out["about_note"] = about_err
        return out
    except (ColabError, ColabPolicyError) as exc:
        out["error"] = sanitize_diagnostic(exc, limit=200)
        return out


# ---------------------------------------------------------------------------- dual-origin pinned rclone SHA-256

class _AllowlistedHttpsRedirectHandler(urllib.request.HTTPRedirectHandler):
    def __init__(self, allowed_hosts: frozenset[str], *, allow_loopback: bool = False) -> None:
        self._allowed = allowed_hosts
        self._allow_lb = allow_loopback

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        from .colab import ColabError

        pu = urllib.parse.urlsplit(str(newurl or ""))
        host = (pu.hostname or "").lower()
        if self._allow_lb and host in _LOOPBACK_HOSTS and pu.scheme in ("http", "https"):
            return super().redirect_request(req, fp, code, msg, headers, newurl)
        if pu.scheme != "https" or host not in self._allowed:
            raise ColabError(f"Blocked untrusted redirect while fetching rclone SHA256SUMS: {host!r}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _fetch_sha256sums_text(
    url: str,
    *,
    allowed_hosts: frozenset[str],
    allow_loopback: bool = False,
    allow_redirects: bool = False,
    timeout: float = 20.0,
) -> str:
    from .colab import ColabError, sanitize_diagnostic

    pu = urllib.parse.urlsplit(url)
    host = (pu.hostname or "").lower()
    is_lb = allow_loopback and host in _LOOPBACK_HOSTS and pu.scheme in ("http", "https")
    if not is_lb and not (pu.scheme == "https" and host in allowed_hosts):
        raise ColabError(f"Refused untrusted rclone SHA256SUMS host: {host!r}")

    handlers: list[Any] = []
    if is_lb:
        handlers.append(urllib.request.ProxyHandler({}))
    if allow_redirects:
        handlers.append(_AllowlistedHttpsRedirectHandler(allowed_hosts, allow_loopback=allow_loopback))
    else:
        from .colab import _NoRedirectHandler
        handlers.append(_NoRedirectHandler())
    handlers.append(urllib.request.HTTPSHandler(context=ssl.create_default_context()))
    opener = urllib.request.build_opener(*handlers)
    req = urllib.request.Request(url, method="GET", headers={"User-Agent": RCLONE_USER_AGENT})
    try:
        with opener.open(req, timeout=timeout) as resp:
            return resp.read(2 * 1024 * 1024).decode("utf-8", "replace")
    except (urllib.error.URLError, OSError) as exc:
        raise ColabError(f"Failed to fetch {url}: {sanitize_diagnostic(exc, limit=180)}") from None


def _parse_sha256_for_asset(text: str, asset_name: str) -> Optional[str]:
    for ln in (text or "").splitlines():
        s = ln.strip()
        if not s:
            continue
        parts = s.split()
        if len(parts) >= 2 and parts[1].lstrip("*") == asset_name and _SHA256_HEX_RE.match(parts[0].lower()):
            return parts[0].lower()
    return None


def resolve_pinned_rclone_sha256(
    config: WorkfusionConfig,
    version: str,
    *,
    primary_url: Optional[str] = None,
    secondary_url: Optional[str] = None,
    allow_loopback: bool = False,
    timeout: float = 20.0,
) -> str:
    """Fetch and cross-check official linux-amd64 rclone zip SHA-256 from BOTH downloads.rclone.org and GitHub."""
    from .colab import ColabError, ColabPolicyError

    if not STRICT_RCLONE_VER_RE.match(str(version or "")):
        raise ColabPolicyError(f"Invalid rclone version for SHA-256 pinning: {version!r}")

    asset = f"rclone-{version}-linux-amd64.zip"
    cache_path = config.colab_rclone_sha256_cache_file
    if primary_url is None and secondary_url is None:
        cached = read_json(cache_path, default=None)
        if isinstance(cached, dict):
            ent = cached.get(version)
            if isinstance(ent, str) and _SHA256_HEX_RE.match(ent.lower()):
                return ent.lower()

    u1 = primary_url or f"{RCLONE_DOWNLOAD_BASE}/{version}/SHA256SUMS"
    u2 = secondary_url or f"{RCLONE_GITHUB_RELEASE_BASE}/{version}/SHA256SUMS"

    txt1 = _fetch_sha256sums_text(
        u1, allowed_hosts=_ALLOWED_PRIMARY_SUM_HOSTS, allow_loopback=allow_loopback, allow_redirects=False, timeout=timeout
    )
    txt2 = _fetch_sha256sums_text(
        u2, allowed_hosts=_ALLOWED_GITHUB_SUM_HOSTS, allow_loopback=allow_loopback, allow_redirects=True, timeout=timeout
    )
    sha1 = _parse_sha256_for_asset(txt1, asset)
    sha2 = _parse_sha256_for_asset(txt2, asset)
    if not sha1:
        raise ColabError(f"Asset '{asset}' not found in primary SHA256SUMS ({u1}).")
    if not sha2:
        raise ColabError(f"Asset '{asset}' not found in secondary SHA256SUMS ({u2}).")
    if sha1 != sha2:
        raise ColabError(
            f"SHA-256 mismatch for '{asset}' between downloads.rclone.org ({sha1[:16]}...) "
            f"and GitHub releases ({sha2[:16]}...); refusing unverified binary."
        )

    if primary_url is None and secondary_url is None:
        with contextlib.suppress(OSError):
            existing = read_json(cache_path, default=None)
            data = dict(existing) if isinstance(existing, dict) else {}
            data[version] = sha1
            atomic_write_json(cache_path, data)
    return sha1


# ---------------------------------------------------------------------------- runtime bootstrap (conf + pinned binary)

def _run_runtime_short_exec(
    cfg: WorkfusionConfig,
    ctx: Any,
    client: Any,
    session: str,
    code_str: str,
    label: str,
    *,
    timeout: float = 60.0,
    extra_secrets: Iterable[str] = (),
    abort_cb: Optional[Callable[[], bool]] = None,
) -> str:
    from .colab import ColabError, sanitize_diagnostic
    from .colab_relay import runtime_op_serialize_lock

    if not getattr(ctx, "is_worker", False):
        with runtime_op_serialize_lock(cfg.state_dir, session, timeout=60.0, abort_cb=abort_cb) as got:
            if not got:
                raise ColabError(f"Runtime '{session}' busy or stopping before {label}.")
            ex = client.exec_code(session, code=code_str, timeout=max(30.0, timeout - 15.0), wall_timeout=timeout)
    else:
        ex = client.exec_code(session, code=code_str, timeout=max(30.0, timeout - 15.0), wall_timeout=timeout)
    if ex.returncode != 0:
        err_s = sanitize_diagnostic(ex.stderr or ex.stdout, limit=220, extra_secrets=extra_secrets)
        raise ColabError(f"Colab {label} failed (rc={ex.returncode}): {err_s}")
    return ex.stdout


def ensure_runtime_rclone_and_conf(
    cfg: WorkfusionConfig,
    ctx: Any,
    policy: Any,
    client: Any,
    http: Any,
    session: str,
    *,
    timeout: float = 180.0,
    abort_cb: Optional[Callable[[], bool]] = None,
    sha256_urls: Optional[tuple[str, str]] = None,
    download_url_override: Optional[str] = None,
) -> dict[str, Any]:
    """Idempotently ensure pinned `/content/.wf/rclone` and `/tmp/.wf/rclone.conf` (`0600`) exist in the runtime.

    NEVER passes rclone credentials in exec code, argv, history, logs, or return dicts.
    """
    from .colab import ColabError, _parse_kv_lines, sanitize_diagnostic

    version = get_rclone_version(cfg, policy, timeout=20.0)
    remote, conf_text, conf_id, extra_secrets = extract_minimal_rclone_conf(cfg, policy, timeout=20.0)

    # 1. Single read-only idempotency check on VM (passes ONLY `version` and `conf_id`, zero secrets).
    check_code = (
        "import os, stat, subprocess, time\n"
        f"want_ver = {version!r}\n"
        f"want_cid = {conf_id!r}\n"
        f"rbin = {RUNTIME_RCLONE_BIN!r}\n"
        f"rconf = {RUNTIME_RCLONE_CONF!r}\n"
        f"rcid = {RUNTIME_RCLONE_CONF_ID!r}\n"
        "need_bin = 1\n"
        "if os.path.isfile(rbin) and os.access(rbin, os.X_OK):\n"
        "    try:\n"
        "        r = subprocess.run([rbin, 'version'], capture_output=True, text=True, timeout=10, check=False)\n"
        "        if r.returncode == 0 and f'rclone {want_ver}' in (r.stdout.splitlines()[0] if r.stdout else ''):\n"
        "            need_bin = 0\n"
        "    except Exception:\n"
        "        pass\n"
        "need_conf = 1\n"
        "try:\n"
        "    if os.path.isfile(rconf) and not os.path.islink(rconf) and os.path.isfile(rcid):\n"
        "        mode = stat.S_IMODE(os.stat(rconf).st_mode)\n"
        "        cid_on_vm = open(rcid, 'r', encoding='ascii').read().strip()\n"
        "        if cid_on_vm == want_cid and (os.name != 'posix' or (mode & 0o077) == 0):\n"
        "            need_conf = 0\n"
        "except OSError:\n"
        "    pass\n"
        "# Sweep stale staging dirs > 1h old (skip live .wf_extract_<pid>_... owners)\n"
        "now_t = time.time()\n"
        "for parent_d in ('/content', '/tmp'):\n"
        "    try:\n"
        "        for nm in os.listdir(parent_d):\n"
        "            if nm.startswith(('.wf_rc_stage_', 'wf_rc_stage_', '.wf_extract_')):\n"
        "                if nm.startswith('.wf_extract_'):\n"
        "                    parts = nm[len('.wf_extract_'):].split('_')\n"
        "                    if parts and parts[0].isdigit():\n"
        "                        try:\n"
        "                            os.kill(int(parts[0]), 0)\n"
        "                            continue\n"
        "                        except OSError:\n"
        "                            pass\n"
        "                fp = os.path.join(parent_d, nm)\n"
        "                try:\n"
        "                    if (now_t - os.stat(fp).st_mtime) > 3600:\n"
        "                        import shutil\n"
        "                        shutil.rmtree(fp, ignore_errors=True)\n"
        "                except OSError:\n"
        "                    pass\n"
        "    except OSError:\n"
        "        pass\n"
        "print(f'WF_NEED_BIN={need_bin}')\n"
        "print(f'WF_NEED_CONF={need_conf}')\n"
    )
    chk_out = _run_runtime_short_exec(
        cfg, ctx, client, session, check_code, "rclone check",
        timeout=45.0, extra_secrets=extra_secrets, abort_cb=abort_cb,
    )
    kv = _parse_kv_lines(chk_out)
    need_bin = kv.get("WF_NEED_BIN", "1") != "0"
    need_conf = kv.get("WF_NEED_CONF", "1") != "0"

    # 2. Deliver minimal `rclone.conf` over HTTPS Contents API into non-hidden 0700/0600 staging slot -> atomic /tmp/.wf/rclone.conf.
    if need_conf:
        nonce = uuid.uuid4().hex[:12]
        stage_dir = f"/content/wf_rc_stage_{nonce}"
        stage_file = f"{stage_dir}/c"
        uploaded_stage = False
        try:
            prep_stage = (
                "import os\n"
                f"os.makedirs({stage_dir!r}, mode=0o700, exist_ok=True)\n"
                f"os.chmod({stage_dir!r}, 0o700)\n"
                f"fd = os.open({stage_file!r}, os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600)\n"
                "os.close(fd)\n"
                f"os.chmod({stage_file!r}, 0o600)\n"
                "print('WF_STAGE=OK')\n"
            )
            p_out = _run_runtime_short_exec(
                cfg, ctx, client, session, prep_stage, "rclone conf stage prep",
                timeout=30.0, extra_secrets=extra_secrets, abort_cb=abort_cb,
            )
            if "WF_STAGE=OK" not in p_out:
                raise ColabError("Colab rclone conf stage prep did not confirm WF_STAGE=OK.")

            # Mark BEFORE PUT so even a client-side PUT timeout triggers zero+DELETE cleanup in finally.
            uploaded_stage = True
            http.put_chunk(stage_file, conf_text.encode("utf-8"), timeout=30.0)

            install_conf_code = (
                "import contextlib, os, shutil\n"
                f"sdir = {stage_dir!r}\n"
                f"sfile = {stage_file!r}\n"
                f"rconf = {RUNTIME_RCLONE_CONF!r}\n"
                f"rcid = {RUNTIME_RCLONE_CONF_ID!r}\n"
                f"cid = {conf_id!r}\n"
                f"tmp_dst = '/tmp/.wf/.rclone.conf.{nonce}'\n"
                f"tmp_id = '/tmp/.wf/.rclone.id.{nonce}'\n"
                "try:\n"
                "    os.makedirs('/tmp/.wf', mode=0o700, exist_ok=True)\n"
                "    os.chmod('/tmp/.wf', 0o700)\n"
                "    raw = open(sfile, 'rb').read()\n"
                "    fd = os.open(tmp_dst, os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, 'O_BINARY', 0), 0o600)\n"
                "    try:\n"
                "        os.write(fd, raw)\n"
                "        os.fsync(fd)\n"
                "    finally:\n"
                "        os.close(fd)\n"
                "    os.chmod(tmp_dst, 0o600)\n"
                "    os.replace(tmp_dst, rconf)\n"
                "    os.chmod(rconf, 0o600)\n"
                "    fd2 = os.open(tmp_id, os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, 'O_BINARY', 0), 0o600)\n"
                "    try:\n"
                "        os.write(fd2, (cid + '\\n').encode('ascii'))\n"
                "        os.fsync(fd2)\n"
                "    finally:\n"
                "        os.close(fd2)\n"
                "    os.replace(tmp_id, rcid)\n"
                "    print('WF_CONF=OK')\n"
                "finally:\n"
                "    if os.path.isdir(sdir):\n"
                "        for dp, _, fns in os.walk(sdir):\n"
                "            for fn in fns:\n"
                "                fp = os.path.join(dp, fn)\n"
                "                if not os.path.islink(fp):\n"
                "                    with contextlib.suppress(OSError):\n"
                "                        sz = max(64, os.path.getsize(fp))\n"
                "                        with open(fp, 'r+b') as fh:\n"
                "                            fh.seek(0)\n"
                "                            fh.write(b'\\x00' * sz)\n"
                "                            fh.flush()\n"
                "                            os.fsync(fh.fileno())\n"
                "        shutil.rmtree(sdir, ignore_errors=True)\n"
            )
            c_out = _run_runtime_short_exec(
                cfg, ctx, client, session, install_conf_code, "rclone conf install",
                timeout=45.0, extra_secrets=extra_secrets, abort_cb=abort_cb,
            )
            if "WF_CONF=OK" not in c_out:
                raise ColabError("Colab rclone conf install did not confirm WF_CONF=OK.")
        finally:
            if uploaded_stage:
                with contextlib.suppress(Exception):
                    if http.get_meta(stage_file, timeout=10.0) is not None:
                        with contextlib.suppress(Exception):
                            http.put_chunk(stage_file, b"", timeout=10.0)
                        http.delete_path(stage_file, timeout=10.0)
                        http.delete_path(stage_dir, timeout=10.0)

    # 3. Install pinned rclone binary verified against PC-checked dual-origin SHA-256.
    installed_sha: Optional[str] = None
    if need_bin:
        u1 = sha256_urls[0] if sha256_urls else None
        u2 = sha256_urls[1] if sha256_urls else None
        allow_lb = bool(cfg.allow_loopback_colab_url or getattr(policy, "allow_loopback", False))
        expected_sha = resolve_pinned_rclone_sha256(
            cfg, version, primary_url=u1, secondary_url=u2, allow_loopback=allow_lb, timeout=25.0
        )
        installed_sha = expected_sha
        asset = f"rclone-{version}-linux-amd64.zip"
        member = f"rclone-{version}-linux-amd64/rclone"
        urls = (
            [download_url_override]
            if download_url_override
            else [
                f"{RCLONE_DOWNLOAD_BASE}/{version}/{asset}",
                f"{RCLONE_GITHUB_RELEASE_BASE}/{version}/{asset}",
            ]
        )
        install_bin_code = (
            "import contextlib, hashlib, os, shutil, subprocess, urllib.request, zipfile\n"
            f"urls = {urls!r}\n"
            f"want_sha = {expected_sha!r}\n"
            f"want_ver = {version!r}\n"
            f"member_name = {member!r}\n"
            f"ua = {RCLONE_USER_AGENT!r}\n"
            f"dst_bin = {RUNTIME_RCLONE_BIN!r}\n"
            "os.makedirs('/content/.wf', mode=0o755, exist_ok=True)\n"
            "os.makedirs('/tmp/.wf', mode=0o700, exist_ok=True)\n"
            f"zip_path = '/tmp/.wf/rclone_{uuid.uuid4().hex[:8]}.zip'\n"
            f"tmp_bin = '/content/.wf/.rclone.{uuid.uuid4().hex[:8]}'\n"
            "last_err = ''\n"
            "got_sha = ''\n"
            "try:\n"
            "    for u in urls:\n"
            "        try:\n"
            "            import urllib.parse as _up\n"
            "            _pu = _up.urlsplit(u)\n"
            "            _op = urllib.request.build_opener(urllib.request.ProxyHandler({})) if (_pu.hostname or '').lower() in ('127.0.0.1', 'localhost', '::1') else urllib.request.build_opener()\n"
            "            h = hashlib.sha256()\n"
            "            req = urllib.request.Request(u, headers={'User-Agent': ua})\n"
            "            with _op.open(req, timeout=90.0) as resp, open(zip_path, 'wb') as out_f:\n"
            "                while True:\n"
            "                    b = resp.read(262144)\n"
            "                    if not b:\n"
            "                        break\n"
            "                    h.update(b)\n"
            "                    out_f.write(b)\n"
            "            got_sha = h.hexdigest().lower()\n"
            "            break\n"
            "        except Exception as exc:\n"
            "            last_err = f'{type(exc).__name__}: {exc}'\n"
            "            got_sha = ''\n"
            "    if not got_sha:\n"
            "        raise RuntimeError(f'rclone_download_failed:{last_err}')\n"
            "    if got_sha != want_sha:\n"
            "        raise RuntimeError(f'rclone_sha256_mismatch:got={got_sha[:16]},want={want_sha[:16]}')\n"
            "    with zipfile.ZipFile(zip_path, 'r') as zf:\n"
            "        if member_name not in zf.namelist():\n"
            "            raise RuntimeError('rclone_zip_missing_binary')\n"
            "        with zf.open(member_name, 'r') as src_f, open(tmp_bin, 'wb') as dst_f:\n"
            "            shutil.copyfileobj(src_f, dst_f, length=262144)\n"
            "    os.chmod(tmp_bin, 0o755)\n"
            "    os.replace(tmp_bin, dst_bin)\n"
            "    r = subprocess.run([dst_bin, 'version'], capture_output=True, text=True, timeout=15, check=False)\n"
            "    first_ln = r.stdout.splitlines()[0] if r.stdout else ''\n"
            "    if r.returncode != 0 or f'rclone {want_ver}' not in first_ln:\n"
            "        raise RuntimeError(f'rclone_version_check_failed:{first_ln[:80]}')\n"
            "    print('WF_RCLONE_BIN=OK')\n"
            "finally:\n"
            "    for p in (zip_path, tmp_bin):\n"
            "        with contextlib.suppress(OSError):\n"
            "            if os.path.exists(p):\n"
            "                os.unlink(p)\n"
        )
        b_out = _run_runtime_short_exec(
            cfg, ctx, client, session, install_bin_code, "rclone install",
            timeout=max(90.0, min(timeout, 240.0)), extra_secrets=extra_secrets, abort_cb=abort_cb,
        )
        if "WF_RCLONE_BIN=OK" not in b_out:
            raise ColabError(f"Colab rclone binary install failed: {sanitize_diagnostic(b_out, limit=180)}")

    return {
        "remote": remote,
        "version": version,
        "installed_bin": need_bin,
        "installed_conf": need_conf,
        "sha256": installed_sha,
        "extra_secrets": extra_secrets,
    }


# ---------------------------------------------------------------------------- path normalization, --map, lsjson

def normalize_drive_path(
    raw: Any,
    *,
    remote: Optional[str] = None,
    allow_root: bool = False,
    reject_trailing_slash: bool = False,
    reject_stray_colon: bool = False,
    label: str = "--drive",
) -> str:
    """Validate and normalize a path under the dedicated Data Drive remote."""
    from .colab import ColabPolicyError

    if not isinstance(raw, str):
        raise ColabPolicyError(f"{label} must be a non-empty string.")
    s = raw.strip()
    if not s or _CTRL_RE.search(s):
        raise ColabPolicyError(f"Invalid {label}: {raw!r}.")
    if "\\" in s:
        raise ColabPolicyError(f"{label} must use forward slashes ('/'), got {raw!r}.")
    if ":" in s:
        pref, rest = s.split(":", 1)
        if "/" not in pref:
            if remote and pref == remote:
                s = rest
            else:
                raise ColabPolicyError(
                    f"{label} '{raw}' specifies remote '{pref}:' which does not match configured "
                    f"ZTC_WF_DATA_DRIVE_REMOTE={remote!r} (pass path under the remote without '<other>:')."
                )
    if reject_stray_colon and ":" in s:
        raise ColabPolicyError(f"Unsafe {label}: unexpected ':' in path {raw!r}.")
    if reject_trailing_slash and s.endswith("/"):
        raise ColabPolicyError(f"Invalid {label}: object path must not end with '/': {raw!r}.")
    s = re.sub(r"/+", "/", s).strip("/")
    if not s:
        if allow_root:
            return ""
        raise ColabPolicyError(f"{label} must not be empty or root ('/').")
    if s.startswith("-"):
        raise ColabPolicyError(f"Unsafe {label}: must not start with '-': {raw!r}.")
    segs = s.split("/")
    if any(seg in ("", ".", "..") for seg in segs):
        raise ColabPolicyError(f"Unsafe {label}: must not contain '.' or '..': {raw!r}.")
    return "/".join(segs)


def _redact_host_user(host: str) -> str:
    """Strip any `user@` prefix from an SSH host string before emitting errors or audit logs."""
    s = str(host or "").strip()
    if "@" in s:
        return s.rsplit("@", 1)[-1]
    return s


def _validate_fetch_dst(path: str, *, label: str = "dst") -> str:
    from .colab import _ALLOWED_COLAB_DST_ROOTS, ColabPolicyError, validate_colab_path

    clean = validate_colab_path(path, allowed_roots=_ALLOWED_COLAB_DST_ROOTS, label=label)
    for bad in ("/content/.wf", "/tmp/.wf", "/content/drive"):
        if clean == bad or clean.startswith(bad + "/"):
            raise ColabPolicyError(f"Refused {label} '{clean}': cannot target '{bad}'.")
    return clean


def parse_tar_map(map_items: Optional[Iterable[str]]) -> dict[str, str]:
    """Parse `--map <tarname>=<dir>` entries (splits on first `.tar=` when present, else `=`)."""
    from .colab import ColabPolicyError

    mapping: dict[str, str] = {}
    for item in map_items or ():
        if not isinstance(item, str) or "=" not in item:
            raise ColabPolicyError(f"Invalid --map entry {item!r}: expected '<tarname>=<dir>'.")
        idx = item.find(".tar=")
        if idx != -1:
            key = item[: idx + 4].strip()
            val = item[idx + 5 :].strip()
        else:
            key, val = (p.strip() for p in item.split("=", 1))
        if not key or "/" in key or "\\" in key or ".." in key or not key.endswith(".tar"):
            raise ColabPolicyError(
                f"Invalid --map tar filename {key!r}: must be a bare '*.tar' filename without slashes."
            )
        if key in mapping:
            raise ColabPolicyError(f"Duplicate --map key '{key}'.")
        clean_dir = _validate_fetch_dst(val, label=f"--map target for '{key}'")
        mapping[key] = clean_dir
    return mapping


def _is_google_doc_mime(mime: Any) -> bool:
    s = str(mime or "").strip().lower()
    return s.startswith("application/vnd.google-apps.") and s != "application/vnd.google-apps.folder"


def inspect_drive_target(
    config: WorkfusionConfig,
    policy: Optional[Any],
    remote: str,
    rel_path: str,
    *,
    timeout: float = 45.0,
    extra_secrets: Iterable[str] = (),
) -> dict[str, Any]:
    """Inspect a file or folder on `<remote>:<rel_path>` via PC `rclone lsjson` (detects duplicates & Google Docs)."""
    from .colab import ColabError, ColabPolicyError

    target = f"{remote}:{rel_path}"
    rc, out, err = _run_rclone(
        ["lsjson", "--stat", "--hash", target],
        config=config, policy=policy, timeout=timeout, extra_secrets=extra_secrets,
    )
    if rc in (3, 4) or (rc == 0 and out.strip() in ("", "null")):
        raise ColabError(f"Data Drive path not found: '{target}'.")
    if rc != 0:
        raise ColabError(_format_rclone_err(f"rclone lsjson --stat failed on '{target}'", rc, err, remote, extra_secrets))
    try:
        stat_obj = json.loads(out)
    except ValueError:
        raise ColabError(f"rclone lsjson --stat returned malformed JSON for '{target}'.") from None
    if not isinstance(stat_obj, dict):
        raise ColabError(f"Unexpected lsjson --stat payload for '{target}'.")

    is_dir = bool(stat_obj.get("IsDir"))
    if not is_dir:
        if _is_google_doc_mime(stat_obj.get("MimeType")):
            raise ColabPolicyError(
                f"Refused native Google Docs/Workspace item '{target}' (MimeType={stat_obj.get('MimeType')!r}); export to a regular file first."
            )
        name = str(stat_obj.get("Name") or posixpath.basename(rel_path))
        size = int(stat_obj.get("Size") or 0)
        hashes = stat_obj.get("Hashes") if isinstance(stat_obj.get("Hashes"), dict) else {}
        md5 = str(hashes.get("md5") or hashes.get("MD5") or "").strip().lower() or None
        if md5 is not None and not _MD5_HEX_RE.match(md5):
            md5 = None
        is_tar = name.lower().endswith(".tar")
        if is_tar and not md5:
            raise ColabError(
                f"Drive tar file '{target}' has no server MD5 hash (refusing unverified streaming extract)."
            )
        return {
            "kind": "tar" if is_tar else "file",
            "rel_path": rel_path,
            "name": name,
            "size": size,
            "md5": md5,
        }

    # Folder mode (non-recursive listing of top-level entries).
    rc_l, out_l, err_l = _run_rclone(
        ["lsjson", "--hash", target],
        config=config, policy=policy, timeout=timeout, extra_secrets=extra_secrets,
    )
    if rc_l != 0:
        raise ColabError(_format_rclone_err(f"rclone lsjson failed on '{target}'", rc_l, err_l, remote, extra_secrets))
    try:
        items = json.loads(out_l)
    except ValueError:
        raise ColabError(f"rclone lsjson returned malformed JSON for folder '{target}'.") from None
    if not isinstance(items, list):
        raise ColabError(f"Unexpected lsjson folder listing for '{target}'.")

    seen_names: set[str] = set()
    dupes: list[str] = []
    tars: list[dict[str, Any]] = []
    non_tar_files: list[dict[str, Any]] = []
    subdirs: list[str] = []

    for it in items:
        if not isinstance(it, dict):
            continue
        nm = str(it.get("Name") or "")
        if not nm:
            continue
        if nm in seen_names:
            if nm not in dupes:
                dupes.append(nm)
            continue
        seen_names.add(nm)
        if bool(it.get("IsDir")):
            subdirs.append(nm)
            continue
        if _is_google_doc_mime(it.get("MimeType")):
            raise ColabPolicyError(
                f"Folder '{target}' contains native Google Docs/Workspace item '{nm}' "
                f"(MimeType={it.get('MimeType')!r}); remove or export it before fetching."
            )
        sz = max(0, int(it.get("Size") or 0))
        hashes = it.get("Hashes") if isinstance(it.get("Hashes"), dict) else {}
        md5 = str(hashes.get("md5") or hashes.get("MD5") or "").strip().lower() or None
        if md5 is not None and not _MD5_HEX_RE.match(md5):
            md5 = None
        child_rel = f"{rel_path}/{nm}" if rel_path else nm
        if nm.lower().endswith(".tar"):
            if not md5:
                raise ColabError(
                    f"Drive tar file '{remote}:{child_rel}' has no server MD5 hash (refusing unverified extract)."
                )
            tars.append({"name": nm, "rel_path": child_rel, "size": sz, "md5": md5})
        else:
            non_tar_files.append({"name": nm, "rel_path": child_rel, "size": sz, "md5": md5})

    if dupes:
        raise ColabError(
            f"Duplicate filenames detected in Google Drive folder '{target}': {', '.join(dupes[:10])}. "
            f"Run `rclone dedupe {target}` first to avoid ambiguous fetches."
        )

    tars.sort(key=lambda x: x["name"])
    non_tar_files.sort(key=lambda x: x["name"])
    subdirs.sort()

    non_tar_bytes = sum(x["size"] for x in non_tar_files)
    if subdirs:
        rc_sz, out_sz, err_sz = _run_rclone(
            ["size", "--json", "--exclude", "/*.tar", target],
            config=config, policy=policy, timeout=timeout, extra_secrets=extra_secrets,
        )
        if rc_sz == 0 and out_sz.strip():
            with contextlib.suppress(ValueError):
                sz_obj = json.loads(out_sz)
                if isinstance(sz_obj, dict) and isinstance(sz_obj.get("bytes"), (int, float)):
                    non_tar_bytes = max(non_tar_bytes, int(sz_obj["bytes"]))

    return {
        "kind": "folder",
        "rel_path": rel_path,
        "tars": tars,
        "non_tar_files": non_tar_files,
        "subdirs": subdirs,
        "non_tar_bytes": non_tar_bytes,
    }


def _check_nested_tar_targets(plan: list[dict[str, Any]]) -> None:
    """Refuse mapping one tar to a strict subdirectory of another tar's target directory."""
    from .colab import ColabPolicyError

    for i, a in enumerate(plan):
        da = a["target_dir"].rstrip("/")
        for j, b in enumerate(plan):
            if i == j:
                continue
            db = b["target_dir"].rstrip("/")
            if db != da and db.startswith(da + "/"):
                raise ColabPolicyError(
                    f"Nested --map / tar targets refused: '{b['name']}' -> '{db}' is nested inside "
                    f"'{a['name']}' -> '{da}'."
                )


# ---------------------------------------------------------------------------- `fetch --drive` (streaming MD5 + extract)

def _build_remote_drive_fetch_script(
    *,
    remote: str,
    rel_path: str,
    kind: str,
    dst: str,
    tar_plan: list[dict[str, Any]],
    copy_non_tars: bool,
    non_tar_bytes: int,
    single_file_name: Optional[str],
    single_file_size: int,
    single_file_md5: Optional[str],
    status_path: str,
    run_dir: str,
    overwrite: bool = False,
    rclone_bin: str = RUNTIME_RCLONE_BIN,
    rclone_conf: str = RUNTIME_RCLONE_CONF,
) -> str:
    """Build standalone `python3 -I` VM script for streaming `fetch --drive` with MD5 & disk guards."""
    from .colab import SAFE_EXTRACT_STREAM_PY

    cfg_lit = json.dumps(
        {
            "remote": remote,
            "rel_path": rel_path,
            "kind": kind,
            "dst": dst.rstrip("/") or "/content",
            "tar_plan": tar_plan,
            "copy_non_tars": bool(copy_non_tars),
            "non_tar_bytes": int(non_tar_bytes),
            "single_file_name": single_file_name,
            "single_file_size": int(single_file_size),
            "single_file_md5": single_file_md5,
            "status_path": status_path,
            "run_dir": run_dir,
            "overwrite": bool(overwrite),
            "rclone_bin": rclone_bin,
            "rclone_conf": rclone_conf,
        },
        ensure_ascii=True,
    )
    return (
        "import contextlib, hashlib, json, math, os, re, shutil, signal, subprocess, sys, threading, time\n\n"
        "if hasattr(signal, 'SIGTERM'):\n"
        "    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))\n\n"
        + SAFE_EXTRACT_STREAM_PY
        + "\n\n"
        f"CFG = json.loads({cfg_lit!r})\n\n"
        "def _load_conf_secrets():\n"
        "    secs = []\n"
        "    try:\n"
        "        for ln in open(CFG['rclone_conf'], 'r', encoding='utf-8', errors='replace'):\n"
        "            if '=' in ln:\n"
        "                k, v = ln.split('=', 1)\n"
        "                kl, vs = k.strip().lower(), v.strip()\n"
        "                if kl in ('client_secret', 'token', 'service_account_credentials', 'password', 'password2', 'pass') and len(vs) >= 6:\n"
        "                    secs.append(vs)\n"
        "                    if kl == 'token':\n"
        "                        try:\n"
        "                            to = json.loads(vs)\n"
        "                            if isinstance(to, dict):\n"
        "                                for tk in ('access_token', 'refresh_token', 'id_token'):\n"
        "                                    tv = to.get(tk)\n"
        "                                    if isinstance(tv, str) and len(tv) >= 6:\n"
        "                                        secs.append(tv)\n"
        "                        except ValueError:\n"
        "                            pass\n"
        "    except OSError:\n"
        "        pass\n"
        "    return secs\n\n"
        "def _clean_msg(msg):\n"
        "    s = str(msg or '')\n"
        "    for sec in _load_conf_secrets():\n"
        "        if sec in s:\n"
        "            s = s.replace(sec, '<REDACTED>')\n"
        "    s = re.sub(r'(?:ya29\\.[A-Za-z0-9._-]+|1//[A-Za-z0-9._-]+|GOCSPX-[A-Za-z0-9._-]+)', '<REDACTED>', s)\n"
        "    return s[:400]\n\n"
        "def _write_status(obj):\n"
        "    sp = CFG['status_path']\n"
        "    tmp = sp + '.tmp'\n"
        "    raw = json.dumps(obj, ensure_ascii=True).encode('utf-8')\n"
        "    with open(tmp, 'wb') as fh:\n"
        "        fh.write(raw)\n"
        "        fh.flush()\n"
        "        os.fsync(fh.fileno())\n"
        "    os.replace(tmp, sp)\n\n"
        "def _existing_ancestor(p):\n"
        "    cur = p\n"
        "    while cur and cur != '/' and not os.path.exists(cur):\n"
        "        nxt = os.path.dirname(cur)\n"
        "        if nxt == cur:\n"
        "            break\n"
        "        cur = nxt\n"
        "    return cur or '/'\n\n"
        "def _preflight_disk():\n"
        "    by_dev = {}\n"
        "    def _add(path_p, nbytes):\n"
        "        if nbytes <= 0:\n"
        "            return\n"
        "        anc = _existing_ancestor(path_p)\n"
        "        try:\n"
        "            dev = os.stat(anc).st_dev\n"
        "        except OSError:\n"
        "            dev = anc\n"
        "        rec = by_dev.setdefault(dev, {'path': anc, 'bytes': 0})\n"
        "        rec['bytes'] += int(nbytes)\n"
        "    for item in CFG['tar_plan']:\n"
        "        _add(item['target_dir'], int(item['size']))\n"
        "    if CFG['copy_non_tars'] and CFG['non_tar_bytes'] > 0:\n"
        "        _add(CFG['dst'], int(CFG['non_tar_bytes']))\n"
        "    if CFG['kind'] == 'file' and CFG['single_file_size'] > 0:\n"
        "        _add(CFG['dst'], int(CFG['single_file_size']))\n"
        "    for info in by_dev.values():\n"
        "        du = shutil.disk_usage(info['path'])\n"
        "        need = int(math.ceil(info['bytes'] * 1.10))\n"
        "        if du.free < need:\n"
        "            raise RuntimeError(\n"
        "                f\"insufficient_disk:{info['path']}:free={du.free},need={need} (payload={info['bytes']} + 10% margin)\"\n"
        "            )\n\n"
        "def _make_midstream_guard(target_dir):\n"
        "    anc = _existing_ancestor(target_dir)\n"
        "    du0 = shutil.disk_usage(anc)\n"
        "    # Only enforce large-disk 1 GiB / 5% reserve when filesystem > 20 GiB (avoids false positives on tiny tmpfs).\n"
        "    if du0.total <= 20 * 1024 * 1024 * 1024:\n"
        "        return None\n"
        "    min_bytes = max(1024 * 1024 * 1024, int(du0.total * 0.05))\n"
        "    def _chk(_written_b, _written_f):\n"
        "        du = shutil.disk_usage(anc)\n"
        "        if du.free < min_bytes:\n"
        "            raise RuntimeError(f'midstream_disk_low:{anc}:free={du.free},min={min_bytes}')\n"
        "        if hasattr(os, 'statvfs'):\n"
        "            try:\n"
        "                sv = os.statvfs(anc)\n"
        "                if sv.f_files > 0:\n"
        "                    min_inodes = max(1000, int(sv.f_files * 0.05))\n"
        "                    if sv.f_favail < min_inodes:\n"
        "                        raise RuntimeError(f'midstream_inodes_low:{anc}:free={sv.f_favail},min={min_inodes}')\n"
        "            except OSError:\n"
        "                pass\n"
        "    return _chk\n\n"
        "class _HashingReader:\n"
        "    def __init__(self, raw):\n"
        "        self._raw = raw\n"
        "        self.hasher = hashlib.md5()\n"
        "        self.bytes_read = 0\n"
        "    def read(self, n=-1):\n"
        "        b = self._raw.read(n if (n is not None and n >= 0) else 262144)\n"
        "        if b:\n"
        "            self.hasher.update(b)\n"
        "            self.bytes_read += len(b)\n"
        "        return b\n"
        "    def drain_rest(self):\n"
        "        while True:\n"
        "            b = self.read(262144)\n"
        "            if not b:\n"
        "                break\n\n"
        "def _drain_stderr(stream, holder):\n"
        "    buf = bytearray()\n"
        "    try:\n"
        "        while True:\n"
        "            b = stream.read(8192)\n"
        "            if not b:\n"
        "                break\n"
        "            if len(buf) < 65536:\n"
        "                buf.extend(b[: 65536 - len(buf)])\n"
        "    except Exception:\n"
        "        pass\n"
        "    holder.append(bytes(buf))\n\n"
        "def _move_staged_into_target(stage_dir, target_dir, tar_name, claimed_files):\n"
        "    os.makedirs(target_dir, exist_ok=True)\n"
        "    stage_real = os.path.realpath(stage_dir)\n"
        "    tgt_real = os.path.realpath(target_dir)\n"
        "    # Pre-check collisions against files already written by an earlier tar in THIS fetch.\n"
        "    for dp, dns, fns in os.walk(stage_real):\n"
        "        rel_d = os.path.relpath(dp, stage_real)\n"
        "        for fn in fns:\n"
        "            rel_f = fn if rel_d == '.' else os.path.join(rel_d, fn)\n"
        "            dst_f = os.path.normpath(os.path.join(tgt_real, rel_f))\n"
        "            prev_tar = claimed_files.get(dst_f)\n"
        "            if prev_tar is not None and prev_tar != tar_name:\n"
        "                raise RuntimeError(f'tar_file_collision:{rel_f.replace(os.sep, \"/\")} ({prev_tar} vs {tar_name})')\n"
        "    # Move files & create dirs into target_dir (merging dirs cleanly).\n"
        "    for dp, dns, fns in os.walk(stage_real):\n"
        "        rel_d = os.path.relpath(dp, stage_real)\n"
        "        dst_d = tgt_real if rel_d == '.' else os.path.join(tgt_real, rel_d)\n"
        "        os.makedirs(dst_d, exist_ok=True)\n"
        "        for dn in dns:\n"
        "            os.makedirs(os.path.join(dst_d, dn), exist_ok=True)\n"
        "        for fn in fns:\n"
        "            src_f = os.path.join(dp, fn)\n"
        "            dst_f = os.path.normpath(os.path.join(dst_d, fn))\n"
        "            os.replace(src_f, dst_f)\n"
        "            claimed_files[dst_f] = tar_name\n\n"
        "def main():\n"
        "    t_all = time.monotonic()\n"
        "    tar_reports = []\n"
        "    non_tar_report = None\n"
        "    claimed_files = {}\n"
        "    created_targets = set()\n"
        "    try:\n"
        "        _preflight_disk()\n"
        "        for item in CFG['tar_plan']:\n"
        "            td_chk = os.path.normpath(item['target_dir'])\n"
        "            if (os.path.exists(td_chk) or os.path.islink(td_chk)) and not CFG.get('overwrite'):\n"
        "                raise RuntimeError(f'target_exists:{td_chk} (pass --overwrite to replace existing target)')\n"
        "        rbin = CFG['rclone_bin']\n"
        "        rconf = CFG['rclone_conf']\n"
        "        remote = CFG['remote']\n"
        "        if CFG['kind'] == 'file':\n"
        "            os.makedirs(CFG['dst'], exist_ok=True)\n"
        "            t0 = time.monotonic()\n"
        "            src_spec = f\"{remote}:{CFG['rel_path']}\"\n"
        "            dst_file = os.path.join(CFG['dst'], CFG['single_file_name'])\n"
        "            cmd = [rbin, '--config', rconf, 'copyto', '--checksum', '--drive-stop-on-download-limit', src_spec, dst_file]\n"
        "            proc = subprocess.run(cmd, capture_output=True, check=False)\n"
        "            if proc.returncode != 0:\n"
        "                raise RuntimeError(f\"rclone_copyto_failed(rc={proc.returncode}):{_clean_msg(proc.stderr.decode('utf-8','replace'))}\")\n"
        "            dt = max(0.001, time.monotonic() - t0)\n"
        "            sz = os.path.getsize(dst_file) if os.path.isfile(dst_file) else CFG['single_file_size']\n"
        "            md5_ok = True\n"
        "            got_md5 = None\n"
        "            if CFG['single_file_md5']:\n"
        "                hm = hashlib.md5()\n"
        "                with open(dst_file, 'rb') as fh:\n"
        "                    while True:\n"
        "                        b = fh.read(1048576)\n"
        "                        if not b:\n"
        "                            break\n"
        "                        hm.update(b)\n"
        "                got_md5 = hm.hexdigest().lower()\n"
        "                if got_md5 != CFG['single_file_md5']:\n"
        "                    with contextlib.suppress(OSError):\n"
        "                        os.unlink(dst_file)\n"
        "                    raise RuntimeError(f\"md5_mismatch:got={got_md5},expect={CFG['single_file_md5']}\")\n"
        "            non_tar_report = {\n"
        "                'dst_path': dst_file.replace('\\\\', '/'),\n"
        "                'bytes': sz,\n"
        "                'seconds': round(dt, 3),\n"
        "                'mb_per_s': round((sz / 1000000.0) / dt, 3),\n"
        "                'md5_ok': md5_ok,\n"
        "                'md5': got_md5,\n"
        "            }\n"
        "        else:\n"
        "            for item in CFG['tar_plan']:\n"
        "                t_name = item['name']\n"
        "                t_rel = item['rel_path']\n"
        "                t_size = int(item['size'])\n"
        "                t_md5 = str(item['md5']).lower()\n"
        "                tgt_dir = item['target_dir']\n"
        "                tgt_parent = os.path.dirname(tgt_dir.rstrip('/')) or '/content'\n"
        "                os.makedirs(tgt_parent, exist_ok=True)\n"
        "                nonce = f'{os.getpid()}_{int(time.time() * 1000)}_{len(tar_reports)}'\n"
        "                stage_dir = os.path.join(tgt_parent, f'.wf_extract_{nonce}')\n"
        "                os.makedirs(stage_dir, mode=0o700, exist_ok=False)\n"
        "                proc = None\n"
        "                err_holder = []\n"
        "                t_err = None\n"
        "                t0 = time.monotonic()\n"
        "                try:\n"
        "                    cmd = [rbin, '--config', rconf, 'cat', '--drive-stop-on-download-limit', f'{remote}:{t_rel}']\n"
        "                    proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)\n"
        "                    t_err = threading.Thread(target=_drain_stderr, args=(proc.stderr, err_holder), daemon=True)\n"
        "                    t_err.start()\n"
        "                    reader = _HashingReader(proc.stdout)\n"
        "                    guard = _make_midstream_guard(tgt_dir)\n"
        "                    files_out, _, _ = safe_extract_tar_stream(\n"
        "                        reader, stage_dir, expect_base=None, allow_symlinks=False, tar_mode='r|', min_free_check=guard\n"
        "                    )\n"
        "                    reader.drain_rest()\n"
        "                    rc = proc.wait(timeout=60.0)\n"
        "                    t_err.join(timeout=3.0)\n"
        "                    err_s = _clean_msg((err_holder[0] if err_holder else b'').decode('utf-8', 'replace'))\n"
        "                    if rc != 0:\n"
        "                        raise RuntimeError(f'rclone_cat_failed:{t_name}:rc={rc}:{err_s}')\n"
        "                    got_md5 = reader.hasher.hexdigest().lower()\n"
        "                    got_bytes = int(reader.bytes_read)\n"
        "                    if t_size > 0 and got_bytes != t_size:\n"
        "                        raise RuntimeError(f'tar_size_mismatch:{t_name}:got={got_bytes},expect={t_size}')\n"
        "                    if got_md5 != t_md5:\n"
        "                        raise RuntimeError(f'tar_md5_mismatch:{t_name}:got={got_md5},expect={t_md5}')\n"
        "                    tgt_norm = os.path.normpath(tgt_dir)\n"
        "                    if tgt_norm not in created_targets:\n"
        "                        bak_dir = os.path.join(tgt_parent, f'.wf_bak_{nonce}')\n"
        "                        moved_bak = False\n"
        "                        restore_failed = False\n"
        "                        try:\n"
        "                            if os.path.exists(tgt_dir) or os.path.islink(tgt_dir):\n"
        "                                if not CFG.get('overwrite'):\n"
        "                                    raise RuntimeError(f'target_exists:{tgt_dir} (pass --overwrite to replace)')\n"
        "                                os.replace(tgt_dir, bak_dir)\n"
        "                                moved_bak = True\n"
        "                            os.chmod(stage_dir, 0o755)\n"
        "                            os.replace(stage_dir, tgt_dir)\n"
        "                            created_targets.add(tgt_norm)\n"
        "                            for dp, _, fns in os.walk(os.path.realpath(tgt_dir)):\n"
        "                                for fn in fns:\n"
        "                                    claimed_files[os.path.normpath(os.path.join(dp, fn))] = t_name\n"
        "                        except BaseException:\n"
        "                            if moved_bak and os.path.exists(bak_dir) and not os.path.exists(tgt_dir):\n"
        "                                try:\n"
        "                                    os.replace(bak_dir, tgt_dir)\n"
        "                                except OSError:\n"
        "                                    restore_failed = True\n"
        "                            raise\n"
        "                        finally:\n"
        "                            if moved_bak and not restore_failed and os.path.exists(bak_dir):\n"
        "                                if os.path.isdir(bak_dir) and not os.path.islink(bak_dir):\n"
        "                                    shutil.rmtree(bak_dir, ignore_errors=True)\n"
        "                                else:\n"
        "                                    with contextlib.suppress(OSError):\n"
        "                                        os.unlink(bak_dir)\n"
        "                    else:\n"
        "                        _move_staged_into_target(stage_dir, tgt_dir, t_name, claimed_files)\n"
        "                    dt = max(0.001, time.monotonic() - t0)\n"
        "                    tar_reports.append({\n"
        "                        'name': t_name,\n"
        "                        'drive_path': t_rel,\n"
        "                        'target_dir': tgt_dir,\n"
        "                        'bytes': got_bytes,\n"
        "                        'seconds': round(dt, 3),\n"
        "                        'mb_per_s': round((got_bytes / 1000000.0) / dt, 3),\n"
        "                        'md5_expected': t_md5,\n"
        "                        'md5_actual': got_md5,\n"
        "                        'md5_ok': True,\n"
        "                        'files_extracted': files_out,\n"
        "                    })\n"
        "                except BaseException:\n"
        "                    if proc is not None and proc.poll() is None:\n"
        "                        with contextlib.suppress(OSError):\n"
        "                            proc.kill()\n"
        "                        with contextlib.suppress(Exception):\n"
        "                            proc.wait(timeout=5.0)\n"
        "                    raise\n"
        "                finally:\n"
        "                    if t_err is not None and t_err.is_alive():\n"
        "                        t_err.join(timeout=2.0)\n"
        "                    if os.path.isdir(stage_dir):\n"
        "                        shutil.rmtree(stage_dir, ignore_errors=True)\n"
        "            if CFG['copy_non_tars']:\n"
        "                os.makedirs(CFG['dst'], exist_ok=True)\n"
        "                t0 = time.monotonic()\n"
        "                cmd = [\n"
        "                    rbin, '--config', rconf, 'copy', '--checksum', '--drive-stop-on-download-limit',\n"
        "                    '--exclude', '/*.tar', f\"{remote}:{CFG['rel_path']}\", CFG['dst'],\n"
        "                ]\n"
        "                proc = subprocess.run(cmd, capture_output=True, check=False)\n"
        "                if proc.returncode != 0:\n"
        "                    raise RuntimeError(f\"rclone_copy_non_tar_failed(rc={proc.returncode}):{_clean_msg(proc.stderr.decode('utf-8','replace'))}\")\n"
        "                dt = max(0.001, time.monotonic() - t0)\n"
        "                non_tar_report = {\n"
        "                    'dst_dir': CFG['dst'],\n"
        "                    'bytes': int(CFG['non_tar_bytes']),\n"
        "                    'seconds': round(dt, 3),\n"
        "                    'mb_per_s': round((int(CFG['non_tar_bytes']) / 1000000.0) / dt, 3),\n"
        "                    'checksum': True,\n"
        "                }\n"
        "        tot_s = max(0.001, time.monotonic() - t_all)\n"
        "        tot_bytes = sum(int(t['bytes']) for t in tar_reports) + (int(non_tar_report['bytes']) if non_tar_report else 0)\n"
        "        _write_status({\n"
        "            'ok': True,\n"
        "            'tars': tar_reports,\n"
        "            'non_tars': non_tar_report,\n"
        "            'total_bytes': tot_bytes,\n"
        "            'total_s': round(tot_s, 3),\n"
        "            'mb_per_s': round((tot_bytes / 1000000.0) / tot_s, 3),\n"
        "        })\n"
        "    except Exception as exc:\n"
        "        _write_status({'ok': False, 'error': _clean_msg(exc), 'tars': tar_reports})\n"
        "    finally:\n"
        "        rd = CFG.get('run_dir')\n"
        "        if rd and os.path.isdir(rd):\n"
        "            shutil.rmtree(rd, ignore_errors=True)\n\n"
        "if __name__ == '__main__':\n"
        "    main()\n"
    )


def _poll_vm_status_http(
    cfg: WorkfusionConfig,
    client: Any,
    http: Any,
    session: str,
    status_path: str,
    *,
    deadline: float,
    renew_lease: Callable[[], None],
    abort_cb: Optional[Callable[[], bool]] = None,
    label: str = "operation",
) -> dict[str, Any]:
    from .colab import ColabError

    last_hb = time.monotonic()
    poll_sleep = 0.2
    while True:
        if abort_cb and abort_cb():
            raise ColabError(f"Data Drive {label} aborted (runtime stopping or job cancelled).")
        now_m = time.monotonic()
        if now_m >= deadline:
            raise ColabError(f"Timed out waiting for Colab Data Drive {label}.")
        if (now_m - last_hb) >= 30.0:
            renew_lease()
            last_hb = now_m
        try:
            raw_st = http.get_content_bytes(status_path, timeout=20.0)
            parsed = json.loads(raw_st.decode("utf-8", "replace"))
            if isinstance(parsed, dict) and "ok" in parsed:
                return parsed
        except ColabError as exc:
            if getattr(exc, "http_status", None) == 404:
                pass
            elif getattr(exc, "http_status", None) in (401, 403):
                refreshed = client.http_for_session(session, refresh=True, min_ttl_seconds=1e9, timeout=30.0)
                if refreshed is not None:
                    http = refreshed
        except ValueError:
            pass
        time.sleep(poll_sleep)
        poll_sleep = min(1.5, poll_sleep * 1.3)


def _launch_detached_vm_script(
    cfg: WorkfusionConfig,
    ctx: Any,
    client: Any,
    http: Any,
    session: str,
    *,
    script_src: str,
    run_dir: str,
    status_path: str,
    label: str,
    timeout: float,
    extra_secrets: Iterable[str] = (),
    abort_cb: Optional[Callable[[], bool]] = None,
) -> dict[str, Any]:
    from .colab import ColabError, _runtime_op_lease, sanitize_diagnostic

    run_py = f"{run_dir}/run.py"
    prep_code = (
        "import os\n"
        f"os.makedirs({run_dir!r}, mode=0o700, exist_ok=True)\n"
        f"fd = os.open({run_py!r}, os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600)\n"
        f"try:\n    os.write(fd, {script_src!r}.encode('utf-8'))\n"
        "finally:\n    os.close(fd)\n"
        "print('WF_PREP=OK')\n"
    )
    launch_code = (
        "import os, subprocess, sys\n"
        f"p = subprocess.Popen([sys.executable, '-I', {run_py!r}], "
        "stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, "
        "start_new_session=True, close_fds=True)\n"
        "try:\n"
        "    with open('/tmp/wf_pids.txt', 'a', encoding='utf-8') as _f:\n"
        "        _f.write(f'{p.pid}\\n')\n"
        "except OSError:\n    pass\n"
        "print(f'WF_PID={p.pid}')\n"
    )

    remote_pid: Optional[int] = None
    succeeded = False
    deadline = time.monotonic() + max(30.0, float(timeout))
    with _runtime_op_lease(cfg, session, label) as renew_lease:
        try:
            p_out = _run_runtime_short_exec(
                cfg, ctx, client, session, prep_code, f"{label} prep",
                timeout=45.0, extra_secrets=extra_secrets, abort_cb=abort_cb,
            )
            if "WF_PREP=OK" not in p_out:
                raise ColabError(f"Colab {label} prep did not confirm WF_PREP=OK.")
            l_out = _run_runtime_short_exec(
                cfg, ctx, client, session, launch_code, f"{label} launch",
                timeout=45.0, extra_secrets=extra_secrets, abort_cb=abort_cb,
            )
            m = re.search(r"WF_PID=(\d+)", l_out)
            if not m:
                raise ColabError(f"Colab {label} launch did not return WF_PID.")
            remote_pid = int(m.group(1))
            st_obj = _poll_vm_status_http(
                cfg, client, http, session, status_path,
                deadline=deadline, renew_lease=renew_lease, abort_cb=abort_cb, label=label,
            )
            if not st_obj.get("ok"):
                err_txt = sanitize_diagnostic(
                    str(st_obj.get("error") or f"remote {label} failed"),
                    limit=280,
                    extra_secrets=extra_secrets,
                )
                if st_obj.get("error_kind") == "policy":
                    from .colab import ColabPolicyError

                    raise ColabPolicyError(f"Colab Data Drive {label} refused on '{session}': {err_txt}")
                raise ColabError(f"Colab Data Drive {label} failed on '{session}': {err_txt}")
            succeeded = True
            return st_obj
        finally:
            if not succeeded and remote_pid is not None and remote_pid > 0:
                kill_code = (
                    "import os, signal\n"
                    f"pid = {remote_pid}\n"
                    "try:\n"
                    "    if hasattr(os, 'killpg'):\n"
                    "        os.killpg(pid, signal.SIGTERM)\n"
                    "    else:\n"
                    "        os.kill(pid, signal.SIGTERM)\n"
                    "except OSError:\n    pass\n"
                )
                with contextlib.suppress(Exception):
                    client.exec_code(session, code=kill_code, timeout=10.0, wall_timeout=15.0)
            with contextlib.suppress(Exception):
                http.delete_path(status_path, timeout=10.0)


def _require_worker_relay_for_drive_op(ctx: Any, op: str) -> Optional[Path]:
    """Enforce Finding #1 + #30: worker Data Drive ops MUST go through a v1.4+ runner relay."""
    from .colab import ColabPolicyError
    from .colab_relay import relay_has_capability, should_use_relay

    if not should_use_relay(ctx):
        return None
    jdir = Path(ctx.job_dir)
    if not relay_has_capability(jdir, op):
        raise ColabPolicyError(
            f"Data Drive '{op}' inside a worker job requires a v1.4+ runner relay advertising '{op}' "
            "(running credential-bearing rclone directly inside an agy worker shell is disallowed for credential safety)."
        )
    return jdir


def drive_fetch_to_runtime(
    config: WorkfusionConfig,
    ctx: Any,
    *,
    session: str,
    drive_path: str,
    dst: str,
    tar_map: Optional[Iterable[str]] = None,
    overwrite: bool = False,
    timeout: float = 1800.0,
    client_factory: Optional[Callable[[WorkfusionConfig, Any], Any]] = None,
    abort_cb: Optional[Callable[[], bool]] = None,
    _spec_override: Optional[dict[str, Any]] = None,
    _policy_override: Optional[Any] = None,
    _sha256_urls: Optional[tuple[str, str]] = None,
    _download_url_override: Optional[str] = None,
    _runtime_rclone_bin: str = RUNTIME_RCLONE_BIN,
    _skip_bootstrap_for_test: bool = False,
) -> dict[str, Any]:
    """Fetch a `.tar`, regular file, or folder from the dedicated Data Drive directly into a Colab runtime."""
    from .colab import (
        ColabClient,
        ColabError,
        ColabPolicyError,
        _verify_session_access,
        load_effective_policy,
    )
    from .colab_relay import submit_relay_drive_fetch

    map_list = list(tar_map or ())
    if client_factory is None and not _skip_bootstrap_for_test:
        relay_jdir = _require_worker_relay_for_drive_op(ctx, "drive_fetch")
        if relay_jdir is not None:
            return submit_relay_drive_fetch(
                relay_jdir,
                session_name=session,
                drive_path=drive_path,
                dst=dst,
                tar_map=map_list,
                overwrite=bool(overwrite),
                timeout=float(timeout),
            )

    t_start = time.monotonic()
    op_deadline = t_start + max(30.0, float(timeout))
    cfg = dataclasses.replace(config, state_dir=ctx.state_dir) if ctx.state_dir != config.state_dir else config
    _verify_session_access(cfg, ctx, session, allow_coordinator_any_wf=(not getattr(ctx, "is_worker", False)))
    spec = _spec_override if _spec_override is not None else (
        read_json(ctx.job_dir / "spec.json", default=None) if getattr(ctx, "job_dir", None) else None
    )
    policy = _policy_override if _policy_override is not None else load_effective_policy(cfg, ctx, spec)
    remote = _require_data_drive_remote(cfg, policy)
    rel_path = normalize_drive_path(drive_path, remote=remote, allow_root=False, label="--drive")
    clean_dst = _validate_fetch_dst(dst, label="dst")
    parsed_map = parse_tar_map(map_list)

    meta = inspect_drive_target(
        cfg, policy, remote, rel_path, timeout=max(5.0, min(60.0, op_deadline - time.monotonic()))
    )
    kind = str(meta["kind"])

    tar_plan: list[dict[str, Any]] = []
    copy_non_tars = False
    non_tar_bytes = 0
    single_file_name: Optional[str] = None
    single_file_size = 0
    single_file_md5: Optional[str] = None

    if kind == "tar":
        tname = str(meta["name"])
        unused = [k for k in parsed_map if k != tname]
        if unused:
            raise ColabPolicyError(
                f"Unused --map key(s) for single tar '{tname}': {', '.join(unused)}."
            )
        tgt_dir = parsed_map.get(tname, clean_dst)
        tar_plan.append({
            "name": tname,
            "rel_path": rel_path,
            "size": int(meta["size"]),
            "md5": str(meta["md5"]),
            "target_dir": tgt_dir,
        })
    elif kind == "file":
        if parsed_map:
            raise ColabPolicyError("--map is only valid when fetching a .tar file or a folder containing .tar files.")
        single_file_name = str(meta["name"])
        single_file_size = int(meta["size"])
        single_file_md5 = meta.get("md5")
    else:
        tars = meta["tars"]
        tar_names = {t["name"] for t in tars}
        unused = sorted(k for k in parsed_map if k not in tar_names)
        if unused:
            raise ColabPolicyError(
                f"Unused --map key(s) not found in Drive folder '{remote}:{rel_path}': {', '.join(unused)} "
                f"(available tars: {', '.join(sorted(tar_names)) or 'none'})."
            )
        for t in tars:
            nm = str(t["name"])
            stem = nm[:-4] if nm.lower().endswith(".tar") else nm
            default_dir = _validate_fetch_dst(f"{clean_dst.rstrip('/')}/{stem}", label=f"default target for '{nm}'")
            tgt_dir = parsed_map.get(nm, default_dir)
            tar_plan.append({
                "name": nm,
                "rel_path": str(t["rel_path"]),
                "size": int(t["size"]),
                "md5": str(t["md5"]),
                "target_dir": tgt_dir,
            })
        _check_nested_tar_targets(tar_plan)
        copy_non_tars = bool(meta["non_tar_files"] or meta["subdirs"])
        non_tar_bytes = int(meta["non_tar_bytes"])
        if not tar_plan and not copy_non_tars:
            raise ColabError(f"Drive folder '{remote}:{rel_path}' is empty.")

    client = client_factory(cfg, policy) if client_factory else ColabClient(cfg, policy=policy)
    http = client.http_for_session(session, refresh=True, timeout=60.0)
    if http is None:
        raise ColabError(f"Could not obtain runtime proxy URL/token for session '{session}'.")

    t_host = t_start
    extra_secrets: tuple[str, ...] = ()
    boot_info: dict[str, Any] = {"installed_bin": False, "installed_conf": False, "version": None}
    if not _skip_bootstrap_for_test:
        boot_info = ensure_runtime_rclone_and_conf(
            cfg, ctx, policy, client, http, session,
            timeout=max(15.0, min(240.0, op_deadline - time.monotonic())),
            abort_cb=abort_cb,
            sha256_urls=_sha256_urls,
            download_url_override=_download_url_override,
        )
        extra_secrets = tuple(boot_info.get("extra_secrets") or ())

    nonce = uuid.uuid4().hex[:12]
    run_dir = f"/tmp/wf_dfetch_{nonce}"
    status_path = f"/content/wf_fetch_{nonce}.status.json"
    script_src = _build_remote_drive_fetch_script(
        remote=remote,
        rel_path=rel_path,
        kind=kind,
        dst=clean_dst,
        tar_plan=tar_plan,
        copy_non_tars=copy_non_tars,
        non_tar_bytes=non_tar_bytes,
        single_file_name=single_file_name,
        single_file_size=single_file_size,
        single_file_md5=single_file_md5,
        status_path=status_path,
        run_dir=run_dir,
        overwrite=bool(overwrite),
        rclone_bin=_runtime_rclone_bin,
    )
    st_obj = _launch_detached_vm_script(
        cfg, ctx, client, http, session,
        script_src=script_src,
        run_dir=run_dir,
        status_path=status_path,
        label="drive_fetch",
        timeout=max(15.0, op_deadline - time.monotonic()),
        extra_secrets=extra_secrets,
        abort_cb=abort_cb,
    )

    host_s = max(0.001, time.monotonic() - t_host)
    return {
        "ok": True,
        "via": "data_drive",
        "remote": remote,
        "drive_path": rel_path,
        "kind": kind,
        "session": session,
        "dst": clean_dst,
        "rclone_version": boot_info.get("version"),
        "rclone_installed": bool(boot_info.get("installed_bin")),
        "tars": st_obj.get("tars") or [],
        "non_tars": st_obj.get("non_tars"),
        "total_bytes": int(st_obj.get("total_bytes") or 0),
        "seconds": round(host_s, 3),
        "mb_per_s": float(st_obj.get("mb_per_s") or 0.0),
    }


# ---------------------------------------------------------------------------- `save` (runtime -> Data Drive)

def _is_own_job_results_target(rel_drive: str, job_id: Optional[str]) -> bool:
    """True iff `rel_drive` is strictly under `ztc-results/<job_id>/` (or exact `ztc-results/<job_id>`)."""
    jid = str(job_id or "").strip()
    if not jid:
        return False
    segs = [s for s in rel_drive.split("/") if s]
    return len(segs) >= 2 and segs[0].lower() == "ztc-results" and segs[1] == jid


def _check_drive_write_target(
    rel_drive: str,
    *,
    policy: Any,
    op_name: str = "save",
    enforce_worker_job_id: Optional[str] = None,
    allow_datasets: bool = False,
) -> None:
    """Enforce v1.5 Data Drive write permission matrix (`ZTC_WF_DRIVE_WORKER_WRITE=full|results`)."""
    from .colab import ColabPolicyError

    segs = [s for s in rel_drive.split("/") if s]
    if not segs:
        raise ColabPolicyError(f"Refused `{op_name}`: empty Drive destination path.")
    top_low = segs[0].lower()
    if top_low in ("ztc-datasets", "ztc-results") and len(segs) < 2:
        raise ColabPolicyError(
            f"Refused `{op_name} --drive {rel_drive}`: pass a dataset or job subpath under '{segs[0]}/'."
        )
    dww = str(getattr(policy, "drive_worker_write", "results") or "results").strip().lower()
    is_datasets = top_low == "ztc-datasets"

    if enforce_worker_job_id:
        if dww == "full":
            # Full mode: worker may write anywhere on the dedicated Data Drive that a coordinator may.
            return
        # Results mode (and legacy frozen dicts without drive_worker_write): strict v1.4 confinement.
        if is_datasets:
            raise ColabPolicyError(
                f"Refused worker `{op_name} --drive {rel_drive}`: 'ztc-datasets/' is read-only under "
                f"ZTC_WF_DRIVE_WORKER_WRITE=results. Write under 'ztc-results/{enforce_worker_job_id}/...'."
            )
        if not _is_own_job_results_target(rel_drive, enforce_worker_job_id):
            raise ColabPolicyError(
                f"Refused worker `{op_name} --drive {rel_drive}`: workers may only write under "
                f"'ztc-results/{enforce_worker_job_id}/...' (ZTC_WF_DRIVE_WORKER_WRITE=results)."
            )
        return

    # Coordinator mode: `drive-push` always allows `ztc-datasets/`; `save` allows `ztc-datasets/` without
    # `--allow-datasets` in `full` mode and preserves `--allow-datasets` gating in `results` mode.
    if op_name == "save" and is_datasets and dww != "full" and not allow_datasets:
        raise ColabPolicyError(
            f"Refused `save --drive {rel_drive}`: 'ztc-datasets/' requires --allow-datasets when "
            "ZTC_WF_DRIVE_WORKER_WRITE=results (or save under 'ztc-results/<job_id>/<sub>')."
        )


def _check_save_drive_target(
    rel_drive: str,
    *,
    allow_datasets: bool,
    enforce_worker_job_id: Optional[str] = None,
    drive_worker_write: str = "results",
) -> None:
    """Backward-compatible wrapper around `_check_drive_write_target`."""
    class _MinPol:
        pass

    pol = _MinPol()
    pol.drive_worker_write = drive_worker_write  # type: ignore[attr-defined]
    _check_drive_write_target(
        rel_drive,
        policy=pol,
        op_name="save",
        enforce_worker_job_id=enforce_worker_job_id,
        allow_datasets=allow_datasets,
    )


def _validate_save_src_path(src: str) -> str:
    from .colab import _ALLOWED_COLAB_DST_ROOTS, ColabPolicyError, validate_colab_path

    clean = validate_colab_path(src, allowed_roots=_ALLOWED_COLAB_DST_ROOTS, label="src")
    if clean in _FORBIDDEN_SAVE_SRC_EXACT:
        raise ColabPolicyError(f"Refused `save --src {clean}`: pass a specific output file or subdirectory.")
    for bad in ("/content/.wf", "/tmp/.wf", "/content/drive"):
        if clean == bad or clean.startswith(bad + "/"):
            raise ColabPolicyError(f"Refused `save --src {clean}`: internal/mounted path '{bad}' cannot be uploaded.")
    segs = [s for s in clean.strip("/").split("/") if s]
    for seg in segs:
        if seg.startswith(_FORBIDDEN_SAVE_SEG_PREFIXES):
            raise ColabPolicyError(
                f"Refused `save --src {clean}`: staging directory segment '{seg}' cannot be uploaded."
            )
    return clean


def _deny_globs_for_rclone_exclude(deny_globs: Iterable[str]) -> list[str]:
    from .colab import _split_deny_glob_scope

    out: list[str] = []

    def _add(p: str) -> None:
        if p and p not in out:
            out.append(p)

    for raw in deny_globs or ():
        scope, body = _split_deny_glob_scope(raw)
        if scope == "server":
            continue
        b = body.replace("\\", "/")
        anchored = b.startswith("/")
        b_clean = b.lstrip("/").rstrip("/")
        if not b_clean:
            continue
        if anchored:
            # Preserve leading `/` so rclone anchors at transfer root, matching Python's anchored rule.
            _add("/" + b_clean)
            if not b_clean.endswith("/**"):
                _add("/" + b_clean + "/**")
        elif "/" not in b_clean:
            _add(b_clean)
            _add(f"**/{b_clean}")
            _add(f"{b_clean}/**")
        else:
            _add(b_clean)
            if b_clean.startswith("**/"):
                # In rclone filter syntax, `**/foo/**` requires a leading `/` before `foo` and misses root-level `foo/...`;
                # unanchored `foo/**` matches BOTH root-level `foo/...` and nested `a/b/foo/...`.
                stripped = b_clean[3:]
                _add(stripped)
                if stripped and not stripped.endswith("/**"):
                    _add(stripped + "/**")
            elif not b_clean.endswith("/**"):
                _add(b_clean + "/**")
    return out


def _build_remote_drive_save_script(
    *,
    remote: str,
    rel_drive: str,
    src: str,
    excludes: list[str],
    deny_globs: list[str],
    status_path: str,
    run_dir: str,
    preserve_existing: bool = False,
    rclone_bin: str = RUNTIME_RCLONE_BIN,
    rclone_conf: str = RUNTIME_RCLONE_CONF,
) -> str:
    cfg_lit = json.dumps(
        {
            "remote": remote,
            "rel_drive": rel_drive,
            "src": src,
            "excludes": excludes,
            "deny_globs": deny_globs,
            "status_path": status_path,
            "run_dir": run_dir,
            "preserve_existing": bool(preserve_existing),
            "rclone_bin": rclone_bin,
            "rclone_conf": rclone_conf,
        },
        ensure_ascii=True,
    )
    return (
        "import contextlib, fnmatch, json, os, re, shutil, signal, subprocess, sys, time\n\n"
        "if hasattr(signal, 'SIGTERM'):\n"
        "    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))\n\n"
        f"CFG = json.loads({cfg_lit!r})\n\n"
        "class _PolicyFail(RuntimeError):\n"
        "    pass\n\n"
        "def _load_conf_secrets():\n"
        "    secs = []\n"
        "    try:\n"
        "        for ln in open(CFG['rclone_conf'], 'r', encoding='utf-8', errors='replace'):\n"
        "            if '=' in ln:\n"
        "                k, v = ln.split('=', 1)\n"
        "                kl, vs = k.strip().lower(), v.strip()\n"
        "                if kl in ('client_secret', 'token', 'service_account_credentials', 'password', 'password2', 'pass') and len(vs) >= 6:\n"
        "                    secs.append(vs)\n"
        "                    if kl == 'token':\n"
        "                        try:\n"
        "                            to = json.loads(vs)\n"
        "                            if isinstance(to, dict):\n"
        "                                for tk in ('access_token', 'refresh_token', 'id_token'):\n"
        "                                    tv = to.get(tk)\n"
        "                                    if isinstance(tv, str) and len(tv) >= 6:\n"
        "                                        secs.append(tv)\n"
        "                        except ValueError:\n"
        "                            pass\n"
        "    except OSError:\n"
        "        pass\n"
        "    return secs\n\n"
        "def _clean_msg(msg):\n"
        "    s = str(msg or '')\n"
        "    for sec in _load_conf_secrets():\n"
        "        if sec in s:\n"
        "            s = s.replace(sec, '<REDACTED>')\n"
        "    s = re.sub(r'(?:ya29\\.[A-Za-z0-9._-]+|1//[A-Za-z0-9._-]+|GOCSPX-[A-Za-z0-9._-]+)', '<REDACTED>', s)\n"
        "    return s[:400]\n\n"
        "def _write_status(obj):\n"
        "    sp = CFG['status_path']\n"
        "    tmp = sp + '.tmp'\n"
        "    raw = json.dumps(obj, ensure_ascii=True).encode('utf-8')\n"
        "    with open(tmp, 'wb') as fh:\n"
        "        fh.write(raw)\n"
        "        fh.flush()\n"
        "        os.fsync(fh.fileno())\n"
        "    os.replace(tmp, sp)\n\n"
        "def _g2re(pat):\n"
        "    i, n, out = 0, len(pat), ['^']\n"
        "    while i < n:\n"
        "        c = pat[i]\n"
        "        if c == '*':\n"
        "            if i + 1 < n and pat[i + 1] == '*':\n"
        "                while i + 1 < n and pat[i + 1] == '*':\n"
        "                    i += 1\n"
        "                if i + 1 < n and pat[i + 1] == '/':\n"
        "                    out.append('(?:.*/)?')\n"
        "                    i += 2\n"
        "                    continue\n"
        "                out.append('.*')\n"
        "                i += 1\n"
        "                continue\n"
        "            out.append('[^/]*')\n"
        "            i += 1\n"
        "        elif c == '?':\n"
        "            out.append('[^/]')\n"
        "            i += 1\n"
        "        else:\n"
        "            out.append(re.escape(c))\n"
        "            i += 1\n"
        "    out.append('$')\n"
        "    return re.compile(''.join(out), re.IGNORECASE)\n\n"
        "def _matches_any_exclude(rel_p, excludes):\n"
        "    np = rel_p.replace('\\\\', '/').strip('/')\n"
        "    segs = [s for s in np.split('/') if s]\n"
        "    for pat in excludes:\n"
        "        pc = pat.replace('\\\\', '/')\n"
        "        anch = pc.startswith('/')\n"
        "        ps = pc.lstrip('/').rstrip('/')\n"
        "        if not ps:\n"
        "            continue\n"
        "        if '/' not in ps:\n"
        "            rx = _g2re(ps)\n"
        "            if any(rx.match(seg) for seg in segs):\n"
        "                return pat\n"
        "        else:\n"
        "            ep = ps if (anch or ps.startswith('**/')) else ('**/' + ps)\n"
        "            if _g2re(ep).match(np):\n"
        "                return pat\n"
        "    return None\n\n"
        "def _matches_deny_globs(rel_p, composed_drive_p, deny_globs):\n"
        "    for raw_g in deny_globs:\n"
        "        g = str(raw_g or '').strip()\n"
        "        if not g:\n"
        "            continue\n"
        "        scope = 'both'\n"
        "        body = g\n"
        "        if ':' in g:\n"
        "            sp, rest = g.split(':', 1)\n"
        "            if sp.lower() in ('server', 'drive'):\n"
        "                scope = sp.lower()\n"
        "                body = rest\n"
        "        if scope == 'server':\n"
        "            continue\n"
        "        for cand in (rel_p, composed_drive_p):\n"
        "            if _matches_any_exclude(cand, [body]):\n"
        "                return g\n"
        "    return None\n\n"
        "def main():\n"
        "    t0 = time.monotonic()\n"
        "    try:\n"
        "        src = CFG['src']\n"
        "        if not os.path.exists(src):\n"
        "            raise RuntimeError(f'src_not_found:{src}')\n"
        "        if os.path.islink(src):\n"
        "            raise _PolicyFail(f'refused_symlink_src:{src}')\n"
        "        real_src = os.path.realpath(src)\n"
        "        if real_src in ('/', '/content', '/tmp', '/content/drive', '/content/.wf', '/tmp/.wf'):\n"
        "            raise _PolicyFail(f'refused_src_root:{real_src}')\n"
        "        for bad in ('/content/.wf', '/tmp/.wf', '/content/drive'):\n"
        "            if real_src == bad or real_src.startswith(bad + '/'):\n"
        "                raise _PolicyFail(f'refused_src_internal:{real_src}')\n"
        "        for _seg in [s for s in real_src.replace('\\\\', '/').strip('/').split('/') if s]:\n"
        "            if _seg.startswith(('wf_rc_stage_', '.wf_rc_stage_', 'wf_dtok_', '.wf_extract_')):\n"
        "                raise _PolicyFail(f'refused_src_staging:{_seg}')\n"
        "        excludes = list(CFG['excludes'])\n"
        "        deny_globs = list(CFG['deny_globs'])\n"
        "        rel_drive = CFG['rel_drive'].strip('/')\n"
        "        vetted = []\n"
        "        bytes_scanned = 0\n"
        "        if os.path.isfile(real_src):\n"
        "            bn = os.path.basename(real_src)\n"
        "            hit = _matches_any_exclude(bn, excludes) or _matches_deny_globs(bn, f'{rel_drive}/{bn}', deny_globs)\n"
        "            if hit:\n"
        "                raise _PolicyFail(f'src_excluded_by_policy:{bn} ({hit})')\n"
        "            copy_src = os.path.dirname(real_src)\n"
        "            vetted.append(bn)\n"
        "            bytes_scanned = os.path.getsize(real_src)\n"
        "        elif os.path.isdir(real_src):\n"
        "            copy_src = real_src\n"
        "            for dp, dns, fns in os.walk(real_src, followlinks=False):\n"
        "                rel_d = os.path.relpath(dp, real_src).replace(os.sep, '/')\n"
        "                dns[:] = sorted([d for d in dns if d != '.wf' and not os.path.islink(os.path.join(dp, d))])\n"
        "                for fn in sorted(fns):\n"
        "                    fp = os.path.join(dp, fn)\n"
        "                    if os.path.islink(fp) or not os.path.isfile(fp):\n"
        "                        continue\n"
        "                    rp = fn if rel_d == '.' else f'{rel_d}/{fn}'\n"
        "                    if _matches_any_exclude(rp, excludes) or _matches_deny_globs(rp, f'{rel_drive}/{rp}', deny_globs):\n"
        "                        continue\n"
        "                    vetted.append(rp)\n"
        "                    bytes_scanned += os.path.getsize(fp)\n"
        "            if not vetted:\n"
        "                raise _PolicyFail('no_eligible_files_to_save (directory empty or all files excluded)')\n"
        "        else:\n"
        "            raise RuntimeError(f'unsupported_src_type:{src}')\n"
        "        target_spec = f\"{CFG['remote']}:{rel_drive}\"\n"
        "        for rp in vetted:\n"
        "            if any(ord(c) < 0x20 or ord(c) == 0x7f for c in rp):\n"
        "                raise _PolicyFail(f'unsafe_filename_chars:{rp!r}')\n"
        "            # Re-verify no path component was swapped for a symlink between walk and copy.\n"
        "            cur_chk = copy_src\n"
        "            for seg in rp.split('/'):\n"
        "                cur_chk = os.path.join(cur_chk, seg)\n"
        "                if os.path.islink(cur_chk):\n"
        "                    raise _PolicyFail(f'symlink_race_detected:{rp}')\n"
        "        files_list_path = os.path.join(CFG['run_dir'], 'files.txt')\n"
        "        with open(files_list_path, 'w', encoding='utf-8', newline='\\n') as flf:\n"
        "            for rp in vetted:\n"
        "                flf.write(rp + '\\n')\n"
        "        if CFG.get('preserve_existing'):\n"
        "            # 1. Refuse if destination itself is already an existing file.\n"
        "            st_p = subprocess.run(\n"
        "                [CFG['rclone_bin'], '--config', CFG['rclone_conf'], 'lsjson', '--stat', target_spec],\n"
        "                capture_output=True, check=False, timeout=60,\n"
        "            )\n"
        "            if st_p.returncode == 0:\n"
        "                st_raw = st_p.stdout.decode('utf-8', 'replace').strip()\n"
        "                if st_raw and st_raw != 'null':\n"
        "                    try:\n"
        "                        st_j = json.loads(st_raw)\n"
        "                    except ValueError:\n"
        "                        st_j = {}\n"
        "                    if isinstance(st_j, dict) and not st_j.get('IsDir'):\n"
        "                        raise _PolicyFail(f'existing_object_refused:{rel_drive} (pass --overwrite to replace)')\n"
        "            elif st_p.returncode not in (3, 4):\n"
        "                err_s = _clean_msg(st_p.stderr.decode('utf-8', 'replace'))\n"
        "                raise RuntimeError(f'rclone_stat_failed(rc={st_p.returncode}):{err_s}')\n"
        "            # 2. List existing files under target folder and refuse on any case-folded collision.\n"
        "            lsf_p = subprocess.run(\n"
        "                [CFG['rclone_bin'], '--config', CFG['rclone_conf'], 'lsf', '-R', '--files-only', target_spec],\n"
        "                capture_output=True, check=False, timeout=180,\n"
        "            )\n"
        "            if lsf_p.returncode == 0:\n"
        "                existing_low = {\n"
        "                    ln.strip().replace('\\\\', '/').strip('/').lower()\n"
        "                    for ln in lsf_p.stdout.decode('utf-8', 'replace').splitlines()\n"
        "                    if ln.strip()\n"
        "                }\n"
        "                collisions = [rp for rp in vetted if rp.lower() in existing_low]\n"
        "                if collisions:\n"
        "                    shown = ', '.join(collisions[:8])\n"
        "                    extra = f' (+{len(collisions) - 8} more)' if len(collisions) > 8 else ''\n"
        "                    raise _PolicyFail(\n"
        "                        f'existing_object_refused: {shown}{extra} already exist under {rel_drive}; pass --overwrite to replace'\n"
        "                    )\n"
        "            elif lsf_p.returncode not in (3, 4):\n"
        "                err_s = _clean_msg(lsf_p.stderr.decode('utf-8', 'replace'))\n"
        "                raise RuntimeError(f'rclone_lsf_failed(rc={lsf_p.returncode}):{err_s}')\n"
        "        cmd = [\n"
        "            CFG['rclone_bin'], '--config', CFG['rclone_conf'],\n"
        "            'copy', '--checksum', '--ignore-case', '--drive-stop-on-upload-limit',\n"
        "            '--files-from-raw', files_list_path, '--no-traverse',\n"
        "        ]\n"
        "        if CFG.get('preserve_existing'):\n"
        "            cmd.append('--ignore-existing')\n"
        "        cmd += [copy_src, target_spec]\n"
        "        proc = subprocess.run(cmd, capture_output=True, check=False)\n"
        "        if proc.returncode != 0:\n"
        "            err_s = _clean_msg(proc.stderr.decode('utf-8', 'replace'))\n"
        "            raise RuntimeError(f'rclone_save_failed(rc={proc.returncode}):{err_s}')\n"
        "        if CFG.get('preserve_existing'):\n"
        "            # Race backstop: verify no vetted file was silently skipped due to a concurrent conflicting write.\n"
        "            chk_cmd = [\n"
        "                CFG['rclone_bin'], '--config', CFG['rclone_conf'],\n"
        "                'check', '--one-way', '--checksum', '--ignore-case',\n"
        "                '--files-from-raw', files_list_path, copy_src, target_spec,\n"
        "            ]\n"
        "            chk_p = subprocess.run(chk_cmd, capture_output=True, check=False, timeout=300)\n"
        "            if chk_p.returncode != 0:\n"
        "                err_c = _clean_msg(chk_p.stderr.decode('utf-8', 'replace'))\n"
        "                raise _PolicyFail(\n"
        "                    f'existing_object_refused: concurrent write conflict or source file changed during save under {rel_drive} ({err_c}); pass --overwrite to replace'\n"
        "                )\n"
        "        dt = max(0.001, time.monotonic() - t0)\n"
        "        _write_status({\n"
        "            'ok': True,\n"
        "            'files': len(vetted),\n"
        "            'bytes': bytes_scanned,\n"
        "            'seconds': round(dt, 3),\n"
        "            'mb_per_s': round((bytes_scanned / 1000000.0) / dt, 3),\n"
        "            'checksum': True,\n"
        "        })\n"
        "    except _PolicyFail as exc:\n"
        "        _write_status({'ok': False, 'error_kind': 'policy', 'error': _clean_msg(exc)})\n"
        "    except Exception as exc:\n"
        "        _write_status({'ok': False, 'error': _clean_msg(exc)})\n"
        "    finally:\n"
        "        rd = CFG.get('run_dir')\n"
        "        if rd and os.path.isdir(rd):\n"
        "            shutil.rmtree(rd, ignore_errors=True)\n\n"
        "if __name__ == '__main__':\n"
        "    main()\n"
    )


def drive_save_from_runtime(
    config: WorkfusionConfig,
    ctx: Any,
    *,
    session: str,
    src: str,
    drive_path: str,
    allow_datasets: bool = False,
    overwrite: bool = False,
    timeout: float = 1800.0,
    client_factory: Optional[Callable[[WorkfusionConfig, Any], Any]] = None,
    abort_cb: Optional[Callable[[], bool]] = None,
    _enforce_worker_job_id: Optional[str] = None,
    _spec_override: Optional[dict[str, Any]] = None,
    _policy_override: Optional[Any] = None,
    _sha256_urls: Optional[tuple[str, str]] = None,
    _download_url_override: Optional[str] = None,
    _runtime_rclone_bin: str = RUNTIME_RCLONE_BIN,
    _skip_bootstrap_for_test: bool = False,
) -> dict[str, Any]:
    """Upload runtime files/checkpoints from `<session>:<src>` to `<remote>:<drive_path>` via `rclone copy --checksum`."""
    from .colab import (
        ColabClient,
        ColabError,
        ColabPolicyError,
        _verify_session_access,
        check_drive_deny_globs,
        load_effective_policy,
    )
    from .colab_drive import _is_job_read_only
    from .colab_relay import submit_relay_drive_save

    if client_factory is None and not _skip_bootstrap_for_test:
        relay_jdir = _require_worker_relay_for_drive_op(ctx, "drive_save")
        if relay_jdir is not None:
            return submit_relay_drive_save(
                relay_jdir,
                session_name=session,
                src=src,
                drive_path=drive_path,
                allow_datasets=bool(allow_datasets),
                overwrite=bool(overwrite),
                timeout=float(timeout),
            )

    cfg = dataclasses.replace(config, state_dir=ctx.state_dir) if ctx.state_dir != config.state_dir else config
    _verify_session_access(cfg, ctx, session, allow_coordinator_any_wf=(not getattr(ctx, "is_worker", False)))
    spec = _spec_override if _spec_override is not None else (
        read_json(ctx.job_dir / "spec.json", default=None) if getattr(ctx, "job_dir", None) else None
    )
    if _is_job_read_only(spec):
        raise ColabPolicyError("`colab save` is refused in a read_only job.")
    policy = _policy_override if _policy_override is not None else load_effective_policy(cfg, ctx, spec)
    remote = _require_data_drive_remote(cfg, policy)
    clean_src = _validate_save_src_path(src)
    rel_drive = normalize_drive_path(
        drive_path, remote=remote, allow_root=False, reject_stray_colon=True, label="--drive"
    )

    eff_worker_jid = _enforce_worker_job_id or (
        str(getattr(ctx, "job_id", None) or "") if getattr(ctx, "is_worker", False) else None
    )
    if getattr(ctx, "is_worker", False) and not eff_worker_jid:
        raise ColabPolicyError("Refused `colab save`: worker context missing authoritative job_id.")
    _check_drive_write_target(
        rel_drive,
        policy=policy,
        op_name="save",
        enforce_worker_job_id=eff_worker_jid,
        allow_datasets=bool(allow_datasets),
    )
    check_drive_deny_globs(rel_drive, policy.drive_deny_globs, target_kind="drive", label="save --drive")
    check_drive_deny_globs(clean_src, policy.drive_deny_globs, target_kind="drive", label="save --src")

    # Keep replace-on-change semantics ONLY for own `ztc-results/<own_job_id>/`; every other target
    # (`ztc-datasets/`, another job's `ztc-results/`, coordinator with no job_id) refuses overwriting
    # existing files unless `--overwrite` is explicitly passed.
    own_jid = eff_worker_jid or str(getattr(ctx, "job_id", None) or "")
    preserve_existing = (not bool(overwrite)) and (not _is_own_job_results_target(rel_drive, own_jid))

    client = client_factory(cfg, policy) if client_factory else ColabClient(cfg, policy=policy)
    http = client.http_for_session(session, refresh=True, timeout=60.0)
    if http is None:
        raise ColabError(f"Could not obtain runtime proxy URL/token for session '{session}'.")

    t_host = time.monotonic()
    extra_secrets: tuple[str, ...] = ()
    boot_info: dict[str, Any] = {"installed_bin": False, "installed_conf": False, "version": None}
    if not _skip_bootstrap_for_test:
        boot_info = ensure_runtime_rclone_and_conf(
            cfg, ctx, policy, client, http, session,
            timeout=min(240.0, float(timeout)),
            abort_cb=abort_cb,
            sha256_urls=_sha256_urls,
            download_url_override=_download_url_override,
        )
        extra_secrets = tuple(boot_info.get("extra_secrets") or ())

    excludes = list(_FIXED_SAVE_EXCLUDES) + _deny_globs_for_rclone_exclude(policy.drive_deny_globs)
    nonce = uuid.uuid4().hex[:12]
    run_dir = f"/tmp/wf_dsave_{nonce}"
    status_path = f"/content/wf_save_{nonce}.status.json"
    script_src = _build_remote_drive_save_script(
        remote=remote,
        rel_drive=rel_drive,
        src=clean_src,
        excludes=excludes,
        deny_globs=list(policy.drive_deny_globs),
        status_path=status_path,
        run_dir=run_dir,
        preserve_existing=preserve_existing,
        rclone_bin=_runtime_rclone_bin,
    )
    st_obj = _launch_detached_vm_script(
        cfg, ctx, client, http, session,
        script_src=script_src,
        run_dir=run_dir,
        status_path=status_path,
        label="drive_save",
        timeout=max(60.0, float(timeout) - (time.monotonic() - t_host)),
        extra_secrets=extra_secrets,
        abort_cb=abort_cb,
    )

    host_s = max(0.001, time.monotonic() - t_host)
    return {
        "ok": True,
        "via": "data_drive",
        "remote": remote,
        "drive_path": rel_drive,
        "session": session,
        "src": clean_src,
        "rclone_version": boot_info.get("version"),
        "files": int(st_obj.get("files") or 0),
        "bytes": int(st_obj.get("bytes") or 0),
        "seconds": round(host_s, 3),
        "mb_per_s": float(st_obj.get("mb_per_s") or 0.0),
        "checksum": True,
        "overwrite": bool(overwrite),
    }


# ---------------------------------------------------------------------------- `drive-pull` (Drive -> PC RAM -> SSH server)

_SSH_FRAMED_BOOTSTRAP_PY = (
    "import struct,sys;b=sys.stdin.buffer;"
    "h=b.read(4);assert len(h)==4;"
    "n=struct.unpack('>I',h)[0];"
    "c=bytearray()\n"
    "while len(c)<n:\n"
    " p=b.read(n-len(c));assert p;c.extend(p)\n"
    "exec(compile(c.decode('utf-8'),'<wf_dpull>','exec'),{'__name__':'__main__'})"
)


def _build_ssh_framed_bootstrap_cmd() -> str:
    """Short SSH shell command launching our 4-byte length-prefixed stdin receiver via `_REMOTE_PY_CANDIDATES`."""
    from .colab import _REMOTE_PY_CANDIDATES

    return (
        'py=""; for c in ' + " ".join(_REMOTE_PY_CANDIDATES) + '; do '
        'p="$(command -v "$c" 2>/dev/null || true)"; '
        'if [ -n "$p" ] && [ -f "$p" ] && [ -x "$p" ]; then py="$p"; break; fi; '
        'done; '
        '[ -n "$py" ] || { echo "python3 not found on remote host" >&2; exit 127; }; '
        f'exec "$py" -I -c {shlex.quote(_SSH_FRAMED_BOOTSTRAP_PY)}'
    )


def _build_server_dpull_tar_receiver(
    *,
    canonical_dst: str,
    expect_size: int,
    expect_md5: str,
    overwrite: bool,
    nonce: str,
    allowed_rel_regexes: Optional[list[str]] = None,
) -> str:
    from .colab import SAFE_EXTRACT_STREAM_PY

    cfg_lit = json.dumps(
        {
            "dst": canonical_dst.rstrip("/") or "/",
            "expect_size": int(expect_size),
            "expect_md5": expect_md5.lower(),
            "overwrite": bool(overwrite),
            "nonce": nonce,
            "allowed_rel_regexes": allowed_rel_regexes,
        },
        ensure_ascii=True,
    )
    return (
        "import contextlib, hashlib, json, math, os, re, shutil, sys\n\n"
        + SAFE_EXTRACT_STREAM_PY
        + "\n\n"
        f"CFG = json.loads({cfg_lit!r})\n"
        "class _Md5Stream:\n"
        "    def __init__(self, raw):\n"
        "        self._raw = raw\n"
        "        self.h = hashlib.md5()\n"
        "        self.n = 0\n"
        "    def read(self, k=-1):\n"
        "        b = self._raw.read(k if (k is not None and k >= 0) else 262144)\n"
        "        if b:\n"
        "            self.h.update(b)\n"
        "            self.n += len(b)\n"
        "        return b\n"
        "    def drain(self):\n"
        "        while self.read(262144):\n"
        "            pass\n\n"
        "dst = CFG['dst']\n"
        "os.makedirs(dst, exist_ok=True)\n"
        "du = shutil.disk_usage(dst)\n"
        "need = int(math.ceil(CFG['expect_size'] * 1.10))\n"
        "if du.free < need:\n"
        "    print(f'WF_ERR=insufficient_disk:free={du.free},need={need}')\n"
        "    sys.exit(7)\n"
        "stage_dir = os.path.join(dst, f\".wf_dpull_stage_{CFG['nonce']}\")\n"
        "bak_dir = os.path.join(dst, f\".wf_dpull_bak_{CFG['nonce']}\")\n"
        "os.makedirs(stage_dir, mode=0o700, exist_ok=False)\n"
        "moved_baks = []\n"
        "moved_final = []\n"
        "extracted_rels = []\n"
        "restore_failed = False\n"
        "try:\n"
        "    st = _Md5Stream(sys.stdin.buffer)\n"
        "    files_out, _, _ = safe_extract_tar_stream(\n"
        "        st, stage_dir, expect_base=None, allow_symlinks=False, tar_mode='r|',\n"
        "        on_file=lambda rp, _n: extracted_rels.append(rp),\n"
        "    )\n"
        "    st.drain()\n"
        "    got_md5 = st.h.hexdigest().lower()\n"
        "    got_n = int(st.n)\n"
        "    print(f'WF_MD5={got_md5}')\n"
        "    print(f'WF_BYTES={got_n}')\n"
        "    print(f'WF_FILES={files_out}')\n"
        "    if CFG['expect_size'] > 0 and got_n != CFG['expect_size']:\n"
        "        print('WF_ERR=size_mismatch')\n"
        "        sys.exit(4)\n"
        "    if got_md5 != CFG['expect_md5']:\n"
        "        print('WF_ERR=md5_mismatch')\n"
        "        sys.exit(4)\n"
        "    if CFG['allowed_rel_regexes'] is not None:\n"
        "        rxs = [re.compile(p) for p in CFG['allowed_rel_regexes']]\n"
        "        for rp in extracted_rels:\n"
        "            full_p = (dst.rstrip('/') + '/' + rp.lstrip('/'))\n"
        "            if not any(rx.match(full_p) for rx in rxs):\n"
        "                print(f'WF_ERR=scope_member_refused:{rp}')\n"
        "                sys.exit(6)\n"
        "    top_items = sorted(os.listdir(stage_dir))\n"
        "    print('WF_TOP=' + json.dumps(top_items))\n"
        "    for nm in top_items:\n"
        "        tgt = os.path.join(dst, nm)\n"
        "        if (os.path.exists(tgt) or os.path.islink(tgt)) and not CFG['overwrite']:\n"
        "            print(f'WF_ERR=destination_exists:{nm}')\n"
        "            sys.exit(6)\n"
        "    if CFG['overwrite']:\n"
        "        os.makedirs(bak_dir, mode=0o700, exist_ok=True)\n"
        "    for nm in top_items:\n"
        "        src_i = os.path.join(stage_dir, nm)\n"
        "        tgt_i = os.path.join(dst, nm)\n"
        "        if os.path.exists(tgt_i) or os.path.islink(tgt_i):\n"
        "            bk_i = os.path.join(bak_dir, nm)\n"
        "            os.replace(tgt_i, bk_i)\n"
        "            moved_baks.append((bk_i, tgt_i))\n"
        "        os.replace(src_i, tgt_i)\n"
        "        moved_final.append(tgt_i)\n"
        "    if os.path.isdir(bak_dir):\n"
        "        shutil.rmtree(bak_dir, ignore_errors=True)\n"
        "except BaseException:\n"
        "    for tp in moved_final:\n"
        "        with contextlib.suppress(OSError):\n"
        "            if os.path.isdir(tp) and not os.path.islink(tp):\n"
        "                shutil.rmtree(tp, ignore_errors=True)\n"
        "            elif os.path.exists(tp) or os.path.islink(tp):\n"
        "                os.unlink(tp)\n"
        "    for bk_i, tgt_i in moved_baks:\n"
        "        try:\n"
        "            os.replace(bk_i, tgt_i)\n"
        "        except OSError:\n"
        "            restore_failed = True\n"
        "    if restore_failed:\n"
        "        print(f'WF_BAK={bak_dir}')\n"
        "    raise\n"
        "finally:\n"
        "    shutil.rmtree(stage_dir, ignore_errors=True)\n"
        "    if not restore_failed and os.path.isdir(bak_dir):\n"
        "        shutil.rmtree(bak_dir, ignore_errors=True)\n"
    )


def _build_server_dpull_framed_files_receiver(
    *,
    canonical_dst: str,
    total_bytes: int,
    overwrite: bool,
    nonce: str,
) -> str:
    """Framed multi-file (or single non-tar file) receiver: [u32 path_len][path][u64 size][32B md5]([u32 chunk][data])*[u32 0][u8 ok]."""
    cfg_lit = json.dumps(
        {
            "dst": canonical_dst.rstrip("/") or "/",
            "total_bytes": int(total_bytes),
            "overwrite": bool(overwrite),
            "nonce": nonce,
        },
        ensure_ascii=True,
    )
    return (
        "import contextlib, hashlib, json, math, os, shutil, struct, sys\n\n"
        f"CFG = json.loads({cfg_lit!r})\n"
        "b = sys.stdin.buffer\n"
        "def _read_exact(n):\n"
        "    out = bytearray()\n"
        "    while len(out) < n:\n"
        "        p = b.read(n - len(out))\n"
        "        if not p:\n"
        "            raise EOFError('unexpected_eof_in_framed_stream')\n"
        "        out.extend(p)\n"
        "    return bytes(out)\n\n"
        "dst = CFG['dst']\n"
        "os.makedirs(dst, exist_ok=True)\n"
        "du = shutil.disk_usage(dst)\n"
        "need = int(math.ceil(CFG['total_bytes'] * 1.10))\n"
        "if du.free < need:\n"
        "    print(f'WF_ERR=insufficient_disk:free={du.free},need={need}')\n"
        "    sys.exit(7)\n"
        "stage_dir = os.path.join(dst, f\".wf_dpull_stage_{CFG['nonce']}\")\n"
        "bak_dir = os.path.join(dst, f\".wf_dpull_bak_{CFG['nonce']}\")\n"
        "os.makedirs(stage_dir, mode=0o700, exist_ok=False)\n"
        "stage_real = os.path.realpath(stage_dir)\n"
        "dst_real = os.path.realpath(dst)\n"
        "moved_baks = []\n"
        "moved_final = []\n"
        "files_recv = []\n"
        "tot_recv = 0\n"
        "restore_failed = False\n"
        "def _check_safe_dst_parents(rel_path):\n"
        "    cur = dst_real\n"
        "    for seg in rel_path.split('/')[:-1]:\n"
        "        cur = os.path.join(cur, seg)\n"
        "        if os.path.islink(cur):\n"
        "            print(f'WF_ERR=symlink_parent_escape:{rel_path}')\n"
        "            sys.exit(6)\n"
        "        if os.path.exists(cur):\n"
        "            rc = os.path.realpath(cur)\n"
        "            if rc != dst_real and not rc.startswith(dst_real + os.sep):\n"
        "                print(f'WF_ERR=symlink_parent_escape:{rel_path}')\n"
        "                sys.exit(6)\n"
        "try:\n"
        "    while True:\n"
        "        plen = struct.unpack('>I', _read_exact(4))[0]\n"
        "        if plen == 0:\n"
        "            break\n"
        "        if plen > 4096:\n"
        "            raise RuntimeError('unsafe_relpath_len')\n"
        "        rel = _read_exact(plen).decode('utf-8')\n"
        "        if rel.startswith('/') or any(seg in ('', '.', '..') for seg in rel.split('/')) or any(ord(c) < 32 or ord(c) == 127 for c in rel):\n"
        "            raise RuntimeError('unsafe_relpath')\n"
        "        exp_sz = struct.unpack('>Q', _read_exact(8))[0]\n"
        "        exp_md5_raw = _read_exact(32).decode('ascii')\n"
        "        exp_md5 = '' if exp_md5_raw == ('0' * 32) else exp_md5_raw.lower()\n"
        "        out_p = os.path.join(stage_real, *rel.split('/'))\n"
        "        out_real = os.path.realpath(os.path.dirname(out_p))\n"
        "        if out_real != stage_real and not out_real.startswith(stage_real + os.sep):\n"
        "            raise RuntimeError('stage_escape')\n"
        "        os.makedirs(os.path.dirname(out_p), exist_ok=True)\n"
        "        hm = hashlib.md5()\n"
        "        got_sz = 0\n"
        "        with open(out_p, 'wb') as fh:\n"
        "            while True:\n"
        "                clen = struct.unpack('>I', _read_exact(4))[0]\n"
        "                if clen == 0:\n"
        "                    break\n"
        "                chunk = _read_exact(clen)\n"
        "                hm.update(chunk)\n"
        "                fh.write(chunk)\n"
        "                got_sz += clen\n"
        "        ok_flag = _read_exact(1)[0]\n"
        "        if ok_flag != 1:\n"
        "            print(f'WF_ERR=sender_aborted:{rel}')\n"
        "            sys.exit(4)\n"
        "        got_md5 = hm.hexdigest().lower()\n"
        "        if exp_sz > 0 and got_sz != exp_sz:\n"
        "            print(f'WF_ERR=size_mismatch:{rel}')\n"
        "            sys.exit(4)\n"
        "        if exp_md5 and got_md5 != exp_md5:\n"
        "            print(f'WF_ERR=md5_mismatch:{rel}')\n"
        "            sys.exit(4)\n"
        "        files_recv.append({'rel': rel, 'bytes': got_sz, 'md5': got_md5})\n"
        "        tot_recv += got_sz\n"
        "    # Check overwrite collisions & parent symlink containment BEFORE swapping.\n"
        "    for fr in files_recv:\n"
        "        _check_safe_dst_parents(fr['rel'])\n"
        "        tgt = os.path.join(dst_real, *fr['rel'].split('/'))\n"
        "        if (os.path.exists(tgt) or os.path.islink(tgt)) and not CFG['overwrite']:\n"
        "            print(f\"WF_ERR=destination_exists:{fr['rel']}\")\n"
        "            sys.exit(6)\n"
        "    if CFG['overwrite']:\n"
        "        os.makedirs(bak_dir, mode=0o700, exist_ok=True)\n"
        "    for idx, fr in enumerate(files_recv):\n"
        "        _check_safe_dst_parents(fr['rel'])\n"
        "        src_f = os.path.join(stage_real, *fr['rel'].split('/'))\n"
        "        tgt_f = os.path.join(dst_real, *fr['rel'].split('/'))\n"
        "        tgt_parent = os.path.dirname(tgt_f)\n"
        "        os.makedirs(tgt_parent, exist_ok=True)\n"
        "        rp_par = os.path.realpath(tgt_parent)\n"
        "        if rp_par != dst_real and not rp_par.startswith(dst_real + os.sep):\n"
        "            print(f\"WF_ERR=symlink_parent_escape:{fr['rel']}\")\n"
        "            sys.exit(6)\n"
        "        if os.path.exists(tgt_f) or os.path.islink(tgt_f):\n"
        "            bk_f = os.path.join(bak_dir, f'b_{idx}')\n"
        "            os.replace(tgt_f, bk_f)\n"
        "            moved_baks.append((bk_f, tgt_f))\n"
        "        os.replace(src_f, tgt_f)\n"
        "        moved_final.append(tgt_f)\n"
        "    if os.path.isdir(bak_dir):\n"
        "        shutil.rmtree(bak_dir, ignore_errors=True)\n"
        "    print(f'WF_BYTES={tot_recv}')\n"
        "    print(f'WF_FILES={len(files_recv)}')\n"
        "    if len(files_recv) == 1:\n"
        "        print(f\"WF_MD5={files_recv[0]['md5']}\")\n"
        "except BaseException:\n"
        "    for tp in moved_final:\n"
        "        with contextlib.suppress(OSError):\n"
        "            if os.path.exists(tp) or os.path.islink(tp):\n"
        "                os.unlink(tp)\n"
        "    for bk_f, tgt_f in moved_baks:\n"
        "        try:\n"
        "            os.replace(bk_f, tgt_f)\n"
        "        except OSError:\n"
        "            restore_failed = True\n"
        "    if restore_failed:\n"
        "        print(f'WF_BAK={bak_dir}')\n"
        "    raise\n"
        "finally:\n"
        "    shutil.rmtree(stage_dir, ignore_errors=True)\n"
        "    if not restore_failed and os.path.isdir(bak_dir):\n"
        "        shutil.rmtree(bak_dir, ignore_errors=True)\n"
    )


_FORBIDDEN_PULL_SYSTEM_TREES: tuple[str, ...] = (
    "/etc", "/boot", "/dev", "/proc", "/sys", "/bin", "/sbin", "/lib", "/lib64", "/usr", "/root", "/var", "/opt",
)


def _check_coordinator_dst_safe(host: str, canonical_dst: str, remote_home: Optional[str]) -> None:
    from .colab import ColabPolicyError, check_push_path_allowed

    norm = posixpath.normpath(canonical_dst.rstrip("/") or "/")
    if norm in _FORBIDDEN_PULL_SYSTEM_ROOTS or any(
        norm == t or norm.startswith(t + "/") for t in _FORBIDDEN_PULL_SYSTEM_TREES
    ):
        raise ColabPolicyError(
            f"Refused `drive-pull` destination '{host}:{canonical_dst}': cannot write into system path '{norm}'."
        )
    if remote_home:
        rh = posixpath.normpath(remote_home.rstrip("/") or "/")
        if norm == rh:
            raise ColabPolicyError(
                f"Refused `drive-pull` destination '{host}:{canonical_dst}': pass a subdirectory under $HOME, not $HOME itself."
            )
    # Refuse writing directly into sensitive credential directories (e.g. ~/.ssh, ~/.config/rclone, ~/.aws).
    check_push_path_allowed(norm)


def drive_pull_to_server(
    config: WorkfusionConfig,
    ctx: Any,
    *,
    drive_path: str,
    host: str,
    dst: str,
    overwrite: bool = False,
    timeout: float = 1800.0,
    ssh_builder: Optional[Callable[[str, str], list[str]]] = None,
    abort_cb: Optional[Callable[[], bool]] = None,
    _spec_override: Optional[dict[str, Any]] = None,
    _policy_override: Optional[Any] = None,
) -> dict[str, Any]:
    """Stream `<remote>:<drive_path>` -> PC RAM (zero PC disk) -> `<host>:<dst>` with MD5 verification."""
    from .colab import (
        MAX_CLI_STDERR_BYTES,
        MAX_CLI_STDOUT_BYTES,
        _NO_WINDOW,
        ColabError,
        ColabPolicyError,
        _check_pull_write_scope,
        _drain_bounded,
        _parse_kv_lines,
        _remote_python_exec,
        _suppress_wer_dialogs,
        _validate_ssh_host_for_transfer,
        default_ssh_cmd,
        load_effective_policy,
        sanitize_diagnostic,
        validate_server_path,
    )
    from .colab_relay import submit_relay_drive_pull

    _suppress_wer_dialogs()
    if ssh_builder is None:
        relay_jdir = _require_worker_relay_for_drive_op(ctx, "drive_pull")
        if relay_jdir is not None:
            return submit_relay_drive_pull(
                relay_jdir,
                drive_path=drive_path,
                host=host,
                dst=dst,
                overwrite=bool(overwrite),
                timeout=float(timeout),
            )

    cfg = dataclasses.replace(config, state_dir=ctx.state_dir) if ctx.state_dir != config.state_dir else config
    spec = _spec_override if _spec_override is not None else (
        read_json(ctx.job_dir / "spec.json", default=None) if getattr(ctx, "job_dir", None) else None
    )
    policy = _policy_override if _policy_override is not None else load_effective_policy(cfg, ctx, spec)
    remote = _require_data_drive_remote(cfg, policy)
    rel_drive = normalize_drive_path(drive_path, remote=remote, allow_root=False, label="--drive")
    canon_host = _validate_ssh_host_for_transfer(host, policy, spec)
    clean_dst = validate_server_path(dst, label="dst")

    # Enforce write_scope strictly whenever job-scoped (worker via relay OR coordinator with --job-id).
    has_job_scope = getattr(ctx, "job_id", None) is not None
    if has_job_scope:
        if not isinstance(spec, dict):
            raise ColabPolicyError(f"spec.json missing or invalid for job '{ctx.job_id}'.")
        _check_pull_write_scope(canon_host, clean_dst, spec)

    t0 = time.monotonic()
    deadline = t0 + max(30.0, float(timeout))
    build_ssh = ssh_builder or default_ssh_cmd
    # Canonicalize `dst` on server before moving any bytes.
    canon_py = (
        "import os, sys\n"
        "p = os.path.expanduser(sys.argv[1])\n"
        "print('WF_REAL=' + os.path.realpath(p))\n"
        "print('WF_HOME=' + os.path.expanduser('~'))\n"
    )
    rc_c, out_c, err_c = _remote_python_exec(
        canon_host, canon_py, [clean_dst], ssh_builder=build_ssh,
        timeout=max(5.0, min(30.0, deadline - time.monotonic())),
    )
    kv_c = _parse_kv_lines(out_c)
    if rc_c != 0 or "WF_REAL" not in kv_c:
        raise ColabError(
            f"Could not canonicalize drive-pull destination on {canon_host}:{clean_dst}: "
            f"{sanitize_diagnostic(err_c or out_c, limit=180)}"
        )
    canonical_dst = kv_c["WF_REAL"]
    remote_home = kv_c.get("WF_HOME")
    scope_entries: list[Any] = []
    if has_job_scope:
        assert isinstance(spec, dict)
        scope_entries = _check_pull_write_scope(
            canon_host, clean_dst, spec, canonical_dst=canonical_dst, remote_home=remote_home
        )
    else:
        _check_coordinator_dst_safe(canon_host, canonical_dst, remote_home)

    meta = inspect_drive_target(
        cfg, policy, remote, rel_drive, timeout=max(5.0, min(60.0, deadline - time.monotonic()))
    )
    kind = str(meta["kind"])
    nonce = uuid.uuid4().hex[:12]

    _assert_rclone_safe_env(cfg, policy)
    ssh_cmd = _build_ssh_framed_bootstrap_cmd()
    ssh_argv = build_ssh(canon_host, ssh_cmd)
    rclone_env = _build_rclone_env(cfg, policy)
    rclone_base = _resolve_rclone_argv(cfg, policy) + ["--ask-password=false"]

    # Helper to launch the single SSH receiver with length-prefixed script.
    def _start_ssh_receiver(receiver_script: str) -> tuple[subprocess.Popen[bytes], KillOnCloseJob, list[bytes], list[bytes], threading.Thread, threading.Thread]:
        sb = receiver_script.encode("utf-8")
        sjob = KillOnCloseJob()
        sproc = subprocess.Popen(
            ssh_argv,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            creationflags=_NO_WINDOW if os.name == "nt" else 0,
        )
        sjob.assign(sproc.pid)
        assert sproc.stdin is not None and sproc.stdout is not None and sproc.stderr is not None
        out_h: list[bytes] = []
        err_h: list[bytes] = []
        t_o = threading.Thread(target=_drain_bounded, args=(sproc.stdout, MAX_CLI_STDOUT_BYTES, out_h, [False]), daemon=True)
        t_e = threading.Thread(target=_drain_bounded, args=(sproc.stderr, MAX_CLI_STDERR_BYTES, err_h, [False]), daemon=True)
        t_o.start()
        t_e.start()
        sproc.stdin.write(struct.pack(">I", len(sb)))
        sproc.stdin.write(sb)
        sproc.stdin.flush()
        return sproc, sjob, out_h, err_h, t_o, t_e

    def _finish_ssh_receiver(
        sproc: subprocess.Popen[bytes],
        sjob: KillOnCloseJob,
        out_h: list[bytes],
        err_h: list[bytes],
        t_o: threading.Thread,
        t_e: threading.Thread,
    ) -> tuple[int, dict[str, str], str, str]:
        try:
            if sproc.stdin is not None:
                with contextlib.suppress(OSError):
                    sproc.stdin.flush()
                with contextlib.suppress(OSError):
                    sproc.stdin.close()
            rem = max(10.0, deadline - time.monotonic())
            sproc.wait(timeout=rem)
            t_o.join(timeout=3.0)
            t_e.join(timeout=3.0)
            out_s = (out_h[0] if out_h else b"").decode("utf-8", "replace")
            err_s = (err_h[0] if err_h else b"").decode("utf-8", "replace")
            return int(sproc.returncode or 0), _parse_kv_lines(out_s), out_s, err_s
        finally:
            if sproc.poll() is None:
                sjob.terminate()
                kill_process_tree(sproc.pid)
                with contextlib.suppress(subprocess.TimeoutExpired):
                    sproc.wait(timeout=3.0)
            sjob.close()
            if t_o.is_alive():
                t_o.join(timeout=1.0)
            if t_e.is_alive():
                t_e.join(timeout=1.0)

    # Case A: Single `.tar` file -> stream `rclone cat` raw bytes directly into server tar extractor!
    if kind == "tar":
        from .colab import _glob_pattern_to_regex

        expect_size = int(meta["size"])
        expect_md5 = str(meta["md5"]).lower()
        allowed_rxs: Optional[list[str]] = None
        if has_job_scope and any(getattr(e, "is_glob", False) for e in scope_entries):
            rxs_list: list[str] = []
            for e in scope_entries:
                if getattr(e, "host", "") != canon_host.lower():
                    continue
                if getattr(e, "root", "") == "/":
                    pat = "/" + "/".join(getattr(e, "segments", ()))
                    if getattr(e, "is_glob", False):
                        rxs_list.append(_glob_pattern_to_regex(pat, case_insensitive=False).pattern)
                    else:
                        rxs_list.append(r"^" + re.escape(pat.rstrip("/")) + r"(?:/.*)?$")
            allowed_rxs = rxs_list
        receiver_py = _build_server_dpull_tar_receiver(
            canonical_dst=canonical_dst,
            expect_size=expect_size,
            expect_md5=expect_md5,
            overwrite=bool(overwrite),
            nonce=nonce,
            allowed_rel_regexes=allowed_rxs,
        )
        sproc, sjob, s_out_h, s_err_h, t_so, t_se = _start_ssh_receiver(receiver_py)
        rjob = KillOnCloseJob()
        rproc: Optional[subprocess.Popen[bytes]] = None
        r_err_h: list[bytes] = []
        t_re: Optional[threading.Thread] = None
        pc_md5 = hashlib.md5()
        bytes_pc = 0
        pipe_broken = False
        try:
            rcmd = rclone_base + ["cat", "--drive-stop-on-download-limit", f"{remote}:{rel_drive}"]
            rproc = subprocess.Popen(
                rcmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=rclone_env,
                creationflags=_NO_WINDOW if os.name == "nt" else 0,
            )
            rjob.assign(rproc.pid)
            assert rproc.stdout is not None and rproc.stderr is not None and sproc.stdin is not None
            t_re = threading.Thread(target=_drain_bounded, args=(rproc.stderr, MAX_CLI_STDERR_BYTES, r_err_h, [False]), daemon=True)
            t_re.start()
            while True:
                if abort_cb and abort_cb():
                    raise ColabError("drive-pull aborted.")
                if time.monotonic() > deadline:
                    raise ColabError(f"drive-pull timed out after {timeout:.0f}s.")
                buf = rproc.stdout.read(65536)
                if not buf:
                    break
                pc_md5.update(buf)
                bytes_pc += len(buf)
                try:
                    sproc.stdin.write(buf)
                except OSError:
                    # Receiver exited early (e.g. insufficient_disk, unsafe tar member, or Windows EINVAL on dead pipe):
                    # terminate rclone immediately so we never hang on a full stdout pipe waiting for rproc.wait()!
                    pipe_broken = True
                    rjob.terminate()
                    kill_process_tree(rproc.pid)
                    break
            if pipe_broken:
                with contextlib.suppress(subprocess.TimeoutExpired):
                    rproc.wait(timeout=5.0)
            else:
                rproc.wait(timeout=max(10.0, deadline - time.monotonic()))
            t_re.join(timeout=2.0)
            rc_r = int(rproc.returncode or 0)
            r_err_s = (r_err_h[0] if r_err_h else b"").decode("utf-8", "replace")
            rc_s, kv_s, out_s, err_s = _finish_ssh_receiver(sproc, sjob, s_out_h, s_err_h, t_so, t_se)
        except BaseException:
            if sproc.poll() is None:
                sjob.terminate()
                kill_process_tree(sproc.pid)
            sjob.close()
            raise
        finally:
            if rproc is not None and rproc.poll() is None:
                rjob.terminate()
                kill_process_tree(rproc.pid)
                with contextlib.suppress(subprocess.TimeoutExpired):
                    rproc.wait(timeout=3.0)
            rjob.close()
            if t_re is not None and t_re.is_alive():
                t_re.join(timeout=1.0)

        err_tag = kv_s.get("WF_ERR") or ""
        if err_tag.startswith("scope_member_refused"):
            raise ColabPolicyError(
                f"drive-pull archive member refused by job write_scope on {canon_host}:{canonical_dst} ({err_tag})."
            )
        if err_tag.startswith("destination_exists"):
            raise ColabPolicyError(
                f"drive-pull destination already exists on {canon_host}:{canonical_dst} ({err_tag}); pass --overwrite to replace."
            )
        if err_tag.startswith("insufficient_disk"):
            raise ColabError(f"Insufficient disk space on {canon_host}:{canonical_dst}: {err_tag}")
        if pipe_broken and rc_s != 0:
            why = err_tag or sanitize_diagnostic(err_s or out_s, limit=200)
            raise ColabError(f"drive-pull server-side tar extract/verify failed on {canon_host}: {why}")
        if rc_r != 0:
            raise ColabError(_format_rclone_err(f"rclone cat failed for '{remote}:{rel_drive}'", rc_r, r_err_s, remote))
        md5_pc_hex = pc_md5.hexdigest().lower()
        if md5_pc_hex != expect_md5:
            raise ColabError(f"drive-pull PC-side MD5 mismatch: expected {expect_md5}, got {md5_pc_hex}.")
        if rc_s != 0 or kv_s.get("WF_MD5", "").lower() != expect_md5:
            why = err_tag or sanitize_diagnostic(err_s or out_s, limit=200)
            raise ColabError(f"drive-pull server-side tar extract/verify failed on {canon_host}: {why}")
        elapsed = max(0.001, time.monotonic() - t0)
        return {
            "ok": True,
            "direction": "drive-pull",
            "remote": remote,
            "drive_path": rel_drive,
            "kind": "tar",
            "host": canon_host,
            "dst": canonical_dst,
            "files": int(kv_s.get("WF_FILES") or 0),
            "bytes": bytes_pc,
            "seconds": round(elapsed, 3),
            "mb_per_s": round((bytes_pc / 1_000_000.0) / elapsed, 3),
            "md5": expect_md5,
            "md5_ok": True,
            "pc_disk_bytes": 0,
        }

    # Case B (single non-tar file) or Case C (folder) -> framed multi-file stream over ONE SSH session!
    file_entries: list[dict[str, Any]] = []
    if kind == "file":
        file_entries.append({
            "rel": str(meta["name"]),
            "drive_rel": rel_drive,
            "size": int(meta["size"]),
            "md5": meta.get("md5"),
        })
    else:
        rc_rf, out_rf, err_rf = _run_rclone(
            ["lsjson", "-R", "--files-only", "--hash", f"{remote}:{rel_drive}"],
            config=cfg, policy=policy, timeout=max(5.0, min(90.0, deadline - time.monotonic())),
        )
        if rc_rf != 0:
            raise ColabError(_format_rclone_err(f"rclone lsjson -R failed on '{remote}:{rel_drive}'", rc_rf, err_rf, remote))
        try:
            ritems = json.loads(out_rf)
        except ValueError:
            raise ColabError(f"rclone lsjson -R returned malformed JSON for '{remote}:{rel_drive}'.") from None
        seen_rel: set[str] = set()
        dupes_r: list[str] = []
        for it in ritems if isinstance(ritems, list) else ():
            if not isinstance(it, dict) or it.get("IsDir"):
                continue
            if _is_google_doc_mime(it.get("MimeType")):
                raise ColabPolicyError(
                    f"Folder '{remote}:{rel_drive}' contains native Google Docs/Workspace item '{it.get('Path')}'."
                )
            rp = str(it.get("Path") or it.get("Name") or "").replace("\\", "/").strip("/")
            if not rp or rp.startswith("/") or any(seg in ("", ".", "..") for seg in rp.split("/")) or _CTRL_RE.search(rp):
                raise ColabPolicyError(f"Unsafe relative path in Drive folder: {rp!r}")
            if rp in seen_rel:
                dupes_r.append(rp)
                continue
            seen_rel.add(rp)
            hashes = it.get("Hashes") if isinstance(it.get("Hashes"), dict) else {}
            md5 = str(hashes.get("md5") or hashes.get("MD5") or "").strip().lower() or None
            if md5 is not None and not _MD5_HEX_RE.match(md5):
                md5 = None
            file_entries.append({
                "rel": rp,
                "drive_rel": f"{rel_drive}/{rp}",
                "size": max(0, int(it.get("Size") or 0)),
                "md5": md5,
            })
        if dupes_r:
            raise ColabError(
                f"Duplicate relative paths in Drive folder '{remote}:{rel_drive}': {', '.join(dupes_r[:10])}. "
                f"Run `rclone dedupe {remote}:{rel_drive}` first."
            )
        if not file_entries:
            raise ColabError(f"Drive folder '{remote}:{rel_drive}' contains no files.")
        file_entries.sort(key=lambda x: x["rel"])

    # Per-member write_scope check (enforces glob write_scope before transferring!).
    if has_job_scope:
        assert isinstance(spec, dict)
        _check_pull_write_scope(
            canon_host,
            clean_dst,
            spec,
            canonical_dst=canonical_dst,
            remote_home=remote_home,
            member_relpaths=[fe["rel"] for fe in file_entries],
        )

    total_expected = sum(int(fe["size"]) for fe in file_entries)
    receiver_py = _build_server_dpull_framed_files_receiver(
        canonical_dst=canonical_dst,
        total_bytes=total_expected,
        overwrite=bool(overwrite),
        nonce=nonce,
    )
    sproc, sjob, s_out_h, s_err_h, t_so, t_se = _start_ssh_receiver(receiver_py)
    bytes_pc_total = 0
    file_reports: list[dict[str, Any]] = []
    send_error: Optional[str] = None
    pipe_broken_f = False
    try:
        assert sproc.stdin is not None
        for fe in file_entries:
            if abort_cb and abort_cb():
                raise ColabError("drive-pull aborted.")
            if time.monotonic() > deadline:
                raise ColabError(f"drive-pull timed out after {timeout:.0f}s.")
            rel_b = fe["rel"].encode("utf-8")
            md5_expect = fe["md5"] or ""
            md5_hdr = (md5_expect.encode("ascii") if len(md5_expect) == 32 else (b"0" * 32))
            try:
                sproc.stdin.write(struct.pack(">I", len(rel_b)) + rel_b + struct.pack(">Q", int(fe["size"])) + md5_hdr)
            except OSError:
                pipe_broken_f = True
                break

            rjob = KillOnCloseJob()
            rproc: Optional[subprocess.Popen[bytes]] = None
            r_err_h: list[bytes] = []
            t_re: Optional[threading.Thread] = None
            f_md5 = hashlib.md5()
            f_bytes = 0
            file_ok = False
            try:
                rcmd = rclone_base + ["cat", "--drive-stop-on-download-limit", f"{remote}:{fe['drive_rel']}"]
                rproc = subprocess.Popen(
                    rcmd,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    env=rclone_env,
                    creationflags=_NO_WINDOW if os.name == "nt" else 0,
                )
                rjob.assign(rproc.pid)
                assert rproc.stdout is not None and rproc.stderr is not None
                t_re = threading.Thread(target=_drain_bounded, args=(rproc.stderr, MAX_CLI_STDERR_BYTES, r_err_h, [False]), daemon=True)
                t_re.start()
                while True:
                    buf = rproc.stdout.read(65536)
                    if not buf:
                        break
                    f_md5.update(buf)
                    f_bytes += len(buf)
                    sproc.stdin.write(struct.pack(">I", len(buf)))
                    sproc.stdin.write(buf)
                rproc.wait(timeout=max(10.0, deadline - time.monotonic()))
                t_re.join(timeout=2.0)
                rc_r = int(rproc.returncode or 0)
                r_err_s = (r_err_h[0] if r_err_h else b"").decode("utf-8", "replace")
                got_hex = f_md5.hexdigest().lower()
                if rc_r != 0:
                    send_error = _format_rclone_err(f"rclone cat failed for '{remote}:{fe['drive_rel']}'", rc_r, r_err_s, remote)
                elif md5_expect and got_hex != md5_expect:
                    send_error = f"drive-pull PC-side MD5 mismatch on '{fe['rel']}': expected {md5_expect}, got {got_hex}."
                else:
                    file_ok = True
                # End-of-file chunk sentinel + ok_flag byte.
                sproc.stdin.write(struct.pack(">IB", 0, 1 if file_ok else 0))
                sproc.stdin.flush()
            except OSError:
                pipe_broken_f = True
                if rproc is not None and rproc.poll() is None:
                    rjob.terminate()
                    kill_process_tree(rproc.pid)
                break
            finally:
                if rproc is not None and rproc.poll() is None:
                    rjob.terminate()
                    kill_process_tree(rproc.pid)
                    with contextlib.suppress(subprocess.TimeoutExpired):
                        rproc.wait(timeout=3.0)
                rjob.close()
                if t_re is not None and t_re.is_alive():
                    t_re.join(timeout=1.0)
            if not file_ok:
                break
            bytes_pc_total += f_bytes
            file_reports.append({"rel": fe["rel"], "bytes": f_bytes, "md5": f_md5.hexdigest().lower()})

        if send_error is None and not pipe_broken_f:
            with contextlib.suppress(OSError):
                sproc.stdin.write(struct.pack(">I", 0))
                sproc.stdin.flush()
        rc_s, kv_s, out_s, err_s = _finish_ssh_receiver(sproc, sjob, s_out_h, s_err_h, t_so, t_se)
    except BaseException:
        if sproc.poll() is None:
            sjob.terminate()
            kill_process_tree(sproc.pid)
        sjob.close()
        raise

    err_tag = kv_s.get("WF_ERR") or ""
    if err_tag.startswith("destination_exists"):
        raise ColabPolicyError(
            f"drive-pull destination already exists on {canon_host}:{canonical_dst} ({err_tag}); pass --overwrite to replace."
        )
    if err_tag.startswith("symlink_parent_escape"):
        raise ColabPolicyError(
            f"drive-pull refused symlink parent escape inside {canon_host}:{canonical_dst} ({err_tag})."
        )
    if err_tag.startswith("insufficient_disk"):
        raise ColabError(f"Insufficient disk space on {canon_host}:{canonical_dst}: {err_tag}")
    if send_error is not None and not (pipe_broken_f and err_tag):
        raise ColabError(send_error)
    if rc_s != 0:
        why = err_tag or sanitize_diagnostic(err_s or out_s, limit=200)
        raise ColabError(f"drive-pull server receive/verify failed on {canon_host}: {why}")

    elapsed = max(0.001, time.monotonic() - t0)
    out_res: dict[str, Any] = {
        "ok": True,
        "direction": "drive-pull",
        "remote": remote,
        "drive_path": rel_drive,
        "kind": kind,
        "host": canon_host,
        "dst": canonical_dst,
        "files": len(file_reports),
        "bytes": bytes_pc_total,
        "seconds": round(elapsed, 3),
        "mb_per_s": round((bytes_pc_total / 1_000_000.0) / elapsed, 3),
        "md5_ok": True,
        "pc_disk_bytes": 0,
    }
    if len(file_reports) == 1:
        out_res["md5"] = file_reports[0]["md5"]
        out_res["dst_path"] = f"{canonical_dst.rstrip('/')}/{file_reports[0]['rel']}"
    return out_res


# ---------------------------------------------------------------------------- `drive-push` (SSH server -> PC RAM -> Data Drive)

_DRIVE_PUSH_MAX_NAMES: int = 256
_DRIVE_PUSH_CHUNK_BYTES: int = 262_144  # 256 KiB RAM pipe buffer
_DRIVE_PUSH_PROGRESS_INTERVAL_S: float = 30.0
_DRIVE_PUSH_CLEANUP_TIMEOUT_S: float = 60.0
_DRIVE_PUSH_PROMOTE_TIMEOUT_S: float = 120.0
_DRIVE_PUSH_FINALIZE_TIMEOUT_S: float = 600.0
_DRIVE_PUSH_MAX_STDERR_CHARS: int = 4096
_DRIVE_PUSH_TRAILER_PREFIX: str = "WF_PUSH_TRAILER="


def _validate_drive_push_timeout(timeout: Any) -> float:
    """Validate `drive-push --timeout`: allow 0 (no wall-clock limit) or finite positive seconds (>= 1.0)."""
    from .colab import ColabPolicyError

    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
        raise ColabPolicyError(f"Invalid drive-push timeout {timeout!r}: expected non-negative number (0 = unlimited).")
    val = float(timeout)
    if not math.isfinite(val) or val < 0.0:
        raise ColabPolicyError(f"Invalid drive-push timeout {timeout!r}: must be 0 (unlimited) or finite positive seconds.")
    if 0.0 < val < 1.0:
        raise ColabPolicyError(f"Invalid drive-push timeout {timeout!r}: must be 0 (unlimited) or >= 1 second.")
    return val


def _validate_drive_push_names(names: Any) -> list[str]:
    """Validate and normalize `--names` entries for `drive-push --base <dir> --names ...`."""
    from .colab import ColabPolicyError

    if not isinstance(names, (list, tuple)) or not names:
        raise ColabPolicyError("`drive-push --base` requires a non-empty --names list.")
    if len(names) > _DRIVE_PUSH_MAX_NAMES:
        raise ColabPolicyError(f"Too many --names entries ({len(names)} > {_DRIVE_PUSH_MAX_NAMES}).")
    normed: list[str] = []
    seen: set[str] = set()
    for raw in names:
        if not isinstance(raw, str):
            raise ColabPolicyError(f"Invalid --names entry {raw!r}: expected string.")
        s = raw.strip()
        if not s or _CTRL_RE.search(s):
            raise ColabPolicyError(f"Invalid --names entry: {raw!r}.")
        if "\\" in s or ":" in s:
            raise ColabPolicyError(f"Unsafe --names entry {raw!r}: use relative forward-slash names only.")
        if s.startswith("/"):
            raise ColabPolicyError(f"Unsafe --names entry {raw!r}: must be relative to --base (no leading '/').")
        while s.startswith("./"):
            s = s[2:]
        s = re.sub(r"/+", "/", s).rstrip("/")
        if not s or s in (".", "..") or s.startswith("-"):
            raise ColabPolicyError(f"Unsafe --names entry: {raw!r}.")
        segs = s.split("/")
        if any(seg in ("", ".", "..") for seg in segs):
            raise ColabPolicyError(f"Unsafe --names entry (contains '.' or '..'): {raw!r}.")
        clean = "/".join(segs)
        if clean in seen:
            raise ColabPolicyError(f"Duplicate --names entry after normalization: '{clean}'.")
        seen.add(clean)
        normed.append(clean)
    normed.sort()
    # Refuse overlapping paths (e.g. 'a' and 'a/b') that would emit duplicate tar members!
    for idx in range(len(normed)):
        a = normed[idx]
        for jdx in range(idx + 1, len(normed)):
            b = normed[jdx]
            if b.startswith(a + "/"):
                raise ColabPolicyError(
                    f"Overlapping --names entries refused ('{a}' and '{b}' would create duplicate tar members)."
                )
    return normed


def _build_ssh_stdin_python_cmd() -> str:
    """SSH command executing isolated `python3 -I -` with zero paths/globs on the remote command line."""
    from .colab import _REMOTE_PY_CANDIDATES

    return (
        'py=""; for c in ' + " ".join(_REMOTE_PY_CANDIDATES) + '; do '
        'p="$(command -v "$c" 2>/dev/null || true)"; '
        'if [ -n "$p" ] && [ -f "$p" ] && [ -x "$p" ]; then py="$p"; break; fi; '
        'done; '
        '[ -n "$py" ] || { echo "python3 not found on remote host" >&2; exit 127; }; '
        'exec "$py" -I -'
    )


def _server_drive_push_common_py(cfg_obj: dict[str, Any], *, deny_globs: Iterable[str]) -> str:
    """Shared server-side validation, archive-inspection, and `/proc/self/fd` re-check logic."""
    from .colab import _server_safety_preamble_py

    pre = _server_safety_preamble_py(deny_globs=deny_globs, check_credentials=True)
    cfg_b64 = base64.b64encode(json.dumps(cfg_obj, ensure_ascii=True).encode("utf-8")).decode("ascii")
    return (
        pre
        + "\n"
        + "import base64, hashlib, io, json, os, posixpath, stat, sys, tarfile, zipfile\n"
        + f"CFG = json.loads(base64.b64decode({cfg_b64!r}).decode('utf-8'))\n"
        + """
DEREF = bool(CFG["dereference"])
MAX_ENTRIES = int(CFG.get("max_entries", 500000))
MAX_BYTES = int(CFG.get("max_bytes", 0))
DRIVE_DIR = str(CFG.get("drive_dir") or "").strip("/")
HAS_DENY_GLOBS = bool(CFG.get("has_deny_globs"))
_FORBIDDEN_DEREF_TREES = ("/proc", "/sys", "/dev", "/etc", "/boot", "/root")
_UNSUPPORTED_ARCHIVE_EXTS = (
    ".7z", ".rar", ".tar.zst", ".tzst", ".zst", ".lz4", ".tar.lz4",
    ".lzma", ".tar.lzma", ".lz", ".z", ".cpio", ".cab", ".iso", ".gz", ".bz2", ".xz",
)

class _PushPolicyFail(RuntimeError):
    pass

def _emit_keepalive():
    try:
        sys.stderr.write("WF_PUSH_KEEPALIVE\\n")
        sys.stderr.flush()
    except OSError:
        pass

def _is_forbidden_tree(rp):
    n = str(rp or "").replace("\\\\", "/").rstrip("/") or "/"
    if n == "/":
        return True
    return any(n == t or n.startswith(t + "/") for t in _FORBIDDEN_DEREF_TREES)

def _check_all_denied(full_path, real_path, rel_member):
    if _is_forbidden_tree(real_path):
        raise _PushPolicyFail(f"denied_path:system_tree:{rel_member}")
    cands = [(full_path, rel_member), (real_path, rel_member)]
    if DRIVE_DIR and rel_member:
        cands.append((real_path, f"{DRIVE_DIR}/{rel_member}"))
    for fp, rp in cands:
        den = _check_path_denied(fp, rp)
        if den:
            raise _PushPolicyFail(f"denied_path:{den}:{rel_member}")

def _check_opened_fd(fd, full_path, rel_member):
    st = os.fstat(fd)
    if not stat.S_ISREG(st.st_mode):
        raise _PushPolicyFail(f"special_file_refused:{rel_member}")
    if (st.st_dev, st.st_ino) in _CRED_INODES:
        raise _PushPolicyFail(f"hardlink_credential_refused:{rel_member}")
    resolved = os.path.realpath(full_path)
    if os.name == "posix" and os.path.isdir("/proc/self/fd"):
        try:
            fd_rp = os.readlink(f"/proc/self/fd/{fd}")
            if fd_rp and fd_rp.startswith("/"):
                resolved = fd_rp
        except OSError:
            pass
    _check_all_denied(full_path, resolved, rel_member)
    return st, resolved

def _normalize_archive_member(raw_name, rel_label):
    m = str(raw_name or "").replace("\\\\", "/")
    while m.startswith("./"):
        m = m[2:]
    m = m.lstrip("/")
    if not m:
        return ""
    if any(seg == ".." for seg in m.split("/")):
        raise _PushPolicyFail(f"unsafe_archive_member_traversal:{rel_label}:{m}")
    return m

def _check_archive_member(mname):
    if not mname:
        return
    cands = [mname]
    if DRIVE_DIR:
        cands.append(f"{DRIVE_DIR}/{mname}")
    for cand in cands:
        den = _check_path_denied("/" + mname, cand)
        if den:
            raise _PushPolicyFail(f"denied_path:{den}:archive_member:{mname}")

def _inspect_prebuilt_archive_fd(fd, name_hint, rel_label, real_path=None):
    os.lseek(fd, 0, os.SEEK_SET)
    hdr = os.read(fd, 512)
    os.lseek(fd, 0, os.SEEK_SET)

    names_low = [str(name_hint or "").lower()]
    if real_path:
        names_low.append(posixpath.basename(str(real_path)).lower())

    ext_is_tar = any(x.endswith(".tar") for x in names_low)
    ext_is_tgz = any(x.endswith((".tar.gz", ".tgz")) for x in names_low)
    ext_is_tbz = any(x.endswith((".tar.bz2", ".tbz2")) for x in names_low)
    ext_is_txz = any(x.endswith((".tar.xz", ".txz")) for x in names_low)
    ext_is_zip = any(x.endswith((".zip", ".jar", ".whl", ".npz")) for x in names_low)
    ext_is_unsup = any(x.endswith(_UNSUPPORTED_ARCHIVE_EXTS) for x in names_low)

    magic_is_zip = hdr.startswith((b"PK\\x03\\x04", b"PK\\x05\\x06"))
    magic_is_tar = len(hdr) >= 262 and hdr[257:262] == b"ustar"
    magic_is_gz = hdr.startswith(b"\\x1f\\x8b")
    magic_is_bz2 = hdr.startswith(b"BZh")
    magic_is_xz = hdr.startswith(b"\\xfd7zXZ\\x00")
    magic_is_unsup = hdr.startswith((
        b"7z\\xbc\\xaf\\x27\\x1c", b"Rar!\\x1a\\x07", b"(\\xb5/\\xfd",
        b"\\x04\\x22\\x4d\\x18", b"070701", b"070702", b"070707",
    ))

    def _scan_tar(fh_in, mode_str, strict_tar):
        cnt = 0
        try:
            with tarfile.open(fileobj=fh_in, mode=mode_str) as tf:
                for mem in tf:
                    cnt += 1
                    if cnt % 1000 == 0:
                        _emit_keepalive()
                    mname = _normalize_archive_member(mem.name, rel_label)
                    _check_archive_member(mname)
            return True
        except _PushPolicyFail:
            raise
        except Exception as exc:
            if strict_tar:
                raise _PushPolicyFail(f"corrupt_tar_archive:{rel_label}:{type(exc).__name__}")
            return False

    inspected = False
    dup_fd = os.dup(fd)
    try:
        with os.fdopen(dup_fd, "rb", closefd=True) as fh:
            if ext_is_zip or magic_is_zip:
                try:
                    cnt = 0
                    with zipfile.ZipFile(fh, "r") as zf:
                        for zi in zf.infolist():
                            cnt += 1
                            if cnt % 1000 == 0:
                                _emit_keepalive()
                            mname = _normalize_archive_member(zi.filename, rel_label)
                            _check_archive_member(mname)
                    inspected = True
                except _PushPolicyFail:
                    raise
                except Exception as exc:
                    if ext_is_zip:
                        raise _PushPolicyFail(f"corrupt_zip_archive:{rel_label}:{type(exc).__name__}")
                    if HAS_DENY_GLOBS:
                        raise _PushPolicyFail(f"unsupported_archive_with_deny_globs:{rel_label}")
            elif ext_is_tar or magic_is_tar:
                inspected = _scan_tar(fh, "r:", strict_tar=True)
            elif ext_is_tgz or magic_is_gz:
                ok_tar = _scan_tar(fh, "r:gz", strict_tar=ext_is_tgz)
                if ok_tar:
                    inspected = True
                elif HAS_DENY_GLOBS:
                    raise _PushPolicyFail(
                        f"unsupported_archive_with_deny_globs:{rel_label} (cannot inspect compressed file against ZTC_WF_DRIVE_DENY_GLOBS)"
                    )
            elif ext_is_tbz or magic_is_bz2:
                ok_tar = _scan_tar(fh, "r:bz2", strict_tar=ext_is_tbz)
                if ok_tar:
                    inspected = True
                elif HAS_DENY_GLOBS:
                    raise _PushPolicyFail(
                        f"unsupported_archive_with_deny_globs:{rel_label} (cannot inspect compressed file against ZTC_WF_DRIVE_DENY_GLOBS)"
                    )
            elif ext_is_txz or magic_is_xz:
                ok_tar = _scan_tar(fh, "r:xz", strict_tar=ext_is_txz)
                if ok_tar:
                    inspected = True
                elif HAS_DENY_GLOBS:
                    raise _PushPolicyFail(
                        f"unsupported_archive_with_deny_globs:{rel_label} (cannot inspect compressed file against ZTC_WF_DRIVE_DENY_GLOBS)"
                    )
            elif HAS_DENY_GLOBS and (magic_is_unsup or ext_is_unsup):
                raise _PushPolicyFail(
                    f"unsupported_archive_with_deny_globs:{rel_label} (cannot inspect archive members against ZTC_WF_DRIVE_DENY_GLOBS)"
                )
    finally:
        os.lseek(fd, 0, os.SEEK_SET)
    return inspected

def _resolve_root_specs():
    # Returns list of `(root_full_path, arc_root_name, allow_root_dir)`
    if CFG["mode_src"] == "src":
        src_p = os.path.expanduser(CFG["src"])
        parent = posixpath.dirname(src_p.rstrip("/")) or "/"
        base = posixpath.basename(src_p.rstrip("/"))
        return [(os.path.join(parent, base), base, os.path.realpath(parent))]
    base_dir = os.path.expanduser(CFG["base"])
    if not os.path.isdir(base_dir):
        raise _PushPolicyFail(f"source_not_found:base")
    real_base = os.path.realpath(base_dir)
    if _is_forbidden_tree(real_base):
        raise _PushPolicyFail("denied_path:system_tree:base")
    out = []
    for nm in CFG["names"]:
        out.append((os.path.join(base_dir, *nm.split("/")), nm, real_base))
    return out
"""
    )


def _build_server_drive_push_preflight_script(cfg_obj: dict[str, Any], *, deny_globs: Iterable[str]) -> str:
    common = _server_drive_push_common_py(cfg_obj, deny_globs=deny_globs)
    body = """
try:
    roots = _resolve_root_specs()
    dangling = []
    members = []
    total_raw_bytes = 0
    entry_count = 0

    # Determine single-file vs tar mode
    first_root, first_arc, first_parent_real = roots[0]
    if len(roots) == 1 and CFG["mode_src"] == "src":
        if os.path.islink(first_root):
            if not os.path.exists(first_root):
                raise _PushPolicyFail(f"dangling_symlink:{first_arc}")
            if not DEREF:
                raise _PushPolicyFail(f"unsafe_symlink_root:{first_arc}")
        if not os.path.exists(first_root):
            raise _PushPolicyFail(f"source_not_found:{first_arc}")
        st0 = os.stat(first_root) if DEREF else os.lstat(first_root)
        if stat.S_ISREG(st0.st_mode):
            src_kind = "file"
        elif stat.S_ISDIR(st0.st_mode):
            src_kind = "dir"
        else:
            raise _PushPolicyFail(f"special_file_refused:{first_arc}")
    else:
        src_kind = "multi"

    drive_is_tar = bool(CFG["drive_is_tar"])
    src_is_tar = (src_kind == "file") and first_arc.lower().endswith(".tar")
    if src_kind == "file" and (not drive_is_tar or src_is_tar):
        push_mode = "single_file"
    else:
        if src_kind in ("dir", "multi") and not drive_is_tar:
            raise _PushPolicyFail("tar_extension_required:directory or multi-name push requires --drive ending in '.tar'")
        push_mode = "tar"

    archive_inspected = False
    if push_mode == "single_file":
        flags = os.O_RDONLY | getattr(os, "O_BINARY", 0)
        if not DEREF:
            flags |= getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(first_root, flags)
        try:
            st_f, real_f = _check_opened_fd(fd, first_root, first_arc)
            total_raw_bytes = int(st_f.st_size)
            if MAX_BYTES > 0 and total_raw_bytes > MAX_BYTES:
                raise _PushPolicyFail(f"too_large:{total_raw_bytes}>{MAX_BYTES}")
            archive_inspected = _inspect_prebuilt_archive_fd(fd, first_arc, first_arc, real_f)
            members.append(first_arc)
        finally:
            os.close(fd)
    else:
        def _walk_entry(cur_full, cur_arc, real_scope_root, anc_inodes):
            global total_raw_bytes, entry_count
            entry_count += 1
            if entry_count % 500 == 0:
                _emit_keepalive()
            if entry_count > MAX_ENTRIES:
                raise _PushPolicyFail("too_many_entries")
            is_l = os.path.islink(cur_full)
            if DEREF:
                if is_l and not os.path.exists(cur_full):
                    dangling.append(cur_arc)
                    return
                if not os.path.exists(cur_full):
                    raise _PushPolicyFail(f"source_not_found:{cur_arc}")
                st = os.stat(cur_full)
                rfull = os.path.realpath(cur_full)
                _check_all_denied(cur_full, rfull, cur_arc)
                if stat.S_ISDIR(st.st_mode):
                    key = (st.st_dev, st.st_ino)
                    if key in anc_inodes:
                        raise _PushPolicyFail(f"symlink_cycle:{cur_arc}")
                    for nm in sorted(os.listdir(cur_full)):
                        _walk_entry(os.path.join(cur_full, nm), f"{cur_arc}/{nm}", real_scope_root, anc_inodes | {key})
                elif stat.S_ISREG(st.st_mode):
                    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0)
                    fd = os.open(cur_full, flags)
                    try:
                        st_f, real_f = _check_opened_fd(fd, cur_full, cur_arc)
                        total_raw_bytes += int(st_f.st_size)
                        if MAX_BYTES > 0 and total_raw_bytes > MAX_BYTES:
                            raise _PushPolicyFail(f"too_large:{total_raw_bytes}>{MAX_BYTES}")
                        _inspect_prebuilt_archive_fd(fd, cur_arc, cur_arc, real_f)
                    finally:
                        os.close(fd)
                    members.append(cur_arc)
                else:
                    raise _PushPolicyFail(f"special_file_refused:{cur_arc}")
            else:
                if is_l:
                    tgt = os.readlink(cur_full)
                    tgt_n = tgt.replace("\\\\", "/")
                    if not tgt or tgt_n.startswith("/") or (len(tgt_n) >= 2 and tgt_n[1] == ":" and tgt_n[0].isalpha()):
                        raise _PushPolicyFail(f"unsafe_symlink_target:{cur_arc}")
                    res_t = os.path.realpath(os.path.join(os.path.dirname(cur_full), *tgt_n.split("/")))
                    if res_t != real_scope_root and not res_t.startswith(real_scope_root + os.sep):
                        raise _PushPolicyFail(f"unsafe_symlink_target:{cur_arc}")
                    _check_all_denied(cur_full, res_t, cur_arc)
                    members.append(cur_arc)
                    return
                if not os.path.exists(cur_full):
                    raise _PushPolicyFail(f"source_not_found:{cur_arc}")
                st = os.lstat(cur_full)
                rfull = os.path.realpath(cur_full)
                _check_all_denied(cur_full, rfull, cur_arc)
                if stat.S_ISDIR(st.st_mode):
                    for nm in sorted(os.listdir(cur_full)):
                        _walk_entry(os.path.join(cur_full, nm), f"{cur_arc}/{nm}", real_scope_root, anc_inodes)
                elif stat.S_ISREG(st.st_mode):
                    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
                    fd = os.open(cur_full, flags)
                    try:
                        st_f, real_f = _check_opened_fd(fd, cur_full, cur_arc)
                        total_raw_bytes += int(st_f.st_size)
                        if MAX_BYTES > 0 and total_raw_bytes > MAX_BYTES:
                            raise _PushPolicyFail(f"too_large:{total_raw_bytes}>{MAX_BYTES}")
                        _inspect_prebuilt_archive_fd(fd, cur_arc, cur_arc, real_f)
                    finally:
                        os.close(fd)
                    members.append(cur_arc)
                else:
                    raise _PushPolicyFail(f"special_file_refused:{cur_arc}")

        for r_full, r_arc, r_parent_real in roots:
            if not os.path.exists(r_full) and not os.path.islink(r_full):
                raise _PushPolicyFail(f"source_not_found:{r_arc}")
            if not DEREF and os.path.islink(r_full):
                raise _PushPolicyFail(f"unsafe_symlink_root:{r_arc}")
            scope_root = os.path.realpath(r_full) if CFG["mode_src"] == "src" else r_parent_real
            _walk_entry(r_full, r_arc, scope_root, set())

        if dangling:
            shown = ", ".join(dangling[:10])
            extra = f" (+{len(dangling) - 10} more)" if len(dangling) > 10 else ""
            raise _PushPolicyFail(f"dangling_symlink:{shown}{extra}")
        if not members:
            raise _PushPolicyFail("empty_source:no files found to push")

    members_sorted = sorted(members)
    m_sha = hashlib.sha256(("\\n".join(members_sorted)).encode("utf-8")).hexdigest()
    print("WF_PREFLIGHT=" + json.dumps({
        "ok": True,
        "src_kind": src_kind,
        "push_mode": push_mode,
        "member_count": len(members_sorted),
        "total_raw_bytes": int(total_raw_bytes),
        "members_sha256": m_sha,
        "archive_inspected": bool(archive_inspected),
    }, ensure_ascii=True))
except _PushPolicyFail as exc:
    print("WF_PREFLIGHT=" + json.dumps({"ok": False, "kind": "policy", "error": str(exc)}, ensure_ascii=True))
    sys.exit(3)
except Exception as exc:
    print("WF_PREFLIGHT=" + json.dumps({"ok": False, "kind": "runtime", "error": f"{type(exc).__name__}:{exc}"}, ensure_ascii=True))
    sys.exit(1)
"""
    return common + "\n" + body.strip() + "\n"


def _build_server_drive_push_stream_script(cfg_obj: dict[str, Any], *, deny_globs: Iterable[str]) -> str:
    common = _server_drive_push_common_py(cfg_obj, deny_globs=deny_globs)
    body = """
PUSH_MODE = str(CFG["push_mode"])
EXPECT_SHA = str(CFG.get("expect_members_sha256") or "")

class _ExactFdReader(io.RawIOBase):
    def __init__(self, fd, size):
        self._fd = fd
        self._rem = int(size)
        self._closed = False
    def readable(self):
        return True
    def read(self, n=-1):
        if self._closed or self._rem <= 0:
            return b""
        want = self._rem if (n is None or n < 0) else min(int(n), self._rem)
        out = bytearray()
        while len(out) < want:
            chunk = os.read(self._fd, want - len(out))
            if not chunk:
                raise OSError("source file truncated during drive-push streaming")
            out.extend(chunk)
        self._rem -= len(out)
        return bytes(out)
    def finish_check(self):
        if self._rem != 0:
            raise OSError("source file size mismatch during drive-push streaming")
        extra = os.read(self._fd, 1)
        if extra:
            raise OSError("source file grew during drive-push streaming")
    def close(self):
        if not self._closed:
            self._closed = True
            try:
                os.close(self._fd)
            except OSError:
                pass
        super().close()

class _HashingWriter:
    def __init__(self, raw):
        self._raw = raw
        self.h = hashlib.md5(usedforsecurity=False)
        self.n = 0
    def write(self, data):
        mv = memoryview(data)
        self.h.update(mv)
        self.n += len(mv)
        return self._raw.write(data)
    def flush(self):
        self._raw.flush()

try:
    roots = _resolve_root_specs()
    out_w = _HashingWriter(sys.stdout.buffer)

    if PUSH_MODE == "single_file":
        first_root, first_arc, _ = roots[0]
        flags = os.O_RDONLY | getattr(os, "O_BINARY", 0)
        if not DEREF:
            flags |= getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(first_root, flags)
        try:
            st0, real0 = _check_opened_fd(fd, first_root, first_arc)
            if MAX_BYTES > 0 and int(st0.st_size) > MAX_BYTES:
                raise _PushPolicyFail(f"too_large:{int(st0.st_size)}>{MAX_BYTES}")
            _inspect_prebuilt_archive_fd(fd, first_arc, first_arc, real0)
            rem = int(st0.st_size)
            while rem > 0:
                chunk = os.read(fd, min(262144, rem))
                if not chunk:
                    raise OSError("source file truncated during single-file drive-push")
                out_w.write(chunk)
                rem -= len(chunk)
            if os.read(fd, 1):
                raise OSError("source file grew during single-file drive-push")
            st1 = os.fstat(fd)
            if (
                st1.st_size != st0.st_size
                or st1.st_ino != st0.st_ino
                or st1.st_mtime_ns != st0.st_mtime_ns
                or st1.st_ctime_ns != st0.st_ctime_ns
            ):
                raise _PushPolicyFail("source_mutated_during_stream")
            out_w.flush()
            streamed_members = [first_arc]
        finally:
            os.close(fd)
    else:
        streamed_members = []
        total_raw = [0]
        entry_count = [0]

        def _add_dir_entry(tf, arcname, st):
            ti = tarfile.TarInfo(name=arcname)
            ti.type = tarfile.DIRTYPE
            ti.size = 0
            ti.mode = (int(st.st_mode) & 0o777) | 0o700
            ti.mtime = int(st.st_mtime)
            ti.uid = 0
            ti.gid = 0
            ti.uname = ""
            ti.gname = ""
            tf.addfile(ti)

        def _add_reg_file(tf, arcname, full_path):
            flags = os.O_RDONLY | getattr(os, "O_BINARY", 0)
            if not DEREF:
                flags |= getattr(os, "O_NOFOLLOW", 0)
            fd = os.open(full_path, flags)
            reader = None
            try:
                st, real_f = _check_opened_fd(fd, full_path, arcname)
                total_raw[0] += int(st.st_size)
                if MAX_BYTES > 0 and total_raw[0] > MAX_BYTES:
                    raise _PushPolicyFail(f"too_large:{total_raw[0]}>{MAX_BYTES}")
                _inspect_prebuilt_archive_fd(fd, arcname, arcname, real_f)
                ti = tarfile.TarInfo(name=arcname)
                ti.type = tarfile.REGTYPE
                ti.size = int(st.st_size)
                ti.mode = int(st.st_mode) & 0o777
                ti.mtime = int(st.st_mtime)
                ti.uid = 0
                ti.gid = 0
                ti.uname = ""
                ti.gname = ""
                reader = _ExactFdReader(fd, st.st_size)
                fd = -1
                tf.addfile(ti, reader)
                reader.finish_check()
                streamed_members.append(arcname)
            finally:
                if reader is not None:
                    reader.close()
                elif fd >= 0:
                    try:
                        os.close(fd)
                    except OSError:
                        pass

        def _stream_entry(tf, cur_full, cur_arc, real_scope_root, anc_inodes):
            entry_count[0] += 1
            if entry_count[0] > MAX_ENTRIES:
                raise _PushPolicyFail("too_many_entries")
            is_l = os.path.islink(cur_full)
            if DEREF:
                if is_l and not os.path.exists(cur_full):
                    raise _PushPolicyFail(f"dangling_symlink:{cur_arc}")
                st = os.stat(cur_full)
                rfull = os.path.realpath(cur_full)
                _check_all_denied(cur_full, rfull, cur_arc)
                if stat.S_ISDIR(st.st_mode):
                    key = (st.st_dev, st.st_ino)
                    if key in anc_inodes:
                        raise _PushPolicyFail(f"symlink_cycle:{cur_arc}")
                    _add_dir_entry(tf, cur_arc, st)
                    for nm in sorted(os.listdir(cur_full)):
                        _stream_entry(tf, os.path.join(cur_full, nm), f"{cur_arc}/{nm}", real_scope_root, anc_inodes | {key})
                elif stat.S_ISREG(st.st_mode):
                    _add_reg_file(tf, cur_arc, cur_full)
                else:
                    raise _PushPolicyFail(f"special_file_refused:{cur_arc}")
            else:
                if is_l:
                    tgt = os.readlink(cur_full)
                    tgt_n = tgt.replace("\\\\", "/")
                    if not tgt or tgt_n.startswith("/") or (len(tgt_n) >= 2 and tgt_n[1] == ":" and tgt_n[0].isalpha()):
                        raise _PushPolicyFail(f"unsafe_symlink_target:{cur_arc}")
                    res_t = os.path.realpath(os.path.join(os.path.dirname(cur_full), *tgt_n.split("/")))
                    if res_t != real_scope_root and not res_t.startswith(real_scope_root + os.sep):
                        raise _PushPolicyFail(f"unsafe_symlink_target:{cur_arc}")
                    _check_all_denied(cur_full, res_t, cur_arc)
                    ti = tarfile.TarInfo(name=cur_arc)
                    ti.type = tarfile.SYMTYPE
                    ti.linkname = tgt
                    ti.size = 0
                    ti.mode = 0o777
                    ti.mtime = 0
                    ti.uid = 0
                    ti.gid = 0
                    ti.uname = ""
                    ti.gname = ""
                    tf.addfile(ti)
                    streamed_members.append(cur_arc)
                    return
                st = os.lstat(cur_full)
                rfull = os.path.realpath(cur_full)
                _check_all_denied(cur_full, rfull, cur_arc)
                if stat.S_ISDIR(st.st_mode):
                    _add_dir_entry(tf, cur_arc, st)
                    for nm in sorted(os.listdir(cur_full)):
                        _stream_entry(tf, os.path.join(cur_full, nm), f"{cur_arc}/{nm}", real_scope_root, anc_inodes)
                elif stat.S_ISREG(st.st_mode):
                    _add_reg_file(tf, cur_arc, cur_full)
                else:
                    raise _PushPolicyFail(f"special_file_refused:{cur_arc}")

        with tarfile.open(fileobj=out_w, mode="w|", format=tarfile.PAX_FORMAT) as tf:
            for r_full, r_arc, r_parent_real in roots:
                scope_root = os.path.realpath(r_full) if CFG["mode_src"] == "src" else r_parent_real
                _stream_entry(tf, r_full, r_arc, scope_root, set())
        out_w.flush()
        got_sha = hashlib.sha256(("\\n".join(sorted(streamed_members))).encode("utf-8")).hexdigest()
        if EXPECT_SHA and got_sha != EXPECT_SHA:
            raise _PushPolicyFail("member_set_changed_during_stream")

    sys.stderr.write("WF_PUSH_TRAILER=" + json.dumps({
        "ok": True,
        "bytes": int(out_w.n),
        "members": len(streamed_members),
        "md5": out_w.h.hexdigest().lower(),
    }, ensure_ascii=True) + "\\n")
    sys.stderr.flush()
except _PushPolicyFail as exc:
    sys.stderr.write("WF_PUSH_ERR_KIND=policy\\n")
    sys.stderr.write(f"WF_PUSH_ERR={exc}\\n")
    sys.stderr.flush()
    sys.exit(3)
except Exception as exc:
    sys.stderr.write("WF_PUSH_ERR_KIND=runtime\\n")
    sys.stderr.write(f"WF_PUSH_ERR={type(exc).__name__}:{exc}\\n")
    sys.stderr.flush()
    sys.exit(1)
"""
    return common + "\n" + body.strip() + "\n"


def _stat_drive_object(
    cfg: WorkfusionConfig,
    policy: Optional[Any],
    remote: str,
    rel_path: str,
    *,
    timeout: float = 45.0,
) -> tuple[bool, Optional[dict[str, Any]]]:
    """Return `(exists, stat_dict)` for `<remote>:<rel_path>` via `rclone lsjson --stat --hash`."""
    from .colab import ColabError

    target = f"{remote}:{rel_path}"
    rc, out, err = _run_rclone(
        ["lsjson", "--stat", "--hash", target],
        config=cfg, policy=policy, timeout=timeout,
    )
    if rc in (3, 4):
        return False, None
    if rc != 0:
        raise ColabError(_format_rclone_err(f"rclone lsjson --stat failed on '{target}'", rc, err[:_DRIVE_PUSH_MAX_STDERR_CHARS], remote))
    if out.strip() in ("", "null"):
        return False, None
    try:
        obj = json.loads(out)
    except ValueError:
        raise ColabError(f"rclone lsjson --stat returned malformed JSON for '{target}'.") from None
    if obj is None:
        return False, None
    if not isinstance(obj, dict):
        raise ColabError(f"Unexpected lsjson --stat payload for '{target}'.")
    return True, obj


def _extract_stat_md5_and_size(stat_obj: dict[str, Any]) -> tuple[Optional[str], int]:
    hashes = stat_obj.get("Hashes") if isinstance(stat_obj.get("Hashes"), dict) else {}
    md5 = str(hashes.get("md5") or hashes.get("MD5") or "").strip().lower() or None
    if md5 is not None and not _MD5_HEX_RE.match(md5):
        md5 = None
    size = int(stat_obj.get("Size") or 0)
    return md5, size


def _cleanup_partial_drive_object(
    cfg: WorkfusionConfig,
    policy: Optional[Any],
    remote: str,
    tmp_rel: str,
    *,
    timeout: float = _DRIVE_PUSH_CLEANUP_TIMEOUT_S,
    verify_absent_after_delay: bool = False,
) -> tuple[bool, Optional[str]]:
    """Best-effort bounded removal of our unique `.ztc-partial-*` staging object (NEVER touches final path)."""
    from .colab import ColabError, ColabPolicyError, sanitize_diagnostic

    target = f"{remote}:{tmp_rel}"
    try:
        rc, _, err = _run_rclone(
            ["deletefile", target],
            config=cfg, policy=policy, timeout=timeout,
        )
        if rc == 0:
            return True, None
        if rc in (3, 4):
            if verify_absent_after_delay:
                time.sleep(0.3)
                ex_late, _ = _stat_drive_object(cfg, policy, remote, tmp_rel, timeout=min(15.0, timeout))
                if ex_late:
                    rc2, _, err2 = _run_rclone(["deletefile", target], config=cfg, policy=policy, timeout=min(30.0, timeout))
                    if rc2 in (0, 3, 4):
                        return True, None
                    return False, sanitize_diagnostic(err2[:_DRIVE_PUSH_MAX_STDERR_CHARS], limit=200)
            return True, None
        return False, sanitize_diagnostic(err[:_DRIVE_PUSH_MAX_STDERR_CHARS], limit=200)
    except (ColabError, ColabPolicyError, OSError) as exc:
        return False, sanitize_diagnostic(exc, limit=200)


def _check_drive_free_space_for_push(
    cfg: WorkfusionConfig,
    policy: Optional[Any],
    remote: str,
    estimated_bytes: int,
    *,
    timeout: float = 30.0,
) -> str:
    """Check `rclone about --json <remote>:` when available. Returns `'ok'` or `'skipped'`; raises on insufficient space."""
    from .colab import ColabError

    try:
        rc, out, _ = _run_rclone(
            ["about", "--json", f"{remote}:"],
            config=cfg, policy=policy, timeout=timeout,
        )
    except ColabError:
        return "skipped"
    if rc != 0 or not out.strip():
        return "skipped"
    try:
        obj = json.loads(out)
    except ValueError:
        return "skipped"
    if not isinstance(obj, dict):
        return "skipped"
    free_val = obj.get("free")
    if isinstance(free_val, bool) or not isinstance(free_val, (int, float)) or not math.isfinite(float(free_val)):
        return "skipped"
    free_b = int(free_val)
    if free_b < estimated_bytes:
        raise ColabError(
            f"Insufficient free space on Data Drive '{remote}:': free={free_b} bytes < estimated={estimated_bytes} bytes."
        )
    return "ok"


def _parse_push_trailer(stderr_text: str) -> Optional[dict[str, Any]]:
    for ln in reversed((stderr_text or "").splitlines()):
        s = ln.strip()
        if s.startswith(_DRIVE_PUSH_TRAILER_PREFIX):
            try:
                obj = json.loads(s[len(_DRIVE_PUSH_TRAILER_PREFIX):])
            except ValueError:
                return None
            return obj if isinstance(obj, dict) else None
    return None


def drive_push_from_server(
    config: WorkfusionConfig,
    ctx: Any,
    *,
    host: str,
    drive_path: str,
    src: Optional[str] = None,
    base: Optional[str] = None,
    names: Optional[list[str]] = None,
    overwrite: bool = False,
    dereference: bool = True,
    timeout: float = 0.0,
    stall_seconds: Optional[float] = None,
    progress_cb: Optional[Callable[[int, float, float], None]] = None,
    ssh_builder: Optional[Callable[[str, str], list[str]]] = None,
    abort_cb: Optional[Callable[[], bool]] = None,
    _enforce_worker_job_id: Optional[str] = None,
    _spec_override: Optional[dict[str, Any]] = None,
    _policy_override: Optional[Any] = None,
) -> dict[str, Any]:
    """Stream SSH server dir/files -> PC RAM (zero PC disk) -> `rclone rcat` on the dedicated Data Drive.

    - Stages to unique sibling `.ztc-partial-<id>-<basename>`, computes MD5 in-pass on both server and PC,
      verifies Server == PC == Drive MD5 & size on the temp object, then promotes via `rclone moveto`.
    - On ANY error, abort, stall, or MD5 mismatch, removes ONLY the temporary staging object (never the final path).
    - `timeout == 0` disables fixed wall-clock timeout (protected by stall watchdog + cancel abort).
    """
    from .colab import (
        MAX_CLI_STDERR_BYTES,
        MAX_CLI_STDOUT_BYTES,
        _NO_WINDOW,
        ColabError,
        ColabPolicyError,
        _check_push_max_bytes,
        _drain_bounded,
        _parse_kv_lines,
        _suppress_wer_dialogs,
        _validate_ssh_host_for_transfer,
        check_drive_deny_globs,
        check_push_path_allowed,
        default_ssh_cmd,
        load_effective_policy,
        sanitize_diagnostic,
        validate_server_path,
    )
    from .colab_drive import _is_job_read_only
    from .colab_relay import submit_relay_drive_push

    _suppress_wer_dialogs()
    to_s = _validate_drive_push_timeout(timeout)

    if ssh_builder is None:
        relay_jdir = _require_worker_relay_for_drive_op(ctx, "drive_push")
        if relay_jdir is not None:
            return submit_relay_drive_push(
                relay_jdir,
                host=host,
                drive_path=drive_path,
                src=src,
                base=base,
                names=list(names) if names is not None else None,
                overwrite=bool(overwrite),
                dereference=bool(dereference),
                timeout=to_s,
                progress_cb=progress_cb,
            )

    cfg = dataclasses.replace(config, state_dir=ctx.state_dir) if ctx.state_dir != config.state_dir else config
    spec = _spec_override if _spec_override is not None else (
        read_json(ctx.job_dir / "spec.json", default=None) if getattr(ctx, "job_dir", None) else None
    )
    if _is_job_read_only(spec):
        raise ColabPolicyError("`colab drive-push` is refused in a read_only job.")

    policy = _policy_override if _policy_override is not None else load_effective_policy(cfg, ctx, spec)
    remote = _require_data_drive_remote(cfg, policy)
    rel_drive = normalize_drive_path(
        drive_path, remote=remote, allow_root=False, reject_trailing_slash=True, reject_stray_colon=True, label="--drive"
    )
    eff_worker_jid = _enforce_worker_job_id or (
        str(getattr(ctx, "job_id", None) or "") if getattr(ctx, "is_worker", False) else None
    )
    if getattr(ctx, "is_worker", False) and not eff_worker_jid:
        raise ColabPolicyError("Refused `colab drive-push`: worker context missing authoritative job_id.")
    _check_drive_write_target(
        rel_drive,
        policy=policy,
        op_name="drive-push",
        enforce_worker_job_id=eff_worker_jid,
        allow_datasets=True,
    )
    check_drive_deny_globs(rel_drive, policy.drive_deny_globs, target_kind="drive", label="drive-push --drive")

    canon_host = _validate_ssh_host_for_transfer(host, policy, spec)
    safe_host = _redact_host_user(canon_host)

    # Validate mutually exclusive `--src` vs `--base` + `--names`.
    has_src = src is not None and str(src).strip() != ""
    has_base = base is not None and str(base).strip() != ""
    has_names = names is not None and len(names) > 0
    if has_src and (has_base or has_names):
        raise ColabPolicyError("`drive-push` accepts either --src OR (--base with --names), not both.")
    if not has_src and not (has_base and has_names):
        raise ColabPolicyError("`drive-push` requires either --src <path> or both --base <dir> and --names <a b ...>.")

    clean_src: Optional[str] = None
    clean_base: Optional[str] = None
    clean_names: list[str] = []
    if has_src:
        clean_src = validate_server_path(src, label="--src")
        check_push_path_allowed(clean_src)
        check_drive_deny_globs(clean_src, policy.drive_deny_globs, target_kind="server", label="drive-push --src")
    else:
        clean_base = validate_server_path(base, label="--base")
        check_push_path_allowed(clean_base)
        check_drive_deny_globs(clean_base, policy.drive_deny_globs, target_kind="server", label="drive-push --base")
        clean_names = _validate_drive_push_names(names)
        if not rel_drive.lower().endswith(".tar"):
            raise ColabPolicyError("`drive-push --base --names` requires a '--drive .../*.tar' destination.")
        for nm in clean_names:
            joined = f"{clean_base.rstrip('/')}/{nm}"
            check_push_path_allowed(joined)
            check_drive_deny_globs(joined, policy.drive_deny_globs, target_kind="server", label="drive-push --names")
            check_drive_deny_globs(nm, policy.drive_deny_globs, target_kind="drive", label="drive-push --names")

    _assert_rclone_safe_env(cfg, policy)

    # 1. Fail-fast check on Drive destination before scanning or streaming.
    exists_dst, dst_stat = _stat_drive_object(cfg, policy, remote, rel_drive, timeout=45.0)
    if exists_dst and isinstance(dst_stat, dict):
        if bool(dst_stat.get("IsDir")):
            raise ColabPolicyError(
                f"Refused `drive-push`: Drive destination '{remote}:{rel_drive}' is an existing directory."
            )
        if not overwrite:
            raise ColabPolicyError(
                f"Drive object '{remote}:{rel_drive}' already exists; pass --overwrite to replace."
            )

    t0 = time.monotonic()
    deadline: Optional[float] = (t0 + to_s) if to_s > 0.0 else None
    eff_stall_s = (
        float(stall_seconds)
        if stall_seconds is not None
        else float(getattr(policy, "push_stall_seconds", getattr(cfg, "push_stall_seconds", DEFAULT_PUSH_STALL_SECONDS)))
    )
    if not math.isfinite(eff_stall_s) or eff_stall_s < 0.0:
        eff_stall_s = DEFAULT_PUSH_STALL_SECONDS

    drive_parent = posixpath.dirname(rel_drive)
    drive_base = posixpath.basename(rel_drive)
    max_bytes = int(round(policy.push_max_gb * 1_000_000_000)) if policy.push_max_gb > 0.0 else 0

    # 2. Server-side preflight (embedded base64 JSON over stdin — zero paths/globs in remote argv).
    preflight_cfg: dict[str, Any] = {
        "mode_src": "src" if has_src else "base_names",
        "src": clean_src,
        "base": clean_base,
        "names": clean_names,
        "dereference": bool(dereference),
        "drive_is_tar": rel_drive.lower().endswith(".tar"),
        "drive_dir": drive_parent,
        "max_bytes": max_bytes,
        "max_entries": 500_000,
        "has_deny_globs": bool(policy.drive_deny_globs),
    }
    preflight_script = _build_server_drive_push_preflight_script(preflight_cfg, deny_globs=policy.drive_deny_globs)
    build_ssh = ssh_builder or default_ssh_cmd
    ssh_argv = build_ssh(canon_host, _build_ssh_stdin_python_cmd())

    def _drain_head_tail(
        stream: Any,
        *,
        half_bytes: int,
        dest: list[bytes],
        touch_state: Optional[dict[str, Any]] = None,
    ) -> None:
        head = bytearray()
        tail = bytearray()
        overflow = False
        try:
            while True:
                chunk = stream.read(16384)
                if not chunk:
                    break
                if touch_state is not None:
                    touch_state["last_mono"] = time.monotonic()
                if not overflow and len(head) < half_bytes:
                    need = half_bytes - len(head)
                    head.extend(chunk[:need])
                    rem = chunk[need:]
                    if not rem:
                        continue
                    chunk = rem
                tail.extend(chunk)
                if len(tail) > half_bytes:
                    overflow = True
                    del tail[:-half_bytes]
        except (OSError, ValueError):
            pass
        finally:
            if overflow:
                dest.append(bytes(head) + b"\n...[stderr truncated]...\n" + bytes(tail))
            else:
                dest.append(bytes(head) + bytes(tail))
            with contextlib.suppress(OSError):
                stream.close()

    def _feed_stdin_thread(fh: Any, data: bytes) -> None:
        try:
            fh.write(data)
            fh.flush()
        except OSError:
            pass
        finally:
            with contextlib.suppress(OSError):
                fh.close()

    # Preflight polls with abort_cb + stall watchdog (no arbitrary 180 s cap when `--timeout 0` on huge dirs/archives).
    pf_state = {"last_mono": time.monotonic()}
    pf_out_h: list[bytes] = []
    pf_err_h: list[bytes] = []
    pf_stall_s = max(180.0, eff_stall_s) if eff_stall_s > 0.0 else 0.0
    p_job = KillOnCloseJob()
    p_proc = subprocess.Popen(
        ssh_argv,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        creationflags=_NO_WINDOW if os.name == "nt" else 0,
    )
    p_job.assign(p_proc.pid)
    assert p_proc.stdin is not None and p_proc.stdout is not None and p_proc.stderr is not None
    tp_in = threading.Thread(target=_feed_stdin_thread, args=(p_proc.stdin, preflight_script.encode("utf-8")), daemon=True)
    tp_out = threading.Thread(
        target=_drain_head_tail,
        kwargs={"stream": p_proc.stdout, "half_bytes": MAX_CLI_STDOUT_BYTES // 2, "dest": pf_out_h, "touch_state": pf_state},
        daemon=True,
    )
    tp_err = threading.Thread(
        target=_drain_head_tail,
        kwargs={"stream": p_proc.stderr, "half_bytes": MAX_CLI_STDERR_BYTES // 2, "dest": pf_err_h, "touch_state": pf_state},
        daemon=True,
    )
    tp_in.start()
    tp_out.start()
    tp_err.start()
    pf_kill_reason: Optional[str] = None
    try:
        while p_proc.poll() is None:
            now_pf = time.monotonic()
            if abort_cb:
                try:
                    if abort_cb():
                        pf_kill_reason = "aborted"
                        break
                except Exception:  # noqa: BLE001
                    pf_kill_reason = "aborted"
                    break
            if deadline is not None and now_pf > deadline:
                pf_kill_reason = "timeout"
                break
            if pf_stall_s > 0.0 and (now_pf - pf_state["last_mono"]) > pf_stall_s:
                pf_kill_reason = "stalled"
                break
            time.sleep(0.1)
        if pf_kill_reason is not None:
            p_job.terminate()
            kill_process_tree(p_proc.pid)
            with contextlib.suppress(subprocess.TimeoutExpired):
                p_proc.wait(timeout=3.0)
            if pf_kill_reason == "aborted":
                raise ColabError(f"drive-push server preflight aborted on '{safe_host}'.")
            if pf_kill_reason == "stalled":
                raise ColabError(f"drive-push server preflight stalled (> {pf_stall_s:g}s) on '{safe_host}'.")
            raise ColabError(f"drive-push server preflight timed out on '{safe_host}'.")
    finally:
        if p_proc.poll() is None:
            p_job.terminate()
            kill_process_tree(p_proc.pid)
            with contextlib.suppress(subprocess.TimeoutExpired):
                p_proc.wait(timeout=3.0)
        p_job.close()
        for thr in (tp_in, tp_out, tp_err):
            thr.join(timeout=2.0)

    out_ps = (pf_out_h[0] if pf_out_h else b"").decode("utf-8", "replace")
    err_ps = (pf_err_h[0] if pf_err_h else b"").decode("utf-8", "replace")
    kv_p = _parse_kv_lines(out_ps)
    pf_raw = kv_p.get("WF_PREFLIGHT")
    pf_obj: Optional[dict[str, Any]] = None
    if pf_raw:
        with contextlib.suppress(ValueError):
            parsed_pf = json.loads(pf_raw)
            if isinstance(parsed_pf, dict):
                pf_obj = parsed_pf
    if pf_obj is None or not pf_obj.get("ok"):
        raw_err_msg = (
            str(pf_obj.get("error"))
            if isinstance(pf_obj, dict) and pf_obj.get("error")
            else (err_ps or out_ps)
        )
        err_msg = sanitize_diagnostic(raw_err_msg, limit=240)
        if isinstance(pf_obj, dict) and pf_obj.get("kind") == "policy":
            if err_msg.startswith("too_large:"):
                raise ColabPolicyError(
                    f"drive-push refused on '{safe_host}': exceeds ZTC_WF_PUSH_MAX_GB={policy.push_max_gb:g} ({err_msg})."
                )
            raise ColabPolicyError(f"drive-push refused on '{safe_host}': {err_msg}")
        raise ColabError(f"drive-push server preflight failed on '{safe_host}': {err_msg}")

    try:
        push_mode = str(pf_obj["push_mode"])
        member_count = int(pf_obj["member_count"])
        total_raw_bytes = int(pf_obj["total_raw_bytes"])
        members_sha256 = str(pf_obj["members_sha256"])
        if push_mode not in ("tar", "single_file") or member_count < 0 or total_raw_bytes < 0:
            raise ValueError("invalid preflight fields")
    except (KeyError, TypeError, ValueError):
        raise ColabError(f"drive-push server preflight returned malformed payload on '{safe_host}'.") from None
    _check_push_max_bytes(total_raw_bytes, policy.push_max_gb, label="drive-push")

    # 3. Best-effort Drive free-space check (includes tar overhead: 1536 B/member + 10240 B EOF blocks).
    estimated_bytes = (
        total_raw_bytes + member_count * 1536 + 10240
        if push_mode == "tar"
        else total_raw_bytes
    )
    free_space_status = _check_drive_free_space_for_push(
        cfg, policy, remote, estimated_bytes,
        timeout=min(30.0, max(5.0, (deadline - time.monotonic()) if deadline is not None else 30.0)),
    )

    # 4. Stream Server -> PC RAM -> unique temporary sibling on Data Drive (NEVER writes directly to final path!).
    tmp_name = f".ztc-partial-{uuid.uuid4().hex[:12]}-{drive_base}"
    tmp_rel = f"{drive_parent}/{tmp_name}" if drive_parent else tmp_name
    tmp_target = f"{remote}:{tmp_rel}"

    stream_cfg = dict(preflight_cfg)
    stream_cfg["push_mode"] = push_mode
    stream_cfg["expect_members_sha256"] = members_sha256
    stream_script = _build_server_drive_push_stream_script(stream_cfg, deny_globs=policy.drive_deny_globs)

    rclone_env = _build_rclone_env(cfg, policy)
    rclone_base = _resolve_rclone_argv(cfg, policy) + ["--ask-password=false"]
    rcmd = rclone_base + [
        "rcat",
        "--drive-chunk-size=64M",
        "--drive-stop-on-upload-limit",
        tmp_target,
    ]

    sjob = KillOnCloseJob()
    rjob = KillOnCloseJob()
    sproc: Optional[subprocess.Popen[bytes]] = None
    rproc: Optional[subprocess.Popen[bytes]] = None
    s_err_h: list[bytes] = []
    r_err_h: list[bytes] = []
    t_se: Optional[threading.Thread] = None
    t_re: Optional[threading.Thread] = None
    t_in: Optional[threading.Thread] = None
    wd_stop = threading.Event()
    wd_thread: Optional[threading.Thread] = None

    pc_md5 = hashlib.md5(usedforsecurity=False)
    bytes_streamed = 0
    progress_state = {"last_mono": time.monotonic(), "bytes": 0, "finalizing": False}
    watchdog_reason: list[str] = []
    pipe_broken = False
    need_tmp_cleanup = False
    promoted = False
    keep_tmp_on_error = False

    def _kill_both() -> None:
        if sproc is not None and sproc.poll() is None:
            sjob.terminate()
            kill_process_tree(sproc.pid)
        if rproc is not None and rproc.poll() is None:
            rjob.terminate()
            kill_process_tree(rproc.pid)

    def _wait_both_dead() -> None:
        if sproc is not None and sproc.poll() is None:
            sjob.terminate()
            kill_process_tree(sproc.pid)
            with contextlib.suppress(subprocess.TimeoutExpired):
                sproc.wait(timeout=4.0)
        if rproc is not None and rproc.poll() is None:
            rjob.terminate()
            kill_process_tree(rproc.pid)
            with contextlib.suppress(subprocess.TimeoutExpired):
                rproc.wait(timeout=5.0)

    def _watchdog_loop() -> None:
        while not wd_stop.is_set():
            try:
                now_m = time.monotonic()
                if abort_cb and abort_cb():
                    watchdog_reason.append("aborted")
                    _kill_both()
                    return
                if deadline is not None and now_m > deadline:
                    watchdog_reason.append("timeout")
                    _kill_both()
                    return
                if eff_stall_s > 0.0 and not progress_state["finalizing"]:
                    if (now_m - progress_state["last_mono"]) > eff_stall_s:
                        watchdog_reason.append("stalled")
                        _kill_both()
                        return
            except Exception:  # noqa: BLE001 - fail safe on abort_cb exception
                watchdog_reason.append("aborted")
                _kill_both()
                return
            wd_stop.wait(timeout=0.25)

    try:
        try:
            sproc = subprocess.Popen(
                ssh_argv,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                creationflags=_NO_WINDOW if os.name == "nt" else 0,
            )
            sjob.assign(sproc.pid)
            rproc = subprocess.Popen(
                rcmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                env=rclone_env,
                creationflags=_NO_WINDOW if os.name == "nt" else 0,
            )
            rjob.assign(rproc.pid)
            need_tmp_cleanup = True
            assert sproc.stdin is not None and sproc.stdout is not None and sproc.stderr is not None
            assert rproc.stdin is not None and rproc.stderr is not None

            # Keep head+tail of server stderr so WF_PUSH_TRAILER is never truncated AND keepalives refresh stall clock!
            t_se = threading.Thread(
                target=_drain_head_tail,
                kwargs={"stream": sproc.stderr, "half_bytes": MAX_CLI_STDERR_BYTES // 2, "dest": s_err_h, "touch_state": progress_state},
                daemon=True,
            )
            t_re = threading.Thread(target=_drain_bounded, args=(rproc.stderr, MAX_CLI_STDERR_BYTES, r_err_h, [False]), daemon=True)
            t_se.start()
            t_re.start()

            t_in = threading.Thread(target=_feed_stdin_thread, args=(sproc.stdin, stream_script.encode("utf-8")), daemon=True)
            t_in.start()

            wd_thread = threading.Thread(target=_watchdog_loop, name="wf-dpush-wd", daemon=True)
            wd_thread.start()

            last_prog_emit = time.monotonic()
            while True:
                if watchdog_reason:
                    break
                buf = sproc.stdout.read(_DRIVE_PUSH_CHUNK_BYTES)
                if not buf:
                    break
                pc_md5.update(buf)
                bytes_streamed += len(buf)
                now_m = time.monotonic()
                progress_state["last_mono"] = now_m
                progress_state["bytes"] = bytes_streamed
                try:
                    rproc.stdin.write(buf)
                except OSError:
                    pipe_broken = True
                    if sproc.poll() is None:
                        sjob.terminate()
                        kill_process_tree(sproc.pid)
                    break
                if progress_cb is not None and (now_m - last_prog_emit) >= _DRIVE_PUSH_PROGRESS_INTERVAL_S:
                    last_prog_emit = now_m
                    dt_now = max(0.001, now_m - t0)
                    with contextlib.suppress(Exception):
                        progress_cb(bytes_streamed, dt_now, (bytes_streamed / 1_000_000.0) / dt_now)

            progress_state["finalizing"] = True
            with contextlib.suppress(OSError):
                rproc.stdin.flush()
            with contextlib.suppress(OSError):
                rproc.stdin.close()

            # Do not choke 64 MiB chunk finalize on modest production stall values (e.g. 30 s);
            # only shrink finalize wait when stall_s is explicitly tiny (< 5 s, e.g. unit tests).
            fin_wait = _DRIVE_PUSH_FINALIZE_TIMEOUT_S
            if 0.0 < eff_stall_s < 5.0:
                fin_wait = min(fin_wait, max(1.0, eff_stall_s * 2.0))
            if deadline is not None:
                fin_wait = max(1.0, min(fin_wait, deadline - time.monotonic()))

            try:
                sproc.wait(timeout=min(60.0, fin_wait))
            except subprocess.TimeoutExpired:
                _kill_both()
                watchdog_reason.append("ssh_finalize_timeout")
            try:
                rproc.wait(timeout=fin_wait)
            except subprocess.TimeoutExpired:
                _kill_both()
                watchdog_reason.append("rclone_finalize_timeout")

            wd_stop.set()
            if wd_thread is not None:
                wd_thread.join(timeout=2.0)
            if t_in is not None:
                t_in.join(timeout=2.0)
            if t_se is not None:
                t_se.join(timeout=2.0)
            if t_re is not None:
                t_re.join(timeout=2.0)

            rc_s = int(sproc.returncode if sproc.returncode is not None else 1)
            rc_r = int(rproc.returncode if rproc.returncode is not None else 1)
            s_err_s = (s_err_h[0] if s_err_h else b"").decode("utf-8", "replace")
            r_err_s = (r_err_h[0] if r_err_h else b"").decode("utf-8", "replace")[:_DRIVE_PUSH_MAX_STDERR_CHARS]
        finally:
            wd_stop.set()
            _wait_both_dead()
            sjob.close()
            rjob.close()
            for thr in (wd_thread, t_in, t_se, t_re):
                if thr is not None and thr.is_alive():
                    thr.join(timeout=1.5)

        def _fail_and_cleanup(msg: str, *, as_policy: bool = False) -> None:
            nonlocal need_tmp_cleanup
            cleaned, cl_err = _cleanup_partial_drive_object(
                cfg, policy, remote, tmp_rel, verify_absent_after_delay=True
            )
            need_tmp_cleanup = False
            cl_note = "partial Drive object removed" if cleaned else f"partial cleanup warning: {cl_err}"
            full_msg = f"{msg} ({cl_note})."
            if as_policy:
                raise ColabPolicyError(full_msg)
            raise ColabError(full_msg)

        if watchdog_reason:
            why = watchdog_reason[0]
            if why == "aborted":
                _fail_and_cleanup("drive-push aborted")
            elif why == "timeout":
                _fail_and_cleanup(f"drive-push timed out after {to_s:g}s")
            elif why == "stalled":
                _fail_and_cleanup(f"drive-push stalled with no progress for > {eff_stall_s:g}s")
            else:
                _fail_and_cleanup(f"drive-push failed during finalize ({why})")

        if pipe_broken and rc_r != 0:
            _fail_and_cleanup(_format_rclone_err(f"rclone rcat exited early for '{remote}:{rel_drive}'", rc_r, r_err_s, remote))

        if rc_s != 0:
            kv_se = _parse_kv_lines(s_err_s)
            is_pol = kv_se.get("WF_PUSH_ERR_KIND") == "policy"
            why_s = sanitize_diagnostic(kv_se.get("WF_PUSH_ERR") or s_err_s, limit=240)
            _fail_and_cleanup(f"drive-push server stream failed on '{safe_host}': {why_s}", as_policy=is_pol)

        if rc_r != 0:
            _fail_and_cleanup(_format_rclone_err(f"rclone rcat failed for '{remote}:{rel_drive}'", rc_r, r_err_s, remote))

        # 5. Triple MD5 verification: Server trailer == PC in-pass MD5 == Drive temp object MD5!
        pc_md5_hex = pc_md5.hexdigest().lower()
        trailer = _parse_push_trailer(s_err_s)
        tr_bytes = -1
        tr_members = member_count
        if isinstance(trailer, dict):
            raw_tb = trailer.get("bytes", -1)
            if isinstance(raw_tb, int) and not isinstance(raw_tb, bool):
                tr_bytes = raw_tb
            raw_tm = trailer.get("members")
            if isinstance(raw_tm, int) and not isinstance(raw_tm, bool) and raw_tm >= 0:
                tr_members = raw_tm
        if (
            not isinstance(trailer, dict)
            or trailer.get("ok") is not True
            or tr_bytes != bytes_streamed
            or str(trailer.get("md5") or "").lower() != pc_md5_hex
        ):
            safe_tr = sanitize_diagnostic(repr(trailer), limit=160)
            _fail_and_cleanup(
                f"drive-push server-to-PC integrity mismatch on '{safe_host}' "
                f"(pc_bytes={bytes_streamed}, pc_md5={pc_md5_hex}, trailer={safe_tr})"
            )

        try:
            tmp_exists, tmp_stat = _stat_drive_object(cfg, policy, remote, tmp_rel, timeout=60.0)
        except ColabError as exc:
            _fail_and_cleanup(f"drive-push post-upload stat failed: {exc}")
            raise  # unreachable
        if not tmp_exists or not isinstance(tmp_stat, dict):
            _fail_and_cleanup(f"drive-push temporary object missing after rcat ('{tmp_rel}')")
        drv_md5, drv_size = _extract_stat_md5_and_size(tmp_stat)  # type: ignore[arg-type]
        if drv_md5 is None:
            _fail_and_cleanup(
                f"drive-push requires an MD5-capable Data Drive remote (remote '{remote}:' returned no MD5 hash; "
                "crypt/hashless remotes are unsupported)"
            )
        if drv_md5 != pc_md5_hex or drv_size != bytes_streamed:
            _fail_and_cleanup(
                f"drive-push MD5/size mismatch on Data Drive: expected md5={pc_md5_hex} size={bytes_streamed}, "
                f"got md5={drv_md5} size={drv_size}"
            )

        # 6. Promote unique temp sibling -> final Drive path via server-side `rclone moveto`.
        final_target = f"{remote}:{rel_drive}"
        mov_args = ["moveto"]
        if not overwrite:
            mov_args.append("--ignore-existing")
        mov_args += [tmp_target, final_target]
        try:
            rc_m, _, err_m = _run_rclone(
                mov_args,
                config=cfg, policy=policy, timeout=_DRIVE_PUSH_PROMOTE_TIMEOUT_S,
            )
        except ColabError as exc:
            if overwrite:
                # If rclone deleted the previous target before failing/timing out, preserve verified temp copy!
                fin_after, _ = (False, None)
                with contextlib.suppress(ColabError):
                    fin_after, _ = _stat_drive_object(cfg, policy, remote, rel_drive, timeout=30.0)
                if not fin_after:
                    keep_tmp_on_error = True
                    raise ColabError(
                        f"rclone moveto promote failed for '{final_target}' ({exc}); final target missing, "
                        f"verified staged object preserved at '{tmp_target}'."
                    ) from None
            _fail_and_cleanup(f"rclone moveto promote failed for '{final_target}': {exc}")
            raise  # unreachable

        if rc_m != 0:
            err_fmt = _format_rclone_err(
                f"rclone moveto promote failed for '{final_target}'",
                rc_m, err_m[:_DRIVE_PUSH_MAX_STDERR_CHARS], remote,
            )
            if overwrite:
                fin_after, _ = (False, None)
                with contextlib.suppress(ColabError):
                    fin_after, _ = _stat_drive_object(cfg, policy, remote, rel_drive, timeout=30.0)
                if not fin_after:
                    keep_tmp_on_error = True
                    raise ColabError(
                        f"{err_fmt}; final target missing, verified staged object preserved at '{tmp_target}'."
                    )
            _fail_and_cleanup(err_fmt)

        if overwrite:
            promoted = True
            need_tmp_cleanup = False

        # Verify promotion outcome (under overwrite=False, detect concurrent writer race!).
        try:
            still_tmp, _ = _stat_drive_object(cfg, policy, remote, tmp_rel, timeout=45.0)
            fin_exists, fin_stat = _stat_drive_object(cfg, policy, remote, rel_drive, timeout=45.0)
        except ColabError as exc:
            if promoted:
                raise ColabError(
                    f"drive-push promoted '{final_target}' successfully, but post-promote verification failed: {exc}"
                ) from None
            _fail_and_cleanup(f"drive-push post-promote verify failed: {exc}")
            raise  # unreachable
        fin_md5, fin_size = _extract_stat_md5_and_size(fin_stat) if (fin_exists and isinstance(fin_stat, dict)) else (None, -1)
        if not overwrite and (still_tmp or not fin_exists or fin_md5 != pc_md5_hex or fin_size != bytes_streamed):
            _fail_and_cleanup(
                f"Drive object '{final_target}' already exists (concurrent write); pass --overwrite to replace",
                as_policy=True,
            )
        promoted = True
        need_tmp_cleanup = False
        if not fin_exists or fin_md5 != pc_md5_hex or fin_size != bytes_streamed:
            raise ColabError(
                f"drive-push promoted '{final_target}', but final verification mismatched: "
                f"expected md5={pc_md5_hex} size={bytes_streamed}, got md5={fin_md5} size={fin_size}."
            )
    except BaseException:
        if need_tmp_cleanup and not promoted and not keep_tmp_on_error:
            _cleanup_partial_drive_object(cfg, policy, remote, tmp_rel, verify_absent_after_delay=True)
            need_tmp_cleanup = False
        raise

    # 7. Post-promotion duplicate-name check (advisory warning only; Google Drive allows duplicate names).
    warnings: list[str] = []
    with contextlib.suppress(ColabError, OSError, ValueError):
        parent_target = f"{remote}:{drive_parent}" if drive_parent else f"{remote}:"
        rc_p, out_p, _ = _run_rclone(["lsjson", parent_target], config=cfg, policy=policy, timeout=30.0)
        if rc_p == 0 and out_p.strip():
            p_items = json.loads(out_p)
            if isinstance(p_items, list):
                same_name = [it for it in p_items if isinstance(it, dict) and str(it.get("Name") or "") == drive_base]
                if len(same_name) > 1:
                    warnings.append(
                        f"Duplicate filenames detected for '{drive_base}' in '{parent_target}' ({len(same_name)} copies); "
                        f"run `rclone dedupe {parent_target}` to clean up."
                    )

    elapsed = max(0.001, time.monotonic() - t0)
    out_res: dict[str, Any] = {
        "ok": True,
        "direction": "drive-push",
        "via": "data_drive",
        "remote": remote,
        "drive_path": rel_drive,
        "mode": push_mode,
        "host": safe_host,
        "bytes": bytes_streamed,
        "seconds": round(elapsed, 3),
        "mb_per_s": round((bytes_streamed / 1_000_000.0) / elapsed, 3),
        "md5": pc_md5_hex,
        "md5_ok": True,
        "member_count": tr_members,
        "dereference": bool(dereference),
        "overwrite": bool(overwrite),
        "pc_disk_bytes": 0,
        "free_space_check": free_space_status,
    }
    if warnings:
        out_res["warnings"] = warnings
    return out_res


# ---------------------------------------------------------------------------- modular CLI registration (minimal cli.py diff)

def register_drive_cli(c_sub: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    """Register `colab save`, `colab drive-push`, and `colab drive-pull` subcommands on the `colab` parser."""
    p_save = c_sub.add_parser(
        "save",
        help="Save files/checkpoints from a Colab runtime to the dedicated Data Drive (default: wfdrive).",
    )
    p_save.add_argument("-s", "--session", required=True, help="Colab runtime session name (wf-...).")
    p_save.add_argument("--src", required=True, help="File or directory on Colab VM (under /content or /tmp).")
    p_save.add_argument(
        "--drive",
        required=True,
        help="Destination path under ZTC_WF_DATA_DRIVE_REMOTE (e.g. ztc-results/<job_id>/<sub> or ztc-datasets/<ds>/...).",
    )
    p_save.add_argument(
        "--allow-datasets",
        action="store_true",
        help="Compatibility flag for writing under ztc-datasets/ (no longer needed when ZTC_WF_DRIVE_WORKER_WRITE=full).",
    )
    p_save.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing files under ztc-datasets/ or another job's ztc-results/ (refused by default).",
    )
    p_save.add_argument("--timeout", type=float, default=1800.0, help="Overall timeout in seconds (default: 1800).")
    p_save.add_argument("--job-id", default=None)
    p_save.add_argument("--json", dest="as_json", action="store_true")
    p_save.add_argument("--state-dir", dest="state_dir_sub", default=None)

    p_dpush = c_sub.add_parser(
        "drive-push",
        help=(
            "Stream an SSH server directory/files through PC RAM (zero PC disk) to the dedicated Data Drive "
            "(single-pass MD5 verify; raw single-file mode when --src is a file and either --drive does not "
            "end in .tar or --src itself is a valid .tar)."
        ),
    )
    p_dpush.add_argument("--host", required=True, help="Allowed SSH host alias.")
    p_dpush.add_argument("--src", default=None, help="Absolute directory or file on the SSH server (mutually exclusive with --base/--names).")
    p_dpush.add_argument("--base", default=None, help="Base absolute directory on the SSH server (paired with --names).")
    p_dpush.add_argument("--names", nargs="+", default=None, help="Relative file/dir names under --base to pack into tar.")
    p_dpush.add_argument("--drive", required=True, help="Destination object path under ZTC_WF_DATA_DRIVE_REMOTE (e.g. ztc-datasets/<ds>/<name>.tar).")
    p_dpush.add_argument("--overwrite", action="store_true", help="Replace an existing Drive object (refused by default).")
    p_dpush.add_argument(
        "--no-dereference",
        action="store_true",
        help="Preserve safe relative intra-tree symlinks instead of dereferencing (default dereferences symlinks).",
    )
    p_dpush.add_argument(
        "--timeout",
        type=float,
        default=0.0,
        help="Overall wall-clock timeout in seconds; 0 = no fixed limit (default: 0; stall watchdog still applies).",
    )
    p_dpush.add_argument("--job-id", default=None)
    p_dpush.add_argument("--json", dest="as_json", action="store_true")
    p_dpush.add_argument("--state-dir", dest="state_dir_sub", default=None)

    p_dp = c_sub.add_parser(
        "drive-pull",
        help="Stream a .tar, file, or folder from the dedicated Data Drive through PC RAM (zero PC disk) to an SSH server.",
    )
    p_dp.add_argument("--drive", required=True, help="Source path under ZTC_WF_DATA_DRIVE_REMOTE.")
    p_dp.add_argument("--host", required=True, help="Allowed SSH host alias.")
    p_dp.add_argument("--dst", required=True, help="Destination directory on the SSH server.")
    p_dp.add_argument("--overwrite", action="store_true", help="Replace existing destination files/dirs.")
    p_dp.add_argument("--timeout", type=float, default=1800.0, help="Overall timeout in seconds (default: 1800).")
    p_dp.add_argument("--job-id", default=None)
    p_dp.add_argument("--json", dest="as_json", action="store_true")
    p_dp.add_argument("--state-dir", dest="state_dir_sub", default=None)


def handle_drive_cli(
    args: argparse.Namespace,
    cfg: WorkfusionConfig,
    ctx: Any,
    *,
    restore_path_fn: Callable[[str], str],
    print_json_fn: Callable[[Any], None],
) -> Optional[int]:
    """Handle `save`, `drive-push`, and `drive-pull` subcommands; returns exit code or `None` if not handled."""
    sub = getattr(args, "colab_cmd", None)
    if sub == "save":
        res = drive_save_from_runtime(
            cfg,
            ctx,
            session=args.session,
            src=restore_path_fn(args.src),
            drive_path=restore_path_fn(str(args.drive)).lstrip("/"),
            allow_datasets=bool(args.allow_datasets),
            overwrite=bool(args.overwrite),
            timeout=float(args.timeout),
        )
        print_json_fn(res)
        return 0
    if sub == "drive-push":
        as_json = bool(getattr(args, "as_json", False))

        def _stderr_progress(nbytes: int, elapsed_s: float, mb_s: float) -> None:
            sys.stderr.write(
                f"[drive-push] {nbytes / 1_000_000.0:.1f} MB streamed ({mb_s:.2f} MB/s, {elapsed_s:.0f}s elapsed)\n"
            )
            sys.stderr.flush()

        clean_src = restore_path_fn(args.src) if args.src is not None else None
        clean_base = restore_path_fn(args.base) if args.base is not None else None
        res = drive_push_from_server(
            cfg,
            ctx,
            host=args.host,
            drive_path=restore_path_fn(str(args.drive)).lstrip("/"),
            src=clean_src,
            base=clean_base,
            names=list(args.names) if args.names is not None else None,
            overwrite=bool(args.overwrite),
            dereference=not bool(args.no_dereference),
            timeout=float(args.timeout),
            progress_cb=(None if as_json else _stderr_progress),
        )
        if not as_json:
            sys.stderr.write(
                f"[drive-push] done: {int(res.get('bytes') or 0) / 1_000_000.0:.2f} MB "
                f"-> {res.get('remote')}:{res.get('drive_path')} (md5={res.get('md5')})\n"
            )
            sys.stderr.flush()
        print_json_fn(res)
        return 0
    if sub == "drive-pull":
        res = drive_pull_to_server(
            cfg,
            ctx,
            drive_path=restore_path_fn(str(args.drive)).lstrip("/"),
            host=args.host,
            dst=restore_path_fn(args.dst),
            overwrite=bool(args.overwrite),
            timeout=float(args.timeout),
        )
        print_json_fn(res)
        return 0
    return None
