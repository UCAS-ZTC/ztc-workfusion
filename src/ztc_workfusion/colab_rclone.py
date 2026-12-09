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
- **Safe `save`**: uploads runtime outputs via `rclone copy --checksum`, refuses `ztc-datasets/` unless
  `--allow-datasets` (and restricts workers strictly to `ztc-results/<own_job_id>/**`), excludes `.wf/`,
  `rclone.conf`, staging dirs, and `ZTC_WF_DRIVE_DENY_GLOBS`.
- **Zero-PC-disk `drive-pull`**: streams `rclone cat` on PC through RAM into a single SSH session
  (4-byte length-prefixed `-c` receiver bootstrap) with dual-end MD5 verification, server disk
  pre-flight (+10%), and `write_scope` enforcement.
"""

from __future__ import annotations

import argparse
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
        if remote and pref == remote:
            s = rest
        else:
            raise ColabPolicyError(
                f"{label} '{raw}' specifies remote '{pref}:' which does not match configured "
                f"ZTC_WF_DATA_DRIVE_REMOTE={remote!r} (pass path under the remote without '<other>:')."
            )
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
    if rc == 3:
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

def _check_save_drive_target(
    rel_drive: str,
    *,
    allow_datasets: bool,
    enforce_worker_job_id: Optional[str] = None,
) -> None:
    from .colab import ColabPolicyError

    low = rel_drive.lower()
    if low == "ztc-datasets" or low.startswith("ztc-datasets/"):
        if not allow_datasets:
            raise ColabPolicyError(
                f"Refused `save --drive {rel_drive}`: 'ztc-datasets/' is read-only by default. "
                "Save experiment outputs under 'ztc-results/<job_id>/<sub>' (or pass --allow-datasets from coordinator)."
            )
    if enforce_worker_job_id:
        want_pref = f"ztc-results/{enforce_worker_job_id}"
        if rel_drive != want_pref and not rel_drive.startswith(want_pref + "/"):
            raise ColabPolicyError(
                f"Refused worker `save --drive {rel_drive}`: workers may only write under '{want_pref}/...'."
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
        "def main():\n"
        "    t0 = time.monotonic()\n"
        "    try:\n"
        "        src = CFG['src']\n"
        "        if not os.path.exists(src):\n"
        "            raise RuntimeError(f'src_not_found:{src}')\n"
        "        if os.path.islink(src):\n"
        "            raise RuntimeError(f'refused_symlink_src:{src}')\n"
        "        real_src = os.path.realpath(src)\n"
        "        if real_src in ('/', '/content', '/tmp', '/content/drive', '/content/.wf', '/tmp/.wf'):\n"
        "            raise RuntimeError(f'refused_src_root:{real_src}')\n"
        "        for bad in ('/content/.wf', '/tmp/.wf', '/content/drive'):\n"
        "            if real_src == bad or real_src.startswith(bad + '/'):\n"
        "                raise RuntimeError(f'refused_src_internal:{real_src}')\n"
        "        for _seg in [s for s in real_src.replace('\\\\', '/').strip('/').split('/') if s]:\n"
        "            if _seg.startswith(('wf_rc_stage_', '.wf_rc_stage_', 'wf_dtok_', '.wf_extract_')):\n"
        "                raise RuntimeError(f'refused_src_staging:{_seg}')\n"
        "        excludes = list(CFG['excludes'])\n"
        "        files_scanned = 0\n"
        "        bytes_scanned = 0\n"
        "        if os.path.isfile(real_src):\n"
        "            bn = os.path.basename(real_src)\n"
        "            hit = _matches_any_exclude(bn, excludes)\n"
        "            if hit:\n"
        "                raise RuntimeError(f'src_excluded_by_policy:{bn} ({hit})')\n"
        "            files_scanned = 1\n"
        "            bytes_scanned = os.path.getsize(real_src)\n"
        "        elif os.path.isdir(real_src):\n"
        "            for dp, dns, fns in os.walk(real_src, followlinks=False):\n"
        "                rel_d = os.path.relpath(dp, real_src).replace(os.sep, '/')\n"
        "                # Never descend into .wf or excluded dirs.\n"
        "                dns[:] = [d for d in dns if d != '.wf' and not os.path.islink(os.path.join(dp, d))]\n"
        "                for fn in fns:\n"
        "                    fp = os.path.join(dp, fn)\n"
        "                    if os.path.islink(fp) or not os.path.isfile(fp):\n"
        "                        continue\n"
        "                    rp = fn if rel_d == '.' else f'{rel_d}/{fn}'\n"
        "                    if _matches_any_exclude(rp, excludes):\n"
        "                        continue\n"
        "                    files_scanned += 1\n"
        "                    bytes_scanned += os.path.getsize(fp)\n"
        "            if files_scanned == 0:\n"
        "                raise RuntimeError('no_eligible_files_to_save (directory empty or all files excluded)')\n"
        "        else:\n"
        "            raise RuntimeError(f'unsupported_src_type:{src}')\n"
        "        cmd = [\n"
        "            CFG['rclone_bin'], '--config', CFG['rclone_conf'],\n"
        "            'copy', '--checksum', '--ignore-case', '--drive-stop-on-upload-limit',\n"
        "        ]\n"
        "        for ex in excludes:\n"
        "            cmd += ['--exclude', ex]\n"
        "        cmd += [real_src, f\"{CFG['remote']}:{CFG['rel_drive']}\"]\n"
        "        proc = subprocess.run(cmd, capture_output=True, check=False)\n"
        "        if proc.returncode != 0:\n"
        "            err_s = _clean_msg(proc.stderr.decode('utf-8', 'replace'))\n"
        "            raise RuntimeError(f'rclone_save_failed(rc={proc.returncode}):{err_s}')\n"
        "        dt = max(0.001, time.monotonic() - t0)\n"
        "        _write_status({\n"
        "            'ok': True,\n"
        "            'files': files_scanned,\n"
        "            'bytes': bytes_scanned,\n"
        "            'seconds': round(dt, 3),\n"
        "            'mb_per_s': round((bytes_scanned / 1000000.0) / dt, 3),\n"
        "            'checksum': True,\n"
        "        })\n"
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
    rel_drive = normalize_drive_path(drive_path, remote=remote, allow_root=False, label="--drive")

    eff_worker_jid = _enforce_worker_job_id or (
        str(getattr(ctx, "job_id", None) or "") if getattr(ctx, "is_worker", False) else None
    )
    eff_allow_ds = bool(allow_datasets) and (
        not eff_worker_jid or bool(getattr(policy, "allow_datasets", False))
    )
    _check_save_drive_target(rel_drive, allow_datasets=eff_allow_ds, enforce_worker_job_id=eff_worker_jid)
    check_drive_deny_globs(rel_drive, policy.drive_deny_globs, target_kind="drive", label="save --drive")
    check_drive_deny_globs(clean_src, policy.drive_deny_globs, target_kind="drive", label="save --src")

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


# ---------------------------------------------------------------------------- modular CLI registration (minimal cli.py diff)

def register_drive_cli(c_sub: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    """Register `colab save` and `colab drive-pull` subcommands on the `colab` parser."""
    p_save = c_sub.add_parser(
        "save",
        help="Save files/checkpoints from a Colab runtime to the dedicated Data Drive (default: wfdrive).",
    )
    p_save.add_argument("-s", "--session", required=True, help="Colab runtime session name (wf-...).")
    p_save.add_argument("--src", required=True, help="File or directory on Colab VM (under /content or /tmp).")
    p_save.add_argument(
        "--drive",
        required=True,
        help="Destination path under ZTC_WF_DATA_DRIVE_REMOTE (recommended: ztc-results/<job_id>/<sub>).",
    )
    p_save.add_argument(
        "--allow-datasets",
        action="store_true",
        help="Explicitly allow writing under ztc-datasets/ (refused by default; coordinator only unless frozen).",
    )
    p_save.add_argument("--timeout", type=float, default=1800.0, help="Overall timeout in seconds (default: 1800).")
    p_save.add_argument("--job-id", default=None)
    p_save.add_argument("--json", dest="as_json", action="store_true")
    p_save.add_argument("--state-dir", dest="state_dir_sub", default=None)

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
    """Handle `save` and `drive-pull` subcommands; returns exit code or `None` if not handled."""
    sub = getattr(args, "colab_cmd", None)
    if sub == "save":
        res = drive_save_from_runtime(
            cfg,
            ctx,
            session=args.session,
            src=restore_path_fn(args.src),
            drive_path=restore_path_fn(str(args.drive)).lstrip("/"),
            allow_datasets=bool(args.allow_datasets),
            timeout=float(args.timeout),
        )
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
