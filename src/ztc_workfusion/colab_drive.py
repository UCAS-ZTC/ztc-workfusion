"""Google Drive data cache and Drive-staged transfer for Colab runtimes (v1.2.0).

Design highlights:
- Zero PC disk writes: `cache put` streams `tar -cf -` over SSH directly into a Google Drive v3
  resumable upload (16 MiB chunks by default, rounded to 256 KiB multiples) using 1-chunk RAM lookahead.
- Narrowed OAuth token: mints an access token scoped strictly to
  `https://www.googleapis.com/auth/drive.file` via `refresh_token` grant (verified exact scope
  equality; fails closed if widened; NEVER calls Google's token revoke endpoint).
- Quota project header: sends `x-goog-user-project` on every Drive v3 request (required when using
  OAuth credentials backed by a quota project).
- Local HMAC-SHA256 authentication: every Drive cache entry's `appProperties` carries `ztc_wf_mac`
  keyed by `<state_dir>/colab/cache_hmac.key` (`0600`, never forwarded to `agy` or runtimes), so
  untrusted/tampered Drive metadata cannot poison `fetch` or index rebuilds.
- Isolation & non-redirect: `_NoRedirectHandler` overrides `redirect_request()` -> `None` so
  CPython 3.11+ `308 Resume Incomplete` (and all 3xx redirects) never auto-redirect or leak auth.
- Async single-pass `fetch`: delivers the narrowed `drive.file` token over HTTPS Jupyter Contents
  API (`PUT`) to a `0600` file (never in exec code/history/logs), launches a detached `python3 -I`
  child on Colab that immediately zero-overwrites and unlinks the token BEFORE downloading, streams
  `alt=media` (with `Range` resume) directly into `sha256` + `tarfile.open(mode='r|')`, verifies
  tar SHA-256 and manifest hash, atomically swaps into `<dst>/<base>`, and writes a status JSON
  polled over pure HTTPS (no WebSocket during download).
- Ownership safety: never reads, modifies, or deletes Drive files lacking
  `appProperties.ztc_wf_cache == "1"`. Workers can only `cache rm` entries created by their own job.
"""

from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import hmac
import http.client
import json
import math
import os
import random
import re
import secrets
import shlex
import ssl
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

from .config import DEFAULT_DRIVE_CACHE_GB, WorkfusionConfig
from .fsutil import atomic_write_json, read_json
from .jobstore import JobFiles, is_terminal_value, read_status
from .process_utils import KillOnCloseJob, pid_alive

DRIVE_SCOPE = "https://www.googleapis.com/auth/drive.file"
DEFAULT_DRIVE_API_BASE = "https://www.googleapis.com/drive/v3"
DEFAULT_DRIVE_UPLOAD_BASE = "https://www.googleapis.com/upload/drive/v3"
DEFAULT_TOKEN_URI = "https://oauth2.googleapis.com/token"
ALLOWED_DRIVE_HOSTS = frozenset({"www.googleapis.com"})
ALLOWED_TOKEN_HOSTS = frozenset({"oauth2.googleapis.com", "www.googleapis.com"})
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})

DRIVE_CHUNK_QUANTUM = 256 * 1024  # 256 KiB (Drive v3 resumable upload requirement)
DEFAULT_DRIVE_CHUNK_BYTES = 16 * 1024 * 1024  # 16 MiB
MIN_DRIVE_CHUNK_BYTES = DRIVE_CHUNK_QUANTUM
MAX_DRIVE_CHUNK_BYTES = 64 * 1024 * 1024
DRIVE_AUTO_THRESHOLD_BYTES = 32 * 1024 * 1024  # 32 MiB (`push --via auto` threshold)

CACHE_FOLDER_NAME = "ztc-wf-cache"
CACHE_FOLDER_MIME = "application/vnd.google-apps.folder"
CACHE_TAR_MIME = "application/x-tar"

APP_PROP_CACHE = "ztc_wf_cache"
APP_PROP_ROOT = "ztc_wf_cache_root"
APP_PROP_KEY = "ztc_wf_key"
APP_PROP_NAME = "ztc_wf_name"
APP_PROP_BASE = "ztc_wf_base"
APP_PROP_TAR_SHA = "ztc_wf_tar_sha"
APP_PROP_TAR_MD5 = "ztc_wf_tar_md5"
APP_PROP_COMPLETE = "ztc_wf_complete"
APP_PROP_EPHEMERAL = "ztc_wf_ephemeral"
APP_PROP_JOB = "ztc_wf_job"
APP_PROP_SRC_FILES = "ztc_wf_files"
APP_PROP_SRC_BYTES = "ztc_wf_src_bytes"
APP_PROP_DEREF = "ztc_wf_deref"
APP_PROP_MAC = "ztc_wf_mac"

CACHE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
DRIVE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{4,128}$")
KEY_FULL_RE = re.compile(r"^[0-9a-f]{64}$")
KEY_PREFIX_RE = re.compile(r"^[0-9a-f]{8,64}$")
_QUOTA_PROJ_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{1,127}$")
_RANGE_HDR_RE = re.compile(r"^bytes=0-(\d+)$")
_UPLOAD_ID_RE = re.compile(r"([?&](?:upload_id|access_token|key)=)[^&\s'\"]+", re.IGNORECASE)

_LOCK_LEVEL_DRIVE_CACHE = 5
_RESERVATION_STALE_S = 12 * 3600.0
_MAX_CHUNK_RETRIES = 5
_MAX_UPLOAD_RESTARTS = 2
_TOKEN_REFRESH_MARGIN_S = 120.0
_FILE_FIELDS = "id,name,size,md5Checksum,trashed,createdTime,modifiedTime,parents,appProperties"
_LIST_FIELDS = f"nextPageToken,files({_FILE_FIELDS})"

_RETRYABLE_REASONS = frozenset({
    "rateLimitExceeded",
    "userRateLimitExceeded",
    "downloadQuotaExceeded",
    "backendError",
    "internalError",
    "sharingRateLimitExceeded",
})

# Isolated shim executed with `<colab_python> -I -c ...` to mint a narrowed `drive.file` token
# using colab-cli's existing OAuth2 refresh_token. NEVER logs credentials or calls revoke!
_MINT_DRIVE_TOKEN_SHIM = r"""
import json, os, ssl, sys, urllib.error, urllib.parse, urllib.request

def _fail(msg):
    sys.stderr.write(msg + "\n")
    sys.exit(2)

expected_scope = sys.argv[1]
token_uri_override = sys.argv[2] if len(sys.argv) > 2 else ""
allow_loopback = (sys.argv[3] == "1") if len(sys.argv) > 3 else False
cli_config = sys.argv[4] if len(sys.argv) > 4 else ""
if cli_config:
    os.environ["COLAB_CLI_CONFIG"] = cli_config

try:
    from colab_cli.auth import get_credentials
    auth_res = get_credentials()
    creds = getattr(auth_res, "credentials", auth_res)
except Exception as exc:
    _fail(f"Failed to load colab-cli OAuth credentials: {type(exc).__name__}")

rt = getattr(creds, "refresh_token", None)
cid = getattr(creds, "client_id", None)
csec = getattr(creds, "client_secret", None)
turi = token_uri_override or getattr(creds, "token_uri", None) or "https://oauth2.googleapis.com/token"
if not rt or not cid:
    _fail("colab-cli credentials lack refresh_token or client_id (ADC credentials are not supported for scope narrowing).")

pu = urllib.parse.urlsplit(str(turi))
host = (pu.hostname or "").lower()
if allow_loopback and host in ("127.0.0.1", "localhost", "::1") and pu.scheme in ("http", "https"):
    pass
elif pu.scheme == "https" and host in ("oauth2.googleapis.com", "www.googleapis.com"):
    pass
else:
    _fail(f"Refused untrusted OAuth token_uri host: {host!r}")

class _NoRedir(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None

cafile = os.environ.get("SSL_CERT_FILE") or os.environ.get("REQUESTS_CA_BUNDLE") or os.environ.get("CURL_CA_BUNDLE")
ctx = ssl.create_default_context(cafile=cafile) if (cafile and os.path.isfile(cafile)) else ssl.create_default_context()
handlers = [_NoRedir(), urllib.request.HTTPSHandler(context=ctx)]
if allow_loopback and host in ("127.0.0.1", "localhost", "::1"):
    handlers.insert(0, urllib.request.ProxyHandler({}))
opener = urllib.request.build_opener(*handlers)

form = {
    "grant_type": "refresh_token",
    "refresh_token": rt,
    "client_id": cid,
    "scope": expected_scope,
}
if csec:
    form["client_secret"] = csec
body = urllib.parse.urlencode(form).encode("ascii")
req = urllib.request.Request(
    str(turi),
    data=body,
    method="POST",
    headers={"Content-Type": "application/x-www-form-urlencoded", "Accept": "application/json"},
)
try:
    with opener.open(req, timeout=30.0) as resp:
        data = json.loads(resp.read(65536).decode("utf-8", "replace"))
except urllib.error.HTTPError as exc:
    code = exc.code
    err_tag = ""
    try:
        eb = json.loads(exc.read(4096).decode("utf-8", "replace"))
        err_tag = str(eb.get("error") or "")
    except Exception:
        pass
    _fail(f"OAuth token endpoint returned HTTP {code} ({err_tag or 'error'}).")
except Exception as exc:
    _fail(f"OAuth token request failed: {type(exc).__name__}")

tok = data.get("access_token")
scope_raw = str(data.get("scope") or "").strip()
expires_in = data.get("expires_in", 3599)
if not isinstance(tok, str) or not tok.strip():
    _fail("OAuth token endpoint returned empty access_token.")
sys.stdout.write(json.dumps({
    "access_token": tok.strip(),
    "scope": scope_raw,
    "expires_in": int(expires_in) if isinstance(expires_in, (int, float)) else 3599,
}))
""".strip()


@dataclass(frozen=True)
class NarrowedToken:
    """Short-lived OAuth2 access token strictly scoped to `drive.file`."""

    access_token: str = dataclasses.field(repr=False)
    scope: str
    expires_at: float

    def remaining_s(self) -> float:
        return self.expires_at - time.monotonic()


TokenProvider = Callable[[], NarrowedToken]


def _redact_drive_url(text: str) -> str:
    return _UPLOAD_ID_RE.sub(r"\1<REDACTED>", str(text or ""))


def _ssl_context_for_env() -> ssl.SSLContext:
    """Honor `SSL_CERT_FILE`, `REQUESTS_CA_BUNDLE`, or `CURL_CA_BUNDLE` (e.g., proxy CA bundle)."""
    for var in ("SSL_CERT_FILE", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE"):
        cand = os.environ.get(var)
        if cand and os.path.isfile(cand):
            return ssl.create_default_context(cafile=cand)
    return ssl.create_default_context()


def _validate_drive_url(url: str, *, allow_loopback: bool) -> urllib.parse.SplitResult:
    from .colab import ColabPolicyError

    pu = urllib.parse.urlsplit(str(url or "").strip())
    host = (pu.hostname or "").lower()
    if not host or pu.username or pu.password:
        raise ColabPolicyError("Invalid Drive URL (missing host or embedded credentials).")
    if allow_loopback and host in _LOOPBACK_HOSTS and pu.scheme in ("http", "https"):
        return pu
    if pu.scheme == "https" and host in ALLOWED_DRIVE_HOSTS:
        return pu
    raise ColabPolicyError(f"Refused untrusted Drive endpoint host: {host!r}.")


def _is_loopback_url(url: str) -> bool:
    host = (urllib.parse.urlsplit(str(url or "")).hostname or "").lower()
    return host in _LOOPBACK_HOSTS


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Fail-closed redirect handler.

    Overrides `redirect_request` -> `None` so ALL 3xx responses — including CPython 3.11+'s
    `http_error_308` (class alias of `http_error_302`) — raise `HTTPError` cleanly without
    following `Location` or forwarding auth headers.
    """

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        return None


def _build_token_mint_env() -> dict[str, str]:
    """Minimal safe env for `_MINT_DRIVE_TOKEN_SHIM`, preserving system proxy / CA vars."""
    from .colab_relay import build_clean_runner_subprocess_env

    env = build_clean_runner_subprocess_env()
    for k in (
        "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY",
        "http_proxy", "https_proxy", "no_proxy",
        "SSL_CERT_FILE", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE",
        "APPDATA", "LOCALAPPDATA", "USERPROFILE", "HOME", "XDG_CONFIG_HOME",
    ):
        v = os.environ.get(k)
        if v:
            env[k] = v
    return env


def _verify_narrowed_scope(token: NarrowedToken) -> NarrowedToken:
    from .colab import ColabError

    scopes = set(str(token.scope or "").split())
    if scopes != {DRIVE_SCOPE}:
        raise ColabError(
            "Refused OAuth token: returned scope does not strictly equal "
            f"'{DRIVE_SCOPE}' (got {sorted(scopes)!r})."
        )
    if not token.access_token or any(ch in token.access_token for ch in "\r\n\x00 "):
        raise ColabError("Refused OAuth token: empty or malformed access_token.")
    return token


def mint_drive_file_token(
    config: WorkfusionConfig,
    policy: Optional[Any] = None,
    *,
    token_uri_override: Optional[str] = None,
    timeout: float = 40.0,
) -> NarrowedToken:
    """Mint a short-lived OAuth2 access token strictly scoped to `drive.file`.

    Runs `_MINT_DRIVE_TOKEN_SHIM` inside `google-colab-cli`'s isolated Python (`-I`) with
    `cwd=<state_dir>/colab/relay_work`. Fails closed unless returned `scope` equals `drive.file`.
    """
    from .colab import ColabClient, ColabError, ColabPolicyError

    colab_py = config.colab_python
    if not colab_py:
        client = ColabClient(config, policy=policy)
        colab_py = getattr(client, "_shim_python", None)
    if not colab_py or not Path(colab_py).is_file():
        raise ColabPolicyError(
            "Cannot locate google-colab-cli Python runtime to mint a narrowed drive.file token. "
            "Install `google-colab-cli` or configure ZTC_WF_COLAB_CLI."
        )

    eff_turi = token_uri_override or config.drive_token_uri or ""
    if eff_turi:
        pu = urllib.parse.urlsplit(eff_turi)
        host = (pu.hostname or "").lower()
        ok_lb = config.allow_loopback_colab_url and host in _LOOPBACK_HOSTS and pu.scheme in ("http", "https")
        ok_prod = pu.scheme == "https" and host in ALLOWED_TOKEN_HOSTS
        if not (ok_lb or ok_prod):
            raise ColabPolicyError(f"Refused untrusted token_uri host: {host!r}.")

    cli_cfg = ""
    if policy is not None and getattr(policy, "cli_config", None):
        cli_cfg = str(policy.cli_config)
    elif config.colab_cli_config is not None:
        cli_cfg = str(config.colab_cli_config)

    work_dir = config.colab_relay_work_dir
    work_dir.mkdir(parents=True, exist_ok=True)
    argv = [
        str(colab_py),
        "-I",
        "-c",
        _MINT_DRIVE_TOKEN_SHIM,
        DRIVE_SCOPE,
        eff_turi,
        "1" if config.allow_loopback_colab_url else "0",
        cli_cfg,
    ]
    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            argv,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=_build_token_mint_env(),
            cwd=str(work_dir),
            timeout=max(5.0, float(timeout)),
            check=False,
        )
    except subprocess.TimeoutExpired:
        raise ColabError(f"Timed out minting narrowed drive.file token after {timeout:.0f}s.") from None
    except OSError as exc:
        raise ColabError(f"Failed to launch Python for drive.file token minting: {type(exc).__name__}") from None

    if proc.returncode != 0:
        from .colab import sanitize_diagnostic

        err_msg = sanitize_diagnostic(proc.stderr.decode("utf-8", "replace").strip(), limit=220)
        raise ColabError(err_msg or f"Failed to mint narrowed drive.file token (rc={proc.returncode}).")

    try:
        obj = json.loads(proc.stdout.decode("utf-8"))
    except ValueError:
        raise ColabError("Malformed JSON returned while minting drive.file token.") from None
    if not isinstance(obj, dict):
        raise ColabError("Unexpected response type while minting drive.file token.")

    ttl = max(60, min(int(obj.get("expires_in") or 3599), 86400))
    tok = NarrowedToken(
        access_token=str(obj.get("access_token") or "").strip(),
        scope=str(obj.get("scope") or "").strip(),
        expires_at=t0 + float(ttl),
    )
    return _verify_narrowed_scope(tok)


# ---------------------------------------------------------------------------- Local HMAC-SHA256 authentication

def load_or_create_hmac_key(config: WorkfusionConfig) -> bytes:
    """Load or atomically create `<state_dir>/colab/cache_hmac.key` (current-user ACL on Windows / `0600` POSIX)."""
    from .colab import ColabError
    from .colab_relay import _is_reparse_point_win
    from .fsutil import restrict_file_to_current_user

    key_path = config.colab_drive_hmac_key_file
    key_path.parent.mkdir(parents=True, exist_ok=True)
    if _is_reparse_point_win(key_path.parent) or (key_path.exists() and _is_reparse_point_win(key_path)):
        raise ColabError("Refused: Drive cache HMAC key path is a symlink or reparse point.")

    for attempt_k in range(10):
        if key_path.exists():
            raw = key_path.read_text(encoding="ascii").strip()
            if not raw and attempt_k < 9:
                # Concurrent creator just opened O_EXCL and is finishing write+fsync.
                time.sleep(0.03)
                continue
            try:
                kb = bytes.fromhex(raw)
            except ValueError:
                raise ColabError("Drive cache HMAC key file is corrupted (expected 64 hex chars).") from None
            if len(kb) < 32:
                raise ColabError("Drive cache HMAC key file is too short (< 32 bytes).")
            return kb
        candidate = secrets.token_bytes(32)
        flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_BINARY", 0)
        try:
            fd = os.open(str(key_path), flags, 0o600)
        except FileExistsError:
            continue
        try:
            os.write(fd, (candidate.hex() + "\n").encode("ascii"))
            with contextlib.suppress(OSError):
                os.fsync(fd)
        finally:
            os.close(fd)
        restrict_file_to_current_user(key_path)
        return candidate
    raise ColabError("Could not initialize Drive cache HMAC key file.")


def compute_entry_mac(
    hmac_key: bytes,
    *,
    file_id: str,
    manifest_key: str,
    size: int,
    md5_hex: str,
    tar_sha256: str,
    base_name: str,
    name: str = "",
    job_id: str = "",
    ephemeral: bool = False,
    dereference: bool = True,
) -> str:
    """Compute local HMAC-SHA256 (`v2|`) over identity, integrity, alias, owner, and flags."""
    eph_flag = "1" if ephemeral else "0"
    suffix = "" if dereference else "|noderef"
    msg = (
        f"v2|{file_id}|{manifest_key.lower()}|{int(size)}|"
        f"{md5_hex.lower()}|{tar_sha256.lower()}|{base_name}|"
        f"{name or ''}|{job_id or ''}|{eph_flag}{suffix}"
    ).encode("utf-8")
    return hmac.new(hmac_key, msg, hashlib.sha256).hexdigest()


def verify_entry_mac(hmac_key: bytes, meta: dict[str, Any]) -> tuple[bool, list[str]]:
    """Verify Drive `files.get`/`files.list` metadata integrity + local `ztc_wf_mac`."""
    reasons: list[str] = []
    if not isinstance(meta, dict):
        return False, ["invalid_metadata"]
    fid = str(meta.get("id") or "")
    if not DRIVE_ID_RE.match(fid):
        reasons.append("invalid_file_id")
    if meta.get("trashed") is True:
        reasons.append("trashed")
    props = meta.get("appProperties")
    if not isinstance(props, dict):
        return False, reasons + ["missing_appProperties"]
    if props.get(APP_PROP_CACHE) != "1":
        reasons.append("not_ztc_wf_cache")
    if props.get(APP_PROP_COMPLETE) != "1":
        reasons.append("incomplete")
    mkey = str(props.get(APP_PROP_KEY) or "")
    if not KEY_FULL_RE.match(mkey):
        reasons.append("invalid_manifest_key")
    tar_sha = str(props.get(APP_PROP_TAR_SHA) or "")
    if not KEY_FULL_RE.match(tar_sha):
        reasons.append("invalid_tar_sha")
    base_name = str(props.get(APP_PROP_BASE) or "")
    if not base_name or "/" in base_name or "\\" in base_name or base_name in (".", ".."):
        reasons.append("invalid_base_name")
    deref_raw = props.get(APP_PROP_DEREF)
    if deref_raw not in (None, "1", "0"):
        reasons.append("invalid_deref_flag")
    deref_flag = (deref_raw != "0")
    try:
        sz = int(meta.get("size"))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        sz = -1
    if sz <= 0:
        reasons.append("invalid_size")
    md5_srv = str(meta.get("md5Checksum") or "").lower()
    md5_prop = str(props.get(APP_PROP_TAR_MD5) or "").lower()
    if not re.fullmatch(r"[0-9a-f]{32}", md5_srv):
        reasons.append("missing_server_md5")
    elif md5_prop and md5_srv != md5_prop:
        reasons.append("md5_mismatch")
    stored_mac = str(props.get(APP_PROP_MAC) or "").lower()
    if not KEY_FULL_RE.match(stored_mac):
        reasons.append("missing_or_invalid_mac")
    elif not reasons:
        expected = compute_entry_mac(
            hmac_key,
            file_id=fid,
            manifest_key=mkey,
            size=sz,
            md5_hex=md5_srv,
            tar_sha256=tar_sha,
            base_name=base_name,
            name=str(props.get(APP_PROP_NAME) or ""),
            job_id=str(props.get(APP_PROP_JOB) or ""),
            ephemeral=(props.get(APP_PROP_EPHEMERAL) == "1"),
            dereference=deref_flag,
        )
        if not hmac.compare_digest(stored_mac, expected):
            reasons.append("mac_mismatch")
    return (len(reasons) == 0), reasons


def _validate_cache_name(name: Optional[str]) -> Optional[str]:
    from .colab import ColabPolicyError

    if name is None:
        return None
    s = str(name).strip()
    if not s:
        return None
    if not CACHE_NAME_RE.match(s):
        raise ColabPolicyError(
            f"Invalid cache name {name!r}: must match ^[A-Za-z0-9][A-Za-z0-9._-]{{0,63}}$."
        )
    if len(s.encode("utf-8")) > 96:
        raise ColabPolicyError(f"Cache name too long (max 96 UTF-8 bytes): {name!r}.")
    return s


def _require_quota_project(config: WorkfusionConfig) -> str:
    from .colab import ColabPolicyError

    qp = (config.colab_quota_project or "").strip()
    if not qp:
        raise ColabPolicyError(
            "Google Drive cache requires ZTC_WF_COLAB_QUOTA_PROJECT (GCP quota project with Drive API enabled). "
            "Set ZTC_WF_COLAB_QUOTA_PROJECT in local.env or the environment."
        )
    if not _QUOTA_PROJ_RE.match(qp):
        raise ColabPolicyError("Invalid ZTC_WF_COLAB_QUOTA_PROJECT format.")
    return qp


def _round_chunk_bytes(chunk_bytes: int) -> int:
    c = int(chunk_bytes)
    if c < MIN_DRIVE_CHUNK_BYTES:
        c = MIN_DRIVE_CHUNK_BYTES
    if c > MAX_DRIVE_CHUNK_BYTES:
        c = MAX_DRIVE_CHUNK_BYTES
    c = (c // DRIVE_CHUNK_QUANTUM) * DRIVE_CHUNK_QUANTUM
    return max(DRIVE_CHUNK_QUANTUM, c)


def _escape_drive_q(value: str) -> str:
    return value.replace("\\", "\\\\").replace("'", "\\'")


def _parse_google_api_error(raw_body: bytes) -> tuple[str, str]:
    """Return `(reason, message)` from a Google API JSON error body."""
    try:
        obj = json.loads(raw_body.decode("utf-8", "replace"))
    except ValueError:
        return "", ""
    err = obj.get("error") if isinstance(obj, dict) else None
    if not isinstance(err, dict):
        return "", ""
    msg = str(err.get("message") or "")
    reason = ""
    errs = err.get("errors")
    if isinstance(errs, list) and errs and isinstance(errs[0], dict):
        reason = str(errs[0].get("reason") or "")
    if not reason:
        details = err.get("details")
        if isinstance(details, list):
            for d in details:
                if isinstance(d, dict) and d.get("reason"):
                    reason = str(d["reason"])
                    break
    if not reason:
        reason = str(err.get("status") or "")
    return reason, msg


def _parse_range_end(range_hdr: Optional[str]) -> Optional[int]:
    if not range_hdr:
        return None
    m = _RANGE_HDR_RE.match(range_hdr.strip())
    return int(m.group(1)) if m else None


# ---------------------------------------------------------------------------- Pure-stdlib Google Drive v3 client

from .colab import ColabError as _ColabErrorBase


class DriveApiError(_ColabErrorBase):
    """Structured Drive HTTP error (subclass of `ColabError`; never carries raw tokens or upload_id)."""

    def __init__(self, message: str, *, status: Optional[int] = None, reason: str = "") -> None:
        super().__init__(message)
        self.status = status
        self.reason = reason


class DriveClient:
    """Minimal stdlib Google Drive v3 REST + resumable-upload client.

    - Strictly enforces HTTPS + `www.googleapis.com` (loopback only when `allow_loopback=True`).
    - Disables ALL redirects via `_NoRedirectHandler` (including CPython 3.11+ `308`).
    - Uses `add_unredirected_header` for `Authorization` and `x-goog-user-project`.
    - Supports `PATCH` with automatic fallback to `POST` + `X-HTTP-Method-Override: PATCH` on 403/405.
    - Auto-refreshes narrowed `drive.file` token once on HTTP 401 or when TTL < 120s.
    """

    def __init__(
        self,
        *,
        quota_project: str,
        token_provider: TokenProvider,
        api_base: str = DEFAULT_DRIVE_API_BASE,
        upload_base: str = DEFAULT_DRIVE_UPLOAD_BASE,
        allow_loopback: bool = False,
        default_timeout: float = 60.0,
    ) -> None:
        self.quota_project = quota_project
        self._token_provider = token_provider
        self.api_base = api_base.rstrip("/")
        self.upload_base = upload_base.rstrip("/")
        self.allow_loopback = bool(allow_loopback)
        self.default_timeout = float(default_timeout)
        _validate_drive_url(self.api_base, allow_loopback=self.allow_loopback)
        _validate_drive_url(self.upload_base, allow_loopback=self.allow_loopback)

        self._tok_lock = threading.Lock()
        self._token: Optional[NarrowedToken] = None
        self._seen_tokens: set[str] = set()
        self._prefer_patch_override = False
        self._ssl_ctx = _ssl_context_for_env()

        handlers: list[Any] = [_NoRedirectHandler(), urllib.request.HTTPSHandler(context=self._ssl_ctx)]
        self._opener_proxy = urllib.request.build_opener(*handlers)
        self._opener_direct = urllib.request.build_opener(
            urllib.request.ProxyHandler({}), *handlers
        )

    def _opener_for(self, url: str) -> urllib.request.OpenerDirector:
        if self.allow_loopback and _is_loopback_url(url):
            return self._opener_direct
        return self._opener_proxy

    def extra_secrets(self) -> tuple[str, ...]:
        with self._tok_lock:
            return tuple(self._seen_tokens)

    def get_token(self, *, force_refresh: bool = False) -> NarrowedToken:
        with self._tok_lock:
            if not force_refresh and self._token is not None and self._token.remaining_s() > _TOKEN_REFRESH_MARGIN_S:
                return self._token
        fresh = _verify_narrowed_scope(self._token_provider())
        with self._tok_lock:
            self._token = fresh
            self._seen_tokens.add(fresh.access_token)
            return fresh

    def _format_error(self, method: str, status: Optional[int], reason: str, raw_msg: str) -> str:
        from .colab import sanitize_diagnostic

        clean_msg = sanitize_diagnostic(
            _redact_drive_url(raw_msg), limit=180, extra_secrets=self.extra_secrets()
        )
        if reason in ("USER_PROJECT_DENIED", "SERVICE_DISABLED", "accessNotConfigured"):
            return (
                f"Drive API {method} rejected (HTTP {status}, {reason}): verify Google Drive API is enabled "
                "on ZTC_WF_COLAB_QUOTA_PROJECT and the account has `serviceusage.services.use` permission."
            )
        if reason == "cannotDownloadAbusiveFile":
            return f"Drive refused download (HTTP {status}, cannotDownloadAbusiveFile); not bypassed."
        if reason == "storageQuotaExceeded":
            return f"Google Drive account storage quota exceeded (HTTP {status}): {clean_msg}"
        if status is not None:
            tag = f", {reason}" if reason else ""
            return f"Drive API {method} HTTP {status}{tag}: {clean_msg or 'request failed'}"
        return f"Drive API {method} error: {clean_msg or 'network failure'}"

    def _request_raw(
        self,
        method: str,
        url: str,
        *,
        body: Optional[bytes] = None,
        headers: Optional[dict[str, str]] = None,
        timeout: Optional[float] = None,
        accept_statuses: frozenset[int] = frozenset(),
        retry_transient: bool = True,
        max_attempts: int = 4,
    ) -> tuple[int, dict[str, str], bytes]:
        _validate_drive_url(url, allow_loopback=self.allow_loopback)
        eff_to = float(self.default_timeout if timeout is None else timeout)
        refreshed = False
        attempt = 0
        while True:
            attempt += 1
            tok = self.get_token(force_refresh=False)
            req_headers = {"Accept": "application/json"}
            if headers:
                req_headers.update(headers)
            req = urllib.request.Request(url, data=body, method=method, headers=req_headers)
            req.add_unredirected_header("Authorization", f"Bearer {tok.access_token}")
            req.add_unredirected_header("x-goog-user-project", self.quota_project)
            opener = self._opener_for(url)
            try:
                with opener.open(req, timeout=eff_to) as resp:
                    status = int(resp.status)
                    hdrs = {k.lower(): v for k, v in resp.headers.items()}
                    data = resp.read()
                    return status, hdrs, data
            except urllib.error.HTTPError as exc:
                status = int(exc.code)
                hdrs = {k.lower(): v for k, v in exc.headers.items()} if exc.headers else {}
                raw_err = b""
                with contextlib.suppress(Exception):
                    raw_err = exc.read(16384)
                with contextlib.suppress(Exception):
                    exc.close()
                if status in accept_statuses:
                    return status, hdrs, raw_err
                if status == 401 and not refreshed:
                    refreshed = True
                    self.get_token(force_refresh=True)
                    continue
                reason, msg = _parse_google_api_error(raw_err)
                is_transient = status in (408, 429, 500, 502, 503, 504) or (
                    status == 403 and reason in _RETRYABLE_REASONS
                )
                if retry_transient and is_transient and attempt < max_attempts:
                    backoff = min(20.0, (0.6 * (2 ** (attempt - 1))) + random.uniform(0.05, 0.4))
                    time.sleep(backoff)
                    continue
                raise DriveApiError(
                    self._format_error(method, status, reason, msg),
                    status=status,
                    reason=reason,
                ) from None
            except (urllib.error.URLError, http.client.HTTPException, OSError, TimeoutError) as exc:
                if retry_transient and attempt < max_attempts:
                    backoff = min(20.0, (0.6 * (2 ** (attempt - 1))) + random.uniform(0.05, 0.4))
                    time.sleep(backoff)
                    continue
                raise DriveApiError(
                    self._format_error(method, None, "", f"{type(exc).__name__}: {exc}"),
                    status=None,
                ) from None

    def _json_request(
        self,
        method: str,
        path: str,
        *,
        query: Optional[dict[str, str]] = None,
        payload: Optional[dict[str, Any]] = None,
        headers: Optional[dict[str, str]] = None,
        timeout: Optional[float] = None,
        accept_statuses: frozenset[int] = frozenset(),
    ) -> tuple[int, dict[str, Any]]:
        url = f"{self.api_base}/{path.lstrip('/')}"
        if query:
            url += "?" + urllib.parse.urlencode(query)
        req_hdrs = dict(headers or {})
        body: Optional[bytes] = None
        if payload is not None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            req_hdrs["Content-Type"] = "application/json; charset=utf-8"
        status, _, raw = self._request_raw(
            method, url, body=body, headers=req_hdrs, timeout=timeout, accept_statuses=accept_statuses
        )
        if not raw:
            return status, {}
        try:
            obj = json.loads(raw.decode("utf-8", "replace"))
        except ValueError:
            obj = {}
        return status, obj if isinstance(obj, dict) else {}

    def about_quota(self, *, timeout: float = 20.0) -> Optional[dict[str, Optional[int]]]:
        """Best-effort Drive storage quota check (`limit`, `usage`, `usageInDrive`, `usageInDriveTrash`)."""
        try:
            _, data = self._json_request("GET", "about", query={"fields": "storageQuota"}, timeout=timeout)
        except DriveApiError:
            return None
        sq = data.get("storageQuota")
        if not isinstance(sq, dict):
            return None

        def _int_or_none(v: Any) -> Optional[int]:
            try:
                iv = int(v)
                return iv if iv >= 0 else None
            except (TypeError, ValueError):
                return None

        return {
            "limit": _int_or_none(sq.get("limit")),
            "usage": _int_or_none(sq.get("usage")),
            "usageInDrive": _int_or_none(sq.get("usageInDrive")),
            "usageInDriveTrash": _int_or_none(sq.get("usageInDriveTrash")),
        }

    def ensure_cache_folder(self) -> str:
        """Return the oldest non-trashed `ztc-wf-cache` folder owned by this tool, creating if absent."""
        q = (
            f"name = '{_escape_drive_q(CACHE_FOLDER_NAME)}' "
            f"and mimeType = '{CACHE_FOLDER_MIME}' "
            "and trashed = false "
            f"and appProperties has {{ key='{APP_PROP_ROOT}' and value='1' }}"
        )
        _, data = self._json_request(
            "GET",
            "files",
            query={
                "q": q,
                "spaces": "drive",
                "pageSize": "50",
                "fields": "files(id,name,createdTime,appProperties)",
                "orderBy": "createdTime asc",
            },
        )
        files = [f for f in (data.get("files") or []) if isinstance(f, dict) and DRIVE_ID_RE.match(str(f.get("id") or ""))]
        if files:
            files.sort(key=lambda f: (str(f.get("createdTime") or ""), str(f.get("id") or "")))
            return str(files[0]["id"])
        _, created = self._json_request(
            "POST",
            "files",
            query={"fields": "id,name,createdTime,appProperties"},
            payload={
                "name": CACHE_FOLDER_NAME,
                "mimeType": CACHE_FOLDER_MIME,
                "appProperties": {APP_PROP_ROOT: "1"},
            },
        )
        fid = str(created.get("id") or "")
        if not DRIVE_ID_RE.match(fid):
            raise DriveApiError("Drive returned invalid folder ID when creating ztc-wf-cache.")
        return fid

    def list_cache_files(self, *, include_trashed: bool = False) -> list[dict[str, Any]]:
        """List ALL Drive files tagged `appProperties.ztc_wf_cache == '1'` (across all folders)."""
        q = f"appProperties has {{ key='{APP_PROP_CACHE}' and value='1' }}"
        if not include_trashed:
            q += " and trashed = false"
        out: list[dict[str, Any]] = []
        page_token: Optional[str] = None
        for _ in range(100):  # bounded pagination
            query: dict[str, str] = {
                "q": q,
                "spaces": "drive",
                "pageSize": "200",
                "fields": _LIST_FIELDS,
            }
            if page_token:
                query["pageToken"] = page_token
            _, data = self._json_request("GET", "files", query=query)
            items = data.get("files") or []
            if isinstance(items, list):
                for it in items:
                    if isinstance(it, dict) and DRIVE_ID_RE.match(str(it.get("id") or "")):
                        out.append(it)
            nxt = data.get("nextPageToken")
            if not isinstance(nxt, str) or not nxt:
                break
            page_token = nxt
        return out

    def get_file(self, file_id: str, *, timeout: float = 30.0) -> Optional[dict[str, Any]]:
        """Strongly consistent point lookup via `files.get`. Returns `None` on HTTP 404."""
        if not DRIVE_ID_RE.match(str(file_id or "")):
            return None
        status, data = self._json_request(
            "GET",
            f"files/{urllib.parse.quote(file_id, safe='')}",
            query={"fields": _FILE_FIELDS},
            timeout=timeout,
            accept_statuses=frozenset({404}),
        )
        if status == 404:
            return None
        return data

    def patch_file_metadata(self, file_id: str, payload: dict[str, Any], *, timeout: float = 30.0) -> dict[str, Any]:
        """Update file metadata, falling back to `POST` + `X-HTTP-Method-Override: PATCH` on 403/405."""
        path = f"files/{urllib.parse.quote(file_id, safe='')}"
        query = {"fields": _FILE_FIELDS}
        if not self._prefer_patch_override:
            try:
                _, data = self._json_request("PATCH", path, query=query, payload=payload, timeout=timeout)
                return data
            except DriveApiError as exc:
                if exc.status not in (403, 405):
                    raise
                self._prefer_patch_override = True
        _, data = self._json_request(
            "POST",
            path,
            query=query,
            payload=payload,
            headers={"X-HTTP-Method-Override": "PATCH"},
            timeout=timeout,
        )
        return data

    def delete_file(self, file_id: str, *, timeout: float = 30.0) -> bool:
        """Permanently delete a Drive file. Returns `True` on 200/204/404."""
        if not DRIVE_ID_RE.match(str(file_id or "")):
            return False
        status, _ = self._json_request(
            "DELETE",
            f"files/{urllib.parse.quote(file_id, safe='')}",
            timeout=timeout,
            accept_statuses=frozenset({200, 204, 404}),
        )
        return status in (200, 204, 404)

    def start_resumable_upload(self, metadata: dict[str, Any], *, timeout: float = 45.0) -> str:
        """Initiate a Google Drive v3 resumable upload session and return the validated session URI."""
        url = (
            f"{self.upload_base}/files?"
            + urllib.parse.urlencode({"uploadType": "resumable", "fields": _FILE_FIELDS})
        )
        body = json.dumps(metadata, ensure_ascii=False).encode("utf-8")
        headers = {
            "Content-Type": "application/json; charset=utf-8",
            "X-Upload-Content-Type": CACHE_TAR_MIME,
        }
        status, hdrs, _ = self._request_raw("POST", url, body=body, headers=headers, timeout=timeout)
        loc = hdrs.get("location") or ""
        if status not in (200, 201) or not loc:
            raise DriveApiError(f"Drive did not return resumable upload Location (HTTP {status}).", status=status)
        _validate_drive_url(loc, allow_loopback=self.allow_loopback)
        return loc

    def upload_chunk(
        self,
        session_uri: str,
        data: bytes,
        offset: int,
        *,
        total_bytes: Optional[int] = None,
        timeout: float = 180.0,
    ) -> tuple[int, Optional[int], Optional[dict[str, Any]]]:
        """Upload one chunk to `session_uri`.

        Returns `(status, range_end, file_meta)`:
        - `status == 308`: `range_end` is the last acknowledged byte index (or `None` if no Range header).
        - `status in (200, 201)`: `file_meta` is the parsed Drive file JSON.
        """
        end = offset + len(data) - 1
        tot_s = "*" if total_bytes is None else str(int(total_bytes))
        headers = {
            "Content-Type": CACHE_TAR_MIME,
            "Content-Length": str(len(data)),
            "Content-Range": f"bytes {offset}-{end}/{tot_s}",
        }
        status, hdrs, raw = self._request_raw(
            "PUT",
            session_uri,
            body=data,
            headers=headers,
            timeout=timeout,
            accept_statuses=frozenset({200, 201, 308}),
            retry_transient=False,  # caller handles status query & range resume!
            max_attempts=1,
        )
        if status == 308:
            return 308, _parse_range_end(hdrs.get("range")), None
        meta = json.loads(raw.decode("utf-8", "replace")) if raw else {}
        return status, None, (meta if isinstance(meta, dict) else {})

    def query_upload_status(
        self,
        session_uri: str,
        *,
        total_bytes: Optional[int] = None,
        timeout: float = 45.0,
    ) -> tuple[int, Optional[int], Optional[dict[str, Any]]]:
        """Query current offset (`Content-Range: bytes */*` or `bytes */<total>`).

        Handles BOTH `308 Resume Incomplete` and `200`/`201` (when the prior chunk actually completed!).
        """
        tot_s = "*" if total_bytes is None else str(int(total_bytes))
        headers = {
            "Content-Length": "0",
            "Content-Range": f"bytes */{tot_s}",
        }
        status, hdrs, raw = self._request_raw(
            "PUT",
            session_uri,
            body=b"",
            headers=headers,
            timeout=timeout,
            accept_statuses=frozenset({200, 201, 308}),
            retry_transient=False,
            max_attempts=1,
        )
        if status == 308:
            return 308, _parse_range_end(hdrs.get("range")), None
        meta = json.loads(raw.decode("utf-8", "replace")) if raw else {}
        return status, None, (meta if isinstance(meta, dict) else {})

    def cancel_resumable_upload(self, session_uri: str) -> None:
        with contextlib.suppress(Exception):
            self._request_raw(
                "DELETE",
                session_uri,
                timeout=15.0,
                accept_statuses=frozenset({200, 204, 404, 410, 499}),
                retry_transient=False,
                max_attempts=1,
            )


def _make_drive_client(
    config: WorkfusionConfig,
    policy: Optional[Any],
    *,
    token_provider: Optional[TokenProvider] = None,
) -> DriveClient:
    qp = _require_quota_project(config)
    prov = token_provider or (lambda: mint_drive_file_token(config, policy))
    return DriveClient(
        quota_project=qp,
        token_provider=prov,
        api_base=config.drive_api_base or DEFAULT_DRIVE_API_BASE,
        upload_base=config.drive_upload_base or DEFAULT_DRIVE_UPLOAD_BASE,
        allow_loopback=bool(config.allow_loopback_colab_url),
    )


# ---------------------------------------------------------------------------- Local index & reservation state

def _empty_index() -> dict[str, Any]:
    return {
        "version": 1,
        "folder_id": None,
        "updated_at": 0.0,
        "entries": {},        # file_id -> record dict
        "reservations": {},   # put_id -> {est_bytes, pid, ts, key}
    }


def _load_index_unlocked(path: Path) -> dict[str, Any]:
    data = read_json(path, default=None)
    if not isinstance(data, dict):
        return _empty_index()
    out = _empty_index()
    out["folder_id"] = data.get("folder_id") if isinstance(data.get("folder_id"), str) else None
    out["updated_at"] = float(data.get("updated_at") or 0.0)
    if isinstance(data.get("entries"), dict):
        out["entries"] = {k: v for k, v in data["entries"].items() if isinstance(k, str) and isinstance(v, dict)}
    if isinstance(data.get("reservations"), dict):
        out["reservations"] = {
            k: v for k, v in data["reservations"].items() if isinstance(k, str) and isinstance(v, dict)
        }
    return out


def _save_index_unlocked(path: Path, idx: dict[str, Any]) -> None:
    idx["updated_at"] = round(time.time(), 3)
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(path, idx)


def _prune_stale_reservations_unlocked(idx: dict[str, Any], now: float) -> None:
    res = idx.get("reservations")
    if not isinstance(res, dict):
        return
    dead: list[str] = []
    for put_id, rec in res.items():
        if not isinstance(rec, dict):
            dead.append(put_id)
            continue
        ts = float(rec.get("ts") or 0.0)
        pid = rec.get("pid")
        if (now - ts) > _RESERVATION_STALE_S:
            dead.append(put_id)
        elif isinstance(pid, int) and pid > 0 and pid != os.getpid() and not pid_alive(pid):
            dead.append(put_id)
    for k in dead:
        res.pop(k, None)


def _record_from_meta(meta: dict[str, Any], *, prev: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    props = meta.get("appProperties") if isinstance(meta.get("appProperties"), dict) else {}
    rec: dict[str, Any] = {
        "file_id": str(meta["id"]),
        "drive_name": str(meta.get("name") or ""),
        "key": str(props.get(APP_PROP_KEY) or ""),
        "name": str(props.get(APP_PROP_NAME) or "") or None,
        "base_name": str(props.get(APP_PROP_BASE) or ""),
        "tar_bytes": int(meta.get("size") or 0),
        "tar_md5": str(meta.get("md5Checksum") or "").lower(),
        "tar_sha256": str(props.get(APP_PROP_TAR_SHA) or "").lower(),
        "src_files": int(props.get(APP_PROP_SRC_FILES) or 0),
        "src_bytes": int(props.get(APP_PROP_SRC_BYTES) or 0),
        "ephemeral": props.get(APP_PROP_EPHEMERAL) == "1",
        "job_id": str(props.get(APP_PROP_JOB) or "") or None,
        "created_at": str(meta.get("createdTime") or ""),
        "modified_at": str(meta.get("modifiedTime") or ""),
        "mac": str(props.get(APP_PROP_MAC) or "").lower(),
        "last_verified_at": round(time.time(), 3),
    }
    if prev and isinstance(prev, dict) and not rec["src_files"] and prev.get("src_files"):
        rec["src_files"] = int(prev["src_files"])
    return rec


def _cap_bytes_for(config: WorkfusionConfig) -> int:
    gb = float(getattr(config, "drive_cache_gb", DEFAULT_DRIVE_CACHE_GB))
    if not math.isfinite(gb) or gb < 0:
        gb = DEFAULT_DRIVE_CACHE_GB
    return int(round(gb * 1_000_000_000))


def _sync_index_from_drive(
    config: WorkfusionConfig,
    drive: DriveClient,
    hmac_key: bytes,
) -> tuple[dict[str, Any], int, int]:
    """Fetch live `ztc_wf_cache=='1'` listing, verify MACs, merge into local index.

    Returns `(index_snapshot, total_used_bytes_incl_trash, skipped_unauthenticated)`.
    """
    from .colab import _ordered_lock

    files = drive.list_cache_files(include_trashed=True)
    seen_ids: set[str] = set()
    trashed_ids: set[str] = set()
    valid_metas: dict[str, dict[str, Any]] = {}
    used_bytes = 0
    skipped_unauth = 0

    for m in files:
        fid = str(m.get("id") or "")
        if not fid:
            continue
        seen_ids.add(fid)
        try:
            used_bytes += max(0, int(m.get("size") or 0))
        except (TypeError, ValueError):
            pass
        if m.get("trashed") is True:
            trashed_ids.add(fid)
            continue
        props = m.get("appProperties") if isinstance(m.get("appProperties"), dict) else {}
        if props.get(APP_PROP_COMPLETE) != "1":
            continue
        ok_mac, _ = verify_entry_mac(hmac_key, m)
        if ok_mac:
            valid_metas[fid] = m
        else:
            skipped_unauth += 1

    # Merge-not-overwrite: only drop previously indexed entries if confirmed 404/trashed via `files.get`
    # so eventual consistency in `files.list` never loses a freshly uploaded entry!
    with _ordered_lock(config.colab_drive_cache_lock, _LOCK_LEVEL_DRIVE_CACHE, timeout=30.0):
        idx = _load_index_unlocked(config.colab_drive_cache_file)
        missing_candidates = [
            fid for fid in list(idx["entries"].keys())
            if fid not in seen_ids and fid not in trashed_ids
        ]

    confirmed_gone: set[str] = set(trashed_ids)
    for fid in missing_candidates:
        m = drive.get_file(fid)
        if m is None or m.get("trashed") is True:
            confirmed_gone.add(fid)
        else:
            ok_mac, _ = verify_entry_mac(hmac_key, m)
            if ok_mac:
                valid_metas[fid] = m
                try:
                    used_bytes += max(0, int(m.get("size") or 0))
                except (TypeError, ValueError):
                    pass
            else:
                confirmed_gone.add(fid)

    with _ordered_lock(config.colab_drive_cache_lock, _LOCK_LEVEL_DRIVE_CACHE, timeout=30.0):
        idx = _load_index_unlocked(config.colab_drive_cache_file)
        _prune_stale_reservations_unlocked(idx, time.time())
        for fid in confirmed_gone:
            idx["entries"].pop(fid, None)
        for fid, m in valid_metas.items():
            idx["entries"][fid] = _record_from_meta(m, prev=idx["entries"].get(fid))
        _save_index_unlocked(config.colab_drive_cache_file, idx)
        return idx, used_bytes, skipped_unauth


def _is_job_read_only(spec: Optional[dict[str, Any]]) -> bool:
    if not isinstance(spec, dict):
        return False
    if spec.get("read_only") is True:
        return True
    mode = str(spec.get("mode") or "").strip().lower()
    return mode in ("read_only", "readonly", "ro")


def _resolve_target_entry(
    entries: dict[str, dict[str, Any]],
    *,
    file_id: Optional[str] = None,
    key: Optional[str] = None,
    name: Optional[str] = None,
    target: Optional[str] = None,
    allow_ephemeral: bool = True,
) -> Optional[dict[str, Any]]:
    from .colab import ColabPolicyError

    pool = [r for r in entries.values() if isinstance(r, dict) and (allow_ephemeral or not r.get("ephemeral"))]
    if file_id:
        for r in pool:
            if r.get("file_id") == file_id:
                return r
        return None
    if name:
        matches = [r for r in pool if r.get("name") == name]
        if len(matches) > 1:
            keys = {r.get("key") for r in matches}
            if len(keys) > 1:
                raise ColabPolicyError(f"Cache name '{name}' is ambiguous across multiple keys; pass --key.")
            matches.sort(key=lambda r: (str(r.get("created_at") or ""), str(r.get("file_id") or "")))
        return matches[0] if matches else None
    if key:
        k = key.strip().lower()
        if not KEY_PREFIX_RE.match(k):
            raise ColabPolicyError(f"Invalid cache key/prefix {key!r} (expected 8..64 lowercase hex chars).")
        exact = [r for r in pool if str(r.get("key") or "").lower() == k]
        if exact:
            exact.sort(key=lambda r: (bool(r.get("ephemeral")), str(r.get("created_at") or ""), str(r.get("file_id") or "")))
            return exact[0]
        if len(k) < 64:
            pref = [r for r in pool if str(r.get("key") or "").lower().startswith(k)]
            uniq_keys = {r.get("key") for r in pref}
            if len(uniq_keys) > 1:
                raise ColabPolicyError(f"Cache key prefix '{k}' is ambiguous ({len(uniq_keys)} matching entries).")
            if pref:
                pref.sort(key=lambda r: (bool(r.get("ephemeral")), str(r.get("created_at") or ""), str(r.get("file_id") or "")))
                return pref[0]
        return None
    if target:
        t = target.strip()
        if not t:
            raise ColabPolicyError("Cache target must not be empty.")
        # 1. Exact file_id
        for r in pool:
            if r.get("file_id") == t:
                return r
        # 2. Exact name
        by_name = [r for r in pool if r.get("name") == t]
        if len(by_name) > 1:
            keys = {r.get("key") for r in by_name}
            if len(keys) > 1:
                raise ColabPolicyError(f"Cache name '{t}' is ambiguous across multiple keys; pass full key.")
            by_name.sort(key=lambda r: (str(r.get("created_at") or ""), str(r.get("file_id") or "")))
        if by_name:
            return by_name[0]
        # 3. Full key or unique >=8-hex prefix
        tl = t.lower()
        if KEY_PREFIX_RE.match(tl):
            pref = [r for r in pool if str(r.get("key") or "").lower().startswith(tl)]
            uniq_ids = [r for r in pref]
            if len({r.get("key") for r in uniq_ids}) > 1:
                raise ColabPolicyError(f"Cache key prefix '{t}' is ambiguous ({len({r.get('key') for r in uniq_ids})} keys).")
            if uniq_ids:
                uniq_ids.sort(key=lambda r: (str(r.get("created_at") or ""), str(r.get("file_id") or "")))
                return uniq_ids[0]
        return None
    return None


# ---------------------------------------------------------------------------- Streaming `cache put` (ZERO PC disk)

def _compute_server_manifest(
    host: str,
    clean_src: str,
    *,
    ssh_builder: Callable[[str, str], list[str]],
    timeout: float,
    dereference: bool = True,
    deny_globs: tuple[str, ...] = (),
    max_bytes: int = 0,
) -> tuple[str, int, int, str]:
    """Run server manifest + symlink/credential/glob validator over SSH."""
    from .colab import (
        _build_server_manifest_script,
        _parse_kv_lines,
        _raise_manifest_error,
        _remote_python_exec,
    )

    script = _build_server_manifest_script(
        dereference=bool(dereference), deny_globs=deny_globs, check_credentials=True, max_bytes=max_bytes
    )
    rc_m, out_m, err_m = _remote_python_exec(
        host, script, [clean_src], ssh_builder=ssh_builder, timeout=max(60.0, timeout)
    )
    kv = _parse_kv_lines(out_m)
    _raise_manifest_error(host, clean_src, kv, rc_m, err_m, out_m)
    return (
        kv["WF_MANIFEST"].lower(),
        int(kv.get("WF_FILES") or 0),
        int(kv.get("WF_BYTES") or 0),
        str(kv.get("WF_REAL") or clean_src),
    )


def _kill_proc_quiet(proc: Optional[subprocess.Popen[bytes]], job: Optional[KillOnCloseJob]) -> None:
    if job is not None:
        with contextlib.suppress(Exception):
            job.close()
    if proc is not None and proc.poll() is None:
        with contextlib.suppress(OSError):
            proc.kill()
        if sys.platform == "win32":
            with contextlib.suppress(OSError, subprocess.SubprocessError):
                subprocess.run(
                    ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=5.0,
                    check=False,
                )
        with contextlib.suppress(Exception):
            proc.wait(timeout=5.0)


def _stream_ssh_tar_to_drive(
    drive: DriveClient,
    *,
    ssh_argv: list[str],
    metadata: dict[str, Any],
    chunk_bytes: int,
    deadline: float,
    stdin_bytes: Optional[bytes] = None,
    abort_cb: Optional[Callable[[], bool]] = None,
) -> tuple[dict[str, Any], int, str, str, int, int]:
    """Stream `ssh tar` stdout directly into a Drive resumable upload with ZERO PC disk writes.

    Returns `(file_meta, tar_bytes, tar_sha256, tar_md5, chunks_sent, restarts)`.
    """
    from .colab import ColabError, _read_exact_chunk, _write_stdin_bytes, sanitize_diagnostic
    from .colab_relay import _HeadTailByteBuffer

    last_err = "resumable upload failed"
    for restart in range(_MAX_UPLOAD_RESTARTS + 1):
        if abort_cb and abort_cb():
            raise ColabError("Drive cache upload aborted (job cancelled or stopping).")
        if time.monotonic() >= deadline:
            raise ColabError("Drive cache upload timed out.")

        session_uri: Optional[str] = None
        proc: Optional[subprocess.Popen[bytes]] = None
        job = KillOnCloseJob()
        err_buf = _HeadTailByteBuffer(half_bytes=16_384)
        t_err: Optional[threading.Thread] = None
        t_in: Optional[threading.Thread] = None
        uploaded_file_id: Optional[str] = None
        need_restart = False

        try:
            session_uri = drive.start_resumable_upload(
                metadata, timeout=min(60.0, max(10.0, deadline - time.monotonic()))
            )
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
            proc = subprocess.Popen(
                ssh_argv,
                stdin=subprocess.PIPE if stdin_bytes is not None else subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                bufsize=0,
                creationflags=creationflags,
            )
            with contextlib.suppress(OSError):
                job.assign(proc.pid)
            assert proc.stdout is not None and proc.stderr is not None
            if stdin_bytes is not None and proc.stdin is not None:
                t_in = threading.Thread(
                    target=_write_stdin_bytes, args=(proc.stdin, stdin_bytes), daemon=True
                )
                t_in.start()

            def _drain_err(stream: Any, target: _HeadTailByteBuffer) -> None:
                while True:
                    piece = stream.read(8192)
                    if not piece:
                        break
                    target.feed(piece)

            t_err = threading.Thread(target=_drain_err, args=(proc.stderr, err_buf), daemon=True)
            t_err.start()

            sha_h = hashlib.sha256()
            md5_h = hashlib.md5()
            hashed_to = 0

            def _hash_up_to(buf_start: int, buf: bytes, target_end: int) -> None:
                nonlocal hashed_to
                if target_end <= hashed_to:
                    return
                lo = hashed_to - buf_start
                hi = target_end - buf_start
                if lo < 0 or hi > len(buf):
                    raise ColabError("Internal stream hashing offset mismatch.")
                seg = memoryview(buf)[lo:hi]
                sha_h.update(seg)
                md5_h.update(seg)
                hashed_to = target_end

            cur = _read_exact_chunk(proc.stdout, chunk_bytes)
            nxt = _read_exact_chunk(proc.stdout, chunk_bytes) if cur else b""
            if not cur:
                proc.wait(timeout=15.0)
                t_err.join(timeout=3.0)
                eh, et, _ = err_buf.parts()
                em = sanitize_diagnostic((eh + et).decode("utf-8", "replace"), limit=180)
                raise ColabError(f"SSH tar stream produced 0 bytes (rc={proc.returncode}): {em}")

            off = 0
            chunks_sent = 0
            file_meta: Optional[dict[str, Any]] = None

            while file_meta is None:
                if abort_cb and abort_cb():
                    raise ColabError("Drive cache upload aborted (job cancelled or stopping).")
                rem_t = deadline - time.monotonic()
                if rem_t <= 0:
                    raise ColabError("Drive cache upload timed out during streaming.")

                is_final = len(nxt) == 0
                # Non-final chunks MUST be an exact multiple of 256 KiB!
                if not is_final and (len(cur) % DRIVE_CHUNK_QUANTUM != 0):
                    need_fill = chunk_bytes - len(cur)
                    if need_fill > 0:
                        take = min(need_fill, len(nxt))
                        cur = cur + nxt[:take]
                        nxt = nxt[take:]
                        if len(nxt) < chunk_bytes:
                            extra = _read_exact_chunk(proc.stdout, chunk_bytes - len(nxt))
                            if extra:
                                nxt = nxt + extra
                    is_final = len(nxt) == 0
                    if not is_final and (len(cur) % DRIVE_CHUNK_QUANTUM != 0):
                        aligned = (len(cur) // DRIVE_CHUNK_QUANTUM) * DRIVE_CHUNK_QUANTUM
                        if aligned > 0:
                            nxt = cur[aligned:] + nxt
                            cur = cur[:aligned]

                final_total = (off + len(cur)) if is_final else None
                chunk_done = False

                for attempt in range(_MAX_CHUNK_RETRIES + 1):
                    if abort_cb and abort_cb():
                        raise ColabError("Drive cache upload aborted (job cancelled or stopping).")
                    rem_t = deadline - time.monotonic()
                    if rem_t <= 0:
                        raise ColabError("Drive cache upload timed out.")
                    try:
                        status, r_end, meta = drive.upload_chunk(
                            session_uri,
                            cur,
                            off,
                            total_bytes=final_total,
                            timeout=min(180.0, max(15.0, rem_t)),
                        )
                    except DriveApiError as exc:
                        if exc.status in (404, 410):
                            last_err = f"Resumable upload session expired (HTTP {exc.status}); restarting."
                            need_restart = True
                            break
                        if exc.status == 401 and attempt < _MAX_CHUNK_RETRIES:
                            drive.get_token(force_refresh=True)
                        elif (
                            exc.status in (None, 408, 429, 500, 502, 503, 504)
                            or (exc.status == 403 and exc.reason in _RETRYABLE_REASONS)
                        ) and attempt < _MAX_CHUNK_RETRIES:
                            time.sleep(min(20.0, (0.6 * (2 ** attempt)) + random.uniform(0.05, 0.4)))
                        else:
                            raise ColabError(str(exc)) from None

                        # Query session status to find exact acknowledged offset (or 200/201 completion!).
                        try:
                            q_st, q_end, q_meta = drive.query_upload_status(
                                session_uri,
                                total_bytes=final_total,
                                timeout=min(60.0, max(10.0, deadline - time.monotonic())),
                            )
                        except DriveApiError as qexc:
                            if qexc.status in (404, 410):
                                last_err = f"Resumable upload session lost during status query (HTTP {qexc.status})."
                                need_restart = True
                                break
                            if attempt < _MAX_CHUNK_RETRIES:
                                continue
                            raise ColabError(str(qexc)) from None

                        status, r_end, meta = q_st, q_end, q_meta

                    if status in (200, 201):
                        _hash_up_to(off, cur, off + len(cur))
                        off += len(cur)
                        chunks_sent += 1
                        file_meta = meta or {}
                        uploaded_file_id = str(file_meta.get("id") or "") or None
                        chunk_done = True
                        break

                    # status == 308 Resume Incomplete
                    if r_end is None:
                        if off > 0:
                            last_err = "Drive returned 308 without Range header after prior progress; restarting."
                            need_restart = True
                            break
                        # No bytes persisted yet at offset 0 — retry sending `cur`.
                        continue

                    acked = r_end + 1
                    if acked < off or acked > (off + len(cur)):
                        last_err = (
                            f"Drive acknowledged out-of-window offset {acked} (expected [{off}, {off + len(cur)}])."
                        )
                        need_restart = True
                        break

                    if acked == off + len(cur):
                        _hash_up_to(off, cur, acked)
                        off = acked
                        chunks_sent += 1
                        if is_final:
                            # Final chunk acked as 308 without 200/201 -> query status once (handle DriveApiError!).
                            try:
                                q_st, _, q_meta = drive.query_upload_status(
                                    session_uri,
                                    total_bytes=off,
                                    timeout=min(60.0, max(10.0, deadline - time.monotonic())),
                                )
                            except DriveApiError as qexc:
                                if qexc.status in (404, 410):
                                    last_err = f"Upload session expired on final status query (HTTP {qexc.status})."
                                    need_restart = True
                                    break
                                if attempt < _MAX_CHUNK_RETRIES:
                                    time.sleep(min(10.0, 0.6 * (2 ** attempt)))
                                    continue
                                raise ColabError(str(qexc)) from None
                            if q_st in (200, 201):
                                file_meta = q_meta or {}
                                uploaded_file_id = str(file_meta.get("id") or "") or None
                                chunk_done = True
                                break
                            last_err = f"Drive returned HTTP {q_st} after acknowledging all {off} final bytes."
                            need_restart = True
                            break
                        cur = nxt
                        nxt = _read_exact_chunk(proc.stdout, chunk_bytes)
                        chunk_done = True
                        break

                    # Partial ack inside current chunk: advance `off` to `acked`, slice remainder, top up next iter!
                    if acked > off:
                        _hash_up_to(off, cur, acked)
                        cur = cur[acked - off:]
                        off = acked
                        chunks_sent += 1
                        chunk_done = True
                        break
                    # acked == off: zero progress on this PUT; retry if budget remains.

                if need_restart:
                    break
                if not chunk_done:
                    last_err = f"Exhausted {_MAX_CHUNK_RETRIES} retries on chunk at offset {off}."
                    raise ColabError(last_err)

            if need_restart:
                _kill_proc_quiet(proc, job)
                if session_uri:
                    drive.cancel_resumable_upload(session_uri)
                if uploaded_file_id:
                    with contextlib.suppress(Exception):
                        drive.delete_file(uploaded_file_id)
                if restart >= _MAX_UPLOAD_RESTARTS:
                    raise ColabError(f"Drive cache upload failed after {_MAX_UPLOAD_RESTARTS} restarts: {last_err}")
                time.sleep(min(5.0, 0.8 * (restart + 1)))
                continue

            # Ensure SSH `tar` finished cleanly with exit code 0!
            try:
                proc.wait(timeout=max(10.0, min(60.0, deadline - time.monotonic())))
            except subprocess.TimeoutExpired:
                _kill_proc_quiet(proc, job)
                if uploaded_file_id:
                    with contextlib.suppress(Exception):
                        drive.delete_file(uploaded_file_id)
                raise ColabError("SSH tar process did not exit after EOF; deleted partial Drive upload.") from None

            if t_err is not None:
                t_err.join(timeout=5.0)
            if proc.returncode != 0:
                eh, et, _ = err_buf.parts()
                em = sanitize_diagnostic((eh + et).decode("utf-8", "replace"), limit=200)
                if uploaded_file_id:
                    with contextlib.suppress(Exception):
                        drive.delete_file(uploaded_file_id)
                raise ColabError(
                    f"SSH tar exited with rc={proc.returncode}; deleted partial Drive file. {em}".strip()
                )

            assert file_meta is not None
            return file_meta, off, sha_h.hexdigest(), md5_h.hexdigest(), chunks_sent, restart
        except Exception:
            _kill_proc_quiet(proc, job)
            if session_uri and not uploaded_file_id:
                drive.cancel_resumable_upload(session_uri)
            if uploaded_file_id:
                with contextlib.suppress(Exception):
                    drive.delete_file(uploaded_file_id)
            raise
        finally:
            _kill_proc_quiet(proc, job)
            if t_in is not None and t_in.is_alive():
                t_in.join(timeout=1.5)
            if t_err is not None and t_err.is_alive():
                t_err.join(timeout=2.0)

    raise ColabError(f"Drive cache upload failed: {last_err}")


def _relay_heartbeat_present(ctx: Any) -> bool:
    jdir = getattr(ctx, "job_dir", None)
    if not jdir:
        return False
    return (Path(jdir) / "colab_relay" / "heartbeat.json").is_file()


def cache_put(
    config: WorkfusionConfig,
    ctx: Any,
    *,
    host: str,
    src: str,
    name: Optional[str] = None,
    chunk_bytes: int = DEFAULT_DRIVE_CHUNK_BYTES,
    ephemeral: bool = False,
    dereference: bool = True,
    timeout: float = 3600.0,
    token_provider: Optional[TokenProvider] = None,
    ssh_builder: Optional[Callable[[str, str], list[str]]] = None,
    abort_cb: Optional[Callable[[], bool]] = None,
    _precomputed_manifest: Optional[tuple[str, int, int, str]] = None,
    _spec_override: Optional[dict[str, Any]] = None,
    _policy_override: Optional[Any] = None,
) -> dict[str, Any]:
    """Stream `<host>:<src>` over SSH directly into the Colab login account's Google Drive cache (`ztc-wf-cache`).

    Content-addressed by the deterministic SHA-256 of `(relpath, size, sha256)`. Zero PC disk writes.
    Dereferences valid symlinks by default (`dereference=True`, failing clearly on dangling links/cycles);
    pass `dereference=False` (`--no-dereference`) to preserve safe relative intra-tree symlinks.
    Deduplicates identical keys automatically; refuses uploads exceeding `ZTC_WF_DRIVE_CACHE_GB`.
    """
    from .colab import (
        ColabError,
        ColabPolicyError,
        _build_server_tar_stream_cmd,
        _build_server_tar_stream_script,
        _check_push_max_bytes,
        _ordered_lock,
        _split_remote_parent_base,
        _validate_ssh_host_for_transfer,
        check_drive_deny_globs,
        check_push_path_allowed,
        default_ssh_cmd,
        load_effective_policy,
        validate_server_path,
    )
    from .colab_relay import should_use_relay, submit_relay_cache_put

    if should_use_relay(ctx) and token_provider is None and ssh_builder is None and _relay_heartbeat_present(ctx):
        return submit_relay_cache_put(
            Path(ctx.job_dir),
            host=host,
            src=src,
            name=name,
            chunk_bytes=int(chunk_bytes),
            ephemeral=bool(ephemeral),
            dereference=bool(dereference),
            timeout=float(timeout),
        )

    cfg = dataclasses.replace(config, state_dir=ctx.state_dir) if ctx.state_dir != config.state_dir else config
    spec = _spec_override if _spec_override is not None else (
        read_json(ctx.job_dir / "spec.json", default=None) if getattr(ctx, "job_dir", None) else None
    )
    if _is_job_read_only(spec):
        raise ColabPolicyError("cache put is refused in a read_only job.")
    policy = _policy_override if _policy_override is not None else load_effective_policy(cfg, ctx, spec)
    canon_host = _validate_ssh_host_for_transfer(host, policy, spec)
    clean_src = validate_server_path(src, label="src")
    check_push_path_allowed(clean_src)
    check_drive_deny_globs(clean_src, policy.drive_deny_globs, target_kind="server", label="cache put src")
    clean_name = _validate_cache_name(name)
    if clean_name:
        check_drive_deny_globs(clean_name, policy.drive_deny_globs, target_kind="drive", label="cache name")
    if clean_name and ephemeral:
        raise ColabPolicyError("Ephemeral cache entries cannot bind a persistent --name.")
    parent_src, base_src = _split_remote_parent_base(clean_src)
    if len(base_src.encode("utf-8")) > 96:
        raise ColabPolicyError(f"Source basename '{base_src}' exceeds 96 UTF-8 bytes for Drive metadata.")
    csize = _round_chunk_bytes(chunk_bytes)

    to_s = float(timeout)
    if not math.isfinite(to_s) or to_s < 10.0:
        raise ColabPolicyError(f"Invalid timeout: {timeout!r}.")
    deadline = time.monotonic() + to_s

    drive = _make_drive_client(cfg, policy, token_provider=token_provider)
    hmac_key = load_or_create_hmac_key(cfg)
    build_ssh = ssh_builder or default_ssh_cmd

    if _precomputed_manifest is not None:
        manifest_key, src_files, src_bytes, src_real = _precomputed_manifest
    else:
        max_b = int(round(policy.push_max_gb * 1_000_000_000)) if policy.push_max_gb > 0.0 else 0
        manifest_key, src_files, src_bytes, src_real = _compute_server_manifest(
            canon_host,
            clean_src,
            ssh_builder=build_ssh,
            timeout=max(60.0, deadline - time.monotonic()),
            dereference=bool(dereference),
            deny_globs=policy.drive_deny_globs,
            max_bytes=max_b,
        )
    check_drive_deny_globs(src_real, policy.drive_deny_globs, target_kind="server", label="cache put src (resolved)")
    _check_push_max_bytes(src_bytes, policy.push_max_gb, label="cache put")

    # Best-effort live sync to discover existing entries (dedupe, name conflicts, accurate cap used_bytes incl. trash).
    idx, used_bytes, skipped_unauth = _sync_index_from_drive(cfg, drive, hmac_key)

    # Check --name collision against permanent entries with a different key.
    if clean_name:
        for rec in idx["entries"].values():
            if not rec.get("ephemeral") and rec.get("name") == clean_name and rec.get("key") != manifest_key:
                raise ColabPolicyError(
                    f"Cache name '{clean_name}' already points to key {str(rec.get('key'))[:12]}... "
                    f"(new data key is {manifest_key[:12]}...). Choose a different --name or remove the old entry."
                )

    # Dedupe against existing live complete MAC-valid non-ephemeral entry with identical key!
    existing = _resolve_target_entry(idx["entries"], key=manifest_key, allow_ephemeral=False)
    if existing is not None:
        fid_ex = str(existing["file_id"])
        live_meta = drive.get_file(fid_ex)
        ok_mac, _ = verify_entry_mac(hmac_key, live_meta or {})
        if live_meta is not None and ok_mac:
            updated_rec = _record_from_meta(live_meta, prev=existing)
            if clean_name and updated_rec.get("name") != clean_name:
                lp = live_meta.get("appProperties") or {}
                new_mac = compute_entry_mac(
                    hmac_key,
                    file_id=fid_ex,
                    manifest_key=manifest_key,
                    size=int(live_meta["size"]),
                    md5_hex=str(live_meta["md5Checksum"]),
                    tar_sha256=str(lp[APP_PROP_TAR_SHA]),
                    base_name=str(lp[APP_PROP_BASE]),
                    name=clean_name,
                    job_id=str(lp.get(APP_PROP_JOB) or ""),
                    ephemeral=(lp.get(APP_PROP_EPHEMERAL) == "1"),
                    dereference=(lp.get(APP_PROP_DEREF) != "0"),
                )
                patched = drive.patch_file_metadata(
                    fid_ex, {"appProperties": {APP_PROP_NAME: clean_name, APP_PROP_MAC: new_mac}}
                )
                updated_rec = _record_from_meta(patched, prev=updated_rec)
            with _ordered_lock(cfg.colab_drive_cache_lock, _LOCK_LEVEL_DRIVE_CACHE, timeout=30.0):
                cur_idx = _load_index_unlocked(cfg.colab_drive_cache_file)
                cur_idx["entries"][fid_ex] = updated_rec
                _save_index_unlocked(cfg.colab_drive_cache_file, cur_idx)
            return {
                "ok": True,
                "deduped": True,
                "ephemeral": False,
                "file_id": fid_ex,
                "key": manifest_key,
                "name": updated_rec.get("name"),
                "base_name": updated_rec.get("base_name") or base_src,
                "tar_bytes": int(updated_rec.get("tar_bytes") or 0),
                "uploaded_bytes": 0,
                "tar_sha256": updated_rec.get("tar_sha256"),
                "tar_md5": updated_rec.get("tar_md5"),
                "src_files": src_files,
                "src_bytes": src_bytes,
                "dereference": bool(dereference),
                "seconds": 0.0,
                "mb_per_s": 0.0,
                "chunks_sent": 0,
                "skipped_unauthenticated": skipped_unauth,
            }

    # Conservative tar size estimate: file payload + 1 KiB header/padding per entry + 10 KiB trailer.
    est_tar_bytes = src_bytes + (src_files + 4) * 1024 + 10_240
    cap_bytes = _cap_bytes_for(cfg)
    put_id = uuid.uuid4().hex[:16]

    # Enforce configured size cap + concurrent in-flight reservations atomically (NO silent eviction!).
    with _ordered_lock(cfg.colab_drive_cache_lock, _LOCK_LEVEL_DRIVE_CACHE, timeout=30.0):
        cur_idx = _load_index_unlocked(cfg.colab_drive_cache_file)
        _prune_stale_reservations_unlocked(cur_idx, time.time())
        reserved_bytes = sum(max(0, int(r.get("est_bytes") or 0)) for r in cur_idx["reservations"].values())
        projected = used_bytes + reserved_bytes + est_tar_bytes
        if projected > cap_bytes:
            raise ColabPolicyError(
                f"Drive cache size cap exceeded: used={used_bytes / 1e9:.3f} GB + "
                f"reserved={reserved_bytes / 1e9:.3f} GB + new~={est_tar_bytes / 1e9:.3f} GB "
                f"= {projected / 1e9:.3f} GB > cap {cap_bytes / 1e9:.3f} GB "
                "(ZTC_WF_DRIVE_CACHE_GB). No silent eviction is performed; remove entries with "
                "`ztc-wf colab cache rm` or raise ZTC_WF_DRIVE_CACHE_GB."
            )
        # Re-check name collision under lock against any concurrent registration.
        if clean_name:
            for r in cur_idx["reservations"].values():
                if r.get("name") == clean_name and r.get("key") != manifest_key:
                    raise ColabPolicyError(f"Another in-flight upload is already reserving cache name '{clean_name}'.")
        cur_idx["reservations"][put_id] = {
            "est_bytes": est_tar_bytes,
            "pid": os.getpid(),
            "ts": round(time.time(), 3),
            "key": manifest_key,
            "name": clean_name,
        }
        _save_index_unlocked(cfg.colab_drive_cache_file, cur_idx)

    try:
        # Best-effort account-level Drive storageQuota headroom check.
        quota = drive.about_quota(timeout=20.0)
        if quota and quota.get("limit") is not None and quota.get("usage") is not None:
            avail = int(quota["limit"]) - int(quota["usage"])  # type: ignore[arg-type]
            if avail < est_tar_bytes:
                raise ColabPolicyError(
                    f"Google Drive account free space ({avail / 1e9:.3f} GB) is below estimated "
                    f"archive size ({est_tar_bytes / 1e9:.3f} GB)."
                )

        folder_id = drive.ensure_cache_folder()
        job_tag = str(getattr(ctx, "job_id", None) or "")[:64]
        drive_fname = (
            f"wf_eph_{manifest_key[:16]}_{uuid.uuid4().hex[:6]}.tar"
            if ephemeral
            else f"wf_cache_{manifest_key[:16]}.tar"
        )
        init_props: dict[str, str] = {
            APP_PROP_CACHE: "1",
            APP_PROP_KEY: manifest_key,
            APP_PROP_BASE: base_src,
            APP_PROP_COMPLETE: "0",
            APP_PROP_EPHEMERAL: "1" if ephemeral else "0",
            APP_PROP_SRC_FILES: str(src_files),
            APP_PROP_SRC_BYTES: str(src_bytes),
        }
        if clean_name:
            init_props[APP_PROP_NAME] = clean_name
        if job_tag:
            init_props[APP_PROP_JOB] = job_tag
        if not dereference:
            init_props[APP_PROP_DEREF] = "0"

        metadata = {
            "name": drive_fname,
            "parents": [folder_id],
            "mimeType": CACHE_TAR_MIME,
            "appProperties": init_props,
        }
        tar_cmd = _build_server_tar_stream_cmd(parent_src, base_src)
        tar_script_bytes = _build_server_tar_stream_script(
            dereference=bool(dereference), deny_globs=policy.drive_deny_globs
        ).encode("utf-8")
        ssh_argv = build_ssh(canon_host, tar_cmd)

        t0 = time.monotonic()
        file_meta, tar_bytes, tar_sha, tar_md5, chunks_sent, restarts = _stream_ssh_tar_to_drive(
            drive,
            ssh_argv=ssh_argv,
            metadata=metadata,
            chunk_bytes=csize,
            deadline=deadline,
            stdin_bytes=tar_script_bytes,
            abort_cb=abort_cb,
        )
        fid = str(file_meta.get("id") or "")
        if not DRIVE_ID_RE.match(fid):
            raise ColabError("Drive returned invalid file ID after resumable upload.")

        # Fetch authoritative metadata if upload response omitted size/md5Checksum.
        if not file_meta.get("md5Checksum") or file_meta.get("size") is None:
            refreshed_meta = drive.get_file(fid)
            if refreshed_meta is not None:
                file_meta = refreshed_meta

        srv_size = int(file_meta.get("size") or -1)
        srv_md5 = str(file_meta.get("md5Checksum") or "").lower()
        if srv_size != tar_bytes or (srv_md5 != tar_md5):
            with contextlib.suppress(Exception):
                drive.delete_file(fid)
            raise ColabError(
                f"Drive upload integrity check failed (size={srv_size} vs {tar_bytes}, "
                f"md5={'match' if srv_md5 == tar_md5 else 'MISMATCH'}); deleted corrupt upload."
            )

        # Post-tar manifest re-check (H3): reject & delete if source mutated between manifest and tar stream!
        post_key, _, _, _ = _compute_server_manifest(
            canon_host,
            clean_src,
            ssh_builder=build_ssh,
            timeout=max(60.0, deadline - time.monotonic()),
            dereference=bool(dereference),
            deny_globs=policy.drive_deny_globs,
        )
        if post_key != manifest_key:
            with contextlib.suppress(Exception):
                drive.delete_file(fid)
            raise ColabError(
                "Source directory changed during upload (post-tar manifest mismatch); deleted upload to protect cache integrity."
            )

        mac = compute_entry_mac(
            hmac_key,
            file_id=fid,
            manifest_key=manifest_key,
            size=tar_bytes,
            md5_hex=tar_md5,
            tar_sha256=tar_sha,
            base_name=base_src,
            name=clean_name or "",
            job_id=job_tag,
            ephemeral=bool(ephemeral),
            dereference=bool(dereference),
        )
        try:
            final_meta = drive.patch_file_metadata(
                fid,
                {
                    "appProperties": {
                        APP_PROP_COMPLETE: "1",
                        APP_PROP_TAR_SHA: tar_sha,
                        APP_PROP_TAR_MD5: tar_md5,
                        APP_PROP_MAC: mac,
                    }
                },
            )
        except Exception:
            with contextlib.suppress(Exception):
                drive.delete_file(fid)
            raise

        # Re-verify completed metadata locally.
        ok_final, bad_reasons = verify_entry_mac(hmac_key, final_meta)
        if not ok_final:
            # Some Drive stubs omit unchanged appProperties in PATCH response — merge from init_props and re-get.
            reget = drive.get_file(fid)
            if reget is not None:
                final_meta = reget
                ok_final, bad_reasons = verify_entry_mac(hmac_key, final_meta)
        if not ok_final:
            with contextlib.suppress(Exception):
                drive.delete_file(fid)
            raise ColabError(f"Drive cache finalize check failed ({', '.join(bad_reasons)}); deleted file.")

        elapsed = max(0.001, time.monotonic() - t0)
        mb_s = round((tar_bytes / (1024.0 * 1024.0)) / elapsed, 3)
        rec = _record_from_meta(final_meta)
        with _ordered_lock(cfg.colab_drive_cache_lock, _LOCK_LEVEL_DRIVE_CACHE, timeout=30.0):
            cur_idx = _load_index_unlocked(cfg.colab_drive_cache_file)
            cur_idx["folder_id"] = folder_id
            cur_idx["entries"][fid] = rec
            cur_idx["reservations"].pop(put_id, None)
            _save_index_unlocked(cfg.colab_drive_cache_file, cur_idx)

        return {
            "ok": True,
            "deduped": False,
            "ephemeral": bool(ephemeral),
            "file_id": fid,
            "folder_id": folder_id,
            "key": manifest_key,
            "name": clean_name,
            "base_name": base_src,
            "tar_bytes": tar_bytes,
            "uploaded_bytes": tar_bytes,
            "tar_sha256": tar_sha,
            "tar_md5": tar_md5,
            "src_files": src_files,
            "src_bytes": src_bytes,
            "dereference": bool(dereference),
            "seconds": round(elapsed, 3),
            "mb_per_s": mb_s,
            "chunks_sent": chunks_sent,
            "restarts": restarts,
            "patch_override_used": drive._prefer_patch_override,
            "skipped_unauthenticated": skipped_unauth,
        }
    finally:
        with contextlib.suppress(Exception):
            with _ordered_lock(cfg.colab_drive_cache_lock, _LOCK_LEVEL_DRIVE_CACHE, timeout=15.0):
                cur_idx = _load_index_unlocked(cfg.colab_drive_cache_file)
                if put_id in cur_idx["reservations"]:
                    cur_idx["reservations"].pop(put_id, None)
                    _save_index_unlocked(cfg.colab_drive_cache_file, cur_idx)


# ---------------------------------------------------------------------------- list / rm / verify / gc

def cache_list(
    config: WorkfusionConfig,
    ctx: Any,
    *,
    sync: bool = False,
    include_ephemeral: bool = False,
    token_provider: Optional[TokenProvider] = None,
    _spec_override: Optional[dict[str, Any]] = None,
    _policy_override: Optional[Any] = None,
) -> dict[str, Any]:
    """List Google Drive cache entries (optionally syncing/rebuilding from Drive `appProperties`)."""
    from .colab import _ordered_lock, load_effective_policy
    from .colab_relay import should_use_relay, submit_relay_cache_list

    cfg = dataclasses.replace(config, state_dir=ctx.state_dir) if ctx.state_dir != config.state_dir else config
    if (
        (sync or not cfg.colab_drive_cache_file.exists())
        and should_use_relay(ctx)
        and token_provider is None
        and _relay_heartbeat_present(ctx)
    ):
        return submit_relay_cache_list(
            Path(ctx.job_dir), sync=bool(sync), include_ephemeral=bool(include_ephemeral)
        )
    spec = _spec_override if _spec_override is not None else (
        read_json(ctx.job_dir / "spec.json", default=None) if getattr(ctx, "job_dir", None) else None
    )
    policy = _policy_override if _policy_override is not None else load_effective_policy(cfg, ctx, spec)

    skipped_unauth = 0
    synced = False
    if sync or not cfg.colab_drive_cache_file.exists():
        drive = _make_drive_client(cfg, policy, token_provider=token_provider)
        hmac_key = load_or_create_hmac_key(cfg)
        idx, used_bytes, skipped_unauth = _sync_index_from_drive(cfg, drive, hmac_key)
        synced = True
    else:
        with _ordered_lock(cfg.colab_drive_cache_lock, _LOCK_LEVEL_DRIVE_CACHE, timeout=30.0):
            idx = _load_index_unlocked(cfg.colab_drive_cache_file)
            _prune_stale_reservations_unlocked(idx, time.time())
        used_bytes = sum(max(0, int(r.get("tar_bytes") or 0)) for r in idx["entries"].values())

    items = [
        dict(r)
        for r in idx["entries"].values()
        if isinstance(r, dict) and (include_ephemeral or not r.get("ephemeral"))
    ]
    items.sort(key=lambda r: (str(r.get("created_at") or ""), str(r.get("file_id") or "")))
    cap_bytes = _cap_bytes_for(cfg)
    reserved_bytes = sum(max(0, int(r.get("est_bytes") or 0)) for r in idx.get("reservations", {}).values())
    return {
        "ok": True,
        "synced": synced,
        "count": len(items),
        "used_bytes": used_bytes,
        "reserved_bytes": reserved_bytes,
        "cap_bytes": cap_bytes,
        "cap_gb": float(cfg.drive_cache_gb),
        "skipped_unauthenticated": skipped_unauth,
        "entries": items,
    }


def cache_rm(
    config: WorkfusionConfig,
    ctx: Any,
    *,
    target: str,
    token_provider: Optional[TokenProvider] = None,
    _enforce_owner_job_id: Optional[str] = None,
    _spec_override: Optional[dict[str, Any]] = None,
    _policy_override: Optional[Any] = None,
) -> dict[str, Any]:
    """Delete a cache entry created by this tool (matched by exact name, key, unique prefix, or file_id).

    Never deletes Drive files lacking `appProperties.ztc_wf_cache == '1'`.
    Workers may only remove entries tagged with their own `ztc_wf_job`.
    """
    from .colab import ColabError, ColabPolicyError, _ordered_lock, load_effective_policy
    from .colab_relay import should_use_relay, submit_relay_cache_rm

    if should_use_relay(ctx) and token_provider is None and _relay_heartbeat_present(ctx):
        return submit_relay_cache_rm(Path(ctx.job_dir), target=target)

    cfg = dataclasses.replace(config, state_dir=ctx.state_dir) if ctx.state_dir != config.state_dir else config
    spec = _spec_override if _spec_override is not None else (
        read_json(ctx.job_dir / "spec.json", default=None) if getattr(ctx, "job_dir", None) else None
    )
    if _is_job_read_only(spec):
        raise ColabPolicyError("cache rm is refused in a read_only job.")
    policy = _policy_override if _policy_override is not None else load_effective_policy(cfg, ctx, spec)
    drive = _make_drive_client(cfg, policy, token_provider=token_provider)
    hmac_key = load_or_create_hmac_key(cfg)

    with _ordered_lock(cfg.colab_drive_cache_lock, _LOCK_LEVEL_DRIVE_CACHE, timeout=30.0):
        idx = _load_index_unlocked(cfg.colab_drive_cache_file)
    rec = _resolve_target_entry(idx["entries"], target=target, allow_ephemeral=True)
    if rec is None:
        idx, _, _ = _sync_index_from_drive(cfg, drive, hmac_key)
        rec = _resolve_target_entry(idx["entries"], target=target, allow_ephemeral=True)

    fid: Optional[str] = str(rec["file_id"]) if rec is not None else None
    if fid is None and DRIVE_ID_RE.match(target.strip()):
        # Direct ID probe so we still explicitly refuse non-cache Drive files!
        probe = drive.get_file(target.strip())
        if probe is not None:
            props_p = probe.get("appProperties") if isinstance(probe.get("appProperties"), dict) else {}
            if props_p.get(APP_PROP_CACHE) != "1":
                raise ColabPolicyError(
                    "Refused: target Drive file was not created by ztc-workfusion cache (missing ztc_wf_cache=1)."
                )
            fid = str(probe["id"])
    if fid is None:
        raise ColabError(f"Cache entry not found: {target!r}.")

    live = drive.get_file(fid)
    if live is not None:
        props = live.get("appProperties") if isinstance(live.get("appProperties"), dict) else {}
        if props.get(APP_PROP_CACHE) != "1":
            raise ColabPolicyError(
                "Refused: target Drive file lacks appProperties.ztc_wf_cache='1'; will not delete user files."
            )
        owner_job = str(props.get(APP_PROP_JOB) or "")
        enforce_jid = _enforce_owner_job_id or (
            str(getattr(ctx, "job_id", None) or "") if getattr(ctx, "is_worker", False) else ""
        )
        if enforce_jid or getattr(ctx, "is_worker", False):
            if not enforce_jid or owner_job != enforce_jid:
                raise ColabPolicyError(
                    f"Refused: worker job '{enforce_jid}' may only delete Drive cache entries it created "
                    f"(entry owner: {owner_job or 'coordinator/untagged'})."
                )
        if not drive.delete_file(fid):
            raise ColabError(f"Failed to delete Drive cache file '{fid}'.")

    with _ordered_lock(cfg.colab_drive_cache_lock, _LOCK_LEVEL_DRIVE_CACHE, timeout=30.0):
        cur_idx = _load_index_unlocked(cfg.colab_drive_cache_file)
        removed = cur_idx["entries"].pop(fid, None)
        _save_index_unlocked(cfg.colab_drive_cache_file, cur_idx)

    return {
        "ok": True,
        "deleted": True,
        "already_gone": live is None,
        "file_id": fid,
        "key": (removed or rec or {}).get("key"),
        "name": (removed or rec or {}).get("name"),
        "tar_bytes": int((removed or rec or {}).get("tar_bytes") or 0),
    }


def cache_verify(
    config: WorkfusionConfig,
    ctx: Any,
    *,
    target: str,
    token_provider: Optional[TokenProvider] = None,
    _spec_override: Optional[dict[str, Any]] = None,
    _policy_override: Optional[Any] = None,
) -> dict[str, Any]:
    """Verify a Drive cache entry's live metadata, MD5 checksum, size, and local HMAC (0 bytes downloaded)."""
    from .colab import ColabError, _ordered_lock, load_effective_policy
    from .colab_relay import should_use_relay, submit_relay_cache_verify

    if should_use_relay(ctx) and token_provider is None and _relay_heartbeat_present(ctx):
        return submit_relay_cache_verify(Path(ctx.job_dir), target=target)

    cfg = dataclasses.replace(config, state_dir=ctx.state_dir) if ctx.state_dir != config.state_dir else config
    spec = _spec_override if _spec_override is not None else (
        read_json(ctx.job_dir / "spec.json", default=None) if getattr(ctx, "job_dir", None) else None
    )
    policy = _policy_override if _policy_override is not None else load_effective_policy(cfg, ctx, spec)
    drive = _make_drive_client(cfg, policy, token_provider=token_provider)
    hmac_key = load_or_create_hmac_key(cfg)

    with _ordered_lock(cfg.colab_drive_cache_lock, _LOCK_LEVEL_DRIVE_CACHE, timeout=30.0):
        idx = _load_index_unlocked(cfg.colab_drive_cache_file)
    rec = _resolve_target_entry(idx["entries"], target=target, allow_ephemeral=True)
    if rec is None:
        idx, _, _ = _sync_index_from_drive(cfg, drive, hmac_key)
        rec = _resolve_target_entry(idx["entries"], target=target, allow_ephemeral=True)
    if rec is None:
        raise ColabError(f"Cache entry not found: {target!r}.")

    fid = str(rec["file_id"])
    live = drive.get_file(fid)
    if live is None:
        return {
            "ok": False,
            "file_id": fid,
            "key": rec.get("key"),
            "name": rec.get("name"),
            "mismatches": ["not_found_on_drive"],
            "downloaded_bytes": 0,
        }
    ok_mac, reasons = verify_entry_mac(hmac_key, live)
    mismatches = list(reasons)
    if rec.get("tar_bytes") and int(live.get("size") or -1) != int(rec["tar_bytes"]):
        mismatches.append("index_size_mismatch")
    if rec.get("tar_md5") and str(live.get("md5Checksum") or "").lower() != str(rec["tar_md5"]).lower():
        mismatches.append("index_md5_mismatch")
    ok_all = ok_mac and len(mismatches) == 0
    if ok_all:
        with _ordered_lock(cfg.colab_drive_cache_lock, _LOCK_LEVEL_DRIVE_CACHE, timeout=30.0):
            cur_idx = _load_index_unlocked(cfg.colab_drive_cache_file)
            cur_idx["entries"][fid] = _record_from_meta(live, prev=rec)
            _save_index_unlocked(cfg.colab_drive_cache_file, cur_idx)
    return {
        "ok": ok_all,
        "file_id": fid,
        "key": rec.get("key"),
        "name": rec.get("name"),
        "base_name": rec.get("base_name"),
        "tar_bytes": int(live.get("size") or 0),
        "md5Checksum": str(live.get("md5Checksum") or "").lower(),
        "tar_sha256": str((live.get("appProperties") or {}).get(APP_PROP_TAR_SHA) or "").lower(),
        "mac_valid": ok_mac,
        "mismatches": mismatches,
        "downloaded_bytes": 0,
    }


def gc_drive_cache(
    config: WorkfusionConfig,
    ctx: Any,
    *,
    max_incomplete_age_s: float = 86400.0,
    token_provider: Optional[TokenProvider] = None,
) -> dict[str, Any]:
    """Best-effort cleanup of stale incomplete uploads (`> 24h`) and ephemeral files of terminal jobs."""
    from .colab import _ordered_lock, load_effective_policy

    cfg = dataclasses.replace(config, state_dir=ctx.state_dir) if ctx.state_dir != config.state_dir else config
    policy = load_effective_policy(cfg, ctx, None)
    drive = _make_drive_client(cfg, policy, token_provider=token_provider)
    files = drive.list_cache_files(include_trashed=False)
    now = time.time()
    deleted_ids: list[str] = []

    def _iso_age_s(iso: str) -> Optional[float]:
        if not iso:
            return None
        try:
            from datetime import datetime, timezone

            dt = datetime.fromisoformat(iso.replace("Z", "+00:00"))
            return max(0.0, now - dt.astimezone(timezone.utc).timestamp())
        except ValueError:
            return None

    for m in files:
        fid = str(m.get("id") or "")
        props = m.get("appProperties") if isinstance(m.get("appProperties"), dict) else {}
        if props.get(APP_PROP_CACHE) != "1":
            continue
        should_del = False
        if props.get(APP_PROP_COMPLETE) == "0":
            age = _iso_age_s(str(m.get("createdTime") or ""))
            if age is not None and age >= max_incomplete_age_s:
                should_del = True
        elif props.get(APP_PROP_EPHEMERAL) == "1":
            jid = str(props.get(APP_PROP_JOB) or "")
            if jid:
                idx_rec = read_json(cfg.jobs_index_dir / f"{jid}.json", default=None)
                jdir_s = idx_rec.get("job_dir") if isinstance(idx_rec, dict) else None
                if isinstance(jdir_s, str) and jdir_s:
                    st = read_status(JobFiles(Path(jdir_s)))
                    if is_terminal_value(st.get("status")):
                        should_del = True
            else:
                age = _iso_age_s(str(m.get("createdTime") or ""))
                if age is not None and age >= max_incomplete_age_s:
                    should_del = True
        if should_del and drive.delete_file(fid):
            deleted_ids.append(fid)

    if deleted_ids:
        with _ordered_lock(cfg.colab_drive_cache_lock, _LOCK_LEVEL_DRIVE_CACHE, timeout=30.0):
            cur_idx = _load_index_unlocked(cfg.colab_drive_cache_file)
            for fid in deleted_ids:
                cur_idx["entries"].pop(fid, None)
            _save_index_unlocked(cfg.colab_drive_cache_file, cur_idx)
    return {"ok": True, "deleted_count": len(deleted_ids), "deleted_ids": deleted_ids}


# ---------------------------------------------------------------------------- Runtime single-pass `fetch` script

def _build_remote_fetch_script(
    *,
    file_id: str,
    expect_tar_sha: str,
    expect_size: int,
    expect_key: str,
    base_name: str,
    dst: str,
    verify_manifest: bool,
    drive_api_base: str,
    tok_path: str,
    tok_dir: str,
    status_path: str,
    run_dir: str,
    allow_loopback: bool,
    allow_symlinks: bool = False,
) -> str:
    """Build standalone `python3 -I` script executed detached on the Colab runtime.

    Zero secrets are embedded: the narrowed `drive.file` token is read from `tok_path` (`0600`),
    immediately zero-overwritten + unlinked BEFORE opening any HTTP request, and never written to
    status JSON, stdout, or IPython globals.
    """
    from .colab import SAFE_EXTRACT_STREAM_PY

    cfg_lit = json.dumps(
        {
            "file_id": file_id,
            "expect_tar_sha": expect_tar_sha.lower(),
            "expect_size": int(expect_size),
            "expect_key": expect_key.lower(),
            "base_name": base_name,
            "dst": dst.rstrip("/") or "/content",
            "verify_manifest": bool(verify_manifest),
            "drive_api_base": drive_api_base.rstrip("/"),
            "tok_path": tok_path,
            "tok_dir": tok_dir,
            "status_path": status_path,
            "run_dir": run_dir,
            "allow_loopback": bool(allow_loopback),
            "allow_symlinks": bool(allow_symlinks),
        },
        ensure_ascii=True,
    )
    return (
        "import contextlib, hashlib, http.client, json, os, random, re, shutil, stat, sys, "
        "tarfile, time, urllib.error, urllib.parse, urllib.request\n\n"
        + SAFE_EXTRACT_STREAM_PY
        + "\n\n"
        f"CFG = json.loads({cfg_lit!r})\n"
        "_SECRET = ''\n\n"
        "def _wipe_token():\n"
        "    tp = CFG['tok_path']\n"
        "    td = CFG['tok_dir']\n"
        "    try:\n"
        "        if os.path.isfile(tp) and not os.path.islink(tp):\n"
        "            sz = max(64, os.path.getsize(tp))\n"
        "            with open(tp, 'r+b') as fh:\n"
        "                fh.seek(0)\n"
        "                fh.write(b'\\x00' * sz)\n"
        "                fh.flush()\n"
        "                os.fsync(fh.fileno())\n"
        "            os.unlink(tp)\n"
        "    except Exception:\n"
        "        with contextlib.suppress(Exception):\n"
        "            os.unlink(tp)\n"
        "    with contextlib.suppress(Exception):\n"
        "        os.rmdir(td)\n\n"
        "def _clean_msg(msg):\n"
        "    s = str(msg or '')\n"
        "    if _SECRET:\n"
        "        s = s.replace(_SECRET, '<REDACTED>')\n"
        "    s = re.sub(r'ya29\\.[A-Za-z0-9._-]+', '<REDACTED>', s)\n"
        "    s = re.sub(r'1//[A-Za-z0-9._-]+', '<REDACTED>', s)\n"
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
        "class _NoRedir(urllib.request.HTTPRedirectHandler):\n"
        "    def redirect_request(self, req, fp, code, msg, headers, newurl):\n"
        "        return None\n\n"
        "class _ResumingDriveStream:\n"
        "    def __init__(self, url, token, quota_proj, expect_size, allow_lb):\n"
        "        self.url = url\n"
        "        self.token = token\n"
        "        self.quota_proj = quota_proj\n"
        "        self.expect_size = expect_size\n"
        "        pu = urllib.parse.urlsplit(url)\n"
        "        host = (pu.hostname or '').lower()\n"
        "        if allow_lb and host in ('127.0.0.1', 'localhost', '::1'):\n"
        "            self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedir())\n"
        "        elif pu.scheme == 'https' and host == 'www.googleapis.com':\n"
        "            self.opener = urllib.request.build_opener(_NoRedir())\n"
        "        else:\n"
        "            raise RuntimeError(f'untrusted_drive_host:{host}')\n"
        "        self.resp = None\n"
        "        self.offset = 0\n"
        "        self.hasher = hashlib.sha256()\n"
        "        self.retries = 0\n"
        "        self.max_retries = 6\n"
        "        self.eof = False\n"
        "    def _open_at(self, pos):\n"
        "        self._close_resp()\n"
        "        hdrs = {'Accept': 'application/octet-stream'}\n"
        "        if pos > 0:\n"
        "            hdrs['Range'] = f'bytes={pos}-'\n"
        "        req = urllib.request.Request(self.url, method='GET', headers=hdrs)\n"
        "        req.add_unredirected_header('Authorization', f'Bearer {self.token}')\n"
        "        req.add_unredirected_header('x-goog-user-project', self.quota_proj)\n"
        "        resp = self.opener.open(req, timeout=120.0)\n"
        "        st = int(getattr(resp, 'status', 200))\n"
        "        if pos > 0:\n"
        "            cr = str(resp.headers.get('Content-Range') or '')\n"
        "            if st != 206 or not cr.startswith(f'bytes {pos}-'):\n"
        "                resp.close()\n"
        "                raise RuntimeError(f'range_resume_rejected:status={st}')\n"
        "        self.resp = resp\n"
        "    def _close_resp(self):\n"
        "        if self.resp is not None:\n"
        "            with contextlib.suppress(Exception):\n"
        "                self.resp.close()\n"
        "            self.resp = None\n"
        "    def read(self, n=-1):\n"
        "        if self.eof:\n"
        "            return b''\n"
        "        if n is None or n < 0:\n"
        "            n = 1048576\n"
        "        while True:\n"
        "            try:\n"
        "                if self.resp is None:\n"
        "                    self._open_at(self.offset)\n"
        "                chunk = self.resp.read(n)\n"
        "                if chunk:\n"
        "                    self.hasher.update(chunk)\n"
        "                    self.offset += len(chunk)\n"
        "                    return chunk\n"
        "                # EOF from current HTTP response: if shorter than expect_size, resume via Range!\n"
        "                self._close_resp()\n"
        "                if self.expect_size > 0 and self.offset < self.expect_size:\n"
        "                    if self.retries >= self.max_retries:\n"
        "                        raise RuntimeError(f'truncated_download:{self.offset}/{self.expect_size}')\n"
        "                    self.retries += 1\n"
        "                    time.sleep(min(10.0, 0.4 * (2 ** (self.retries - 1)) + random.uniform(0.05, 0.3)))\n"
        "                    continue\n"
        "                self.eof = True\n"
        "                return b''\n"
        "            except urllib.error.HTTPError as exc:\n"
        "                code = int(exc.code)\n"
        "                body = b''\n"
        "                with contextlib.suppress(Exception):\n"
        "                    body = exc.read(2048)\n"
        "                with contextlib.suppress(Exception):\n"
        "                    exc.close()\n"
        "                self._close_resp()\n"
        "                reason = ''\n"
        "                try:\n"
        "                    je = json.loads(body.decode('utf-8', 'replace')).get('error', {})\n"
        "                    errs = je.get('errors') or []\n"
        "                    reason = str((errs[0].get('reason') if errs else '') or je.get('status') or '')\n"
        "                except Exception:\n"
        "                    pass\n"
        "                if reason == 'cannotDownloadAbusiveFile':\n"
        "                    raise RuntimeError('cannotDownloadAbusiveFile') from None\n"
        "                retryable = code in (408, 429, 500, 502, 503, 504) or (\n"
        "                    code == 403 and reason in ('rateLimitExceeded', 'userRateLimitExceeded', 'downloadQuotaExceeded')\n"
        "                )\n"
        "                if retryable and self.retries < self.max_retries:\n"
        "                    self.retries += 1\n"
        "                    time.sleep(min(15.0, 0.5 * (2 ** (self.retries - 1)) + random.uniform(0.05, 0.3)))\n"
        "                    continue\n"
        "                raise RuntimeError(f'drive_http_{code}:{reason or \"error\"}') from None\n"
        "            except (urllib.error.URLError, http.client.HTTPException, OSError, TimeoutError) as exc:\n"
        "                self._close_resp()\n"
        "                if self.retries < self.max_retries:\n"
        "                    self.retries += 1\n"
        "                    time.sleep(min(10.0, 0.4 * (2 ** (self.retries - 1)) + random.uniform(0.05, 0.3)))\n"
        "                    continue\n"
        "                raise RuntimeError(f'download_io_error:{type(exc).__name__}') from None\n"
        "    def drain_rest(self):\n"
        "        while not self.eof:\n"
        "            if not self.read(1048576):\n"
        "                break\n"
        "        self._close_resp()\n\n"
        "def _manifest_hash(root, allow_symlinks=False):\n"
        "    h_all = hashlib.sha256()\n"
        "    if allow_symlinks:\n"
        "        h_all.update(b'M\\tnoderef\\n')\n"
        "    def _hf(fp):\n"
        "        h = hashlib.sha256()\n"
        "        sz = 0\n"
        "        with open(fp, 'rb') as fh:\n"
        "            while True:\n"
        "                b = fh.read(1048576)\n"
        "                if not b:\n"
        "                    break\n"
        "                h.update(b)\n"
        "                sz += len(b)\n"
        "        return h.hexdigest(), sz\n"
        "    if os.path.islink(root):\n"
        "        raise RuntimeError('symlink_in_extracted_root')\n"
        "    base = os.path.basename(root.rstrip('/\\\\'))\n"
        "    if os.path.isfile(root):\n"
        "        hx, sz = _hf(root)\n"
        "        h_all.update(f'F\\t{base}\\t{sz}\\t{hx}\\n'.encode('utf-8'))\n"
        "        return h_all.hexdigest()\n"
        "    entries = []\n"
        "    for dp, dns, fns in os.walk(root, followlinks=False):\n"
        "        dns.sort()\n"
        "        fns.sort()\n"
        "        rel_dir = os.path.relpath(dp, root).replace(os.sep, '/')\n"
        "        for dn in list(dns):\n"
        "            fd = os.path.join(dp, dn)\n"
        "            r = dn if rel_dir == '.' else f'{rel_dir}/{dn}'\n"
        "            if os.path.islink(fd):\n"
        "                if not allow_symlinks:\n"
        "                    raise RuntimeError('symlink_in_extracted_tree')\n"
        "                entries.append(('L', f'{base}/{r}', os.readlink(fd)))\n"
        "                dns.remove(dn)\n"
        "                continue\n"
        "            entries.append(('D', f'{base}/{r}', fd))\n"
        "        for fn in fns:\n"
        "            ff = os.path.join(dp, fn)\n"
        "            r = fn if rel_dir == '.' else f'{rel_dir}/{fn}'\n"
        "            if os.path.islink(ff):\n"
        "                if not allow_symlinks:\n"
        "                    raise RuntimeError('unsafe_extracted_file')\n"
        "                entries.append(('L', f'{base}/{r}', os.readlink(ff)))\n"
        "                continue\n"
        "            if not os.path.isfile(ff):\n"
        "                raise RuntimeError('unsafe_extracted_file')\n"
        "            entries.append(('F', f'{base}/{r}', ff))\n"
        "    entries.sort(key=lambda x: (x[1], x[0]))\n"
        "    for kind, rpath, fpath in entries:\n"
        "        if kind == 'D':\n"
        "            h_all.update(f'D\\t{rpath}\\n'.encode('utf-8'))\n"
        "        elif kind == 'L':\n"
        "            h_all.update(f'L\\t{rpath}\\t{fpath}\\n'.encode('utf-8'))\n"
        "        else:\n"
        "            hx, sz = _hf(fpath)\n"
        "            h_all.update(f'F\\t{rpath}\\t{sz}\\t{hx}\\n'.encode('utf-8'))\n"
        "    return h_all.hexdigest()\n\n"
        "def _safe_extract_stream(stream, stage_dir, expect_base):\n"
        "    files_out, _, _ = safe_extract_tar_stream(\n"
        "        stream, stage_dir, expect_base=expect_base, allow_symlinks=bool(CFG.get('allow_symlinks')), tar_mode='r|'\n"
        "    )\n"
        "    return files_out\n\n"
        "def main():\n"
        "    global _SECRET\n"
        "    t_all = time.monotonic()\n"
        "    stage_dir = ''\n"
        "    backup_dir = ''\n"
        "    try:\n"
        "        tp = CFG['tok_path']\n"
        "        with contextlib.suppress(OSError):\n"
        "            os.chmod(tp, 0o600)\n"
        "        try:\n"
        "            with open(tp, 'rb') as fh:\n"
        "                tok_obj = json.loads(fh.read(16384).decode('utf-8'))\n"
        "        finally:\n"
        "            _wipe_token()\n"
        "        token = str(tok_obj.get('t') or '').strip()\n"
        "        quota_proj = str(tok_obj.get('p') or '').strip()\n"
        "        _SECRET = token\n"
        "        if not token or not quota_proj:\n"
        "            raise RuntimeError('empty_token_or_quota_project')\n"
        "        dst = CFG['dst']\n"
        "        os.makedirs(dst, exist_ok=True)\n"
        "        du = shutil.disk_usage(dst)\n"
        "        need = int(CFG['expect_size'] * 1.15) + (16 * 1024 * 1024 if CFG['expect_size'] > 1048576 else 0)\n"
        "        if du.free < need:\n"
        "            raise RuntimeError(f'insufficient_disk:free={du.free},need={need}')\n"
        "        nonce = f'{os.getpid()}_{int(time.time() * 1000)}'\n"
        "        stage_dir = os.path.join(dst, f'.wf_fetch_stage_{nonce}')\n"
        "        os.makedirs(stage_dir, mode=0o700, exist_ok=False)\n"
        "        url = f\"{CFG['drive_api_base']}/files/{urllib.parse.quote(CFG['file_id'], safe='')}?alt=media\"\n"
        "        t_dl = time.monotonic()\n"
        "        stream = _ResumingDriveStream(url, token, quota_proj, CFG['expect_size'], CFG['allow_loopback'])\n"
        "        files_out = _safe_extract_stream(stream, stage_dir, CFG['base_name'])\n"
        "        stream.drain_rest()\n"
        "        dl_s = max(0.001, time.monotonic() - t_dl)\n"
        "        got_sha = stream.hasher.hexdigest().lower()\n"
        "        got_bytes = int(stream.offset)\n"
        "        if got_bytes != CFG['expect_size']:\n"
        "            raise RuntimeError(f'tar_size_mismatch:got={got_bytes},expect={CFG[\"expect_size\"]}')\n"
        "        if got_sha != CFG['expect_tar_sha']:\n"
        "            raise RuntimeError('tar_sha256_mismatch')\n"
        "        staged_target = os.path.join(stage_dir, CFG['base_name'])\n"
        "        if not os.path.exists(staged_target):\n"
        "            raise RuntimeError('missing_extracted_target')\n"
        "        got_manifest = None\n"
        "        if CFG['verify_manifest']:\n"
        "            got_manifest = _manifest_hash(staged_target, allow_symlinks=bool(CFG.get('allow_symlinks')))\n"
        "            if got_manifest != CFG['expect_key']:\n"
        "                raise RuntimeError('manifest_sha256_mismatch')\n"
        "        final_target = os.path.join(dst, CFG['base_name'])\n"
        "        if os.path.exists(final_target) or os.path.islink(final_target):\n"
        "            backup_dir = os.path.join(dst, f'.wf_fetch_bak_{nonce}')\n"
        "            os.replace(final_target, backup_dir)\n"
        "        try:\n"
        "            os.replace(staged_target, final_target)\n"
        "        except Exception:\n"
        "            if backup_dir and (os.path.exists(backup_dir) or os.path.islink(backup_dir)):\n"
        "                with contextlib.suppress(Exception):\n"
        "                    os.replace(backup_dir, final_target)\n"
        "            raise\n"
        "        if backup_dir:\n"
        "            if os.path.isdir(backup_dir) and not os.path.islink(backup_dir):\n"
        "                shutil.rmtree(backup_dir, ignore_errors=True)\n"
        "            else:\n"
        "                with contextlib.suppress(OSError):\n"
        "                    os.unlink(backup_dir)\n"
        "        tot_s = max(0.001, time.monotonic() - t_all)\n"
        "        _write_status({\n"
        "            'ok': True,\n"
        "            'tar_bytes': got_bytes,\n"
        "            'tar_sha256': got_sha,\n"
        "            'manifest_sha256': got_manifest,\n"
        "            'manifest_verified': bool(CFG['verify_manifest']),\n"
        "            'files_extracted': files_out,\n"
        "            'retries': stream.retries,\n"
        "            'download_s': round(dl_s, 3),\n"
        "            'total_s': round(tot_s, 3),\n"
        "            'mb_per_s': round((got_bytes / (1024.0 * 1024.0)) / dl_s, 3),\n"
        "            'dst_path': final_target.replace('\\\\', '/'),\n"
        "        })\n"
        "    except Exception as exc:\n"
        "        _write_status({'ok': False, 'error': _clean_msg(exc)})\n"
        "    finally:\n"
        "        _wipe_token()\n"
        "        if stage_dir and os.path.isdir(stage_dir):\n"
        "            shutil.rmtree(stage_dir, ignore_errors=True)\n"
        "        rd = CFG.get('run_dir')\n"
        "        if rd and os.path.isdir(rd):\n"
        "            shutil.rmtree(rd, ignore_errors=True)\n\n"
        "if __name__ == '__main__':\n"
        "    main()\n"
    )


def fetch_to_runtime(
    config: WorkfusionConfig,
    ctx: Any,
    *,
    session: str,
    file_id: Optional[str] = None,
    key: Optional[str] = None,
    name: Optional[str] = None,
    dst: str,
    timeout: float = 600.0,
    verify_manifest: bool = True,
    client_factory: Optional[Callable[[WorkfusionConfig, Any], Any]] = None,
    token_provider: Optional[TokenProvider] = None,
    abort_cb: Optional[Callable[[], bool]] = None,
    _spec_override: Optional[dict[str, Any]] = None,
    _policy_override: Optional[Any] = None,
    _clamp_timeout: bool = False,
) -> dict[str, Any]:
    """Fetch a cached Google Drive archive directly into a Colab runtime via async single-pass stream.

    - Authenticates Drive metadata via live `files.get` + local HMAC-SHA256 `ztc_wf_mac`.
    - Mints a fresh narrowed `drive.file` token per fetch.
    - Delivers token via HTTPS Jupyter Contents API `PUT` to a `0600` file (NEVER in exec code/history/logs).
    - Detached `python3 -I` child immediately zero-overwrites + unlinks the token BEFORE download.
    - Polls status JSON over pure HTTPS (no WebSocket or relay slot held during download!).
    - Overwrites token file with `{"t":""}` before `DELETE` in `finally` to defeat Jupyter trash retention.
    """
    from .colab import (
        _ALLOWED_COLAB_DST_ROOTS,
        ColabClient,
        ColabError,
        ColabPolicyError,
        _ordered_lock,
        _runtime_op_lease,
        _verify_session_access,
        load_effective_policy,
        sanitize_diagnostic,
        validate_colab_path,
    )
    from .colab_relay import runtime_op_serialize_lock, should_use_relay, submit_relay_fetch

    selectors = sum(1 for x in (file_id, key, name) if x)
    if selectors != 1:
        raise ColabPolicyError("fetch requires exactly one of --key, --name, or file_id.")

    if should_use_relay(ctx) and client_factory is None and token_provider is None:
        return submit_relay_fetch(
            Path(ctx.job_dir),
            session_name=session,
            file_id=file_id,
            key=key,
            name=name,
            dst=dst,
            timeout=float(timeout),
            verify_manifest=bool(verify_manifest),
        )

    cfg = dataclasses.replace(config, state_dir=ctx.state_dir) if ctx.state_dir != config.state_dir else config
    _verify_session_access(cfg, ctx, session, allow_coordinator_any_wf=(not getattr(ctx, "is_worker", False)))
    spec = _spec_override if _spec_override is not None else (
        read_json(ctx.job_dir / "spec.json", default=None) if getattr(ctx, "job_dir", None) else None
    )
    policy = _policy_override if _policy_override is not None else load_effective_policy(cfg, ctx, spec)
    clean_dst = validate_colab_path(dst, allowed_roots=_ALLOWED_COLAB_DST_ROOTS, label="dst")
    quota_project = _require_quota_project(cfg)

    drive = _make_drive_client(cfg, policy, token_provider=token_provider)
    hmac_key = load_or_create_hmac_key(cfg)

    # Resolve entry and perform live `files.get` + strict HMAC verification.
    target_fid: Optional[str] = None
    if file_id:
        if not DRIVE_ID_RE.match(str(file_id)):
            raise ColabPolicyError("Invalid Drive file_id.")
        target_fid = str(file_id)
    else:
        with _ordered_lock(cfg.colab_drive_cache_lock, _LOCK_LEVEL_DRIVE_CACHE, timeout=30.0):
            idx = _load_index_unlocked(cfg.colab_drive_cache_file)
        rec = _resolve_target_entry(idx["entries"], key=key, name=name, allow_ephemeral=True)
        if rec is None:
            idx, _, _ = _sync_index_from_drive(cfg, drive, hmac_key)
            rec = _resolve_target_entry(idx["entries"], key=key, name=name, allow_ephemeral=True)
        if rec is None:
            raise ColabError(f"Drive cache entry not found for {key or name!r}.")
        target_fid = str(rec["file_id"])

    live = drive.get_file(target_fid)
    if live is None:
        raise ColabError(f"Drive cache file '{target_fid}' not found on Google Drive (404).")
    ok_mac, bad_reasons = verify_entry_mac(hmac_key, live)
    if not ok_mac:
        raise ColabPolicyError(
            f"Refused to fetch Drive file '{target_fid}': metadata integrity/HMAC check failed "
            f"({', '.join(bad_reasons)})."
        )

    props = live["appProperties"]
    expect_key = str(props[APP_PROP_KEY]).lower()
    expect_tar_sha = str(props[APP_PROP_TAR_SHA]).lower()
    expect_size = int(live["size"])
    base_name = str(props[APP_PROP_BASE])
    entry_name = str(props.get(APP_PROP_NAME) or "") or None
    allow_symlinks = (props.get(APP_PROP_DEREF) == "0")

    # Always mint a FRESH narrowed `drive.file` token dedicated to this fetch!
    fetch_tok = _verify_narrowed_scope(
        token_provider() if token_provider is not None else mint_drive_file_token(cfg, policy)
    )
    extra_secrets = (fetch_tok.access_token,) + drive.extra_secrets()

    client = client_factory(cfg, policy) if client_factory else ColabClient(cfg, policy=policy)
    http = client.http_for_session(session, refresh=True, timeout=60.0)
    if http is None:
        raise ColabError(f"Could not obtain runtime proxy URL/token for session '{session}'.")

    fid_nonce = uuid.uuid4().hex[:12]
    tok_dir = f"/content/wf_dtok_{fid_nonce}"
    tok_path = f"{tok_dir}/t"
    run_dir = f"/tmp/wf_fetch_{fid_nonce}"
    run_py = f"{run_dir}/run.py"
    status_path = f"/content/wf_fetch_{fid_nonce}.status.json"

    script_src = _build_remote_fetch_script(
        file_id=target_fid,
        expect_tar_sha=expect_tar_sha,
        expect_size=expect_size,
        expect_key=expect_key,
        base_name=base_name,
        dst=clean_dst,
        verify_manifest=bool(verify_manifest),
        drive_api_base=cfg.drive_api_base or DEFAULT_DRIVE_API_BASE,
        tok_path=tok_path,
        tok_dir=tok_dir,
        status_path=status_path,
        run_dir=run_dir,
        allow_loopback=bool(cfg.allow_loopback_colab_url),
        allow_symlinks=allow_symlinks,
    )

    prep_code = (
        "import os\n"
        f"os.makedirs({tok_dir!r}, mode=0o700, exist_ok=True)\n"
        f"os.chmod({tok_dir!r}, 0o700)\n"
        f"fd = os.open({tok_path!r}, os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600)\n"
        "os.close(fd)\n"
        f"os.chmod({tok_path!r}, 0o600)\n"
        f"os.makedirs({run_dir!r}, mode=0o700, exist_ok=True)\n"
        f"fd2 = os.open({run_py!r}, os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600)\n"
        f"try:\n    os.write(fd2, {script_src!r}.encode('utf-8'))\n"
        "finally:\n    os.close(fd2)\n"
        "print('WF_PREP=OK')\n"
    )
    launch_code = (
        "import os, subprocess, sys\n"
        f"os.chmod({tok_path!r}, 0o600)\n"
        f"p = subprocess.Popen([sys.executable, '-I', {run_py!r}], "
        "stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, "
        "start_new_session=True, close_fds=True)\n"
        "try:\n"
        "    with open('/tmp/wf_pids.txt', 'a', encoding='utf-8') as _f:\n"
        "        _f.write(f'{p.pid}\\n')\n"
        "except OSError:\n    pass\n"
        "print(f'WF_FETCH_PID={p.pid}')\n"
    )

    def _run_short_exec(code_str: str, label: str) -> str:
        # Hold runtime_op_serialize_lock ONLY for non-worker contexts (Finding #5).
        if not getattr(ctx, "is_worker", False):
            with runtime_op_serialize_lock(cfg.state_dir, session, timeout=60.0, abort_cb=abort_cb) as got:
                if not got:
                    raise ColabError(f"Runtime '{session}' busy or stopping before fetch {label}.")
                ex = client.exec_code(session, code=code_str, timeout=45.0, wall_timeout=60.0)
        else:
            ex = client.exec_code(session, code=code_str, timeout=45.0, wall_timeout=60.0)
        if ex.returncode != 0:
            err_s = sanitize_diagnostic(ex.stderr or ex.stdout, limit=200, extra_secrets=extra_secrets)
            raise ColabError(f"Colab fetch {label} failed (rc={ex.returncode}): {err_s}")
        return ex.stdout

    eff_timeout = float(timeout) if _clamp_timeout else max(float(timeout), (expect_size / 30_000_000.0) + 300.0)
    t_host = time.monotonic()
    deadline = t_host + eff_timeout
    last_hb = t_host
    tok_uploaded = False
    remote_pid: Optional[int] = None
    succeeded = False

    with _runtime_op_lease(cfg, session, "fetch") as renew_lease:
        try:
            # 1. Prepare 0700/0600 token slot + isolated `run.py` on Colab (zero token in exec!).
            prep_out = _run_short_exec(prep_code, "prepare")
            if "WF_PREP=OK" not in prep_out:
                raise ColabError("Colab fetch prepare did not confirm WF_PREP=OK.")

            # 2. Deliver narrowed `drive.file` token over HTTPS Jupyter Contents API (`PUT`).
            tok_bytes = json.dumps(
                {"t": fetch_tok.access_token, "p": quota_project}, ensure_ascii=True
            ).encode("utf-8")
            http.put_chunk(tok_path, tok_bytes, timeout=30.0)
            tok_uploaded = True

            # 3. Launch detached `python3 -I` fetch worker and release runtime lock immediately.
            launch_out = _run_short_exec(launch_code, "launch")
            m_pid = re.search(r"WF_FETCH_PID=(\d+)", launch_out)
            if not m_pid:
                raise ColabError("Colab fetch launch did not return WF_FETCH_PID.")
            remote_pid = int(m_pid.group(1))

            # 4. Poll status JSON over pure HTTPS (no WebSocket, no relay slot held!).
            poll_sleep = 0.2
            st_obj: Optional[dict[str, Any]] = None
            while True:
                if abort_cb and abort_cb():
                    raise ColabError("Drive fetch aborted (runtime stopping or job cancelled).")
                now_m = time.monotonic()
                if now_m >= deadline:
                    raise ColabError(
                        f"Timed out waiting for Colab Drive fetch after {eff_timeout:.0f}s."
                    )
                if (now_m - last_hb) >= 30.0:
                    renew_lease()
                    last_hb = now_m
                try:
                    raw_st = http.get_content_bytes(status_path, timeout=20.0)
                    parsed = json.loads(raw_st.decode("utf-8", "replace"))
                    if isinstance(parsed, dict) and "ok" in parsed:
                        st_obj = parsed
                        break
                except ColabError as exc:
                    if getattr(exc, "http_status", None) == 404:
                        pass
                    elif getattr(exc, "http_status", None) in (401, 403):
                        refreshed = client.http_for_session(session, refresh=True, min_ttl_seconds=1e9, timeout=30.0)
                        if refreshed is not None:
                            http = refreshed
                    else:
                        # Transient polling hiccup; keep waiting until deadline.
                        pass
                except ValueError:
                    pass
                time.sleep(poll_sleep)
                poll_sleep = min(1.5, poll_sleep * 1.3)

            if not st_obj.get("ok"):
                err_txt = sanitize_diagnostic(
                    str(st_obj.get("error") or "remote fetch failed"),
                    limit=240,
                    extra_secrets=extra_secrets,
                )
                raise ColabError(f"Colab Drive fetch failed on '{session}': {err_txt}")

            host_s = max(0.001, time.monotonic() - t_host)
            dl_s = float(st_obj.get("download_s") or host_s)
            tar_bytes = int(st_obj.get("tar_bytes") or expect_size)
            mb_s = float(st_obj.get("mb_per_s") or round((tar_bytes / (1024.0 * 1024.0)) / max(0.001, dl_s), 3))
            succeeded = True
            return {
                "ok": True,
                "session": session,
                "file_id": target_fid,
                "key": expect_key,
                "name": entry_name,
                "base_name": base_name,
                "dst": clean_dst,
                "dst_path": str(st_obj.get("dst_path") or f"{clean_dst.rstrip('/')}/{base_name}"),
                "tar_bytes": tar_bytes,
                "tar_sha256": str(st_obj.get("tar_sha256") or expect_tar_sha),
                "manifest_sha256": st_obj.get("manifest_sha256"),
                "manifest_verified": bool(st_obj.get("manifest_verified")),
                "files_extracted": int(st_obj.get("files_extracted") or 0),
                "retries": int(st_obj.get("retries") or 0),
                "download_s": round(dl_s, 3),
                "seconds": round(host_s, 3),
                "mb_per_s": round(mb_s, 3),
                "token_scope": DRIVE_SCOPE,
            }
        finally:
            # If aborted or timed out while detached `run.py` may still be running, best-effort terminate it (M7).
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
            # Defeat Jupyter `delete_to_trash=True`: overwrite token file with `{"t":""}` BEFORE DELETE!
            if tok_uploaded:
                with contextlib.suppress(Exception):
                    if http.get_meta(tok_path, timeout=10.0) is not None:
                        with contextlib.suppress(Exception):
                            http.put_chunk(tok_path, b'{"t":""}', timeout=10.0)
                        http.delete_path(tok_path, timeout=10.0)
            with contextlib.suppress(Exception):
                http.delete_path(tok_dir, timeout=10.0)
            with contextlib.suppress(Exception):
                http.delete_path(status_path, timeout=10.0)


# ---------------------------------------------------------------------------- `push --via drive` orchestrator

def push_via_drive(
    config: WorkfusionConfig,
    ctx: Any,
    *,
    host: str,
    src: str,
    session: str,
    dst: str,
    chunk_bytes: int = DEFAULT_DRIVE_CHUNK_BYTES,
    timeout: float = 3600.0,
    verify_manifest: bool = True,
    dereference: bool = True,
    client_factory: Optional[Callable[[WorkfusionConfig, Any], Any]] = None,
    token_provider: Optional[TokenProvider] = None,
    ssh_builder: Optional[Callable[[str, str], list[str]]] = None,
    _precomputed_manifest: Optional[tuple[str, int, int, str]] = None,
) -> dict[str, Any]:
    """Push `<host>:<src>` to Colab `<session>:<dst>` via Google Drive staging (Colab login account `ztc-wf-cache`).

    - Reuses an existing complete MAC-valid permanent cache entry if the content key matches
      (and does NOT delete it afterwards!).
    - Otherwise streams an ephemeral cache entry (`ztc_wf_ephemeral='1'`), fetches it into the
      Colab runtime, and deletes ONLY the ephemeral Drive file in `finally`.
    """
    from .colab import _ordered_lock, load_effective_policy

    cfg = dataclasses.replace(config, state_dir=ctx.state_dir) if ctx.state_dir != config.state_dir else config
    t0 = time.monotonic()
    put_res = cache_put(
        cfg,
        ctx,
        host=host,
        src=src,
        name=None,
        chunk_bytes=chunk_bytes,
        ephemeral=True,
        dereference=bool(dereference),
        timeout=timeout,
        token_provider=token_provider,
        ssh_builder=ssh_builder,
        _precomputed_manifest=_precomputed_manifest,
    )
    fid = str(put_res["file_id"])
    reused_cache = bool(put_res.get("deduped"))
    created_ephemeral_id: Optional[str] = None if reused_cache else fid
    ephemeral_deleted: Optional[bool] = None

    try:
        rem_to = max(120.0, float(timeout) - (time.monotonic() - t0))
        fetch_res = fetch_to_runtime(
            cfg,
            ctx,
            session=session,
            file_id=fid,
            dst=dst,
            timeout=rem_to,
            verify_manifest=verify_manifest,
            client_factory=client_factory,
            token_provider=token_provider,
        )
    finally:
        if created_ephemeral_id is not None:
            ephemeral_deleted = False
            with contextlib.suppress(Exception):
                rm_res = cache_rm(
                    cfg, ctx, target=created_ephemeral_id, token_provider=token_provider
                )
                ephemeral_deleted = bool(rm_res.get("deleted"))

    total_s = max(0.001, time.monotonic() - t0)
    tar_bytes = int(fetch_res.get("tar_bytes") or put_res.get("tar_bytes") or 0)
    return {
        "ok": True,
        "via": "drive",
        "session": session,
        "host": host,
        "src": src,
        "dst": fetch_res["dst"],
        "dst_path": fetch_res["dst_path"],
        "key": put_res["key"],
        "src_manifest": put_res["key"],
        "dst_manifest": fetch_res.get("manifest_sha256") or put_res["key"],
        "tar_sha256": fetch_res["tar_sha256"],
        "tar_bytes": tar_bytes,
        "src_files": int(put_res.get("src_files") or 0),
        "src_bytes": int(put_res.get("src_bytes") or 0),
        "file_id": fid,
        "reused_cache": reused_cache,
        "ephemeral": not reused_cache,
        "ephemeral_deleted": ephemeral_deleted,
        "upload_s": float(put_res.get("seconds") or 0.0),
        "upload_mb_per_s": float(put_res.get("mb_per_s") or 0.0),
        "fetch_s": float(fetch_res.get("download_s") or 0.0),
        "fetch_mb_per_s": float(fetch_res.get("mb_per_s") or 0.0),
        "seconds": round(total_s, 3),
        "mb_per_s": round((tar_bytes / (1024.0 * 1024.0)) / total_s, 3),
        "verified": bool(fetch_res.get("manifest_verified")),
    }
