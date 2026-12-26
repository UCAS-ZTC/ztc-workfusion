"""Helpers for driving Gemini Web models through `gemini-web-bridge` + native `codex.exe exec --json`.

Reuses `codex_runner.build_codex_command` and `CodexEventTranslator` so all isolation flags,
read-only sandboxing, tool evidence extraction, verification, and session resume stay identical
to the `codex` engine, while routing requests to a local loopback `Gemini-Web2API` backend via an
ephemeral `gemini-web-bridge` gateway (tool-call buffering, SSE validation, single-run token).
"""

from __future__ import annotations

import base64
import json
import os
import re
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Iterable, Optional

from .codex_runner import build_codex_command
from .engines import (
    GEMINI_WEB_EFFORTS,
    GEMINI_WEB_REASONING_SPECIALTY_MODELS,
    GEMINI_WEB_SPECIALTY_MODELS,
    split_gemini_web_model,
)
from .fsutil import FileLock
from .models import JobStatus

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
GWB_WRAPPER_SCRIPT: Path = PACKAGE_ROOT / "scripts" / "gwb_codex_exec.mjs"

DEFAULT_GWB_ROOT: Path = Path.home() / "tools" / "gemini-web-bridge"
DEFAULT_GWB_NODE: Path = DEFAULT_GWB_ROOT / "runtime" / "node24" / ("node.exe" if os.name == "nt" else "node")
DEFAULT_GWB_BRIDGE_DIR: Path = DEFAULT_GWB_ROOT / "bridge"
DEFAULT_GWB_BASE_URL: str = "http://127.0.0.1:8007/v1"

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def is_loopback_base_url(url: str) -> bool:
    try:
        parsed = urllib.parse.urlparse(str(url or "").strip())
    except ValueError:
        return False
    return parsed.scheme in ("http", "https") and (parsed.hostname or "").lower() in _LOOPBACK_HOSTS


def normalize_gwb_base_url(raw: Optional[str]) -> str:
    url = str(raw or DEFAULT_GWB_BASE_URL).strip().rstrip("/")
    if not url:
        url = DEFAULT_GWB_BASE_URL
    if not is_loopback_base_url(url):
        raise ValueError(
            f"gemini_web base URL must be a loopback http(s) address (127.0.0.1/localhost/::1), got {url!r}."
        )
    if not url.endswith("/v1"):
        url = url + "/v1"
    return url


def resolve_default_gwb_node() -> Optional[str]:
    env_val = os.environ.get("ZTC_WF_GWB_NODE", "").strip()
    if env_val.lower() in {"off", "none", "-"}:
        return None
    if env_val:
        p = Path(env_val).expanduser()
        return str(p) if p.is_file() else None
    return str(DEFAULT_GWB_NODE) if DEFAULT_GWB_NODE.is_file() else None


def resolve_default_gwb_bridge_dir() -> Optional[str]:
    env_val = os.environ.get("ZTC_WF_GWB_DIR", "").strip()
    if env_val.lower() in {"off", "none", "-"}:
        return None
    cand = Path(env_val).expanduser() if env_val else DEFAULT_GWB_BRIDGE_DIR
    return str(cand) if (cand / "integrations" / "provider.mjs").is_file() else None


def build_gemini_web_command(
    *,
    node_exe: str,
    codex_exe: str,
    workspace_dir: Path,
    resume_thread_id: Optional[str],
    fuse_overrides: Iterable[str] = (),
    read_only: bool = False,
    bypass_sandbox: bool = True,
    wrapper_script: Optional[Path] = None,
) -> list[str]:
    """Return `[node24, gwb_codex_exec.mjs, '--', codex.exe, 'exec', ...]` (model/effort passed via env)."""
    script = wrapper_script or GWB_WRAPPER_SCRIPT
    codex_cmd = build_codex_command(
        codex_argv=[codex_exe],
        model="",
        workspace_dir=workspace_dir,
        resume_thread_id=resume_thread_id,
        fuse_overrides=fuse_overrides,
        read_only=read_only,
        bypass_sandbox=bypass_sandbox,
        omit_model_args=True,
    )
    return [node_exe, str(script), "--", *codex_cmd]


def gemini_web_env(
    *,
    bridge_dir: str,
    base_url: str,
    model: str,
) -> dict[str, str]:
    backend_model, effort = split_gemini_web_model(model)
    env = {
        "GWB_BRIDGE_DIR": bridge_dir,
        "GWB_BASE_URL": normalize_gwb_base_url(base_url),
        "GWB_MODEL": backend_model,
    }
    if effort:
        env["GWB_EFFORT"] = effort
    return env


def resolve_default_gwb_backend_exe(bridge_dir: Optional[str] = None) -> Optional[Path]:
    """Locate the local `gemini-web2api` binary (env override, sibling of `bridge_dir`, or default root)."""
    env_val = os.environ.get("ZTC_WF_GWB_BACKEND_BIN", "").strip()
    if env_val.lower() in {"off", "none", "-"}:
        return None
    if env_val:
        p = Path(env_val).expanduser()
        return p if p.is_file() else None
    roots: list[Path] = []
    if bridge_dir:
        roots.append(Path(bridge_dir).expanduser().parent)
    if DEFAULT_GWB_ROOT not in roots:
        roots.append(DEFAULT_GWB_ROOT)
    exe_name = "gemini-web2api.exe" if os.name == "nt" else "gemini-web2api"
    for root in roots:
        be_dir = root / "backend"
        if not be_dir.is_dir():
            continue
        direct = be_dir / exe_name
        if direct.is_file():
            return direct
        matches = sorted(be_dir.glob(f"*/{exe_name}"), reverse=True)
        if matches:
            return matches[0]
    return None


def _autostart_enabled() -> bool:
    raw = os.environ.get("ZTC_WF_GWB_AUTOSTART", "1").strip().lower()
    return raw not in {"0", "false", "no", "off"}


def _fetch_backend_models(norm_url: str, timeout: float = 2.0) -> list[str]:
    req = urllib.request.Request(f"{norm_url}/models", method="GET")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
    data = json.loads(raw)
    items = data.get("data") if isinstance(data, dict) else None
    return [
        str(it["id"]) for it in (items or [])
        if isinstance(it, dict) and isinstance(it.get("id"), str) and it["id"].strip()
    ]


def _spawn_detached_backend(exe: Path, host: str, port: int) -> None:
    env = os.environ.copy()
    env.setdefault("GEMINI_CONTINUE_SESSION", "true")
    cmd = [str(exe), "--listen", f"{host}:{port}", "--task-thinking"]
    kwargs: dict[str, Any] = {
        "cwd": str(exe.parent),
        "env": env,
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
        "close_fds": True,
    }
    if os.name == "nt":
        detached = getattr(subprocess, "DETACHED_PROCESS", 0x00000008)
        new_group = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)
        no_window = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
        kwargs["creationflags"] = detached | new_group | no_window
    else:
        kwargs["start_new_session"] = True
    subprocess.Popen(cmd, **kwargs)


def ensure_gemini_web_backend(
    *,
    base_url: str = DEFAULT_GWB_BASE_URL,
    bridge_dir: Optional[str] = None,
    state_dir: Optional[Path] = None,
    startup_timeout: float = 20.0,
) -> dict[str, Any]:
    """Ensure the loopback `Gemini-Web2API` backend is listening; auto-start it once if stopped."""
    norm_url = normalize_gwb_base_url(base_url)
    try:
        models = _fetch_backend_models(norm_url, timeout=1.5)
        return {"reachable": True, "auto_started": False, "base_url": norm_url, "models": models}
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        pass

    if not _autostart_enabled():
        return {
            "reachable": False,
            "auto_started": False,
            "base_url": norm_url,
            "error": f"Gemini-Web2API backend unreachable at {norm_url} (auto-start disabled).",
        }

    exe = resolve_default_gwb_backend_exe(bridge_dir)
    if exe is None:
        return {
            "reachable": False,
            "auto_started": False,
            "base_url": norm_url,
            "error": (
                f"Gemini-Web2API backend unreachable at {norm_url} and no local binary found under "
                f"{DEFAULT_GWB_ROOT / 'backend'} (set ZTC_WF_GWB_BACKEND_BIN or start it manually)."
            ),
        }

    parsed = urllib.parse.urlparse(norm_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    if ":" in host:
        host = f"[{host}]"

    lock_root = (Path(state_dir) if state_dir else (PACKAGE_ROOT / "state")) / "locks"
    lock_root.mkdir(parents=True, exist_ok=True)
    lock = FileLock(lock_root / f"gwb_autostart_{port}.lock")
    acquired = False
    for _ in range(40):
        if lock.try_acquire():
            acquired = True
            break
        try:
            models = _fetch_backend_models(norm_url, timeout=1.0)
            return {"reachable": True, "auto_started": False, "base_url": norm_url, "models": models}
        except (urllib.error.URLError, TimeoutError, OSError, ValueError):
            time.sleep(0.5)

    try:
        try:
            models = _fetch_backend_models(norm_url, timeout=1.5)
            return {"reachable": True, "auto_started": False, "base_url": norm_url, "models": models}
        except (urllib.error.URLError, TimeoutError, OSError, ValueError):
            pass

        try:
            _spawn_detached_backend(exe, host, port)
        except OSError as exc:
            return {
                "reachable": False,
                "auto_started": False,
                "base_url": norm_url,
                "error": f"Failed to auto-start {exe}: {exc}",
            }

        deadline = time.monotonic() + max(3.0, float(startup_timeout))
        last_models: list[str] = []
        reached_at: Optional[float] = None
        while time.monotonic() < deadline:
            time.sleep(0.5)
            try:
                last_models = _fetch_backend_models(norm_url, timeout=1.5)
            except (urllib.error.URLError, TimeoutError, OSError, ValueError):
                continue
            if reached_at is None:
                reached_at = time.monotonic()
            # Give account initialization a short grace window so `*-task` models finish loading.
            if any(m.endswith("-task") for m in last_models) or (time.monotonic() - reached_at) >= 4.0:
                return {
                    "reachable": True,
                    "auto_started": True,
                    "base_url": norm_url,
                    "models": last_models,
                    "executable": str(exe),
                }
        if reached_at is not None:
            return {
                "reachable": True,
                "auto_started": True,
                "base_url": norm_url,
                "models": last_models,
                "executable": str(exe),
            }
        return {
            "reachable": False,
            "auto_started": False,
            "base_url": norm_url,
            "error": f"Auto-started {exe} for {norm_url}, but backend did not become ready within {startup_timeout:.0f}s.",
        }
    finally:
        if acquired:
            lock.release()


def probe_gemini_web_health(
    *,
    node_exe: Optional[str],
    bridge_dir: Optional[str],
    codex_exe: Optional[str],
    base_url: str = DEFAULT_GWB_BASE_URL,
    timeout: float = 2.5,
) -> dict[str, Any]:
    """Fast loopback health check (zero tokens spent)."""
    out: dict[str, Any] = {
        "available": False,
        "ready": False,
        "base_url": base_url,
        "node_ok": bool(node_exe and Path(node_exe).is_file()),
        "bridge_ok": bool(bridge_dir and (Path(bridge_dir) / "integrations" / "provider.mjs").is_file()),
        "wrapper_ok": GWB_WRAPPER_SCRIPT.is_file(),
        "codex_ok": bool(codex_exe and Path(codex_exe).is_file()),
        "backend_reachable": False,
        "backend_models": [],
    }
    missing = [k for k in ("node_ok", "bridge_ok", "wrapper_ok", "codex_ok") if not out[k]]
    if missing:
        out["error"] = f"missing prerequisite(s): {', '.join(missing)}"
        return out
    try:
        norm_url = normalize_gwb_base_url(base_url)
    except ValueError as exc:
        out["error"] = str(exc)
        return out
    out["base_url"] = norm_url
    out["available"] = True
    out["autostart_available"] = bool(_autostart_enabled() and resolve_default_gwb_backend_exe(bridge_dir) is not None)

    try:
        model_ids = _fetch_backend_models(norm_url, timeout=timeout)
        out["backend_reachable"] = True
        out["backend_models"] = model_ids
        out["ready"] = any(m.endswith("-task") for m in model_ids) or bool(model_ids)
        if not any(m.endswith("-task") for m in model_ids):
            out["warning"] = (
                "Gemini-Web2API is reachable, but no *-task model is unlocked "
                "(likely guest mode; import a signed-in Google account at http://127.0.0.1:8007/accounts/import)."
            )
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        starter = DEFAULT_GWB_ROOT / "start-backend.cmd"
        out["error"] = (
            f"Gemini-Web2API backend unreachable at {norm_url} ({exc}). "
            + (
                "Auto-start is available and will launch it automatically on the next job/generation call."
                if out["autostart_available"]
                else f"Start {starter} (or your local Gemini-Web2API backend) first."
            )
        )
    return out


_DATA_URI_RE = re.compile(
    r"(?:!\[[^\]]*\]\(|\[[^\]]*\]\()?(data:([a-zA-Z0-9.+_-]+/[a-zA-Z0-9.+_-]+);base64,([A-Za-z0-9+/=\s]+))\)?",
)
_MIME_EXT: dict[str, str] = {
    "image/jpeg": ".jpg",
    "image/jpg": ".jpg",
    "image/png": ".png",
    "image/gif": ".gif",
    "image/webp": ".webp",
    "video/mp4": ".mp4",
    "video/webm": ".webm",
    "audio/mpeg": ".mp3",
    "audio/mp3": ".mp3",
    "audio/wav": ".wav",
    "audio/ogg": ".ogg",
    "audio/flac": ".flac",
    "audio/mp4": ".m4a",
}


def extract_and_save_data_uris(text: str, out_dir: Path, prefix: str = "gwb") -> tuple[str, list[dict[str, Any]]]:
    """Decode inline `data:<mime>;base64,...` blobs into `out_dir` and replace them with short references."""
    saved: list[dict[str, Any]] = []
    if "data:" not in text or ";base64," not in text:
        return text, saved

    def _replace(match: re.Match[str]) -> str:
        mime = match.group(2).lower().strip()
        raw_b64 = re.sub(r"\s+", "", match.group(3))
        if len(raw_b64) < 16:
            return match.group(0)
        try:
            blob = base64.b64decode(raw_b64, validate=False)
        except Exception:
            return match.group(0)
        if not blob:
            return match.group(0)
        out_dir.mkdir(parents=True, exist_ok=True)
        idx = len(saved) + 1
        ext = _MIME_EXT.get(mime) or ("." + mime.split("/", 1)[1].split("+", 1)[0].lower())
        safe_ext = ext if re.fullmatch(r"\.[a-z0-9]{1,8}", ext) else ".bin"
        dest = out_dir / f"{prefix}_{idx}{safe_ext}"
        dest.write_bytes(blob)
        saved.append({"path": str(dest), "mime_type": mime, "bytes": len(blob)})
        return f"[saved {mime}: {dest} ({len(blob)} bytes)]"

    cleaned = _DATA_URI_RE.sub(_replace, text)
    return cleaned, saved


def run_gemini_web_generate(
    *,
    prompt: str,
    model: str = "gemini-3.1-flash-image",
    base_url: str = DEFAULT_GWB_BASE_URL,
    bridge_dir: Optional[str] = None,
    output_dir: Optional[Path] = None,
    state_dir: Optional[Path] = None,
    thinking: Optional[str] = None,
    timeout_seconds: Optional[float] = None,
) -> dict[str, Any]:
    """Call a Gemini Web specialty generation model (image/video/music/gif/deep-research) directly.

    Saves any returned base64 media payloads (and long deep-research markdown reports) to disk so
    callers receive compact file paths instead of multi-megabyte inline strings.
    """
    clean_prompt = str(prompt or "").strip()
    if not clean_prompt:
        raise ValueError("prompt must be non-empty.")
    chosen_model = str(model or "gemini-3.1-flash-image").strip()
    if chosen_model not in GEMINI_WEB_SPECIALTY_MODELS:
        raise ValueError(
            f"Unsupported Gemini Web specialty model {chosen_model!r}. "
            f"Allowed: {', '.join(GEMINI_WEB_SPECIALTY_MODELS)}."
        )
    norm_url = normalize_gwb_base_url(base_url)
    ensured = ensure_gemini_web_backend(base_url=norm_url, bridge_dir=bridge_dir, state_dir=state_dir)
    if not ensured.get("reachable"):
        raise RuntimeError(str(ensured.get("error") or f"Gemini-Web2API backend unreachable at {norm_url}."))

    eff: Optional[str] = None
    if thinking is not None and str(thinking).strip():
        eff_cand = str(thinking).strip().lower()
        if eff_cand not in GEMINI_WEB_EFFORTS:
            raise ValueError(f"thinking must be one of {GEMINI_WEB_EFFORTS}, got {thinking!r}.")
        eff = eff_cand
    elif chosen_model in GEMINI_WEB_REASONING_SPECIALTY_MODELS:
        eff = "high"

    is_long = ("deep-research" in chosen_model) or (chosen_model == "gemini-video")
    if timeout_seconds is None:
        timeout = 600.0 if is_long else 180.0
    else:
        timeout = max(10.0, min(float(timeout_seconds), 1800.0))

    payload: dict[str, Any] = {
        "model": chosen_model,
        "stream": False,
        "messages": [{"role": "user", "content": clean_prompt}],
    }
    if eff and chosen_model in GEMINI_WEB_REASONING_SPECIALTY_MODELS:
        payload["reasoning_effort"] = eff

    ts = time.strftime("%Y%m%d_%H%M%S")
    safe_tag = re.sub(r"[^a-zA-Z0-9_-]+", "_", chosen_model).strip("_")
    if output_dir is not None:
        target_dir = Path(output_dir).expanduser().resolve()
    else:
        base_state = Path(state_dir) if state_dir else (PACKAGE_ROOT / "state")
        target_dir = (base_state / "generated" / f"{ts}_{safe_tag}").resolve()

    req = urllib.request.Request(
        f"{norm_url}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    t0 = time.monotonic()
    try:
        with opener.open(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        body = ""
        try:
            body = exc.read().decode("utf-8", errors="replace")[:500]
        except Exception:
            pass
        raise RuntimeError(f"Gemini Web generation HTTP {exc.code}: {body or exc.reason}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise RuntimeError(
            f"Gemini-Web2API backend error at {norm_url} ({exc}). Ensure the local backend is running."
        ) from exc

    elapsed_s = round(time.monotonic() - t0, 2)
    data = json.loads(raw)
    choice = (data.get("choices") or [{}])[0]
    msg = choice.get("message") if isinstance(choice, dict) else {}
    raw_content = str((msg or {}).get("content") or "")
    cleaned_text, saved_files = extract_and_save_data_uris(raw_content, target_dir, prefix=f"{safe_tag}_{ts}")

    report_file: Optional[str] = None
    if ("deep-research" in chosen_model or len(cleaned_text) > 4000) and cleaned_text.strip():
        target_dir.mkdir(parents=True, exist_ok=True)
        rp = target_dir / f"{safe_tag}_{ts}.md"
        rp.write_text(cleaned_text, encoding="utf-8", newline="\n")
        report_file = str(rp)
        saved_files.append({"path": report_file, "mime_type": "text/markdown", "bytes": len(cleaned_text.encode("utf-8"))})

    preview = cleaned_text.strip()
    if len(preview) > 4000:
        preview = preview[:4000] + f"\n...[truncated; full output saved to {report_file}]"

    return {
        "model": chosen_model,
        "provider_model": data.get("provider_model"),
        "thinking": eff if (eff and chosen_model in GEMINI_WEB_REASONING_SPECIALTY_MODELS) else None,
        "elapsed_seconds": elapsed_s,
        "usage": data.get("usage"),
        "files": saved_files,
        "report_file": report_file,
        "text": preview,
    }


_GWB_AUTH_RE = re.compile(
    r"no\s+available\s+account|account\s+not\s+ready|session\s+expired|sign[\s-]?in\s+required|"
    r"relogin|need\s+re-?login|\b401\b|unauthori[sz]ed|cookie\s+expired",
    re.IGNORECASE,
)
_GWB_QUOTA_RE = re.compile(
    r"rate[\s_-]?limit|\b429\b|too\s+many\s+requests|cooldown|quota[\s_]exceeded|usage\s+limit",
    re.IGNORECASE,
)
_GWB_UNREACHABLE_RE = re.compile(
    r"econnrefused|connection\s+refused|fetch\s+failed|backend\s+unreachable|not\s+found\s+at\s+http",
    re.IGNORECASE,
)


def classify_gemini_web_failure(text: str) -> Optional[tuple[JobStatus, str]]:
    """Classify Gemini Web / bridge error channels without touching ChatGPT/agy quota state."""
    from .quota import redact_emails

    scrubbed = redact_emails(text or "")
    one = " ".join(scrubbed.split())[-400:]
    if _GWB_UNREACHABLE_RE.search(scrubbed):
        return (JobStatus.FAILED, f"Gemini-Web2API backend unreachable or missing model: {one}")
    if _GWB_AUTH_RE.search(scrubbed):
        return (JobStatus.AUTH_REQUIRED,
                f"Gemini Web session expired or no signed-in account available ({one}). "
                "Re-import the account cookie at http://127.0.0.1:8007/accounts/import, then continue the job.")
    if _GWB_QUOTA_RE.search(scrubbed):
        return (JobStatus.QUOTA_EXCEEDED, f"Gemini Web rate limit / quota hit: {one}")
    return None
