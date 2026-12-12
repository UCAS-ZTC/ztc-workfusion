"""Continue documents, defensive `agy usage` quota probing, email redaction, and anti-stampede gate.

Used by `job_manager.py` (supervisor `continue`) and `runner.py` (continued execution and automatic
`QUOTA_EXCEEDED` recovery without coordinator tokens).
"""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any, Iterable, Optional

from .fsutil import FileLock, atomic_write_json, read_json
from .process_utils import kill_process_tree

_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

# Match plain emails and URL-encoded (`%40`) emails so PII never leaks into status, logs, or digests.
_EMAIL_RE = re.compile(
    r"[A-Za-z0-9._%+\-]+(?:@|%40)[A-Za-z0-9.\-]+\.[A-Za-z]{2,}",
    re.IGNORECASE,
)
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

_RESET_IN_RE = re.compile(
    r"(?:resets?\s+in|retry\s+(?:in|after))\s+"
    r"(?:(?P<days>\d+)\s*d(?:ays?)?\s*)?"
    r"(?:(?P<hours>\d+)\s*h(?:ours?|rs?)?\s*)?"
    r"(?:(?P<mins>\d+)\s*m(?:in(?:utes?|s)?)?\s*)?"
    r"(?:(?P<secs>\d+)\s*s(?:ec(?:onds?|s)?)?)?",
    re.IGNORECASE,
)
_RESET_AT_ISO_RE = re.compile(
    r"(?:resets?\s+(?:at|on)\s+)?(20\d{2}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?Z)",
    re.IGNORECASE,
)
_PCT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*%")
_ISO_UTC_RE = re.compile(r"20\d{2}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?Z")

_AUTH_USAGE_PATTERNS = (
    "authentication required",
    "not authenticated",
    "login required",
    "unauthenticated",
    "please sign in",
    "sign in again",
    "reauthenticate",
    "invalid_grant",
)

MAX_QUOTA_RESUMES_PER_ATTEMPT: int = 24
MAX_QUOTA_CONTRADICTIONS: int = 3
QUOTA_CONTRADICTION_WINDOW_S: float = 600.0
QUOTA_PROGRESS_RESET_S: float = 900.0
MAX_QUOTA_BACKOFF_S: float = 3600.0


def redact_emails(text: Any) -> str:
    """Replace plain and `%40`-encoded email addresses with `<redacted>` BEFORE any truncation."""
    if text is None:
        return ""
    s = str(text)
    if not s:
        return ""
    return _EMAIL_RE.sub("<redacted>", s)


def _clean_text(text: Any, max_chars: int = 600) -> str:
    """Scrub emails, ANSI escapes, and control characters BEFORE truncating."""
    s = redact_emails(text)
    s = _ANSI_RE.sub(" ", s)
    s = _CTRL_RE.sub(" ", s)
    s = " ".join(s.split())
    if len(s) > max_chars:
        return s[: max(1, max_chars - 1)] + "…"
    return s


def model_usage_group(model: Optional[str], engine: Optional[str] = None) -> Optional[str]:
    """Map an active model id to its quota group: `'codex'` for the codex engine (ChatGPT account limits),
    else the `agy usage` group (`'gemini'`, `'3p'`, or None)."""
    if engine == "codex":
        return "codex"
    m = str(model or "").strip().lower()
    if not m:
        return None
    if "gemini" in m or "neon" in m or "carbon" in m or "hydrogen" in m:
        return "gemini"
    if "claude" in m or "gpt" in m or "opus" in m or "sonnet" in m:
        return "3p"
    return None


def _parse_iso_utc(raw: str) -> Optional[float]:
    from datetime import datetime, timezone

    s = raw.strip()
    if not s:
        return None
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    ts = dt.timestamp()
    return ts if math.isfinite(ts) else None


def parse_quota_reset_epoch(err_text: str, *, now_epoch: Optional[float] = None) -> Optional[float]:
    """Parse reset time from a 429 / RESOURCE_EXHAUSTED error (e.g. 'Resets in 4h16m' or ISO UTC).

    Returns epoch seconds in the future (bounded to <= 30 days), or None if unparseable.
    """
    if not isinstance(err_text, str) or not err_text.strip():
        return None
    now = time.time() if now_epoch is None else float(now_epoch)
    cleaned = _ANSI_RE.sub(" ", err_text)
    for m in _RESET_IN_RE.finditer(cleaned):
        d = int(m.group("days") or 0)
        h = int(m.group("hours") or 0)
        mn = int(m.group("mins") or 0)
        sc = int(m.group("secs") or 0)
        total = d * 86400 + h * 3600 + mn * 60 + sc
        if 0 < total <= 30 * 86400:
            return round(now + float(total), 2)
    m_iso = _RESET_AT_ISO_RE.search(cleaned)
    if m_iso:
        ts = _parse_iso_utc(m_iso.group(1))
        if ts is not None and now < ts <= now + 30 * 86400:
            return round(ts, 2)
    return None


# Non-numeric "remaining" values that mean the window has no limit (agy 1.5.x prints `disabled` for the
# Gemini 5-hour window on accounts that only have a weekly limit).
_NO_LIMIT_VALUES = frozenset({"disabled", "unlimited", "none", "n/a", "na", "no limit", "off", "-", "--", "inf",
                              "infinity", "not applicable"})
_NO_LIMIT_WORD_RE = re.compile(r"\b(?:disabled|unlimited|no\s+limit|n/a)\b", re.IGNORECASE)


def _is_no_limit_value(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    v = " ".join(value.strip().lower().split())
    return v in _NO_LIMIT_VALUES


def _usage_verdict(
    *,
    group: str,
    five_pct: Optional[float],
    week_pct: Optional[float],
    five_reset: Optional[str],
    week_reset: Optional[str],
    five_disabled: bool,
    week_disabled: bool,
    error_text: str,
) -> dict[str, Any]:
    """Fail-closed verdict: each window must be a parsed percentage or explicitly limitless (`disabled`), and at
    least one window must carry a number. `available` needs every limited window > 0."""
    five_ok = five_pct is not None or five_disabled
    week_ok = week_pct is not None or week_disabled
    ok = five_ok and week_ok and (five_pct is not None or week_pct is not None)
    avail = bool(
        ok
        and (five_pct is None or five_pct > 0.0)
        and (week_pct is None or week_pct > 0.0)
    )
    out: dict[str, Any] = {
        "ok": ok,
        "available": avail,
        "group": group,
        "five_hour_pct": five_pct,
        "weekly_pct": week_pct,
        "five_hour_reset": five_reset,
        "weekly_reset": week_reset,
        "error": None if ok else error_text,
    }
    if five_disabled and five_pct is None:
        out["five_hour_disabled"] = True
    if week_disabled and week_pct is None:
        out["weekly_disabled"] = True
    return out


def _group_matches(group_label: str, want_group: str) -> bool:
    gl = group_label.strip().lower()
    if want_group == "gemini":
        return "gemini" in gl
    if want_group == "3p":
        return ("claude" in gl) or ("gpt" in gl) or ("3p" in gl)
    return False


def _is_other_group(group_label: str, want_group: str) -> bool:
    gl = group_label.strip().lower()
    if want_group == "gemini":
        return ("claude" in gl or "gpt" in gl) and "gemini" not in gl
    if want_group == "3p":
        return "gemini" in gl and "claude" not in gl and "gpt" not in gl
    return False


def _parse_usage_json(raw: str, *, group: str) -> Optional[dict[str, Any]]:
    try:
        data = json.loads(raw)
    except ValueError:
        return None
    if not isinstance(data, dict):
        return None
    # Support both `agy usage --json` wrapper and direct `data` dict.
    cmd_data = data.get("command", {}).get("data") if isinstance(data.get("command"), dict) else data
    if not isinstance(cmd_data, dict):
        # Fallback: parse embedded `response` text if present
        resp = data.get("response")
        if isinstance(resp, str) and resp.strip():
            return parse_agy_usage(resp, group=group)
        return None
    groups = cmd_data.get("groups")
    if not isinstance(groups, list):
        resp = data.get("response")
        if isinstance(resp, str) and resp.strip():
            return parse_agy_usage(resp, group=group)
        return None

    five_pct: Optional[float] = None
    week_pct: Optional[float] = None
    five_reset: Optional[str] = None
    week_reset: Optional[str] = None
    five_disabled = False
    week_disabled = False
    for g in groups:
        if not isinstance(g, dict):
            continue
        gname = str(g.get("name") or "")
        if not _group_matches(gname, group):
            continue
        buckets = g.get("buckets")
        if not isinstance(buckets, list):
            continue
        for b in buckets:
            if not isinstance(b, dict):
                continue
            win = str(b.get("window") or "").strip().lower()
            bname = str(b.get("name") or "").strip().lower()
            frac = b.get("remaining_fraction")
            pct_val: Optional[float] = None
            if isinstance(frac, (int, float)) and not isinstance(frac, bool) and math.isfinite(float(frac)):
                pct_val = round(max(0.0, min(100.0, float(frac) * 100.0)), 2)
            rst = b.get("reset_time")
            rst_s = rst.strip() if isinstance(rst, str) and _ISO_UTC_RE.fullmatch(rst.strip()) else None
            no_limit = pct_val is None and (
                b.get("disabled") is True or _is_no_limit_value(b.get("status")) or _is_no_limit_value(frac)
            )
            if win in ("5h", "five_hour", "five-hour") or "five hour" in bname or "5-hour" in bname:
                if pct_val is not None:
                    five_pct = pct_val
                elif no_limit:
                    five_disabled = True
                if rst_s:
                    five_reset = rst_s
            elif win == "weekly" or "weekly" in bname:
                if pct_val is not None:
                    week_pct = pct_val
                elif no_limit:
                    week_disabled = True
                if rst_s:
                    week_reset = rst_s
    return _usage_verdict(
        group=group, five_pct=five_pct, week_pct=week_pct, five_reset=five_reset, week_reset=week_reset,
        five_disabled=five_disabled, week_disabled=week_disabled,
        error_text=f"missing {group} 5h/weekly quota percentages in usage JSON",
    )


def parse_agy_usage(stdout: str, *, group: str = "gemini") -> dict[str, Any]:
    """Defensively parse `agy usage` output for `group` (`'gemini'` or `'3p'`).

    Supports tab-separated lines (real `agy 1.5.x` format), whitespace/sectioned text, and JSON.
    Fail-closed: `available` is True ONLY when BOTH 5-hour and weekly percentages are parsed and > 0.
    Never returns raw output or emails.
    """
    text = _ANSI_RE.sub("", str(stdout or ""))
    stripped = text.strip()
    if not stripped:
        return {
            "ok": False, "available": False, "group": group,
            "five_hour_pct": None, "weekly_pct": None,
            "five_hour_reset": None, "weekly_reset": None,
            "error": "empty agy usage output",
        }
    if stripped.startswith("{"):
        parsed_json = _parse_usage_json(stripped, group=group)
        if parsed_json is not None:
            return parsed_json

    lower_all = stripped.lower()
    if any(p in lower_all for p in _AUTH_USAGE_PATTERNS):
        return {
            "ok": False, "available": False, "group": group,
            "five_hour_pct": None, "weekly_pct": None,
            "five_hour_reset": None, "weekly_reset": None,
            "error": "probe unavailable: auth_required",
        }

    five_pct: Optional[float] = None
    week_pct: Optional[float] = None
    five_reset: Optional[str] = None
    week_reset: Optional[str] = None
    five_disabled = False
    week_disabled = False
    in_section = False

    for raw_ln in stripped.splitlines():
        ln = raw_ln.strip()
        if not ln:
            continue
        if "\t" in ln:
            parts = [p.strip() for p in ln.split("\t")]
            grp_col = parts[0]
            if not _group_matches(grp_col, group):
                continue
            rest = " ".join(parts[1:])
            label = parts[1].lower() if len(parts) > 1 else ""
            pct_src = parts[2] if len(parts) > 2 else rest
            rst_src = parts[3] if len(parts) > 3 else rest
            m_pct = _PCT_RE.search(pct_src) or _PCT_RE.search(rest)
            m_rst = _ISO_UTC_RE.search(rst_src)
            is_five = "five hour" in label or "5-hour" in label or "5 hour" in label or "5h" in label
            is_week = (not is_five) and "weekly" in label
            if m_pct:
                val = float(m_pct.group(1))
                if is_five:
                    five_pct = val
                    if m_rst:
                        five_reset = m_rst.group(0)
                elif is_week:
                    week_pct = val
                    if m_rst:
                        week_reset = m_rst.group(0)
            elif _is_no_limit_value(pct_src):
                if is_five:
                    five_disabled = True
                elif is_week:
                    week_disabled = True
            continue

        # Whitespace-separated or sectioned fallback
        if _group_matches(ln, group):
            in_section = True
            line_in_group = True
        elif _is_other_group(ln, group):
            in_section = False
            line_in_group = False
        else:
            line_in_group = in_section

        if not line_in_group:
            continue
        ll = ln.lower()
        m_pct = _PCT_RE.search(ln)
        if not m_pct:
            if _NO_LIMIT_WORD_RE.search(ll):
                if "five hour" in ll or "5-hour" in ll or "5 hour" in ll or "5h" in ll:
                    five_disabled = True
                elif "weekly" in ll:
                    week_disabled = True
            continue
        val = float(m_pct.group(1))
        m_rst = _ISO_UTC_RE.search(ln)
        if "five hour" in ll or "5-hour" in ll or "5 hour" in ll or "5h" in ll:
            five_pct = val
            if m_rst:
                five_reset = m_rst.group(0)
        elif "weekly" in ll:
            week_pct = val
            if m_rst:
                week_reset = m_rst.group(0)

    return _usage_verdict(
        group=group, five_pct=five_pct, week_pct=week_pct, five_reset=five_reset, week_reset=week_reset,
        five_disabled=five_disabled, week_disabled=week_disabled,
        error_text=f"could not parse {group} 5h and weekly limits from agy usage",
    )


def probe_agy_usage(
    agy_argv: list[str],
    *,
    group: str = "gemini",
    timeout: float = 30.0,
    env: Optional[dict[str, str]] = None,
) -> dict[str, Any]:
    """Run `<agy> usage` read-only with bounded wait and parse quota percentages.

    Never raises and never exposes raw stdout/stderr emails.
    """
    from .agy_runner import build_clean_worker_env

    cmd = list(agy_argv) + ["usage"]
    run_env = build_clean_worker_env(env)
    now_ep = round(time.time(), 2)
    try:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=run_env,
            creationflags=_NO_WINDOW if os.name == "nt" else 0,
        )
    except OSError as exc:
        return {
            "ok": False, "available": False, "group": group, "probed_at": now_ep,
            "five_hour_pct": None, "weekly_pct": None,
            "five_hour_reset": None, "weekly_reset": None,
            "error": _clean_text(f"could not run agy usage: {exc}", 200),
        }
    try:
        out_b, err_b = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        kill_process_tree(proc.pid)
        try:
            proc.communicate(timeout=5)
        except Exception:  # noqa: BLE001
            pass
        return {
            "ok": False, "available": False, "group": group, "probed_at": now_ep,
            "five_hour_pct": None, "weekly_pct": None,
            "five_hour_reset": None, "weekly_reset": None,
            "error": f"agy usage timed out after {timeout:.0f}s",
        }
    out_s = out_b.decode("utf-8", "replace")
    err_s = err_b.decode("utf-8", "replace")
    if proc.returncode != 0:
        combined_low = (out_s + " " + err_s).lower()
        if any(p in combined_low for p in _AUTH_USAGE_PATTERNS):
            err_msg = "probe unavailable: auth_required"
        else:
            err_msg = _clean_text(err_s or out_s or f"agy usage exit={proc.returncode}", 200)
        return {
            "ok": False, "available": False, "group": group, "probed_at": now_ep,
            "five_hour_pct": None, "weekly_pct": None,
            "five_hour_reset": None, "weekly_reset": None,
            "error": err_msg,
        }
    parsed = parse_agy_usage(out_s, group=group)
    parsed["probed_at"] = round(time.time(), 2)
    if parsed.get("error"):
        parsed["error"] = _clean_text(parsed["error"], 200)
    return parsed


def cached_probe_agy_usage(
    agy_argv: list[str],
    *,
    state_dir: Path,
    locks_dir: Path,
    group: str = "gemini",
    max_age_seconds: float = 60.0,
    force: bool = False,
    timeout: float = 30.0,
    probe_fn: Any = None,
) -> dict[str, Any]:
    """Share one `agy usage` probe result across parked runners via `<state_dir>/quota_probe.json`."""
    probe_file = Path(state_dir) / "quota_probe.json"
    probe_lock = Path(locks_dir) / "quota_probe.lock"
    runner_fn = probe_fn or probe_agy_usage
    now = time.time()
    cache_ttl = max(0.0, float(max_age_seconds))

    def _fresh_cached() -> Optional[dict[str, Any]]:
        if force or cache_ttl <= 0.0:
            return None
        cached = read_json(probe_file, default=None)
        if not isinstance(cached, dict):
            return None
        by_grp = cached.get("groups") if isinstance(cached.get("groups"), dict) else {}
        entry = by_grp.get(group)
        if not isinstance(entry, dict):
            return None
        ts = entry.get("probed_at")
        if not isinstance(ts, (int, float)) or isinstance(ts, bool) or not math.isfinite(float(ts)):
            return None
        age = time.time() - float(ts)
        if 0.0 <= age < cache_ttl:
            return dict(entry)
        return None

    hit = _fresh_cached()
    if hit is not None:
        return hit

    lock = FileLock(probe_lock)
    acquired = lock.acquire(timeout=min(35.0, float(timeout) + 5.0))
    if not acquired:
        # Lock timed out under contention: do NOT stampede `agy usage`; return stale cached entry if any.
        cached = read_json(probe_file, default=None)
        if isinstance(cached, dict):
            by_grp = cached.get("groups") if isinstance(cached.get("groups"), dict) else {}
            stale_entry = by_grp.get(group)
            if isinstance(stale_entry, dict):
                return dict(stale_entry)
        return {
            "ok": False, "available": False, "group": group, "probed_at": round(time.time(), 2),
            "five_hour_pct": None, "weekly_pct": None,
            "five_hour_reset": None, "weekly_reset": None,
            "error": "quota probe lock busy",
        }
    try:
        hit2 = _fresh_cached()
        if hit2 is not None:
            return hit2
        res = runner_fn(agy_argv, group=group, timeout=timeout)
        if isinstance(res, dict):
            res = dict(res)
            res.setdefault("probed_at", round(now, 2))
            if res.get("error"):
                res["error"] = _clean_text(res["error"], 200)
            cur = read_json(probe_file, default=None)
            groups_map = dict(cur.get("groups")) if isinstance(cur, dict) and isinstance(cur.get("groups"), dict) else {}
            groups_map[group] = res
            try:
                atomic_write_json(probe_file, {"version": 1, "groups": groups_map})
            except OSError:
                pass
            return res
        return {
            "ok": False, "available": False, "group": group, "probed_at": round(time.time(), 2),
            "five_hour_pct": None, "weekly_pct": None,
            "five_hour_reset": None, "weekly_reset": None,
            "error": "invalid probe response",
        }
    finally:
        lock.release()


# ---------------------------------------------------------------------------- anti-stampede gate (<= 1 resume / min)

def quota_gate_remaining(
    state_dir: Path,
    *,
    min_gap_seconds: float = 60.0,
    now_epoch: Optional[float] = None,
) -> float:
    """Read-only seconds remaining until the global quota-resume anti-stampede gate opens (0.0 = open)."""
    gap = max(0.0, float(min_gap_seconds))
    if gap <= 0.0:
        return 0.0
    gate_file = Path(state_dir) / "quota_resume_gate.json"
    data = read_json(gate_file, default=None)
    if not isinstance(data, dict):
        return 0.0
    raw_last = data.get("last_resume_at")
    if not isinstance(raw_last, (int, float)) or isinstance(raw_last, bool) or not math.isfinite(float(raw_last)):
        return 0.0
    now = time.time() if now_epoch is None else float(now_epoch)
    last_at = float(raw_last)
    if last_at > now + gap:
        return 0.0  # clock moved backwards -> treat gate as stale/open
    elapsed = now - last_at
    if elapsed < gap:
        return round(max(0.0, gap - elapsed), 2)
    return 0.0


def try_claim_quota_resume_gate(
    state_dir: Path,
    locks_dir: Path,
    job_id: str,
    *,
    min_gap_seconds: float = 60.0,
    now_epoch: Optional[float] = None,
) -> tuple[bool, float]:
    """Atomically claim the global quota-resume gate under `quota_resume.lock`.

    Returns `(claimed, wait_seconds)`. At most 1 quota-waiting job may resume per `min_gap_seconds`.
    """
    gap = max(0.0, float(min_gap_seconds))
    if gap <= 0.0:
        return True, 0.0
    gate_file = Path(state_dir) / "quota_resume_gate.json"
    gate_lock = Path(locks_dir) / "quota_resume.lock"
    with FileLock(gate_lock):
        now = time.time() if now_epoch is None else float(now_epoch)
        data = read_json(gate_file, default=None)
        if isinstance(data, dict):
            raw_last = data.get("last_resume_at")
            if isinstance(raw_last, (int, float)) and not isinstance(raw_last, bool) and math.isfinite(float(raw_last)):
                last_at = float(raw_last)
                if last_at <= now + gap and (now - last_at) < gap:
                    return False, round(max(0.0, gap - (now - last_at)), 2)
        atomic_write_json(gate_file, {"last_resume_at": round(now, 3), "job_id": str(job_id)})
        return True, 0.0


def format_quota_summary(quota: Optional[dict[str, Any]], *, reset_at: Optional[float] = None) -> str:
    """Compact one-line human description of a quota-wait state (no emails)."""
    bits: list[str] = []
    if isinstance(quota, dict):
        fp = quota.get("five_hour_pct")
        wp = quota.get("weekly_pct")
        if isinstance(fp, (int, float)) and not isinstance(fp, bool):
            bits.append(f"5h={fp:g}%")
        elif quota.get("five_hour_disabled") is True:
            bits.append("5h=no limit")
        if isinstance(wp, (int, float)) and not isinstance(wp, bool):
            bits.append(f"weekly={wp:g}%")
    if isinstance(reset_at, (int, float)) and not isinstance(reset_at, bool) and math.isfinite(float(reset_at)):
        rem = float(reset_at) - time.time()
        if rem > 0:
            mins = int(round(rem / 60.0))
            if mins >= 60:
                bits.append(f"resets ~{mins // 60}h{mins % 60:02d}m")
            else:
                bits.append(f"resets ~{max(1, mins)}m")
    is_codex = isinstance(quota, dict) and quota.get("group") == "codex"
    if is_codex:
        bits.insert(0, "codex/ChatGPT usage limit")
    if bits:
        return f"quota ({', '.join(bits)})"
    return "quota (waiting for Gemini quota)"


# ---------------------------------------------------------------------------- continue & quota-resume documents

def build_continue_document(
    *,
    job_id: str,
    attempt: int,
    prev_attempt: int,
    prev_status: str,
    prev_outcome: Optional[str],
    prev_error: Optional[str],
    coordinator_message: str,
    prompt_file: Path,
    note: Optional[str] = None,
) -> str:
    """Short UTF-8 continue document saved to `<job_dir>/continue_<attempt>.md`.

    Intentionally omits the full task brief and full rule preamble (they are already in this conversation).
    """
    err_clean = _clean_text(prev_error or "", 600)
    note_clean = _clean_text(note or "", 300)
    out_part = f" | outcome=`{prev_outcome}`" if prev_outcome else ""
    lines = [
        f"# Continue job `{job_id}` (attempt {attempt})",
        "",
        f"- Previous attempt (#{prev_attempt}): status=`{prev_status}`{out_part}",
    ]
    if err_clean:
        lines.append(f"- Previous error/summary: {err_clean}")
    if note_clean:
        lines.append(f"- Coordinator note: {note_clean}")
    lines.extend([
        "",
        "## Coordinator instructions",
        "",
        coordinator_message.strip(),
        "",
        "## Report reminder",
        f"- The original task brief, hard rules, write scope, and GEMINI.md are already in this conversation "
        f"(do not re-read `{prompt_file.as_posix()}` unless you need to check a specific detail).",
        "- Check current file and process state before redoing work (any local process from the previous attempt exited).",
        "- Return a final JSON report matching the enforced schema (`outcome`, `summary` <= 300 chars, `changes`, "
        "`checks`, `numbers` with `source_file` + locator, `server_jobs`, `artifacts`, `fuse_review`, "
        "`open_issues`, `needs_decision`).",
        "",
    ])
    return "\n".join(lines)


def build_continue_pointer_prompt(continue_file: Path, *, attempt: int) -> str:
    """Short fixed CLI `-p` prompt pointing to `<job_dir>/continue_<attempt>.md` (never puts user text in argv)."""
    return (
        f"Continue this job (attempt {int(attempt)}). Read the coordinator's instructions in the local UTF-8 file "
        f"`{continue_file.as_posix()}` and carry them out. Return a final JSON report matching the enforced schema."
    )


def build_quota_resume_document(
    *,
    job_id: str,
    quota_resume_num: int,
    waited_seconds: float,
    wake_reason: str,
    quota_info: Optional[dict[str, Any]],
    prompt_file: Path,
    recent_trace: Iterable[str] = (),
    wake_note: Optional[str] = None,
    wake_message: Optional[str] = None,
) -> str:
    """Short UTF-8 document saved to `<job_dir>/quota_resume_<n>.md` when resuming after quota recovery."""
    waited_m = round(max(0.0, float(waited_seconds)) / 60.0, 1)
    q_desc = format_quota_summary(quota_info)
    lines = [
        f"# Quota recovery continuation (job `{job_id}`, quota resume #{quota_resume_num})",
        "",
        f"- The previous turn was cut by a quota limit; continue where you stopped.",
        f"- Waited: {waited_m} min | Wake reason: `{wake_reason}` | Observed: {q_desc}",
    ]
    if wake_note and str(wake_note).strip():
        lines.append(f"- Supervisor note: {_clean_text(wake_note, 300)}")
    if wake_message and str(wake_message).strip():
        lines.append(f"- Supervisor message: {_clean_text(wake_message, 1000)}")
    trace_list = [_clean_text(t, 180) for t in list(recent_trace)[-8:] if str(t).strip()]
    if trace_list:
        lines.extend(["", "## Last observed tool calls before quota cutoff", ""])
        for item in trace_list:
            lines.append(f"- {item}")
    lines.extend([
        "",
        "## Reminders",
        "- Inspect current workspace/process state before redoing work (any local process from the previous turn exited).",
        f"- Original task brief, hard rules, write scope, and GEMINI.md remain in effect "
        f"(brief at `{prompt_file.as_posix()}` only if you need to re-check a detail).",
        "- Return a final JSON report matching the enforced schema (`outcome`, `summary` <= 300 chars, `changes`, "
        "`checks`, `numbers` with `source_file` + locator, `server_jobs`, `artifacts`, `fuse_review`, "
        "`open_issues`, `needs_decision`).",
        "",
    ])
    return "\n".join(lines)


def build_quota_resume_pointer_prompt(resume_file: Path) -> str:
    """Short fixed CLI `-p` prompt pointing to `<job_dir>/quota_resume_<n>.md`."""
    return (
        "The previous turn was cut by a quota limit and is now resuming. Read the continuation note in the local "
        f"UTF-8 file `{resume_file.as_posix()}` and continue where you stopped. Return a final JSON report "
        "matching the enforced schema."
    )


def build_conv_lost_recovery_document(
    *,
    job_id: str,
    prompt_file: Path,
    extra_file: Optional[Path],
    writes: Iterable[str],
    commands: Iterable[str],
    reason: str,
) -> str:
    """Fallback document when `--conversation <id>` is lost (e.g. after an account switch)."""
    lines = [
        f"# Fresh-conversation recovery (job `{job_id}`)",
        "",
        f"- The previous conversation is unavailable ({_clean_text(reason, 220)}). "
        "You are continuing in a fresh conversation; inspect the workspace first before redoing completed work.",
        f"- Read the original task brief and hard rules in `{prompt_file.as_posix()}`.",
    ]
    if extra_file is not None and extra_file != prompt_file:
        lines.append(f"- Also read the latest continuation instructions in `{extra_file.as_posix()}`.")
    w_list = list(dict.fromkeys(str(w) for w in writes if str(w).strip()))[-25:]
    c_list = [_clean_text(c, 160) for c in list(commands)[-15:] if str(c).strip()]
    if w_list:
        lines.extend(["", "## Files previously written in this job", ""])
        for w in w_list:
            lines.append(f"- `{w}`")
    if c_list:
        lines.extend(["", "## Recent commands previously run in this job", ""])
        for c in c_list:
            lines.append(f"- `{c}`")
    lines.extend([
        "",
        "Inspect existing files/state first, finish the remaining work, and return a final JSON report "
        "matching the enforced schema.",
        "",
    ])
    return "\n".join(lines)


# ---------------------------------------------------------------------------- codex (ChatGPT account) usage limits

# Codex has no scriptable usage command: a codex quota-wait wakes at the reset time parsed from the error text
# ("... try again at 8:41 PM." / "... try again at Dec 16th, 2026 1:13 PM." / "try again in 2 hours"), else after
# a capped backoff (30 min, 1 h, 2 h, 4 h, 4 h, ...). The latest reset and backoff level are shared by all codex
# jobs through `<state_dir>/codex_quota.json` because the limit belongs to the ChatGPT account, not to a job.
CODEX_BACKOFF_BASE_S: float = 1800.0
CODEX_BACKOFF_MAX_S: float = 4 * 3600.0
_TRY_AGAIN_IN_RE = re.compile(
    r"try\s+again\s+in\s+"
    r"(?:(?P<days>\d+)\s*d(?:ays?)?[\s,]*)?"
    r"(?:(?P<hours>\d+)\s*h(?:ours?|rs?)?[\s,]*)?"
    r"(?:(?P<mins>\d+)\s*m(?:in(?:utes?|s)?)?[\s,]*)?"
    r"(?:(?P<secs>\d+(?:\.\d+)?)\s*s(?:ec(?:onds?|s)?)?)?",
    re.IGNORECASE,
)
_TRY_AGAIN_AT_RE = re.compile(
    r"try\s+again\s+at\s+"
    r"(?:(?P<mon>[A-Za-z]{3,9})\.?\s+(?P<day>\d{1,2})(?:st|nd|rd|th)?,?\s+(?P<year>20\d{2}),?\s+)?"
    r"(?P<hour>\d{1,2}):(?P<minute>\d{2})\s*(?P<ampm>[AaPp]\.?[Mm]\.?)?",
)
_MONTHS = {m: i for i, m in enumerate(
    ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"), start=1)}


def parse_codex_reset_epoch(err_text: str, *, now_epoch: Optional[float] = None) -> Optional[float]:
    """Reset epoch from a codex usage-limit message (local wall-clock times), else the generic parser."""
    from datetime import datetime, timedelta

    if not isinstance(err_text, str) or not err_text.strip():
        return None
    now = time.time() if now_epoch is None else float(now_epoch)
    cleaned = _ANSI_RE.sub(" ", err_text)
    m_in = _TRY_AGAIN_IN_RE.search(cleaned)
    if m_in and any(m_in.group(k) for k in ("days", "hours", "mins", "secs")):
        total = (int(m_in.group("days") or 0) * 86400 + int(m_in.group("hours") or 0) * 3600
                 + int(m_in.group("mins") or 0) * 60 + float(m_in.group("secs") or 0))
        if 0 < total <= 30 * 86400:
            return round(now + total, 2)
    m_at = _TRY_AGAIN_AT_RE.search(cleaned)
    if m_at:
        hour = int(m_at.group("hour"))
        minute = int(m_at.group("minute"))
        ampm = (m_at.group("ampm") or "").replace(".", "").lower()
        if ampm == "pm" and hour < 12:
            hour += 12
        elif ampm == "am" and hour == 12:
            hour = 0
        if 0 <= hour <= 23 and 0 <= minute <= 59:
            base = datetime.fromtimestamp(now)  # codex prints the local time of the machine
            try:
                if m_at.group("year"):
                    mon = _MONTHS.get(m_at.group("mon")[:3].lower())
                    if mon is None:
                        raise ValueError("month")
                    cand = datetime(int(m_at.group("year")), mon, int(m_at.group("day")), hour, minute)
                    ts = cand.timestamp()
                else:
                    cand = base.replace(hour=hour, minute=minute, second=0, microsecond=0)
                    ts = cand.timestamp()
                    if ts < now - 3600.0:
                        ts = (cand + timedelta(days=1)).timestamp()  # an earlier clock time means tomorrow
                    elif ts < now:
                        ts = now + 60.0  # "8:41 PM" printed seconds ago: retry shortly
                if now - 3600.0 <= ts <= now + 30 * 86400:
                    return round(max(ts, now + 1.0), 2)
            except (ValueError, OverflowError, OSError):
                pass
    return parse_quota_reset_epoch(cleaned, now_epoch=now)


def codex_backoff_seconds(level: int) -> float:
    """Capped exponential backoff for codex quota waits without a parsed reset time (level >= 1)."""
    lv = max(1, int(level))
    return float(min(CODEX_BACKOFF_MAX_S, CODEX_BACKOFF_BASE_S * (2 ** min(lv - 1, 10))))


def read_codex_quota_state(state_dir: Path) -> dict[str, Any]:
    data = read_json(Path(state_dir) / "codex_quota.json", default=None)
    return dict(data) if isinstance(data, dict) else {}


def record_codex_quota_event(
    state_dir: Path,
    locks_dir: Path,
    *,
    kind: str,
    reset_at: Optional[float] = None,
    now_epoch: Optional[float] = None,
) -> dict[str, Any]:
    """Update the shared codex quota record. `kind`: `limit` (a turn hit the usage limit) or `ok` (a codex
    turn completed). Returns the new record: {reset_at, backoff_level, last_limit_at, last_ok_at}."""
    now = time.time() if now_epoch is None else float(now_epoch)
    path = Path(state_dir) / "codex_quota.json"
    try:
        with FileLock(Path(locks_dir) / "codex_quota.lock"):
            cur = read_json(path, default=None)
            rec = dict(cur) if isinstance(cur, dict) else {}
            if kind == "ok":
                rec["last_ok_at"] = round(now, 2)
                rec["backoff_level"] = 0
                rec["reset_at"] = None
            else:
                lvl = int(rec.get("backoff_level") or 0)
                last_ok = rec.get("last_ok_at")
                last_lim = rec.get("last_limit_at")
                # A new limit hit after a success starts a fresh backoff ladder.
                if isinstance(last_ok, (int, float)) and isinstance(last_lim, (int, float)) and last_ok > last_lim:
                    lvl = 0
                rec["backoff_level"] = lvl + 1
                rec["last_limit_at"] = round(now, 2)
                old_reset = rec.get("reset_at")
                if isinstance(reset_at, (int, float)) and math.isfinite(float(reset_at)) and reset_at > now:
                    rec["reset_at"] = round(float(reset_at), 2)
                elif not (isinstance(old_reset, (int, float)) and old_reset > now):
                    rec["reset_at"] = None
            atomic_write_json(path, rec)
            return rec
    except (OSError, TimeoutError):
        return read_codex_quota_state(state_dir)
