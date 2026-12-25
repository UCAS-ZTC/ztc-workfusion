"""Compact zero-token digest of unseen finished jobs and currently active jobs.

Tracks already-digested finished job IDs per Claude conversation in `<state_dir>/digest_seen.json`
(keyed by `claude_session.session_id`, or `"_all"` for `scope="all"`). When output is truncated to
`max_bytes`, only the finished jobs actually included in the returned text are marked seen so a
follow-up digest picks up the remaining ones.
"""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any, Optional

from .engines import status_models
from .fsutil import FileLock, atomic_write_json, read_json
from .park import count_park_progress, format_utc_iso, summarize_wait_for
from .verify import _tokens, extract_flag_details

ALL_SCOPE_KEY = "_all"
CODEX_BUCKET_PREFIX = "codex:"
DEFAULT_DIGEST_MAX_BYTES = 4000
MIN_DIGEST_MAX_BYTES = 256
MAX_DIGEST_MAX_BYTES = 40000
_MAX_SEEN_PER_KEY = 2000

_NUM_CHECKED_RE = re.compile(r"^(\d+)/(\d+)\s+values found")


def _one_line(text: Any, limit: int) -> str:
    s = " ".join(str(text or "").split())
    if limit <= 0:
        return ""
    if len(s) <= limit:
        return s
    return s[: max(1, limit - 1)] + "…"


def _utf8_len(text: str) -> int:
    return len(text.encode("utf-8"))


def _clip_utf8(text: str, max_bytes: int) -> str:
    raw = text.encode("utf-8")
    if len(raw) <= max_bytes:
        return text
    if max_bytes <= 4:
        return raw[:max_bytes].decode("utf-8", errors="ignore")
    return raw[: max_bytes - 3].decode("utf-8", errors="ignore") + "…"


def short_job_id(job_id: str) -> str:
    parts = str(job_id or "").split("_")
    if len(parts) >= 4 and parts[-1]:
        return parts[-1]
    return str(job_id or "")[-8:]


_WATERMARKS_KEY = "_watermarks"
_SEEN_ATTEMPTS_KEY = "_seen_attempts"
_RESERVED_DIGEST_KEYS = frozenset({_WATERMARKS_KEY, _SEEN_ATTEMPTS_KEY})


def _normalize_origin_host(host: Optional[str]) -> Optional[str]:
    if not isinstance(host, str):
        return None
    cleaned = host.strip().lower()
    if not cleaned:
        return None
    if cleaned == "gpt":
        return "codex"
    return cleaned


def digest_bucket_key(session_id: Optional[str], *, host: Optional[str] = None) -> str:
    """Resolve a host + session id into its `digest_seen.json` bucket key.

    - Claude sessions use raw `session_id` (100% compatible with v1.6.3).
    - Codex sessions use `"codex:<session_id>"` (without double-prefixing already-prefixed keys).
    - Missing/blank session id or `"_all"` resolves to `ALL_SCOPE_KEY`.
    """
    if not isinstance(session_id, str):
        return ALL_SCOPE_KEY
    sid = session_id.strip()
    if not sid or sid == ALL_SCOPE_KEY or sid in _RESERVED_DIGEST_KEYS:
        return ALL_SCOPE_KEY
    norm_host = _normalize_origin_host(host)
    if norm_host == "codex":
        return sid if sid.startswith(CODEX_BUCKET_PREFIX) else f"{CODEX_BUCKET_PREFIX}{sid}"
    if norm_host is None or norm_host == "claude":
        return sid
    prefix = f"{norm_host}:"
    return sid if sid.startswith(prefix) else f"{prefix}{sid}"


def digest_scope_label(bucket_key: str) -> str:
    """Render the compact scope label shown in `DIGEST (<scope_label>)`."""
    bk = str(bucket_key or "").strip()
    if not bk or bk == ALL_SCOPE_KEY:
        return "all"
    if bk.startswith(CODEX_BUCKET_PREFIX):
        tail = bk[len(CODEX_BUCKET_PREFIX):]
        return f"codex:{tail[:20]}"
    return f"session:{bk[:12]}"


def digest_fallback_note(host_client: Optional[str] = None) -> str:
    """Return the header fallback note when `scope='this_session'` has no detectable session id."""
    norm = _normalize_origin_host(host_client)
    if norm is None or norm == "claude":
        return "no Claude session detected"
    return "no host session detected"


def _extract_origin_from_record(rec: Any) -> Optional[dict[str, Optional[str]]]:
    if not isinstance(rec, dict):
        return None
    cs = rec.get("claude_session")
    if isinstance(cs, dict):
        sid = cs.get("session_id")
        if isinstance(sid, str) and sid.strip():
            raw_title = cs.get("title")
            title = raw_title.strip() if isinstance(raw_title, str) and raw_title.strip() else None
            return {"host": "claude", "session_id": sid.strip(), "title": title}
    origin = rec.get("origin_session")
    if isinstance(origin, dict):
        sid = origin.get("session_id")
        if isinstance(sid, str) and sid.strip():
            h = (
                _normalize_origin_host(origin.get("host"))
                or _normalize_origin_host(rec.get("host_client"))
                or "claude"
            )
            raw_title = origin.get("title")
            title = raw_title.strip() if isinstance(raw_title, str) and raw_title.strip() else None
            return {"host": h, "session_id": sid.strip(), "title": title}
    return None


def extract_job_origin(
    status: Optional[dict[str, Any]],
    index_entry: Optional[dict[str, Any]] = None,
) -> Optional[dict[str, Optional[str]]]:
    """Extract `{"host", "session_id", "title"}` from `status` or `index_entry`.

    Prefers `claude_session` when present (preserving v1.6.3 Claude behavior), and falls back to
    `origin_session` when `claude_session` is absent (e.g. Codex-hosted jobs).
    """
    return _extract_origin_from_record(status) or _extract_origin_from_record(index_entry)


def job_origin_bucket_key(
    status: Optional[dict[str, Any]],
    index_entry: Optional[dict[str, Any]] = None,
) -> Optional[str]:
    """Return the canonical digest bucket key for a job (`<sid>` for Claude, `codex:<sid>` for Codex), or None."""
    origin = extract_job_origin(status, index_entry)
    if origin is None:
        return None
    sid = origin.get("session_id")
    if not sid:
        return None
    bk = digest_bucket_key(sid, host=origin.get("host"))
    return None if bk == ALL_SCOPE_KEY else bk


def job_matches_session(
    status: Optional[dict[str, Any]],
    target_session_id: Optional[str],
    *,
    index_entry: Optional[dict[str, Any]] = None,
    host: Optional[str] = None,
) -> bool:
    """Return True iff the job's `claude_session` (or fallback `origin_session`) matches the target bucket."""
    if not isinstance(target_session_id, str) or not target_session_id.strip():
        return False
    target_bucket = digest_bucket_key(target_session_id, host=host)
    if target_bucket == ALL_SCOPE_KEY:
        return False
    job_bucket = job_origin_bucket_key(status, index_entry)
    return job_bucket is not None and job_bucket == target_bucket


def _safe_float(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if f == f else None


def read_digest_seen(path: Path) -> dict[str, list[str]]:
    """Read `<state_dir>/digest_seen.json` mapping bucket key -> list of seen job IDs (attempt 1)."""
    data = read_json(path, default=None)
    if not isinstance(data, dict):
        return {}
    out: dict[str, list[str]] = {}
    for k, v in data.items():
        if isinstance(k, str) and k not in (_WATERMARKS_KEY, _SEEN_ATTEMPTS_KEY) and isinstance(v, list):
            out[k] = [str(x) for x in v if isinstance(x, str) and x.strip()]
    return out


def read_digest_watermarks(path: Path) -> dict[str, str]:
    """Read per-bucket oldest-trimmed job-id watermarks from `<state_dir>/digest_seen.json`."""
    data = read_json(path, default=None)
    if not isinstance(data, dict):
        return {}
    raw = data.get(_WATERMARKS_KEY)
    if not isinstance(raw, dict):
        return {}
    return {str(k): str(v) for k, v in raw.items() if isinstance(k, str) and isinstance(v, str) and v.strip()}


def read_digest_seen_attempts(path: Path) -> dict[str, dict[str, int]]:
    """Read per-bucket `{job_id: max_attempt_seen}` map for continued jobs (`attempt >= 2`)."""
    data = read_json(path, default=None)
    if not isinstance(data, dict):
        return {}
    raw = data.get(_SEEN_ATTEMPTS_KEY)
    if not isinstance(raw, dict):
        return {}
    out: dict[str, dict[str, int]] = {}
    for bk, mapping in raw.items():
        if not isinstance(bk, str) or not isinstance(mapping, dict):
            continue
        clean_m: dict[str, int] = {}
        for jid, att in mapping.items():
            if isinstance(jid, str) and jid.strip() and isinstance(att, int) and not isinstance(att, bool) and att >= 2:
                clean_m[jid.strip()] = att
        if clean_m:
            out[bk] = clean_m
    return out


def is_job_seen(
    job_id: str,
    seen_ids: set[str],
    watermark: Optional[str],
    *,
    attempt: int = 1,
    seen_attempts: Optional[dict[str, int]] = None,
) -> bool:
    att = int(attempt) if isinstance(attempt, int) and not isinstance(attempt, bool) and attempt >= 1 else 1
    if att >= 2:
        if isinstance(seen_attempts, dict):
            return int(seen_attempts.get(job_id) or 0) >= att
        return False
    if job_id in seen_ids:
        return True
    if watermark and job_id <= watermark:
        return True
    return False


def mark_digest_seen(
    path: Path,
    lock_path: Path,
    bucket_key: str,
    job_ids: list[str],
    *,
    max_per_key: int = _MAX_SEEN_PER_KEY,
    attempt_by_job: Optional[dict[str, int]] = None,
) -> None:
    """Atomically record `job_ids` as digested under `bucket_key`, advancing a watermark if trimmed.

    For continued jobs (`attempt >= 2`), stores `{job_id: max_attempt_seen}` under `_seen_attempts`
    so re-finishing attempt N >= 2 is never suppressed by an earlier attempt or job-id watermark.
    """
    clean = [str(j).strip() for j in job_ids if isinstance(j, str) and j.strip()]
    if not clean:
        return
    bk = str(bucket_key or "").strip()
    if not bk or bk in _RESERVED_DIGEST_KEYS:
        raise ValueError(f"Invalid digest bucket key: {bucket_key!r}")
    cap = max(1, int(max_per_key))
    att_map = attempt_by_job or {}
    with FileLock(lock_path):
        seen_map = read_digest_seen(path)
        watermarks = read_digest_watermarks(path)
        seen_attempts = read_digest_seen_attempts(path)
        wm = watermarks.get(bk)
        merged = {j for j in seen_map.get(bk, []) if not wm or j > wm}
        bucket_atts = dict(seen_attempts.get(bk, {}))
        for j in clean:
            att = int(att_map.get(j) or 1)
            if att >= 2:
                if att > int(bucket_atts.get(j) or 0):
                    bucket_atts[j] = att
            elif not wm or j > wm:
                merged.add(j)
        ordered = sorted(merged)
        if len(ordered) > cap:
            trimmed = ordered[:-cap]
            ordered = ordered[-cap:]
            new_wm = trimmed[-1]
            watermarks[bk] = max(wm, new_wm) if wm else new_wm
        if len(bucket_atts) > cap:
            keep_keys = sorted(bucket_atts)[-cap:]
            bucket_atts = {k: bucket_atts[k] for k in keep_keys}
        payload: dict[str, Any] = dict(seen_map)
        payload[bk] = ordered
        if watermarks:
            payload[_WATERMARKS_KEY] = watermarks
        if bucket_atts:
            seen_attempts[bk] = bucket_atts
        if seen_attempts:
            payload[_SEEN_ATTEMPTS_KEY] = seen_attempts
        atomic_write_json(path, payload)


def _legacy_bad_names(details: list[dict[str, str]], code: str) -> tuple[set[str], bool]:
    """Parse names from legacy `number_not_found` / `number_source_untouched` flag text.

    Returns `(names, was_truncated_with_ellipsis)`.
    """
    names: set[str] = set()
    truncated = False
    for d in details:
        if d.get("code") != code:
            continue
        txt = d.get("text") or ""
        if len(txt) >= 215:
            truncated = True
        if ":" not in txt:
            continue
        tail = txt.split(":", 1)[1].strip()
        if tail.endswith("…"):
            truncated = True
            tail = tail[:-1].strip()
        for part in tail.split(","):
            item = part.strip()
            if not item:
                continue
            if " (computed_by" in item:
                names.add(item.split(" (computed_by", 1)[0].strip())
            elif "=" in item:
                names.add(item.split("=", 1)[0].strip())
            else:
                names.add(item)
    return names, truncated


def _number_statuses(
    numbers: list[dict[str, Any]], ver: Optional[dict[str, Any]]
) -> list[tuple[str, str, str]]:
    """Return `[(name, value, status_label)]` prioritizing unverified numbers first."""
    if not numbers:
        return []
    if not isinstance(ver, dict):
        return [
            (str(n.get("name") or "?")[:32], str(n.get("value") if n.get("value") is not None else "")[:28], "unchecked")
            for n in numbers
        ]
    checked = ver.get("checked") if isinstance(ver.get("checked"), dict) else {}
    details = extract_flag_details(ver)
    has_unverified_flag = any(d["code"] == "number_not_found" for d in details)

    unverified: set[str] = set()
    unverified_complete = True
    raw_unv = checked.get("numbers_unverified")
    if isinstance(raw_unv, list):
        unverified.update(str(x) for x in raw_unv if isinstance(x, str))
        if len(raw_unv) >= 20:
            unverified_complete = False
    elif has_unverified_flag:
        leg_names, leg_trunc = _legacy_bad_names(details, "number_not_found")
        unverified.update(leg_names)
        if leg_trunc:
            unverified_complete = False

    src_untouched: set[str] = set()
    raw_src = checked.get("sources_untouched")
    if isinstance(raw_src, list):
        src_untouched.update(str(x) for x in raw_src if isinstance(x, str))
    else:
        leg_src, _ = _legacy_bad_names(details, "number_source_untouched")
        src_untouched.update(leg_src)

    typed: set[str] = set()
    raw_typed = checked.get("typed_values")
    if isinstance(raw_typed, list):
        typed.update(str(x) for x in raw_typed if isinstance(x, str))

    all_ok_checked = ver.get("ok") is True or not has_unverified_flag
    num_summary = checked.get("numbers")
    if isinstance(num_summary, str):
        m = _NUM_CHECKED_RE.match(num_summary.strip())
        if m and m.group(1) == m.group(2):
            all_ok_checked = True

    raw_nos = ver.get("numbers_on_source")
    has_nos = isinstance(raw_nos, list)
    nos_by_idx: dict[int, dict[str, Any]] = {}
    nos_by_name: dict[str, list[dict[str, Any]]] = {}
    if has_nos:
        for entry in raw_nos:
            if not isinstance(entry, dict):
                continue
            e_idx = entry.get("index")
            if isinstance(e_idx, int) and not isinstance(e_idx, bool):
                nos_by_idx[e_idx] = entry
            e_name = " ".join(str(entry.get("name") or "").split())[:40]
            if e_name:
                nos_by_name.setdefault(e_name, []).append(entry)

    rows: list[tuple[int, str, str, str]] = []
    for idx, n in enumerate(numbers):
        raw_name = str(n.get("name") or "?")[:40]
        norm_name = " ".join(str(n.get("name") or "?").split())[:40]
        disp_name = raw_name[:30]
        raw_val = str(n.get("value") if n.get("value") is not None else "").strip()
        disp_val = _one_line(raw_val, 24)
        if has_nos:
            nos = nos_by_idx.get(idx)
            if nos is None and nos_by_name.get(norm_name):
                nos = nos_by_name[norm_name].pop(0)
            st = str(nos.get("status") or "not_checked") if isinstance(nos, dict) else "not_checked"
            if st == "mismatch":
                prio, label = 0, "✗"
            elif st == "scale_mismatch":
                prio, label = (0, "~scale UNVERIFIED") if raw_name in unverified else (1, "~scale")
            elif st == "unreadable":
                prio, label = (0, "? UNVERIFIED") if raw_name in unverified else (2, "?")
            elif st == "verified_on_source":
                prio, label = (1, "✓/unseen") if raw_name in unverified else (4, "✓")
            else:
                if raw_name in unverified:
                    prio, label = 0, "– UNVERIFIED"
                elif raw_name in src_untouched:
                    prio, label = (1 if not all_ok_checked and not unverified_complete else 2), "– src-untouched"
                elif raw_name in typed:
                    prio, label = 3, "– typed"
                elif all_ok_checked or unverified_complete or (not _tokens(raw_val) and not n.get("computed_by")):
                    prio, label = 4, "–"
                else:
                    prio, label = 1, "– check-audit"
        elif raw_name in unverified:
            prio, label = 0, "UNVERIFIED"
        elif not _tokens(raw_val) and not n.get("computed_by"):
            prio, label = (2, "src-untouched") if raw_name in src_untouched else (4, "n/a")
        elif raw_name in src_untouched:
            prio, label = (1 if not all_ok_checked and not unverified_complete else 2), "src-untouched"
        elif raw_name in typed:
            prio, label = 3, "ok/typed"
        elif all_ok_checked or unverified_complete:
            prio, label = 4, "ok"
        else:
            prio, label = 1, "check-audit"
        rows.append((prio, disp_name, disp_val, label))
    rows.sort(key=lambda r: r[0])
    return [(name, val, label) for _, name, val, label in rows]


def _flag_counts_and_blocking(ver: Optional[dict[str, Any]]) -> tuple[int, int, list[str]]:
    if not isinstance(ver, dict):
        return 0, 0, []
    details = extract_flag_details(ver)
    blocking_texts = [d["text"] for d in details if d["severity"] == "blocking" and d["text"]]
    raw_b = ver.get("flags_blocking")
    raw_i = ver.get("flags_info")
    b_cnt = int(raw_b) if isinstance(raw_b, int) and not isinstance(raw_b, bool) else len(blocking_texts)
    i_cnt = (
        int(raw_i)
        if isinstance(raw_i, int) and not isinstance(raw_i, bool)
        else sum(1 for d in details if d["severity"] != "blocking")
    )
    return b_cnt, i_cnt, blocking_texts


def _fmt_stall_minutes(val: Any) -> Optional[str]:
    f = _safe_float(val)
    if f is None or f <= 0:
        return None
    return f"{f:g}"


def _fmt_priority_part(val: Any, *, show_normal: bool = True) -> str:
    if not isinstance(val, str) or not val.strip():
        return ""
    p = val.strip().lower()
    if p == "high":
        return " | priority=high"
    if p == "normal" and show_normal:
        return " | priority=normal"
    return ""


def _clean_version(val: Any) -> Optional[str]:
    if not isinstance(val, str):
        return None
    cleaned = " ".join(val.split())
    return cleaned[:24] if cleaned else None


def _fmt_version_part(server_version: Any, tool_version: Any, *, show: bool = True) -> str:
    if not show:
        return ""
    sv = _clean_version(server_version)
    tv = _clean_version(tool_version)
    if sv and tv:
        return f" | srv={sv}/tool={tv}"
    if sv:
        return f" | srv={sv}"
    if tv:
        return f" | tool={tv}"
    return ""


def format_finished_block(
    item: dict[str, Any],
    *,
    title_cap: int = 60,
    summary_cap: int = 200,
    max_nums: int = 4,
    max_blocking: int = 3,
    flag_text_cap: int = 130,
    show_normal_priority: bool = True,
    show_versions: bool = True,
) -> str:
    """Format one finished job as a compact multi-line block."""
    jid = str(item["job_id"])
    sid = short_job_id(jid)
    title = _one_line(item.get("title") or "", title_cap)
    status = str(item.get("status") or "?")
    outcome = item.get("outcome")
    st_label = f"{status} ({outcome})" if outcome else status
    raw_att = item.get("attempt")
    if isinstance(raw_att, int) and not isinstance(raw_att, bool) and raw_att > 1:
        st_label += f" [attempt {raw_att}]"
    if item.get("resolved"):
        st_label += " [resolved]"
    mins = item.get("minutes")
    min_s = f"{mins:.1f}m" if isinstance(mins, (int, float)) else "?m"
    prio_part = _fmt_priority_part(item.get("priority"), show_normal=show_normal_priority)
    sm_s = _fmt_stall_minutes(item.get("stall_minutes"))
    sm_part = f" | stall_minutes={sm_s}" if sm_s is not None else ""
    ver_part = _fmt_version_part(
        item.get("server_version"), item.get("tool_version"), show=show_versions,
    )
    lines = [f'[{sid}] "{title}" | {st_label} | {min_s}{prio_part}{sm_part}{ver_part}']

    summary = item.get("summary")
    error = item.get("error")
    if summary_cap > 0:
        if summary:
            lines.append(f"  summary: {_one_line(summary, summary_cap)}")
        elif error:
            lines.append(f"  error: {_one_line(error, summary_cap)}")

    ver = item.get("verification")
    numbers = item.get("numbers") or []
    if numbers and max_nums > 0:
        st_rows = _number_statuses(numbers, ver)
        shown = [f"{nm}={vl} [{lb}]" for nm, vl, lb in st_rows[:max_nums]]
        extra = f" (+{len(st_rows) - max_nums} more)" if len(st_rows) > max_nums else ""
        lines.append(f"  numbers: {', '.join(shown)}{extra}")

    if isinstance(ver, dict):
        b_cnt, i_cnt, b_texts = _flag_counts_and_blocking(ver)
        fline = f"  flags: {b_cnt} blocking, {i_cnt} info"
        if b_texts and max_blocking > 0 and flag_text_cap > 0:
            shown_b = [_one_line(t, flag_text_cap) for t in b_texts[:max_blocking]]
            more_b = f" (+{len(b_texts) - max_blocking} more)" if len(b_texts) > max_blocking else ""
            fline += f" | BLOCKING: {'; '.join(shown_b)}{more_b}"
        lines.append(fline)

    full_path = item.get("full_result_file")
    if full_path:
        lines.append(f"  full: {full_path}")
    return "\n".join(lines)


def _activity_summary(st: dict[str, Any]) -> str:
    active_tool = st.get("active_tool")
    waiting_for = st.get("waiting_for")
    alert = st.get("stall_alert")
    remote_hint = ""
    if isinstance(alert, dict) and alert.get("state") in ("open", "acked"):
        diag = alert.get("diagnostics")
        if isinstance(diag, dict):
            rem = diag.get("remote")
            if isinstance(rem, dict) and rem.get("host"):
                rhost = str(rem["host"])
                rcmd = _one_line(rem.get("remote_command") or "", 55)
                remote_hint = f"remote {rhost}: {rcmd}" if rcmd else f"remote {rhost}"
    if isinstance(active_tool, str) and active_tool.strip():
        at = active_tool.strip()
        if remote_hint and remote_hint.split(":", 1)[0].split()[-1].lower() not in at.lower():
            return f"act={at} ({remote_hint})"
        return f"act={at}"
    if remote_hint:
        return f"waiting on {remote_hint}"
    if isinstance(waiting_for, str) and waiting_for.strip():
        return f"wait={waiting_for.strip()}"
    trace = st.get("recent_trace")
    if isinstance(trace, list) and trace:
        return f"last={trace[-1]}"
    return "act=starting"


def format_active_line(
    item: dict[str, Any],
    *,
    title_cap: int = 44,
    act_cap: int = 80,
    show_normal_priority: bool = True,
    show_versions: bool = True,
) -> str:
    jid = str(item["job_id"])
    title = _one_line(item.get("title") or "", title_cap)
    status = str(item.get("status") or "?")
    mins = item.get("minutes")
    min_s = f"{mins:.1f}m" if isinstance(mins, (int, float)) else "?m"
    tools = int(item.get("tool_calls") or 0)
    act = _one_line(item.get("activity") or "act=starting", act_cap)
    stall_id = item.get("open_stall_id")
    stall_s = f"yes (#{stall_id})" if stall_id is not None else ("yes" if item.get("open_stall") else "no")
    prio_part = _fmt_priority_part(item.get("priority"), show_normal=show_normal_priority)
    sm_s = _fmt_stall_minutes(item.get("stall_minutes"))
    sm_part = f" | stall_minutes={sm_s}" if sm_s is not None else ""
    ver_part = _fmt_version_part(
        item.get("server_version"), item.get("tool_version"), show=show_versions,
    )
    raw_att = item.get("attempt")
    att_part = f" | attempt={raw_att}" if isinstance(raw_att, int) and not isinstance(raw_att, bool) and raw_att > 1 else ""
    return f'- {jid} "{title}" | {status} | {min_s}{att_part}{prio_part}{sm_part}{ver_part} | tools={tools} | {act} | stall={stall_s}'


def build_finished_item(
    job_id: str,
    st: dict[str, Any],
    full: Optional[dict[str, Any]],
    full_result_file: str,
    *,
    resolved: bool = False,
    now_epoch: Optional[float] = None,
    server_version: Optional[str] = None,
) -> dict[str, Any]:
    now = time.time() if now_epoch is None else float(now_epoch)
    start = _safe_float(st.get("started_at")) or _safe_float(st.get("created_at"))
    end = _safe_float(st.get("finished_at"))
    end_eff = end if end is not None else now
    minutes = round(max(0.0, end_eff - start) / 60.0, 1) if start is not None else None
    report = full.get("report") if isinstance(full, dict) and isinstance(full.get("report"), dict) else None
    ver = full.get("verification") if isinstance(full, dict) and isinstance(full.get("verification"), dict) else None
    brief = st.get("brief") if isinstance(st.get("brief"), dict) else {}
    summary: Optional[str] = None
    outcome: Optional[str] = None
    numbers: list[dict[str, Any]] = []
    if report is not None:
        raw_sum = report.get("summary") or report.get("conclusion")
        if isinstance(raw_sum, str) and raw_sum.strip():
            summary = raw_sum.strip()
        raw_out = report.get("outcome")
        if isinstance(raw_out, str) and raw_out.strip():
            outcome = raw_out.strip()
        raw_nums = report.get("numbers")
        if isinstance(raw_nums, list):
            numbers = [n for n in raw_nums if isinstance(n, dict)]
    else:
        if isinstance(brief.get("summary"), str) and brief["summary"].strip():
            summary = brief["summary"].strip()
        if isinstance(brief.get("outcome"), str) and brief["outcome"].strip():
            outcome = brief["outcome"].strip()
    error = None
    if isinstance(full, dict) and isinstance(full.get("error"), str) and full["error"].strip():
        error = full["error"].strip()
    elif isinstance(st.get("error"), str) and st["error"].strip():
        error = st["error"].strip()
    raw_prio = st.get("priority") or (full.get("priority") if isinstance(full, dict) else None)
    prio = "high" if isinstance(raw_prio, str) and raw_prio.strip().lower() == "high" else "normal"
    sv = (
        _clean_version(server_version)
        or (_clean_version(full.get("server_version")) if isinstance(full, dict) else None)
        or _clean_version(st.get("server_version"))
    )
    tv = (
        _clean_version(st.get("tool_version"))
        or (_clean_version(full.get("tool_version")) if isinstance(full, dict) else None)
    )
    raw_att = st.get("attempt")
    if not (isinstance(raw_att, int) and not isinstance(raw_att, bool) and raw_att >= 1):
        raw_att = full.get("attempt") if isinstance(full, dict) else 1
    att_num = int(raw_att) if isinstance(raw_att, int) and not isinstance(raw_att, bool) and raw_att >= 1 else 1
    return {
        "job_id": job_id,
        "title": st.get("title") or (full.get("title") if isinstance(full, dict) else "") or "",
        "status": st.get("status") or (full.get("status") if isinstance(full, dict) else "?"),
        "attempt": att_num,
        "engine": st.get("engine") or (full.get("engine") if isinstance(full, dict) else None) or "agy",
        "model": status_models(st)[0] or (full.get("model") if isinstance(full, dict) else None),
        "priority": prio,
        "outcome": outcome,
        "minutes": minutes,
        "stall_minutes": _safe_float(st.get("stall_minutes")) or (
            _safe_float(full.get("stall_minutes")) if isinstance(full, dict) else None
        ),
        "server_version": sv,
        "tool_version": tv,
        "finished_at": end if end is not None else 0.0,
        "summary": summary,
        "error": error,
        "numbers": numbers,
        "verification": ver,
        "resolved": resolved,
        "full_result_file": str(full_result_file),
    }


def build_active_item(
    job_id: str,
    st: dict[str, Any],
    *,
    now_epoch: Optional[float] = None,
    server_version: Optional[str] = None,
) -> dict[str, Any]:
    now = time.time() if now_epoch is None else float(now_epoch)
    start = _safe_float(st.get("started_at")) or _safe_float(st.get("created_at"))
    minutes = round(max(0.0, now - start) / 60.0, 1) if start is not None else None
    alert = st.get("stall_alert")
    is_open = isinstance(alert, dict) and alert.get("state") == "open"
    raw_aid = alert.get("id") if is_open else None
    aid = int(raw_aid) if isinstance(raw_aid, int) and not isinstance(raw_aid, bool) else None
    raw_tc = st.get("tool_calls")
    tc = int(raw_tc) if isinstance(raw_tc, (int, float)) and not isinstance(raw_tc, bool) else 0
    raw_prio = st.get("priority")
    prio = "high" if isinstance(raw_prio, str) and raw_prio.strip().lower() == "high" else "normal"
    raw_att = st.get("attempt")
    att_num = int(raw_att) if isinstance(raw_att, int) and not isinstance(raw_att, bool) and raw_att >= 1 else 1
    return {
        "job_id": job_id,
        "title": st.get("title") or "",
        "status": st.get("status") or "?",
        "attempt": att_num,
        "engine": st.get("engine") or "agy",
        "model": status_models(st)[0],
        "priority": prio,
        "minutes": minutes,
        "stall_minutes": _safe_float(st.get("stall_minutes")),
        "server_version": _clean_version(server_version) or _clean_version(st.get("server_version")),
        "tool_version": _clean_version(st.get("tool_version")),
        "tool_calls": tc,
        "activity": _activity_summary(st),
        "open_stall": is_open,
        "open_stall_id": aid,
    }


def _pack_finished(items: list[dict[str, Any]], budget: int) -> tuple[list[str], list[str]]:
    """Pack finished blocks newest-first into `budget` UTF-8 bytes. Returns `(blocks, shown_ids)`."""
    if not items or budget <= 0:
        return [], []
    blocks: list[str] = []
    shown_ids: list[str] = []
    used = 0
    for item in items:
        blk = format_finished_block(item)
        sep = 2 if blocks else 0
        sz = _utf8_len(blk) + sep
        if used + sz <= budget:
            blocks.append(blk)
            shown_ids.append(item["job_id"])
            used += sz
            continue
        # If no block has been added yet, shrink progressively so at least one fits when possible.
        if not blocks:
            for tcap, scap, mnums, mblk, fcap in (
                (45, 120, 2, 2, 90),
                (32, 60, 1, 1, 60),
                (24, 0, 0, 1, 45),
                (20, 0, 0, 0, 0),
            ):
                cand = format_finished_block(
                    item, title_cap=tcap, summary_cap=scap,
                    max_nums=mnums, max_blocking=mblk, flag_text_cap=fcap,
                    show_normal_priority=False, show_versions=False,
                )
                if _utf8_len(cand) <= budget:
                    blocks.append(cand)
                    shown_ids.append(item["job_id"])
                    used += _utf8_len(cand)
                    break
        break
    return blocks, shown_ids


def _fmt_duration_short(seconds: Optional[float]) -> str:
    if seconds is None or seconds < 0:
        return "?m"
    mins = seconds / 60.0
    if mins < 60.0:
        return f"{mins:.1f}m"
    hrs = int(mins // 60)
    rem_m = int(mins % 60)
    return f"{hrs}h{rem_m:02d}m"


def build_parked_item(
    job_id: str,
    st: dict[str, Any],
    *,
    now_epoch: Optional[float] = None,
    runner_is_alive: bool = True,
    server_version: Optional[str] = None,
) -> dict[str, Any]:
    now = time.time() if now_epoch is None else float(now_epoch)
    parked = st.get("parked") if isinstance(st.get("parked"), dict) else {}
    since = _safe_float(parked.get("since"))
    until = _safe_float(parked.get("until"))
    parked_s = max(0.0, now - since) if since is not None else None
    done, total = count_park_progress(parked)
    raw_pc = parked.get("park_count") if parked.get("park_count") is not None else st.get("park_count")
    park_count = int(raw_pc) if isinstance(raw_pc, int) and not isinstance(raw_pc, bool) else 1
    host_errors = parked.get("host_errors") if isinstance(parked.get("host_errors"), dict) else {}
    err_since_map = parked.get("host_error_since") if isinstance(parked.get("host_error_since"), dict) else {}
    oldest_err_s: Optional[float] = None
    if host_errors and err_since_map:
        starts = [float(v) for k, v in err_since_map.items() if k in host_errors and _safe_float(v) is not None]
        if starts:
            oldest_err_s = max(0.0, now - min(starts))
    raw_prio = st.get("priority")
    prio = "high" if isinstance(raw_prio, str) and raw_prio.strip().lower() == "high" else "normal"
    raw_att = st.get("attempt")
    att_num = int(raw_att) if isinstance(raw_att, int) and not isinstance(raw_att, bool) and raw_att >= 1 else 1
    return {
        "job_id": job_id,
        "title": st.get("title") or "",
        "status": "PARKED",
        "attempt": att_num,
        "kind": str(parked.get("kind") or "remote"),
        "reason": str(parked["reason"]) if parked.get("reason") else None,
        "priority": prio,
        "server_version": _clean_version(server_version) or _clean_version(st.get("server_version")),
        "tool_version": _clean_version(st.get("tool_version")),
        "since": since,
        "until": until,
        "parked_seconds": parked_s,
        "park_count": park_count,
        "done": done,
        "total": total,
        "waiting": summarize_wait_for(parked.get("wait_for"), parked.get("states"), max_items=4, max_chars=140),
        "wake_reason": str(parked["wake_reason"]) if parked.get("wake_reason") else None,
        "error_hosts": len(host_errors),
        "error_age_seconds": oldest_err_s,
        "runner_alive": bool(runner_is_alive),
    }


def format_parked_line(
    item: dict[str, Any],
    *,
    title_cap: int = 36,
    wait_cap: int = 72,
    show_normal_priority: bool = True,
    show_versions: bool = True,
) -> str:
    jid = str(item["job_id"])
    title = _one_line(item.get("title") or "", title_cap)
    since_iso = format_utc_iso(item.get("since"))
    dur_s = _fmt_duration_short(_safe_float(item.get("parked_seconds")))
    pc = int(item.get("park_count") or 1)
    done = int(item.get("done") or 0)
    total = int(item.get("total") or 0)
    wait_s = _one_line(item.get("waiting") or "(no conditions)", wait_cap)
    until_iso = format_utc_iso(item.get("until"))
    prio_part = _fmt_priority_part(item.get("priority"), show_normal=show_normal_priority)
    ver_part = _fmt_version_part(
        item.get("server_version"), item.get("tool_version"), show=show_versions,
    )
    raw_att = item.get("attempt")
    att_part = f" | attempt={raw_att}" if isinstance(raw_att, int) and not isinstance(raw_att, bool) and raw_att > 1 else ""
    if item.get("kind") == "quota" or item.get("reason") == "quota":
        line = (
            f'- {jid} "{title}" | parked(quota) since={since_iso} ({dur_s}){att_part}{prio_part}{ver_part} '
            f"| wait={wait_s} | until={until_iso}"
        )
    else:
        line = (
            f'- {jid} "{title}" | parked since={since_iso} ({dur_s}){att_part}{prio_part}{ver_part} '
            f"| #{pc} {done}/{total} | wait={wait_s} | until={until_iso}"
        )
    if item.get("wake_reason"):
        line += f" | waking={item['wake_reason']}"
    err_hosts = int(item.get("error_hosts") or 0)
    if err_hosts > 0:
        e_age = _safe_float(item.get("error_age_seconds"))
        age_part = f"({_fmt_duration_short(e_age)})" if e_age is not None else ""
        line += f" | poll_err={err_hosts}{age_part}"
    if item.get("runner_alive") is False:
        line += " | [needs recover]"
    return line


def _pack_parked(items: list[dict[str, Any]], budget: int) -> list[str]:
    """Pack parked one-line entries into `budget` UTF-8 bytes."""
    if not items or budget <= 0:
        return []
    lines: list[str] = []
    used = 0
    for item in items:
        ln = format_parked_line(item)
        sep = 1 if lines else 0
        sz = _utf8_len(ln) + sep
        if used + sz <= budget:
            lines.append(ln)
            used += sz
            continue
        if not lines:
            for tcap, wcap in ((24, 42), (16, 24), (10, 12)):
                cand = format_parked_line(
                    item, title_cap=tcap, wait_cap=wcap, show_normal_priority=False, show_versions=False,
                )
                if _utf8_len(cand) <= budget:
                    lines.append(cand)
                    break
        break
    return lines


def _pack_active(items: list[dict[str, Any]], budget: int) -> list[str]:
    """Pack active one-line entries into `budget` UTF-8 bytes."""
    if not items or budget <= 0:
        return []
    lines: list[str] = []
    used = 0
    for item in items:
        ln = format_active_line(item)
        sep = 1 if lines else 0
        sz = _utf8_len(ln) + sep
        if used + sz <= budget:
            lines.append(ln)
            used += sz
            continue
        if not lines:
            for tcap, acap in ((28, 45), (18, 24), (12, 12)):
                cand = format_active_line(
                    item, title_cap=tcap, act_cap=acap, show_normal_priority=False, show_versions=False,
                )
                if _utf8_len(cand) <= budget:
                    lines.append(cand)
                    break
        break
    return lines


def render_digest(
    *,
    scope_label: str,
    finished: list[dict[str, Any]],
    active: list[dict[str, Any]],
    include_running: bool,
    mark_seen: bool,
    max_bytes: int = DEFAULT_DIGEST_MAX_BYTES,
    note: Optional[str] = None,
    parked: Optional[list[dict[str, Any]]] = None,
    notes_inbox_count: int = 0,
) -> tuple[str, list[str]]:
    """Render a compact UTF-8 digest strictly within `max_bytes`.

    Returns `(text, shown_finished_ids)`. Splits budget fairly between finished, active, and parked
    sections when present, and appends an explicit cut count when items are omitted.
    """
    parked_list = list(parked) if (include_running and parked) else []
    active_list = list(active) if include_running else []
    total_active = len(active_list) + len(parked_list)

    budget = max(MIN_DIGEST_MAX_BYTES, min(int(max_bytes), MAX_DIGEST_MAX_BYTES))
    hdr_parts = [f"DIGEST ({scope_label}) | unseen_finished={len(finished)}"]
    if include_running:
        hdr_parts.append(f"active={total_active}")
        if parked_list:
            hdr_parts.append(f"parked={len(parked_list)}")
    notes_n = int(notes_inbox_count) if isinstance(notes_inbox_count, int) and not isinstance(notes_inbox_count, bool) else 0
    if notes_n > 0:
        hdr_parts.append(f"{notes_n} new notes in inbox")
    header = " | ".join(hdr_parts)
    if note:
        header += f" | {note}"

    if not finished and (not include_running or (not active_list and not parked_list)):
        msg = header + "\n(no unseen finished jobs" + (" and no active jobs" if include_running else "") + ")\n"
        return _clip_utf8(msg, budget), []

    fin_hdr = f"FINISHED ({len(finished)}):\n" if finished else ""
    act_hdr = f"ACTIVE ({len(active_list)}):\n" if active_list else ""
    park_hdr = f"PARKED ({len(parked_list)}):\n" if parked_list else ""

    # Try full rendering first (no footer reservation needed if everything fits).
    full_fin_blocks = [format_finished_block(it) for it in finished]
    full_act_lines = [format_active_line(it) for it in active_list]
    full_park_lines = [format_parked_line(it) for it in parked_list]
    full_parts = [header]
    if full_fin_blocks:
        full_parts.append(fin_hdr + "\n\n".join(full_fin_blocks))
    if full_act_lines:
        full_parts.append(act_hdr + "\n".join(full_act_lines))
    if full_park_lines:
        full_parts.append(park_hdr + "\n".join(full_park_lines))
    full_text = "\n\n".join(full_parts) + "\n"
    if _utf8_len(full_text) <= budget:
        return full_text, [it["job_id"] for it in finished]

    # Budget is tight: reserve room for header, section headers, separators, and worst-case cut footer.
    def _cut_footer(cut_f: int, cut_a: int, cut_p: int) -> str:
        bits: list[str] = []
        if cut_f > 0:
            extra = " (not marked seen)" if mark_seen else ""
            bits.append(f"{cut_f} finished{extra}")
        if cut_a > 0:
            bits.append(f"{cut_a} active")
        if cut_p > 0:
            bits.append(f"{cut_p} parked")
        if not bits:
            return ""
        return f"… cut: {', '.join(bits)} (max_bytes={budget})"

    worst_footer = _cut_footer(len(finished), len(active_list), len(parked_list))
    overhead = _utf8_len(header) + _utf8_len(worst_footer) + 6  # newlines + trailing newline
    if finished:
        overhead += _utf8_len(fin_hdr) + 2
    if active_list:
        overhead += _utf8_len(act_hdr) + 2
    if parked_list:
        overhead += _utf8_len(park_hdr) + 2
    body_budget = max(0, budget - overhead)

    fin_blocks: list[str] = []
    shown_fin_ids: list[str] = []
    act_lines: list[str] = []
    park_lines: list[str] = []

    def _pack_live(live_budget: int) -> tuple[list[str], list[str]]:
        if active_list and parked_list:
            full_p_sz = _utf8_len("\n".join(full_park_lines))
            full_a_sz = _utf8_len("\n".join(full_act_lines))
            p_share = min(full_p_sz, max(live_budget // 2, live_budget - full_a_sz))
            a_share = max(0, live_budget - p_share)
            al = _pack_active(active_list, a_share)
            a_used = _utf8_len("\n".join(al)) if al else 0
            pl = _pack_parked(parked_list, max(0, live_budget - a_used))
            p_used = _utf8_len("\n".join(pl)) if pl else 0
            if len(al) < len(active_list) and (live_budget - p_used) > a_share:
                al = _pack_active(active_list, max(0, live_budget - p_used))
            return al, pl
        if active_list:
            return _pack_active(active_list, live_budget), []
        if parked_list:
            return [], _pack_parked(parked_list, live_budget)
        return [], []

    has_live = bool(active_list or parked_list)
    if finished and has_live:
        full_live_sz = (
            (_utf8_len("\n".join(full_act_lines)) if full_act_lines else 0)
            + (_utf8_len("\n".join(full_park_lines)) if full_park_lines else 0)
        )
        live_share = min(full_live_sz, max(int(body_budget * 0.35), min(110, body_budget // 2)))
        fin_share = max(0, body_budget - live_share)
        fin_blocks, shown_fin_ids = _pack_finished(finished, fin_share)
        fin_used = _utf8_len("\n\n".join(fin_blocks)) if fin_blocks else 0
        act_lines, park_lines = _pack_live(max(0, body_budget - fin_used))
        if len(shown_fin_ids) < len(finished):
            live_used = (
                (_utf8_len("\n".join(act_lines)) if act_lines else 0)
                + (_utf8_len("\n".join(park_lines)) if park_lines else 0)
            )
            extra_fin_budget = max(0, body_budget - live_used)
            if extra_fin_budget > fin_share:
                fin_blocks, shown_fin_ids = _pack_finished(finished, extra_fin_budget)
    elif finished:
        fin_blocks, shown_fin_ids = _pack_finished(finished, body_budget)
    elif has_live:
        act_lines, park_lines = _pack_live(body_budget)

    parts = [header]
    if fin_blocks:
        parts.append(fin_hdr + "\n\n".join(fin_blocks))
    if act_lines:
        parts.append(act_hdr + "\n".join(act_lines))
    if park_lines:
        parts.append(park_hdr + "\n".join(park_lines))
    cut_f = len(finished) - len(shown_fin_ids)
    cut_a = len(active_list) - len(act_lines)
    cut_p = len(parked_list) - len(park_lines)
    footer = _cut_footer(cut_f, cut_a, cut_p)
    if footer:
        parts.append(footer)
    text = "\n\n".join(parts) + "\n"
    if _utf8_len(text) > budget:
        text = _clip_utf8(text, budget)
    return text, shown_fin_ids
