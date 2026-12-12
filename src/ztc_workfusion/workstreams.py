"""Zero-token per-workstream summary files (`<state_dir>/workstreams/<slug>.md` and `.json`).

After every turn ends (any terminal status), starts running, or parks/resumes, the runner calls
`update_workstream(...)` to rewrite both `.json` and `.md` atomically under a per-workstream OS
file lock (`<state_dir>/locks/workstream_<slug>.lock`). Rebuilding directly from the authoritative
job directories referenced by `<state_dir>/jobs/` makes updates idempotent and immune to lost
updates when multiple runners or recovery/cancel paths execute concurrently.

Jobs without a non-empty `session_key` are skipped.
"""

from __future__ import annotations

import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional

from .digest import _clip_utf8, _flag_counts_and_blocking, _one_line, _utf8_len
from .fsutil import FileLock, atomic_write_json, atomic_write_text, read_json
from .jobstore import (JobFiles, JobStore, job_effectively_parked, job_still_pending, read_resolution,
                       read_status, runner_alive, session_slug, utc_timestamp)
from .models import JobStatus, is_terminal_value
from .park import count_park_progress, summarize_wait_for

DEFAULT_WORKSTREAMS_SINCE_DAYS: float = 7.0
DEFAULT_WORKSTREAMS_MAX_BYTES: int = 4000
MIN_WORKSTREAMS_MAX_BYTES: int = 256
MAX_WORKSTREAMS_MAX_BYTES: int = 40000
MAX_SUMMARY_CHARS: int = 160
MAX_STORED_NUMBERS_PER_TURN: int = 12
MAX_DISPLAY_NUMBERS_PER_TURN: int = 6
MAX_ISSUES_STORED: int = 20
MAX_ISSUE_CHARS: int = 300


def workstreams_dir(state_dir: Path) -> Path:
    return Path(state_dir) / "workstreams"


def workstream_lock_path(locks_dir: Path, session_key: str) -> Path:
    return Path(locks_dir) / f"workstream_{session_slug(session_key)}.lock"


def workstream_files(state_dir: Path, session_key: str) -> tuple[Path, Path]:
    """Return `(md_path, json_path)` for `session_key` (safe hashed slug, never escapes dir)."""
    slug = session_slug(session_key)
    base = workstreams_dir(state_dir)
    return base / f"{slug}.md", base / f"{slug}.json"


def _safe_float(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _safe_int(val: Any) -> Optional[int]:
    if val is None or isinstance(val, bool):
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _fmt_iso(epoch: Optional[float], *, short: bool = False) -> str:
    if epoch is None or not math.isfinite(epoch) or epoch <= 0:
        return "-"
    try:
        dt = datetime.fromtimestamp(epoch, tz=timezone.utc)
    except (OSError, OverflowError, ValueError):
        return "-"
    return dt.strftime("%Y-%m-%dT%H:%MZ") if short else dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def _clean_str_list(raw: Any, *, max_items: int = MAX_ISSUES_STORED, max_chars: int = MAX_ISSUE_CHARS) -> list[str]:
    if not isinstance(raw, list):
        return []
    out: list[str] = []
    for item in raw:
        if len(out) >= max_items:
            break
        if isinstance(item, str):
            s = _one_line(item, max_chars)
            if s:
                out.append(s)
    return out


def _extract_key_numbers(
    numbers: Any, ver: Optional[dict[str, Any]], *, limit: int = MAX_STORED_NUMBERS_PER_TURN
) -> list[dict[str, str]]:
    """Return `[{"name", "value", "mark"}]` with Stage B2 source re-check marks (`✓`, `✗`, `?`, `–`, `~scale`)."""
    if not isinstance(numbers, list):
        return []
    dict_nums = [n for n in numbers if isinstance(n, dict)]
    if not dict_nums:
        return []
    raw_nos = ver.get("numbers_on_source") if isinstance(ver, dict) else None
    nos_by_idx: dict[int, dict[str, Any]] = {}
    nos_by_name: dict[str, list[dict[str, Any]]] = {}
    if isinstance(raw_nos, list):
        for entry in raw_nos:
            if not isinstance(entry, dict):
                continue
            e_idx = entry.get("index")
            if isinstance(e_idx, int) and not isinstance(e_idx, bool):
                nos_by_idx[e_idx] = entry
            e_name = " ".join(str(entry.get("name") or "").split())[:40]
            if e_name:
                nos_by_name.setdefault(e_name, []).append(entry)

    ranked: list[tuple[int, int, dict[str, str]]] = []
    for idx, n in enumerate(dict_nums):
        name = _one_line(n.get("name") or "?", 32) or "?"
        norm_name = " ".join(str(n.get("name") or "?").split())[:40]
        raw_val = "" if n.get("value") is None else str(n.get("value")).strip()
        value = _one_line(raw_val, 24)
        nos = nos_by_idx.get(idx)
        if nos is None and nos_by_name.get(norm_name):
            nos = nos_by_name[norm_name].pop(0)
        st = str(nos.get("status") or "not_checked") if isinstance(nos, dict) else "not_checked"
        if st == "mismatch":
            prio, mark = 0, "✗"
        elif st == "scale_mismatch":
            prio, mark = 1, "~scale"
        elif st == "unreadable":
            prio, mark = 2, "?"
        elif st == "verified_on_source":
            prio, mark = 4, "✓"
        else:
            prio, mark = 3, "–"
        ranked.append((prio, idx, {"name": name, "value": value, "mark": mark}))
    ranked.sort(key=lambda r: (r[0], r[1]))
    return [row for _, _, row in ranked[:limit]]


def _job_session_key(files: JobFiles, st: dict[str, Any], spec: Optional[dict[str, Any]]) -> Optional[str]:
    raw = st.get("session_key")
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    if isinstance(spec, dict):
        sraw = spec.get("session_key")
        if isinstance(sraw, str) and sraw.strip():
            return sraw.strip()
    return None


def _workspace_from_job(files: JobFiles, spec: Optional[dict[str, Any]]) -> Optional[str]:
    if isinstance(spec, dict):
        ws = spec.get("workspace_dir")
        if isinstance(ws, str) and ws.strip():
            return ws.strip()
    if files.dir.parent.name == "jobs" and files.dir.parent.parent.name == ".workfusion":
        return str(files.dir.parent.parent.parent)
    return None


def _parked_dict_readonly(files: JobFiles, st: dict[str, Any]) -> Optional[dict[str, Any]]:
    raw = st.get("parked")
    if isinstance(raw, dict):
        return raw
    ps = read_json(files.park_state, default=None)
    if isinstance(ps, dict) and ps.get("active") is True:
        return ps
    return None


def _build_turn_record(
    job_id: str,
    files: JobFiles,
    st: dict[str, Any],
    spec: Optional[dict[str, Any]],
    *,
    now_epoch: float,
) -> tuple[tuple[int, str], dict[str, Any], Optional[tuple[list[str], list[str]]], bool, Optional[str]]:
    """Build one turn dict plus sort key, `(open_issues, needs_decision)` snapshot (if ended/parked),
    `is_pending`, and optional `park_wait_desc`."""
    created_ns = _safe_int(spec.get("created_ns")) if isinstance(spec, dict) else None
    created_at = _safe_float(st.get("created_at")) or (
        _safe_float(spec.get("created_at")) if isinstance(spec, dict) else None
    )
    started_at = _safe_float(st.get("started_at"))
    reopened_at = _safe_float(st.get("reopened_at"))
    finished_at = _safe_float(st.get("finished_at"))
    start_ep = started_at or reopened_at or created_at
    sort_ns = created_ns if created_ns is not None else int((created_at or start_ep or 0.0) * 1e9)
    raw_att = st.get("attempt")
    attempt_num = int(raw_att) if isinstance(raw_att, int) and not isinstance(raw_att, bool) and raw_att >= 1 else 1
    raw_cont = st.get("continues")
    continues_num = int(raw_cont) if isinstance(raw_cont, int) and not isinstance(raw_cont, bool) and raw_cont >= 0 else 0

    raw_status = str(st.get("status") or "?")
    alive = runner_alive(files) if not is_terminal_value(raw_status) else False
    eff_parked = (not is_terminal_value(raw_status)) and job_effectively_parked(files, st, runner_is_alive=alive)
    disp_status = JobStatus.PARKED.value if eff_parked else raw_status
    is_term = is_terminal_value(raw_status)
    pending = (not is_term) and (alive or eff_parked or job_still_pending(files))

    end_ep = finished_at if finished_at is not None else now_epoch
    minutes = round(max(0.0, end_ep - start_ep) / 60.0, 1) if start_ep is not None else None

    full = read_json(files.full_result, default=None) if is_term else None
    full_d = full if (isinstance(full, dict) and int(full.get("attempt") or 1) == attempt_num) else None
    report = full_d.get("report") if (full_d and isinstance(full_d.get("report"), dict)) else None
    ver = full_d.get("verification") if (full_d and isinstance(full_d.get("verification"), dict)) else None
    brief = st.get("brief") if isinstance(st.get("brief"), dict) else {}

    outcome: Optional[str] = None
    if report is not None and isinstance(report.get("outcome"), str) and report["outcome"].strip():
        outcome = report["outcome"].strip()
    elif isinstance(brief.get("outcome"), str) and brief["outcome"].strip():
        outcome = brief["outcome"].strip()
    elif eff_parked:
        outcome = "parked"

    park_wait_desc: Optional[str] = None
    issues_snapshot: Optional[tuple[list[str], list[str]]] = None
    numbers: list[dict[str, str]] = []
    if is_term:
        if report is not None:
            raw_sum = report.get("summary") or report.get("conclusion") or ""
            summary = _one_line(raw_sum, MAX_SUMMARY_CHARS)
            numbers = _extract_key_numbers(report.get("numbers"), ver)
            issues_snapshot = (
                _clean_str_list(report.get("open_issues")),
                _clean_str_list(report.get("needs_decision")),
            )
        else:
            raw_err = (full_d.get("error") if full_d else None) or st.get("error") or brief.get("summary") or ""
            summary = _one_line(raw_err, MAX_SUMMARY_CHARS)
            issues_snapshot = ([], [])
    elif eff_parked:
        pobj = _parked_dict_readonly(files, st) or {}
        pfile = read_json(files.park_state, default=None)
        pfile_d = pfile if isinstance(pfile, dict) else {}
        is_quota_park = pobj.get("kind") == "quota" or pobj.get("reason") == "quota" or pfile_d.get("kind") == "quota"
        done_c, total_c = count_park_progress(pobj)
        wf_sum = summarize_wait_for(pobj.get("wait_for"), pobj.get("states"), max_items=4, max_chars=140)
        prog = f" ({done_c}/{total_c})" if (total_c > 0 and not is_quota_park) else ""
        rec_tag = " [needs recover]" if not alive else ""
        park_wait_desc = f"{wf_sum}{prog}{rec_tag}" if wf_sum else f"{'quota' if is_quota_park else 'remote conditions'}{prog}{rec_tag}"
        raw_sum = pobj.get("summary") or pfile_d.get("summary") or st.get("waiting_for") or f"waiting on {park_wait_desc}"
        summary = _one_line(raw_sum, MAX_SUMMARY_CHARS)
        if isinstance(pfile_d.get("open_issues"), list) or isinstance(pfile_d.get("needs_decision"), list):
            issues_snapshot = (
                _clean_str_list(pfile_d.get("open_issues")),
                _clean_str_list(pfile_d.get("needs_decision")),
            )
        if isinstance(pfile_d.get("numbers"), list):
            numbers = _extract_key_numbers(pfile_d.get("numbers"), None)
    else:
        raw_sum = st.get("active_tool") or st.get("waiting_for") or st.get("title") or ""
        summary = _one_line(raw_sum, MAX_SUMMARY_CHARS)

    if ver is not None:
        b_cnt, i_cnt, _ = _flag_counts_and_blocking(ver)
    else:
        rb = brief.get("flags_blocking")
        ri = brief.get("flags_info")
        b_cnt = int(rb) if isinstance(rb, int) and not isinstance(rb, bool) else 0
        i_cnt = int(ri) if isinstance(ri, int) and not isinstance(ri, bool) else 0

    ws_scope = st.get("write_scope")
    if not isinstance(ws_scope, list) and isinstance(spec, dict) and isinstance(spec.get("write_scope"), list):
        ws_scope = spec["write_scope"]
    scope_out = [str(x) for x in ws_scope if isinstance(x, str)] if isinstance(ws_scope, list) else None

    raw_prio = st.get("priority") or (spec.get("priority") if isinstance(spec, dict) else None)
    prio = "high" if str(raw_prio or "").strip().lower() == "high" else "normal"
    bt = st.get("brief_template") or (spec.get("brief_template") if isinstance(spec, dict) else None)
    bt_out = str(bt).strip() if isinstance(bt, str) and bt.strip() else None

    rec: dict[str, Any] = {
        "job_id": job_id,
        "title": _one_line(st.get("title") or (spec.get("task_title") if isinstance(spec, dict) else "") or "", 100),
        "attempt": attempt_num,
        "continues": continues_num,
        "start_epoch": start_ep,
        "reopened_epoch": reopened_at,
        "start_at": _fmt_iso(start_ep),
        "finished_epoch": finished_at,
        "minutes": minutes,
        "status": disp_status,
        "outcome": outcome,
        "priority": prio,
        "model": st.get("model") or (spec.get("model") if isinstance(spec, dict) else None),
        "engine": st.get("engine") or (spec.get("engine") if isinstance(spec, dict) else None) or "agy",
        "brief_template": bt_out,
        "summary": summary,
        "numbers": numbers,
        "blocking_flags": b_cnt,
        "info_flags": i_cnt,
        "park_count": int(st.get("park_count") or 0),
        "park_resumes": int(st.get("park_resumes") or 0),
        "write_scope": scope_out,
        "resolved": read_resolution(files, current_attempt=attempt_num) is not None,
    }
    return (sort_ns, job_id), rec, issues_snapshot, pending, park_wait_desc


def build_workstream_data(
    session_key: str,
    job_dirs: Iterable[Path],
    *,
    now_epoch: Optional[float] = None,
) -> dict[str, Any]:
    """Assemble the complete workstream JSON dictionary from matching job directories."""
    key = session_key.strip()
    now = time.time() if now_epoch is None else float(now_epoch)
    seen_dirs: set[str] = set()
    rows: list[tuple[tuple[int, str], dict[str, Any], Optional[tuple[list[str], list[str]]], bool, Optional[str], Optional[str]]] = []

    for jd in job_dirs:
        p = Path(jd)
        try:
            dkey = str(p.resolve()).lower()
        except OSError:
            dkey = str(p).lower()
        if dkey in seen_dirs or not p.is_dir():
            continue
        seen_dirs.add(dkey)
        try:
            files = JobFiles(p)
            st = read_status(files)
            spec_raw = read_json(files.spec, default=None)
            spec = spec_raw if isinstance(spec_raw, dict) else None
            if not st and spec is None:
                continue
            jkey = _job_session_key(files, st, spec)
            if jkey != key:
                continue
            jid = str(st.get("job_id") or (spec.get("job_id") if spec else None) or p.name)
            ws = _workspace_from_job(files, spec)
            sort_k, rec, issues_snap, pending, park_wait = _build_turn_record(jid, files, st, spec, now_epoch=now)
            rows.append((sort_k, rec, issues_snap, pending, park_wait, ws))
        except Exception:  # noqa: BLE001 - one corrupt job dir must never break workstream summary
            continue

    rows.sort(key=lambda r: r[0])
    turns = [r[1] for r in rows]

    workspaces: list[str] = []
    for _, _, _, _, _, ws in rows:
        if ws and ws not in workspaces:
            workspaces.append(ws)
    primary_ws = workspaces[-1] if workspaces else None

    first_ep: Optional[float] = None
    last_ep: Optional[float] = None
    for t in turns:
        se = _safe_float(t.get("start_epoch"))
        re_ep = _safe_float(t.get("reopened_epoch"))
        fe = _safe_float(t.get("finished_epoch"))
        if se is not None and (first_ep is None or se < first_ep):
            first_ep = se
        cands = [x for x in (fe, re_ep, se) if x is not None]
        cand_last = max(cands) if cands else None
        if cand_last is not None and (last_ep is None or cand_last > last_ep):
            last_ep = cand_last

    # Current state: prefer newest active RUNNING / PARKED / QUEUED turn (matching runner liveness).
    current_state = "idle"
    current_detail = "idle"
    active_job_id: Optional[str] = None
    active_scope: Optional[list[str]] = None
    for _, rec, _, pending, park_wait, _ in reversed(rows):
        st_val = rec["status"]
        if is_terminal_value(st_val):
            continue
        if st_val == JobStatus.PARKED.value:
            current_state = "parked"
            wait_s = park_wait or "remote conditions"
            current_detail = f"parked ({rec['job_id']}): waiting on {wait_s}"
            active_job_id = rec["job_id"]
            active_scope = rec.get("write_scope")
            break
        if pending and st_val == JobStatus.RUNNING.value:
            current_state = "running"
            title_s = f' "{rec["title"]}"' if rec.get("title") else ""
            current_detail = f"running ({rec['job_id']}{title_s})"
            active_job_id = rec["job_id"]
            active_scope = rec.get("write_scope")
            break
        if pending and st_val == JobStatus.QUEUED.value:
            current_state = "queued"
            current_detail = f"queued ({rec['job_id']})"
            active_job_id = rec["job_id"]
            active_scope = rec.get("write_scope")
            break
    if current_state == "idle" and rows:
        last_rec = rows[-1][1]
        if not is_terminal_value(last_rec["status"]):
            current_detail = f"idle (last {last_rec['job_id']} runner not alive)"

    write_scope = active_scope if active_scope is not None else (turns[-1].get("write_scope") if turns else None)

    open_issues: list[str] = []
    needs_decision: list[str] = []
    issues_job_id: Optional[str] = None
    for _, rec, issues_snap, _, _, _ in reversed(rows):
        if issues_snap is not None:
            open_issues, needs_decision = issues_snap
            issues_job_id = rec["job_id"]
            break

    return {
        "version": 1,
        "session_key": key,
        "slug": session_slug(key),
        "updated_at": utc_timestamp(),
        "first_turn_at": _fmt_iso(first_ep),
        "first_turn_epoch": first_ep,
        "last_turn_at": _fmt_iso(last_ep),
        "last_turn_epoch": last_ep,
        "workspace": primary_ws,
        "workspaces": workspaces,
        "current_state": current_state,
        "current_state_detail": current_detail,
        "active_job_id": active_job_id,
        "write_scope": write_scope,
        "turn_count": len(turns),
        "turns": turns,
        "issues_from_job_id": issues_job_id,
        "open_issues": open_issues,
        "needs_decision": needs_decision,
    }


def _format_turn_line(turn: dict[str, Any], *, summary_cap: int = MAX_SUMMARY_CHARS, max_nums: int = MAX_DISPLAY_NUMBERS_PER_TURN) -> str:
    jid = str(turn.get("job_id") or "?")
    start_s = _fmt_iso(_safe_float(turn.get("start_epoch")), short=True)
    mins = _safe_float(turn.get("minutes"))
    min_s = f"{mins:.1f}m" if mins is not None else "?m"
    st = str(turn.get("status") or "?")
    out = turn.get("outcome")
    st_label = f"{st} ({out})" if out else st
    raw_att = turn.get("attempt")
    if isinstance(raw_att, int) and not isinstance(raw_att, bool) and raw_att > 1:
        st_label += f" [attempt {raw_att}]"
    if turn.get("resolved"):
        st_label += " [resolved]"
    b_cnt = int(turn.get("blocking_flags") or 0)
    parts = [f"`{jid}`", start_s, min_s, st_label]
    if turn.get("priority") == "high":
        parts.append("priority=high")
    parts.append(f"blocking={b_cnt}")
    summary = _one_line(turn.get("summary") or "", summary_cap)
    if summary:
        parts.append(summary)
    nums = turn.get("numbers") if isinstance(turn.get("numbers"), list) else []
    if nums and max_nums > 0:
        shown = [f"{n.get('name', '?')}={n.get('value', '')}{n.get('mark', '–')}" for n in nums[:max_nums] if isinstance(n, dict)]
        if shown:
            extra = f" (+{len(nums) - max_nums})" if len(nums) > max_nums else ""
            parts.append("nums: " + ", ".join(shown) + extra)
    return "- " + " | ".join(parts)


def render_workstream_markdown(
    data: dict[str, Any],
    *,
    turns_slice: Optional[list[dict[str, Any]]] = None,
    omitted_older: int = 0,
    max_bytes_note: Optional[int] = None,
    max_issues: int = MAX_ISSUES_STORED,
    issue_cap: int = MAX_ISSUE_CHARS,
    summary_cap: int = MAX_SUMMARY_CHARS,
    max_nums: int = MAX_DISPLAY_NUMBERS_PER_TURN,
) -> str:
    key = str(data.get("session_key") or "?")
    detail = str(data.get("current_state_detail") or data.get("current_state") or "idle")
    ws = data.get("workspace")
    ws_s = f"`{ws}`" if ws else "(unknown)"
    first_s = str(data.get("first_turn_at") or "-")
    last_s = str(data.get("last_turn_at") or "-")
    scope = data.get("write_scope")
    if isinstance(scope, list):
        scope_s = ", ".join(f"`{p}`" for p in scope) if scope else "(read-only / empty)"
    else:
        scope_s = "(undeclared)"
    all_turns = data.get("turns") if isinstance(data.get("turns"), list) else []
    turns = all_turns if turns_slice is None else turns_slice

    lines = [
        f"# Workstream: {key}",
        "",
        f"- **State**: {detail}",
        f"- **Workspace**: {ws_s}",
        f"- **First turn**: {first_s}",
        f"- **Last turn**: {last_s}",
        f"- **Write scope**: {scope_s}",
        f"- **Turns**: {len(all_turns)}",
        "",
        "## Turns",
        "",
    ]
    if omitted_older > 0:
        mb = f" (max_bytes={max_bytes_note})" if max_bytes_note is not None else ""
        lines.append(f"- … omitted {omitted_older} older turn(s){mb}")
    if not turns:
        lines.append("- (none)")
    else:
        for t in turns:
            if isinstance(t, dict):
                lines.append(_format_turn_line(t, summary_cap=summary_cap, max_nums=max_nums))

    oi = [x for x in (data.get("open_issues") or []) if isinstance(x, str) and x.strip()]
    nd = [x for x in (data.get("needs_decision") or []) if isinstance(x, str) and x.strip()]
    last_jid = all_turns[-1].get("job_id") if all_turns and isinstance(all_turns[-1], dict) else None
    src_jid = data.get("issues_from_job_id")
    src_note = (
        f" (from `{src_jid}`)"
        if (isinstance(src_jid, str) and src_jid and last_jid and src_jid != last_jid and (oi or nd))
        else ""
    )
    lines.extend(["", f"## Open issues (last turn){src_note}", ""])
    if not oi:
        lines.append("- (none)")
    else:
        for item in oi[:max_issues]:
            lines.append(f"- {_one_line(item, issue_cap)}")
        if len(oi) > max_issues:
            lines.append(f"- … (+{len(oi) - max_issues} more)")

    lines.extend(["", f"## Needs decision (last turn){src_note}", ""])
    if not nd:
        lines.append("- (none)")
    else:
        for item in nd[:max_issues]:
            lines.append(f"- {_one_line(item, issue_cap)}")
        if len(nd) > max_issues:
            lines.append(f"- … (+{len(nd) - max_issues} more)")

    return "\n".join(lines) + "\n"


def bound_workstream_markdown(data: dict[str, Any], max_bytes: int = DEFAULT_WORKSTREAMS_MAX_BYTES) -> str:
    """Render workstream Markdown strictly within `max_bytes` UTF-8 bytes, keeping newest turns first."""
    budget = max(MIN_WORKSTREAMS_MAX_BYTES, min(int(max_bytes), MAX_WORKSTREAMS_MAX_BYTES))
    full = render_workstream_markdown(data)
    if _utf8_len(full) <= budget:
        return full

    turns = [t for t in (data.get("turns") or []) if isinstance(t, dict)]
    for m_iss, i_cap, s_cap, m_nums in (
        (MAX_ISSUES_STORED, MAX_ISSUE_CHARS, MAX_SUMMARY_CHARS, MAX_DISPLAY_NUMBERS_PER_TURN),
        (8, 160, 120, 4),
        (4, 120, 80, 2),
        (2, 80, 50, 0),
    ):
        # Binary search for the largest suffix of newest K turns fitting in `budget`.
        lo, hi = 0, len(turns)
        best: Optional[str] = None
        while lo <= hi:
            mid = (lo + hi) // 2
            sliced = turns[-mid:] if mid > 0 else []
            cand = render_workstream_markdown(
                data,
                turns_slice=sliced,
                omitted_older=len(turns) - mid,
                max_bytes_note=budget,
                max_issues=m_iss,
                issue_cap=i_cap,
                summary_cap=s_cap,
                max_nums=m_nums,
            )
            if _utf8_len(cand) <= budget:
                best = cand
                lo = mid + 1
            else:
                hi = mid - 1
        if best is not None:
            return best
    return _clip_utf8(render_workstream_markdown(data, turns_slice=[], omitted_older=len(turns), max_bytes_note=budget, max_issues=0), budget)


def _collect_job_dirs_for_key(
    jobs_index_dir: Path,
    session_key: str,
    extra_job_dirs: Iterable[Path] = (),
) -> list[Path]:
    store = JobStore(jobs_index_dir)
    out: list[Path] = []
    for jid in store.all_ids():
        try:
            idx = store.read_entry(jid)
            if not isinstance(idx, dict):
                continue
            raw_jdir = idx.get("job_dir")
            if not isinstance(raw_jdir, str) or not raw_jdir.strip():
                continue
            # Fast path: newer index records always carry `session_key` (including None for keyless jobs).
            if "session_key" in idx:
                ik = idx.get("session_key")
                if (ik.strip() if isinstance(ik, str) else None) != session_key:
                    continue
            out.append(Path(raw_jdir))
        except (OSError, TypeError, ValueError):
            continue
    for jd in extra_job_dirs:
        out.append(Path(jd))
    return out


def update_workstream(
    *,
    state_dir: Path,
    locks_dir: Path,
    jobs_index_dir: Path,
    session_key: Optional[str],
    extra_job_dirs: Iterable[Path] = (),
    lock_timeout: float = 15.0,
) -> Optional[dict[str, Any]]:
    """Atomically rewrite `<state_dir>/workstreams/<slug>.{json,md}` under its per-workstream lock.

    Returns the written dict, or `None` when `session_key` is empty/whitespace or has no jobs.
    """
    if not isinstance(session_key, str) or not session_key.strip():
        return None
    key = session_key.strip()
    lock = FileLock(workstream_lock_path(locks_dir, key))
    if not lock.acquire(timeout=lock_timeout):
        raise TimeoutError(f"Could not acquire workstream lock {lock.path}")
    try:
        jdirs = _collect_job_dirs_for_key(jobs_index_dir, key, extra_job_dirs=extra_job_dirs)
        data = build_workstream_data(key, jdirs)
        if not data["turns"]:
            return None
        md_path, json_path = workstream_files(state_dir, key)
        atomic_write_json(json_path, data)
        atomic_write_text(md_path, render_workstream_markdown(data))
        return data
    finally:
        lock.release()


def rebuild_all_workstreams(
    *,
    state_dir: Path,
    locks_dir: Path,
    jobs_index_dir: Path,
    prune_stale: bool = True,
) -> dict[str, Any]:
    """Regenerate every workstream `.json` and `.md` file from existing indexed job dirs."""
    store = JobStore(jobs_index_dir)
    grouped: dict[str, list[Path]] = {}
    jobs_scanned = 0
    jobs_with_key = 0

    for jid in store.all_ids():
        try:
            idx = store.read_entry(jid)
            if not isinstance(idx, dict):
                continue
            raw_jdir = idx.get("job_dir")
            if not isinstance(raw_jdir, str) or not raw_jdir.strip():
                continue
            p = Path(raw_jdir)
            if not p.is_dir():
                continue
            jobs_scanned += 1
            ik = idx.get("session_key")
            key: Optional[str] = ik.strip() if isinstance(ik, str) and ik.strip() else None
            if key is None and "session_key" not in idx:
                files = JobFiles(p)
                st = read_status(files)
                spec_raw = read_json(files.spec, default=None)
                spec = spec_raw if isinstance(spec_raw, dict) else None
                key = _job_session_key(files, st, spec)
            if not key:
                continue
            jobs_with_key += 1
            grouped.setdefault(key, []).append(p)
        except Exception:  # noqa: BLE001 - one corrupt index/job entry must not abort rebuild
            continue

    rebuilt_keys: list[str] = []
    skipped_keys: list[str] = []
    live_slugs: set[str] = set()
    for key in sorted(grouped):
        slug = session_slug(key)
        live_slugs.add(slug)
        lock = FileLock(workstream_lock_path(locks_dir, key))
        try:
            acquired = lock.acquire(timeout=15.0)
        except OSError:
            acquired = False
        if not acquired:
            skipped_keys.append(key)
            continue
        try:
            data = build_workstream_data(key, grouped[key])
            if not data["turns"]:
                live_slugs.discard(slug)
                continue
            md_path, json_path = workstream_files(state_dir, key)
            atomic_write_json(json_path, data)
            atomic_write_text(md_path, render_workstream_markdown(data))
            rebuilt_keys.append(key)
        except OSError:
            skipped_keys.append(key)
        finally:
            lock.release()

    pruned = 0
    wdir = workstreams_dir(state_dir)
    if prune_stale and wdir.is_dir():
        for jp in sorted(wdir.glob("*.json")):
            slug = jp.stem
            if slug in live_slugs:
                continue
            raw = read_json(jp, default=None)
            if not isinstance(raw, dict) or raw.get("version") != 1 or not isinstance(raw.get("session_key"), str):
                continue
            skey = raw["session_key"]
            lock = FileLock(workstream_lock_path(locks_dir, skey))
            if not lock.try_acquire():
                continue
            try:
                # Re-check in case a runner just registered and wrote this workstream.
                cands = _collect_job_dirs_for_key(jobs_index_dir, skey)
                if cands and build_workstream_data(skey, cands)["turns"]:
                    continue
                for target in (jp, wdir / f"{slug}.md"):
                    try:
                        target.unlink()
                    except OSError:
                        pass
                pruned += 1
            finally:
                lock.release()

    return {
        "rebuilt": len(rebuilt_keys),
        "keys": rebuilt_keys,
        "skipped_keys": skipped_keys,
        "jobs_scanned": jobs_scanned,
        "jobs_with_session_key": jobs_with_key,
        "pruned": pruned,
        "workstreams_dir": str(wdir),
    }


def _read_text_retry(path: Path) -> Optional[str]:
    for _ in range(20):
        try:
            return path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return None
        except PermissionError:
            time.sleep(0.05)
        except OSError:
            return None
    return None


def load_all_workstreams(state_dir: Path) -> list[dict[str, Any]]:
    wdir = workstreams_dir(state_dir)
    if not wdir.is_dir():
        return []
    items: list[dict[str, Any]] = []
    for jp in sorted(wdir.glob("*.json")):
        raw = read_json(jp, default=None)
        if isinstance(raw, dict) and isinstance(raw.get("session_key"), str) and raw["session_key"].strip():
            items.append(raw)
    items.sort(
        key=lambda d: (float(_safe_float(d.get("last_turn_epoch")) or 0.0), str(d.get("session_key") or "")),
        reverse=True,
    )
    return items


def format_workstream_overview_line(data: dict[str, Any], *, summary_cap: int = 80) -> str:
    key = str(data.get("session_key") or "?")
    state = str(data.get("current_state") or "idle")
    if state == "parked":
        detail = str(data.get("current_state_detail") or "parked")
        if "waiting on " in detail:
            wait_s = _one_line(detail.split("waiting on ", 1)[1], 48)
            state_s = f"parked({wait_s})"
        else:
            state_s = "parked"
    else:
        state_s = state
    turns = data.get("turns") if isinstance(data.get("turns"), list) else []
    n_turns = int(data.get("turn_count") or len(turns))
    last_s = _fmt_iso(_safe_float(data.get("last_turn_epoch")), short=True)
    last_t = turns[-1] if turns and isinstance(turns[-1], dict) else {}
    lst = str(last_t.get("status") or "-")
    lout = last_t.get("outcome")
    st_lbl = f"{lst}({lout})" if lout else lst
    b_cnt = int(last_t.get("blocking_flags") or 0)
    oi_n = len(data.get("open_issues") or [])
    nd_n = len(data.get("needs_decision") or [])
    lsum = _one_line(last_t.get("summary") or "", summary_cap)
    bits = [f"{key}", state_s, f"turns={n_turns}", f"last={last_s}", st_lbl, f"blocking={b_cnt}"]
    if oi_n:
        bits.append(f"issues={oi_n}")
    if nd_n:
        bits.append(f"decisions={nd_n}")
    if lsum:
        bits.append(lsum)
    return "- " + " | ".join(bits)


def filter_workstreams_by_age(
    items: list[dict[str, Any]],
    *,
    since_days: Optional[float] = DEFAULT_WORKSTREAMS_SINCE_DAYS,
    now_epoch: Optional[float] = None,
) -> tuple[list[dict[str, Any]], float]:
    """Validate `since_days` (0 or None = all) and return `(filtered_items, validated_since_days)`."""
    if since_days is not None:
        if isinstance(since_days, bool):
            raise ValueError(f"since_days must be a non-negative number, got {since_days!r}.")
        try:
            sd = float(since_days)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid since_days value: {since_days!r}.") from exc
        if not math.isfinite(sd) or sd < 0:
            raise ValueError(f"since_days must be finite and >= 0, got {since_days!r}.")
    else:
        sd = 0.0
    if sd <= 0:
        return list(items), 0.0
    now = time.time() if now_epoch is None else float(now_epoch)
    cutoff = now - sd * 86400.0
    return [d for d in items if (_safe_float(d.get("last_turn_epoch")) or 0.0) >= cutoff], sd


def format_workstreams_overview(
    state_dir: Path,
    *,
    since_days: Optional[float] = DEFAULT_WORKSTREAMS_SINCE_DAYS,
    max_bytes: int = DEFAULT_WORKSTREAMS_MAX_BYTES,
    now_epoch: Optional[float] = None,
) -> str:
    """One-line-per-workstream overview, filtered by `since_days` (0 or None = all) and bounded to `max_bytes`."""
    budget = max(MIN_WORKSTREAMS_MAX_BYTES, min(int(max_bytes), MAX_WORKSTREAMS_MAX_BYTES))
    all_ws = load_all_workstreams(state_dir)
    filtered, sd = filter_workstreams_by_age(all_ws, since_days=since_days, now_epoch=now_epoch)
    scope_s = f"since_days={sd:g}" if sd > 0 else "all"

    header = f"WORKSTREAMS ({scope_s}) | count={len(filtered)}"
    if not filtered:
        hint = " (run 'ztc-wf workstreams --rebuild' to generate from job history)" if not all_ws else ""
        return _clip_utf8(f"{header}\n(no workstreams found{hint})\n", budget)

    full_lines = [format_workstream_overview_line(d) for d in filtered]
    full_text = header + "\n" + "\n".join(full_lines) + "\n"
    if _utf8_len(full_text) <= budget:
        return full_text

    worst_footer = f"… cut: {len(filtered)} workstream(s) (max_bytes={budget})"
    body_budget = max(0, budget - _utf8_len(header) - _utf8_len(worst_footer) - 3)
    shown: list[str] = []
    used = 0
    for d in filtered:
        ln = format_workstream_overview_line(d)
        sep = 1 if shown else 0
        sz = _utf8_len(ln) + sep
        if used + sz <= body_budget:
            shown.append(ln)
            used += sz
            continue
        if not shown:
            for scap in (40, 20, 0):
                cand = format_workstream_overview_line(d, summary_cap=scap)
                if _utf8_len(cand) <= body_budget:
                    shown.append(cand)
                    break
        break
    cut = len(filtered) - len(shown)
    parts = [header] + shown
    if cut > 0:
        parts.append(f"… cut: {cut} workstream(s) (max_bytes={budget})")
    return _clip_utf8("\n".join(parts) + "\n", budget)


def read_workstream_detail(
    state_dir: Path,
    key: str,
    *,
    max_bytes: int = DEFAULT_WORKSTREAMS_MAX_BYTES,
) -> tuple[bool, str, Optional[dict[str, Any]]]:
    """Return `(found, bounded_markdown_or_error, json_data_or_none)` for `key`."""
    clean_key = str(key or "").strip()
    if not clean_key:
        return False, "Workstream key must be non-empty.", None
    budget = max(MIN_WORKSTREAMS_MAX_BYTES, min(int(max_bytes), MAX_WORKSTREAMS_MAX_BYTES))
    md_path, json_path = workstream_files(state_dir, clean_key)
    data = read_json(json_path, default=None)
    if isinstance(data, dict) and data.get("session_key") == clean_key:
        md_raw = _read_text_retry(md_path)
        if md_raw is not None and _utf8_len(md_raw) <= budget:
            return True, md_raw, data
        return True, bound_workstream_markdown(data, max_bytes=budget), data
    md_raw = _read_text_retry(md_path)
    if md_raw is not None:
        return True, _clip_utf8(md_raw, budget), None
    return False, f"Unknown workstream '{clean_key}'. Run 'ztc-wf workstreams --rebuild' if jobs exist in history.", None
