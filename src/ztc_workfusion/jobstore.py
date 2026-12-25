"""On-disk job registry. Every job lives in <workspace>/.workfusion/jobs/<job_id>/:

  spec.json         immutable job spec + runtime settings for the detached runner (written at submit)
  prompt.md         task brief read by agy
  status.json       live state (written by the runner; by the server only when the runner is gone)
  stream.ndjson     raw agy stream-json events
  stderr.log        agy stderr
  agy_cli.log       agy's own log (--log-file)
  runner.log        runner diagnostics
  runner.lock       held by the live runner (OS lock; free = runner gone)
  cancel.request    created by wf_cancel_task; the runner kills agy and exits CANCELLED
  supervisor.json   ordered supervisor decisions (wait|set_stall|nudge|cancel|unpark|continue), each applied once by the runner
  park_state.json   persisted PARKED state snapshot for crash/reboot recovery (deleted before resuming agy)
  continue_state.json persisted reopen metadata for a continued attempt (cleared before spawning agy)
  attempts/<n>/     archived final artifacts (full_result.json, status.json, verification.json, result_summary.json) of prior attempt n
  recover.stamp     spawn throttle + respawn attempt counter for PARKED recovery
  full_result.json  final payload (report or error), never truncated
  resolution.json   written when a failed terminal job is resolved or superseded
  flag_verdicts.json coordinator false-positive verdicts keyed by verification flag code

<state_dir>/jobs/<job_id>.json maps a job id to its directory so the server, a restarted server
and the CLI can all find it.
"""

from __future__ import annotations

import hashlib
import os
import re
import time
import uuid
from pathlib import Path
from typing import Any, Optional

from .fsutil import (FileLock, atomic_create_json_if_absent, atomic_write_json,
                     is_lock_held_elsewhere, read_json)
from .models import JobStatus, is_terminal_value

JOB_ID_RE = re.compile(r"^wf_\d{8}_\d{6}_[0-9a-f]{6}$")
RESOLUTION_ACTORS = frozenset({"coordinator", "user", "auto"})
SUPERVISOR_ACTIONS = frozenset({"wait", "set_stall", "nudge", "cancel", "unpark", "continue"})
SUPERVISOR_ACTORS = frozenset({"coordinator", "user", "backstop"})
FAILED_REPORT_OUTCOMES = frozenset({"failed", "blocked"})
SUCCEEDED_REPORT_OUTCOMES = frozenset({"success", "partial"})
MAX_CONTINUE_MESSAGE_CHARS = 16_000
MAX_CONTINUE_MESSAGE_FILE_BYTES = 128 * 1024


def utc_timestamp() -> str:
    """ISO-8601 UTC timestamp with explicit trailing 'Z' (unambiguous across time zones)."""
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def new_job_id() -> str:
    return f"wf_{time.strftime('%Y%m%d_%H%M%S', time.gmtime())}_{uuid.uuid4().hex[:6]}"


class JobFiles:
    def __init__(self, job_dir: Path) -> None:
        self.dir = Path(job_dir)

    spec = property(lambda self: self.dir / "spec.json")
    prompt = property(lambda self: self.dir / "prompt.md")
    status = property(lambda self: self.dir / "status.json")
    stream = property(lambda self: self.dir / "stream.ndjson")
    stderr = property(lambda self: self.dir / "stderr.log")
    agy_log = property(lambda self: self.dir / "agy_cli.log")
    runner_log = property(lambda self: self.dir / "runner.log")
    runner_lock = property(lambda self: self.dir / "runner.lock")
    cancel = property(lambda self: self.dir / "cancel.request")
    supervisor = property(lambda self: self.dir / "supervisor.json")
    supervisor_lock = property(lambda self: self.dir / "supervisor.lock")
    park_state = property(lambda self: self.dir / "park_state.json")
    continue_state = property(lambda self: self.dir / "continue_state.json")
    attempts_dir = property(lambda self: self.dir / "attempts")
    recover_stamp = property(lambda self: self.dir / "recover.stamp")
    full_result = property(lambda self: self.dir / "full_result.json")
    resolution = property(lambda self: self.dir / "resolution.json")
    flag_verdicts = property(lambda self: self.dir / "flag_verdicts.json")
    flag_verdicts_lock = property(lambda self: self.dir / "flag_verdicts.lock")
    colab_runtimes = property(lambda self: self.dir / "colab_runtimes.json")
    colab_relay_dir = property(lambda self: self.dir / "colab_relay")
    colab_relay_heartbeat = property(lambda self: self.dir / "colab_relay" / "heartbeat.json")


_UNSET: Any = object()


class JobStore:
    def __init__(self, index_dir: Path) -> None:
        self.index_dir = Path(index_dir)

    def register(
        self,
        job_id: str,
        job_dir: Path,
        title: str,
        claude_session: Optional[dict[str, Any]] = None,
        write_scope: Optional[list[str]] = None,
        session_key: Any = _UNSET,
        origin_session: Optional[dict[str, Any]] = None,
        host_client: Optional[str] = None,
    ) -> None:
        entry: dict[str, Any] = {
            "job_id": job_id,
            "job_dir": str(job_dir),
            "title": title,
            "created_at": utc_timestamp(),
        }
        if claude_session is not None:
            entry["claude_session"] = claude_session
        if origin_session is not None:
            entry["origin_session"] = origin_session
        if isinstance(host_client, str) and host_client.strip() and host_client.strip().lower() != "claude":
            entry["host_client"] = host_client.strip().lower()
        if write_scope is not None:
            entry["write_scope"] = list(write_scope)
        if session_key is not _UNSET:
            entry["session_key"] = session_key
        atomic_write_json(self.index_dir / f"{job_id}.json", entry)

    def read_entry(self, job_id: str) -> Optional[dict[str, Any]]:
        if not JOB_ID_RE.match(job_id or ""):
            return None
        entry = read_json(self.index_dir / f"{job_id}.json")
        return entry if isinstance(entry, dict) else None

    def update_claude_session(self, job_id: str, claude_session: dict[str, Any]) -> bool:
        entry = self.read_entry(job_id)
        if entry is None or not entry.get("job_dir"):
            return False
        updated = dict(entry)
        updated["claude_session"] = dict(claude_session)
        path = self.index_dir / f"{job_id}.json"
        # Keep the index file's write time: readers (the job pane) order jobs newest-first by it, and a
        # backfill or title refresh must not make old jobs look new.
        try:
            before = path.stat()
        except OSError:
            before = None
        atomic_write_json(path, updated)
        if before is not None:
            try:
                os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
            except OSError:
                pass
        return True

    def update_reopen(self, job_id: str, attempt: int, reopened_at: float) -> bool:
        """Record latest attempt/reopened_at in the global index entry (preserving created_at & mtime)."""
        entry = self.read_entry(job_id)
        if entry is None or not entry.get("job_dir"):
            return False
        updated = dict(entry)
        updated["attempt"] = int(attempt)
        updated["reopened_at"] = round(float(reopened_at), 2)
        path = self.index_dir / f"{job_id}.json"
        try:
            before = path.stat()
        except OSError:
            before = None
        atomic_write_json(path, updated)
        if before is not None:
            try:
                os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
            except OSError:
                pass
        return True

    def job_dir(self, job_id: str) -> Optional[Path]:
        entry = self.read_entry(job_id)
        if entry is None or not entry.get("job_dir"):
            return None
        return Path(entry["job_dir"])

    def recent_ids(self, limit: int) -> list[str]:
        if not self.index_dir.exists():
            return []
        files = sorted(self.index_dir.glob("wf_*.json"), key=lambda p: p.name, reverse=True)
        return [p.stem for p in files[: max(1, limit)]]

    def all_ids(self) -> list[str]:
        if not self.index_dir.exists():
            return []
        return [p.stem for p in sorted(self.index_dir.glob("wf_*.json"), key=lambda p: p.name)]


def read_status(files: JobFiles) -> dict[str, Any]:
    data = read_json(files.status, default={})
    return data if isinstance(data, dict) else {}


def write_status(files: JobFiles, data: dict[str, Any]) -> None:
    atomic_write_json(files.status, data)


def read_supervisor_decisions(files: JobFiles) -> list[dict[str, Any]]:
    """Read appended supervisor decisions from `<job_dir>/supervisor.json`. Tolerates missing/empty files."""
    data = read_json(files.supervisor, default=None)
    if isinstance(data, dict):
        items = data.get("decisions")
        return [d for d in items if isinstance(d, dict)] if isinstance(items, list) else []
    if isinstance(data, list):
        return [d for d in data if isinstance(d, dict)]
    return []


def _trim_utf8(text: str, max_bytes: int) -> str:
    raw = text.encode("utf-8", errors="replace")
    if len(raw) <= max_bytes:
        return text
    return raw[:max_bytes].decode("utf-8", errors="ignore") + "…"


_MAX_SUPERVISOR_NOTE_BYTES = 300
_MAX_SUPERVISOR_MESSAGE_BYTES = 1000


def append_supervisor_decision(
    files: JobFiles,
    *,
    action: str,
    by: str = "coordinator",
    minutes: Optional[float] = None,
    note: Optional[str] = None,
    message: Optional[str] = None,
    alert_id: Optional[int] = None,
    attempt: Optional[int] = None,
    attempt_resumes: Optional[int] = None,
    attempt_park_resumes: Optional[int] = None,
    attempt_park_count: Optional[int] = None,
    message_sha: Optional[str] = None,
    message_len: Optional[int] = None,
    continue_file: Optional[str] = None,
    model: Optional[str] = None,
    only_if_all_applied: Optional[set[str]] = None,
    created_at: Optional[float] = None,
) -> Optional[dict[str, Any]]:
    """Atomically append one supervisor decision with a unique monotonic `id` under `supervisor.lock`.

    When `only_if_all_applied` is given (used by the unattended backstop), aborts and returns `None`
    if any valid decision in `supervisor.json` has an `id` not yet in `only_if_all_applied`.
    """
    act = str(action or "").strip().lower()
    if act not in SUPERVISOR_ACTIONS:
        raise ValueError(f"action must be one of {sorted(SUPERVISOR_ACTIONS)}, got {action!r}.")
    if by not in SUPERVISOR_ACTORS:
        raise ValueError(f"supervisor 'by' must be one of {sorted(SUPERVISOR_ACTORS)}, got {by!r}.")
    with FileLock(files.supervisor_lock):
        raw = read_json(files.supervisor, default=None, strict=True)
        if isinstance(raw, dict) and isinstance(raw.get("decisions"), list):
            decisions = [d for d in raw["decisions"] if isinstance(d, dict)]
            next_id = raw.get("next_id")
        elif isinstance(raw, list):
            decisions = [d for d in raw if isinstance(d, dict)]
            next_id = None
        else:
            decisions = []
            next_id = None
        if only_if_all_applied is not None:
            for d in decisions:
                did = d.get("id")
                if did is None or isinstance(did, bool):
                    continue
                if str(did) not in only_if_all_applied:
                    if str(d.get("action") or "").strip().lower() in SUPERVISOR_ACTIONS:
                        return None
        max_existing = 0
        for d in decisions:
            did = d.get("id")
            if isinstance(did, int) and not isinstance(did, bool) and did > max_existing:
                max_existing = did
        if not isinstance(next_id, int) or isinstance(next_id, bool) or next_id <= max_existing:
            next_id = max_existing + 1
        note_clean = _trim_utf8(str(note).strip(), _MAX_SUPERVISOR_NOTE_BYTES) if note and str(note).strip() else ""
        record: dict[str, Any] = {
            "id": next_id,
            "action": act,
            "by": by,
            "note": note_clean,
            "created_at": round(time.time(), 2) if created_at is None else created_at,
        }
        if alert_id is not None and not isinstance(alert_id, bool):
            record["alert_id"] = int(alert_id)
        if attempt is not None and not isinstance(attempt, bool):
            record["attempt"] = int(attempt)
        if attempt_resumes is not None and not isinstance(attempt_resumes, bool):
            record["attempt_resumes"] = int(attempt_resumes)
        if attempt_park_resumes is not None and not isinstance(attempt_park_resumes, bool):
            record["attempt_park_resumes"] = int(attempt_park_resumes)
        if attempt_park_count is not None and not isinstance(attempt_park_count, bool):
            record["attempt_park_count"] = int(attempt_park_count)
        if message_sha and isinstance(message_sha, str):
            record["message_sha"] = message_sha
        if message_len is not None and not isinstance(message_len, bool):
            record["message_len"] = int(message_len)
        if continue_file and isinstance(continue_file, str):
            record["continue_file"] = continue_file
        if model and isinstance(model, str):
            record["model"] = model
        if act in ("wait", "set_stall"):
            record["minutes"] = float(30.0 if minutes is None else minutes)
        if message is not None and str(message).strip():
            record["message"] = _trim_utf8(str(message).strip(), _MAX_SUPERVISOR_MESSAGE_BYTES)
        decisions.append(record)
        atomic_write_json(files.supervisor, {"next_id": next_id + 1, "decisions": decisions})
        return record


def read_resolution(files: JobFiles, *, current_attempt: Optional[int] = None) -> Optional[dict[str, Any]]:
    data = read_json(files.resolution, default=None)
    if not isinstance(data, dict):
        return None
    if current_attempt is not None:
        raw_att = data.get("attempt")
        att_val = int(raw_att) if isinstance(raw_att, int) and not isinstance(raw_att, bool) else 1
        if att_val < int(current_attempt):
            return None
    return data


def write_resolution(
    files: JobFiles,
    *,
    by: str,
    note: str = "",
    superseded_by: Optional[str] = None,
    resolved_by: Optional[str] = None,
    attempt: Optional[int] = None,
    resolves_attempts: Optional[list[int]] = None,
    resolved_at: Optional[float] = None,
    overwrite: bool = True,
) -> Optional[dict[str, Any]]:
    if by not in RESOLUTION_ACTORS:
        raise ValueError(f"resolution 'by' must be one of {sorted(RESOLUTION_ACTORS)}, got {by!r}.")
    record: dict[str, Any] = {
        "resolved_at": round(time.time(), 2) if resolved_at is None else resolved_at,
        "by": by,
        "note": str(note or ""),
        "superseded_by": superseded_by,
    }
    if resolved_by and isinstance(resolved_by, str):
        record["resolved_by"] = resolved_by.strip()
    if attempt is not None and not isinstance(attempt, bool):
        record["attempt"] = int(attempt)
    if isinstance(resolves_attempts, list) and resolves_attempts:
        record["resolves_attempts"] = [int(a) for a in resolves_attempts if isinstance(a, int) and not isinstance(a, bool)]
    if overwrite:
        atomic_write_json(files.resolution, record)
        return record
    return record if atomic_create_json_if_absent(files.resolution, record) else None


_FLAG_CODE_RE = re.compile(r"^[a-z][a-z0-9_]{0,63}$")


def read_flag_verdicts(files: JobFiles, *, strict: bool = False) -> dict[str, dict[str, Any]]:
    """Read `<job_dir>/flag_verdicts.json` mapping flag code -> verdict record. Tolerates missing/malformed files when strict=False."""
    data = read_json(files.flag_verdicts, default=None, strict=strict)
    if not isinstance(data, dict):
        return {}
    raw = data.get("verdicts")
    if not isinstance(raw, dict):
        return {}
    return {str(k): v for k, v in raw.items() if isinstance(k, str) and isinstance(v, dict)}


def record_flag_verdict(
    files: JobFiles,
    *,
    code: str,
    verdict: str = "fp",
    note: str = "",
    by: str = "coordinator",
    recorded_at: Optional[str] = None,
) -> dict[str, Any]:
    """Atomically record or update a coordinator verdict for verification flag `code` under lock."""
    clean_code = str(code or "").strip().lower()
    if not _FLAG_CODE_RE.match(clean_code):
        raise ValueError(f"Invalid flag code {code!r}; expected lowercase snake_case identifier.")
    if by not in RESOLUTION_ACTORS:
        raise ValueError(f"verdict 'by' must be one of {sorted(RESOLUTION_ACTORS)}, got {by!r}.")
    clean_verdict = str(verdict or "").strip().lower()
    if clean_verdict not in ("fp", "tp"):
        raise ValueError(f"verdict must be 'fp' or 'tp', got {verdict!r}.")
    record: dict[str, Any] = {
        "code": clean_code,
        "verdict": clean_verdict,
        "note": _trim_utf8(str(note or "").strip(), 500),
        "recorded_at": utc_timestamp() if recorded_at is None else str(recorded_at),
        "by": by,
    }
    with FileLock(files.flag_verdicts_lock):
        existing = read_flag_verdicts(files, strict=True)
        existing[clean_code] = record
        atomic_write_json(files.flag_verdicts, {"verdicts": existing})
    return record


def report_outcome_for(files: JobFiles, st: Optional[dict[str, Any]] = None) -> Optional[str]:
    """Return lower-cased report.outcome from status.brief, falling back to full_result.json."""
    status_data = st if st is not None else read_status(files)
    brief = status_data.get("brief")
    if isinstance(brief, dict) and isinstance(brief.get("outcome"), str) and brief["outcome"].strip():
        return brief["outcome"].strip().lower()
    full = read_json(files.full_result, default=None)
    if isinstance(full, dict):
        report = full.get("report")
        if isinstance(report, dict) and isinstance(report.get("outcome"), str) and report["outcome"].strip():
            return report["outcome"].strip().lower()
    return None


def is_failed_terminal_job(files: JobFiles, st: Optional[dict[str, Any]] = None) -> bool:
    """True for any terminal status other than SUCCESS, or SUCCESS with report.outcome failed/blocked."""
    status_data = st if st is not None else read_status(files)
    status = status_data.get("status")
    if not is_terminal_value(status):
        return False
    if status != JobStatus.SUCCESS.value:
        return True
    return report_outcome_for(files, status_data) in FAILED_REPORT_OUTCOMES


def job_needs_decision_count(
    files: JobFiles,
    st: Optional[dict[str, Any]] = None,
    full: Optional[dict[str, Any]] = None,
) -> int:
    """Count non-empty `needs_decision` items from full_result.json (matching attempt) or status.brief."""
    status_data = st if st is not None else read_status(files)
    cur_att = int(status_data.get("attempt") or 1)
    full_d = full if isinstance(full, dict) else read_json(files.full_result, default=None)
    if isinstance(full_d, dict) and int(full_d.get("attempt") or 1) == cur_att:
        rep = full_d.get("report")
        if isinstance(rep, dict) and isinstance(rep.get("needs_decision"), list):
            return sum(1 for x in rep["needs_decision"] if isinstance(x, str) and x.strip())
    brief = status_data.get("brief")
    if isinstance(brief, dict):
        nd = brief.get("needs_decision")
        if isinstance(nd, int) and not isinstance(nd, bool):
            return max(0, nd)
    return 0


def unverdicted_blocking_flag_count(
    files: JobFiles,
    st: Optional[dict[str, Any]] = None,
    full: Optional[dict[str, Any]] = None,
) -> int:
    """Count blocking verification flags on the current attempt that have NOT been marked `fp`."""
    from .verify import extract_flag_details

    status_data = st if st is not None else read_status(files)
    cur_att = int(status_data.get("attempt") or 1)
    full_d = full if isinstance(full, dict) else read_json(files.full_result, default=None)
    ver = None
    if isinstance(full_d, dict) and int(full_d.get("attempt") or 1) == cur_att:
        ver = full_d.get("verification")
    if isinstance(ver, dict):
        verdicts = read_flag_verdicts(files)
        fp_codes = {
            c for c, rec in verdicts.items()
            if isinstance(rec, dict) and str(rec.get("verdict") or "").lower() == "fp"
        }
        details = extract_flag_details(ver)
        if details:
            return sum(1 for d in details if d.get("severity") == "blocking" and d.get("code") not in fp_codes)
        fb = ver.get("flags_blocking")
        if isinstance(fb, int) and not isinstance(fb, bool):
            return max(0, fb)
        return 0
    brief = status_data.get("brief")
    if isinstance(brief, dict):
        fb = brief.get("flags_blocking")
        if isinstance(fb, int) and not isinstance(fb, bool):
            return max(0, fb)
    return 0


def is_clean_success(
    files: JobFiles,
    st: Optional[dict[str, Any]] = None,
    full: Optional[dict[str, Any]] = None,
) -> bool:
    """Single source-of-truth predicate for clean completion (refuses `continue`, triggers auto-resolution).

    True iff terminal `SUCCESS`, `report.outcome == 'success'`, empty `needs_decision`, and zero
    unverdicted blocking verification flags.
    """
    status_data = st if st is not None else read_status(files)
    if status_data.get("status") != JobStatus.SUCCESS.value:
        return False
    cur_att = int(status_data.get("attempt") or 1)
    full_d = full if isinstance(full, dict) else read_json(files.full_result, default=None)
    full_match = full_d if (isinstance(full_d, dict) and int(full_d.get("attempt") or 1) == cur_att) else None
    outcome: Optional[str] = None
    if full_match is not None and isinstance(full_match.get("report"), dict):
        raw_out = full_match["report"].get("outcome")
        if isinstance(raw_out, str) and raw_out.strip():
            outcome = raw_out.strip().lower()
    if outcome is None:
        outcome = report_outcome_for(files, status_data)
    if outcome != "success":
        return False
    if job_needs_decision_count(files, status_data, full_match) > 0:
        return False
    if unverdicted_blocking_flag_count(files, status_data, full_match) > 0:
        return False
    return True


def resolve_job_conversation_id(
    files: JobFiles,
    st: Optional[dict[str, Any]] = None,
    full: Optional[dict[str, Any]] = None,
) -> Optional[str]:
    """Find THIS job's known `agy` conversation_id from status, full_result, park_state, or stream.ndjson.

    Never falls back to `resumed_conversation_id` or `sessions.json` (if this job itself never emitted
    a conversation_id, its brief never entered any conversation).
    """
    status_data = st if isinstance(st, dict) else read_status(files)
    for src in (status_data, full if isinstance(full, dict) else read_json(files.full_result, default=None)):
        if isinstance(src, dict):
            conv = src.get("conversation_id")
            if isinstance(conv, str) and conv.strip():
                return conv.strip()
    pstate = read_json(files.park_state, default=None)
    if isinstance(pstate, dict):
        conv = pstate.get("conversation_id")
        if isinstance(conv, str) and conv.strip():
            return conv.strip()
        tr = pstate.get("tracker")
        if isinstance(tr, dict):
            tconv = tr.get("conversation_id")
            if isinstance(tconv, str) and tconv.strip():
                return tconv.strip()
    if files.stream.is_file():
        import json as _json

        found: Optional[str] = None
        try:
            with open(files.stream, encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    if "conversation_id" not in line:
                        continue
                    try:
                        ev = _json.loads(line)
                    except ValueError:
                        continue
                    if not isinstance(ev, dict):
                        continue
                    cand = ev.get("conversation_id")
                    if not cand and isinstance(ev.get("result"), dict):
                        cand = ev["result"].get("conversation_id")
                    if not cand and isinstance(ev.get("step_update"), dict):
                        cand = ev["step_update"].get("conversation_id")
                    if isinstance(cand, str) and cand.strip():
                        found = cand.strip()
        except OSError:
            pass
        if found:
            return found
    return None


def read_known_good_version(path: Path) -> Optional[dict[str, Any]]:
    data = read_json(path, default=None)
    if isinstance(data, dict) and isinstance(data.get("version"), str) and data["version"].strip():
        return data
    return None


def agy_version_warning(known_good_path: Path, current_version: Optional[str]) -> Optional[str]:
    if not current_version or not current_version.strip():
        return None
    kg = read_known_good_version(known_good_path)
    if kg is None:
        return None
    prev = kg["version"].strip()
    cur = current_version.strip()
    if prev != cur:
        return (
            f"agy changed from {prev} to {cur} since the last verified job; "
            "run a small read-only smoke job before trusting results"
        )
    return None


def runner_alive(files: JobFiles) -> bool:
    return is_lock_held_elsewhere(files.runner_lock)


RUNNER_START_GRACE_S = 60.0


def has_active_park_state(files: JobFiles, *, expected_attempt: Optional[int] = None) -> bool:
    """True if `<job_dir>/park_state.json` exists, records `active: true`, and matches `expected_attempt`."""
    data = read_json(files.park_state, default=None)
    if not (isinstance(data, dict) and data.get("active") is True):
        return False
    if expected_attempt is not None:
        raw_att = data.get("attempt")
        if isinstance(raw_att, int) and not isinstance(raw_att, bool) and raw_att != int(expected_attempt):
            return False
    return True


def job_effectively_parked(
    files: JobFiles,
    st: Optional[dict[str, Any]] = None,
    *,
    runner_is_alive: Optional[bool] = None,
) -> bool:
    """True when a non-terminal job is PARKED.

    Consults `park_state.json` ONLY when `status == 'RUNNING'` and the runner is dead (the narrow
    2-write crash window between writing `park_state.json` and updating `status.json` to `PARKED`),
    so a live RUNNING turn can never be masked as PARKED by a lingering or stray `park_state.json`.
    """
    status_data = st if st is not None else read_status(files)
    status = status_data.get("status")
    if is_terminal_value(status):
        return False
    if status == JobStatus.PARKED.value:
        return True
    if status == JobStatus.RUNNING.value:
        alive = runner_alive(files) if runner_is_alive is None else bool(runner_is_alive)
        if not alive:
            cur_att = int(status_data.get("attempt") or 1)
            return has_active_park_state(files, expected_attempt=cur_att)
    return False


def job_still_pending(files: JobFiles) -> bool:
    """True while a job may still run: not terminal and its runner is alive, starting, or awaiting PARKED recovery."""
    st = read_status(files)
    if is_terminal_value(st.get("status")):
        return False
    if runner_alive(files):
        return True
    cur_att = int(st.get("attempt") or 1)
    if job_effectively_parked(files, st, runner_is_alive=False):
        if files.cancel.exists():
            return False
        # A dead PARKED job with no active park_state.json can never recover (at-most-once guard);
        # don't block FIFO successors indefinitely while waiting for `recover` to mark it FAILED.
        return has_active_park_state(files, expected_attempt=cur_att)
    if st.get("runner_started_at"):
        return False  # runner started and is gone: dead
    queued_at = float(st.get("reopened_at") or st.get("created_at") or 0)
    return time.time() - queued_at < RUNNER_START_GRACE_S


# ---- per-session FIFO queue: <locks_dir>/queues/<slug>/<created_ns>_<job_id>.json -----------------

def session_slug(key: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_", key)[:60]
    return f"{safe}_{hashlib.sha1(key.encode('utf-8')).hexdigest()[:8]}"


def session_queue_entry(locks_dir: Path, key: str, created_ns: int, job_id: str) -> Path:
    return Path(locks_dir) / "queues" / session_slug(key) / f"{created_ns:020d}_{job_id}.json"


def pending_predecessor(entry: Path) -> Optional[str]:
    """Job id of an earlier, still pending job in the same session queue (None if it is our turn).

    Skips and cleans up any leftover older queue entry belonging to the same `job_id` so a continued
    job can never deadlock waiting on itself.
    """
    my_data = read_json(entry, default=None)
    my_jid = str(my_data.get("job_id")).strip() if isinstance(my_data, dict) and my_data.get("job_id") else None
    if not my_jid:
        parts = entry.stem.split("_", 1)
        if len(parts) == 2 and parts[1]:
            my_jid = parts[1]
    for p in sorted(entry.parent.glob("*.json")):
        if p.name >= entry.name:
            break
        data = read_json(p) or {}
        cand_jid = str(data.get("job_id") or "").strip()
        if my_jid and (cand_jid == my_jid or p.stem.endswith(f"_{my_jid}")):
            try:
                p.unlink()
            except OSError:
                pass
            continue
        jd = data.get("job_dir")
        if jd and job_still_pending(JobFiles(Path(jd))):
            return str(cand_jid or p.stem)
    return None
