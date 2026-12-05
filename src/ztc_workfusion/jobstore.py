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
  full_result.json  final payload (report or error), never truncated
  resolution.json   written when a failed terminal job is resolved or superseded

<state_dir>/jobs/<job_id>.json maps a job id to its directory so the server, a restarted server
and the CLI can all find it.
"""

from __future__ import annotations

import hashlib
import re
import time
import uuid
from pathlib import Path
from typing import Any, Optional

from .fsutil import atomic_create_json_if_absent, atomic_write_json, is_lock_held_elsewhere, read_json
from .models import JobStatus, is_terminal_value

JOB_ID_RE = re.compile(r"^wf_\d{8}_\d{6}_[0-9a-f]{6}$")
RESOLUTION_ACTORS = frozenset({"coordinator", "user", "auto"})
FAILED_REPORT_OUTCOMES = frozenset({"failed", "blocked"})
SUCCEEDED_REPORT_OUTCOMES = frozenset({"success", "partial"})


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
    full_result = property(lambda self: self.dir / "full_result.json")
    resolution = property(lambda self: self.dir / "resolution.json")


class JobStore:
    def __init__(self, index_dir: Path) -> None:
        self.index_dir = Path(index_dir)

    def register(self, job_id: str, job_dir: Path, title: str) -> None:
        atomic_write_json(self.index_dir / f"{job_id}.json",
                          {"job_id": job_id, "job_dir": str(job_dir), "title": title,
                           "created_at": utc_timestamp()})

    def job_dir(self, job_id: str) -> Optional[Path]:
        if not JOB_ID_RE.match(job_id or ""):
            return None
        entry = read_json(self.index_dir / f"{job_id}.json")
        if not isinstance(entry, dict) or not entry.get("job_dir"):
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


def read_resolution(files: JobFiles) -> Optional[dict[str, Any]]:
    data = read_json(files.resolution, default=None)
    return data if isinstance(data, dict) else None


def write_resolution(
    files: JobFiles,
    *,
    by: str,
    note: str = "",
    superseded_by: Optional[str] = None,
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
    if overwrite:
        atomic_write_json(files.resolution, record)
        return record
    return record if atomic_create_json_if_absent(files.resolution, record) else None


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


def job_still_pending(files: JobFiles) -> bool:
    """True while a job may still run: not terminal and its runner is alive or still starting."""
    st = read_status(files)
    if is_terminal_value(st.get("status")):
        return False
    if runner_alive(files):
        return True
    if st.get("runner_started_at"):
        return False  # runner started and is gone: dead
    return time.time() - float(st.get("created_at") or 0) < RUNNER_START_GRACE_S


# ---- per-session FIFO queue: <locks_dir>/queues/<slug>/<created_ns>_<job_id>.json -----------------

def session_slug(key: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_", key)[:60]
    return f"{safe}_{hashlib.sha1(key.encode('utf-8')).hexdigest()[:8]}"


def session_queue_entry(locks_dir: Path, key: str, created_ns: int, job_id: str) -> Path:
    return Path(locks_dir) / "queues" / session_slug(key) / f"{created_ns:020d}_{job_id}.json"


def pending_predecessor(entry: Path) -> Optional[str]:
    """Job id of an earlier, still pending job in the same session queue (None if it is our turn)."""
    for p in sorted(entry.parent.glob("*.json")):
        if p.name >= entry.name:
            break
        data = read_json(p) or {}
        jd = data.get("job_dir")
        if jd and job_still_pending(JobFiles(Path(jd))):
            return str(data.get("job_id") or p.stem)
    return None
