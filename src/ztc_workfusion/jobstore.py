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

from .fsutil import atomic_write_json, is_lock_held_elsewhere, read_json
from .models import is_terminal_value

JOB_ID_RE = re.compile(r"^wf_\d{8}_\d{6}_[0-9a-f]{6}$")


def new_job_id() -> str:
    return f"wf_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"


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


class JobStore:
    def __init__(self, index_dir: Path) -> None:
        self.index_dir = Path(index_dir)

    def register(self, job_id: str, job_dir: Path, title: str) -> None:
        atomic_write_json(self.index_dir / f"{job_id}.json",
                          {"job_id": job_id, "job_dir": str(job_dir), "title": title,
                           "created_at": time.strftime("%Y-%m-%d %H:%M:%S")})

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


def read_status(files: JobFiles) -> dict[str, Any]:
    data = read_json(files.status, default={})
    return data if isinstance(data, dict) else {}


def write_status(files: JobFiles, data: dict[str, Any]) -> None:
    atomic_write_json(files.status, data)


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
