"""Cross-process persistence of logical session_key -> agy conversation_id."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Optional

from .fsutil import FileLock, atomic_write_json, read_json
from .jobstore import utc_timestamp


class SessionStore:
    """sessions.json guarded by an OS file lock (the MCP server and runners both write it)."""

    def __init__(self, state_file: Path, lock_file: Path) -> None:
        self._state_file = state_file
        self._lock_file = lock_file

    def _read(self) -> dict[str, dict[str, Any]]:
        data = read_json(self._state_file, default={})
        return data if isinstance(data, dict) else {}

    def get(self, session_key: Optional[str]) -> Optional[dict[str, Any]]:
        if not session_key:
            return None
        entry = self._read().get(session_key)
        return entry if isinstance(entry, dict) else None

    def get_conversation_id(self, session_key: Optional[str]) -> Optional[str]:
        entry = self.get(session_key)
        conv = (entry or {}).get("conversation_id")
        return str(conv) if conv else None

    def upsert(self, session_key: str, conversation_id: str, model: str, workspace_dir: str,
               job_id: str, last_status: str, expected_conversation_id: Optional[str] = None,
               *, increment_turn: bool = True, expected_last_job_id: Optional[str] = None
               ) -> Optional[dict[str, Any]]:
        """Record the turn, but only if the mapping still points where the turn started from
        (expected_conversation_id; None = no entry). A reset during the turn therefore sticks.

        Pass `increment_turn=False` when updating `last_status` for an already-recorded turn (e.g.
        a PARKED job transitioning to its terminal status). Pass `expected_last_job_id` to also
        guard against updating an entry already superseded by another job.
        """
        with FileLock(self._lock_file):
            data = self._read()
            prev = data.get(session_key) if isinstance(data.get(session_key), dict) else {}
            if (prev.get("conversation_id") or None) != (expected_conversation_id or None):
                return None
            if expected_last_job_id is not None and prev.get("last_job_id") != expected_last_job_id:
                return None
            same_conv = prev.get("conversation_id") == conversation_id
            prev_turns = int(prev.get("turns", 0)) if (same_conv and prev) else 0
            if increment_turn:
                turns = prev_turns + 1 if (same_conv or not prev) else 1
            else:
                turns = max(1, prev_turns)
            record = {
                "conversation_id": conversation_id,
                "model": model,
                "workspace_dir": workspace_dir,
                "turns": turns,
                "last_job_id": job_id,
                "last_status": last_status,
                "updated_at": utc_timestamp(),
            }
            data[session_key] = record
            atomic_write_json(self._state_file, data)
            return record

    def reset(self, session_key: str) -> Optional[dict[str, Any]]:
        with FileLock(self._lock_file):
            data = self._read()
            removed = data.pop(session_key, None)
            if removed is not None:
                atomic_write_json(self._state_file, data)
            return removed

    def list_all(self) -> dict[str, dict[str, Any]]:
        return self._read()
