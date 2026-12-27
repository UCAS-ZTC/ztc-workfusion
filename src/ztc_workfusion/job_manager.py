"""Server-side job API: submit (spawn a detached runner), poll/wait, cancel, list, sessions, health.

All job state is on disk (see jobstore.py), so this class is stateless apart from caches; a restarted
MCP server or the CLI sees exactly the same jobs.
"""

from __future__ import annotations

import asyncio
import datetime
import hashlib
import inspect
import json
import logging
import math
import os
import re
import shlex
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

import ztc_workfusion
from . import claude_origin
from .agy_runner import build_clean_worker_env, build_prompt_document, normalize_fuse_mode, probe_agy_version
from .codex_runner import codex_version_tuple, probe_codex_login, probe_codex_version
from .engines import (ENGINE_AGY, ENGINE_CODEX, ENGINE_GEMINI_WEB, MIN_CODEX_VERSION, RECOMMENDED_CODEX_MODEL,
                      normalize_attempts, status_models)
from .gemini_web_runner import ensure_gemini_web_backend, probe_gemini_web_health
from .brief_templates import expand_brief_template
from .colab import (
    _GOOGLE_TOKEN_RE,
    _INI_SECRET_LINE_RE,
    _REDACT_RE,
    colab_cli_available,
    colab_status_summary,
    freeze_policy_on_submit,
    job_cu_spent,
    job_has_active_runtimes,
    policy_to_runtime_dict,
    reap_job_runtimes,
    redact_secrets,
    reopen_job_colab_lease,
    touch_job_runtimes_activity,
)
from .colab_rclone import check_data_drive_health
from .colab_relay import _is_reparse_point_win
from .config import (DEFAULT_COLAB_BUDGET_CU, DEFAULT_PRIORITY, FUSE_MIN_TIMEOUT_S, LOCAL_ENV_STATE,
                     MAX_STALL_MINUTES, MIN_STALL_MINUTES, PACKAGE_ROOT, WorkfusionConfig,
                     clamp_stall_minutes, normalize_priority, normalize_priority_safe,
                     read_mcp_timeout, validate_colab_budget_cu)
from .diagnostics import DEFAULT_DIAG_MAX_BYTES, bound_diagnostics
from .digest import (ALL_SCOPE_KEY, DEFAULT_DIGEST_MAX_BYTES, build_active_item,
                     build_finished_item, build_parked_item, digest_bucket_key, digest_fallback_note,
                     digest_scope_label, is_job_seen, job_matches_session, mark_digest_seen,
                     read_digest_seen, read_digest_seen_attempts, read_digest_watermarks,
                     render_digest)
from .fsutil import FileLock, atomic_write_json, read_json
from .gpu_status import gpu_status_summary, poll_once_if_stale
from .guardrails import load_rules
from .scope import find_scope_overlaps, normalize_write_scope, parse_scope_entry
from .jobstore import (JOB_ID_RE, MAX_CONTINUE_MESSAGE_CHARS, MAX_CONTINUE_MESSAGE_FILE_BYTES,
                       RUNNER_START_GRACE_S, SUPERVISOR_ACTIONS, JobFiles, JobStore,
                       agy_version_warning, append_supervisor_decision, is_clean_success,
                       is_failed_terminal_job, job_effectively_parked, new_job_id,
                       pending_predecessor, read_flag_verdicts, read_resolution, read_status,
                       record_flag_verdict, report_outcome_for, resolve_job_conversation_id,
                       runner_alive, session_queue_entry, session_slug, utc_timestamp,
                       write_resolution, write_status)
from .models import JobStatus, is_terminal_value
from .notes_inbox import (accept_inbox_notes, count_inbox_notes, inbox_path, list_inbox_notes,
                          reject_inbox_notes)
from .park import (MAX_RECOVER_ATTEMPTS, RECOVER_THROTTLE_S, compact_parked_row,
                   count_park_progress, normalize_park_policy, summarize_wait_for)
from .process_utils import kill_if_same, kill_process_tree, truncate_json_payload, utf8_size
from .quota import _EMAIL_RE, build_continue_document, format_quota_summary, redact_emails
from .runner import (_all_queue_entries, _build_status_parked, _finalize_attempts_list,
                     _remove_continue_state, _remove_park_state, _valid_continue_state,
                     _valid_park_state_snapshot, result_brief, write_full_result)
from .server_registry import (OUTDATED_SERVER_HINT, is_version_older,
                              list_servers as list_server_heartbeats,
                              outdated_hint_for_host)
from .session_store import SessionStore
from .verify import (FLAG_SEVERITIES, KNOWN_FLAG_CODES, extract_flag_details, load_evidence,
                     merge_offline_reverify, merge_remote_reverify, number_evidence, verify_report)
from .workstreams import (DEFAULT_WORKSTREAMS_MAX_BYTES, DEFAULT_WORKSTREAMS_SINCE_DAYS,
                          filter_workstreams_by_age, format_workstreams_overview,
                          load_all_workstreams, read_workstream_detail, rebuild_all_workstreams,
                          update_workstream)

_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_WIN_RESERVED_DEVICE_RE = re.compile(r"^(?:CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(?:\.|$)", re.IGNORECASE)

_ARTIFACT_KEY_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bsk-(?:ant-[A-Za-z0-9_-]{8,}|proj-[A-Za-z0-9_-]{8,}|[A-Za-z0-9_-]{16,})"), "REDACTED"),
    (re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b"), "REDACTED"),
    (re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"), "REDACTED"),
    (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "REDACTED"),
    (re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b"), "REDACTED"),
    (
        re.compile(
            r"(?i)(\b[A-Z0-9_]*(?:API_KEY|ACCESS_KEY|SECRET_KEY|AUTH_TOKEN|PRIVATE_TOKEN)\s*[:=]\s*['\"]?)"
            r"([^\s'\"`,;]{8,})"
        ),
        r"\1REDACTED",
    ),
)


def _ps_quote(value: str) -> str:
    """PowerShell single-quoted string literal (prevents $var and backtick expansion)."""
    return "'" + str(value).replace("'", "''") + "'"


def _redact_artifact_text(text: str) -> str:
    """Redact emails, OAuth/Colab tokens, and common API key prefixes in read_artifact output."""
    out = redact_secrets(redact_emails(text))
    for rx, repl in _ARTIFACT_KEY_PATTERNS:
        out = rx.sub(repl, out)
    return out


_ARTIFACT_REDACT_CTX_BYTES = 128


def _redact_artifact_window(prefix: str, body: str, suffix: str) -> str:
    """Redact secrets in `body`, including any secret straddling a pagination boundary into `prefix`/`suffix`."""
    if not body:
        return ""
    if not prefix and not suffix:
        return _redact_artifact_text(body)
    full = prefix + body + suffix
    b0 = len(prefix)
    b1 = b0 + len(body)
    spans: list[tuple[int, int]] = []

    def _collect(rx: re.Pattern[str], *, secret_after_last_group: bool = False, secret_group: Optional[int] = None) -> None:
        for m in rx.finditer(full):
            if secret_group is not None and m.lastindex and m.lastindex >= secret_group:
                ms, me = m.span(secret_group)
            elif secret_after_last_group and m.lastindex:
                ms, me = m.end(m.lastindex), m.end()
            else:
                ms, me = m.span()
            if me <= b0 or ms >= b1:
                continue
            # Only pre-mask matches that straddle the chunk boundary; interior matches are handled cleanly below.
            if ms < b0 or me > b1:
                cs = max(0, ms - b0)
                ce = min(len(body), me - b0)
                if ce > cs:
                    spans.append((cs, ce))

    _collect(_EMAIL_RE)
    _collect(_GOOGLE_TOKEN_RE)
    _collect(_INI_SECRET_LINE_RE, secret_after_last_group=True)
    _collect(_REDACT_RE, secret_after_last_group=True)
    for rx, repl in _ARTIFACT_KEY_PATTERNS:
        _collect(rx, secret_group=2 if r"\1" in repl else None)

    masked_body = body
    if spans:
        spans.sort()
        merged: list[tuple[int, int]] = []
        for s, e in spans:
            if merged and s <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], e))
            else:
                merged.append((s, e))
        parts: list[str] = []
        pos = 0
        for s, e in merged:
            parts.append(body[pos:s])
            parts.append("REDACTED")
            pos = e
        parts.append(body[pos:])
        masked_body = "".join(parts)
    return _redact_artifact_text(masked_body)


def _align_utf8_slice(
    raw: bytes,
    *,
    trim_leading: bool,
    trim_trailing: bool,
) -> tuple[bytes, int]:
    """Trim incomplete UTF-8 sequences at chunk boundaries without advancing past split characters.

    Returns `(aligned_bytes, leading_bytes_skipped)`. Guarantees non-empty return whenever `raw` is
    non-empty so paginated readers can never stall in an infinite loop.
    """
    if not raw:
        return raw, 0
    lead_skip = 0
    if trim_leading:
        # Advance past up to 3 leading UTF-8 continuation bytes (0x80..0xBF).
        max_lead = min(3, len(raw))
        while lead_skip < max_lead and (raw[lead_skip] & 0xC0) == 0x80:
            lead_skip += 1
    buf = raw[lead_skip:]
    if trim_trailing and buf:
        # Inspect up to the last 3 bytes for a truncated multi-byte UTF-8 sequence.
        n = len(buf)
        n_cont = 0
        while n_cont < 3 and n_cont < n and (buf[n - 1 - n_cont] & 0xC0) == 0x80:
            n_cont += 1
        lead_idx = n - 1 - n_cont
        if lead_idx >= 0:
            lb = buf[lead_idx]
            expected_len = 0
            if 0xC2 <= lb <= 0xDF:
                expected_len = 2
            elif 0xE0 <= lb <= 0xEF:
                expected_len = 3
            elif 0xF0 <= lb <= 0xF4:
                expected_len = 4
            if expected_len > 0 and (n - lead_idx) < expected_len:
                buf = buf[:lead_idx]
    if not buf:
        return raw, 0
    return buf, lead_skip


def _spec_rt(spec: Any) -> Optional[dict[str, Any]]:
    rt = spec.get("runtime") if isinstance(spec, dict) else None
    return rt if isinstance(rt, dict) else None


def _path_is_within(path: Path, root: Path) -> bool:
    try:
        p = path.resolve()
        r = root.resolve()
        if os.name == "nt":
            ps = os.path.normcase(str(p))
            rs = os.path.normcase(str(r))
            return ps == rs or ps.startswith(rs.rstrip("\\/") + os.sep)
        return p.is_relative_to(r)
    except OSError:
        return False


def _read_continue_message(
    *,
    message: Optional[str],
    message_file: Optional[str],
    workspace_dir: Path,
    job_dir: Path,
    restrict_message_file: bool = False,
) -> tuple[str, str, int]:
    """Validate and read a `continue` message (inline <= 16,000 chars OR UTF-8 file <= 128 KiB).

    Returns `(text, sha256_prefix_16, char_len)`. Raises `ValueError` on invalid input.
    """
    has_msg = message is not None and (not isinstance(message, str) or bool(message.strip()))
    has_file = message_file is not None and (not isinstance(message_file, str) or bool(message_file.strip()))
    if has_msg and has_file:
        raise ValueError("Provide either 'message' or 'message_file' for action='continue', not both.")
    if not has_msg and not has_file:
        raise ValueError("action='continue' requires a non-empty 'message' or 'message_file'.")
    if has_msg:
        if not isinstance(message, str):
            raise ValueError("message must be a string.")
        if "\x00" in message:
            raise ValueError("message must not contain NUL bytes.")
        text = message.strip()
        if not text:
            raise ValueError("message must be non-empty.")
        if len(text) > MAX_CONTINUE_MESSAGE_CHARS:
            raise ValueError(
                f"Inline continue message is {len(text)} chars (limit {MAX_CONTINUE_MESSAGE_CHARS}); "
                f"pass a UTF-8 file via message_file (up to {MAX_CONTINUE_MESSAGE_FILE_BYTES // 1024} KiB)."
            )
        sha = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
        return text, sha, len(text)

    assert message_file is not None
    if not isinstance(message_file, str):
        raise ValueError("message_file must be a path string.")
    raw_path = message_file.strip()
    if not raw_path or "\x00" in raw_path:
        raise ValueError("message_file must be a valid non-empty path without NUL bytes.")
    if raw_path.startswith("\\\\") or raw_path.startswith("//"):
        raise ValueError("message_file cannot be a UNC or Windows device path.")
    p = Path(raw_path).expanduser()
    if not p.is_absolute():
        p = workspace_dir / p
    for part in p.parts:
        if _WIN_RESERVED_DEVICE_RE.match(part):
            raise ValueError(f"message_file contains a reserved device name: {part!r}.")
    try:
        resolved = p.resolve()
    except OSError as exc:
        raise ValueError(f"Could not resolve message_file {raw_path!r}: {exc}") from exc
    if _WIN_RESERVED_DEVICE_RE.match(resolved.name):
        raise ValueError(f"message_file resolves to a reserved device name: {resolved.name!r}.")
    if restrict_message_file and not (
        _path_is_within(resolved, workspace_dir) or _path_is_within(resolved, job_dir)
    ):
        raise ValueError(
            "message_file must be located inside the job's workspace_dir or job_dir when called via MCP."
        )
    if not resolved.exists() or not resolved.is_file():
        raise ValueError(f"message_file does not exist or is not a regular file: '{resolved}'.")
    try:
        with open(resolved, "rb") as fh:
            raw_bytes = fh.read(MAX_CONTINUE_MESSAGE_FILE_BYTES + 1)
    except OSError as exc:
        raise ValueError(f"Could not read message_file '{resolved}': {exc}") from exc
    if len(raw_bytes) > MAX_CONTINUE_MESSAGE_FILE_BYTES:
        raise ValueError(
            f"message_file exceeds the {MAX_CONTINUE_MESSAGE_FILE_BYTES // 1024} KiB limit "
            f"({MAX_CONTINUE_MESSAGE_FILE_BYTES} bytes)."
        )
    try:
        decoded = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"message_file is not valid UTF-8: {exc}") from exc
    if "\x00" in decoded:
        raise ValueError("message_file must not contain NUL bytes.")
    text = decoded.strip()
    if not text:
        raise ValueError(f"message_file is empty: '{resolved}'.")
    sha = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
    return text, sha, len(text)


def _drain_colab_relay(job_dir: Path) -> None:
    """Remove stale `colab_relay/` files before starting a new continue attempt (best-effort)."""
    relay_dir = job_dir / "colab_relay"
    if not relay_dir.is_dir():
        return
    try:
        shutil.rmtree(relay_dir, ignore_errors=True)
    except OSError:
        pass


def _detect_claude_session_record() -> Optional[dict[str, Any]]:
    """Best-effort snapshot of the calling Claude Code session for job records. Never raises."""
    try:
        info = claude_origin.find_claude_session()
        if not isinstance(info, dict):
            return None
        sid = info.get("session_id")
        if not isinstance(sid, str) or not sid.strip():
            return None
        sid = sid.strip()
        try:
            title = claude_origin.session_title(sid)
        except Exception:  # noqa: BLE001
            title = None
        return {
            "session_id": sid,
            "title": title,
            "pid": info.get("pid"),
            "detected_at": utc_timestamp(),
        }
    except Exception:  # noqa: BLE001
        return None


def _detect_host_origin_record(host_client: str = "auto") -> Optional[dict[str, Any]]:
    """Best-effort snapshot of the calling host session (Claude Code or Codex). Never raises."""
    try:
        info = claude_origin.find_host_origin(host_client=host_client)
        if not isinstance(info, dict):
            return None
        sid = info.get("session_id")
        if not isinstance(sid, str) or not sid.strip():
            return None
        rec = dict(info)
        rec["session_id"] = sid.strip()
        rec["detected_at"] = utc_timestamp()
        return rec
    except Exception:  # noqa: BLE001
        return None


def _probe_claude_session_health() -> Optional[dict[str, Any]]:
    """Best-effort session probe for health_check: `find_claude_session()` fields plus `title`."""
    try:
        info = claude_origin.find_claude_session()
        if not isinstance(info, dict):
            return None
        sid = info.get("session_id")
        if not isinstance(sid, str) or not sid.strip():
            return None
        out = dict(info)
        try:
            out["title"] = claude_origin.session_title(sid.strip())
        except Exception:  # noqa: BLE001
            out["title"] = None
        return out
    except Exception:  # noqa: BLE001
        return None


def _valid_claude_session(value: Any) -> Optional[dict[str, Any]]:
    if isinstance(value, dict):
        sid = value.get("session_id")
        if isinstance(sid, str) and sid.strip():
            return value
    return None


def _clean_version(value: Any) -> Optional[str]:
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


class JobManager:
    def __init__(self, config: WorkfusionConfig) -> None:
        self.config = config
        self.store = JobStore(config.jobs_index_dir)
        self.sessions = SessionStore(config.sessions_file, config.locks_dir / "sessions.lock")
        self._children: list[subprocess.Popen] = []
        self._fuse_cache: tuple[float, Optional[bool]] = (0.0, None)

    # ------------------------------------------------------------------ helpers
    def _resolve_workspace(self, workspace_dir: Optional[str]) -> Path:
        raw = (workspace_dir or "").strip() or (self.config.default_workspace or "")
        if not raw:
            raise ValueError("workspace_dir is required (no ZTC_WF_DEFAULT_WORKSPACE configured).")
        ws = Path(raw).expanduser().resolve()
        if not ws.is_dir():
            raise ValueError(f"workspace_dir does not exist or is not a directory: '{ws}'")
        return ws

    def _files(self, job_id: str) -> Optional[JobFiles]:
        job_dir = self.store.job_dir(job_id)
        return JobFiles(job_dir) if job_dir and job_dir.is_dir() else None

    def _claude_session_for(self, job_id: str, st: dict[str, Any]) -> Optional[dict[str, Any]]:
        cs = _valid_claude_session(st.get("claude_session"))
        if cs is not None:
            return cs
        idx = self.store.read_entry(job_id)
        return _valid_claude_session(idx.get("claude_session")) if idx is not None else None

    def _origin_session_for(self, job_id: str, st: dict[str, Any]) -> Optional[dict[str, Any]]:
        orig = _valid_claude_session(st.get("origin_session"))
        if orig is not None:
            return orig
        idx = self.store.read_entry(job_id)
        return _valid_claude_session(idx.get("origin_session")) if idx is not None else None

    def _host_client_for(self, job_id: str, st: dict[str, Any]) -> Optional[str]:
        hc = st.get("host_client")
        if isinstance(hc, str) and hc.strip():
            return hc.strip().lower()
        idx = self.store.read_entry(job_id)
        if idx is not None:
            ihc = idx.get("host_client")
            if isinstance(ihc, str) and ihc.strip():
                return ihc.strip().lower()
        return None

    def _write_scope_for(self, job_id: str, st: dict[str, Any]) -> Optional[list[str]]:
        ws_val = st.get("write_scope")
        if isinstance(ws_val, list):
            return list(ws_val)
        idx = self.store.read_entry(job_id)
        if idx is not None and isinstance(idx.get("write_scope"), list):
            return list(idx["write_scope"])
        return None

    def _server_version_for(
        self,
        files: JobFiles,
        st: dict[str, Any],
        full: Optional[dict[str, Any]] = None,
    ) -> Optional[str]:
        for src in (full, st):
            if isinstance(src, dict):
                v = _clean_version(src.get("server_version"))
                if v is not None:
                    return v
        sp = read_json(files.spec, default=None)
        if isinstance(sp, dict):
            return _clean_version(sp.get("server_version"))
        return None

    def _find_active_scope_conflicts(
        self, new_scope: list[str], workspace_dir: Path, *, cleanup_orphans: bool = True
    ) -> list[tuple[str, str, str, list[tuple[str, str]]]]:
        """Scan all indexed jobs (across all workspaces) for active QUEUED/RUNNING/PARKED scope overlaps."""
        new_entries = [
            parse_scope_entry(
                s,
                workspace_dir=workspace_dir,
                allowed_hosts=self.config.allowed_ssh_hosts,
                validate_host=False,
            )
            for s in new_scope
        ]
        conflicts: list[tuple[str, str, str, list[tuple[str, str]]]] = []
        for jid in self.store.all_ids():
            idx = self.store.read_entry(jid)
            if idx is None or not idx.get("job_dir"):
                continue
            other_raw = idx.get("write_scope")
            if not isinstance(other_raw, list) or not other_raw:
                continue
            other_dir = Path(idx["job_dir"])
            if not other_dir.is_dir():
                continue
            other_files = JobFiles(other_dir)
            st = read_status(other_files)
            status_val = st.get("status")
            if is_terminal_value(status_val):
                continue
            if cleanup_orphans and not runner_alive(other_files):
                self.snapshot(jid)  # convert dead orphan runner to terminal (preserves recoverable PARKED)
                st = read_status(other_files)
                status_val = st.get("status")
                if is_terminal_value(status_val):
                    continue
            if job_effectively_parked(other_files, st):
                status_val = JobStatus.PARKED.value
            if status_val not in (JobStatus.QUEUED.value, JobStatus.RUNNING.value, JobStatus.PARKED.value):
                continue
            other_entries = []
            for item in other_raw:
                if not isinstance(item, str) or not item.strip():
                    continue
                try:
                    other_entries.append(
                        parse_scope_entry(
                            item,
                            allowed_hosts=self.config.allowed_ssh_hosts,
                            validate_host=False,
                        )
                    )
                except ValueError:
                    continue
            if not other_entries:
                continue
            pairs = find_scope_overlaps(new_entries, other_entries)
            if pairs:
                title = str(st.get("title") or idx.get("title") or "")[:80]
                conflicts.append((jid, str(status_val), title, pairs))
        return conflicts

    def _find_active_jobs_for_session(
        self, session_key: str, *, exclude_job_id: Optional[str] = None, cleanup_orphans: bool = False
    ) -> list[tuple[str, str, str]]:
        """Return `[(job_id, status, title)]` for any non-terminal job with matching `session_key`."""
        hits: list[tuple[str, str, str]] = []
        for jid in self.store.all_ids():
            if exclude_job_id and jid == exclude_job_id:
                continue
            files = self._files(jid)
            if files is None:
                continue
            st = read_status(files)
            if is_terminal_value(st.get("status")):
                continue
            skey = st.get("session_key")
            if skey is None and "session_key" not in st:
                sp = read_json(files.spec, default=None)
                skey = sp.get("session_key") if isinstance(sp, dict) else None
            if skey != session_key:
                continue
            if cleanup_orphans and not runner_alive(files):
                self.snapshot(jid)
                st = read_status(files)
                if is_terminal_value(st.get("status")):
                    continue
            disp = JobStatus.PARKED.value if job_effectively_parked(files, st) else str(st.get("status") or "")
            if not is_terminal_value(disp):
                hits.append((jid, disp, str(st.get("title") or "")[:80]))
        return hits

    def _cleanup_orphan_jobs_before_lock(self, *, session_key: Optional[str], has_scope: bool) -> None:
        """Convert dead non-parked runners to terminal BEFORE acquiring `submit_scope.lock`."""
        for jid in self.store.all_ids():
            idx = self.store.read_entry(jid)
            if idx is None or not idx.get("job_dir"):
                continue
            want = False
            if session_key and idx.get("session_key") == session_key:
                want = True
            if has_scope and isinstance(idx.get("write_scope"), list) and idx["write_scope"]:
                want = True
            if not want:
                continue
            jdir = Path(idx["job_dir"])
            if not jdir.is_dir():
                continue
            jfiles = JobFiles(jdir)
            st = read_status(jfiles)
            if st and not is_terminal_value(st.get("status")) and not runner_alive(jfiles):
                self.snapshot(jid)

    def _find_parked_jobs_for_session(self, session_key: str) -> list[tuple[str, str]]:
        """Return `[(job_id, title)]` for any non-terminal PARKED job with matching `session_key`."""
        hits: list[tuple[str, str]] = []
        for jid in self.store.all_ids():
            files = self._files(jid)
            if files is None:
                continue
            st = read_status(files)
            if is_terminal_value(st.get("status")):
                continue
            skey = st.get("session_key")
            if skey is None and "session_key" not in st:
                sp = read_json(files.spec, default=None)
                skey = sp.get("session_key") if isinstance(sp, dict) else None
            if skey != session_key:
                continue
            if job_effectively_parked(files, st):
                if not runner_alive(files) and files.cancel.exists():
                    self.snapshot(jid)
                    if is_terminal_value(read_status(files).get("status")):
                        continue
                hits.append((jid, str(st.get("title") or "")[:80]))
        return hits

    def _cleanup_job_runtime_files(
        self, files: JobFiles, spec: Optional[dict[str, Any]] = None, st: Optional[dict[str, Any]] = None
    ) -> None:
        _remove_park_state(files)
        _remove_continue_state(files)
        try:
            files.recover_stamp.unlink()
        except OSError:
            pass
        sp = spec if isinstance(spec, dict) else read_json(files.spec, default=None)
        st_obj = st if isinstance(st, dict) else read_status(files)
        if isinstance(sp, dict) and sp.get("session_key") and sp.get("job_id"):
            rt = sp.get("runtime") if isinstance(sp.get("runtime"), dict) else {}
            if not rt.get("locks_dir"):
                sp = dict(sp, runtime=dict(rt, locks_dir=str(self.config.locks_dir)))
            for qentry in _all_queue_entries(sp, st_obj):
                try:
                    qentry.unlink()
                except OSError:
                    pass

    def _update_session_on_external_terminal(
        self,
        files: JobFiles,
        job_id: str,
        new_status: str,
        spec: Optional[dict[str, Any]] = None,
        st: Optional[dict[str, Any]] = None,
    ) -> None:
        """If a parked job already registered itself in sessions.json, update last_status guarded by last_job_id.

        Falls back to `status.json` (`session_upserted` / `conversation_id`) when `park_state.json` was
        already removed (e.g. crash during a resumed turn after parking).
        """
        pstate = read_json(files.park_state, default=None)
        st_data = st if isinstance(st, dict) else read_status(files)
        upserted = (isinstance(pstate, dict) and bool(pstate.get("session_upserted"))) or bool(
            st_data.get("session_upserted")
        )
        if not upserted:
            return
        sp = spec if isinstance(spec, dict) else read_json(files.spec, default=None)
        if not isinstance(sp, dict) or not sp.get("session_key"):
            return
        conv = (
            pstate.get("conversation_id") if isinstance(pstate, dict) and pstate.get("conversation_id")
            else st_data.get("conversation_id")
        )
        if not isinstance(conv, str) or not conv.strip():
            return
        exp_conv = (
            pstate.get("expected_conv") if isinstance(pstate, dict) and pstate.get("expected_conv")
            else st_data.get("expected_conv")
        ) or conv.strip()
        eng_e = (pstate.get("engine") if isinstance(pstate, dict) and pstate.get("engine")
                 else st_data.get("engine"))
        try:
            self.sessions.upsert(
                str(sp["session_key"]),
                conv.strip(),
                str(sp.get("model") or ""),
                str(sp.get("workspace_dir") or ""),
                job_id,
                new_status,
                expected_conversation_id=exp_conv,
                increment_turn=False,
                expected_last_job_id=job_id,
                engine=str(eng_e) if isinstance(eng_e, str) and eng_e else None,
            )
        except (OSError, TimeoutError):
            pass

    def _commit_terminal_locked(
        self,
        files: JobFiles,
        job_id: str,
        build_update: Callable[[dict[str, Any]], Optional[dict[str, Any]]],
    ) -> bool:
        """Out-of-runner terminal status commit guarded by a non-blocking try-lock on `runner.lock`
        and sticky terminal semantics (never overwrites an already terminal job or races a live runner)."""
        rlock = FileLock(files.runner_lock)
        if not rlock.try_acquire():
            return False
        try:
            st = read_status(files)
            if not st or is_terminal_value(st.get("status")):
                return False
            updated = build_update(dict(st))
            if updated is None:
                return False
            updated["parked"] = None
            updated["slot"] = None
            updated["waiting"] = None
            spec = read_json(files.spec, default=None)
            new_status = str(updated.get("status") or JobStatus.FAILED.value)
            self._update_session_on_external_terminal(
                files, job_id, new_status, spec if isinstance(spec, dict) else None, st=st,
            )
            self._commit_terminal(files, job_id, updated)
            self._cleanup_job_runtime_files(files, spec if isinstance(spec, dict) else None)
            return True
        finally:
            rlock.release()

    def _parked_dict_for(self, files: JobFiles, st: dict[str, Any]) -> Optional[dict[str, Any]]:
        raw = st.get("parked")
        if isinstance(raw, dict):
            return dict(raw)
        pstate = read_json(files.park_state, default=None)
        if _valid_park_state_snapshot(pstate):
            assert isinstance(pstate, dict)
            return _build_status_parked(pstate)
        return None

    def _bound_parked_for_payload(self, parked: dict[str, Any], budget: int) -> dict[str, Any]:
        """Shrink `parked.states` / `wait_for` first when many conditions would overflow `max_return_bytes`."""
        copy = dict(parked)
        if utf8_size(copy) <= budget:
            return copy
        done, total = count_park_progress(copy)
        states = copy.get("states") if isinstance(copy.get("states"), dict) else {}
        for cap in (12, 6, 3, 0):
            cand = dict(copy)
            if cap == 0:
                cand["states"] = {}
                cand["states_omitted"] = len(states)
            elif len(states) > cap:
                # Prioritize unmet conditions so the coordinator sees what is still blocking.
                items = sorted(
                    states.items(),
                    key=lambda kv: (1 if isinstance(kv[1], dict) and kv[1].get("done") else 0, kv[0]),
                )
                cand["states"] = dict(items[:cap])
                cand["states_omitted"] = len(states) - cap
            if utf8_size(cand) <= budget:
                return cand
        compact: dict[str, Any] = {
            "since": copy.get("since"),
            "until": copy.get("until"),
            "poll_seconds": copy.get("poll_seconds"),
            "last_check": copy.get("last_check"),
            "park_count": copy.get("park_count"),
            "done": done,
            "total": total,
            "waiting_for": summarize_wait_for(copy.get("wait_for"), states, max_items=4, max_chars=180),
        }
        for qk in ("kind", "reason", "quota_group"):
            if copy.get(qk):
                compact[qk] = copy[qk]
        if copy.get("wake_reason"):
            compact["wake_reason"] = copy["wake_reason"]
        if copy.get("host_errors"):
            compact["host_errors"] = {str(k): str(v)[:100] for k, v in list(copy["host_errors"].items())[:4]}
        return compact

    def _shell_quote_arg(self, value: str, shell: Optional[str] = None) -> str:
        eff_shell = (shell or self.config.resolved_shell()).strip().lower()
        if eff_shell == "pwsh":
            return _ps_quote(value)
        return f'"{value}"'

    def _cli_prefix(self, shell: Optional[str] = None) -> str:
        py = Path(self.config.python_exe).as_posix()
        src = (PACKAGE_ROOT / "src").as_posix()
        eff_shell = (shell or self.config.resolved_shell()).strip().lower()
        if eff_shell == "pwsh":
            return f"$env:PYTHONPATH={_ps_quote(src)}; & {_ps_quote(py)} -m ztc_workfusion.cli"
        return f'PYTHONPATH="{src}" "{py}" -m ztc_workfusion.cli'

    def _next_step_text(self, *, continued: bool = False) -> str:
        if self.config.host_client == "codex":
            return (
                "Wait via wf_poll_task(job_id, wait_seconds=45) (repeat while active) or run wait_command "
                "in PowerShell; inspect complete outputs with wf_read_artifact when finished."
            )
        what = "continued attempt" if continued else "job"
        return (
            f"Run wait_command with Bash run_in_background=true; you are notified with the "
            f"compact result when the {what} ends. Do not poll in a loop."
        )

    def wait_command(
        self,
        job_id: str,
        seen_alert: int = 0,
        return_on_park: bool = False,
        attempt: Optional[int] = None,
    ) -> str:
        sd_q = self._shell_quote_arg(self.config.state_dir.as_posix())
        cmd = f"{self._cli_prefix()} wait {job_id} --state-dir {sd_q}"
        if attempt is not None and int(attempt) > 1:
            cmd += f" --attempt {int(attempt)}"
        if seen_alert > 0:
            cmd += f" --seen-alert {int(seen_alert)}"
        if return_on_park:
            cmd += " --return-on-park"
        return cmd

    def park_hold_until(self, job_id: str) -> Optional[float]:
        """Return the park deadline epoch `until` directly from disk when `job_id` is actively polling
        while PARKED (alive runner, no `wake_reason` latched). Immune to payload truncation in `wait`."""
        files = self._files(job_id)
        if files is None:
            return None
        st = read_status(files)
        if not st or is_terminal_value(st.get("status")):
            return None
        if st.get("status") != JobStatus.PARKED.value or not runner_alive(files):
            return None
        parked = self._parked_dict_for(files, st)
        if not isinstance(parked, dict) or parked.get("wake_reason"):
            return None
        raw_until = parked.get("until")
        if isinstance(raw_until, (int, float)) and not isinstance(raw_until, bool) and math.isfinite(float(raw_until)):
            return float(raw_until)
        return None

    def parked_event_payload(self, job_id: str) -> Optional[dict[str, Any]]:
        """Compact summary payload printed by `ztc-wf wait --return-on-park` (exit code 5)."""
        files = self._files(job_id)
        if files is None:
            return None
        st = read_status(files)
        if not st or not job_effectively_parked(files, st):
            return None
        parked = self._parked_dict_for(files, st) or {}
        alive = runner_alive(files)
        until = parked.get("until")
        remaining_s: Optional[float] = None
        if isinstance(until, (int, float)) and not isinstance(until, bool) and math.isfinite(float(until)):
            remaining_s = round(max(0.0, float(until) - time.time()), 1)
        prefix = self._cli_prefix()
        sd_q = self._shell_quote_arg(self.config.state_dir.as_posix())
        done, total = count_park_progress(parked)
        cur_att = int(st.get("attempt") or 1)
        is_quota_park = parked.get("kind") == "quota"
        psummary = (
            format_quota_summary(parked.get("quota"), reset_at=parked.get("quota_reset_at"))
            if is_quota_park
            else summarize_wait_for(parked.get("wait_for"), parked.get("states"))
        )
        payload: dict[str, Any] = {
            "job_id": job_id,
            "attempt": cur_att,
            "title": st.get("title"),
            "event": "parked",
            "status": JobStatus.PARKED.value,
            "park_count": int(parked.get("park_count") or st.get("park_count") or (0 if is_quota_park else 1)),
            "park_resumes": int(st.get("park_resumes") or 0),
            "done": done,
            "total": total,
            "park_summary": psummary,
            "remaining_seconds": remaining_s,
            "parked": {},
            "unpark_command": (
                f"{prefix} supervise {job_id} --action unpark --note '<reason>' --state-dir {sd_q}"
            ),
            "cancel_command": f"{prefix} cancel {job_id} --reason '<reason>' --state-dir {sd_q}",
            "then_wait": self.wait_command(job_id, attempt=cur_att),
        }
        if is_quota_park:
            payload["kind"] = "quota"
            payload["reason"] = "quota"
        if not alive:
            payload["runner_alive"] = False
            payload["recovery_needed"] = True
            payload["recover_command"] = f"{prefix} recover --state-dir {sd_q}"
        budget = self.config.max_return_bytes
        park_budget = max(256, budget - utf8_size(payload) - 32)
        payload["parked"] = self._bound_parked_for_payload(parked, park_budget)
        if utf8_size(payload) > budget:
            return truncate_json_payload(
                payload, budget,
                protected=("job_id", "event", "status", "park_count", "then_wait", "unpark_command", "cancel_command"),
            )
        return payload

    def supervise_commands(self, job_id: str, alert_id: Optional[int] = None) -> list[str]:
        prefix = self._cli_prefix()
        sd_q = self._shell_quote_arg(self.config.state_dir.as_posix())
        a_flag = f" --alert {int(alert_id)}" if alert_id is not None and alert_id > 0 else ""
        return [
            f"{prefix} supervise {job_id} --action wait{a_flag} --minutes 30 --note '<reason>' --state-dir {sd_q}",
            f"{prefix} supervise {job_id} --action set_stall --minutes 60 --note '<reason>' --state-dir {sd_q}",
            f"{prefix} supervise {job_id} --action nudge{a_flag} --message '<hint>' --note '<reason>' --state-dir {sd_q}",
            f"{prefix} supervise {job_id} --action cancel --note '<reason>' --state-dir {sd_q}",
        ]

    def open_alert_payload(self, job_id: str, seen_alert: int = 0) -> Optional[dict[str, Any]]:
        """Compact alert payload if `job_id` is active and has an OPEN stall_alert with id > seen_alert."""
        files = self._files(job_id)
        if files is None:
            return None
        st = read_status(files)
        if not st or is_terminal_value(st.get("status")) or job_effectively_parked(files, st):
            return None
        alert = st.get("stall_alert")
        if not isinstance(alert, dict) or alert.get("state") != "open":
            return None
        raw_id = alert.get("id")
        if isinstance(raw_id, bool):
            return None
        try:
            aid = int(raw_id)
        except (TypeError, ValueError):
            return None
        if aid <= int(seen_alert):
            return None
        decide_with = self.supervise_commands(job_id, alert_id=aid)
        cur_att = int(st.get("attempt") or 1)
        then_wait = self.wait_command(job_id, seen_alert=aid, attempt=cur_att)
        raw_diag = alert.get("diagnostics") if isinstance(alert.get("diagnostics"), dict) else {}
        payload: dict[str, Any] = {
            "job_id": job_id,
            "attempt": cur_att,
            "title": st.get("title"),
            "event": "stall_alert",
            "alert": {
                "id": aid,
                "state": "open",
                "raised_at": alert.get("raised_at"),
                "last_progress_at": alert.get("last_progress_at"),
                "idle_seconds": alert.get("idle_seconds"),
                "activity": alert.get("activity"),
                "diagnostics": {},
            },
            "decide_with": decide_with,
            "then_wait": then_wait,
        }
        raw_sm = st.get("stall_minutes")
        if isinstance(raw_sm, (int, float)) and not isinstance(raw_sm, bool) and math.isfinite(float(raw_sm)):
            payload["alert"]["stall_minutes"] = float(raw_sm)
        budget = self.config.max_return_bytes
        diag_budget = budget - utf8_size(payload) - 32
        if diag_budget >= 64 and raw_diag:
            payload["alert"]["diagnostics"] = bound_diagnostics(
                raw_diag, max_bytes=min(DEFAULT_DIAG_MAX_BYTES, diag_budget)
            )
        if utf8_size(payload) > budget:
            payload["alert"]["diagnostics"] = {}
        # Trim free-text title/activity before falling back so decide_with/then_wait are never sliced mid-quote.
        for t_cap, a_cap in ((120, 160), (60, 80)):
            if utf8_size(payload) <= budget:
                return payload
            if isinstance(payload.get("title"), str):
                raw_t = payload["title"].encode("utf-8", errors="replace")
                if len(raw_t) > t_cap:
                    payload["title"] = raw_t[:t_cap].decode("utf-8", errors="ignore") + "…"
            act_s = payload["alert"].get("activity")
            if isinstance(act_s, str):
                raw_a = act_s.encode("utf-8", errors="replace")
                if len(raw_a) > a_cap:
                    payload["alert"]["activity"] = raw_a[:a_cap].decode("utf-8", errors="ignore") + "…"
        if utf8_size(payload) > budget:
            return truncate_json_payload(
                payload, budget, protected=("job_id", "event", "alert", "decide_with", "then_wait"),
            )
        return payload

    def _runtime(self) -> dict[str, Any]:
        c = self.config
        return {
            "agy_argv": c.agy_argv(),
            "allowed_models": list(c.allowed_models),
            "schema_path": str(c.schema_path) if c.schema_path else None,
            "settings_path": str(c.agy_settings_path) if c.agy_settings_path else None,
            "sessions_file": str(c.sessions_file),
            "locks_dir": str(c.locks_dir),
            "state_dir": str(c.state_dir),
            "jobs_index_dir": str(c.jobs_index_dir),
            "known_good_file": str(c.known_good_file),
            "agy_mcp_config": str(c.agy_mcp_config),
            "stall_seconds": c.stall_seconds,
            "unattended_seconds": c.unattended_seconds,
            "max_tool_calls": c.max_tool_calls,
            "max_consecutive_failures": c.max_consecutive_failures,
            "max_concurrent_jobs": c.max_concurrent_jobs,
            # Additive extra slots for priority='high' on top of max_concurrent_jobs (v1.0.1+).
            # Back-compat: all specs written prior to v1.0.1 had reserved_slots absent or 0,
            # which has identical meaning (no extra slots) under both semantics.
            "reserved_slots": c.reserved_slots,
            "disable_slash_commands": c.disable_slash_commands,
            "skip_permissions": c.skip_permissions,
            "agy_sandbox_read_only": c.agy_sandbox_read_only,
            "codex_bypass_sandbox": c.codex_bypass_sandbox,
            "gq_root": c.gq_root,
            "verify_remote": c.verify_remote,
            "rules_file": str(c.rules_file) if c.rules_file else None,
            "fuse_mcp_name": c.fuse_mcp_name,
            "max_continues": c.max_continues,
            "agy_404_retries": c.agy_404_retries,
            "quota_poll_seconds": c.quota_poll_seconds,
            "quota_max_hours": c.quota_max_hours,
            "quota_resume_gap_seconds": c.quota_resume_gap_seconds,
            # v1.6 second engine (OpenAI Codex CLI): frozen per job like the agy settings above.
            "codex_argv": c.codex_argv() or [],
            "codex_models": list(c.codex_models),
            "codex_max_concurrent": c.codex_max_concurrent,
            "codex_account_lock": str(c.codex_account_lock),
            # Opt-in third engine (Gemini Web Ultra via gemini-web-bridge).
            "gemini_web_node": c.gemini_web_node,
            "gemini_web_bridge_dir": c.gemini_web_bridge_dir,
            "gemini_web_base_url": c.gemini_web_base_url,
            "gemini_web_codex_bin": c.gemini_web_codex_bin,
            "gemini_web_models": list(c.gemini_web_models),
            "gemini_web_max_concurrent": c.gemini_web_max_concurrent,
            # v1.7 dual-host & deep-engineering policy.
            "host_client": c.host_client,
            "allowed_engines": list(c.allowed_engines),
            "allowed_models": list(c.allowed_models),
            "agy_effort": c.agy_effort,
            "agy_no_server": c.agy_no_server,
            "agy_print_timeout": c.agy_print_timeout,
        }

    def _handover_precheck(self, job_id: str, files: JobFiles, spec: dict[str, Any]) -> Optional[str]:
        """Refusals of a quota-park engine handover that can be decided while the parked runner still runs
        (the same checks run again under the locks after it is stopped). Returns the error text or None."""
        st = read_status(files)
        continues_used = int(st.get("continues") or 0)
        max_cont = int(self.config.max_continues)
        if continues_used >= max_cont:
            return (f"Cannot continue job '{job_id}': reached max continues ({continues_used}/{max_cont}; raise "
                    "ZTC_WF_MAX_CONTINUES or submit a new task). The quota wait goes on.")
        skey = spec.get("session_key")
        if isinstance(skey, str) and skey.strip():
            active_sess = self._find_active_jobs_for_session(skey, exclude_job_id=job_id, cleanup_orphans=False)
            if active_sess:
                desc = ", ".join(f"{ajid} ({ast})" for ajid, ast, _ in active_sess[:4])
                return (f"Cannot continue job '{job_id}': session_key '{skey}' is currently held by active job(s): "
                        f"{desc}. The quota wait goes on.")
        return None

    async def _codex_preflight(self) -> Optional[str]:
        """Problem text when a codex turn cannot start (CLI missing or signed out), else None. Never returns
        the account e-mail (only the parsed yes/no)."""
        argv = self.config.codex_argv()
        if not argv:
            return ("codex CLI not found (install the OpenAI Codex CLI or set ZTC_WF_CODEX); GPT models are "
                    "unavailable")
        login = await asyncio.to_thread(probe_codex_login, argv, 20.0)
        if login.get("logged_in") is False:
            return "codex is not signed in: the user must run `codex login` (ChatGPT account) in a terminal"
        return None

    async def _gemini_web_preflight(self) -> Optional[str]:
        h = await asyncio.to_thread(
            probe_gemini_web_health,
            node_exe=self.config.gemini_web_node,
            bridge_dir=self.config.gemini_web_bridge_dir,
            codex_exe=self.config.gemini_web_codex_bin,
            base_url=self.config.gemini_web_base_url,
            timeout=2.5,
        )
        if not h.get("available"):
            return str(h.get("error") or "gemini_web prerequisites missing")
        if not h.get("backend_reachable"):
            ensured = await asyncio.to_thread(
                ensure_gemini_web_backend,
                base_url=self.config.gemini_web_base_url,
                bridge_dir=self.config.gemini_web_bridge_dir,
                state_dir=self.config.state_dir,
            )
            if not ensured.get("reachable"):
                return str(ensured.get("error") or h.get("error") or "Gemini-Web2API backend unreachable")
        return None

    async def _gemini_web_health(self) -> dict[str, Any]:
        h = await asyncio.to_thread(
            probe_gemini_web_health,
            node_exe=self.config.gemini_web_node,
            bridge_dir=self.config.gemini_web_bridge_dir,
            codex_exe=self.config.gemini_web_codex_bin,
            base_url=self.config.gemini_web_base_url,
            timeout=2.5,
        )
        return {
            "enabled": True,
            "models": list(self.config.gemini_web_models),
            "max_concurrent": self.config.gemini_web_max_concurrent,
            **h,
        }

    def _spawn_runner_for_attempt(self, job_dir: Path, attempt: int = 1) -> bool:
        """Call `_spawn_runner` with `--attempt` when > 1 while staying compatible with 1-arg test monkeypatches."""
        if int(attempt) <= 1:
            return self._spawn_runner(job_dir)
        accepts_attempt = False
        try:
            sig = inspect.signature(self._spawn_runner)
            params = sig.parameters
            accepts_attempt = (
                "attempt" in params
                or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
            )
        except (TypeError, ValueError):
            accepts_attempt = False
        if accepts_attempt:
            return self._spawn_runner(job_dir, attempt=int(attempt))
        return self._spawn_runner(job_dir)

    def _spawn_runner(self, job_dir: Path, *, attempt: Optional[int] = None) -> bool:
        """Start the detached runner; returns False if it could not break away from the host's job object
        (then it dies together with this MCP server process)."""
        env = dict(os.environ)
        env["PYTHONUTF8"] = "1"
        src = str(PACKAGE_ROOT / "src")
        env["PYTHONPATH"] = src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        cmd = [self.config.python_exe, "-m", "ztc_workfusion.runner", str(job_dir)]
        if attempt is not None and int(attempt) >= 1:
            cmd.extend(["--attempt", str(int(attempt))])
        detached = True
        with open(job_dir / "runner_stderr.log", "ab") as err_fh:
            kwargs: dict[str, Any] = {"stdin": subprocess.DEVNULL, "stdout": subprocess.DEVNULL,
                                      "stderr": err_fh, "cwd": str(PACKAGE_ROOT), "env": env, "close_fds": True}
            if os.name == "nt":
                base = subprocess.CREATE_NEW_PROCESS_GROUP | _NO_WINDOW
                # Break away from the MCP host's job object so the runner outlives a server restart.
                try:
                    proc = subprocess.Popen(
                        cmd, creationflags=base | getattr(subprocess, "CREATE_BREAKAWAY_FROM_JOB", 0), **kwargs)
                except OSError as exc:
                    if not self.config.allow_undetached_runner:
                        raise OSError(
                            f"Runner could not break away from the parent Windows Job object "
                            f"(CREATE_BREAKAWAY_FROM_JOB failed: {exc}). Refusing to start an undetached "
                            f"runner that would die on MCP restart; set ZTC_WF_ALLOW_UNDETACHED_RUNNER=1 "
                            f"to explicitly allow fallback."
                        ) from exc
                    logging.getLogger(__name__).warning(
                        "Runner could not break away from parent Windows Job object (%s); falling back "
                        "to undetached launch because ZTC_WF_ALLOW_UNDETACHED_RUNNER is enabled.",
                        exc,
                    )
                    proc = subprocess.Popen(cmd, creationflags=base, **kwargs)
                    detached = False
            else:  # pragma: no cover
                proc = subprocess.Popen(cmd, start_new_session=True, **kwargs)
        self._children = [p for p in self._children if p.poll() is None] + [proc]
        return detached

    # ------------------------------------------------------------------ submit
    async def submit_task(
        self,
        task_title: str,
        task_spec: str,
        workspace_dir: Optional[str] = None,
        model: Optional[str] = None,
        session_key: Optional[str] = None,
        read_only: bool = False,
        ssh_hosts: Optional[list[str]] = None,
        fuse_review: str = "auto",
        fuse_review_focus: Optional[str] = None,
        write_scope: Optional[list[str]] = None,
        allow_scope_overlap: bool = False,
        stall_minutes: Optional[float] = None,
        park_policy: str = "auto",
        replace_parked: bool = False,
        brief_template: Optional[str] = None,
        priority: str = DEFAULT_PRIORITY,
        park_resume_model: Optional[str] = None,
        colab: bool = False,
        colab_budget_cu: float = DEFAULT_COLAB_BUDGET_CU,
        gpu_build: bool = False,
    ) -> dict[str, Any]:
        if os.environ.get("ZTC_WF_JOB_ID", "").strip():
            raise ValueError(
                "Anti-recursion refusal: cannot submit nested ztc-workfusion jobs from inside an active "
                "worker process (ZTC_WF_JOB_ID is set)."
            )
        if not (task_title or "").strip() or not (task_spec or "").strip():
            raise ValueError("task_title and task_spec must be non-empty.")
        chosen_model = self.config.validate_model(model)
        engine = self.config.engine_for(chosen_model)
        chosen_park_resume_model: Optional[str] = None
        if park_resume_model is not None:
            if isinstance(park_resume_model, bool) or not isinstance(park_resume_model, str) or not park_resume_model.strip():
                raise ValueError(
                    f"Unsupported park_resume_model {park_resume_model!r}. ztc-workfusion strictly allows only: "
                    f"{', '.join(self.config.all_models)}."
                )
            chosen_park_resume_model = self.config.validate_model(park_resume_model)
            if self.config.engine_for(chosen_park_resume_model) != engine:
                raise ValueError(
                    f"park_resume_model '{chosen_park_resume_model}' runs on a different engine than model "
                    f"'{chosen_model}'; to move a job to another engine use wf_supervise_task(action='continue', "
                    "model=...)."
                )
        if engine == ENGINE_CODEX:
            cdx_problem = await self._codex_preflight()
            if cdx_problem:
                raise ValueError(cdx_problem)
        elif engine == ENGINE_GEMINI_WEB:
            gwb_problem = await self._gemini_web_preflight()
            if gwb_problem:
                raise ValueError(gwb_problem)
        chosen_priority = normalize_priority(priority, default=DEFAULT_PRIORITY)
        if not isinstance(colab, bool):
            raise ValueError(f"colab must be a boolean, got {colab!r}.")
        colab_enabled = colab
        chosen_colab_budget = (
            validate_colab_budget_cu(colab_budget_cu, default=DEFAULT_COLAB_BUDGET_CU)
            if colab_enabled else None
        )
        if not isinstance(gpu_build, bool):
            raise ValueError(f"gpu_build must be a boolean, got {gpu_build!r}.")
        gpu_build_enabled = gpu_build
        fuse_mode = normalize_fuse_mode(fuse_review)
        policy = normalize_park_policy(park_policy, default="auto")
        hosts = self.config.validate_ssh_hosts(ssh_hosts)
        gpu_build_host: Optional[str] = None
        if gpu_build_enabled:
            target_host = self.config.gpu_build_host
            if target_host not in self.config.allowed_ssh_hosts:
                allowed_txt = ", ".join(self.config.allowed_ssh_hosts) or "(none configured)"
                raise ValueError(
                    f"gpu_build=True requires SSH host '{target_host}' in ZTC_WF_ALLOWED_SSH_HOSTS "
                    f"(allowed: {allowed_txt}). Add it or change ZTC_WF_GPU_BUILD_HOST."
                )
            if ssh_hosts is not None:
                if target_host not in hosts:
                    raise ValueError(
                        f"gpu_build=True requires '{target_host}' in ssh_hosts "
                        "(pass ssh_hosts=None to auto-include it, or omit gpu_build=True for local-only jobs)."
                    )
            elif target_host not in hosts:
                hosts = hosts + (target_host,)
            gpu_build_host = target_host
        gpu_build_script_path = self.config.gpu_build_script
        gpu_build_script_ok = bool(gpu_build_script_path and Path(gpu_build_script_path).is_file())
        ws = self._resolve_workspace(workspace_dir)
        resolved_tmpl = (
            expand_brief_template(
                brief_template,
                task_spec,
                workspace_dir=ws,
                builtin_dir=self.config.briefs_dir,
            )
            if brief_template is not None else None
        )
        tmpl_name = resolved_tmpl.name if resolved_tmpl is not None else None
        key = session_key.strip() if session_key and session_key.strip() else None
        stall_clamp_warn: Optional[str] = None
        if stall_minutes is not None:
            job_stall_minutes = clamp_stall_minutes(stall_minutes)
            raw_sm = float(stall_minutes)
            if raw_sm < float(MIN_STALL_MINUTES) or raw_sm > float(MAX_STALL_MINUTES):
                stall_clamp_warn = (
                    f"stall_minutes={raw_sm:g} clamped to {job_stall_minutes:g} "
                    f"(allowed range: {MIN_STALL_MINUTES}-{MAX_STALL_MINUTES} min)."
                )
            job_stall_seconds = round(job_stall_minutes * 60.0, 3)
        else:
            job_stall_seconds = float(self.config.stall_seconds)
            raw_m = job_stall_seconds / 60.0
            job_stall_minutes = round(raw_m, 2) if raw_m >= 1.0 else round(raw_m, 4)
        norm_scope = normalize_write_scope(
            write_scope,
            read_only=bool(read_only),
            workspace_dir=ws,
            allowed_hosts=self.config.allowed_ssh_hosts,
            job_hosts=hosts,
        )
        for label, path in (("report schema", self.config.schema_path), ("agy settings", self.config.agy_settings_path)):
            if not path.is_file():
                raise ValueError(f"{label} file missing: {path}")
        problem = self._settings_problem()
        if problem:
            raise ValueError(f"agy settings file {self.config.agy_settings_path}: {problem}")

        rules_res = load_rules(self.config.rules_file, ws)
        origin_session = await asyncio.to_thread(_detect_host_origin_record, self.config.host_client)
        if isinstance(origin_session, dict) and origin_session.get("host") == "claude":
            claude_session: Optional[dict[str, Any]] = {
                "session_id": origin_session["session_id"],
                "title": origin_session.get("title"),
                "pid": origin_session.get("pid"),
                "detected_at": origin_session.get("detected_at"),
            }
        elif self.config.host_client == "claude":
            claude_session = await asyncio.to_thread(_detect_claude_session_record)
        else:
            claude_session = None

        replaced_parked_ids: list[str] = []

        def _format_parked_err(parked_hits: list[tuple[str, str]]) -> str:
            desc = ", ".join(f'{pid} ("{ptitle}")' if ptitle else pid for pid, ptitle in parked_hits[:4])
            if len(parked_hits) > 4:
                desc += f" (+{len(parked_hits) - 4} more)"
            return (
                f"session_key '{key}' currently has PARKED job(s): {desc}. "
                "Wait for auto-resume, call wf_supervise_task(action='unpark'), cancel the parked job, "
                "or resubmit with replace_parked=True to cancel the park first."
            )

        def _reserve_and_register() -> tuple[Optional[list[tuple[str, str]]], Optional[tuple[str, JobFiles, dict[str, Any], Optional[Path]]]]:
            with FileLock(self.config.locks_dir / "submit_scope.lock"):
                parked_hits = self._find_parked_jobs_for_session(key) if key else []
                if parked_hits and not replace_parked:
                    raise ValueError(_format_parked_err(parked_hits))
                parked_hit_ids = {pid for pid, _ in parked_hits}
                if norm_scope and not allow_scope_overlap:
                    conflicts = [
                        c for c in self._find_active_scope_conflicts(norm_scope, ws)
                        if c[0] not in parked_hit_ids
                    ]
                    if conflicts:
                        parts: list[str] = []
                        for cjid, cst, ctitle, cpairs in conflicts[:5]:
                            pstr = ", ".join(f"{a} <-> {b}" for a, b in cpairs[:4])
                            if len(cpairs) > 4:
                                pstr += f" (+{len(cpairs) - 4} more)"
                            parts.append(f'{cjid} ({cst}, "{ctitle}"): [{pstr}]')
                        extra_c = f" (+{len(conflicts) - 5} more job(s))" if len(conflicts) > 5 else ""
                        raise ValueError(
                            f"write_scope overlaps with active job(s): {'; '.join(parts)}{extra_c}. "
                            "Wait for them to finish, narrow write_scope, or pass allow_scope_overlap=True."
                        )
                if parked_hits:
                    return parked_hits, None
                jid = new_job_id()
                jfiles = JobFiles(ws / ".workfusion" / "jobs" / jid)
                jfiles.dir.mkdir(parents=True, exist_ok=False)
                (jfiles.dir / "artifacts").mkdir()
                prompt_kwargs: dict[str, Any] = dict(
                    job_id=jid, task_title=task_title, task_spec=task_spec, model=chosen_model,
                    job_dir=jfiles.dir, ssh_hosts=hosts, read_only=read_only,
                    fuse_review=fuse_mode, fuse_review_focus=fuse_review_focus,
                    fuse_mcp_name=self.config.fuse_mcp_name, max_fuse_review_calls=self.config.max_fuse_review_calls,
                    active_guardrails=rules_res.active_names,
                    write_scope=norm_scope,
                    park_policy=policy,
                    gq_enabled=bool(self.config.gq_root),
                    brief_template=tmpl_name,
                    brief_template_override=bool(resolved_tmpl and resolved_tmpl.is_override),
                    task_body_override=resolved_tmpl.expanded if resolved_tmpl is not None else None,
                    host_client=self.config.host_client,
                )
                created_ns = time.time_ns()
                now = round(created_ns / 1e9, 2)
                rt_dict = self._runtime()
                rt_dict["stall_seconds"] = job_stall_seconds
                eff_dww = "results"
                if colab_enabled:
                    from .colab import effective_drive_worker_write
                    rt_colab = policy_to_runtime_dict(self.config)
                    eff_dww = effective_drive_worker_write(
                        rt_colab,
                        rt_colab,
                        self.config,
                        require_spec=True,
                        ambient_env_raw=os.environ.get("ZTC_WF_DRIVE_WORKER_WRITE"),
                    )
                    rt_colab["drive_worker_write"] = eff_dww
                    rt_dict["colab"] = rt_colab
                if colab_enabled:
                    prompt_kwargs.update(
                        colab=True,
                        colab_budget_cu=chosen_colab_budget,
                        colab_daily_cu=self.config.colab_daily_cu,
                        colab_max_runtimes=self.config.colab_max_runtimes,
                        colab_allowed=self.config.colab_allowed,
                        colab_idle_min=self.config.colab_idle_min,
                        colab_cli_prefix=self._cli_prefix(),
                        data_drive_remote=self.config.data_drive_remote,
                        drive_worker_write=eff_dww,
                        state_dir=self.config.state_dir,
                    )
                if gpu_build_enabled:
                    prompt_kwargs.update(
                        gpu_build=True,
                        gpu_build_host=gpu_build_host,
                        gpu_build_root=self.config.gpu_build_root,
                        gpu_build_script=gpu_build_script_path if gpu_build_script_ok else None,
                        gpu_build_jump_fallback=self.config.gpu_build_jump_fallback,
                    )
                jfiles.prompt.write_text(
                    build_prompt_document(**prompt_kwargs),
                    encoding="utf-8", newline="\n",
                )
                jspec: dict[str, Any] = {
                    "job_id": jid, "task_title": task_title.strip(), "model": chosen_model,
                    "engine": engine,
                    "host_client": self.config.host_client,
                    "priority": chosen_priority,
                    "server_version": ztc_workfusion.__version__,
                    "workspace_dir": str(ws), "session_key": key, "read_only": bool(read_only),
                    "ssh_hosts": list(hosts), "fuse_review": fuse_mode,
                    "fuse_review_focus": fuse_review_focus, "created_at": now,
                    "created_ns": created_ns, "claude_session": claude_session,
                    "origin_session": origin_session,
                    "write_scope": norm_scope, "stall_minutes": job_stall_minutes,
                    "park_policy": policy,
                    "park_resume_model": chosen_park_resume_model,
                    "brief_template": tmpl_name,
                    "runtime": rt_dict,
                }
                if colab_enabled:
                    jspec["colab"] = True
                    jspec["colab_budget_cu"] = chosen_colab_budget
                if gpu_build_enabled:
                    jspec["gpu_build"] = True
                    jspec["gpu_build_host"] = gpu_build_host
                    jspec["gpu_build_root"] = self.config.gpu_build_root
                atomic_write_json(jfiles.spec, jspec)
                st_init: dict[str, Any] = {
                    "job_id": jid, "status": JobStatus.QUEUED.value, "title": jspec["task_title"],
                    "attempt": 1, "continues": 0, "attempts": [],
                    "model": chosen_model, "engine": engine, "host_client": self.config.host_client,
                    "priority": chosen_priority,
                    "session_key": key, "read_only": bool(read_only),
                    "created_at": now, "resumes": 0, "claude_session": claude_session,
                    "stall_minutes": job_stall_minutes,
                    "park_policy": policy,
                    "slot": None,
                    "waiting": None,
                    "job_dir": str(jfiles.dir),
                }
                if origin_session is not None:
                    st_init["origin_session"] = origin_session
                if colab_enabled:
                    st_init["colab"] = True
                    st_init["colab_budget_cu"] = chosen_colab_budget
                    st_init["colab_cu_spent"] = 0.0
                if gpu_build_enabled:
                    st_init["gpu_build"] = True
                    st_init["gpu_build_host"] = gpu_build_host
                if tmpl_name is not None:
                    st_init["brief_template"] = tmpl_name
                if chosen_park_resume_model is not None:
                    st_init["park_resume_model"] = chosen_park_resume_model
                if norm_scope is not None:
                    st_init["write_scope"] = list(norm_scope)
                write_status(jfiles, st_init)
                if colab_enabled and chosen_colab_budget is not None:
                    freeze_policy_on_submit(self.config, jid, chosen_colab_budget)
                self.store.register(
                    jid, jfiles.dir, jspec["task_title"],
                    claude_session=claude_session, write_scope=norm_scope, session_key=key,
                    origin_session=origin_session, host_client=self.config.host_client,
                )
                qentry = session_queue_entry(self.config.locks_dir, key, created_ns, jid) if key else None
                if qentry is not None:  # FIFO position among this session's turns
                    atomic_write_json(qentry, {"job_id": jid, "job_dir": str(jfiles.dir)})
                return None, (jid, jfiles, jspec, qentry)

        # Cancel parked job(s) outside `submit_scope.lock` when replace_parked=True, then re-verify under lock.
        reserved: Optional[tuple[str, JobFiles, dict[str, Any], Optional[Path]]] = None
        for _attempt in range(3):
            to_cancel, reserved = await asyncio.to_thread(_reserve_and_register)
            if reserved is not None:
                break
            assert to_cancel is not None
            for pjid, _ in to_cancel:
                await self.cancel_task(pjid, reason=f"replaced_by_new_turn_on_session:{key}")
                if pjid not in replaced_parked_ids:
                    replaced_parked_ids.append(pjid)
        if reserved is None:
            remaining = await asyncio.to_thread(self._find_parked_jobs_for_session, key or "")
            raise ValueError(
                f"Could not replace parked job(s) for session_key '{key}': "
                f"{_format_parked_err(remaining) if remaining else 'concurrent park persisted'}."
            )
        job_id, files, spec, entry = reserved
        try:
            detached = self._spawn_runner(files.dir)
        except OSError as exc:
            err_spawn = f"Failed to spawn detached runner: {exc}"
            self._commit_terminal_locked(
                files,
                job_id,
                lambda cur: {
                    **cur,
                    "status": JobStatus.FAILED.value,
                    "finished_at": round(time.time(), 2),
                    "error": err_spawn,
                },
            )
            raise OSError(err_spawn) from exc

        warnings: list[str] = []
        if stall_clamp_warn:
            warnings.append(stall_clamp_warn)
        if not read_only and norm_scope is None:
            warnings.append(
                "No write_scope declared for this write job; concurrent overlap checks and scope verification are skipped."
            )
        if rules_res.error:
            warnings.append(f"Research guardrails file invalid ({rules_res.path}): {rules_res.error}")
        if not detached:
            warnings.append("Runner could not break away from the MCP host's job object: this job dies if the "
                            "MCP server restarts.")
        if fuse_mode != "off":
            registered = await self._fuse_registered()
            if registered is False:
                warnings.append(f"'{self.config.fuse_mcp_name}' is not registered in agy (`agy mcp list`); "
                                "the agent cannot get an independent review in this job.")
            elif registered:
                limit = self._fuse_timeout()
                if limit is not None and limit < FUSE_MIN_TIMEOUT_S:
                    warnings.append(
                        f"agy cuts '{self.config.fuse_mcp_name}' calls off after {limit} s "
                        f"(timeoutSeconds in {self.config.agy_mcp_config}); an Opus xhigh review takes 5-6 min. "
                        "Run setup/register_ztc_fuse_to_agy.ps1 (sets 960).")
        if engine == ENGINE_AGY and self.config.known_good_file.exists():
            ver_ok, cur_ver, _ = await asyncio.to_thread(probe_agy_version, self.config.agy_argv(), 15.0)
            if ver_ok:
                ver_warn = agy_version_warning(self.config.known_good_file, cur_ver)
                if ver_warn:
                    warnings.append(ver_warn)
        res: dict[str, Any] = {
            "job_id": job_id,
            "status": JobStatus.QUEUED.value,
            "model": chosen_model,
            "engine": engine,
            "priority": chosen_priority,
            "server_version": spec.get("server_version"),
            "read_only": bool(read_only),
            "ssh_hosts": list(hosts),
            "session_key": key,
            "stall_minutes": job_stall_minutes,
            "park_policy": policy,
            "resumes_previous_turn": bool(key) and (self.sessions.get_conversation_id(key, engine) is not None
                                                    or pending_predecessor(entry) is not None),
            "job_dir": str(files.dir),
            "wait_command": self.wait_command(job_id),
            "next_step": self._next_step_text(continued=False),
        }
        if origin_session is not None and claude_session is None:
            res["origin_session"] = origin_session
        if replaced_parked_ids:
            res["replaced_parked_jobs"] = replaced_parked_ids
        if tmpl_name is not None:
            res["brief_template"] = tmpl_name
        if chosen_park_resume_model is not None:
            res["park_resume_model"] = chosen_park_resume_model
        if norm_scope is not None:
            res["write_scope"] = list(norm_scope)
        if claude_session is not None:
            res["claude_session"] = claude_session
        if colab_enabled:
            res["colab"] = True
            res["colab_budget_cu"] = chosen_colab_budget
            if not colab_cli_available(self.config):
                warnings.append(
                    "Colab CLI (`colab`) was not found on PATH (or is a disallowed shim). "
                    "Install `google-colab-cli` or set ZTC_WF_COLAB_CLI."
                )
        if gpu_build_enabled:
            res["gpu_build"] = True
            res["gpu_build_host"] = gpu_build_host
            res["gpu_build_root"] = self.config.gpu_build_root
            if gpu_build_script_path and not gpu_build_script_ok:
                warnings.append(
                    f"GPU build helper script not found ({gpu_build_script_path}); "
                    "worker will use direct ztc-build over SSH."
                )
        if warnings:
            res["warnings"] = warnings
        return res

    # ------------------------------------------------------------------ status
    def snapshot(self, job_id: str) -> tuple[bool, dict[str, Any]]:
        """(terminal, payload) for a job; detects runners that died without a terminal status.

        PARKED jobs whose runner died are NOT marked FAILED here (they await MCP startup /
        `ztc-wf recover`), unless `cancel.request` is present, in which case they commit CANCELLED.
        """
        files = self._files(job_id)
        if files is None:
            return True, {"job_id": job_id, "error": f"Unknown job_id '{job_id}'."}
        st = read_status(files)
        alive = True
        if st and not is_terminal_value(st.get("status")):
            alive = runner_alive(files)
            if not alive:
                st = read_status(files)  # the runner may have finished between the two reads
                if st and not is_terminal_value(st.get("status")):
                    if job_effectively_parked(files, st):
                        if files.cancel.exists():
                            def _cancel_dead_park(cur: dict[str, Any]) -> Optional[dict[str, Any]]:
                                if not files.cancel.exists():
                                    return None
                                c_err = "Cancelled while PARKED (runner already gone)."
                                cur_att = int(cur.get("attempt") or 1)
                                fin_att = _finalize_attempts_list(
                                    cur.get("attempts"), cur_att, status=JobStatus.CANCELLED.value, error=c_err,
                                )
                                cur.update(
                                    status=JobStatus.CANCELLED.value,
                                    finished_at=round(time.time(), 2),
                                    active_tool=None,
                                    error=c_err,
                                )
                                if fin_att:
                                    cur["attempts"] = fin_att
                                return cur
                            self._commit_terminal_locked(files, job_id, _cancel_dead_park)
                            st = read_status(files)
                    else:
                        anchor = float(st.get("reopened_at") or st.get("created_at") or 0)
                        if anchor > 0 and (
                                st.get("runner_started_at") or time.time() - anchor > RUNNER_START_GRACE_S):
                            def _fail_dead_runner(cur: dict[str, Any]) -> Optional[dict[str, Any]]:
                                if job_effectively_parked(files, cur):
                                    return None
                                kill_if_same(cur.get("agy_pid"), cur.get("agy_identity"))
                                cancelled = files.cancel.exists()
                                cur_att = int(cur.get("attempt") or 1)
                                c_active = _valid_continue_state(
                                    read_json(files.continue_state, default=None), expected_attempt=cur_att,
                                )
                                err_txt = (
                                    "Cancelled (runner already gone)." if cancelled else
                                    "Runner process disappeared without a final status (killed or crashed). "
                                    f"See {files.runner_log.as_posix()}, "
                                    f"{(files.dir / 'runner_stderr.log').as_posix()} "
                                    f"and {files.stream.as_posix()}."
                                )
                                new_st_val = (JobStatus.CANCELLED if cancelled else JobStatus.FAILED).value
                                if c_active:
                                    cur["continues"] = max(0, int(cur.get("continues") or 1) - 1)
                                fin_att = _finalize_attempts_list(
                                    cur.get("attempts"), cur_att, status=new_st_val, error=err_txt,
                                    executed=(False if c_active else None),
                                )
                                cur.update(
                                    status=new_st_val,
                                    finished_at=round(time.time(), 2),
                                    active_tool=None,
                                    error=err_txt,
                                )
                                if fin_att:
                                    cur["attempts"] = fin_att
                                return cur
                            self._commit_terminal_locked(files, job_id, _fail_dead_runner)
                            st = read_status(files)
        if is_terminal_value(st.get("status")):
            cur_att = int(st.get("attempt") or 1)
            raw_full = read_json(files.full_result)
            use_full = (
                isinstance(raw_full, dict)
                and int(raw_full.get("attempt") or 1) == cur_att
            )
            if not use_full:
                full: dict[str, Any] = {
                    "job_id": job_id, "status": st.get("status"), "attempt": cur_att,
                    "error": st.get("error"), "job_dir": str(files.dir),
                }
            else:
                assert isinstance(raw_full, dict)
                full = dict(raw_full)
                full.setdefault("attempt", cur_att)
            if "continues" not in full and st.get("continues"):
                full["continues"] = int(st["continues"])
            if "attempts" not in full and isinstance(st.get("attempts"), list) and st["attempts"]:
                full["attempts"] = [dict(a) for a in st["attempts"] if isinstance(a, dict)]
            spec_t = read_json(files.spec, default=None)
            m_now, m_sub = status_models(st, spec_t)
            if m_now:
                full["model"] = m_now
            if m_sub:
                full["submitted_model"] = m_sub
            if isinstance(full.get("attempts"), list):
                full["attempts"] = normalize_attempts(
                    full["attempts"], submitted_model=m_sub, current_model=m_now, rt=_spec_rt(spec_t))
            ws_scope = self._write_scope_for(job_id, st)
            if ws_scope is not None:
                full["write_scope"] = ws_scope
            if "stall_minutes" not in full and st.get("stall_minutes") is not None:
                full["stall_minutes"] = st["stall_minutes"]
            if "stall_minutes_changed_at" not in full and st.get("stall_minutes_changed_at") is not None:
                full["stall_minutes_changed_at"] = st["stall_minutes_changed_at"]
            if "brief_template" not in full and st.get("brief_template"):
                full["brief_template"] = st["brief_template"]
            if "priority" not in full:
                full["priority"] = normalize_priority_safe(st.get("priority"))
            sv = self._server_version_for(files, st, full)
            if sv is not None:
                full["server_version"] = sv
            if not _clean_version(full.get("tool_version")):
                tv = _clean_version(st.get("tool_version"))
                if tv is not None:
                    full["tool_version"] = tv
            for pk in ("park_count", "park_resumes", "parked_seconds_total", "park_rejection",
                       "park_resume_model", "park_resume_models", "quota_resumes", "quota_seconds_total",
                       "auto_retries", "colab", "colab_budget_cu", "colab_cu_spent",
                       "gpu_build", "gpu_build_host", "gpu_build_root"):
                if pk not in full and st.get(pk) is not None:
                    full[pk] = st[pk]
            if st.get("colab") is True or full.get("colab") is True:
                live_cu = job_cu_spent(self.config.state_dir, job_id)
                stored_cu = float(full.get("colab_cu_spent") or 0.0)
                full["colab_cu_spent"] = round(max(stored_cu, live_cu), 4)
            cs = self._claude_session_for(job_id, st)
            if cs is not None:
                full["claude_session"] = cs
            res_info = read_resolution(files, current_attempt=cur_att)
            # Lazy auto-resolution repair if runner died between write_status and write_resolution
            # (only for jobs reopened via manual continue, never in-runner 404 auto-retries).
            if res_info is None and cur_att > 1 and st.get("reopened_at") is not None and is_clean_success(files, st, full):
                atts = st.get("attempts") if isinstance(st.get("attempts"), list) else []
                prior_nums = [
                    int(a["attempt"]) for a in atts[:-1]
                    if isinstance(a, dict) and isinstance(a.get("attempt"), int)
                ]
                try:
                    res_info = write_resolution(
                        files,
                        by="auto",
                        resolved_by="continue",
                        superseded_by=None,
                        attempt=cur_att,
                        resolves_attempts=prior_nums or list(range(1, cur_att)),
                        note=f"resolved by continue attempt {cur_att}",
                        overwrite=False,
                    )
                except OSError:
                    res_info = None
            if res_info is not None:
                full["resolution"] = res_info
            return True, truncate_json_payload(full, self.config.max_return_bytes)

        eff_parked = job_effectively_parked(files, st)
        disp_status = JobStatus.PARKED.value if eff_parked else st.get("status")
        cur_att = int(st.get("attempt") or 1)
        prog_spec = read_json(files.spec, default=None)
        prog_model, prog_sub = status_models(st, prog_spec)
        progress: dict[str, Any] = {
            "job_id": job_id,
            "status": disp_status,
            "attempt": cur_att,
            "continues": int(st["continues"]) if st.get("continues") else None,
            "auto_retries": int(st["auto_retries"]) if st.get("auto_retries") else None,
            "title": st.get("title"),
            "model": prog_model,
            "submitted_model": prog_sub if prog_sub and prog_sub != prog_model else None,
            "engine": st.get("engine") or ENGINE_AGY,
            "engine_model": st.get("engine_model") or None,
            "token_usage": st.get("token_usage") or None,
            "current_model": st.get("current_model") if st.get("current_model") and st.get("current_model") != prog_model else None,
            "park_resume_model": st.get("park_resume_model"),
            "park_resume_models": st.get("park_resume_models") or None,
            "priority": normalize_priority_safe(st.get("priority")),
            "server_version": self._server_version_for(files, st),
            "tool_version": _clean_version(st.get("tool_version")),
            "brief_template": st.get("brief_template"),
            "claude_session": self._claude_session_for(job_id, st),
            "origin_session": self._origin_session_for(job_id, st),
            "host_client": self._host_client_for(job_id, st),
            "elapsed_seconds": round(time.time() - float(st.get("started_at") or st.get("reopened_at") or st.get("created_at") or time.time()), 1),
            "last_progress_at": st.get("last_progress_at"),
            "stall_minutes": st.get("stall_minutes"),
            "stall_minutes_changed_at": st.get("stall_minutes_changed_at"),
            "resumes": st.get("resumes"),
            "park_count": st.get("park_count") if st.get("park_count") else None,
            "park_resumes": st.get("park_resumes") if st.get("park_resumes") else None,
            "parked_seconds_total": st.get("parked_seconds_total") if st.get("parked_seconds_total") else None,
            "quota_resumes": st.get("quota_resumes") if st.get("quota_resumes") else None,
            "quota_seconds_total": st.get("quota_seconds_total") if st.get("quota_seconds_total") else None,
            "last_stall": st.get("last_stall"),
            "waiting_for": st.get("waiting_for"),
            "slot": st.get("slot"),
            "waiting": st.get("waiting"),
            "tool_calls": st.get("tool_calls", 0),
            "tool_errors": st.get("tool_errors", 0),
            "active_tool": None if eff_parked else st.get("active_tool"),
            "recent_trace": st.get("recent_trace") or [],
            "launch_commands": st.get("launch_commands") or [],
            "supervisor_log": st.get("supervisor_log") or [],
        }
        compact = {k: v for k, v in progress.items() if v not in (None, [])}
        ws_scope = self._write_scope_for(job_id, st)
        if ws_scope is not None:
            compact["write_scope"] = ws_scope
        if st.get("colab") is True:
            compact["colab"] = True
            if st.get("colab_budget_cu") is not None:
                compact["colab_budget_cu"] = st["colab_budget_cu"]
            compact["colab_cu_spent"] = job_cu_spent(self.config.state_dir, job_id)
        if st.get("gpu_build") is True:
            compact["gpu_build"] = True
            if st.get("gpu_build_host"):
                compact["gpu_build_host"] = st["gpu_build_host"]
        if eff_parked:
            parked_obj = self._parked_dict_for(files, st)
            if parked_obj is not None:
                if parked_obj.get("kind") == "quota":
                    compact["park_summary"] = format_quota_summary(
                        parked_obj.get("quota"), reset_at=parked_obj.get("quota_reset_at"),
                    )
                    if parked_obj.get("park_count"):
                        compact["park_count"] = int(parked_obj["park_count"])
                else:
                    compact["park_count"] = int(parked_obj.get("park_count") or compact.get("park_count") or 1)
                    compact["park_summary"] = summarize_wait_for(parked_obj.get("wait_for"), parked_obj.get("states"))
                park_budget = max(256, self.config.max_return_bytes - utf8_size(compact) - 64)
                compact["parked"] = self._bound_parked_for_payload(parked_obj, park_budget)
            if not alive:
                compact["runner_alive"] = False
                compact["recovery_needed"] = True
                compact["waiting_for"] = (
                    "runner not alive while PARKED; run 'ztc-wf recover' or restart MCP server to respawn"
                )
        alert = st.get("stall_alert")
        if isinstance(alert, dict):
            alert_copy = dict(alert)
            raw_diag = alert_copy.get("diagnostics")
            if isinstance(raw_diag, dict):
                alert_copy["diagnostics"] = {}
                probe = dict(compact, stall_alert=alert_copy)
                diag_budget = self.config.max_return_bytes - utf8_size(probe) - 32
                if diag_budget >= 64:
                    alert_copy["diagnostics"] = bound_diagnostics(
                        raw_diag, max_bytes=min(DEFAULT_DIAG_MAX_BYTES, diag_budget)
                    )
            compact["stall_alert"] = alert_copy
        protected = ("job_id", "status", "attempt", "park_count", "park_summary", "runner_alive", "recovery_needed") if eff_parked else (
            "job_id", "status", "attempt", "verification", "full_result_file", "job_dir"
        )
        return False, truncate_json_payload(compact, self.config.max_return_bytes, protected=protected)

    async def poll_task(
        self, job_id: str, wait_seconds: Optional[int] = None, *, min_attempt: Optional[int] = None
    ) -> dict[str, Any]:
        effective_wait = self.config.clamp_poll_wait_seconds(wait_seconds)
        was_clamped = wait_seconds is not None and int(wait_seconds) > effective_wait
        deadline = time.monotonic() + effective_wait
        while True:
            terminal, payload = self.snapshot(job_id)
            att = int(payload.get("attempt") or 1)
            met_attempt = (min_attempt is None or att >= int(min_attempt))
            remaining = deadline - time.monotonic()
            if (terminal and met_attempt) or remaining <= 0:
                if was_clamped and not terminal and "clamped_wait_seconds" not in payload:
                    payload = {**payload, "clamped_wait_seconds": effective_wait}
                return payload
            await asyncio.sleep(min(1.0, remaining))

    async def cancel_task(self, job_id: str, reason: str = "cancelled_by_coordinator") -> dict[str, Any]:
        files = self._files(job_id)
        if files is None:
            return {"job_id": job_id, "error": f"Unknown job_id '{job_id}'."}
        st = read_status(files)
        if is_terminal_value(st.get("status")):
            return {"job_id": job_id, "status": st.get("status"), "note": "Job already finished."}
        files.cancel.write_text(reason or "cancelled", encoding="utf-8")
        for _ in range(40):  # the runner checks the flag every 0.5-1 s and kills agy itself
            await asyncio.sleep(0.5)
            terminal, _ = self.snapshot(job_id)
            if terminal:
                break
        st = read_status(files)
        if st and not is_terminal_value(st.get("status")):  # unresponsive runner: force it
            kill_if_same(st.get("runner_pid"), st.get("runner_identity"))  # job object takes agy with it
            kill_if_same(st.get("agy_pid"), st.get("agy_identity"))
            committed = False
            for _ in range(10):
                def _force_cancel(cur: dict[str, Any]) -> Optional[dict[str, Any]]:
                    cur.update(
                        status=JobStatus.CANCELLED.value,
                        finished_at=round(time.time(), 2),
                        active_tool=None,
                        parked=None,
                        error=f"Cancelled: {reason} (forced; runner did not respond).",
                    )
                    return cur
                if self._commit_terminal_locked(files, job_id, _force_cancel):
                    committed = True
                    break
                if is_terminal_value(read_status(files).get("status")):
                    committed = True
                    break
                await asyncio.sleep(0.1)
            if not committed:
                st = read_status(files)
                if st and not is_terminal_value(st.get("status")):
                    st.update(
                        status=JobStatus.CANCELLED.value, finished_at=round(time.time(), 2),
                        active_tool=None, parked=None, slot=None, waiting=None,
                        error=f"Cancelled: {reason} (forced; runner did not respond).",
                    )
                    self._update_session_on_external_terminal(files, job_id, JobStatus.CANCELLED.value)
                    self._commit_terminal(files, job_id, st)
                    self._cleanup_job_runtime_files(files)
            st = read_status(files)
        res = {"job_id": job_id, "status": st.get("status"), "reason": reason}
        if st.get("launch_commands"):
            res["note"] = ("Remote work started by the agent keeps running (cancel only stops the local agy). "
                           "Check launch_commands.")
            res["launch_commands"] = st["launch_commands"]
        return res

    def recover_parked_jobs(self, job_ids: Optional[Iterable[str]] = None) -> dict[str, Any]:
        """Respawn detached runners for PARKED jobs whose `runner.lock` is free (e.g. after reboot/kill).

        Guarded by `recover_parked.lock`, a short spawn throttle (`recover.stamp`), and a cap of
        `MAX_RECOVER_ATTEMPTS` consecutive respawns without completing a poll. Never re-runs a finished turn.
        """
        recovered: list[str] = []
        cancelled: list[str] = []
        failed: list[str] = []
        throttled: list[str] = []
        already_alive = 0
        target_ids = list(job_ids) if job_ids is not None else self.store.all_ids()
        lock = FileLock(self.config.locks_dir / "recover_parked.lock")
        if not lock.acquire(timeout=10.0):
            return {
                "recovered": recovered, "cancelled": cancelled, "failed": failed,
                "throttled": throttled, "already_alive": already_alive,
                "error": "Could not acquire recover_parked.lock (another recovery is in progress).",
            }
        try:
            now = time.time()
            for jid in target_ids:
                files = self._files(jid)
                if files is None:
                    continue
                st = read_status(files)
                if not st or is_terminal_value(st.get("status")):
                    continue
                is_parked = job_effectively_parked(files, st)
                if runner_alive(files):
                    if is_parked:
                        already_alive += 1
                    continue
                st = read_status(files)  # double-check after lock probe
                if not st or is_terminal_value(st.get("status")):
                    continue
                is_parked = job_effectively_parked(files, st)
                if not is_parked:
                    # Dead runner on a non-parked QUEUED/RUNNING job (including reopened/continued jobs).
                    anchor = float(st.get("reopened_at") or st.get("created_at") or 0)
                    if not (st.get("runner_started_at") or (anchor > 0 and (now - anchor) > RUNNER_START_GRACE_S)):
                        continue
                    def _fail_dead_active(cur: dict[str, Any]) -> Optional[dict[str, Any]]:
                        if job_effectively_parked(files, cur):
                            return None
                        kill_if_same(cur.get("agy_pid"), cur.get("agy_identity"))
                        was_cancel = files.cancel.exists()
                        cur_att = int(cur.get("attempt") or 1)
                        c_active = _valid_continue_state(
                            read_json(files.continue_state, default=None), expected_attempt=cur_att,
                        )
                        err_msg = (
                            "Cancelled (runner already gone; detected during recovery)." if was_cancel else
                            "Runner process disappeared without a final status (detected during recovery). "
                            f"See {files.runner_log.as_posix()} and {files.stream.as_posix()}."
                        )
                        new_st_val = (JobStatus.CANCELLED if was_cancel else JobStatus.FAILED).value
                        if c_active:
                            cur["continues"] = max(0, int(cur.get("continues") or 1) - 1)
                        fin_att = _finalize_attempts_list(
                            cur.get("attempts"), cur_att, status=new_st_val, error=err_msg,
                            executed=(False if c_active else None),
                        )
                        cur.update(
                            status=new_st_val,
                            finished_at=round(time.time(), 2),
                            active_tool=None,
                            error=err_msg,
                        )
                        if fin_att:
                            cur["attempts"] = fin_att
                        return cur
                    if self._commit_terminal_locked(files, jid, _fail_dead_active):
                        if read_status(files).get("status") == JobStatus.CANCELLED.value:
                            cancelled.append(jid)
                        else:
                            failed.append(jid)
                    continue
                if files.cancel.exists():
                    def _cancel_fn(cur: dict[str, Any]) -> Optional[dict[str, Any]]:
                        if not files.cancel.exists():
                            return None
                        c_err = "Cancelled while PARKED (detected during recovery)."
                        cur_att = int(cur.get("attempt") or 1)
                        fin_att = _finalize_attempts_list(
                            cur.get("attempts"), cur_att, status=JobStatus.CANCELLED.value, error=c_err,
                        )
                        cur.update(
                            status=JobStatus.CANCELLED.value,
                            finished_at=round(time.time(), 2),
                            active_tool=None,
                            error=c_err,
                        )
                        if fin_att:
                            cur["attempts"] = fin_att
                        return cur
                    if self._commit_terminal_locked(files, jid, _cancel_fn):
                        cancelled.append(jid)
                    continue
                cur_att = int(st.get("attempt") or 1)
                pstate = read_json(files.park_state, default=None)
                sp_obj = read_json(files.spec, default=None)
                if not _valid_park_state_snapshot(
                    pstate, spec=sp_obj if isinstance(sp_obj, dict) else None, expected_attempt=cur_att,
                ):
                    def _fail_missing(cur: dict[str, Any]) -> Optional[dict[str, Any]]:
                        cur_p = read_json(files.park_state, default=None)
                        cur_sp = read_json(files.spec, default=None)
                        ca = int(cur.get("attempt") or 1)
                        if _valid_park_state_snapshot(
                            cur_p, spec=cur_sp if isinstance(cur_sp, dict) else None, expected_attempt=ca,
                        ):
                            return None
                        err_m = (
                            "Cannot recover PARKED job: runner died during PARKED->RUNNING transition "
                            "or park_state.json is missing/invalid (at-most-once resume guard)."
                        )
                        fin_att = _finalize_attempts_list(
                            cur.get("attempts"), ca, status=JobStatus.FAILED.value, error=err_m,
                        )
                        cur.update(
                            status=JobStatus.FAILED.value,
                            finished_at=round(time.time(), 2),
                            active_tool=None,
                            error=err_m,
                        )
                        if fin_att:
                            cur["attempts"] = fin_att
                        return cur
                    if self._commit_terminal_locked(files, jid, _fail_missing):
                        failed.append(jid)
                    continue
                stamp = read_json(files.recover_stamp, default=None)
                prev_attempts = 0
                prev_spawn = 0.0
                if isinstance(stamp, dict):
                    ra = stamp.get("attempts")
                    if isinstance(ra, int) and not isinstance(ra, bool) and ra >= 0:
                        prev_attempts = ra
                    rs = stamp.get("spawned_at")
                    if isinstance(rs, (int, float)) and not isinstance(rs, bool) and math.isfinite(float(rs)):
                        prev_spawn = float(rs)
                if prev_spawn > 0 and 0 <= (now - prev_spawn) < RECOVER_THROTTLE_S:
                    throttled.append(jid)
                    continue
                if prev_attempts >= MAX_RECOVER_ATTEMPTS:
                    def _fail_loop(cur: dict[str, Any]) -> Optional[dict[str, Any]]:
                        ca = int(cur.get("attempt") or 1)
                        err_l = (
                            f"PARKED runner failed after {prev_attempts} recovery attempts without "
                            "completing a remote poll."
                        )
                        fin_att = _finalize_attempts_list(
                            cur.get("attempts"), ca, status=JobStatus.FAILED.value, error=err_l,
                        )
                        cur.update(
                            status=JobStatus.FAILED.value,
                            finished_at=round(time.time(), 2),
                            active_tool=None,
                            error=err_l,
                        )
                        if fin_att:
                            cur["attempts"] = fin_att
                        return cur
                    if self._commit_terminal_locked(files, jid, _fail_loop):
                        failed.append(jid)
                    continue
                # Kill any surviving orphan agy child before spawning replacement runner.
                kill_if_same(st.get("agy_pid"), st.get("agy_identity"))
                # Refresh frozen codex_models when the current allowed list changed (e.g. v1.6.2 -> v1.6.3)
                # so the recovered runner upgrades any disallowed old codex model on wake.
                if isinstance(sp_obj, dict) and isinstance(sp_obj.get("runtime"), dict):
                    rt_old = sp_obj["runtime"]
                    cur_cdx = list(self.config.codex_models)
                    cur_ver = ztc_workfusion.__version__
                    old_ver = rt_old.get("codex_models_version") or sp_obj.get("server_version")
                    if rt_old.get("codex_models") != cur_cdx or (
                        not rt_old.get("codex_models_version") and is_version_older(old_ver, "1.6.3") is True
                    ):
                        try:
                            rt_new = dict(rt_old)
                            rt_new["codex_models"] = cur_cdx
                            rt_new["codex_models_version"] = cur_ver
                            atomic_write_json(files.spec, {**sp_obj, "runtime": rt_new})
                        except OSError:
                            pass
                try:
                    atomic_write_json(files.recover_stamp, {
                        "spawned_at": round(now, 2),
                        "attempts": prev_attempts + 1,
                    })
                except OSError:
                    pass
                try:
                    self._spawn_runner_for_attempt(files.dir, cur_att)
                    recovered.append(jid)
                except OSError as exc:
                    logging.getLogger(__name__).warning(
                        "Failed to respawn parked runner for job %s: %s", jid, exc
                    )
                    failed.append(jid)
        finally:
            lock.release()
        return {
            "recovered": recovered,
            "cancelled": cancelled,
            "failed": failed,
            "throttled": throttled,
            "already_alive": already_alive,
        }

    async def supervise_task(
        self,
        job_id: str,
        action: str,
        minutes: float = 30.0,
        note: Optional[str] = None,
        message: Optional[str] = None,
        by: str = "coordinator",
        alert_id: Optional[int] = None,
        message_file: Optional[str] = None,
        model: Optional[str] = None,
        allow_scope_overlap: bool = False,
        restrict_message_file: bool = False,
    ) -> tuple[bool, dict[str, Any]]:
        """Apply a supervisor action (`wait` / `set_stall` / `nudge` / `cancel` / `unpark` / `continue`). Returns (ok, payload)."""
        if (os.environ.get("ZTC_WF_JOB_ID") or "").strip():
            return False, {
                "job_id": job_id,
                "error": (
                    "Anti-recursion refusal: cannot invoke supervise_task from inside an active "
                    "worker process (ZTC_WF_JOB_ID is set)."
                ),
            }
        act = (action or "").strip().lower()
        if act not in SUPERVISOR_ACTIONS:
            return False, {
                "job_id": job_id,
                "error": f"Invalid action {action!r}; expected one of: wait, set_stall, nudge, cancel, unpark, continue.",
            }
        if act != "continue" and (
            message_file is not None or model is not None or bool(allow_scope_overlap)
        ):
            return False, {
                "job_id": job_id,
                "error": (
                    f"Parameters 'message_file', 'model', and 'allow_scope_overlap' are only valid for "
                    f"action='continue' (got action={act!r})."
                ),
            }
        if act == "continue":
            if alert_id is not None:
                return False, {
                    "job_id": job_id,
                    "error": "Parameter 'alert_id' is not valid for action='continue'.",
                }
            return await self._continue_task(
                job_id=job_id,
                message=message,
                message_file=message_file,
                note=note,
                by=by,
                model=model,
                allow_scope_overlap=allow_scope_overlap,
                restrict_message_file=restrict_message_file,
            )
        wait_minutes: Optional[float] = None
        clamp_warning: Optional[str] = None
        if act == "wait":
            if isinstance(minutes, bool):
                return False, {"job_id": job_id, "error": "minutes must be a positive number (<= 1440)."}
            try:
                wait_minutes = float(minutes)
            except (TypeError, ValueError):
                return False, {"job_id": job_id, "error": f"Invalid minutes value: {minutes!r}."}
            if not math.isfinite(wait_minutes) or wait_minutes <= 0 or wait_minutes > 1440.0:
                return False, {
                    "job_id": job_id,
                    "error": f"minutes must be finite and in (0, 1440], got {minutes!r}.",
                }
        elif act == "set_stall":
            if isinstance(minutes, bool):
                return False, {
                    "job_id": job_id,
                    "error": f"minutes must be a positive number ({MIN_STALL_MINUTES}-{MAX_STALL_MINUTES}).",
                }
            try:
                raw_sm = float(minutes)
            except (TypeError, ValueError):
                return False, {"job_id": job_id, "error": f"Invalid minutes value: {minutes!r}."}
            if not math.isfinite(raw_sm) or raw_sm <= 0:
                return False, {
                    "job_id": job_id,
                    "error": f"minutes must be finite and positive ({MIN_STALL_MINUTES}-{MAX_STALL_MINUTES}), got {minutes!r}.",
                }
            wait_minutes = clamp_stall_minutes(raw_sm)
            if raw_sm < float(MIN_STALL_MINUTES) or raw_sm > float(MAX_STALL_MINUTES):
                clamp_warning = (
                    f"minutes={raw_sm:g} clamped to {wait_minutes:g} "
                    f"(allowed range: {MIN_STALL_MINUTES}-{MAX_STALL_MINUTES} min)."
                )
        explicit_alert: Optional[int] = None
        if alert_id is not None:
            if isinstance(alert_id, bool):
                return False, {"job_id": job_id, "error": "alert_id must be a positive integer."}
            try:
                explicit_alert = int(alert_id)
            except (TypeError, ValueError):
                return False, {"job_id": job_id, "error": f"Invalid alert_id value: {alert_id!r}."}
            if explicit_alert <= 0:
                return False, {"job_id": job_id, "error": f"alert_id must be >= 1, got {alert_id!r}."}
        files = self._files(job_id)
        if files is None:
            return False, {"job_id": job_id, "error": f"Unknown job_id '{job_id}'."}
        st = read_status(files)
        if not is_terminal_value(st.get("status")):
            self.snapshot(job_id)  # convert dead orphan runner to terminal without touching a live one
            st = read_status(files)
        status = st.get("status")
        if is_terminal_value(status):
            return False, {
                "job_id": job_id,
                "status": status,
                "error": (
                    f"Cannot supervise job '{job_id}' with action='{act}': job already ended with terminal "
                    f"status '{status}'. Use action='continue' to resume a failed/incomplete job in the same conversation."
                ),
            }
        eff_parked = job_effectively_parked(files, st)
        disp_status = JobStatus.PARKED.value if eff_parked else status
        if act == "unpark" and not eff_parked:
            return False, {
                "job_id": job_id,
                "status": disp_status,
                "error": f"Cannot unpark job '{job_id}': status is '{disp_status}' (only PARKED jobs can be unparked).",
            }
        if act in ("wait", "nudge") and eff_parked:
            return False, {
                "job_id": job_id,
                "status": disp_status,
                "error": f"Cannot {act} job '{job_id}': status is 'PARKED' (use 'unpark', 'set_stall', or 'cancel').",
            }
        if act == "nudge" and status == JobStatus.QUEUED.value:
            return False, {
                "job_id": job_id,
                "status": status,
                "error": f"Cannot nudge job '{job_id}': status is 'QUEUED' (not running yet).",
            }
        cur_alert = st.get("stall_alert") if isinstance(st.get("stall_alert"), dict) else None
        cur_alert_state = cur_alert.get("state") if cur_alert else None
        cur_alert_id = cur_alert.get("id") if (cur_alert and isinstance(cur_alert.get("id"), int)
                                               and not isinstance(cur_alert.get("id"), bool)) else None
        target_alert_id: Optional[int] = None
        warning: Optional[str] = clamp_warning
        if act in ("wait", "nudge"):
            if explicit_alert is not None:
                target_alert_id = explicit_alert
                if cur_alert_id != explicit_alert or cur_alert_state not in ("open", "acked"):
                    warning = (
                        f"Alert #{explicit_alert} is no longer open/acked "
                        f"(current: #{cur_alert_id} state={cur_alert_state!r}); runner will ignore it as stale."
                    )
            elif cur_alert_id is not None and cur_alert_state in ("open", "acked"):
                target_alert_id = cur_alert_id
            else:
                warning = "No stall alert is currently open or acked; decision will apply immediately to this attempt."
        raw_resumes = st.get("resumes")
        attempt_res = int(raw_resumes) if isinstance(raw_resumes, int) and not isinstance(raw_resumes, bool) else 0
        raw_pr = st.get("park_resumes")
        attempt_pr = int(raw_pr) if isinstance(raw_pr, int) and not isinstance(raw_pr, bool) else 0
        cur_attempt = int(st.get("attempt") or 1)
        attempt_pc: Optional[int] = None
        if act == "unpark":
            parked_obj = self._parked_dict_for(files, st)
            raw_pc = (parked_obj.get("park_count") if parked_obj else None) or st.get("park_count")
            if isinstance(raw_pc, int) and not isinstance(raw_pc, bool) and raw_pc >= 1:
                attempt_pc = raw_pc
        try:
            record = append_supervisor_decision(
                files,
                action=act,
                by=by,
                minutes=wait_minutes,
                note=note,
                message=message,
                alert_id=target_alert_id,
                attempt_resumes=attempt_res if act in ("wait", "nudge") else None,
                attempt_park_resumes=attempt_pr if act in ("wait", "nudge") else None,
                attempt_park_count=attempt_pc,
                attempt=cur_attempt,
            )
        except (OSError, TimeoutError) as exc:
            return False, {
                "job_id": job_id,
                "status": disp_status,
                "error": f"Could not write supervisor.json for '{job_id}': {exc}",
            }
        assert record is not None
        if act == "cancel":
            reason = (str(note).strip() if note else "") or (str(message).strip() if message else "")
            cancel_res = await self.cancel_task(job_id, reason=reason or "cancelled_by_supervisor")
            if cancel_res.get("error"):
                return False, {"job_id": job_id, "decision": record, **cancel_res}
            return True, {"job_id": job_id, "decision": record, **cancel_res}
        respawned = False
        if act == "unpark" and not runner_alive(files):
            rec_out = await asyncio.to_thread(self.recover_parked_jobs, [job_id])
            respawned = job_id in (rec_out.get("recovered") or [])
            if job_id in (rec_out.get("failed") or []):
                return False, {
                    "job_id": job_id,
                    "status": read_status(files).get("status"),
                    "decision": record,
                    "error": read_status(files).get("error") or "Parked runner could not be recovered for unpark.",
                }
        out: dict[str, Any] = {
            "job_id": job_id,
            "status": disp_status,
            "decision": record,
            "note": (
                f"Recorded 'unpark' decision #{record['id']} and respawned the dead parked runner; "
                "it will resume shortly."
                if respawned else
                f"Recorded '{act}' decision #{record['id']} in supervisor.json; runner applies it on its next tick."
            ),
        }
        if respawned:
            out["recovered"] = True
        if warning:
            out["warning"] = warning
        return True, out

    async def _continue_task(
        self,
        *,
        job_id: str,
        message: Optional[str],
        message_file: Optional[str],
        note: Optional[str],
        by: str,
        model: Optional[str],
        allow_scope_overlap: bool,
        restrict_message_file: bool,
    ) -> tuple[bool, dict[str, Any]]:
        """Reopen a failed/incomplete terminal job in the SAME job_id and SAME conversation.

        v1.6: `model` may name another engine (GPT/codex <-> Gemini/agy): the next turn runs on that engine with a
        handover document (resuming that engine's own conversation of this job when it has one). An engine switch
        is also accepted on a job PARKED in a quota wait: its parked runner (only polling) is stopped, the quota
        wait ends, and the job continues in the same job id/dir without stopping its Colab runtimes.
        """
        if not isinstance(allow_scope_overlap, bool):
            return False, {"job_id": job_id, "error": f"allow_scope_overlap must be a boolean, got {allow_scope_overlap!r}."}
        chosen_model: Optional[str] = None
        if model is not None:
            if isinstance(model, bool) or not isinstance(model, str) or not model.strip():
                return False, {
                    "job_id": job_id,
                    "error": (
                        f"Unsupported model {model!r}. ztc-workfusion strictly allows only: "
                        f"{', '.join(self.config.all_models)}."
                    ),
                }
            try:
                chosen_model = self.config.validate_model(model)
            except ValueError as exc:
                return False, {"job_id": job_id, "error": str(exc)}

        files = self._files(job_id)
        if files is None:
            return False, {"job_id": job_id, "error": f"Unknown job_id '{job_id}'."}
        spec = read_json(files.spec, default=None)
        if not isinstance(spec, dict):
            return False, {"job_id": job_id, "error": f"spec.json is missing or invalid for '{job_id}'."}
        ws = Path(spec["workspace_dir"])
        try:
            msg_text, msg_sha, msg_len = _read_continue_message(
                message=message,
                message_file=message_file,
                workspace_dir=ws,
                job_dir=files.dir,
                restrict_message_file=restrict_message_file,
            )
        except ValueError as exc:
            return False, {"job_id": job_id, "error": str(exc)}

        # Pre-lock orphan cleanup pass (never run side-effectful snapshot() inside submit_scope.lock).
        def _pre_lock_cleanup() -> None:
            st0 = read_status(files)
            if st0 and not is_terminal_value(st0.get("status")) and not runner_alive(files):
                self.snapshot(job_id)
            self._cleanup_orphan_jobs_before_lock(
                session_key=spec.get("session_key"),
                has_scope=bool(isinstance(spec.get("write_scope"), list) and spec["write_scope"]),
            )

        await asyncio.to_thread(_pre_lock_cleanup)

        warnings: list[str] = []
        st_pre = read_status(files)
        job_engine = str(st_pre.get("engine") or spec.get("engine") or ENGINE_AGY)
        sticky_model = st_pre.get("engine_model") if isinstance(st_pre.get("engine_model"), str) else None
        upgraded_codex_from: Optional[str] = None
        if chosen_model is None and sticky_model:
            if sticky_model in self.config.all_models:
                chosen_model = sticky_model  # a job moved to another engine stays there unless a model is given
            elif self.config.engine_for(sticky_model) == ENGINE_CODEX or job_engine == ENGINE_CODEX:
                # Old codex handover whose model is no longer in the current allowed codex list:
                # stay on codex and upgrade to RECOMMENDED_CODEX_MODEL instead of reverting to agy.
                upgraded_codex_from = sticky_model
                chosen_model = RECOMMENDED_CODEX_MODEL
        target_engine = self.config.engine_for(chosen_model or spec.get("model"))
        if not self.config.engine_allowed(target_engine):
            return False, {
                "job_id": job_id,
                "status": st_pre.get("status"),
                "error": (
                    f"Engine '{target_engine}' is disabled for host_client='{self.config.host_client}' "
                    f"(anti-recursion: continue with an allowed Gemini model: {', '.join(self.config.all_models)})."
                ),
            }
        if chosen_model is None and target_engine == ENGINE_CODEX:
            spec_m = str(spec.get("model") or "").strip()
            if spec_m and spec_m not in self.config.codex_models:
                upgraded_codex_from = spec_m
                chosen_model = RECOMMENDED_CODEX_MODEL
        if upgraded_codex_from:
            warnings.append(
                f"Codex model {upgraded_codex_from!r} is not in current allowed codex models; "
                f"continuing on {chosen_model!r} instead."
            )
        if target_engine == ENGINE_CODEX:
            cdx_problem = await self._codex_preflight()
            if cdx_problem:
                return False, {"job_id": job_id, "status": st_pre.get("status"), "error": cdx_problem}
        elif target_engine == ENGINE_GEMINI_WEB:
            gwb_problem = await self._gemini_web_preflight()
            if gwb_problem:
                return False, {"job_id": job_id, "status": st_pre.get("status"), "error": gwb_problem}
        quota_handover = False
        if job_effectively_parked(files, st_pre):
            pst_pre = read_json(files.park_state, default=None)
            kind_pre = pst_pre.get("kind") if isinstance(pst_pre, dict) else None
            if model is None or kind_pre != "quota" or target_engine == job_engine:
                return False, {
                    "job_id": job_id,
                    "status": JobStatus.PARKED.value,
                    "error": (
                        f"Cannot continue PARKED job '{job_id}' (park kind '{kind_pre or 'remote'}'); use "
                        "action='unpark' to resume early or cancel it first. An engine switch "
                        "(model=<id of the other engine>) is accepted only for a quota wait."
                    ),
                }
            quota_handover = True
            # Every refusal that does not depend on the runner being gone is checked BEFORE the parked runner is
            # stopped, so a refused handover never leaves a parked job without its runner.
            pre_err = await asyncio.to_thread(self._handover_precheck, job_id, files, spec)
            if pre_err:
                return False, {"job_id": job_id, "status": JobStatus.PARKED.value, "error": pre_err}
            # Re-read right before the kill: stop the runner only while it still sits in the quota wait (no wake).
            st_k = read_status(files)
            pst_k = read_json(files.park_state, default=None)
            if not (job_effectively_parked(files, st_k) and isinstance(pst_k, dict) and pst_k.get("kind") == "quota"
                    and pst_k.get("active") is True and not pst_k.get("wake_reason")):
                return False, {"job_id": job_id, "status": st_k.get("status"),
                               "error": (f"Cannot hand over job '{job_id}': its quota wait is ending (wake or "
                                         "status change). Check the job and retry.")}
            # Stop the parked runner (it only polls the quota); identity-checked so a recycled pid is never hit.
            kill_if_same(st_k.get("runner_pid"), st_k.get("runner_identity"))
            await asyncio.sleep(0.2)

        def _reopen_locked() -> tuple[bool, dict[str, Any]]:
            ok_r, pay_r = _reopen_locked_inner()
            if not ok_r and quota_handover:
                # Refused after the parked runner was stopped: restart it so the quota wait goes on.
                st_r = read_status(files)
                if job_effectively_parked(files, st_r) and not runner_alive(files):
                    rec = self.recover_parked_jobs([job_id])
                    if job_id in (rec.get("recovered") or []):
                        pay_r = dict(pay_r)
                        pay_r["error"] = f"{pay_r.get('error')} (the quota wait was restarted; the job stays PARKED)"
            return ok_r, pay_r

        def _reopen_locked_inner() -> tuple[bool, dict[str, Any]]:
            with FileLock(self.config.locks_dir / "submit_scope.lock"):
                rlock = FileLock(files.runner_lock)
                if not rlock.acquire(timeout=15.0 if quota_handover else 0.5):
                    st_busy = read_status(files)
                    sb_val = st_busy.get("status")
                    if job_effectively_parked(files, st_busy):
                        return False, {
                            "job_id": job_id,
                            "status": JobStatus.PARKED.value,
                            "error": (
                                f"Cannot continue PARKED job '{job_id}'; use action='unpark' to resume early "
                                "or cancel it first."
                            ),
                        }
                    if not is_terminal_value(sb_val):
                        return False, {
                            "job_id": job_id,
                            "status": sb_val,
                            "error": (
                                f"Cannot continue active job '{job_id}' (status='{sb_val}'); "
                                "use action='nudge' or wait for it to finish."
                            ),
                        }
                    return False, {
                        "job_id": job_id,
                        "status": sb_val,
                        "error": (
                            f"Cannot continue job '{job_id}': runner.lock is currently held "
                            "(another continue or runner teardown is in progress)."
                        ),
                    }
                try:
                    st = read_status(files)
                    if not st:
                        return False, {"job_id": job_id, "error": f"status.json missing for '{job_id}'."}
                    status_val = st.get("status")
                    park_snap = read_json(files.park_state, default=None) if quota_handover else None
                    if quota_handover:
                        if not (isinstance(park_snap, dict) and park_snap.get("kind") == "quota"):
                            # The runner woke in the last moment before it was stopped (its turn was killed with
                            # it): still hand over, from the status record.
                            park_snap = None
                        if str(status_val) not in (JobStatus.PARKED.value, JobStatus.RUNNING.value):
                            return False, {
                                "job_id": job_id,
                                "status": status_val,
                                "error": (f"Cannot hand over job '{job_id}': its quota wait ended meanwhile "
                                          f"(status '{status_val}'). Check the job and retry."),
                            }
                    elif job_effectively_parked(files, st):
                        return False, {
                            "job_id": job_id,
                            "status": JobStatus.PARKED.value,
                            "error": (
                                f"Cannot continue PARKED job '{job_id}'; use action='unpark' to resume early "
                                "or cancel it first."
                            ),
                        }
                    if not is_terminal_value(status_val) and not quota_handover:
                        return False, {
                            "job_id": job_id,
                            "status": status_val,
                            "error": (
                                f"Cannot continue active job '{job_id}' (status='{status_val}'); "
                                "use action='nudge' or wait for it to finish."
                            ),
                        }

                    # Kill any surviving orphan agy child before reopening.
                    kill_if_same(st.get("agy_pid"), st.get("agy_identity"))

                    prev_attempt = int(st.get("attempt") or 1)
                    raw_full = read_json(files.full_result, default=None)
                    full = (
                        raw_full
                        if isinstance(raw_full, dict)
                        and int(raw_full.get("attempt") or 1) == prev_attempt
                        else None
                    )

                    if (not quota_handover and str(status_val).upper() == JobStatus.SUCCESS.value
                            and is_clean_success(files, st, full)):
                        skey_hint = f" with session_key={spec.get('session_key')!r}" if spec.get("session_key") else ""
                        return False, {
                            "job_id": job_id,
                            "status": status_val,
                            "attempt": prev_attempt,
                            "error": (
                                f"Cannot continue job '{job_id}': attempt {prev_attempt} ended in clean SUCCESS "
                                f"(outcome='success', no needs_decision, no unverdicted blocking flags). "
                                f"Submit a new task via wf_submit_task{skey_hint} for follow-up work."
                            ),
                        }

                    continues_used = int(st.get("continues") or 0)
                    max_cont = int(self.config.max_continues)
                    if continues_used >= max_cont:
                        return False, {
                            "job_id": job_id,
                            "status": status_val,
                            "attempt": prev_attempt,
                            "continues": continues_used,
                            "max_continues": max_cont,
                            "error": (
                                f"Cannot continue job '{job_id}': reached max continues "
                                f"({continues_used}/{max_cont}; raise ZTC_WF_MAX_CONTINUES or submit a new task)."
                            ),
                        }

                    conv_id = resolve_job_conversation_id(files, st, full)
                    engine_switch = target_engine != job_engine
                    if quota_handover and isinstance(park_snap, dict):
                        pconv = park_snap.get("conversation_id")
                        conv_id = pconv.strip() if isinstance(pconv, str) and pconv.strip() else conv_id
                    if not conv_id and not engine_switch:
                        return False, {
                            "job_id": job_id,
                            "status": status_val,
                            "attempt": prev_attempt,
                            "error": (
                                f"Cannot continue job '{job_id}': no agy conversation_id was recorded in "
                                f"attempt {prev_attempt} (failed before init). Submit a new task via wf_submit_task."
                            ),
                        }

                    skey = spec.get("session_key")
                    session_advanced_by_other = False
                    if isinstance(skey, str) and skey.strip():
                        active_sess = self._find_active_jobs_for_session(
                            skey, exclude_job_id=job_id, cleanup_orphans=False,
                        )
                        if active_sess:
                            desc = ", ".join(f"{ajid} ({ast})" for ajid, ast, _ in active_sess[:4])
                            return False, {
                                "job_id": job_id,
                                "status": status_val,
                                "error": (
                                    f"Cannot continue job '{job_id}': session_key '{skey}' is currently held by "
                                    f"active job(s): {desc}. Wait for them to finish first."
                                ),
                            }
                        sess_lock = FileLock(self.config.locks_dir / f"session_{session_slug(skey)}.lock")
                        if not sess_lock.try_acquire():
                            return False, {
                                "job_id": job_id,
                                "status": status_val,
                                "error": (
                                    f"Cannot continue job '{job_id}': session lock for '{skey}' is currently busy."
                                ),
                            }
                        sess_lock.release()
                        cur_sess = self.sessions.get(skey)
                        if (isinstance(cur_sess, dict)
                                and cur_sess.get("last_job_id")
                                and cur_sess.get("last_job_id") != job_id):
                            session_advanced_by_other = True
                            warnings.append(
                                f"session_key '{skey}' was already advanced by newer job "
                                f"'{cur_sess['last_job_id']}'; continuing '{job_id}' in its own conversation "
                                "without overwriting sessions.json."
                            )

                    job_scope = spec.get("write_scope")
                    if isinstance(job_scope, list) and job_scope and not allow_scope_overlap:
                        conflicts = [
                            c for c in self._find_active_scope_conflicts(job_scope, ws, cleanup_orphans=False)
                            if c[0] != job_id
                        ]
                        if conflicts:
                            parts: list[str] = []
                            for cjid, cst, ctitle, cpairs in conflicts[:5]:
                                pstr = ", ".join(f"{a} <-> {b}" for a, b in cpairs[:4])
                                if len(cpairs) > 4:
                                    pstr += f" (+{len(cpairs) - 4} more)"
                                parts.append(f'{cjid} ({cst}, "{ctitle}"): [{pstr}]')
                            extra_c = f" (+{len(conflicts) - 5} more job(s))" if len(conflicts) > 5 else ""
                            return False, {
                                "job_id": job_id,
                                "status": status_val,
                                "error": (
                                    f"Cannot continue job '{job_id}': write_scope overlaps with active job(s): "
                                    f"{'; '.join(parts)}{extra_c}. Wait for them to finish or pass allow_scope_overlap=True."
                                ),
                            }
                    if allow_scope_overlap and isinstance(job_scope, list) and job_scope:
                        warnings.append("allow_scope_overlap=True: skipped active write_scope overlap check.")
                    if str(status_val).upper() == JobStatus.CANCELLED.value:
                        warnings.append(f"Continuing previously CANCELLED job (attempt {prev_attempt}).")

                    # ---- Crash-safe reopen commit sequence (additive writes -> atomic status.json -> cleanup) ----
                    new_attempt = prev_attempt + 1
                    new_continues = continues_used + 1
                    now_ns = time.time_ns()
                    now_ep = round(now_ns / 1e9, 2)

                    prev_report = full.get("report") if isinstance(full, dict) and isinstance(full.get("report"), dict) else None
                    prev_outcome = (
                        str(prev_report.get("outcome") or "").strip().lower() or None
                        if isinstance(prev_report, dict) else None
                    )
                    prev_error = st.get("error") or (
                        str(prev_report.get("summary") or "").strip() if isinstance(prev_report, dict) else None
                    )
                    if quota_handover:
                        q_sum = park_snap.get("summary") if isinstance(park_snap, dict) else None
                        prev_error = f"quota wait ({q_sum or 'usage limit'}) ended by an engine handover to '{chosen_model}'"
                        status_val = JobStatus.QUOTA_EXCEEDED.value

                    # 1. Atomically archive previous attempt artifacts into <job_dir>/attempts/<prev_attempt>/
                    att_dir = files.attempts_dir / str(prev_attempt)
                    tmp_att_dir = files.attempts_dir / f"{prev_attempt}.tmp"
                    new_qentry: Optional[Path] = None
                    status_committed = False
                    try:
                        if tmp_att_dir.exists():
                            shutil.rmtree(tmp_att_dir, ignore_errors=True)
                        tmp_att_dir.mkdir(parents=True, exist_ok=True)
                        for fname in ("status.json", "full_result.json", "resolution.json", "flag_verdicts.json"):
                            src_p = files.dir / fname
                            if src_p.is_file():
                                shutil.copy2(src_p, tmp_att_dir / fname)
                        if isinstance(full, dict) and isinstance(full.get("verification"), dict):
                            atomic_write_json(tmp_att_dir / "verification.json", full["verification"])
                        res_summary: dict[str, Any] = {
                            "job_id": job_id,
                            "attempt": prev_attempt,
                            "status": status_val,
                            "outcome": prev_outcome,
                            "summary": str(prev_report.get("summary") or "")[:300] if isinstance(prev_report, dict) else None,
                            "error": redact_emails(st.get("error"))[:300] if st.get("error") else None,
                            "tool_calls": st.get("tool_calls", 0),
                            "tokens": st.get("tokens", 0),
                            "finished_at": st.get("finished_at"),
                            "engine": job_engine,
                        }
                        atomic_write_json(tmp_att_dir / "result_summary.json", res_summary)
                        if att_dir.exists():
                            shutil.rmtree(att_dir, ignore_errors=True)
                        if att_dir.exists():
                            # Windows fallback when an external handle holds a file in att_dir: overwrite files in place.
                            for item in tmp_att_dir.iterdir():
                                if item.is_file():
                                    shutil.copy2(item, att_dir / item.name)
                            shutil.rmtree(tmp_att_dir, ignore_errors=True)
                        else:
                            tmp_att_dir.rename(att_dir)

                        # 2. Write short continue document <job_dir>/continue_<new_attempt>.md (no full brief/preamble).
                        continue_file = files.dir / f"continue_{new_attempt}.md"
                        continue_doc = build_continue_document(
                            job_id=job_id,
                            attempt=new_attempt,
                            prev_attempt=prev_attempt,
                            prev_status=str(status_val),
                            prev_outcome=prev_outcome,
                            prev_error=prev_error,
                            coordinator_message=msg_text,
                            prompt_file=files.prompt,
                            note=note,
                        )
                        continue_file.write_text(continue_doc, encoding="utf-8", newline="\n")

                        # 3. Build updated attempts[] history.
                        attempts: list[dict[str, Any]] = [
                            dict(a) for a in (st.get("attempts") or []) if isinstance(a, dict)
                        ]
                        prev_model = status_models(st, spec)[0]
                        if not attempts:
                            attempts.append({
                                "attempt": 1,
                                "started_at": st.get("started_at") or st.get("created_at"),
                                "ended_at": st.get("finished_at"),
                                "status": status_val,
                                "outcome": prev_outcome,
                                "error": redact_emails(st.get("error"))[:300] if st.get("error") else None,
                                "tool_calls": int(st.get("tool_calls") or 0),
                                "tokens": int(st.get("tokens") or 0),
                                "executed": True,
                                "engines": (
                                    list(st["attempt_engines"]) if isinstance(st.get("attempt_engines"), list)
                                    and st["attempt_engines"] else [job_engine]
                                ),
                                "engine": job_engine,
                                "model": prev_model,
                            })
                        else:
                            prev_ent = next((a for a in reversed(attempts) if a.get("attempt") == prev_attempt), None)
                            if prev_ent is not None and quota_handover:
                                prev_ent["ended_at"] = None  # still open: the parked runner was stopped
                            if prev_ent is not None and not prev_ent.get("engine"):
                                prev_ent["engine"] = job_engine
                            if prev_ent is not None and not prev_ent.get("model"):
                                prev_ent["model"] = prev_ent.get("actual_model") or prev_model
                            if prev_ent is not None and prev_ent.get("ended_at") is None:
                                prev_ent["status"] = status_val
                                prev_ent["ended_at"] = st.get("finished_at") or now_ep
                                if prev_outcome is not None:
                                    prev_ent["outcome"] = prev_outcome
                                prev_ent["error"] = redact_emails(st.get("error"))[:300] if st.get("error") else None
                        new_att_entry: dict[str, Any] = {
                            "attempt": new_attempt,
                            "started_at": now_ep,
                            "ended_at": None,
                            "status": JobStatus.QUEUED.value,
                            "outcome": None,
                            "error": None,
                            "by": by,
                            "note": (str(note).strip()[:300] if note and str(note).strip() else None),
                            "continue_file": continue_file.name,
                            "message_sha": msg_sha,
                            "message_len": msg_len,
                            "model": chosen_model or spec.get("model"),
                            "engine": target_engine,
                            "executed": False,
                        }
                        if quota_handover:
                            new_att_entry["from_quota_park"] = True
                        attempts = normalize_attempts(
                            attempts, submitted_model=status_models(st, spec)[1], current_model=prev_model,
                            rt=_spec_rt(spec))
                        attempts.append(new_att_entry)

                        # 4. Compute strictly increasing next_alert_id across attempts & write continue_state.json.
                        next_aid = max(1, int(st.get("next_alert_id") or 1))
                        for al_key in ("stall_alert", "last_stall"):
                            al_obj = st.get(al_key)
                            if isinstance(al_obj, dict):
                                rid = al_obj.get("id")
                                if isinstance(rid, int) and not isinstance(rid, bool) and rid >= next_aid:
                                    next_aid = rid + 1
                        st_stall_min = st.get("stall_minutes") or spec.get("stall_minutes")
                        st_stall_s = (
                            float(st_stall_min) * 60.0
                            if isinstance(st_stall_min, (int, float)) and not isinstance(st_stall_min, bool) and float(st_stall_min) > 0
                            else float(self.config.stall_seconds)
                        )
                        sup_snap: dict[str, Any] = {
                            "version": 1,
                            "next_alert_id": next_aid,
                            "applied_ids": [],
                            "supervisor_log": list(st.get("supervisor_log") or [])[-10:],
                            "stall_alert": None,
                            "last_stall": st.get("last_stall") if isinstance(st.get("last_stall"), dict) else None,
                            "backstop_nudges": 0,
                            "stall_seconds": st_stall_s,
                            "stall_minutes": float(st_stall_min) if isinstance(st_stall_min, (int, float)) else round(st_stall_s / 60.0, 2),
                            "stall_minutes_changed_at": st.get("stall_minutes_changed_at"),
                        }
                        cstate_obj: dict[str, Any] = {
                            "version": 1,
                            "active": True,
                            "attempt": new_attempt,
                            "conversation_id": conv_id,
                            "continue_file": continue_file.name,
                            "model": chosen_model,
                            "session_upserted": bool(st.get("session_upserted")),
                            "session_advanced_by_other": session_advanced_by_other,
                            "next_alert_id": next_aid,
                            "park_count": int(st.get("park_count") or 0),
                            "park_resumes": int(st.get("park_resumes") or 0),
                            "parked_seconds_total": float(st.get("parked_seconds_total") or 0.0),
                            "park_resume_models": list(st.get("park_resume_models") or []),
                            "model_switch_disabled": False,
                            "sup_state": sup_snap,
                            "engine": job_engine,
                            "conversations": dict(st.get("conversations") or {}),
                        }
                        if not conv_id:
                            cstate_obj["conversation_id"] = None
                            if st.get("expected_conv"):
                                cstate_obj["expected_conv"] = st.get("expected_conv")
                        if engine_switch:
                            ho_obj: dict[str, Any] = {
                                "reason": (
                                    f"quota wait of {job_engine} ended by a coordinator engine switch to '{chosen_model}'"
                                    if quota_handover else
                                    f"coordinator switched the job from {job_engine} to '{chosen_model}'"
                                ),
                            }
                            if quota_handover and isinstance(park_snap, dict):
                                ho_obj["park"] = {
                                    "kind": "quota",
                                    "quota_group": park_snap.get("quota_group"),
                                    "quota_model": park_snap.get("quota_model"),
                                    "summary": park_snap.get("summary"),
                                    "since": park_snap.get("since"),
                                    "quota_error_reset_at": park_snap.get("quota_error_reset_at"),
                                    "last_quota_probe": park_snap.get("quota"),
                                }
                                had_init = bool(park_snap.get("had_turn_init", park_snap.get("had_conversation")))
                                orig_pf = park_snap.get("orig_prompt_file")
                                if not had_init and isinstance(orig_pf, str) and orig_pf.strip() not in ("", "prompt.md"):
                                    ho_obj["undelivered_file"] = orig_pf.strip()
                                ho_obj["restore"] = {
                                    "engine": job_engine,
                                    "model": park_snap.get("quota_model"),
                                    "conversation_id": park_snap.get("conversation_id"),
                                    "had_turn_init": had_init,
                                    "orig_prompt_file": orig_pf,
                                    "reset_at": park_snap.get("quota_error_reset_at"),
                                    "quota_started_at": park_snap.get("quota_started_at"),
                                    "quota_deadline": park_snap.get("quota_deadline"),
                                    "quota_backoff_until": park_snap.get("quota_backoff_until"),
                                    "codex_backoff_level": park_snap.get("codex_backoff_level"),
                                }
                            cstate_obj["handover"] = ho_obj
                        if upgraded_codex_from:
                            cstate_obj["upgraded_codex_model_from"] = upgraded_codex_from
                        # The runner validates the continue model against spec.json's frozen runtime: a job
                        # submitted before codex was configured (e.g. under v1.5) or before codex_models changed
                        # (e.g. v1.6.2 -> v1.6.3) gets the current codex settings.
                        if chosen_model or target_engine in (ENGINE_CODEX, ENGINE_GEMINI_WEB):
                            rt_old = spec.get("runtime") if isinstance(spec.get("runtime"), dict) else {}
                            cur_cdx = list(self.config.codex_models)
                            cur_gwb = list(self.config.gemini_web_models)
                            frozen_models = (
                                set(rt_old.get("allowed_models") or [])
                                | set(rt_old.get("codex_models") or [])
                                | set(rt_old.get("gemini_web_models") or [])
                            )
                            needs_rt = (
                                (bool(chosen_model) and chosen_model not in frozen_models)
                                or (target_engine == ENGINE_CODEX and (
                                    not rt_old.get("codex_argv")
                                    or rt_old.get("codex_models") != cur_cdx
                                    or not rt_old.get("codex_models_version")
                                ))
                                or (target_engine == ENGINE_GEMINI_WEB and (
                                    not rt_old.get("gemini_web_node")
                                    or rt_old.get("gemini_web_models") != cur_gwb
                                ))
                            )
                            if needs_rt:
                                cur_rt = self._runtime()
                                rt_new = dict(rt_old)
                                for rk in ("codex_argv", "codex_models", "codex_max_concurrent",
                                           "codex_account_lock", "gemini_web_node", "gemini_web_bridge_dir",
                                           "gemini_web_base_url", "gemini_web_codex_bin", "gemini_web_models",
                                           "gemini_web_max_concurrent"):
                                    rt_new[rk] = cur_rt.get(rk)
                                rt_new["codex_models_version"] = ztc_workfusion.__version__
                                if chosen_model and target_engine not in (ENGINE_CODEX, ENGINE_GEMINI_WEB) and chosen_model not in (
                                    set(rt_new.get("allowed_models") or [])
                                    | set(rt_new.get("codex_models") or [])
                                    | set(rt_new.get("gemini_web_models") or [])
                                ):
                                    rt_new["allowed_models"] = list(cur_rt.get("allowed_models") or [])
                                atomic_write_json(files.spec, {**spec, "runtime": rt_new})
                        atomic_write_json(files.continue_state, cstate_obj)

                        # 5. Clear stale cancel.request BEFORE committing status.json so the new attempt cannot be
                        # immediately cancelled by a leftover cancel file from an earlier attempt.
                        if files.cancel.exists():
                            for _c_try in range(5):
                                try:
                                    files.cancel.unlink()
                                    break
                                except FileNotFoundError:
                                    break
                                except PermissionError:
                                    time.sleep(0.05)
                            if files.cancel.exists():
                                raise OSError(f"Could not remove stale cancel.request before continue: {files.cancel}")

                        # 6. Write fresh session queue entry BEFORE committing status.json.
                        old_q_ns = st.get("queue_created_ns") or spec.get("created_ns")
                        q_ns: Optional[int] = None
                        if isinstance(skey, str) and skey.strip():
                            q_ns = now_ns
                            new_qentry = session_queue_entry(self.config.locks_dir, skey, q_ns, job_id)
                            atomic_write_json(
                                new_qentry,
                                {"job_id": job_id, "job_dir": str(files.dir), "attempt": new_attempt},
                            )

                        # 7. COMMIT POINT: atomic status.json rewrite (QUEUED, attempt=new_attempt).
                        st_new: dict[str, Any] = {
                            "job_id": job_id,
                            "status": JobStatus.QUEUED.value,
                            "attempt": new_attempt,
                            "continues": new_continues,
                            "attempts": attempts,
                            "title": st.get("title") or spec.get("task_title"),
                            # top-level `model` = model of the new attempt; submitted one kept apart
                            "model": chosen_model or spec.get("model"),
                            "submitted_model": status_models(st, spec)[1] or spec.get("model"),
                            "priority": normalize_priority_safe(st.get("priority") or spec.get("priority")),
                            "session_key": skey,
                            "read_only": bool(spec.get("read_only")),
                            "created_at": st.get("created_at") or spec.get("created_at") or now_ep,
                            "reopened_at": now_ep,
                            "conversation_id": conv_id,
                            "resumed_conversation_id": conv_id,
                            "session_upserted": bool(st.get("session_upserted")),
                            "expected_conv": conv_id,
                            "resumes": 0,
                            "next_alert_id": next_aid,
                            "stall_minutes": sup_snap["stall_minutes"],
                            "park_policy": st.get("park_policy") or spec.get("park_policy") or "auto",
                            "slot": None,
                            "waiting": None,
                            "job_dir": str(files.dir),
                            "waiting_for": f"queued to continue (attempt {new_attempt})",
                        }
                        if quota_handover:
                            # Leaving the quota park happens here, before the new runner starts.
                            st_new["resumed_at"] = now_ep
                        if q_ns is not None:
                            st_new["queue_created_ns"] = q_ns
                        if chosen_model is not None:
                            st_new["current_model"] = chosen_model
                        for carry_k in (
                            "claude_session", "origin_session", "host_client",
                            "stall_minutes_changed_at", "park_resume_model",
                            "write_scope", "brief_template", "server_version", "colab",
                            "colab_budget_cu", "colab_cu_spent", "gpu_build", "gpu_build_host",
                            "supervisor_log", "last_stall",
                            "park_count", "park_resumes", "parked_seconds_total", "park_resume_models",
                            "quota_resumes", "quota_seconds_total", "auto_retries",
                            "engine", "conversations", "engine_switches", "handovers", "token_usage",
                        ):
                            val = st.get(carry_k)
                            if val is not None:
                                st_new[carry_k] = val
                        if st_new.get("origin_session") is None:
                            orig_fb = self._origin_session_for(job_id, st) or (
                                spec.get("origin_session") if isinstance(spec.get("origin_session"), dict) else None
                            )
                            if orig_fb is not None:
                                st_new["origin_session"] = orig_fb
                        if st_new.get("host_client") is None:
                            hc_fb = self._host_client_for(job_id, st) or (
                                spec.get("host_client") if isinstance(spec.get("host_client"), str) else None
                            )
                            if hc_fb is not None:
                                st_new["host_client"] = hc_fb
                        st_new["engine"] = job_engine
                        if engine_switch:
                            st_new["waiting_for"] = (
                                f"queued to continue on {target_engine} (attempt {new_attempt}, engine handover)"
                            )
                        write_status(files, st_new)
                        status_committed = True
                    except OSError as exc:
                        if not status_committed:
                            _remove_continue_state(files)
                            if new_qentry is not None:
                                try:
                                    new_qentry.unlink()
                                except OSError:
                                    pass
                            shutil.rmtree(tmp_att_dir, ignore_errors=True)
                            return False, {
                                "job_id": job_id,
                                "status": status_val,
                                "error": f"Could not reopen job '{job_id}' (filesystem error): {exc}",
                            }
                        raise

                    # 8. Post-commit cleanup (idempotent & best-effort).
                    dec_rec: Optional[dict[str, Any]] = None
                    try:
                        dec_rec = append_supervisor_decision(
                            files,
                            action="continue",
                            by=by,
                            note=note,
                            attempt=new_attempt,
                            message_sha=msg_sha,
                            message_len=msg_len,
                            continue_file=continue_file.name,
                            model=chosen_model,
                        )
                    except (OSError, TimeoutError):
                        dec_rec = None
                    for stale_p in (
                        files.full_result, files.resolution,
                        files.flag_verdicts, files.recover_stamp,
                    ):
                        try:
                            stale_p.unlink()
                        except OSError:
                            pass
                    _remove_park_state(files)
                    _drain_colab_relay(files.dir)
                    if isinstance(skey, str) and skey.strip() and old_q_ns is not None and old_q_ns != q_ns:
                        try:
                            old_qe = session_queue_entry(self.config.locks_dir, skey, int(old_q_ns), job_id)
                            old_qe.unlink()
                        except (OSError, TypeError, ValueError):
                            pass
                    if spec.get("colab") is True:
                        try:
                            reopen_job_colab_lease(self.config, job_id)
                        except Exception:  # noqa: BLE001
                            pass
                        try:  # the idle clock restarts now (a long park left last_activity_at hours behind)
                            touch_job_runtimes_activity(self.config, job_id)
                        except Exception:  # noqa: BLE001
                            pass
                    try:
                        self.store.update_reopen(
                            job_id, attempt=new_attempt, reopened_at=now_ep,
                        )
                    except OSError:
                        pass

                    return True, {
                        "new_attempt": new_attempt,
                        "new_continues": new_continues,
                        "max_continues": max_cont,
                        "conv_id": conv_id,
                        "continue_file": str(continue_file),
                        "effective_model": chosen_model or spec.get("model"),
                        "decision": dec_rec,
                        "engine_switch": engine_switch,
                    }
                finally:
                    rlock.release()

        ok, reopen_res = await asyncio.to_thread(_reopen_locked)
        if not ok:
            return False, reopen_res

        new_attempt = int(reopen_res["new_attempt"])
        try:
            detached = self._spawn_runner_for_attempt(files.dir, new_attempt)
        except OSError as exc:
            err_spawn = f"Failed to spawn runner for continue attempt {new_attempt}: {exc}"
            def _rollback_spawn(cur: dict[str, Any]) -> Optional[dict[str, Any]]:
                cur["continues"] = max(0, int(cur.get("continues") or 1) - 1)
                fin_att = _finalize_attempts_list(
                    cur.get("attempts"), new_attempt,
                    status=JobStatus.FAILED.value, error=err_spawn, executed=False,
                )
                cur.update(
                    status=JobStatus.FAILED.value,
                    finished_at=round(time.time(), 2),
                    active_tool=None,
                    error=err_spawn,
                )
                if fin_att:
                    cur["attempts"] = fin_att
                return cur
            self._commit_terminal_locked(files, job_id, _rollback_spawn)
            return False, {"job_id": job_id, "status": JobStatus.FAILED.value, "error": err_spawn}

        if not detached:
            warnings.append(
                "Runner could not break away from the MCP host's job object: this continued attempt dies if the "
                "MCP server restarts."
            )
        skey = spec.get("session_key")
        if isinstance(skey, str) and skey.strip():
            try:
                update_workstream(
                    state_dir=self.config.state_dir,
                    locks_dir=self.config.locks_dir,
                    jobs_index_dir=self.config.jobs_index_dir,
                    session_key=skey,
                    extra_job_dirs=(files.dir,),
                )
            except Exception:  # noqa: BLE001
                pass

        payload: dict[str, Any] = {
            "job_id": job_id,
            "status": JobStatus.QUEUED.value,
            "attempt": new_attempt,
            "continues": reopen_res["new_continues"],
            "max_continues": reopen_res["max_continues"],
            "conversation_id": reopen_res["conv_id"],
            "continue_file": reopen_res["continue_file"],
            "model": reopen_res["effective_model"],
            "engine": target_engine,
            "decision": reopen_res["decision"],
            "wait_command": self.wait_command(job_id, attempt=new_attempt),
            "next_step": self._next_step_text(continued=True),
        }
        if reopen_res.get("engine_switch"):
            payload["engine_switch"] = {"from": job_engine, "to": target_engine, "from_quota_park": quota_handover}
        if warnings:
            payload["warnings"] = warnings
        return True, payload

    def _commit_terminal(self, files: JobFiles, job_id: str, st: dict[str, Any]) -> None:
        """full_result.json first, then status.json (a reader that sees the terminal status finds the result).
        If the runner already wrote a terminal full_result (and died before status.json), adopt it."""
        spec_obj = read_json(files.spec, default=None)
        if (isinstance(spec_obj, dict) and spec_obj.get("colab") is True) or job_has_active_runtimes(
            self.config.state_dir, job_id
        ):
            try:
                reap_res = reap_job_runtimes(
                    self.config,
                    job_id,
                    reason=f"external_terminal:{st.get('status')}",
                    close_job=True,
                    per_runtime_timeout=20.0,
                )
                st["colab_cu_spent"] = round(float(reap_res.get("cu_spent") or 0.0), 4)
            except Exception:  # noqa: BLE001 - never block terminal status commit
                st.setdefault("colab_cu_spent", job_cu_spent(self.config.state_dir, job_id))
        if isinstance(st.get("error"), str) and st["error"]:
            st["error"] = redact_emails(st["error"])
        cur_att = int(st.get("attempt") or 1)
        existing = read_json(files.full_result)
        existing_matches = (
            isinstance(existing, dict)
            and is_terminal_value(existing.get("status"))
            and int(existing.get("attempt") or 1) == cur_att
        )
        if existing_matches:
            assert isinstance(existing, dict)
            st.update(status=existing["status"], error=existing.get("error"))
        else:
            write_full_result(files, spec_obj if isinstance(spec_obj, dict) else {"job_id": job_id}, st, None, None)
        write_status(files, st)
        skey = st.get("session_key") or (spec_obj.get("session_key") if isinstance(spec_obj, dict) else None)
        if isinstance(skey, str) and skey.strip():
            try:
                update_workstream(
                    state_dir=self.config.state_dir,
                    locks_dir=self.config.locks_dir,
                    jobs_index_dir=self.config.jobs_index_dir,
                    session_key=skey,
                    extra_job_dirs=(files.dir,),
                )
            except Exception:  # noqa: BLE001
                pass

    def audit(self, job_id: str, reverify: bool = False) -> dict[str, Any]:
        """Evidence for the supervisor's spot check, taken from the job's own stream (not from the report):
        every tool call with its full command, files written, where each reported number occurs in the raw
        tool outputs, observed ztc-fuse calls. reverify=True re-runs the cross-checks now (servers included)."""
        files = self._files(job_id)
        if files is None:
            return {"job_id": job_id, "error": f"Unknown job_id '{job_id}'."}
        full = read_json(files.full_result)
        full = full if isinstance(full, dict) else {}
        spec = read_json(files.spec) or {}
        st = read_status(files)
        ev = load_evidence(files.stream, fuse_name=self.config.fuse_mcp_name)
        cur_att = int(st.get("attempt") or 1)
        ev_cur = load_evidence(files.stream, fuse_name=self.config.fuse_mcp_name, min_attempt=cur_att) if cur_att > 1 else None
        report = full.get("report") if isinstance(full.get("report"), dict) else {}
        ver = full.get("verification")
        rt = spec.get("runtime") if isinstance(spec.get("runtime"), dict) else {}
        if reverify and report:  # same inputs as the runner's own check
            brief_text = files.prompt.read_text(encoding="utf-8", errors="replace") if files.prompt.exists() else ""
            rules_cfg = (
                rt["rules_file"] if "rules_file" in rt
                else (str(self.config.rules_file) if self.config.rules_file else None)
            )
            park_rej = full.get("park_rejection") if isinstance(full.get("park_rejection"), dict) else (
                st.get("park_rejection") if isinstance(st.get("park_rejection"), dict) else None
            )
            extra_vflags = (
                [(str(park_rej["code"]), str(park_rej["text"]))]
                if park_rej and park_rej.get("code") and park_rej.get("text") else None
            )
            job_end_epoch = st.get("finished_at") if st.get("finished_at") is not None else full.get("finished_at")
            ver = verify_report(
                report=report, ev=ev, current_ev=ev_cur, job_id=job_id, read_only=bool(spec.get("read_only")),
                fuse_mode=str(spec.get("fuse_review") or ("required" if spec.get("require_fuse_review") else "off")),
                artifacts_dir=str(files.dir / "artifacts"), ssh_hosts=spec.get("ssh_hosts") or [],
                launches=[x for x in (full.get("launch_commands") or []) if not str(x).startswith("[script ")],
                gq_root=self.config.gq_root, remote=self.config.verify_remote,
                workspace_dir=spec.get("workspace_dir"), rules_file=rules_cfg, brief_text=brief_text,
                write_scope=spec.get("write_scope"),
                extra_flags=extra_vflags,
                job_end_epoch=job_end_epoch)
        gq_root = rt["gq_root"] if "gq_root" in rt else self.config.gq_root
        return {
            "job_id": job_id, "status": st.get("status"), "attempt": cur_att,
            "continues": int(st.get("continues") or 0),
            "attempts": normalize_attempts(
                st.get("attempts"), submitted_model=status_models(st, spec)[1],
                current_model=status_models(st, spec)[0], rt=_spec_rt(spec)),
            "title": st.get("title"),
            "fuse_review_mode": spec.get("fuse_review"), "read_only": spec.get("read_only"),
            "write_scope": spec.get("write_scope"),
            "verification": ver, "outcome": report.get("outcome"), "summary": report.get("summary"),
            "numbers": number_evidence(report, ev, ssh_hosts=spec.get("ssh_hosts") or [], gq_root=gq_root),
            "needs_decision": report.get("needs_decision") or [],
            "open_issues": report.get("open_issues") or [], "fuse_review": report.get("fuse_review"),
            "fuse_calls_observed": ev.fuse_calls, "files_written": ev.writes, "steps": ev.steps,
            "stream_file": str(files.stream), "full_result_file": str(files.full_result),
        }

    def list_jobs(self, limit: int = 10, active_only: bool = False) -> dict[str, Any]:
        limit = max(1, min(int(limit), 50))
        rows: list[dict[str, Any]] = []
        scan_ids = list(reversed(self.store.all_ids())) if active_only else self.store.recent_ids(limit)
        for jid in scan_ids:
            files = self._files(jid)
            if files is None:
                continue
            if not is_terminal_value(read_status(files).get("status")):
                self.snapshot(jid)  # converts dead runners to a terminal state
            st = read_status(files)
            if active_only and is_terminal_value(st.get("status")):
                continue
            eff_parked = job_effectively_parked(files, st)
            cur_att = int(st.get("attempt") or 1)
            start = st.get("started_at") or st.get("reopened_at") or st.get("created_at")
            end = st.get("finished_at") or time.time()
            row: dict[str, Any] = {
                "job_id": jid,
                "status": JobStatus.PARKED.value if eff_parked else st.get("status"),
                "attempt": cur_att,
                "title": str(st.get("title") or "")[:70],
                "model": status_models(st, read_json(files.spec, default=None))[0],
                "engine": st.get("engine") or ENGINE_AGY,
                "priority": normalize_priority_safe(st.get("priority")),
                "session_key": st.get("session_key"),
                "minutes": round((end - start) / 60, 1) if start else None,
                "tool_calls": st.get("tool_calls", 0),
            }
            if st.get("continues"):
                row["continues"] = int(st["continues"])
            if st.get("stall_minutes") is not None:
                row["stall_minutes"] = st["stall_minutes"]
            sv = self._server_version_for(files, st)
            if sv is not None:
                row["server_version"] = sv
            tv = _clean_version(st.get("tool_version"))
            if tv is not None:
                row["tool_version"] = tv
            if st.get("brief_template"):
                row["brief_template"] = st["brief_template"]
            if st.get("park_count"):
                row["park_count"] = int(st["park_count"])
            if st.get("park_resumes"):
                row["park_resumes"] = int(st["park_resumes"])
            if st.get("park_resume_model"):
                row["park_resume_model"] = st["park_resume_model"]
            if eff_parked:
                parked_obj = self._parked_dict_for(files, st)
                crow = compact_parked_row(parked_obj, runner_is_alive=runner_alive(files))
                if crow is not None:
                    row["parked"] = crow
                    if crow.get("park_count"):
                        row["park_count"] = int(crow["park_count"])
            if st.get("colab") is True:
                row["colab"] = True
                row["colab_cu_spent"] = round(
                    max(float(st.get("colab_cu_spent") or 0.0), job_cu_spent(self.config.state_dir, jid)), 4
                )
            if st.get("gpu_build") is True:
                row["gpu_build"] = True
                if st.get("gpu_build_host"):
                    row["gpu_build_host"] = st["gpu_build_host"]
            ws_scope = self._write_scope_for(jid, st)
            if ws_scope is not None:
                row["write_scope"] = ws_scope
            cs = self._claude_session_for(jid, st)
            if cs is not None:
                row["claude_session"] = cs
            orig_s = self._origin_session_for(jid, st)
            if orig_s is not None:
                row["origin_session"] = orig_s
            hc_val = self._host_client_for(jid, st)
            if hc_val is not None:
                row["host_client"] = hc_val
            alert = st.get("stall_alert")
            if (not is_terminal_value(st.get("status"))
                    and not eff_parked
                    and isinstance(alert, dict)
                    and alert.get("state") in ("open", "acked")):
                row["stall_alert"] = {"id": alert.get("id"), "state": alert.get("state")}
            res_info = read_resolution(files, current_attempt=cur_att)
            if res_info is not None:
                row["resolution"] = res_info
            rows.append(row)
            if len(rows) >= limit:
                break
        return {"jobs": rows}

    def list_origins(self, *, backfill: bool = False) -> list[dict[str, Any]]:
        """Return `[{"job_id", "session_id", "title"}]` newest first; optionally backfill missing origins
        from Claude Code transcripts under `<claude_config_dir>/projects/*/*.jsonl`."""
        ids = list(reversed(self.store.all_ids()))
        if not ids:
            return []
        records: dict[str, tuple[Optional[JobFiles], Optional[dict[str, Any]], Optional[dict[str, Any]]]] = {}
        missing: list[str] = []
        for jid in ids:
            idx = self.store.read_entry(jid)
            files = self._files(jid)
            st = read_status(files) if files is not None else {}
            st_cs = _valid_claude_session(st.get("claude_session"))
            idx_cs = _valid_claude_session(idx.get("claude_session")) if idx is not None else None
            cs = st_cs or idx_cs
            records[jid] = (files, st_cs, cs)
            if cs is None:
                missing.append(jid)
            elif backfill and st_cs is None and idx_cs is not None and files is not None and not runner_alive(files):
                try:
                    st_now = read_status(files)
                    if st_now and _valid_claude_session(st_now.get("claude_session")) is None:
                        st_now["claude_session"] = dict(idx_cs)
                        write_status(files, st_now)
                except OSError:
                    pass
        if backfill and missing:
            matched = claude_origin.find_job_origins_in_transcripts(missing)
            now_iso = utc_timestamp()
            for jid, sid in matched.items():
                title = claude_origin.session_title(sid)
                rec = {
                    "session_id": sid,
                    "title": title,
                    "pid": None,
                    "detected_at": now_iso,
                }
                try:
                    self.store.update_claude_session(jid, rec)
                except OSError:
                    pass
                files, _, _ = records[jid]
                if files is not None and not runner_alive(files):
                    try:
                        st_now = read_status(files)
                        if st_now and _valid_claude_session(st_now.get("claude_session")) is None:
                            st_now["claude_session"] = dict(rec)
                            write_status(files, st_now)
                    except OSError:
                        pass
                records[jid] = (files, rec, rec)
        out: list[dict[str, Any]] = []
        for jid in ids:
            _, _, cs = records[jid]
            out.append({
                "job_id": jid,
                "session_id": cs.get("session_id") if cs is not None else None,
                "title": cs.get("title") if cs is not None else None,
            })
        return out

    def resolve_job(self, job_id: str, note: str = "", by: str = "coordinator") -> tuple[bool, dict[str, Any]]:
        """Mark a failed terminal job as resolved (<job_dir>/resolution.json). Returns (ok, payload)."""
        files = self._files(job_id)
        if files is None:
            return False, {"job_id": job_id, "error": f"Unknown job_id '{job_id}'."}
        st = read_status(files)
        if not is_terminal_value(st.get("status")):
            self.snapshot(job_id)  # convert dead orphan runner to FAILED without touching a live one
            st = read_status(files)
        status = st.get("status")
        if not is_terminal_value(status):
            return False, {
                "job_id": job_id,
                "status": status,
                "error": (f"Cannot resolve job '{job_id}': status is '{status}' "
                          "(job is still active; wait for completion or cancel it first)."),
            }
        if not is_failed_terminal_job(files, st):
            outcome = report_outcome_for(files, st)
            return False, {
                "job_id": job_id,
                "status": status,
                "outcome": outcome,
                "error": (f"Cannot resolve job '{job_id}': status is SUCCESS with outcome '{outcome}' "
                          "(only non-SUCCESS terminal jobs or SUCCESS with report.outcome failed/blocked "
                          "can be resolved)."),
            }
        record = write_resolution(
            files, by=by, note=note, superseded_by=None, attempt=int(st.get("attempt") or 1),
        )
        spec_obj = read_json(files.spec, default=None)
        skey = st.get("session_key") or (spec_obj.get("session_key") if isinstance(spec_obj, dict) else None)
        if isinstance(skey, str) and skey.strip():
            try:
                update_workstream(
                    state_dir=self.config.state_dir,
                    locks_dir=self.config.locks_dir,
                    jobs_index_dir=self.config.jobs_index_dir,
                    session_key=skey,
                    extra_job_dirs=(files.dir,),
                )
            except Exception:  # noqa: BLE001
                pass
        return True, {"job_id": job_id, "status": status, "resolution": record}

    def record_flag_fp(
        self, job_id: str, code: str, note: str = "", by: str = "coordinator"
    ) -> tuple[bool, dict[str, Any]]:
        """Record a coordinator false-positive verdict for verification flag `code` on `job_id`."""
        files = self._files(job_id)
        if files is None:
            return False, {"job_id": job_id, "error": f"Unknown job_id '{job_id}'."}
        clean_code = str(code or "").strip().lower()
        full = read_json(files.full_result, default=None)
        ver = full.get("verification") if isinstance(full, dict) else None
        job_codes = {d["code"] for d in extract_flag_details(ver)}
        if clean_code not in KNOWN_FLAG_CODES and clean_code not in job_codes:
            return False, {
                "job_id": job_id,
                "error": (f"Unknown flag code {code!r}. Known codes: {', '.join(sorted(KNOWN_FLAG_CODES))}."),
            }
        try:
            record = record_flag_verdict(files, code=clean_code, verdict="fp", note=note, by=by)
        except (ValueError, OSError, TimeoutError) as exc:
            return False, {"job_id": job_id, "error": str(exc)}
        out: dict[str, Any] = {
            "job_id": job_id,
            "verdict": record,
            "file": str(files.flag_verdicts),
        }
        if clean_code not in job_codes:
            out["warning"] = f"Flag code '{clean_code}' was not present in this job's recorded verification flags."
        return True, out

    def flag_stats(self) -> dict[str, Any]:
        """Aggregate verification flag counts and marked false positives across all indexed jobs."""
        counts: dict[str, int] = {}
        jobs_seen: dict[str, set[str]] = {}
        fp_jobs: dict[str, set[str]] = {}
        severities: dict[str, str] = {}
        jobs_scanned = 0
        for jid in self.store.all_ids():
            files = self._files(jid)
            if files is None:
                continue
            st_fs = read_status(files)
            if st_fs and not is_terminal_value(st_fs.get("status")):
                continue
            jobs_scanned += 1
            full = read_json(files.full_result, default=None)
            ver = full.get("verification") if isinstance(full, dict) else None
            details = extract_flag_details(ver)
            present_codes: set[str] = set()
            for d in details:
                code = d["code"]
                counts[code] = counts.get(code, 0) + 1
                jobs_seen.setdefault(code, set()).add(jid)
                severities.setdefault(code, d["severity"])
                present_codes.add(code)
            verdicts = read_flag_verdicts(files)
            for vcode, vrec in verdicts.items():
                if str(vrec.get("verdict") or "").lower() == "fp":
                    fp_jobs.setdefault(vcode, set()).add(jid)
                    severities.setdefault(vcode, FLAG_SEVERITIES.get(vcode, "blocking"))
        all_codes = sorted(
            set(counts) | set(fp_jobs),
            key=lambda c: (-counts.get(c, 0), -len(fp_jobs.get(c, set())), c),
        )
        rows: list[dict[str, Any]] = []
        for code in all_codes:
            jset = jobs_seen.get(code, set())
            fset = fp_jobs.get(code, set())
            job_n = len(jset)
            fp_n = len(fset & jset) if jset else len(fset)
            fp_rate: Optional[float] = round(fp_n / job_n, 4) if job_n > 0 else None
            rows.append({
                "code": code,
                "severity": severities.get(code, FLAG_SEVERITIES.get(code, "blocking")),
                "count": counts.get(code, 0),
                "jobs": job_n,
                "fp": fp_n,
                "fp_total_marked": len(fset),
                "fp_rate": fp_rate,
            })
        return {"jobs_scanned": jobs_scanned, "codes": rows}

    def reverify_jobs(
        self,
        *,
        job_ids: Optional[Iterable[str]] = None,
        since: Optional[str] = None,
        workspace_dir: Optional[str | Path] = None,
        codes: Optional[Iterable[str]] = None,
        dry_run: bool = False,
        remote: bool = False,
    ) -> dict[str, Any]:
        """Re-run verification with current code + rules on ended jobs from their stored stream/report files.

        - Never touches QUEUED / RUNNING / PARKED jobs (or jobs whose runner lock is held).
        - Stores the previous verification in `full_result.json["verification_history"]` with timestamp
          and tool version, replaces `full_result.json["verification"]`, updates `status.json["brief"]`,
          and refreshes workstreams (only when `dry_run=False`).
        - Offline (`remote=False`, default) merges freshly computed static/local checks with carried-forward
          prior remote-probe findings (`merge_offline_reverify`) so historical remote findings are never lost.
        - When `dry_run=True`, performs ZERO filesystem writes.
        """
        explicit_ids = [str(j).strip() for j in (job_ids or ()) if str(j).strip()]
        since_epoch: Optional[float] = None
        since_clean = str(since).strip() if since is not None and str(since).strip() else None
        if since_clean is not None:
            try:
                dt = datetime.datetime.strptime(since_clean, "%Y-%m-%d").replace(tzinfo=datetime.timezone.utc)
            except ValueError as exc:
                raise ValueError(f"Invalid --since date {since_clean!r} (expected YYYY-MM-DD).") from exc
            since_epoch = dt.timestamp()
        if not explicit_ids and since_epoch is None:
            raise ValueError("Provide one or more job_ids and/or --since YYYY-MM-DD.")

        code_filter: Optional[set[str]] = None
        if codes is not None:
            parsed_codes: set[str] = set()
            for raw_c in codes:
                for part in str(raw_c).split(","):
                    c = part.strip().lower()
                    if c:
                        parsed_codes.add(c)
            unknown_codes = sorted(c for c in parsed_codes if c not in KNOWN_FLAG_CODES)
            if unknown_codes:
                raise ValueError(
                    f"Unknown flag code(s): {', '.join(unknown_codes)}. "
                    f"Known codes: {', '.join(sorted(KNOWN_FLAG_CODES))}."
                )
            if parsed_codes:
                code_filter = parsed_codes

        ws_path: Optional[Path] = None
        if workspace_dir is not None and str(workspace_dir).strip():
            ws_path = Path(str(workspace_dir).strip()).expanduser().resolve()
            if not ws_path.is_dir():
                raise ValueError(f"Workspace directory does not exist: '{ws_path}'.")

        # 1. Discover candidate `(job_id, JobFiles_or_None)` pairs
        candidates: list[tuple[str, Optional[JobFiles]]] = []
        if ws_path is not None:
            jobs_root = ws_path / ".workfusion" / "jobs"
            if explicit_ids:
                for jid in dict.fromkeys(explicit_ids):
                    if not JOB_ID_RE.match(jid):
                        raise ValueError(f"Invalid job_id format: {jid!r}.")
                    jdir = jobs_root / jid
                    candidates.append((jid, JobFiles(jdir) if jdir.is_dir() else None))
            elif jobs_root.is_dir():
                for child in sorted(jobs_root.iterdir(), key=lambda p: p.name):
                    if child.is_dir() and JOB_ID_RE.match(child.name):
                        candidates.append((child.name, JobFiles(child)))
        else:
            if explicit_ids:
                for jid in dict.fromkeys(explicit_ids):
                    candidates.append((jid, self._files(jid)))
            else:
                for jid in self.store.all_ids():
                    candidates.append((jid, self._files(jid)))

        def _job_timestamp_epoch(jid: str, st: dict[str, Any], spec: Optional[dict[str, Any]]) -> Optional[float]:
            for raw_v in (
                st.get("finished_at"),
                st.get("created_at"),
                spec.get("created_at") if isinstance(spec, dict) else None,
            ):
                if isinstance(raw_v, (int, float)) and not isinstance(raw_v, bool) and math.isfinite(float(raw_v)):
                    return float(raw_v)
                if isinstance(raw_v, str) and raw_v.strip():
                    try:
                        s_iso = raw_v.strip().replace("Z", "+00:00")
                        return datetime.datetime.fromisoformat(s_iso).timestamp()
                    except ValueError:
                        pass
            m_id = re.match(r"^wf_(\d{8})_(\d{6})_", jid)
            if m_id:
                try:
                    dt_id = datetime.datetime.strptime(
                        m_id.group(1) + m_id.group(2), "%Y%m%d%H%M%S"
                    ).replace(tzinfo=datetime.timezone.utc)
                    return dt_id.timestamp()
                except ValueError:
                    pass
            return None

        def _ver_signature(v: Any) -> Any:
            if not isinstance(v, dict):
                return None
            return (
                v.get("ok"),
                v.get("flags_blocking"),
                v.get("flags_info"),
                list(v.get("flags") or []),
                [(d["code"], d["severity"], d["text"]) for d in extract_flag_details(v)],
            )

        counts_before_by_code: dict[str, int] = {}
        counts_after_by_code: dict[str, int] = {}
        jobs_before_by_code: dict[str, set[str]] = {}
        jobs_after_by_code: dict[str, set[str]] = {}
        results_rows: list[dict[str, Any]] = []
        skipped_rows: list[dict[str, str]] = []
        filtered_out = 0
        blocking_before_total = 0
        blocking_after_total = 0
        info_before_total = 0
        info_after_total = 0
        changed_count = 0
        unchanged_count = 0
        written_count = 0
        now_iso = utc_timestamp()

        for jid, files in candidates:
            if files is None or not files.dir.is_dir():
                skipped_rows.append({"job_id": jid, "reason": "job directory not found"})
                continue
            st = read_status(files)
            spec_raw = read_json(files.spec, default=None)
            spec = spec_raw if isinstance(spec_raw, dict) else None

            if since_epoch is not None:
                jep = _job_timestamp_epoch(jid, st, spec)
                if jep is None or jep < since_epoch:
                    continue

            status_val = st.get("status")
            if not is_terminal_value(status_val) or job_effectively_parked(files, st) or runner_alive(files):
                skipped_rows.append({
                    "job_id": jid,
                    "reason": f"active job (status={status_val or 'unknown'})",
                })
                continue

            if not files.spec.exists() or spec is None:
                skipped_rows.append({"job_id": jid, "reason": "missing or corrupt spec.json"})
                continue
            if not files.full_result.exists():
                skipped_rows.append({"job_id": jid, "reason": "missing full_result.json"})
                continue
            full_raw = read_json(files.full_result, default=None)
            if not isinstance(full_raw, dict):
                skipped_rows.append({"job_id": jid, "reason": "corrupt full_result.json"})
                continue
            st_att = int(st.get("attempt") or 1)
            fr_att = int(full_raw.get("attempt") or 1)
            if st_att != fr_att:
                skipped_rows.append({
                    "job_id": jid,
                    "reason": f"incomplete finalization (status attempt={st_att}, full_result attempt={fr_att})",
                })
                continue
            report = full_raw.get("report")
            if not isinstance(report, dict):
                skipped_rows.append({"job_id": jid, "reason": "no report in full_result.json"})
                continue
            if not files.stream.exists():
                skipped_rows.append({"job_id": jid, "reason": "missing stream.ndjson"})
                continue

            prev_ver = full_raw.get("verification") if isinstance(full_raw.get("verification"), dict) else None
            prev_details = extract_flag_details(prev_ver)
            prev_codes = [d["code"] for d in prev_details]
            if code_filter is not None and not (set(prev_codes) & code_filter):
                filtered_out += 1
                continue

            rt = spec.get("runtime") if isinstance(spec.get("runtime"), dict) else {}
            fuse_name = str(rt.get("fuse_mcp_name") or self.config.fuse_mcp_name or "ztc-fuse")
            ev = load_evidence(files.stream, fuse_name=fuse_name)
            if ev.stream_nonempty_lines > 0 and ev.stream_events_parsed == 0:
                skipped_rows.append({"job_id": jid, "reason": "unrecognized stream schema"})
                continue
            ev_cur = load_evidence(files.stream, fuse_name=fuse_name, min_attempt=st_att) if st_att > 1 else None

            brief_text = files.prompt.read_text(encoding="utf-8", errors="replace") if files.prompt.exists() else ""
            eff_ws = str(ws_path) if ws_path is not None else spec.get("workspace_dir")
            if self.config.rules_file:
                eff_rules_file: Optional[str] = str(self.config.rules_file)
            elif ws_path is not None:
                ws_rules = ws_path / ".workfusion" / "rules.json"
                eff_rules_file = str(ws_rules) if ws_rules.exists() else None
            elif "rules_file" in rt:
                eff_rules_file = rt["rules_file"]
            else:
                eff_rules_file = None

            rules_loaded = load_rules(eff_rules_file, eff_ws)
            rules_sha = rules_loaded.sha256

            park_rej = full_raw.get("park_rejection") if isinstance(full_raw.get("park_rejection"), dict) else (
                st.get("park_rejection") if isinstance(st.get("park_rejection"), dict) else None
            )
            extra_vflags = (
                [(str(park_rej["code"]), str(park_rej["text"]))]
                if park_rej and park_rej.get("code") and park_rej.get("text") else None
            )
            job_end_epoch = st.get("finished_at") if st.get("finished_at") is not None else full_raw.get("finished_at")
            ssh_hosts_list = list(spec.get("ssh_hosts") or [])
            gq_root = rt["gq_root"] if "gq_root" in rt else self.config.gq_root

            use_static_only = prev_ver is not None
            raw_new_ver = verify_report(
                report=report,
                ev=ev,
                current_ev=ev_cur,
                job_id=jid,
                read_only=bool(spec.get("read_only")),
                fuse_mode=str(spec.get("fuse_review") or ("required" if spec.get("require_fuse_review") else "off")),
                artifacts_dir=str(files.dir / "artifacts"),
                ssh_hosts=ssh_hosts_list,
                launches=[x for x in (full_raw.get("launch_commands") or []) if not str(x).startswith("[script ")],
                gq_root=gq_root,
                remote=(remote and prev_ver is None),
                probe_local=not use_static_only,
                workspace_dir=eff_ws,
                rules_file=eff_rules_file,
                brief_text=brief_text,
                write_scope=spec.get("write_scope"),
                extra_flags=extra_vflags,
                job_end_epoch=job_end_epoch,
            )
            prev_ver_ts = (
                str(prev_ver.get("reverified_at") or prev_ver.get("verified_at"))
                if isinstance(prev_ver, dict) and (prev_ver.get("reverified_at") or prev_ver.get("verified_at"))
                else (
                    datetime.datetime.fromtimestamp(float(job_end_epoch), tz=datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                    if isinstance(job_end_epoch, (int, float)) else None
                )
            )
            prev_had_rules = isinstance(prev_ver, dict) and isinstance((prev_ver.get("checked") or {}).get("rules"), dict)
            rules_missing_or_broken = bool(rules_loaded.error) or (prev_had_rules and rules_loaded.rules is None)
            cur_bp_max = (
                rules_loaded.rules.no_bulk_pull.max_bytes
                if (rules_loaded.rules and rules_loaded.rules.no_bulk_pull)
                else None
            )
            if remote and prev_ver is not None:
                new_ver = merge_remote_reverify(
                    raw_new_ver,
                    prev_ver,
                    report=report,
                    hosts=ssh_hosts_list,
                    gq_root=gq_root,
                    prev_verified_at=prev_ver_ts,
                    missing_scripts=ev.missing_scripts,
                    rules_missing_or_broken=rules_missing_or_broken,
                    current_bulk_pull_max_bytes=cur_bp_max,
                )
            elif remote:
                new_ver = raw_new_ver
            else:
                new_ver = merge_offline_reverify(
                    raw_new_ver, prev_ver,
                    hosts=ssh_hosts_list, prev_verified_at=prev_ver_ts,
                    static_only=use_static_only, report=report,
                    missing_scripts=ev.missing_scripts,
                    rules_missing_or_broken=rules_missing_or_broken,
                    current_bulk_pull_max_bytes=cur_bp_max,
                )
            new_ver["reverified_at"] = now_iso
            new_ver["tool_version"] = ztc_workfusion.__version__
            new_ver["reverify_mode"] = "remote" if remote else "offline"
            if rules_sha:
                new_ver["rules_sha256"] = rules_sha

            after_details = extract_flag_details(new_ver)
            new_brief = result_brief(report, new_ver)
            reverify_meta_keys = ("reverified_at", "flags_blocking_before", "cleared_codes")
            raw_st_brief = st.get("brief")
            st_brief_base = (
                {k: v for k, v in raw_st_brief.items() if k not in reverify_meta_keys}
                if isinstance(raw_st_brief, dict) else raw_st_brief
            )
            is_changed = (_ver_signature(prev_ver) != _ver_signature(new_ver)) or (st_brief_base != new_brief)

            after_codes = [d["code"] for d in after_details]
            prev_texts = {(d["code"], d["text"]) for d in prev_details}
            after_texts = {(d["code"], d["text"]) for d in after_details}
            cleared_flags = [
                {"code": d["code"], "severity": d["severity"], "text": d["text"]}
                for d in prev_details if (d["code"], d["text"]) not in after_texts
            ]
            added_flags = [
                {"code": d["code"], "severity": d["severity"], "text": d["text"]}
                for d in after_details if (d["code"], d["text"]) not in prev_texts
            ]
            remaining_blocking = [
                {"code": d["code"], "text": d["text"], "origin": d.get("origin")}
                for d in after_details if d["severity"] == "blocking"
            ]

            wrote = False
            if not dry_run and is_changed:
                lock = FileLock(files.runner_lock)
                if not lock.acquire(timeout=0.0):
                    skipped_rows.append({"job_id": jid, "reason": "runner lock held"})
                    continue
                try:
                    st_locked = read_status(files)
                    # Note: do NOT call runner_alive(files) here because WE currently hold files.runner_lock!
                    if (not is_terminal_value(st_locked.get("status"))
                            or job_effectively_parked(files, st_locked)):
                        skipped_rows.append({
                            "job_id": jid,
                            "reason": f"active job (status={st_locked.get('status') or 'unknown'})",
                        })
                        continue
                    full_locked = read_json(files.full_result, default=None)
                    if not isinstance(full_locked, dict):
                        skipped_rows.append({"job_id": jid, "reason": "corrupt full_result.json"})
                        continue
                    prev_locked = full_locked.get("verification")
                    if _ver_signature(prev_locked) != _ver_signature(prev_ver):
                        skipped_rows.append({"job_id": jid, "reason": "verification modified concurrently"})
                        continue
                    if isinstance(prev_locked, dict):
                        prev_tv = (
                            _clean_version(prev_locked.get("tool_version"))
                            or _clean_version(full_locked.get("tool_version"))
                            or _clean_version(st_locked.get("tool_version"))
                        )
                        hist = full_locked.get("verification_history")
                        hist_list = list(hist) if isinstance(hist, list) else []
                        hist_list.append({
                            "archived_at": now_iso,
                            "archived_by_version": ztc_workfusion.__version__,
                            "tool_version": prev_tv,
                            "mode": "remote" if remote else "offline",
                            "rules_sha256": rules_sha,
                            "verification": prev_locked,
                        })
                        full_locked["verification_history"] = hist_list[-50:]
                    full_locked["verification"] = new_ver
                    # Write full_result.json first, then status.json (atomic commit order)
                    atomic_write_json(files.full_result, full_locked)
                    prev_locked_brief = st_locked.get("brief") if isinstance(st_locked.get("brief"), dict) else {}
                    raw_prev_bb = prev_locked_brief.get("flags_blocking")
                    if isinstance(raw_prev_bb, int) and not isinstance(raw_prev_bb, bool) and raw_prev_bb >= 0:
                        flags_blocking_before = raw_prev_bb
                    else:
                        flags_blocking_before = sum(1 for d in prev_details if d["severity"] == "blocking")
                    after_code_set = set(after_codes)
                    cleared_codes_list = [c for c in dict.fromkeys(prev_codes) if c not in after_code_set]
                    written_brief = dict(new_brief)
                    written_brief["reverified_at"] = now_iso
                    written_brief["flags_blocking_before"] = flags_blocking_before
                    written_brief["cleared_codes"] = cleared_codes_list
                    st_locked["brief"] = written_brief
                    write_status(files, st_locked)
                    wrote = True
                    written_count += 1
                    skey = st_locked.get("session_key") or spec.get("session_key")
                    if isinstance(skey, str) and skey.strip() and self.config.state_dir.exists():
                        try:
                            update_workstream(
                                state_dir=self.config.state_dir,
                                locks_dir=self.config.locks_dir,
                                jobs_index_dir=self.config.jobs_index_dir,
                                session_key=skey,
                                extra_job_dirs=(files.dir,),
                            )
                        except Exception:  # noqa: BLE001
                            pass
                finally:
                    lock.release()

            # Record aggregate counters only once the job is confirmed not skipped
            b_before = sum(1 for d in prev_details if d["severity"] == "blocking")
            i_before = sum(1 for d in prev_details if d["severity"] != "blocking")
            b_after = sum(1 for d in after_details if d["severity"] == "blocking")
            i_after = sum(1 for d in after_details if d["severity"] != "blocking")
            blocking_before_total += b_before
            info_before_total += i_before
            blocking_after_total += b_after
            info_after_total += i_after
            for d in prev_details:
                c = d["code"]
                counts_before_by_code[c] = counts_before_by_code.get(c, 0) + 1
                jobs_before_by_code.setdefault(c, set()).add(jid)
            for d in after_details:
                c = d["code"]
                counts_after_by_code[c] = counts_after_by_code.get(c, 0) + 1
                jobs_after_by_code.setdefault(c, set()).add(jid)
            if is_changed:
                changed_count += 1
            else:
                unchanged_count += 1

            results_rows.append({
                "job_id": jid,
                "status": status_val,
                "title": str(st.get("title") or spec.get("task_title") or "")[:70],
                "before_blocking": b_before,
                "before_info": i_before,
                "after_blocking": b_after,
                "after_info": i_after,
                "before_codes": prev_codes,
                "after_codes": after_codes,
                "cleared_flags": cleared_flags,
                "added_flags": added_flags,
                "remaining_blocking": remaining_blocking,
                "changed": is_changed,
                "written": wrote,
            })

        all_seen_codes = sorted(
            set(counts_before_by_code) | set(counts_after_by_code),
            key=lambda c: (-counts_before_by_code.get(c, 0), -counts_after_by_code.get(c, 0), c),
        )
        code_summary = [
            {
                "code": c,
                "severity": FLAG_SEVERITIES.get(c, "blocking"),
                "before_count": counts_before_by_code.get(c, 0),
                "after_count": counts_after_by_code.get(c, 0),
                "before_jobs": len(jobs_before_by_code.get(c, set())),
                "after_jobs": len(jobs_after_by_code.get(c, set())),
            }
            for c in all_seen_codes
        ]

        return {
            "dry_run": dry_run,
            "mode": "remote" if remote else "offline",
            "tool_version": ztc_workfusion.__version__,
            "since": since_clean,
            "workspace": str(ws_path) if ws_path is not None else None,
            "codes_filter": sorted(code_filter) if code_filter else None,
            "jobs_reverified": len(results_rows),
            "jobs_changed": changed_count,
            "jobs_unchanged": unchanged_count,
            "jobs_written": written_count,
            "jobs_filtered_out": filtered_out,
            "jobs_skipped": len(skipped_rows),
            "blocking_before_total": blocking_before_total,
            "blocking_after_total": blocking_after_total,
            "info_before_total": info_before_total,
            "info_after_total": info_after_total,
            "code_summary": code_summary,
            "jobs": results_rows,
            "skipped": skipped_rows,
        }

    def digest(
        self,
        *,
        scope: str = "this_session",
        include_running: bool = True,
        mark_seen: bool = True,
        max_bytes: int = DEFAULT_DIGEST_MAX_BYTES,
        session_id: Optional[str] = None,
    ) -> str:
        """Render a compact digest of unseen finished jobs and (optionally) active jobs."""
        sc = str(scope or "this_session").strip().lower()
        if sc not in ("this_session", "all"):
            raise ValueError(f"scope must be 'this_session' or 'all', got {scope!r}.")
        note: Optional[str] = None
        filter_sid: Optional[str] = None
        filter_host: Optional[str] = None
        if sc == "all":
            bucket_key = ALL_SCOPE_KEY
            scope_label = "all"
        else:
            det_sid = session_id.strip() if isinstance(session_id, str) and session_id.strip() else None
            det_host: Optional[str] = None
            if det_sid is None:
                orig = claude_origin.find_host_origin(host_client=self.config.host_client)
                if isinstance(orig, dict) and isinstance(orig.get("session_id"), str) and orig["session_id"].strip():
                    det_sid = orig["session_id"].strip()
                    det_host = (
                        str(orig.get("host") or "").strip().lower()
                        or (self.config.host_client if self.config.host_client != "auto" else None)
                    )
            else:
                det_host = "claude" if self.config.host_client == "claude" else self.config.host_client
            if det_sid:
                bucket_key = digest_bucket_key(det_sid, host=det_host)
                filter_sid = det_sid
                filter_host = det_host
                scope_label = digest_scope_label(bucket_key)
            else:
                bucket_key = ALL_SCOPE_KEY
                scope_label = "all"
                note = digest_fallback_note(self.config.host_client)

        seen_map = read_digest_seen(self.config.digest_seen_file)
        seen_ids = set(seen_map.get(bucket_key, []))
        seen_attempts = read_digest_seen_attempts(self.config.digest_seen_file).get(bucket_key, {})
        watermark = read_digest_watermarks(self.config.digest_seen_file).get(bucket_key)
        finished: list[dict[str, Any]] = []
        active: list[dict[str, Any]] = []
        parked: list[dict[str, Any]] = []
        ws_candidates: list[Path] = []
        if self.config.default_workspace:
            ws_candidates.append(Path(self.config.default_workspace))
        now = time.time()

        for jid in reversed(self.store.all_ids()):
            try:
                files = self._files(jid)
                if files is None:
                    continue
                st = read_status(files)
                if not is_terminal_value(st.get("status")):
                    self.snapshot(jid)  # convert dead orphan runners to terminal (keeps recoverable PARKED)
                    st = read_status(files)
                if filter_sid is not None:
                    idx_ent = self.store.read_entry(jid)
                    if not job_matches_session(st, filter_sid, index_entry=idx_ent, host=filter_host):
                        continue
                if files.dir.parent.name == "jobs" and files.dir.parent.parent.name == ".workfusion":
                    ws_candidates.append(files.dir.parent.parent.parent)
                status_val = st.get("status")
                cur_att = int(st.get("attempt") or 1)
                if is_terminal_value(status_val):
                    if is_job_seen(jid, seen_ids, watermark, attempt=cur_att, seen_attempts=seen_attempts):
                        continue
                    full = read_json(files.full_result, default=None)
                    full_dict = (
                        full
                        if isinstance(full, dict)
                        and int(full.get("attempt") or 1) == cur_att
                        else None
                    )
                    finished.append(build_finished_item(
                        jid, st, full_dict, str(files.full_result),
                        resolved=(read_resolution(files, current_attempt=cur_att) is not None),
                        now_epoch=now,
                        server_version=self._server_version_for(files, st, full_dict),
                    ))
                elif include_running:
                    sv = self._server_version_for(files, st)
                    if job_effectively_parked(files, st):
                        st_view = dict(st)
                        if not isinstance(st_view.get("parked"), dict):
                            pobj = self._parked_dict_for(files, st)
                            if pobj is not None:
                                st_view["parked"] = pobj
                        parked.append(build_parked_item(
                            jid, st_view, now_epoch=now, runner_is_alive=runner_alive(files),
                            server_version=sv,
                        ))
                    else:
                        active.append(build_active_item(jid, st, now_epoch=now, server_version=sv))
            except Exception:  # noqa: BLE001 - one corrupt job must never break the digest
                continue

        notes_count = count_inbox_notes(ws_candidates)
        finished.sort(key=lambda it: (float(it.get("finished_at") or 0.0), str(it["job_id"])), reverse=True)
        text, shown_ids = render_digest(
            scope_label=scope_label,
            finished=finished,
            active=active,
            include_running=bool(include_running),
            mark_seen=bool(mark_seen),
            max_bytes=int(max_bytes),
            note=note,
            parked=parked,
            notes_inbox_count=notes_count,
        )
        if mark_seen and shown_ids:
            shown_set = set(shown_ids)
            shown_att_map = {
                str(it["job_id"]): int(it.get("attempt") or 1)
                for it in finished
                if str(it.get("job_id")) in shown_set
            }
            try:
                mark_digest_seen(
                    self.config.digest_seen_file, self.config.digest_seen_lock,
                    bucket_key, shown_ids, attempt_by_job=shown_att_map,
                )
            except (OSError, TimeoutError):
                pass
        return text

    def notes_action(
        self,
        action: str = "list",
        ids: Optional[list[str]] = None,
        workspace_dir: Optional[str] = None,
        target: Optional[str] = None,
    ) -> tuple[bool, dict[str, Any]]:
        """List, accept (append under `## Learned facts` in target), or reject workspace inbox notes."""
        act = str(action or "list").strip().lower()
        if act not in ("list", "accept", "reject"):
            return False, {"error": f"Unsupported action '{action}'. Use 'list', 'accept', or 'reject'."}
        try:
            ws = self._resolve_workspace(workspace_dir)
        except ValueError as exc:
            return False, {"error": str(exc)}
        if act == "list":
            p = inbox_path(ws)
            entries = list_inbox_notes(ws)
            return True, {
                "action": "list",
                "workspace_dir": str(ws),
                "inbox_file": str(p),
                "count": len(entries),
                "notes": entries,
            }
        id_list = list(ids) if ids is not None else []
        if not id_list:
            return False, {"error": f"ids must be a non-empty list for action='{act}'."}
        try:
            if act == "accept":
                tf = Path(target) if (target and str(target).strip()) else None
                res = accept_inbox_notes(ws, id_list, target_file=tf, locks_dir=self.config.locks_dir)
                ok = bool(res["accepted_ids"]) or not res["not_found"]
                if not ok:
                    res["error"] = f"No matching note id(s) found: {', '.join(res['not_found'])}."
                return ok, res
            res = reject_inbox_notes(ws, id_list)
            ok = bool(res["rejected_ids"]) or not res["not_found"]
            if not ok:
                res["error"] = f"No matching note id(s) found: {', '.join(res['not_found'])}."
            return ok, res
        except (ValueError, OSError, TimeoutError) as exc:
            return False, {"error": str(exc)}

    def workstreams_view(
        self,
        *,
        key: Optional[str] = None,
        since_days: Optional[float] = DEFAULT_WORKSTREAMS_SINCE_DAYS,
        max_bytes: int = DEFAULT_WORKSTREAMS_MAX_BYTES,
    ) -> tuple[bool, str, Any]:
        """Return `(ok, text_output, structured_data)` for all workstreams or a single `key`."""
        if key is not None and str(key).strip():
            found, text, data = read_workstream_detail(
                self.config.state_dir, str(key).strip(), max_bytes=int(max_bytes),
            )
            return found, text, data
        now_ep = time.time()
        text = format_workstreams_overview(
            self.config.state_dir, since_days=since_days, max_bytes=int(max_bytes), now_epoch=now_ep,
        )
        filtered, _ = filter_workstreams_by_age(
            load_all_workstreams(self.config.state_dir), since_days=since_days, now_epoch=now_ep,
        )
        return True, text, filtered

    def rebuild_workstreams(self) -> dict[str, Any]:
        """Regenerate all `<state_dir>/workstreams/<slug>.{md,json}` files from the global job index."""
        return rebuild_all_workstreams(
            state_dir=self.config.state_dir,
            locks_dir=self.config.locks_dir,
            jobs_index_dir=self.config.jobs_index_dir,
        )

    def manage_sessions(self, action: str = "list", session_key: Optional[str] = None) -> dict[str, Any]:
        act = (action or "").strip().lower()
        if act == "list":
            return {"sessions": self.sessions.list_all()}
        if act == "reset":
            if not session_key or not session_key.strip():
                return {"error": "session_key is required when action='reset'."}
            return {"action": "reset", "session_key": session_key.strip(),
                    "removed": self.sessions.reset(session_key.strip())}
        return {"error": f"Unsupported action '{action}'. Use 'list' or 'reset'."}

    def list_servers(self, *, include_dead: bool = False) -> dict[str, Any]:
        """List MCP server heartbeat records under `<state_dir>/servers/` and compare to on-disk version."""
        return list_server_heartbeats(
            self.config.servers_dir,
            state_dir=self.config.state_dir,
            include_dead=include_dead,
        )

    def probe_gpu_now(self, host: Optional[str] = None, timeout: float = 15.0) -> tuple[bool, dict[str, Any]]:
        """Probe remote GPU/gq status immediately and atomically update `<state_dir>/gpu_status.json`."""
        chosen = (host or "").strip()
        if chosen:
            match = next((h for h in self.config.allowed_ssh_hosts if h.lower() == chosen.lower()), None)
            if match is None:
                allowed = ", ".join(self.config.allowed_ssh_hosts) or "(none configured; set ZTC_WF_ALLOWED_SSH_HOSTS)"
                return False, {"error": f"SSH host '{chosen}' is not allowed. Allowed: {allowed}."}
            chosen = match
        elif self.config.default_ssh_hosts:
            chosen = self.config.default_ssh_hosts[0]
        else:
            return False, {
                "error": "No default SSH host configured. Set ZTC_WF_ALLOWED_SSH_HOSTS / ZTC_WF_DEFAULT_SSH_HOSTS.",
            }
        default_host = self.config.default_ssh_hosts[0] if self.config.default_ssh_hosts else None
        is_default_host = default_host is None or chosen.lower() == default_host.lower()
        _, record = poll_once_if_stale(
            status_file=self.config.gpu_status_file,
            lock_file=self.config.gpu_poll_lock,
            host=chosen,
            gq_root=self.config.gq_root,
            interval_seconds=max(1.0, float(self.config.gpu_poll_seconds or 60)),
            force=True,
            timeout=timeout,
            write_file=is_default_host,
        )
        assert record is not None
        return bool(record.get("ok")), record

    # ------------------------------------------------------------------ artifact reader (v1.7.0)
    def read_artifact(
        self,
        job_id: str,
        target: str = "full_result",
        offset_bytes: int = 0,
        max_bytes: int = 16000,
    ) -> tuple[bool, dict[str, Any]]:
        """Read-only, path-contained inspection of full_result, logs, prompt, stream tail, or artifacts/*.

        Never follows symlinks/reparse points, never escapes `<job_dir>`, never reads `spec.json` or
        `colab_relay/`, and redacts emails/secrets. Returns `(ok, payload)`.
        """
        jid = str(job_id or "").strip()
        if not JOB_ID_RE.match(jid):
            return False, {"job_id": jid, "error": f"Invalid job_id '{jid}'."}
        files = self._files(jid)
        if files is None:
            return False, {"job_id": jid, "error": f"Unknown job_id '{jid}'."}
        if files.dir.is_symlink() or _is_reparse_point_win(files.dir):
            return False, {"job_id": jid, "error": "Refused job directory traversing symlink/reparse point."}

        if isinstance(offset_bytes, bool) or isinstance(max_bytes, bool):
            return False, {"job_id": jid, "error": "offset_bytes and max_bytes must be integers."}
        try:
            off = max(0, int(offset_bytes))
            cap = max(256, min(int(max_bytes), 32000))
        except (TypeError, ValueError):
            return False, {"job_id": jid, "error": "offset_bytes and max_bytes must be valid integers."}

        raw_target = str(target or "full_result").strip()
        if not raw_target or any(ord(ch) < 32 or ord(ch) == 127 for ch in raw_target):
            return False, {"job_id": jid, "error": f"Invalid target {target!r}."}

        named_map: dict[str, Path] = {
            "full_result": files.full_result,
            "status": files.status,
            "prompt": files.prompt,
            "runner_log": files.runner_log,
            "stderr": files.stderr,
        }
        art_root = files.dir / "artifacts"

        def _has_unsafe_link(root: Path, leaf: Path) -> bool:
            if _is_reparse_point_win(root) or root.is_symlink():
                return True
            try:
                rel = leaf.relative_to(root)
            except ValueError:
                return True
            cur = root
            for part in rel.parts:
                cur = cur / part
                if _is_reparse_point_win(cur) or cur.is_symlink():
                    return True
            return not _path_is_within(leaf, root)

        if raw_target == "list_artifacts":
            std_files: list[dict[str, Any]] = []
            for label, fp in (*named_map.items(), ("stream_tail", files.stream)):
                try:
                    if fp.is_file() and not fp.is_symlink() and not _is_reparse_point_win(fp):
                        std_files.append({"target": label, "size_bytes": fp.stat().st_size})
                except OSError:
                    continue
            artifacts_list: list[dict[str, Any]] = []
            truncated_listing = False
            if art_root.is_dir() and not art_root.is_symlink() and not _is_reparse_point_win(art_root):
                for dirpath, dirnames, filenames in os.walk(art_root, followlinks=False):
                    dp = Path(dirpath)
                    dirnames[:] = sorted(
                        d for d in dirnames
                        if not (dp / d).is_symlink() and not _is_reparse_point_win(dp / d)
                    )
                    for fn in sorted(filenames):
                        fp = dp / fn
                        if fp.is_symlink() or _is_reparse_point_win(fp):
                            continue
                        try:
                            st_art = fp.stat()
                            if st_art.st_nlink > 1:
                                continue
                            rel_p = fp.relative_to(art_root).as_posix()
                            sz = st_art.st_size
                        except (OSError, ValueError):
                            continue
                        artifacts_list.append({"path": f"artifacts/{rel_p}", "size_bytes": sz})
                        if len(artifacts_list) >= 500:
                            truncated_listing = True
                            break
                    if truncated_listing:
                        break
            out_list: dict[str, Any] = {
                "job_id": jid,
                "target": "list_artifacts",
                "files": std_files,
                "artifacts": artifacts_list,
            }
            if truncated_listing:
                out_list["truncated_listing"] = True
            return True, out_list

        if raw_target == "stream_tail":
            fp = files.stream
            if not fp.is_file():
                return False, {"job_id": jid, "target": raw_target, "error": "stream.ndjson does not exist yet."}
            if fp.is_symlink() or _is_reparse_point_win(fp):
                return False, {"job_id": jid, "target": raw_target, "error": "Refused symlink/reparse point."}
            try:
                total = fp.stat().st_size
                start = max(0, total - cap)
                pre_start = max(0, start - _ARTIFACT_REDACT_CTX_BYTES)
                with open(fp, "rb") as fh:
                    fh.seek(pre_start)
                    pre_b = fh.read(start - pre_start) if start > pre_start else b""
                    raw_b = fh.read(cap)
            except OSError as exc:
                return False, {"job_id": jid, "target": raw_target, "error": f"Could not read stream: {exc}"}
            aligned_b, lead_skip = _align_utf8_slice(raw_b, trim_leading=(start > 0), trim_trailing=False)
            aligned_off = start + lead_skip
            pre_full_b = pre_b + raw_b[:lead_skip]
            pre_aligned, _ = _align_utf8_slice(pre_full_b, trim_leading=(pre_start > 0), trim_trailing=False)
            text = _redact_artifact_window(
                pre_aligned.decode("utf-8", errors="replace"),
                aligned_b.decode("utf-8", errors="replace"),
                "",
            )
            return True, {
                "job_id": jid,
                "target": raw_target,
                "path": fp.name,
                "total_bytes": total,
                "offset_bytes": aligned_off,
                "returned_bytes": len(aligned_b),
                "eof": True,
                "next_offset_bytes": total,
                "content": text,
            }

        if raw_target in named_map:
            fp = named_map[raw_target]
            display_path = fp.name
            if not fp.is_file():
                return False, {
                    "job_id": jid,
                    "target": raw_target,
                    "error": f"Target '{raw_target}' ({fp.name}) does not exist for job '{jid}'.",
                }
            if fp.is_symlink() or _is_reparse_point_win(fp) or not _path_is_within(fp, files.dir):
                return False, {"job_id": jid, "target": raw_target, "error": "Refused symlink/reparse point."}
        else:
            norm_rel = raw_target.replace("\\", "/")
            if norm_rel.startswith("/") or ":" in norm_rel or not norm_rel.startswith("artifacts/"):
                return False, {
                    "job_id": jid,
                    "target": raw_target,
                    "error": "Artifact target must be a named target or relative path starting with 'artifacts/'.",
                }
            rel_body = norm_rel[len("artifacts/"):]
            parts = [p for p in rel_body.split("/") if p]
            if not parts or any(p in (".", "..") or _WIN_RESERVED_DEVICE_RE.match(p) for p in parts):
                return False, {
                    "job_id": jid,
                    "target": raw_target,
                    "error": f"Refused unsafe or disallowed artifact target {raw_target!r}.",
                }
            fp = art_root.joinpath(*parts)
            display_path = "artifacts/" + "/".join(parts)
            if not art_root.is_dir():
                return False, {"job_id": jid, "target": raw_target, "error": "artifacts/ directory does not exist."}
            if _has_unsafe_link(art_root, fp):
                return False, {
                    "job_id": jid,
                    "target": raw_target,
                    "error": "Refused artifact path escaping artifacts/ or traversing symlink/reparse point.",
                }
            if not fp.is_file():
                return False, {
                    "job_id": jid,
                    "target": raw_target,
                    "error": f"Artifact '{display_path}' not found.",
                }
            try:
                if fp.stat().st_nlink > 1:
                    return False, {
                        "job_id": jid,
                        "target": raw_target,
                        "error": f"Refused hardlinked artifact '{display_path}'.",
                    }
            except OSError as exc:
                return False, {"job_id": jid, "target": raw_target, "error": f"Could not stat '{display_path}': {exc}"}

        try:
            total = fp.stat().st_size
            actual_off = min(off, total)
            pre_start = max(0, actual_off - _ARTIFACT_REDACT_CTX_BYTES)
            with open(fp, "rb") as fh:
                if pre_start > 0:
                    fh.seek(pre_start)
                pre_b = fh.read(actual_off - pre_start) if actual_off > pre_start else b""
                raw_b = fh.read(cap)
                post_b = fh.read(_ARTIFACT_REDACT_CTX_BYTES) if (actual_off + len(raw_b)) < total else b""
        except OSError as exc:
            return False, {"job_id": jid, "target": raw_target, "error": f"Could not read '{display_path}': {exc}"}
        reached_eof = (actual_off + len(raw_b)) >= total
        aligned_b, lead_skip = _align_utf8_slice(
            raw_b,
            trim_leading=(actual_off > 0),
            trim_trailing=(not reached_eof),
        )
        aligned_off = actual_off + lead_skip
        next_off = aligned_off + len(aligned_b)
        pre_full_b = pre_b + raw_b[:lead_skip]
        post_full_b = raw_b[lead_skip + len(aligned_b):] + post_b
        pre_aligned, _ = _align_utf8_slice(pre_full_b, trim_leading=(pre_start > 0), trim_trailing=False)
        post_aligned, _ = _align_utf8_slice(
            post_full_b, trim_leading=False, trim_trailing=((next_off + len(post_full_b)) < total)
        )
        text = _redact_artifact_window(
            pre_aligned.decode("utf-8", errors="replace"),
            aligned_b.decode("utf-8", errors="replace"),
            post_aligned.decode("utf-8", errors="replace"),
        )
        return True, {
            "job_id": jid,
            "target": raw_target,
            "path": display_path,
            "total_bytes": total,
            "offset_bytes": aligned_off,
            "returned_bytes": len(aligned_b),
            "eof": next_off >= total,
            "next_offset_bytes": next_off,
            "content": text,
        }

    # ------------------------------------------------------------------ health
    async def _run(
        self, cmd: list[str], timeout: float, *, engine: Optional[str] = None
    ) -> tuple[Optional[int], str, str]:
        try:
            env = build_clean_worker_env(engine=engine)
            proc = await asyncio.create_subprocess_exec(
                *cmd, stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE, env=env,
                creationflags=_NO_WINDOW if os.name == "nt" else 0)
        except OSError as exc:
            return None, "", str(exc)
        try:
            out, err = await asyncio.wait_for(proc.communicate(), timeout=timeout)
        except asyncio.TimeoutError:
            kill_process_tree(proc.pid)
            return None, "", f"timeout after {timeout}s"
        return proc.returncode, out.decode("utf-8", "replace"), err.decode("utf-8", "replace")

    async def _fuse_registered(self) -> Optional[bool]:
        ts, val = self._fuse_cache
        if val is not None and time.monotonic() - ts < 600:
            return val
        rc, out, _ = await self._run(self.config.agy_argv() + ["mcp", "list"], 15, engine=ENGINE_AGY)
        if rc != 0:
            val = None
        else:
            target = self.config.fuse_mcp_name.strip().lower()
            found_enabled: Optional[bool] = False
            for ln in out.splitlines():
                parts = ln.strip().split()
                if not parts:
                    continue
                if parts[0].lower() == target:
                    low_tokens = [p.lower() for p in parts[1:]]
                    found_enabled = not any(tok in ("disabled", "off", "false") for tok in low_tokens)
                    break
            val = found_enabled
        self._fuse_cache = (time.monotonic(), val)
        return val

    def _fuse_timeout(self) -> Optional[int]:
        """Seconds after which agy cuts a call to the fuse server off: its `timeoutSeconds` in agy's MCP registry,
        or agy's default when the key is absent. None if the registry cannot be read or has no such entry."""
        return read_mcp_timeout(self.config.agy_mcp_config, self.config.fuse_mcp_name)

    def _settings_problem(self) -> Optional[str]:
        p = self.config.agy_settings_path
        if not p.exists():
            return "missing"
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            return f"invalid JSON: {exc}"
        if not isinstance(data, dict):
            return "not a JSON object"
        if any(k.startswith("$") for k in data):
            return "contains '$'-keys; agy rejects them (unknown setting)"
        if data.get("toolPermission") != "always-proceed":
            return "toolPermission is not 'always-proceed'; headless runs fall back to request-review"
        return None

    async def _codex_health(self) -> dict[str, Any]:
        """codex engine state: availability, version, login yes/no (+ plan if printed), whitelist. The raw
        `codex login status` text is never returned (it can contain the account e-mail)."""
        argv = self.config.codex_argv()
        out: dict[str, Any] = {
            "models": list(self.config.codex_models),
            "max_concurrent": self.config.codex_max_concurrent,
            "available": False,
        }
        if not self.config.codex_models:
            out["note"] = "no GPT/codex model is whitelisted (set ZTC_WF_CODEX_MODELS)"
        if not argv:
            out["error"] = "codex CLI not found (PATH or ZTC_WF_CODEX)"
            return out
        out["executable"] = Path(argv[-1]).name
        ok, ver, err = await asyncio.to_thread(probe_codex_version, argv, 15.0)
        out["available"] = ok
        out["version"] = ver if ok else None
        if not ok:
            out["error"] = redact_emails(err or "")[-200:]
            return out
        vt = codex_version_tuple(ver)
        if vt is None or vt < MIN_CODEX_VERSION:
            out["warning"] = (f"codex-cli {ver or '?'} is older than {'.'.join(map(str, MIN_CODEX_VERSION))}: "
                              "current GPT models may be rejected (model_not_in_accessible_catalog); point "
                              "ZTC_WF_CODEX to a newer codex.exe")
        login = await asyncio.to_thread(probe_codex_login, argv, 20.0)
        out["logged_in"] = login.get("logged_in")
        if login.get("method"):
            out["login_method"] = login["method"]
        if login.get("plan"):
            out["plan"] = login["plan"]
        home = Path(os.environ.get("CODEX_HOME") or (Path.home() / ".codex"))
        out["user_agents_md_present"] = (home / "AGENTS.md").is_file()
        return out

    async def health_check(
        self, deep: bool = False, *, client_mismatch_warning: Optional[str] = None
    ) -> dict[str, Any]:
        argv = self.config.agy_argv()
        fuse_limit = self._fuse_timeout()

        async def _disabled_codex() -> dict[str, Any]:
            return {
                "enabled": False,
                "available": False,
                "models": [],
                "max_concurrent": self.config.codex_max_concurrent,
                "note": f"disabled for host_client='{self.config.host_client}' (anti-recursion)",
            }

        async def _disabled_gwb() -> dict[str, Any]:
            return {
                "enabled": False,
                "available": False,
                "ready": False,
                "models": [],
                "max_concurrent": self.config.gemini_web_max_concurrent,
            }

        agy_probe_t = asyncio.to_thread(probe_agy_version, argv, 15.0)
        srv_info_t = asyncio.to_thread(self.list_servers)
        drive_t = asyncio.to_thread(check_data_drive_health, self.config, timeout=12.0)
        cs_t = asyncio.to_thread(_probe_claude_session_health)
        orig_t = asyncio.to_thread(_detect_host_origin_record, self.config.host_client)
        cdx_t = self._codex_health() if self.config.engine_allowed(ENGINE_CODEX) else _disabled_codex()
        gwb_t = self._gemini_web_health() if self.config.engine_allowed(ENGINE_GEMINI_WEB) else _disabled_gwb()

        (agy_ok, agy_ver, agy_err), srv_info, drive_health, cs_health, orig_health, cdx_health, gwb_health = await asyncio.gather(
            agy_probe_t, srv_info_t, drive_t, cs_t, orig_t, cdx_t, gwb_t
        )
        fuse_reg = (await self._fuse_registered()) if agy_ok else None

        res: dict[str, Any] = {
            "server": "ztc-workfusion",
            "version": ztc_workfusion.__version__,
            "on_disk_version": srv_info["on_disk_version"],
            "host_client": self.config.host_client,
            "allowed_engines": list(self.config.allowed_engines),
            "shell_kind": self.config.resolved_shell(),
            "agy_executable": argv[0] if not self.config.agy_command_prefix else " ".join(argv),
            "agy_available": agy_ok,
            "agy_version": agy_ver if agy_ok else None,
            "agy_error": None if agy_ok else agy_err,
            "allowed_models": list(self.config.allowed_models),
            "default_model": self.config.default_model,
            "max_return_bytes": self.config.max_return_bytes,
            "allowed_ssh_hosts": list(self.config.allowed_ssh_hosts),
            "default_ssh_hosts": list(self.config.default_ssh_hosts),
            "fuse_mcp_name": self.config.fuse_mcp_name,
            "fuse_mcp_registered": fuse_reg,
            "fuse_timeout_seconds": fuse_limit,
            "fuse_timeout_ok": None if fuse_limit is None else fuse_limit >= FUSE_MIN_TIMEOUT_S,
            "schema_ok": isinstance(read_json(self.config.schema_path), dict),
            "settings_problem": self._settings_problem(),
            "python_exe": self.config.python_exe,
            "state_dir": str(self.config.state_dir),
            "max_concurrent_jobs": self.config.max_concurrent_jobs,
            "normal_slots": self.config.max_concurrent_jobs,
            "reserved_slots": self.config.reserved_slots,
            "total_slots": self.config.max_concurrent_jobs + self.config.reserved_slots,
            "stall_seconds": self.config.stall_seconds,
            "stall_minutes": round(self.config.stall_seconds / 60.0, 2) if self.config.stall_seconds >= 60.0 else round(self.config.stall_seconds / 60.0, 4),
            "unattended_seconds": self.config.unattended_seconds,
            "max_continues": self.config.max_continues,
            "quota_poll_seconds": self.config.quota_poll_seconds,
            "quota_max_hours": self.config.quota_max_hours,
            "quota_resume_gap_seconds": self.config.quota_resume_gap_seconds,
        }
        ws = self.config.default_workspace
        rules_res = load_rules(self.config.rules_file, ws)
        res["rules_file"] = str(rules_res.path) if rules_res.path else None
        res["rules_ok"] = rules_res.ok
        res["rules_active"] = list(rules_res.active_names)
        res["rules_error"] = rules_res.error
        res["local_env_file"] = LOCAL_ENV_STATE.get("file")
        res["local_env_keys"] = list(LOCAL_ENV_STATE.get("keys") or [])
        if LOCAL_ENV_STATE.get("error"):
            res["local_env_error"] = LOCAL_ENV_STATE["error"]
        if ws:
            res["default_workspace"] = ws
            res["workspace_has_GEMINI_md"] = (Path(ws) / "GEMINI.md").is_file()
        active_rows = self.list_jobs(limit=20, active_only=True)["jobs"]
        res["active_jobs"] = active_rows
        parked_count = 0
        parked_needs_recovery = 0
        for jid in self.store.all_ids():
            jfiles = self._files(jid)
            if jfiles is None:
                continue
            jst = read_status(jfiles)
            if jst and job_effectively_parked(jfiles, jst):
                parked_count += 1
                if not runner_alive(jfiles):
                    parked_needs_recovery += 1
        res["parked_count"] = parked_count
        res["parked_needs_recovery"] = parked_needs_recovery
        res["saved_sessions"] = len(self.sessions.list_all())
        res["gpu_poll_seconds"] = self.config.gpu_poll_seconds
        res["gpu_status"] = gpu_status_summary(self.config.gpu_status_file)
        res["colab_cli_available"] = colab_cli_available(self.config)
        res["colab_quota_project_set"] = bool(self.config.colab_quota_project)
        res["colab_poll_seconds"] = self.config.colab_poll_seconds
        c_sum = colab_status_summary(self.config.colab_status_file)
        res["colab_status"] = c_sum
        gb_script = self.config.gpu_build_script
        gb_allowed = self.config.gpu_build_host in self.config.allowed_ssh_hosts
        gb_info: dict[str, Any] = {
            "host": self.config.gpu_build_host,
            "root": self.config.gpu_build_root,
            "host_allowed": gb_allowed,
            "script_path": gb_script,
            "script_available": bool(gb_script and Path(gb_script).is_file()),
            "jump_fallback": self.config.gpu_build_jump_fallback,
        }
        res["gpu_build"] = gb_info
        res["data_drive"] = drive_health
        res["claude_session"] = cs_health
        res["origin_session"] = orig_health
        res["codex"] = cdx_health
        res["servers"] = srv_info["servers"]
        res["live_servers"] = srv_info["live_count"]
        res["outdated_servers"] = srv_info["outdated_count"]
        if deep and agy_ok:
            rc, out, err = await self._run(argv + ["models"], 90, engine=ENGINE_AGY)
            listed = [m for m in self.config.allowed_models if m in out]
            res["agy_models_ok"] = rc == 0 and len(listed) == len(self.config.allowed_models)
            if not res["agy_models_ok"]:
                res["agy_models_error"] = (err or out)[-300:].strip()
        if deep:
            ssh: dict[str, Any] = {}
            for host in self.config.default_ssh_hosts:
                rc, out, err = await self._run(
                    ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", host, "hostname"], 40)
                ssh[host] = out.strip() if rc == 0 else f"FAILED: {(err or out).strip()[-200:]}"
            res["ssh"] = ssh
            if gb_allowed:
                ztc_bin = shlex.quote(f"{self.config.gpu_build_root}/bin/ztc-build")
                gb_rc, gb_out, gb_err = await self._run(
                    [
                        "ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
                        self.config.gpu_build_host,
                        f"test -x {ztc_bin} && echo READY || echo MISSING",
                    ],
                    25,
                )
                gb_text = (gb_out or gb_err).strip()
                gb_info["ztc_build_ready"] = (gb_rc == 0 and gb_text.splitlines()[-1].strip() == "READY") if gb_text else False
                gb_info["probe"] = gb_text[-200:] if gb_rc == 0 else f"FAILED: {gb_text[-200:]}"
        warnings: list[str] = []
        if client_mismatch_warning:
            warnings.append(client_mismatch_warning)
        if not self.config.allowed_ssh_hosts:
            warnings.append(
                "No SSH host is configured (local-only mode). Set ZTC_WF_ALLOWED_SSH_HOSTS "
                "(and ZTC_WF_GQ_ROOT if you use gq) to enable remote server tasks."
            )
        if rules_res.error:
            warnings.append(f"Research guardrails file invalid ({rules_res.path}): {rules_res.error}")
        if agy_ok:
            ver_warn = agy_version_warning(self.config.known_good_file, agy_ver)
            if ver_warn:
                warnings.append(ver_warn)
        on_disk_ver = srv_info.get("on_disk_version")
        hint_txt = outdated_hint_for_host(self.config.host_client)
        if srv_info["outdated_count"] > 0 and on_disk_ver:
            warnings.append(
                f"{srv_info['outdated_count']} live MCP server(s) older than on-disk version {on_disk_ver}: "
                f"{hint_txt}."
            )
        elif on_disk_ver and is_version_older(ztc_workfusion.__version__, on_disk_ver) is True:
            warnings.append(
                f"This MCP server is running version {ztc_workfusion.__version__} "
                f"(on-disk version is {on_disk_ver}): {hint_txt}."
            )
        if isinstance(c_sum, dict) and c_sum.get("error") and "orphan_suspect" in str(c_sum.get("error")):
            warnings.append(f"Colab runtime warning: {c_sum['error']}")
        if isinstance(res.get("codex"), dict) and res["codex"].get("warning") and self.config.codex_models:
            warnings.append(str(res["codex"]["warning"]))
        res["gemini_web"] = gwb_health
        if gwb_health.get("enabled"):
            if gwb_health.get("error"):
                warnings.append(f"gemini_web: {gwb_health['error']}")
            elif gwb_health.get("warning"):
                warnings.append(f"gemini_web: {gwb_health['warning']}")
        if warnings:
            res["warnings"] = warnings
        return res
