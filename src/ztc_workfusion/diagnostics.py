"""Zero-token stall diagnostics: Windows Job object CPU/IO deltas, agy_cli.log tail, remote ssh/scp parsing."""

from __future__ import annotations

import os
import re
from collections import deque
from pathlib import Path
from typing import Any, Callable, Optional

from .guardrails import (is_remote_spec, parse_transfer_args, shell_tokens, split_redirections,
                         split_segments, strip_command_wrappers, unwrap_ssh)
from .process_utils import KillOnCloseJob, sample_job_processes, utf8_size

DEFAULT_DIAG_MAX_BYTES = 3072
_RETENTION_S = 2100.0  # 35 min (> 30 min backstop window)
_MAX_PROCESS_ROWS = 12
_SECRET_PATTERNS = (
    re.compile(
        r"(?i)(\b(?:api[_-]?key|access[_-]?token|refresh[_-]?token|auth[_-]?token|"
        r"client[_-]?secret|secret[_-]?key|password|passwd|authorization|x-api-key)\s*[=:]\s*(?:bearer\s+)?)\S+"
    ),
    re.compile(r"(?i)(\bbearer\s+)[A-Za-z0-9._~+/=-]{8,}"),
    re.compile(r"(?i)(\bsshpass\s+-p\s*)\S+"),
    re.compile(r"(?i)([?&](?:key|token|api_key|access_token|secret)=)[^&\s]+"),
    re.compile(r"(?i)(\b(?:token|secret|pwd)\s*[=:]\s*)\S+"),
)


def redact_secrets(text: str) -> str:
    """Best-effort redaction of credential-like values before placing logs/commands in status.json."""
    out = text
    for pat in _SECRET_PATTERNS:
        out = pat.sub(r"\1[REDACTED]", out)
    return out


def _cut_str(text: str, max_bytes: int) -> str:
    raw = text.encode("utf-8", errors="replace")
    if len(raw) <= max_bytes:
        return text
    return raw[:max_bytes].decode("utf-8", errors="ignore") + "…[cut]"


def tail_log_lines(path: Path, count: int = 5, max_line_bytes: int = 200, read_window: int = 16384) -> list[str]:
    """Read the last `count` non-empty lines of `path` by seeking from EOF (bounded memory/I/O)."""
    try:
        with open(path, "rb") as fh:
            fh.seek(0, os.SEEK_END)
            size = fh.tell()
            if size <= 0:
                return []
            start = max(0, size - read_window)
            fh.seek(start)
            chunk = fh.read(size - start)
    except OSError:
        return []
    text = chunk.decode("utf-8", errors="replace")
    lines = text.splitlines()
    if start > 0 and len(lines) > 1:
        lines = lines[1:]  # drop partial leading line when we started mid-file
    non_empty = [ln.strip() for ln in lines if ln.strip()]
    return [_cut_str(redact_secrets(ln), max_line_bytes) for ln in non_empty[-count:]]


def extract_remote_info(command_line: Optional[str]) -> Optional[dict[str, str]]:
    """For an active ssh/scp/rsync command, extract `{kind, host, remote_command}`."""
    if not command_line or not isinstance(command_line, str):
        return None
    for seg in split_segments(command_line, split_pipe=True, dialect="pwsh"):
        args, _ = split_redirections(shell_tokens(seg, dialect="pwsh"))
        args = strip_command_wrappers(args)
        if not args:
            continue
        ssh_info = unwrap_ssh(args)
        if ssh_info is not None:
            host, remote_cmd = ssh_info
            return {
                "kind": "ssh",
                "host": _cut_str(host, 80),
                "remote_command": _cut_str(redact_secrets(remote_cmd), 400),
            }
        tr = parse_transfer_args(args)
        if tr is not None:
            tool, srcs, dst = tr
            host = ""
            for tok in (*srcs, dst):
                rs = is_remote_spec(tok)
                if rs is not None:
                    host = rs[0]
                    break
            if host:
                return {
                    "kind": tool,
                    "host": _cut_str(host, 80),
                    "remote_command": _cut_str(redact_secrets(seg), 400),
                }
    return None


def _delta_over(samples: deque[tuple[float, float, Optional[int]]], now: float, window_s: float,
                appeared_after_baseline: bool) -> tuple[float, Optional[int]]:
    """Compute `(cpu_delta, io_delta)` over the last `window_s` seconds for a single process."""
    if not samples:
        return 0.0, None
    _, cur_cpu, cur_io = samples[-1]
    cutoff = now - window_s
    if len(samples) == 1:
        if appeared_after_baseline and samples[0][0] >= cutoff:
            return round(max(0.0, cur_cpu), 3), (cur_io if cur_io is not None else None)
        return 0.0, (0 if cur_io is not None else None)
    # Pick the latest sample at or before `cutoff`; if the process is younger than `window_s`,
    # pick its first sample (or 0 baseline if it spawned after our first attempt sample).
    ref = None
    for entry in samples:
        if entry[0] <= cutoff:
            ref = entry
        else:
            break
    if ref is None:
        if appeared_after_baseline:
            return round(max(0.0, cur_cpu), 3), (cur_io if cur_io is not None else None)
        ref = samples[0]
    _, ref_cpu, ref_io = ref
    d_cpu = round(max(0.0, cur_cpu - ref_cpu), 3)
    d_io = max(0, cur_io - ref_io) if (cur_io is not None and ref_io is not None) else None
    return d_cpu, d_io


SamplerFn = Callable[[KillOnCloseJob], Optional[list[dict[str, Any]]]]
JobCpuSamplerFn = Callable[[KillOnCloseJob], Optional[float]]


class ProcessActivityTracker:
    """Samples processes in a `KillOnCloseJob` over time and tracks CPU/IO deltas plus exited
    non-agy child CPU increments over a rolling 30-minute window.

    When `job_cpu_sampler` is available (default on real `KillOnCloseJob` via
    `JobObjectBasicAccountingInformation`), short-lived children that spawn and exit between
    60-second snapshots are also captured as `max(0, d(job_total) - d(agy))`.
    """

    def __init__(
        self,
        sampler: Optional[SamplerFn] = None,
        job_cpu_sampler: Optional[JobCpuSamplerFn] = None,
    ) -> None:
        self._sampler: SamplerFn = sampler or sample_job_processes
        if job_cpu_sampler is not None:
            self._job_cpu_sampler: Optional[JobCpuSamplerFn] = job_cpu_sampler
        elif sampler is None:
            self._job_cpu_sampler = lambda j: j.total_cpu_seconds() if j is not None else None
        else:
            self._job_cpu_sampler = None
        # (pid, created) -> deque[(mono, cpu_s, io_bytes)]
        self._hist: dict[tuple[int, int], deque[tuple[float, float, Optional[int]]]] = {}
        self._appeared_after_baseline: set[tuple[int, int]] = set()
        self._last_cpu: dict[tuple[int, int], float] = {}
        self._non_agy_events: deque[tuple[float, float]] = deque()
        self._has_baseline = False
        self._sample_count = 0
        self._first_sample_mono: Optional[float] = None
        self._prev_job_cpu: Optional[float] = None
        self._prev_agy_cpu: Optional[float] = None
        self._last_sample: Optional[list[dict[str, Any]]] = None
        self._last_sample_mono: float = 0.0
        self._available: bool = False

    @property
    def available(self) -> bool:
        return self._available

    @property
    def sample_count(self) -> int:
        return self._sample_count

    def sample(self, job: KillOnCloseJob, now_mono: float, *, agy_pid: Optional[int]) -> Optional[list[dict[str, Any]]]:
        """Collect a fresh snapshot from `job` and update rolling CPU/IO history."""
        try:
            rows = self._sampler(job)
        except Exception:  # noqa: BLE001
            rows = None
        if rows is None or len(rows) == 0:
            return None
        job_total_cpu: Optional[float] = None
        if self._job_cpu_sampler is not None:
            try:
                job_total_cpu = self._job_cpu_sampler(job)
            except Exception:  # noqa: BLE001
                job_total_cpu = None
        self._available = True
        is_baseline = not self._has_baseline
        self._has_baseline = True
        self._sample_count += 1
        if self._first_sample_mono is None:
            self._first_sample_mono = now_mono
        self._last_sample_mono = now_mono
        seen_keys: set[tuple[int, int]] = set()
        cleaned: list[dict[str, Any]] = []
        per_proc_non_agy_inc = 0.0
        agy_cpu_now: Optional[float] = None
        for row in rows:
            if not isinstance(row, dict) or row.get("pid") is None:
                continue
            pid = int(row["pid"])
            created = int(row.get("created") or 0)
            cpu_s = max(0.0, float(row.get("cpu_seconds") or 0.0))
            raw_io = row.get("io_bytes")
            io_b = int(raw_io) if isinstance(raw_io, (int, float)) and not isinstance(raw_io, bool) else None
            name = str(row.get("name") or "")
            is_agy = agy_pid is not None and pid == int(agy_pid)
            if is_agy:
                agy_cpu_now = cpu_s
            key = (pid, created)
            seen_keys.add(key)
            dq = self._hist.get(key)
            if dq is None:
                dq = deque()
                self._hist[key] = dq
                if not is_baseline:
                    self._appeared_after_baseline.add(key)
                    if not is_agy and cpu_s > 0:
                        self._non_agy_events.append((now_mono, cpu_s))
                        per_proc_non_agy_inc += cpu_s
            else:
                prev_cpu = self._last_cpu.get(key, cpu_s)
                inc = cpu_s - prev_cpu
                if inc > 0 and not is_agy:
                    self._non_agy_events.append((now_mono, inc))
                    per_proc_non_agy_inc += inc
            self._last_cpu[key] = cpu_s
            dq.append((now_mono, cpu_s, io_b))
            cleaned.append({
                "pid": pid,
                "name": name,
                "created": created,
                "cpu_seconds": cpu_s,
                "io_bytes": io_b,
            })

        # Add any CPU burned by short-lived/exited non-agy children missed between snapshots.
        if (not is_baseline
                and job_total_cpu is not None and self._prev_job_cpu is not None
                and agy_cpu_now is not None and self._prev_agy_cpu is not None):
            job_inc = max(0.0, job_total_cpu - self._prev_job_cpu)
            agy_inc = max(0.0, agy_cpu_now - self._prev_agy_cpu)
            acct_non_agy_inc = max(0.0, job_inc - agy_inc)
            extra = acct_non_agy_inc - per_proc_non_agy_inc
            if extra > 0.001:
                self._non_agy_events.append((now_mono, extra))
        if job_total_cpu is not None:
            self._prev_job_cpu = job_total_cpu
        if agy_cpu_now is not None:
            self._prev_agy_cpu = agy_cpu_now

        self._last_sample = cleaned
        self._prune(now_mono, seen_keys)
        return cleaned

    def _prune(self, now_mono: float, live_keys: set[tuple[int, int]]) -> None:
        cutoff = now_mono - _RETENTION_S
        for key in list(self._hist):
            dq = self._hist[key]
            while len(dq) > 1 and dq[0][0] < cutoff and dq[1][0] <= cutoff:
                dq.popleft()
            if key not in live_keys and (not dq or dq[-1][0] < cutoff):
                del self._hist[key]
                self._appeared_after_baseline.discard(key)
                self._last_cpu.pop(key, None)
        while self._non_agy_events and self._non_agy_events[0][0] < cutoff:
            self._non_agy_events.popleft()

    def non_agy_cpu_delta(
        self,
        window_s: float,
        now_mono: float,
        *,
        require_two_samples: bool = False,
        attempt_age_s: Optional[float] = None,
    ) -> Optional[float]:
        """Total CPU seconds used by all non-agy processes (including exited ones) over `window_s`.
        Returns None if process accounting is unavailable or lacks enough history for a safe decision."""
        if not self._available:
            return None
        if require_two_samples and self._sample_count < 2:
            return None
        if (attempt_age_s is not None and attempt_age_s >= 180.0
                and self._first_sample_mono is not None):
            span = max(0.0, now_mono - self._first_sample_mono)
            needed = min(window_s, attempt_age_s) - 120.0
            if span < needed:
                return None
        cutoff = now_mono - window_s
        total = sum(inc for ts, inc in self._non_agy_events if ts >= cutoff)
        return round(total, 4)

    def top_non_agy(self, now_mono: float, *, agy_pid: Optional[int], limit: int = 3) -> list[str]:
        """Compact summary strings for the top non-agy CPU rows (for runner.log deferral notes)."""
        rows, _, _ = self.summarize(now_mono, agy_pid=agy_pid, max_rows=20)
        non_agy = [r for r in rows if not r.get("is_agy")]
        non_agy.sort(key=lambda r: (-float(r.get("cpu_delta_10m") or 0.0), -float(r.get("cpu_seconds") or 0.0)))
        return [
            f"{r['name'] or 'pid'}({r['pid']}):+{r['cpu_delta_10m']}s/10m"
            for r in non_agy[:limit]
        ]

    def summarize(self, now_mono: float, *, agy_pid: Optional[int],
                  max_rows: int = _MAX_PROCESS_ROWS) -> tuple[list[dict[str, Any]], int, Optional[float]]:
        """Return `(process_rows, total_count, non_agy_cpu_30m)`."""
        if not self._available or self._last_sample is None:
            return [], 0, None
        rows: list[dict[str, Any]] = []
        for item in self._last_sample:
            pid = item["pid"]
            key = (pid, item["created"])
            dq = self._hist.get(key) or deque()
            after_base = key in self._appeared_after_baseline
            d60, io60 = _delta_over(dq, now_mono, 60.0, after_base)
            d10m, io10m = _delta_over(dq, now_mono, 600.0, after_base)
            is_agy = agy_pid is not None and pid == int(agy_pid)
            entry: dict[str, Any] = {
                "pid": pid,
                "name": _cut_str(item["name"], 48),
                "is_agy": is_agy,
                "cpu_seconds": round(item["cpu_seconds"], 3),
                "cpu_delta_60s": d60,
                "cpu_delta_10m": d10m,
            }
            if io60 is not None:
                entry["io_delta_60s"] = io60
            if io10m is not None:
                entry["io_delta_10m"] = io10m
            rows.append(entry)
        rows.sort(key=lambda r: (0 if r["is_agy"] else 1, -r["cpu_delta_60s"], -r["cpu_seconds"], r["pid"]))
        total = len(rows)
        non_agy_30m = self.non_agy_cpu_delta(1800.0, now_mono)
        return rows[:max_rows], total, non_agy_30m


def bound_diagnostics(diag: dict[str, Any], max_bytes: int = DEFAULT_DIAG_MAX_BYTES) -> dict[str, Any]:
    """Return a copy of `diag` guaranteed to fit in `max_bytes` UTF-8 bytes."""
    out = dict(diag)
    if utf8_size(out) <= max_bytes:
        return out
    if isinstance(out.get("agy_log_tail"), list):
        out["agy_log_tail"] = [_cut_str(str(x), 120) for x in out["agy_log_tail"][-5:]]
    if isinstance(out.get("active_tool_command"), str):
        out["active_tool_command"] = _cut_str(out["active_tool_command"], 300)
    if isinstance(out.get("remote"), dict):
        rem = dict(out["remote"])
        if isinstance(rem.get("remote_command"), str):
            rem["remote_command"] = _cut_str(rem["remote_command"], 240)
        out["remote"] = rem
    if utf8_size(out) <= max_bytes:
        return out
    if isinstance(out.get("processes"), list):
        for cap in (8, 5, 3, 2, 1):
            out["processes"] = out["processes"][:cap]
            if utf8_size(out) <= max_bytes:
                return out
    if isinstance(out.get("agy_log_tail"), list):
        for n in (3, 2, 1, 0):
            out["agy_log_tail"] = [_cut_str(str(x), 80) for x in out["agy_log_tail"][-n:]] if n else []
            if utf8_size(out) <= max_bytes:
                return out
    for key in ("active_tool_command", "agy_log_tail"):
        out.pop(key, None)
        if utf8_size(out) <= max_bytes:
            return out
    if isinstance(out.get("remote"), dict):
        out["remote"] = {k: _cut_str(str(v), 80) for k, v in out["remote"].items()}
        if utf8_size(out) <= max_bytes:
            return out
        out.pop("remote", None)
    if isinstance(out.get("active_tool"), str):
        out["active_tool"] = _cut_str(out["active_tool"], 100)
    if utf8_size(out) <= max_bytes:
        return out
    out.pop("processes", None)
    if utf8_size(out) <= max_bytes:
        return out
    for key in list(out):
        out.pop(key, None)
        if utf8_size(out) <= max_bytes:
            return out
    return {}


def collect_diagnostics(
    *,
    job: KillOnCloseJob,
    proc_tracker: ProcessActivityTracker,
    now_mono: float,
    agy_pid: Optional[int],
    agy_log_path: Path,
    active_tool_info: Optional[dict[str, Any]],
    max_bytes: int = DEFAULT_DIAG_MAX_BYTES,
) -> dict[str, Any]:
    """Sample process tree, read tail of agy_cli.log, inspect ssh/scp active command; keep under `max_bytes`.
    Each sub-collector is isolated so a diagnostics failure never prevents raising a stall alert."""
    raw_cmd = (
        str(active_tool_info["command"])
        if active_tool_info and active_tool_info.get("command") else None
    )
    raw_label = str(active_tool_info["label"]) if active_tool_info and active_tool_info.get("label") else None
    diag: dict[str, Any] = {
        "active_tool": _cut_str(redact_secrets(raw_label), 240) if raw_label else None,
        "active_tool_command": _cut_str(redact_secrets(raw_cmd), 600) if raw_cmd else None,
        "active_tool_seconds": active_tool_info.get("active_seconds") if active_tool_info else None,
    }
    try:
        proc_tracker.sample(job, now_mono, agy_pid=agy_pid)
        procs, total_procs, non_agy_30m = proc_tracker.summarize(now_mono, agy_pid=agy_pid)
        diag["processes"] = procs
        diag["process_count"] = total_procs
        diag["non_agy_cpu_30m"] = round(non_agy_30m, 3) if non_agy_30m is not None else None
        if not proc_tracker.available:
            diag["processes_note"] = "unavailable (non-Windows or job object inactive)"
    except Exception as exc:  # noqa: BLE001
        diag["processes"] = []
        diag["process_count"] = 0
        diag["non_agy_cpu_30m"] = None
        diag["processes_error"] = type(exc).__name__
    try:
        diag["agy_log_tail"] = tail_log_lines(agy_log_path, count=5, max_line_bytes=200)
    except Exception as exc:  # noqa: BLE001
        diag["agy_log_tail"] = []
        diag["log_tail_error"] = type(exc).__name__
    try:
        remote = extract_remote_info(raw_cmd)
        if remote is not None:
            diag["remote"] = remote
    except Exception as exc:  # noqa: BLE001
        diag["remote_error"] = type(exc).__name__
    return bound_diagnostics(diag, max_bytes=max_bytes)
