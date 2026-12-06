"""Job lifecycle states shared by the MCP server, the detached runner and the CLI."""

from __future__ import annotations

from enum import Enum


class JobStatus(str, Enum):
    QUEUED = "QUEUED"  # written at submit; runner waits for a session lock / concurrency slot
    RUNNING = "RUNNING"  # agy process is running
    PARKED = "PARKED"  # agy stopped, concurrency slot released, session lock held, polling remote conditions
    SUCCESS = "SUCCESS"  # agy returned a result (check report.outcome for the task's own verdict)
    CIRCUIT_BROKEN = "CIRCUIT_BROKEN"  # tool-call cap or consecutive-failure cap hit; agy killed
    AUTH_REQUIRED = "AUTH_REQUIRED"  # agy sign-in expired: user must run interactive `agy`
    QUOTA_EXCEEDED = "QUOTA_EXCEEDED"  # Gemini quota / rate limit
    TIMEOUT = "TIMEOUT"  # legacy: wall-clock limit hit (kept so old job records load and display)
    STALLED = "STALLED"  # stopped after no progress past stall limit and auto-resumes exhausted
    CANCELLED = "CANCELLED"
    FAILED = "FAILED"

    @property
    def is_terminal(self) -> bool:
        return self not in (JobStatus.QUEUED, JobStatus.RUNNING, JobStatus.PARKED)


TERMINAL_VALUES = frozenset(s.value for s in JobStatus if s.is_terminal)


def is_terminal_value(value: object) -> bool:
    return isinstance(value, str) and value in TERMINAL_VALUES
