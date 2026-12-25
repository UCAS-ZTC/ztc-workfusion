"""Per-server heartbeat files under `<state_dir>/servers/<pid>.json` and version reporting.

Each running MCP server writes `<state_dir>/servers/<pid>.json` atomically on startup inside its
lifespan, refreshes `heartbeat_at` (and `claude_session_id` / `claude_session_title` when detection
changes) every 30 s, and removes the file on clean shutdown. On startup, files whose `heartbeat_at`
is older than 10 minutes AND whose PID is not alive are pruned. All failures are non-fatal so
heartbeat bookkeeping never affects the MCP server.
"""

from __future__ import annotations

import ast
import asyncio
import logging
import os
import re
import threading
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

import ztc_workfusion
from . import claude_origin
from .fsutil import atomic_write_json, read_json
from .gpu_status import parse_iso_epoch, utc_iso_now
from .process_utils import pid_alive

logger = logging.getLogger("ztc-workfusion.servers")

SERVER_HEARTBEAT_INTERVAL_S: float = 30.0
SERVER_STALE_SECONDS: float = 120.0
SERVER_PRUNE_AGE_S: float = 600.0
_FUTURE_SKEW_GRACE_S: float = 60.0
OUTDATED_SERVER_HINT: str = "reconnect /mcp in that conversation"
OUTDATED_CODEX_SERVER_HINT: str = "restart Codex or open a new Codex thread"

_PID_STEM_RE = re.compile(r"^\d+$")
_VERSION_RE = re.compile(
    r"^[vV]?(\d+(?:\.\d+)*)"
    r"(?:[._-]?(dev|a|alpha|b|beta|rc)[._-]?(\d*))?"
    r"(?:[._-]?post[._-]?(\d+))?"
    r"(?:\+[A-Za-z0-9._-]+)?$",
    re.IGNORECASE,
)
_PRE_RANK = {
    "dev": -4,
    "a": -3,
    "alpha": -3,
    "b": -2,
    "beta": -2,
    "rc": -1,
}

SessionDetectFn = Callable[[], tuple[Optional[str], Optional[str]]]
OriginDetectFn = Callable[[], Optional[dict[str, Any]]]
PidAliveFn = Callable[[Optional[int]], bool]


def _normalize_host_client(host_client: Optional[str]) -> str:
    if isinstance(host_client, str):
        cleaned = host_client.strip().lower()
        if cleaned in ("codex", "gpt"):
            return "codex"
        if cleaned:
            return cleaned
    return "claude"


def outdated_hint_for_host(host_client: Optional[str]) -> str:
    """Return the host-appropriate reconnect/restart hint for an outdated MCP server."""
    if _normalize_host_client(host_client) == "codex":
        return OUTDATED_CODEX_SERVER_HINT
    return OUTDATED_SERVER_HINT


def stall_minutes_from_seconds(stall_seconds: float) -> float:
    """Format a `stall_seconds` value in minutes using the same precision as `health_check`."""
    raw_m = float(stall_seconds) / 60.0
    return round(raw_m, 2) if raw_m >= 1.0 else round(raw_m, 4)


def _default_parent_pid(pid: int) -> Optional[int]:
    try:
        if pid == os.getpid():
            pp = os.getppid()
            return int(pp) if pp and pp > 0 else None
    except OSError:
        pass
    return claude_origin.get_parent_pid(pid)


def detect_claude_session() -> tuple[Optional[str], Optional[str]]:
    """Best-effort `(claude_session_id, claude_session_title)` from `claude_origin`. Never raises."""
    try:
        info = claude_origin.find_claude_session()
        if not isinstance(info, dict):
            return None, None
        raw_sid = info.get("session_id")
        if not isinstance(raw_sid, str) or not raw_sid.strip():
            return None, None
        sid = raw_sid.strip()
        try:
            raw_title = claude_origin.session_title(sid)
        except Exception:  # noqa: BLE001
            raw_title = None
        title = raw_title.strip() if isinstance(raw_title, str) and raw_title.strip() else None
        return sid, title
    except Exception:  # noqa: BLE001
        return None, None


def _safe_pid_alive(alive_fn: PidAliveFn, pid: int) -> bool:
    """Call `alive_fn(pid)` fail-safe (treats unexpected errors as alive so pruning never drops a live server)."""
    try:
        return bool(alive_fn(pid))
    except Exception:  # noqa: BLE001
        return True


def _positive_int_or_none(value: Any) -> Optional[int]:
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return int(value)
    return None


def _parse_version(value: Any) -> Optional[tuple[tuple[int, ...], int, int, int]]:
    if not isinstance(value, str):
        return None
    s = value.strip()
    if not s:
        return None
    m = _VERSION_RE.match(s)
    if not m:
        return None
    release = tuple(int(part) for part in m.group(1).split("."))
    pre_tag = m.group(2)
    if pre_tag:
        pre_rank = _PRE_RANK[pre_tag.lower()]
        pre_num = int(m.group(3) or 0)
    else:
        pre_rank = 0
        pre_num = 0
    post_num = int(m.group(4)) if m.group(4) is not None else -1
    return release, pre_rank, pre_num, post_num


def is_version_older(running: Optional[str], on_disk: Optional[str]) -> Optional[bool]:
    """Return True if `running < on_disk`, False if `running >= on_disk`, or None if unparseable."""
    pa = _parse_version(running)
    pb = _parse_version(on_disk)
    if pa is None or pb is None:
        return None
    ra, pre_ra, pre_na, post_a = pa
    rb, pre_rb, pre_nb, post_b = pb
    n = max(len(ra), len(rb))
    ra_pad = ra + (0,) * (n - len(ra))
    rb_pad = rb + (0,) * (n - len(rb))
    return (ra_pad, pre_ra, pre_na, post_a) < (rb_pad, pre_rb, pre_nb, post_b)


def _parse_version_from_init(init_path: Path) -> Optional[str]:
    try:
        source = init_path.read_text(encoding="utf-8-sig")
        tree = ast.parse(source, filename=str(init_path))
    except (OSError, UnicodeDecodeError, SyntaxError, ValueError):
        return None
    found: Optional[str] = None
    for node in tree.body:
        if isinstance(node, ast.Assign):
            if any(isinstance(t, ast.Name) and t.id == "__version__" for t in node.targets):
                if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                    val = node.value.value.strip()
                    if val:
                        found = val
        elif isinstance(node, ast.AnnAssign):
            if isinstance(node.target, ast.Name) and node.target.id == "__version__":
                if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                    val = node.value.value.strip()
                    if val:
                        found = val
    return found


def read_on_disk_version(
    init_path: Optional[Path] = None,
    *,
    state_dir: Optional[Path] = None,
) -> Optional[str]:
    """Read `__version__` from the on-disk `__init__.py` without relying on the in-memory import.

    Resolution order:
      1. Explicit `init_path` (when provided).
      2. `<state_dir>/../src/ztc_workfusion/__init__.py` when `state_dir` sits inside an install checkout.
      3. `__init__.py` next to the running `ztc_workfusion` package code.
    """
    if init_path is not None:
        return _parse_version_from_init(Path(init_path))
    if state_dir is not None:
        try:
            cand = Path(state_dir).expanduser().resolve().parent / "src" / "ztc_workfusion" / "__init__.py"
            if cand.is_file():
                ver = _parse_version_from_init(cand)
                if ver is not None:
                    return ver
        except OSError:
            pass
    return _parse_version_from_init(Path(__file__).resolve().with_name("__init__.py"))


def _iter_pid_files(servers_dir: Path) -> list[tuple[int, Path]]:
    try:
        if not servers_dir.is_dir():
            return []
        entries = list(servers_dir.iterdir())
    except OSError:
        return []
    out: list[tuple[int, Path]] = []
    for p in entries:
        try:
            if p.suffix != ".json" or not _PID_STEM_RE.match(p.stem) or not p.is_file():
                continue
            pid_val = int(p.stem)
            if pid_val > 0:
                out.append((pid_val, p))
        except (OSError, ValueError):
            continue
    out.sort(key=lambda item: item[0])
    return out


def prune_stale_server_files(
    servers_dir: Path,
    *,
    max_age_seconds: float = SERVER_PRUNE_AGE_S,
    now_fn: Optional[Callable[[], float]] = None,
    pid_alive_fn: Optional[PidAliveFn] = None,
    exclude_pids: Iterable[int] = (),
) -> list[int]:
    """Remove `<servers_dir>/<pid>.json` files whose `heartbeat_at` is older than `max_age_seconds`
    AND whose PID is not alive. Returns pruned PIDs. Never raises."""
    clock = now_fn or time.time
    alive_fn = pid_alive_fn or pid_alive
    excluded = {int(p) for p in exclude_pids if isinstance(p, int) and not isinstance(p, bool)}
    threshold = max(0.0, float(max_age_seconds))
    pruned: list[int] = []
    try:
        now = float(clock())
    except Exception:  # noqa: BLE001
        return pruned
    for stem_pid, path in _iter_pid_files(Path(servers_dir)):
        try:
            if stem_pid in excluded:
                continue
            data = read_json(path, default=None)
            if not isinstance(data, dict):
                continue
            hb_epoch = parse_iso_epoch(data.get("heartbeat_at"))
            if hb_epoch is None:
                continue
            if (now - hb_epoch) <= threshold:
                continue
            pids_to_check = {stem_pid}
            rec_pid = _positive_int_or_none(data.get("pid"))
            if rec_pid is not None:
                pids_to_check.add(rec_pid)
            if pids_to_check & excluded:
                continue
            if any(_safe_pid_alive(alive_fn, p) for p in pids_to_check):
                continue
            path.unlink()
            pruned.append(stem_pid)
        except FileNotFoundError:
            continue
        except Exception as exc:  # noqa: BLE001
            logger.debug("Could not prune stale server heartbeat %s: %s", path, exc)
    return pruned


class ServerHeartbeat:
    """Lifecycle helper for one running MCP server's `<state_dir>/servers/<pid>.json` file.

    Thread-safe across background refresh threads and clean shutdown: once `remove()` runs, any
    in-flight `refresh()` skips writing so shutdown never leaves a resurrected file behind.
    All failures are swallowed and logged at debug level.
    """

    def __init__(
        self,
        servers_dir: Path,
        *,
        version: Optional[str] = None,
        python_exe: str = "",
        max_concurrent_jobs: int = 4,
        reserved_slots: int = 1,
        stall_minutes_default: float = 30.0,
        pid: Optional[int] = None,
        parent_pid: Optional[int] = None,
        now_fn: Optional[Callable[[], float]] = None,
        detect_session_fn: Optional[SessionDetectFn] = None,
        detect_origin_fn: Optional[OriginDetectFn] = None,
        host_client: str = "claude",
        pid_alive_fn: Optional[PidAliveFn] = None,
        prune_age_seconds: float = SERVER_PRUNE_AGE_S,
    ) -> None:
        self.servers_dir = Path(servers_dir)
        self.pid = int(os.getpid() if pid is None else pid)
        self.parent_pid = _default_parent_pid(self.pid) if parent_pid is None else _positive_int_or_none(parent_pid)
        self.version = str(ztc_workfusion.__version__ if version is None else version)
        self.python_exe = str(python_exe or "")
        self.max_concurrent_jobs = int(max_concurrent_jobs)
        self.reserved_slots = int(reserved_slots)
        self.stall_minutes_default = float(stall_minutes_default)
        self.host_client = _normalize_host_client(host_client)
        self._now_fn = now_fn or time.time
        self._detect_session_fn = detect_session_fn
        self._detect_origin_fn = detect_origin_fn
        self._pid_alive_fn = pid_alive_fn or pid_alive
        self._prune_age_seconds = float(prune_age_seconds)
        self._lock = threading.Lock()
        self._closed = False
        self.started_at: Optional[str] = None
        self._session_id: Optional[str] = None
        self._session_title: Optional[str] = None
        self._origin_host: str = self.host_client
        self._origin_session_id: Optional[str] = None
        self._origin_session_title: Optional[str] = None

    @property
    def path(self) -> Path:
        return self.servers_dir / f"{self.pid}.json"

    def _probe_origin(self) -> tuple[bool, str, Optional[str], Optional[str]]:
        """Probe current host origin -> `(ok, host, session_id, title)`. Never raises."""
        try:
            if self._detect_origin_fn is not None:
                res = self._detect_origin_fn()
                if res is None:
                    return True, self.host_client, None, None
                if not isinstance(res, dict):
                    return False, self.host_client, None, None
                det_host = _normalize_host_client(res.get("host") or self.host_client)
                raw_sid = res.get("session_id")
                sid = raw_sid.strip() if isinstance(raw_sid, str) and raw_sid.strip() else None
                raw_title = res.get("title")
                title = (
                    raw_title.strip()
                    if (sid is not None and isinstance(raw_title, str) and raw_title.strip())
                    else None
                )
                return True, det_host, sid, title

            if self._detect_session_fn is not None or self.host_client == "claude":
                fn = self._detect_session_fn or detect_claude_session
                res_pair = fn()
                if not isinstance(res_pair, tuple) or len(res_pair) != 2:
                    return False, self.host_client, None, None
                raw_sid, raw_title = res_pair
                sid = raw_sid.strip() if isinstance(raw_sid, str) and raw_sid.strip() else None
                title = (
                    raw_title.strip()
                    if (sid is not None and isinstance(raw_title, str) and raw_title.strip())
                    else None
                )
                return True, self.host_client, sid, title

            origin = claude_origin.find_host_origin(host_client=self.host_client, server_pid=self.pid)
            if origin is None:
                return True, self.host_client, None, None
            if not isinstance(origin, dict):
                return False, self.host_client, None, None
            det_host = _normalize_host_client(origin.get("host") or self.host_client)
            raw_sid = origin.get("session_id")
            sid = raw_sid.strip() if isinstance(raw_sid, str) and raw_sid.strip() else None
            raw_title = origin.get("title")
            title = (
                raw_title.strip()
                if (sid is not None and isinstance(raw_title, str) and raw_title.strip())
                else None
            )
            return True, det_host, sid, title
        except Exception as exc:  # noqa: BLE001
            logger.debug("Host origin detection failed: %s", exc)
            return False, self.host_client, None, None

    def _build_payload_locked(self, heartbeat_iso: str) -> dict[str, Any]:
        if self.started_at is None:
            self.started_at = heartbeat_iso
        payload: dict[str, Any] = {
            "pid": self.pid,
            "parent_pid": self.parent_pid,
            "version": self.version,
            "started_at": self.started_at,
            "heartbeat_at": heartbeat_iso,
            "claude_session_id": self._session_id,
            "claude_session_title": self._session_title,
            "python_exe": self.python_exe,
            "max_concurrent_jobs": self.max_concurrent_jobs,
            "reserved_slots": self.reserved_slots,
            "stall_minutes_default": self.stall_minutes_default,
        }
        eff_host = self._origin_host or self.host_client
        if self.host_client != "claude" or eff_host != "claude":
            payload["host_client"] = eff_host
            payload["origin_session_id"] = self._origin_session_id
            payload["origin_session_title"] = self._origin_session_title
        return payload

    def start(self) -> Optional[dict[str, Any]]:
        """Prune dead+stale sibling files, then write this server's initial heartbeat atomically."""
        try:
            prune_stale_server_files(
                self.servers_dir,
                max_age_seconds=self._prune_age_seconds,
                now_fn=self._now_fn,
                pid_alive_fn=self._pid_alive_fn,
                exclude_pids=(self.pid,),
            )
        except Exception as exc:  # noqa: BLE001
            logger.debug("Server heartbeat prune error: %s", exc)
        ok, det_host, sid, title = self._probe_origin()
        try:
            with self._lock:
                if self._closed:
                    return None
                if ok:
                    self._origin_host = det_host
                    self._origin_session_id = sid
                    self._origin_session_title = title
                    if det_host == "claude":
                        self._session_id = sid
                        self._session_title = title
                    else:
                        self._session_id = None
                        self._session_title = None
                now_iso = utc_iso_now(float(self._now_fn()))
                self.started_at = now_iso
                payload = self._build_payload_locked(now_iso)
                atomic_write_json(self.path, payload)
                return dict(payload)
        except Exception as exc:  # noqa: BLE001
            logger.debug("Could not write server heartbeat %s: %s", self.path, exc)
            return None

    def refresh(self) -> Optional[dict[str, Any]]:
        """Refresh `heartbeat_at` and update session/origin fields on change."""
        ok, new_host, new_sid, new_title = self._probe_origin()
        try:
            with self._lock:
                if self._closed:
                    return None
                if ok:
                    if new_host != self._origin_host or new_sid != self._origin_session_id:
                        self._origin_host = new_host
                        self._origin_session_id = new_sid
                        self._origin_session_title = new_title
                    elif new_title is not None:
                        self._origin_session_title = new_title
                    if self._origin_host == "claude":
                        self._session_id = self._origin_session_id
                        self._session_title = self._origin_session_title
                    else:
                        self._session_id = None
                        self._session_title = None
                now_iso = utc_iso_now(float(self._now_fn()))
                payload = self._build_payload_locked(now_iso)
                atomic_write_json(self.path, payload)
                return dict(payload)
        except Exception as exc:  # noqa: BLE001
            logger.debug("Could not refresh server heartbeat %s: %s", self.path, exc)
            return None

    def remove(self) -> bool:
        """Remove this server's heartbeat file on clean shutdown. Never raises."""
        with self._lock:
            self._closed = True
            p = self.path
            expected_started = self.started_at
            try:
                if not p.exists():
                    return True
                if expected_started is not None:
                    cur = read_json(p, default=None)
                    if isinstance(cur, dict):
                        cur_started = cur.get("started_at")
                        if isinstance(cur_started, str) and cur_started and cur_started != expected_started:
                            return False
                for attempt in range(5):
                    try:
                        p.unlink()
                        return True
                    except FileNotFoundError:
                        return True
                    except PermissionError:
                        if attempt < 4:
                            time.sleep(0.02)
                return False
            except Exception as exc:  # noqa: BLE001
                logger.debug("Could not remove server heartbeat %s: %s", p, exc)
                return False


async def server_heartbeat_loop(
    hb: ServerHeartbeat,
    *,
    interval_seconds: float = SERVER_HEARTBEAT_INTERVAL_S,
    stop_event: Optional[asyncio.Event] = None,
) -> None:
    """Background asyncio task refreshing `hb` every `interval_seconds` until stopped."""
    delay = max(0.05, float(interval_seconds))
    while stop_event is None or not stop_event.is_set():
        if stop_event is not None:
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=delay)
                break
            except asyncio.TimeoutError:
                pass
        else:
            await asyncio.sleep(delay)
        if stop_event is not None and stop_event.is_set():
            break
        try:
            await asyncio.to_thread(hb.refresh)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.debug("Server heartbeat loop error: %s", exc)


def list_servers(
    servers_dir: Path,
    *,
    state_dir: Optional[Path] = None,
    init_path: Optional[Path] = None,
    stale_seconds: float = SERVER_STALE_SECONDS,
    include_dead: bool = False,
    now_fn: Optional[Callable[[], float]] = None,
    pid_alive_fn: Optional[PidAliveFn] = None,
) -> dict[str, Any]:
    """Read `<state_dir>/servers/<pid>.json` files and compare live versions to on-disk `__init__.py`."""
    clock = now_fn or time.time
    alive_fn = pid_alive_fn or pid_alive
    stale_limit = max(0.0, float(stale_seconds))
    sdir = Path(servers_dir)
    on_disk = read_on_disk_version(
        init_path=init_path,
        state_dir=state_dir if state_dir is not None else sdir.parent,
    )
    now = float(clock())
    rows: list[dict[str, Any]] = []
    live_count = 0
    dead_count = 0
    outdated_count = 0
    for stem_pid, path in _iter_pid_files(sdir):
        data = read_json(path, default=None)
        if not isinstance(data, dict):
            continue
        pid_val = _positive_int_or_none(data.get("pid")) or stem_pid
        alive = _safe_pid_alive(alive_fn, pid_val)
        if alive:
            live_count += 1
        else:
            dead_count += 1
            if not include_dead:
                continue
        hb_raw = data.get("heartbeat_at")
        hb_str = hb_raw.strip() if isinstance(hb_raw, str) and hb_raw.strip() else None
        hb_epoch = parse_iso_epoch(hb_str)
        if hb_epoch is None:
            age_s: Optional[float] = None
            stale = True
        else:
            age_raw = now - hb_epoch
            age_s = round(age_raw, 1)
            stale = age_raw > stale_limit or age_raw < -_FUTURE_SKEW_GRACE_S
        raw_ver = data.get("version")
        ver_str = raw_ver.strip() if isinstance(raw_ver, str) and raw_ver.strip() else None
        outdated = bool(alive and on_disk and is_version_older(ver_str, on_disk) is True)
        if outdated:
            outdated_count += 1
        started_raw = data.get("started_at")
        started_str = started_raw.strip() if isinstance(started_raw, str) and started_raw.strip() else None
        sid_raw = data.get("claude_session_id")
        sid_str = sid_raw.strip() if isinstance(sid_raw, str) and sid_raw.strip() else None
        title_raw = data.get("claude_session_title")
        title_str = title_raw.strip() if isinstance(title_raw, str) and title_raw.strip() else None
        host_str = _normalize_host_client(data.get("host_client"))
        origin_sid_raw = data.get("origin_session_id")
        origin_sid_str = (
            origin_sid_raw.strip()
            if isinstance(origin_sid_raw, str) and origin_sid_raw.strip()
            else (sid_str if host_str == "claude" else None)
        )
        origin_title_raw = data.get("origin_session_title")
        origin_title_str = (
            origin_title_raw.strip()
            if isinstance(origin_title_raw, str) and origin_title_raw.strip()
            else (title_str if host_str == "claude" else None)
        )
        rows.append({
            "pid": pid_val,
            "parent_pid": _positive_int_or_none(data.get("parent_pid")),
            "version": ver_str,
            "started_at": started_str,
            "heartbeat_at": hb_str,
            "heartbeat_age_seconds": age_s,
            "host_client": host_str,
            "claude_session_id": sid_str,
            "claude_session_title": title_str,
            "origin_session_id": origin_sid_str,
            "origin_session_title": origin_title_str,
            "python_exe": data.get("python_exe") if isinstance(data.get("python_exe"), str) else None,
            "max_concurrent_jobs": data.get("max_concurrent_jobs"),
            "reserved_slots": data.get("reserved_slots"),
            "stall_minutes_default": data.get("stall_minutes_default"),
            "alive": alive,
            "stale": stale,
            "outdated": outdated,
            "hint": outdated_hint_for_host(host_str) if outdated else None,
        })
    rows.sort(key=lambda r: (0 if r["alive"] else 1, r["started_at"] or "", r["pid"]))
    return {
        "on_disk_version": on_disk,
        "servers_dir": str(sdir),
        "stale_after_seconds": stale_limit,
        "servers": rows,
        "live_count": live_count,
        "outdated_count": outdated_count,
        "dead_files": dead_count,
    }


def _short_iso(value: Optional[str]) -> str:
    if not value:
        return "?"
    s = value.strip()
    if s.endswith("Z") and "." in s:
        head, _ = s.split(".", 1)
        if len(head) == 19:
            return head + "Z"
    return s[:24]


def _one_line(text: Optional[str], limit: int = 44) -> str:
    if not text:
        return "(none)"
    cleaned = " ".join(str(text).split())
    if not cleaned:
        return "(none)"
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: max(1, limit - 1)] + "…"


def format_servers_table(info: dict[str, Any]) -> str:
    """Format a compact human-readable table for `ztc-wf servers`."""
    on_disk = info.get("on_disk_version") or "unknown"
    rows = info.get("servers") if isinstance(info.get("servers"), list) else []
    live_count = int(info.get("live_count") or 0)
    outdated_count = int(info.get("outdated_count") or 0)
    dead_files = int(info.get("dead_files") or 0)
    outdated_part = f", outdated: {outdated_count}" if outdated_count > 0 else ""
    lines = [f"MCP servers (on-disk version: {on_disk}, live: {live_count}{outdated_part}):"]
    if not rows:
        lines.append("  (no live MCP servers recorded)")
        if dead_files > 0:
            lines.append(f"  ({dead_files} dead unpruned file(s); pass --all to show)")
        return "\n".join(lines) + "\n"

    show_alive = any(not bool(r.get("alive", True)) for r in rows)
    show_host = any(_normalize_host_client(r.get("host_client")) != "claude" for r in rows)
    show_hint = any(bool(r.get("hint")) for r in rows)
    formatted: list[dict[str, str]] = []
    for r in rows:
        host_val = _normalize_host_client(r.get("host_client"))
        sess_raw = (
            r.get("origin_session_title")
            or r.get("claude_session_title")
            or r.get("origin_session_id")
            if show_host
            else r.get("claude_session_title")
        )
        formatted.append({
            "pid": str(r.get("pid") if r.get("pid") is not None else "?"),
            "alive": "yes" if r.get("alive", True) else "no",
            "host": host_val,
            "version": str(r.get("version") or "?"),
            "started": _short_iso(r.get("started_at")),
            "stale": "yes" if r.get("stale") else "no",
            "session": _one_line(sess_raw),
            "hint": str(r.get("hint") or "-"),
        })
    cols: list[tuple[str, str]] = [("pid", "PID")]
    if show_alive:
        cols.append(("alive", "ALIVE"))
    if show_host:
        cols.append(("host", "HOST"))
    cols.extend([
        ("version", "VERSION"),
        ("started", "STARTED"),
        ("stale", "STALE"),
        ("session", "SESSION" if show_host else "CLAUDE SESSION"),
    ])
    if show_hint:
        cols.append(("hint", "HINT"))
    widths = {k: max(len(hdr), max(len(fr[k]) for fr in formatted)) for k, hdr in cols}
    hdr_parts = [f"{hdr:<{widths[k]}}" if i < len(cols) - 1 else hdr for i, (k, hdr) in enumerate(cols)]
    lines.append("  ".join(hdr_parts))
    for fr in formatted:
        row_parts = [f"{fr[k]:<{widths[k]}}" if i < len(cols) - 1 else fr[k] for i, (k, _) in enumerate(cols)]
        lines.append("  ".join(row_parts))
    if dead_files > 0 and not show_alive:
        lines.append(f"({dead_files} dead unpruned file(s); pass --all to show)")
    return "\n".join(lines) + "\n"


format_servers = format_servers_table
