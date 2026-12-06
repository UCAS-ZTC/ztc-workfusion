"""Zero-token remote GPU & gq queue status probe, atomic status file, and cross-process poller.

Writes `<state_dir>/gpu_status.json`:
  {
    "host": "<ssh_alias>",
    "probed_at": "2026-01-01T00:00:00.000Z",
    "ok": true,
    "error": null,
    "gpus": [{"index": 0, "util": 5, "mem_used": 256, "mem_total": 46068, "idle_since": "..."}],
    "gq": {"running": 2, "pending": 5, "ready": 1, "blocked": 4, "held": 0},
    "idle_count": 1
  }

The remote probe uses a single `ssh -o BatchMode=yes` round trip running `nvidia-smi` and plain
bash/awk over `<gq_root>` (no remote `python3` or `gq` binary required on the non-interactive PATH).
Multiple MCP server processes share `<locks_dir>/gpu_status.lock` plus a freshness check so the host
is probed at most once per `ZTC_WF_GPU_POLL_SEC` interval overall.
"""

from __future__ import annotations

import asyncio
import logging
import os
import random
import shlex
import subprocess
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

from .fsutil import FileLock, atomic_write_json, read_json
from .process_utils import kill_process_tree

logger = logging.getLogger("ztc-workfusion.gpu")

IDLE_UTIL_PCT: float = 10.0
IDLE_MEM_MIB: float = 1024.0
DEFAULT_CONNECT_TIMEOUT_S: int = 5
DEFAULT_PROBE_TIMEOUT_S: float = 15.0
_MAX_PENDING_INSPECT: int = 500
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_FUTURE_SKEW_GRACE_S: float = 60.0

ProbeFn = Callable[[str, Optional[str], float], tuple[bool, list[dict[str, Any]], dict[str, Any], Optional[str]]]


def utc_iso_now(epoch: Optional[float] = None) -> str:
    """UTC ISO-8601 timestamp with millisecond precision and trailing 'Z'."""
    ts = time.time() if epoch is None else float(epoch)
    dt = datetime.fromtimestamp(ts, tz=timezone.utc)
    return dt.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def parse_iso_epoch(value: Any) -> Optional[float]:
    """Parse an ISO-8601 timestamp string into a UTC epoch float, or None."""
    if not isinstance(value, str):
        return None
    s = value.strip()
    if not s:
        return None
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except ValueError:
        return None


def _q_remote(path: str) -> str:
    return '"$HOME"/' + shlex.quote(path[2:]) if path.startswith("~/") else shlex.quote(path)


def build_remote_probe_script(gq_root: Optional[str]) -> str:
    """Build a self-contained read-only bash script that queries `nvidia-smi` and `<gq_root>`."""
    lines = [
        "set +e",
        "printf '===GPU===\\n'",
        "if command -v nvidia-smi >/dev/null 2>&1; then",
        "  nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits 2>&1",
        "  printf 'GPU_RC\\t%d\\n' \"$?\"",
        "else",
        "  printf 'GPU_ERR\\tnvidia-smi not found\\n'",
        "fi",
    ]
    if gq_root and str(gq_root).strip():
        quoted_root = _q_remote(str(gq_root).strip())
        lines.extend([
            "printf '===GQ===\\n'",
            f"root={quoted_root}",
            "if [ -d \"$root\" ]; then",
            "  shopt -s nullglob 2>/dev/null || true",
            "  r=(\"$root\"/running/*.json); printf 'GQ\\trunning\\t%d\\n' \"${#r[@]}\"",
            "  p=(\"$root\"/pending/*.json); printf 'GQ\\tpending\\t%d\\n' \"${#p[@]}\"",
            "  h_dir=0",
            "  for hd in held hold; do",
            "    if [ -d \"$root/$hd\" ]; then",
            "      hf=(\"$root/$hd\"/*.json); h_dir=$((h_dir + ${#hf[@]}))",
            "    fi",
            "  done",
            "  b_dir=0",
            "  if [ -d \"$root/blocked\" ]; then",
            "    bf=(\"$root/blocked\"/*.json); b_dir=${#bf[@]}",
            "  fi",
            "  held=$h_dir; blocked=$b_dir; ready=0",
            "  if [ \"${#p[@]}\" -eq 0 ]; then",
            "    printf 'GQ\\tready\\t0\\nGQ\\tblocked\\t%d\\nGQ\\theld\\t%d\\n' \"$blocked\" \"$held\"",
            f"  elif [ \"${{#p[@]}}\" -le {_MAX_PENDING_INSPECT} ]; then",
            "    while IFS= read -r line; do",
            "      case \"$line\" in",
            "        H) held=$((held + 1)) ;;",
            "        R) ready=$((ready + 1)) ;;",
            "        D\\|*)",
            "          unmet=0",
            "          rest=${line#D|}",
            "          IFS='|' read -r -a darr <<< \"$rest\"",
            "          for dep in \"${darr[@]}\"; do",
            "            if [ -n \"$dep\" ] && [[ \"$dep\" != */* && \"$dep\" != *\"..\"* ]]; then",
            "              if [ ! -e \"$root/done/$dep.json\" ]; then unmet=1; break; fi",
            "            elif [ -n \"$dep\" ]; then",
            "              unmet=1; break",
            "            fi",
            "          done",
            "          if [ \"$unmet\" = \"1\" ]; then blocked=$((blocked + 1)); else ready=$((ready + 1)); fi",
            "          ;;",
            "      esac",
            "    done < <(awk '",
            "      function emit(txt,    is_held, blk, d, deps) {",
            "        is_held = (txt ~ /\"(held|hold)\"[ \\t]*:[ \\t]*true([^a-zA-Z0-9_]|$)/) ? 1 : 0",
            "        if (is_held) { print \"H\"; return }",
            "        deps = \"\"",
            "        if (match(txt, /\"deps\"[ \\t]*:[ \\t]*\\[[^]]*\\]/)) {",
            "          blk = substr(txt, RSTART, RLENGTH)",
            "          sub(/^[^[]*\\[/, \"\", blk); sub(/\\].*$/, \"\", blk)",
            "          while (match(blk, /\"[^\"]+\"/)) {",
            "            d = substr(blk, RSTART + 1, RLENGTH - 2)",
            "            if (d != \"\") deps = (deps == \"\" ? d : deps \"|\" d)",
            "            blk = substr(blk, RSTART + RLENGTH)",
            "          }",
            "        }",
            "        if (deps != \"\") print \"D|\" deps; else print \"R\"",
            "      }",
            "      BEGIN {",
            "        for (i = 1; i < ARGC; i++) {",
            "          f = ARGV[i]; buf = \"\"; opened = 0",
            "          while ((rc = (getline ln < f)) > 0) {",
            "            opened = 1",
            "            if (length(buf) < 65536) { gsub(/\\r/, \"\", ln); buf = buf \" \" ln }",
            "          }",
            "          if (rc == 0) { close(f); emit(buf) }",
            "          else if (opened) { close(f) }",
            "        }",
            "        exit 0",
            "      }",
            "    ' \"${p[@]}\" 2>/dev/null)",
            "    printf 'GQ\\tready\\t%d\\nGQ\\tblocked\\t%d\\nGQ\\theld\\t%d\\n' \"$ready\" \"$blocked\" \"$held\"",
            "  else",
            "    printf 'GQ\\tblocked\\t%d\\nGQ\\theld\\t%d\\n' \"$b_dir\" \"$h_dir\"",
            "    printf 'GQ_NOTE\\tpending_detail_skipped\\n'",
            "  fi",
            "else",
            "  printf 'GQ_ERR\\tgq_root not found\\n'",
            "fi",
        ])
    return "\n".join(lines) + "\n"


def _parse_num(raw: str) -> Optional[int | float]:
    s = raw.strip()
    if not s:
        return None
    low = s.lower()
    if low in ("[n/a]", "n/a", "[not supported]", "not supported", "[unknown error]", "null", "-"):
        return None
    for suffix in ("%", "mib", "mb"):
        if low.endswith(suffix):
            s = s[: -len(suffix)].strip()
            low = s.lower()
    try:
        val = float(s)
    except ValueError:
        return None
    if val != val:  # NaN
        return None
    return int(val) if val.is_integer() else round(val, 1)


def parse_nvidia_smi_csv(text: str) -> tuple[list[dict[str, Any]], list[str]]:
    """Parse `nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits`.

    Returns `(gpus, unparsed_lines)`. Each gpu dict has `{index, util, mem_used, mem_total}`.
    """
    gpus: list[dict[str, Any]] = []
    bad: list[str] = []
    for raw_ln in text.splitlines():
        ln = raw_ln.strip()
        if not ln:
            continue
        parts = [p.strip() for p in ln.split(",")]
        if len(parts) < 4:
            bad.append(ln)
            continue
        try:
            idx = int(parts[0])
        except ValueError:
            bad.append(ln)
            continue
        util = _parse_num(parts[1])
        mem_used = _parse_num(parts[2])
        mem_total = _parse_num(parts[3])
        # If index parsed but all metric columns were garbage non-N/A text, treat line as unparseable
        if (util is None and parts[1].strip().lower() not in ("[n/a]", "n/a", "[not supported]", "not supported")
                and mem_used is None and mem_total is None):
            bad.append(ln)
            continue
        gpus.append({
            "index": idx,
            "util": util,
            "mem_used": mem_used,
            "mem_total": mem_total,
        })
    gpus.sort(key=lambda g: g["index"])
    return gpus, bad


def parse_probe_output(stdout: str) -> tuple[bool, list[dict[str, Any]], dict[str, Any], Optional[str]]:
    """Parse stdout from `build_remote_probe_script` -> `(ok, gpus, gq, error)`."""
    section: Optional[str] = None
    gpu_lines: list[str] = []
    gpu_rc: Optional[int] = None
    gpu_err: Optional[str] = None
    gq: dict[str, Any] = {}
    saw_gpu_marker = False

    for raw in stdout.splitlines():
        ln = raw.rstrip("\r")
        if ln == "===GPU===":
            section = "gpu"
            saw_gpu_marker = True
            continue
        if ln == "===GQ===":
            section = "gq"
            continue
        if section == "gpu":
            if ln.startswith("GPU_RC\t"):
                try:
                    gpu_rc = int(ln.split("\t", 1)[1].strip())
                except ValueError:
                    gpu_rc = 1
            elif ln.startswith("GPU_ERR\t"):
                gpu_err = ln.split("\t", 1)[1].strip() or "nvidia-smi error"
            elif ln.strip():
                gpu_lines.append(ln)
        elif section == "gq":
            parts = ln.split("\t")
            if len(parts) == 3 and parts[0] == "GQ":
                key = parts[1].strip()
                try:
                    gq[key] = int(parts[2].strip())
                except ValueError:
                    pass
            elif len(parts) >= 2 and parts[0] == "GQ_ERR":
                gq["error"] = parts[1].strip() or "gq_root error"
            elif len(parts) >= 2 and parts[0] == "GQ_NOTE":
                gq["note"] = parts[1].strip()

    if not saw_gpu_marker:
        tail = " ".join(stdout.split())[-200:]
        return False, [], {}, f"unexpected probe output: {tail or '(empty)'}"
    if gpu_err:
        return False, [], gq, gpu_err
    if gpu_rc is not None and gpu_rc != 0:
        msg = " ".join(gpu_lines)[-200:] or f"nvidia-smi exited with code {gpu_rc}"
        return False, [], gq, msg
    gpus, bad = parse_nvidia_smi_csv("\n".join(gpu_lines))
    if bad and not gpus:
        return False, [], gq, f"could not parse nvidia-smi output: {bad[0][:160]}"
    return True, gpus, gq, None


def is_gpu_idle(util: Any, mem_used: Any) -> bool:
    """A GPU counts idle iff util < 10 % AND mem_used < 1024 MiB (missing/N/A counts busy)."""
    if util is None or mem_used is None or isinstance(util, bool) or isinstance(mem_used, bool):
        return False
    try:
        return float(util) < IDLE_UTIL_PCT and float(mem_used) < IDLE_MEM_MIB
    except (TypeError, ValueError):
        return False


def _extract_prev_idle(
    prev_record: Optional[dict[str, Any]],
    host: str,
    *,
    now_epoch: Optional[float] = None,
    max_gap_seconds: Optional[float] = None,
) -> dict[int, str]:
    prev_idle: dict[int, str] = {}
    if not isinstance(prev_record, dict):
        return prev_idle
    if str(prev_record.get("host") or "").lower() != host.lower():
        return prev_idle
    if prev_record.get("ok") is True and isinstance(prev_record.get("gpus"), list):
        for pg in prev_record["gpus"]:
            if not isinstance(pg, dict):
                continue
            pidx = pg.get("index")
            psince = pg.get("idle_since")
            if isinstance(pidx, int) and not isinstance(pidx, bool) and isinstance(psince, str) and psince.strip():
                prev_idle[pidx] = psince.strip()
        return prev_idle
    # Preserve prior idle_since across brief transient probe errors within max_gap_seconds.
    saved = prev_record.get("last_idle_since")
    last_ok_at = parse_iso_epoch(prev_record.get("last_ok_at"))
    if isinstance(saved, dict) and last_ok_at is not None:
        if max_gap_seconds is None or now_epoch is None or (now_epoch - last_ok_at) <= max_gap_seconds:
            for k, v in saved.items():
                if isinstance(v, str) and v.strip():
                    try:
                        prev_idle[int(k)] = v.strip()
                    except ValueError:
                        continue
    return prev_idle


def apply_idle_since(
    gpus: list[dict[str, Any]],
    prev_record: Optional[dict[str, Any]],
    host: str,
    probed_at: str,
    *,
    max_error_gap_seconds: Optional[float] = None,
) -> tuple[list[dict[str, Any]], int]:
    """Attach `idle_since` to each GPU, carrying over from `prev_record` while the GPU stays idle."""
    prev_idle = _extract_prev_idle(
        prev_record,
        host,
        now_epoch=parse_iso_epoch(probed_at),
        max_gap_seconds=max_error_gap_seconds,
    )

    out: list[dict[str, Any]] = []
    idle_count = 0
    for g in gpus:
        idx = int(g["index"])
        util = g.get("util")
        mem_used = g.get("mem_used")
        mem_total = g.get("mem_total")
        if is_gpu_idle(util, mem_used):
            since: Optional[str] = prev_idle.get(idx, probed_at)
            idle_count += 1
        else:
            since = None
        out.append({
            "index": idx,
            "util": util,
            "mem_used": mem_used,
            "mem_total": mem_total,
            "idle_since": since,
        })
    return out, idle_count


def probe_ssh_gpu_status(
    host: str,
    gq_root: Optional[str] = None,
    timeout: float = DEFAULT_PROBE_TIMEOUT_S,
    *,
    connect_timeout: int = DEFAULT_CONNECT_TIMEOUT_S,
    abort_event: Optional[threading.Event] = None,
) -> tuple[bool, list[dict[str, Any]], dict[str, Any], Optional[str]]:
    """Run one read-only SSH probe against `host`. Never raises; returns `(ok, gpus, gq, error)`."""
    if not host or str(host).strip().startswith("-"):
        return False, [], {}, f"invalid ssh host: {host!r}"
    script = build_remote_probe_script(gq_root)
    ct = max(1, int(min(connect_timeout, max(1.0, timeout))))
    cmd = [
        "ssh",
        "-o", "BatchMode=yes",
        "-o", f"ConnectTimeout={ct}",
        "-o", "ServerAliveInterval=5",
        "-o", "ServerAliveCountMax=2",
        "--",
        host,
        "bash -s",
    ]
    try:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            creationflags=_NO_WINDOW if os.name == "nt" else 0,
        )
    except OSError as exc:
        return False, [], {}, f"ssh launch failed: {exc}"
    try:
        payload = script.encode("utf-8")
        if abort_event is None:
            out_b, err_b = proc.communicate(payload, timeout=timeout)
        else:
            deadline = time.monotonic() + float(timeout)
            sent = False
            while True:
                if abort_event.is_set():
                    kill_process_tree(proc.pid)
                    try:
                        proc.communicate(timeout=1)
                    except Exception:  # noqa: BLE001
                        pass
                    return False, [], {}, "probe aborted (server shutting down)"
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise subprocess.TimeoutExpired(cmd, timeout)
                slice_t = min(0.5, remaining)
                try:
                    out_b, err_b = proc.communicate(payload if not sent else None, timeout=slice_t)
                    break
                except subprocess.TimeoutExpired:
                    sent = True
                    continue
    except subprocess.TimeoutExpired:
        kill_process_tree(proc.pid)
        try:
            proc.communicate(timeout=3)
        except Exception:  # noqa: BLE001
            pass
        return False, [], {}, f"ssh {host} timed out after {timeout:.0f}s"
    except OSError as exc:
        kill_process_tree(proc.pid)
        return False, [], {}, f"ssh {host} I/O error: {exc}"
    stdout = out_b.decode("utf-8", "replace")
    stderr = err_b.decode("utf-8", "replace").strip()
    if "===GPU===" not in stdout and proc.returncode != 0:
        msg = " ".join((stderr or stdout).split())[-220:] or f"exit {proc.returncode}"
        return False, [], {}, f"ssh {host} failed (exit {proc.returncode}): {msg}"
    ok, gpus, gq, err = parse_probe_output(stdout)
    if not ok and not err and stderr:
        err = " ".join(stderr.split())[-220:]
    return ok, gpus, gq, err


def read_gpu_status(status_file: Path) -> Optional[dict[str, Any]]:
    data = read_json(status_file, default=None)
    return data if isinstance(data, dict) else None


def is_status_fresh(
    record: Optional[dict[str, Any]],
    host: str,
    interval_seconds: float,
    *,
    now_epoch: Optional[float] = None,
) -> bool:
    if not isinstance(record, dict) or interval_seconds <= 0:
        return False
    if str(record.get("host") or "").lower() != host.lower():
        return False
    probed_ts = parse_iso_epoch(record.get("probed_at"))
    if probed_ts is None:
        return False
    now = time.time() if now_epoch is None else float(now_epoch)
    age = now - probed_ts
    margin = min(1.0, float(interval_seconds) * 0.1)
    return -_FUTURE_SKEW_GRACE_S <= age < max(0.0, float(interval_seconds) - margin)


def poll_once_if_stale(
    *,
    status_file: Path,
    lock_file: Path,
    host: str,
    gq_root: Optional[str] = None,
    interval_seconds: float = 60.0,
    force: bool = False,
    timeout: float = DEFAULT_PROBE_TIMEOUT_S,
    probe_fn: Optional[ProbeFn] = None,
    now_fn: Optional[Callable[[], float]] = None,
    abort_event: Optional[threading.Event] = None,
    write_file: bool = True,
) -> tuple[bool, Optional[dict[str, Any]]]:
    """Probe `host` and atomically write `status_file` unless a fresh result exists or another process holds `lock_file`.

    When `write_file=False` (e.g. `ztc-wf gpu --host <non-default>`), probes directly without touching
    the shared lock or status file so the default host's `idle_since` history stays intact.
    Returns `(did_probe, record_or_none)`. Never raises on probe errors (writes `ok: false`).
    """
    clock = now_fn or time.time
    runner = probe_fn or (lambda h, gr, to: probe_ssh_gpu_status(h, gr, to, abort_event=abort_event))
    if not write_file:
        try:
            ok, raw_gpus, gq, err = runner(host, gq_root, timeout)
        except Exception as exc:  # noqa: BLE001
            ok, raw_gpus, gq, err = False, [], {}, f"{type(exc).__name__}: {str(exc)[:200]}"
        probed_at = utc_iso_now(clock())
        if ok:
            gpus, idle_count = apply_idle_since(raw_gpus, None, host, probed_at)
            return True, {
                "host": host, "probed_at": probed_at, "ok": True, "error": None,
                "gpus": gpus, "gq": dict(gq) if isinstance(gq, dict) else {}, "idle_count": idle_count,
            }
        return True, {
            "host": host, "probed_at": probed_at, "ok": False,
            "error": str(err or "unknown probe error")[:300],
            "gpus": [], "gq": dict(gq) if isinstance(gq, dict) else {}, "idle_count": 0,
        }

    if not force:
        existing = read_gpu_status(status_file)
        if is_status_fresh(existing, host, interval_seconds, now_epoch=clock()):
            return False, existing

    lock = FileLock(lock_file)
    try:
        if force:
            acquired = lock.acquire(timeout=min(15.0, max(2.0, timeout)))
        else:
            acquired = lock.try_acquire()
    except OSError as exc:
        existing = read_gpu_status(status_file)
        if not force:
            return False, existing
        return False, {
            "host": host, "probed_at": utc_iso_now(clock()), "ok": False,
            "error": f"could not acquire gpu status lock: {exc}",
            "gpus": [], "gq": {}, "idle_count": 0,
        }
    if not acquired:
        existing = read_gpu_status(status_file)
        if not force:
            return False, existing
        return False, {
            "host": host, "probed_at": utc_iso_now(clock()), "ok": False,
            "error": "another GPU probe is still holding the lock; retry shortly",
            "gpus": [], "gq": {}, "idle_count": 0,
        }

    try:
        prev = read_gpu_status(status_file)
        if not force and is_status_fresh(prev, host, interval_seconds, now_epoch=clock()):
            return False, prev
        try:
            ok, raw_gpus, gq, err = runner(host, gq_root, timeout)
        except Exception as exc:  # noqa: BLE001 - never crash caller/server
            ok, raw_gpus, gq, err = False, [], {}, f"{type(exc).__name__}: {str(exc)[:200]}"
        if abort_event is not None and abort_event.is_set():
            return False, prev
        now_ep = clock()
        probed_at = utc_iso_now(now_ep)
        max_gap = max(300.0, float(interval_seconds) * 3.0)
        if ok:
            gpus, idle_count = apply_idle_since(
                raw_gpus, prev, host, probed_at, max_error_gap_seconds=max_gap,
            )
            record: dict[str, Any] = {
                "host": host,
                "probed_at": probed_at,
                "ok": True,
                "error": None,
                "gpus": gpus,
                "gq": dict(gq) if isinstance(gq, dict) else {},
                "idle_count": idle_count,
            }
        else:
            record = {
                "host": host,
                "probed_at": probed_at,
                "ok": False,
                "error": str(err or "unknown probe error")[:300],
                "gpus": [],
                "gq": dict(gq) if isinstance(gq, dict) else {},
                "idle_count": 0,
            }
            prior_idle = _extract_prev_idle(prev, host, now_epoch=now_ep, max_gap_seconds=max_gap)
            if prior_idle:
                last_ok = (
                    prev.get("probed_at") if (isinstance(prev, dict) and prev.get("ok") is True)
                    else (prev.get("last_ok_at") if isinstance(prev, dict) else None)
                )
                if isinstance(last_ok, str) and last_ok.strip():
                    record["last_ok_at"] = last_ok.strip()
                    record["last_idle_since"] = {str(k): v for k, v in prior_idle.items()}
        try:
            atomic_write_json(status_file, record)
        except OSError as exc:
            logger.debug("Could not write gpu_status.json (%s): %s", status_file, exc)
        return True, record
    finally:
        lock.release()


def gpu_status_summary(status_file: Path, *, now_epoch: Optional[float] = None) -> Optional[dict[str, Any]]:
    """Compact summary of `<state_dir>/gpu_status.json` for `wf_health_check` (pure disk read)."""
    rec = read_gpu_status(status_file)
    if rec is None:
        return None
    probed_ts = parse_iso_epoch(rec.get("probed_at"))
    now = time.time() if now_epoch is None else float(now_epoch)
    age = round(max(0.0, now - probed_ts), 1) if probed_ts is not None else None
    gpus = rec.get("gpus") if isinstance(rec.get("gpus"), list) else []
    out: dict[str, Any] = {
        "host": rec.get("host"),
        "probed_at": rec.get("probed_at"),
        "age_seconds": age,
        "ok": rec.get("ok"),
        "gpu_count": len(gpus),
        "idle_count": rec.get("idle_count", 0),
        "gq": rec.get("gq") if isinstance(rec.get("gq"), dict) else {},
    }
    if rec.get("error"):
        out["error"] = rec.get("error")
    return out


def _fmt_idle_duration(idle_since: Optional[str], now_epoch: float) -> str:
    ts = parse_iso_epoch(idle_since)
    if ts is None:
        return "idle"
    mins = max(0, int((now_epoch - ts) // 60))
    if mins < 60:
        return f"idle ({mins}m)"
    hrs, rem = divmod(mins, 60)
    return f"idle ({hrs}h{rem:02d}m)"


def format_gpu_table(record: dict[str, Any], *, now_epoch: Optional[float] = None) -> str:
    """Format a compact human-readable table for `ztc-wf gpu`."""
    host = record.get("host") or "?"
    probed_at = record.get("probed_at") or "?"
    if not record.get("ok"):
        err = record.get("error") or "probe failed"
        lines = [f"GPU status: {host}  @ {probed_at}  (ERROR: {err})"]
        gq = record.get("gq")
        if isinstance(gq, dict) and gq:
            lines.append(_format_gq_line(gq))
        return "\n".join(lines) + "\n"

    gpus = record.get("gpus") if isinstance(record.get("gpus"), list) else []
    idle_count = int(record.get("idle_count") or 0)
    ref_epoch = parse_iso_epoch(probed_at) if now_epoch is None else float(now_epoch)
    if ref_epoch is None:
        ref_epoch = time.time()
    lines = [
        f"GPU status: {host}  @ {probed_at}  (ok, idle: {idle_count}/{len(gpus)})",
    ]
    if gpus:
        lines.append(f"{'IDX':>3}  {'UTIL%':>5}  {'MEM (MiB)':>14}  STATE")
        for g in gpus:
            if not isinstance(g, dict):
                continue
            idx = g.get("index", "?")
            u = g.get("util")
            mu = g.get("mem_used")
            mt = g.get("mem_total")
            u_s = f"{u}%" if u is not None else "N/A"
            m_s = f"{mu if mu is not None else '?'} / {mt if mt is not None else '?'}"
            state = _fmt_idle_duration(g.get("idle_since"), ref_epoch) if g.get("idle_since") else "busy"
            lines.append(f"{idx:>3}  {u_s:>5}  {m_s:>14}  {state}")
    else:
        lines.append("  (no GPUs reported)")
    gq = record.get("gq")
    if isinstance(gq, dict) and gq:
        lines.append(_format_gq_line(gq))
    return "\n".join(lines) + "\n"


def _format_gq_line(gq: dict[str, Any]) -> str:
    if gq.get("error"):
        return f"gq: ERROR ({gq['error']})"
    running = gq.get("running")
    pending = gq.get("pending")
    base = f"gq: running={running if running is not None else '?'} pending={pending if pending is not None else '?'}"
    extras = [f"{k}={gq[k]}" for k in ("ready", "blocked", "held") if k in gq and gq[k] is not None]
    if extras:
        base += f" ({' '.join(extras)})"
    if gq.get("note"):
        base += f" [{gq['note']}]"
    return base


async def gpu_poll_loop(
    *,
    status_file: Path,
    lock_file: Path,
    host: str,
    gq_root: Optional[str],
    interval_seconds: float,
    timeout: float = DEFAULT_PROBE_TIMEOUT_S,
    probe_fn: Optional[ProbeFn] = None,
    stop_event: Optional[asyncio.Event] = None,
    abort_event: Optional[threading.Event] = None,
    jitter: bool = True,
) -> None:
    """Background asyncio loop probing `host` at most once per `interval_seconds` across all processes."""
    if interval_seconds <= 0 or not host:
        return
    first = True
    while stop_event is None or not stop_event.is_set():
        try:
            await asyncio.to_thread(
                poll_once_if_stale,
                status_file=status_file,
                lock_file=lock_file,
                host=host,
                gq_root=gq_root,
                interval_seconds=interval_seconds,
                force=False,
                timeout=timeout,
                probe_fn=probe_fn,
                abort_event=abort_event,
            )
        except asyncio.CancelledError:
            if abort_event is not None:
                abort_event.set()
            raise
        except Exception as exc:  # noqa: BLE001 - never leak into the MCP server
            logger.debug("GPU poll tick error: %s", exc)
        delay = float(interval_seconds)
        if jitter and not first:
            delay += random.uniform(0.0, min(2.0, delay * 0.05))
        first = False
        if stop_event is not None:
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=delay)
                break
            except asyncio.TimeoutError:
                continue
        else:
            await asyncio.sleep(delay)
