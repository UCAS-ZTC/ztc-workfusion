"""Stateful fake `google-colab-cli`, fake loopback Jupyter proxy, and fake SSH server for tests.

Runs with zero network calls outside 127.0.0.1 and zero real Google/Colab credentials.
All proxy tokens are synthetic placeholders (``FAKE-PROXY-TOKEN-...``).
"""

from __future__ import annotations

import base64
import hashlib
import http.server
import json
import os
import posixpath
import re
import shlex
import shutil
import socketserver
import subprocess
import sys
import tarfile
import threading
import time
import urllib.parse
from pathlib import Path
from typing import Any, Optional

DEFAULT_ACCEL_RATES: dict[str, float] = {
    "CPU": 0.10,
    "T4": 1.96,
    "L4": 4.82,
    "G4": 5.20,
    "A100": 11.77,
    "H100": 15.00,
    "V2-8": 2.00,
    "V5E-1": 3.50,
    "V6E-1": 6.00,
}


# ---------------------------------------------------------------------------- JSON state helpers

def _load_state(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {
            "balance_cu": 2500.0,
            "rate_override": None,
            "sessions": {},  # endpoint -> {name, endpoint, accelerator, shape, variant, status, rate, vm_root, url, token, kernel_id}
            "next_ep": 1,
            "calls": [],
            "faults": {},
            "jupyter_url": None,
            "vm_root": None,
            "exec_stdout_override": None,
            "exec_rc_override": None,
            "exec_sleep": 0.0,
            "busy": False,
        }
    return json.loads(path.read_text(encoding="utf-8"))


def _save_state(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".tmp.{os.getpid()}.{time.time_ns()}")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    for _ in range(20):
        try:
            os.replace(tmp, path)
            return
        except OSError:
            time.sleep(0.01)
    os.replace(tmp, path)


def _sync_cli_sessions_json(cli_config: Optional[str], state: dict[str, Any]) -> None:
    if not cli_config:
        return
    p = Path(cli_config)
    p.parent.mkdir(parents=True, exist_ok=True)
    out: dict[str, Any] = {}
    exp_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() + 3600))
    for ep, rec in state.get("sessions", {}).items():
        nm = rec.get("name")
        if not nm or nm == "?":
            continue
        if rec.get("omit_from_sessions_json"):
            continue
        out[nm] = {
            "name": nm,
            "endpoint": ep,
            "accelerator": rec.get("accelerator", "T4"),
            "url": rec.get("url") or state.get("jupyter_url") or "",
            "token": rec.get("token") or f"FAKE-PROXY-TOKEN-{ep}",
            "token_expires_at": rec.get("token_expires_at") or exp_iso,
            "kernel_id": rec.get("kernel_id") or f"kernel-{ep}",
        }
    tmp = p.with_suffix(f".tmp.{os.getpid()}.{time.time_ns()}")
    tmp.write_text(json.dumps(out, indent=2), encoding="utf-8")
    for _ in range(20):
        try:
            os.replace(tmp, p)
            return
        except OSError:
            time.sleep(0.01)
    os.replace(tmp, p)


# ---------------------------------------------------------------------------- POSIX virtual root shim

def _map_posix_to_local(root: Path, p: str) -> Path:
    norm = posixpath.normpath(p.replace("\\", "/"))
    rel = norm.lstrip("/")
    if not rel or rel == ".":
        return root
    return root / Path(*[part for part in rel.split("/") if part and part != "."])


def _run_script_in_virtual_root_raw(
    root: Path,
    script: str,
    args: list[str],
    *,
    env_extra: Optional[dict[str, str]] = None,
    stdin_bytes: Optional[bytes] = None,
) -> tuple[int, bytes, bytes]:
    """Execute a POSIX-path Python script against a local virtual root directory on Windows/POSIX (raw bytes I/O)."""
    root_abs = root.resolve()
    root_abs.mkdir(parents=True, exist_ok=True)
    home_local = root_abs / "home" / "tester"
    home_local.mkdir(parents=True, exist_ok=True)
    (root_abs / "tmp").mkdir(parents=True, exist_ok=True)
    (root_abs / "content").mkdir(parents=True, exist_ok=True)

    # Translate embedded POSIX string literals and os/open/tarfile calls via a lightweight bootstrap.
    bootstrap = r'''
import builtins, os, posixpath, shutil, sys, tarfile

_ROOT = os.path.realpath(os.environ["WF_FAKE_VROOT"])
_orig_sep = os.sep
_HOME_POSIX = "/home/tester"

def _is_vposix(p):
    if not isinstance(p, str):
        return False
    if p.startswith("~/") or p == "~":
        return True
    if p.startswith("/") and not p.startswith("//"):
        return True
    return False

def _to_local(p):
    if isinstance(p, os.PathLike):
        p = os.fspath(p)
    if not isinstance(p, str):
        return p
    if p == "~":
        p = _HOME_POSIX
    elif p.startswith("~/"):
        p = _HOME_POSIX + p[1:]
    if p.startswith("/") and not p.startswith("//"):
        norm = posixpath.normpath(p)
        rel = norm.lstrip("/")
        if not rel or rel == ".":
            return _ROOT
        return os.path.join(_ROOT, *rel.split("/"))
    return p

def _to_posix(p):
    rp = _orig_realpath(p)
    rl = rp.lower() if os.name == "nt" else rp
    bl = _ROOT.lower() if os.name == "nt" else _ROOT
    if rl == bl:
        return "/"
    if rl.startswith(bl + _orig_sep):
        rel = rp[len(_ROOT) + 1:].replace("\\", "/")
        return "/" + rel
    return rp.replace("\\", "/")

_orig_open = builtins.open
def _vopen(file, *a, **kw):
    return _orig_open(_to_local(file), *a, **kw)
builtins.open = _vopen

_orig_expanduser = os.path.expanduser
os.path.expanduser = lambda p: (_HOME_POSIX + p[1:]) if isinstance(p, str) and (p == "~" or p.startswith("~/")) else _orig_expanduser(p)

_orig_realpath = os.path.realpath
def _vrealpath(p, **kw):
    if isinstance(p, str) and _is_vposix(p):
        loc = _to_local(p)
        # Follow symlink mapping file if present (`<dir>/.wf_symlink_map.json`).
        res = _orig_realpath(loc, **kw)
        smap_path = os.path.join(_ROOT, ".wf_symlink_map.json")
        if os.path.isfile(smap_path):
            import json
            try:
                smap = json.loads(_orig_open(smap_path, encoding="utf-8").read())
            except Exception:
                smap = {}
            norm_p = posixpath.normpath(os.path.expanduser(p))
            for k, v in smap.items():
                kn = posixpath.normpath(k)
                if norm_p == kn:
                    return posixpath.normpath(v)
                if norm_p.startswith(kn + "/"):
                    return posixpath.normpath(v + norm_p[len(kn):])
        return _to_posix(res)
    return _orig_realpath(p, **kw)
os.path.realpath = _vrealpath

for _fn_name in ("exists", "lexists", "isfile", "isdir", "islink", "getsize"):
    _orig = getattr(os.path, _fn_name)
    setattr(os.path, _fn_name, (lambda o: (lambda p: o(_to_local(p))))(_orig))

_orig_normpath = os.path.normpath
os.path.normpath = lambda p: posixpath.normpath(p) if (isinstance(p, str) and _is_vposix(p)) else _orig_normpath(p)
_orig_dirname = os.path.dirname
os.path.dirname = lambda p: posixpath.dirname(p) if (isinstance(p, str) and _is_vposix(p)) else _orig_dirname(p)
_orig_basename = os.path.basename
os.path.basename = lambda p: posixpath.basename(p) if (isinstance(p, str) and _is_vposix(p)) else _orig_basename(p)
_orig_isabs = os.path.isabs
os.path.isabs = lambda p: True if (isinstance(p, str) and _is_vposix(p)) else _orig_isabs(p)

_orig_lstat = os.lstat
os.lstat = lambda p, *a, **kw: _orig_lstat(_to_local(p), *a, **kw)
_orig_stat = os.stat
os.stat = lambda p, *a, **kw: _orig_stat(_to_local(p), *a, **kw)
_orig_os_open = os.open
os.open = lambda p, flags, *a, **kw: _orig_os_open(_to_local(p), flags | getattr(os, "O_BINARY", 0), *a, **kw)
_orig_chmod = os.chmod
os.chmod = lambda p, mode, *a, **kw: _orig_chmod(_to_local(p), mode, *a, **kw)
_orig_readlink = os.readlink
def _vreadlink(p, *a, **kw):
    res = _orig_readlink(_to_local(p), *a, **kw)
    if isinstance(res, str):
        clean_r = res[4:] if res.startswith("\\\\?\\") else res
        rl = clean_r.lower() if os.name == "nt" else clean_r
        bl = _ROOT.lower() if os.name == "nt" else _ROOT
        if rl == bl:
            return "/"
        if rl.startswith(bl + _orig_sep):
            return "/" + clean_r[len(_ROOT) + 1:].replace("\\", "/")
        if not (len(clean_r) >= 2 and clean_r[1] == ":" and clean_r[0].isalpha()):
            return clean_r.replace("\\", "/")
    return res
os.readlink = _vreadlink
_orig_symlink = os.symlink
def _vsymlink(src, dst, *a, **kw):
    src_m = _to_local(src) if (isinstance(src, str) and _is_vposix(src)) else src
    return _orig_symlink(src_m, _to_local(dst), *a, **kw)
os.symlink = _vsymlink
_orig_makedirs = os.makedirs
os.makedirs = lambda p, *a, **kw: _orig_makedirs(_to_local(p), *a, **kw)
_orig_remove = os.remove
os.remove = lambda p, *a, **kw: _orig_remove(_to_local(p), *a, **kw)
_orig_unlink = os.unlink
os.unlink = lambda p, *a, **kw: _orig_unlink(_to_local(p), *a, **kw)
_orig_replace = os.replace
os.replace = lambda s, d, *a, **kw: _orig_replace(_to_local(s), _to_local(d), *a, **kw)
_orig_listdir = os.listdir
os.listdir = lambda p=".", *a, **kw: _orig_listdir(_to_local(p), *a, **kw)
_orig_walk = os.walk
def _vwalk(top, *a, **kw):
    was_vp = isinstance(top, str) and _is_vposix(top)
    for dp, dns, fns in _orig_walk(_to_local(top), *a, **kw):
        yield (_to_posix(dp) if was_vp else dp), dns, fns
os.walk = _vwalk
_orig_rmtree = shutil.rmtree
shutil.rmtree = lambda p, *a, **kw: _orig_rmtree(_to_local(p), *a, **kw)
_orig_disk_usage = shutil.disk_usage
def _vdisk_usage(p):
    ov = os.environ.get("WF_FAKE_DISK_FREE_BYTES")
    if ov is not None:
        du = _orig_disk_usage(_to_local(p))
        free_b = int(ov)
        tot_b = max(du.total, free_b)
        return shutil._ntuple_diskusage(tot_b, max(0, tot_b - free_b), free_b)
    return _orig_disk_usage(_to_local(p))
shutil.disk_usage = _vdisk_usage
_orig_join = os.path.join
def _vjoin(a, *p):
    if isinstance(a, str) and _is_vposix(a):
        return posixpath.join(a, *[str(x).replace("\\", "/") for x in p])
    return _orig_join(a, *p)
os.path.join = _vjoin
_orig_relpath = os.path.relpath
def _vrelpath(p, start=None):
    if isinstance(p, str) and _is_vposix(p) and (start is None or (isinstance(start, str) and _is_vposix(start))):
        return posixpath.relpath(p, start or "/")
    return _orig_relpath(_to_local(p), _to_local(start) if start is not None else None)
os.path.relpath = _vrelpath
_orig_topen = tarfile.open
def _vtopen(name=None, *a, **kw):
    tf = _orig_topen(_to_local(name) if isinstance(name, str) else name, *a, **kw)
    _orig_add = tf.add
    def _vadd(n, *aa, **kk):
        prev_sep = os.sep
        os.sep = _orig_sep
        try:
            return _orig_add(_to_local(n) if isinstance(n, str) else n, *aa, **kk)
        finally:
            os.sep = prev_sep
    tf.add = _vadd
    _orig_ex = tf.extractall
    def _vex(path=".", *aa, **kk):
        prev_sep = os.sep
        os.sep = _orig_sep
        try:
            return _orig_ex(_to_local(path) if isinstance(path, str) else path, *aa, **kk)
        finally:
            os.sep = prev_sep
    tf.extractall = _vex
    return tf
tarfile.open = _vtopen
_orig_sep = os.sep
if os.name == "nt":
    os.sep = "/"

_code = _orig_open(os.environ["WF_FAKE_SCRIPT_FILE"], encoding="utf-8").read()
sys.argv = ["-"] + sys.argv[1:]
exec(compile(_code, "<virtual>", "exec"), {"__name__": "__main__"})
'''
    tmp_dir = root_abs.parent / "_vexec_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    script_file = tmp_dir / f"s_{os.getpid()}_{time.time_ns()}.py"
    script_file.write_text(script, encoding="utf-8")
    env = dict(os.environ)
    env["WF_FAKE_VROOT"] = str(root_abs)
    env["WF_FAKE_SCRIPT_FILE"] = str(script_file)
    env["PYTHONUTF8"] = "1"
    if env_extra:
        env.update(env_extra)
    try:
        proc = subprocess.run(
            [sys.executable, "-c", bootstrap] + list(args),
            input=stdin_bytes,
            capture_output=True,
            env=env,
            timeout=60,
        )
        return proc.returncode, proc.stdout, proc.stderr
    finally:
        try:
            script_file.unlink()
        except OSError:
            pass


def _run_script_in_virtual_root(root: Path, script: str, args: list[str], *, env_extra: Optional[dict[str, str]] = None) -> tuple[int, str, str]:
    """Execute a POSIX-path Python script against a local virtual root directory on Windows/POSIX."""
    rc, out_b, err_b = _run_script_in_virtual_root_raw(root, script, args, env_extra=env_extra)
    return rc, out_b.decode("utf-8", "replace"), err_b.decode("utf-8", "replace")


# ---------------------------------------------------------------------------- Fake loopback Jupyter server

class _ThreadingHTTP(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class FakeJupyterServer:
    """In-process loopback HTTP server emulating Colab's Jupyter Contents + Files + Kernels APIs."""

    def __init__(self, vm_root: Path, *, expected_token: Optional[str] = None) -> None:
        self.vm_root = vm_root.resolve()
        self.vm_root.mkdir(parents=True, exist_ok=True)
        (self.vm_root / "tmp").mkdir(exist_ok=True)
        (self.vm_root / "content").mkdir(exist_ok=True)
        self.expected_token = expected_token
        self.require_query_token: bool = False
        self.max_put_bytes: Optional[int] = None  # triggers HTTP 413 when raw decoded chunk exceeds limit
        self.reject_tmp_put: bool = False
        self.files_status_override: Optional[int] = None  # e.g. 404 to test split fallback
        self.corrupt_put_after_write: bool = False
        self.corrupt_files_get: bool = False
        self.redirect_location: Optional[str] = None
        self.kernel_state: str = "idle"
        self.interrupted_kernels: list[str] = []
        self.put_chunks_seen: list[tuple[str, Optional[int], int]] = []
        self.requests_seen: list[tuple[str, str]] = []
        self._chunk_buffers: dict[str, bytearray] = {}
        self._lock = threading.Lock()
        self._server = _ThreadingHTTP(("127.0.0.1", 0), self._make_handler())
        host, port = self._server.server_address
        self.base_url = f"http://{host}:{port}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=3.0)

    def __enter__(self) -> "FakeJupyterServer":
        return self

    def __exit__(self, *_a: Any) -> None:
        self.close()

    def _make_handler(self) -> type[http.server.BaseHTTPRequestHandler]:
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _check_auth(self, parsed: urllib.parse.ParseResult) -> bool:
                qs = urllib.parse.parse_qs(parsed.query)
                hdr_tok = self.headers.get("X-Colab-Runtime-Proxy-Token")
                qry_tok = (qs.get("colab-runtime-proxy-token") or [None])[0]
                if outer.require_query_token:
                    if not qry_tok:
                        self._send_json(403, {"error": "query token required"})
                        return False
                    if outer.expected_token and qry_tok != outer.expected_token:
                        self._send_json(403, {"error": "bad token"})
                        return False
                    return True
                if outer.expected_token:
                    if hdr_tok != outer.expected_token and qry_tok != outer.expected_token:
                        self._send_json(401, {"error": "unauthorized"})
                        return False
                return True

            def _send_json(self, code: int, obj: Any) -> None:
                raw = json.dumps(obj).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def _maybe_redirect(self) -> bool:
                if outer.redirect_location:
                    self.send_response(302)
                    self.send_header("Location", outer.redirect_location)
                    self.end_headers()
                    return True
                return False

            def do_GET(self) -> None:  # noqa: N802
                parsed = urllib.parse.urlparse(self.path)
                outer.requests_seen.append(("GET", parsed.path))
                if self._maybe_redirect():
                    return
                if not self._check_auth(parsed):
                    return
                qs = urllib.parse.parse_qs(parsed.query)
                if parsed.path == "/api/kernels":
                    self._send_json(200, [{"id": "kernel-1", "execution_state": outer.kernel_state}])
                    return
                if parsed.path.startswith("/api/contents/"):
                    rel = urllib.parse.unquote(parsed.path[len("/api/contents/"):])
                    loc = _map_posix_to_local(outer.vm_root, "/" + rel)
                    if not loc.exists():
                        self._send_json(404, {"message": "not found"})
                        return
                    content_flag = (qs.get("content") or ["1"])[0]
                    if loc.is_dir():
                        self._send_json(200, {"name": loc.name, "path": rel, "type": "directory", "size": 0})
                        return
                    sz = loc.stat().st_size
                    if content_flag == "0":
                        self._send_json(200, {"name": loc.name, "path": rel, "type": "file", "size": sz})
                        return
                    data = loc.read_bytes()
                    if outer.corrupt_files_get and data:
                        data = bytes([data[0] ^ 0xFF]) + data[1:]
                    self._send_json(
                        200,
                        {
                            "name": loc.name,
                            "path": rel,
                            "type": "file",
                            "size": len(data),
                            "format": "base64",
                            "content": base64.b64encode(data).decode("ascii"),
                        },
                    )
                    return
                if parsed.path.startswith("/files/"):
                    if outer.files_status_override is not None:
                        self._send_json(outer.files_status_override, {"error": "files disabled"})
                        return
                    rel = urllib.parse.unquote(parsed.path[len("/files/"):])
                    loc = _map_posix_to_local(outer.vm_root, "/" + rel)
                    if not loc.is_file():
                        self._send_json(404, {"message": "not found"})
                        return
                    data = loc.read_bytes()
                    if outer.corrupt_files_get and data:
                        data = bytes([data[0] ^ 0xFF]) + data[1:]
                    self.send_response(200)
                    self.send_header("Content-Type", "application/octet-stream")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    for i in range(0, len(data), 32768):
                        self.wfile.write(data[i : i + 32768])
                    return
                self._send_json(404, {"error": "unknown route"})

            def do_PUT(self) -> None:  # noqa: N802
                parsed = urllib.parse.urlparse(self.path)
                outer.requests_seen.append(("PUT", parsed.path))
                if self._maybe_redirect():
                    return
                if not self._check_auth(parsed):
                    return
                clen = int(self.headers.get("Content-Length") or "0")
                body = self.rfile.read(clen)
                if not parsed.path.startswith("/api/contents/"):
                    self._send_json(404, {"error": "unknown route"})
                    return
                rel = urllib.parse.unquote(parsed.path[len("/api/contents/"):])
                if outer.reject_tmp_put and rel.startswith("tmp/"):
                    self._send_json(403, {"error": "tmp disallowed"})
                    return
                payload = json.loads(body.decode("utf-8"))
                raw = base64.b64decode(payload.get("content") or "")
                chunk = payload.get("chunk")
                if outer.max_put_bytes is not None and len(raw) > outer.max_put_bytes:
                    self._send_json(413, {"error": "chunk too large"})
                    return
                loc = _map_posix_to_local(outer.vm_root, "/" + rel)
                loc.parent.mkdir(parents=True, exist_ok=True)
                with outer._lock:
                    outer.put_chunks_seen.append((rel, chunk, len(raw)))
                    if chunk is None:
                        data_out = (bytes([raw[0] ^ 0xFF]) + raw[1:]) if (outer.corrupt_put_after_write and raw) else raw
                        loc.write_bytes(data_out)
                        final_sz = len(data_out)
                    elif chunk == 1:
                        outer._chunk_buffers[rel] = bytearray(raw)
                        loc.write_bytes(raw)
                        final_sz = len(raw)
                    elif chunk == -1:
                        buf = outer._chunk_buffers.pop(rel, bytearray())
                        buf.extend(raw)
                        data_out = bytes(buf)
                        if outer.corrupt_put_after_write and data_out:
                            data_out = bytes([data_out[0] ^ 0xFF]) + data_out[1:]
                        loc.write_bytes(data_out)
                        final_sz = len(data_out)
                    else:
                        buf = outer._chunk_buffers.setdefault(rel, bytearray())
                        buf.extend(raw)
                        loc.write_bytes(bytes(buf))
                        final_sz = len(buf)
                self._send_json(200, {"name": loc.name, "path": rel, "type": "file", "size": final_sz})

            def do_POST(self) -> None:  # noqa: N802
                parsed = urllib.parse.urlparse(self.path)
                outer.requests_seen.append(("POST", parsed.path))
                if not self._check_auth(parsed):
                    return
                clen = int(self.headers.get("Content-Length") or "0")
                if clen:
                    self.rfile.read(clen)
                m = re.match(r"^/api/kernels/([^/]+)/interrupt$", parsed.path)
                if m:
                    outer.interrupted_kernels.append(urllib.parse.unquote(m.group(1)))
                    self.send_response(204)
                    self.end_headers()
                    return
                self._send_json(404, {"error": "unknown route"})

            def do_DELETE(self) -> None:  # noqa: N802
                parsed = urllib.parse.urlparse(self.path)
                outer.requests_seen.append(("DELETE", parsed.path))
                if not self._check_auth(parsed):
                    return
                if parsed.path.startswith("/api/contents/"):
                    rel = urllib.parse.unquote(parsed.path[len("/api/contents/"):])
                    loc = _map_posix_to_local(outer.vm_root, "/" + rel)
                    if loc.is_file():
                        loc.unlink()
                    elif loc.is_dir():
                        shutil.rmtree(loc, ignore_errors=True)
                    else:
                        self._send_json(404, {"message": "not found"})
                        return
                    self.send_response(204)
                    self.end_headers()
                    return
                self._send_json(404, {"error": "unknown route"})

        return Handler


# ---------------------------------------------------------------------------- Fake SSH runner

def make_fake_ssh_builder(server_root: Path):
    script_path = Path(__file__).resolve()
    root_str = str(server_root.resolve())

    def _builder(host: str, remote_cmd: str) -> list[str]:
        return [sys.executable, str(script_path), "--fake-ssh", root_str, host, remote_cmd]

    return _builder


def _handle_fake_ssh(root_str: str, host: str, remote_cmd: str) -> int:
    root = Path(root_str).resolve()
    root.mkdir(parents=True, exist_ok=True)
    cmd = remote_cmd.strip()

    # 1. `python3 - <args...>` or `...; exec "$py" [-I] - <args...>` (incl. binary `--wf-tar-stream`)
    m_exec_dash = re.search(r'exec "\$py"(?: -I)? -(?:\s+(.*))?$', cmd)
    if cmd.startswith("python3 -") or m_exec_dash is not None:
        if cmd.startswith("python3 -"):
            rest = cmd[len("python3 -"):].strip()
        else:
            rest = (m_exec_dash.group(1) or "").strip() if m_exec_dash else ""
        args = shlex.split(rest) if rest else []
        # Expand "$HOME"/... if emitted by _q_remote
        args = [a.replace("$HOME", "/home/tester") for a in args]
        code = sys.stdin.buffer.read().decode("utf-8", "replace")
        rc, out_b, err_b = _run_script_in_virtual_root_raw(root, code, args)
        sys.stdout.buffer.write(out_b)
        sys.stdout.buffer.flush()
        sys.stderr.buffer.write(err_b)
        sys.stderr.buffer.flush()
        return rc

    # 1b. Framed stdin receiver: `exec "$py" [-I] -c ...` (v1.4 drive-pull 4-byte length-prefixed script + binary stream)
    if re.search(r'exec "\$py"(?: -I)? -c ', cmd) and "<wf_dpull>" in cmd:
        import struct
        hdr = sys.stdin.buffer.read(4)
        if len(hdr) != 4:
            sys.stderr.write("fake_ssh: truncated framed bootstrap header\n")
            return 2
        slen = struct.unpack(">I", hdr)[0]
        sbuf = bytearray()
        while len(sbuf) < slen:
            p = sys.stdin.buffer.read(slen - len(sbuf))
            if not p:
                sys.stderr.write("fake_ssh: truncated framed bootstrap script\n")
                return 2
            sbuf.extend(p)
        payload = sys.stdin.buffer.read()
        rc, out_b, err_b = _run_script_in_virtual_root_raw(
            root, sbuf.decode("utf-8", "replace"), [], stdin_bytes=payload
        )
        sys.stdout.buffer.write(out_b)
        sys.stdout.buffer.flush()
        sys.stderr.buffer.write(err_b)
        sys.stderr.buffer.flush()
        return rc

    # 2. `tar -cf - -C <parent> -- <base>`
    if cmd.startswith("tar -cf - -C "):
        tokens = shlex.split(cmd)
        # ['tar', '-cf', '-', '-C', parent, '--', base]
        parent = tokens[4].replace("$HOME", "/home/tester")
        base = tokens[6]
        target = _map_posix_to_local(root, posixpath.join(parent, base))
        if not target.exists():
            sys.stderr.write(f"tar: {base}: Cannot stat: No such file or directory\n")
            return 2
        with tarfile.open(fileobj=sys.stdout.buffer, mode="w|") as tf:
            tf.add(target, arcname=base, recursive=True)
        sys.stdout.buffer.flush()
        return 0

    # 3. `mkdir -p <dst> && cat > <file>`
    if cmd.startswith("mkdir -p ") and " && cat > " in cmd:
        left, right = cmd.split(" && cat > ", 1)
        dst_tok = shlex.split(left[len("mkdir -p "):])[0].replace("$HOME", "/home/tester")
        file_tok = shlex.split(right)[0].replace("$HOME", "/home/tester")
        dst_local = _map_posix_to_local(root, dst_tok)
        dst_local.mkdir(parents=True, exist_ok=True)
        file_local = _map_posix_to_local(root, file_tok)
        file_local.parent.mkdir(parents=True, exist_ok=True)
        with file_local.open("wb") as fh:
            while True:
                buf = sys.stdin.buffer.read(65536)
                if not buf:
                    break
                fh.write(buf)
        return 0

    # 4. `rm -rf -- ...` or `rm -f ...`
    if cmd.startswith("rm "):
        tokens = shlex.split(cmd)
        for tok in tokens[1:]:
            if tok.startswith("-"):
                continue
            loc = _map_posix_to_local(root, tok.replace("$HOME", "/home/tester"))
            if loc.is_dir():
                shutil.rmtree(loc, ignore_errors=True)
            elif loc.exists():
                loc.unlink()
        return 0

    sys.stderr.write(f"fake_ssh unsupported command on {host}: {cmd}\n")
    return 1


# ---------------------------------------------------------------------------- Fake `colab` CLI entrypoint

def _format_session_line(rec: dict[str, Any]) -> str:
    nm = rec.get("name") or "?"
    ep = rec["endpoint"]
    acc = rec.get("accelerator", "T4")
    shape = rec.get("shape", "Standard")
    variant = rec.get("variant", "GPU" if acc in ("T4", "L4", "G4", "A100", "H100") else "DEFAULT")
    st = rec.get("status")
    line = f"[{nm}] {ep} | Hardware: {acc} | Shape: {shape} | Variant: {variant}"
    if st:
        line += f" | Status: {st}"
    return line


def _handle_cli(argv: list[str]) -> int:
    # Optional leading `--state <path>` passed via colab_command_prefix
    state_path: Optional[Path] = None
    cli_config: Optional[str] = None
    i = 0
    rest: list[str] = []
    while i < len(argv):
        a = argv[i]
        if a == "--state" and i + 1 < len(argv):
            state_path = Path(argv[i + 1])
            i += 2
        elif a == "--config" and i + 1 < len(argv):
            cli_config = argv[i + 1]
            i += 2
        elif a == "--auth" and i + 1 < len(argv):
            i += 2
        else:
            rest.append(a)
            i += 1

    if state_path is None:
        env_sp = os.environ.get("WF_FAKE_COLAB_STATE")
        if not env_sp:
            sys.stderr.write("fake_colab: missing --state or WF_FAKE_COLAB_STATE\n")
            return 2
        state_path = Path(env_sp)

    state = _load_state(state_path)
    state.setdefault("calls", []).append(rest)
    faults = state.setdefault("faults", {})

    if not rest:
        _save_state(state_path, state)
        sys.stdout.write("colab fake CLI\n")
        return 0

    sub = rest[0]
    sargs = rest[1:]

    if sub == "version":
        _save_state(state_path, state)
        sys.stdout.write("0.8.1-fake\n")
        return 0

    if sub == "usage":
        f_err = faults.get("usage_error")
        if f_err:
            _save_state(state_path, state)
            sys.stderr.write(str(f_err) + "\n")
            return 1
        sessions = state.get("sessions", {})
        if state.get("rate_override") is not None:
            rate = float(state["rate_override"])
        else:
            rate = sum(float(r.get("rate", DEFAULT_ACCEL_RATES.get(r.get("accelerator", "T4"), 1.96))) for r in sessions.values())
        bal = float(state.get("balance_cu", 2500.0))
        _save_state(state_path, state)
        sys.stdout.write(
            f"Current balance: {bal:.2f} compute units\n"
            f"Usage rate: {rate:.2f}/hr\n"
            f"Active assignments: {len(sessions)}\n"
        )
        return 0

    if sub in ("sessions", "status"):
        f_err = faults.get("sessions_error")
        if f_err:
            _save_state(state_path, state)
            sys.stderr.write(str(f_err) + "\n")
            return 1
        raw_out = faults.get("sessions_raw_stdout")
        if raw_out is not None:
            _save_state(state_path, state)
            sys.stdout.write(str(raw_out))
            return 0
        target_s: Optional[str] = None
        if "-s" in sargs:
            idx = sargs.index("-s")
            if idx + 1 < len(sargs):
                target_s = sargs[idx + 1]
        sessions = state.get("sessions", {})
        _sync_cli_sessions_json(cli_config, state)
        _save_state(state_path, state)
        matched = [
            rec for ep, rec in sessions.items()
            if target_s is None or rec.get("name") == target_s or ep == target_s
        ]
        if not matched:
            if target_s is not None:
                sys.stderr.write(f"Session '{target_s}' not found.\n")
                return 1
            sys.stdout.write("[colab] No active sessions found on server.\n")
            return 0
        for rec in matched:
            sys.stdout.write(_format_session_line(rec) + "\n")
        return 0

    if sub == "new":
        name = "default"
        accel = "CPU"
        high_mem = False
        j = 0
        while j < len(sargs):
            if sargs[j] == "-s" and j + 1 < len(sargs):
                name = sargs[j + 1]
                j += 2
            elif sargs[j] == "--gpu" and j + 1 < len(sargs):
                accel = sargs[j + 1].upper()
                j += 2
            elif sargs[j] == "--tpu" and j + 1 < len(sargs):
                accel = sargs[j + 1].upper()
                j += 2
            elif sargs[j] == "--high-mem":
                high_mem = True
                j += 1
            else:
                j += 1
        sleep_s = float(faults.get("new_sleep", 0.0) or 0.0)
        if faults.get("new_leak_unmapped_then_fail"):
            # Simulate assignment created on server as `[?]` right before CLI crashes/fails!
            count = int(faults.get("new_leak_count", 1) or 1)
            for _ in range(count):
                n = int(state.get("next_ep", 1))
                state["next_ep"] = n + 1
                ep = f"m-s-fake{n:04d}ep"
                state.setdefault("sessions", {})[ep] = {
                    "name": "?",
                    "endpoint": ep,
                    "accelerator": accel,
                    "shape": "High-RAM" if high_mem else "Standard",
                    "variant": "GPU" if accel != "CPU" else "DEFAULT",
                    "rate": DEFAULT_ACCEL_RATES.get(accel, 1.96),
                }
            _save_state(state_path, state)
            sys.stderr.write("simulated crash after assign before saving sessions.json\n")
            return 1
        if faults.get("new_error"):
            _save_state(state_path, state)
            sys.stderr.write(str(faults["new_error"]) + "\n")
            return 1
        if sleep_s > 0:
            if faults.get("new_create_before_sleep"):
                n = int(state.get("next_ep", 1))
                state["next_ep"] = n + 1
                ep = f"m-s-fake{n:04d}ep"
                state.setdefault("sessions", {})[ep] = {
                    "name": "?",
                    "endpoint": ep,
                    "accelerator": accel,
                    "shape": "High-RAM" if high_mem else "Standard",
                    "variant": "GPU" if accel != "CPU" else "DEFAULT",
                    "rate": DEFAULT_ACCEL_RATES.get(accel, 1.96),
                }
                _save_state(state_path, state)
            time.sleep(sleep_s)
        n = int(state.get("next_ep", 1))
        state["next_ep"] = n + 1
        ep = f"m-s-fake{n:04d}ep"
        state.setdefault("sessions", {})[ep] = {
            "name": name,
            "endpoint": ep,
            "accelerator": accel,
            "shape": "High-RAM" if high_mem else "Standard",
            "variant": "GPU" if accel != "CPU" else "DEFAULT",
            "rate": DEFAULT_ACCEL_RATES.get(accel, 1.96),
            "url": state.get("jupyter_url") or "",
            "token": f"FAKE-PROXY-TOKEN-{ep}",
            "kernel_id": f"kernel-{ep}",
        }
        _sync_cli_sessions_json(cli_config, state)
        _save_state(state_path, state)
        sys.stdout.write(f"[colab] Created session '{name}' ({ep}) with {accel}\n")
        return 0

    if sub == "stop":
        tgt = None
        if "-s" in sargs:
            idx = sargs.index("-s")
            if idx + 1 < len(sargs):
                tgt = sargs[idx + 1]
        if faults.get("stop_leave_alive"):
            _save_state(state_path, state)
            sys.stdout.write(f"[colab] Stopping '{tgt}'...\n")
            return 0
        if faults.get("stop_error"):
            _save_state(state_path, state)
            sys.stderr.write(str(faults["stop_error"]) + "\n")
            return 1
        sessions = state.get("sessions", {})
        found_ep = None
        for ep, rec in list(sessions.items()):
            if ep == tgt or rec.get("name") == tgt:
                found_ep = ep
                break
        if found_ep is None:
            _save_state(state_path, state)
            sys.stderr.write(f"Session '{tgt}' not found.\n")
            return 1
        if faults.get("stop_fail_by_name_only") and tgt != found_ep:
            _save_state(state_path, state)
            sys.stderr.write(f"Session '{tgt}' not found.\n")
            return 1
        del sessions[found_ep]
        _sync_cli_sessions_json(cli_config, state)
        _save_state(state_path, state)
        sys.stdout.write(f"[colab] Stopped '{tgt}' ({found_ep}).\n")
        return 0

    if sub == "exec":
        tgt = None
        script_file = None
        env_extra: dict[str, str] = {}
        j = 0
        while j < len(sargs):
            if sargs[j] == "-s" and j + 1 < len(sargs):
                tgt = sargs[j + 1]
                j += 2
            elif sargs[j] == "-f" and j + 1 < len(sargs):
                script_file = sargs[j + 1]
                j += 2
            elif sargs[j] == "--timeout" and j + 1 < len(sargs):
                j += 2
            elif sargs[j] == "--env" and j + 1 < len(sargs):
                kv = sargs[j + 1]
                if "=" in kv:
                    k, v = kv.split("=", 1)
                    env_extra[k] = v
                j += 2
            else:
                j += 1
        code = Path(script_file).read_text(encoding="utf-8") if script_file else sys.stdin.read()
        sleep_s = float(state.get("exec_sleep") or faults.get("exec_sleep") or 0.0)
        if sleep_s > 0:
            _save_state(state_path, state)
            time.sleep(sleep_s)
        if faults.get("exec_error"):
            _save_state(state_path, state)
            sys.stderr.write(str(faults["exec_error"]) + "\n")
            return 1
        sessions = state.get("sessions", {})
        rec = next((r for ep, r in sessions.items() if r.get("name") == tgt or ep == tgt), None)
        if rec is None:
            _save_state(state_path, state)
            sys.stderr.write(f"Session '{tgt}' not found.\n")
            return 1
        if state.get("exec_stdout_override") is not None:
            out = str(state["exec_stdout_override"])
            rc = int(state.get("exec_rc_override") or 0)
            _save_state(state_path, state)
            sys.stdout.write(out)
            return rc
        if "WF_BUSY=" in code:
            _save_state(state_path, state)
            sys.stdout.write("WF_BUSY=1\n" if state.get("busy") else "WF_BUSY=0\n")
            return 0
        vm_root_s = rec.get("vm_root") or state.get("vm_root")
        _save_state(state_path, state)
        if vm_root_s:
            rc, out, err = _run_script_in_virtual_root(Path(vm_root_s), code, [], env_extra=env_extra)
            if faults.get("exec_corrupt_manifest"):
                out = re.sub(r"WF_MANIFEST=[0-9a-f]+", "WF_MANIFEST=" + ("0" * 64), out)
            sys.stdout.write(out)
            sys.stderr.write(err)
            return rc
        # Simple fallback execution without vm_root
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env={**os.environ, **env_extra}, timeout=30)
        sys.stdout.write(proc.stdout)
        sys.stderr.write(proc.stderr)
        return proc.returncode

    if sub == "upload":
        # upload -s <name> <local> <remote>
        tgt = sargs[1]
        lp = Path(sargs[2])
        rp = sargs[3]
        vm_root_s = state.get("vm_root")
        _save_state(state_path, state)
        if vm_root_s:
            dst = _map_posix_to_local(Path(vm_root_s), rp)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(lp, dst)
        sys.stdout.write(f"[colab] Uploaded {lp.name} -> {tgt}:{rp}\n")
        return 0

    if sub == "download":
        # download -s <name> <remote> <local>
        tgt = sargs[1]
        rp = sargs[2]
        lp = Path(sargs[3])
        vm_root_s = state.get("vm_root")
        _save_state(state_path, state)
        if vm_root_s:
            src = _map_posix_to_local(Path(vm_root_s), rp)
            if not src.is_file():
                sys.stderr.write(f"Remote file not found: {rp}\n")
                return 1
            lp.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, lp)
        else:
            lp.parent.mkdir(parents=True, exist_ok=True)
            lp.write_bytes(b"fake-downloaded-content")
        sys.stdout.write(f"[colab] Downloaded {tgt}:{rp} -> {lp}\n")
        return 0

    _save_state(state_path, state)
    sys.stderr.write(f"fake_colab: unknown subcommand {sub!r}\n")
    return 2


def main(argv: list[str]) -> int:
    if len(argv) >= 4 and argv[0] == "--fake-ssh":
        return _handle_fake_ssh(argv[1], argv[2], argv[3])
    return _handle_cli(argv)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
