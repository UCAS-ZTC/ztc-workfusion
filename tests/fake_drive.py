"""Pure-stdlib loopback fake Google Drive v3 + OAuth2 server and WS-rejecting HTTP proxy for tests.

Uses strictly synthetic tokens (`FAKE-DRIVE-TOK-...`) and quota project (`my-quota-project`).
"""

from __future__ import annotations

import hashlib
import http.server
import json
import re
import socketserver
import threading
import time
import urllib.parse
import uuid
from typing import Any, Optional

_CR_CHUNK_RE = re.compile(r"^bytes\s+(\d+)-(\d+)/(\*|\d+)$")
_CR_QUERY_RE = re.compile(r"^bytes\s+\*/(\*|\d+)$")
_APP_PROP_Q_RE = re.compile(r"appProperties\s+has\s*\{\s*key='([^']+)'\s+and\s+value='([^']+)'\s*\}")
_NAME_Q_RE = re.compile(r"\bname\s*=\s*'([^']+)'")
_MIME_Q_RE = re.compile(r"\bmimeType\s*=\s*'([^']+)'")
_DL_RANGE_RE = re.compile(r"^bytes=(\d+)-(\d*)$")


class _ThreadedHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class FakeDriveServer:
    """In-memory Google Drive v3 + OAuth2 `/token` server with deterministic fault injection."""

    def __init__(self, *, quota_project: str = "my-quota-project") -> None:
        self.expected_quota_project = quota_project
        self.require_quota_project = True
        self.token_scope_response = "https://www.googleapis.com/auth/drive.file"
        self.token_counter = 0
        self.valid_tokens: set[str] = set()
        self.quota_limit: Optional[int] = 10 * 1024 * 1024 * 1024 * 1024  # 10 TiB
        self.quota_usage: int = 0

        self.reject_raw_patch: bool = False
        self.patch_override_seen: int = 0
        self.upload_faults: list[dict[str, Any]] = []
        self.download_faults: list[dict[str, Any]] = []
        self.non_final_chunk_sizes: list[int] = []
        self.non_final_chunk_ranges: list[tuple[int, int]] = []
        self.cancelled_sessions: list[str] = []
        self.request_log: list[dict[str, Any]] = []
        self.download_requests: int = 0

        self.files: dict[str, dict[str, Any]] = {}
        self.blobs: dict[str, bytes] = {}
        self.sessions: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()
        self._seq = 0

        outer = self

        class _Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                pass

            def _send_json(self, code: int, obj: Any, extra_headers: Optional[dict[str, str]] = None) -> None:
                raw = json.dumps(obj).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                if extra_headers:
                    for k, v in extra_headers.items():
                        self.send_header(k, v)
                self.end_headers()
                self.wfile.write(raw)

            def _send_empty(self, code: int, extra_headers: Optional[dict[str, str]] = None) -> None:
                self.send_response(code)
                self.send_header("Content-Length", "0")
                if extra_headers:
                    for k, v in extra_headers.items():
                        self.send_header(k, v)
                self.end_headers()

            def _read_body(self) -> bytes:
                cl = int(self.headers.get("Content-Length") or "0")
                return self.rfile.read(cl) if cl > 0 else b""

            def _check_auth_and_quota(self, method: str, path: str) -> bool:
                auth = str(self.headers.get("Authorization") or "")
                qp = str(self.headers.get("x-goog-user-project") or "")
                with outer._lock:
                    outer.request_log.append({
                        "method": method,
                        "path": path,
                        "has_auth": auth.startswith("Bearer "),
                        "quota_project": qp,
                        "override": self.headers.get("X-HTTP-Method-Override"),
                    })
                    valid = auth.startswith("Bearer ") and (
                        not outer.valid_tokens or auth[7:].strip() in outer.valid_tokens
                    )
                if not valid:
                    self._send_json(401, {"error": {"code": 401, "message": "Invalid Credentials", "status": "UNAUTHENTICATED"}})
                    return False
                if outer.require_quota_project and not qp:
                    self._send_json(403, {
                        "error": {
                            "code": 403,
                            "message": "Your application is authenticating by using local Application Default Credentials. The drive.googleapis.com API requires a quota project.",
                            "errors": [{"reason": "USER_PROJECT_DENIED", "message": "requires a quota project"}],
                        }
                    })
                    return False
                if outer.require_quota_project and outer.expected_quota_project and qp != outer.expected_quota_project:
                    self._send_json(403, {
                        "error": {
                            "code": 403,
                            "message": "Quota project mismatch.",
                            "errors": [{"reason": "SERVICE_DISABLED", "message": "API not enabled"}],
                        }
                    })
                    return False
                return True

            def do_POST(self) -> None:  # noqa: N802
                pu = urllib.parse.urlsplit(self.path)
                qs = urllib.parse.parse_qs(pu.query)
                body = self._read_body()

                if pu.path == "/token":
                    with outer._lock:
                        outer.token_counter += 1
                        tok = f"FAKE-DRIVE-TOK-{outer.token_counter}-{uuid.uuid4().hex[:8]}"
                        outer.valid_tokens.add(tok)
                        sc = outer.token_scope_response
                    self._send_json(200, {"access_token": tok, "scope": sc, "expires_in": 3599, "token_type": "Bearer"})
                    return

                override = (self.headers.get("X-HTTP-Method-Override") or "").strip().upper()
                if override == "PATCH" and pu.path.startswith("/drive/v3/files/"):
                    with outer._lock:
                        outer.patch_override_seen += 1
                    self._handle_patch(pu.path, body)
                    return

                if not self._check_auth_and_quota("POST", pu.path):
                    return

                if pu.path == "/upload/drive/v3/files" and (qs.get("uploadType") or [""])[0] == "resumable":
                    meta = json.loads(body.decode("utf-8")) if body else {}
                    sid = uuid.uuid4().hex[:12]
                    with outer._lock:
                        outer.sessions[sid] = {
                            "meta": meta,
                            "buf": bytearray(),
                            "completed_file_id": None,
                            "total": None,
                        }
                    loc = f"{outer.base_url}/upload/session/{sid}?upload_id=FAKE_UPLOAD_SECRET_{sid}"
                    self._send_empty(200, {"Location": loc})
                    return

                if pu.path == "/drive/v3/files":
                    meta = json.loads(body.decode("utf-8")) if body else {}
                    with outer._lock:
                        frec = outer._create_file_record(meta, b"")
                    self._send_json(200, frec)
                    return

                self._send_json(404, {"error": {"code": 404, "message": "not found"}})

            def _handle_patch(self, path: str, body: bytes) -> None:
                if not self._check_auth_and_quota("PATCH", path):
                    return
                fid = urllib.parse.unquote(path[len("/drive/v3/files/"):])
                patch = json.loads(body.decode("utf-8")) if body else {}
                with outer._lock:
                    rec = outer.files.get(fid)
                    if rec is None:
                        self._send_json(404, {"error": {"code": 404, "message": "File not found"}})
                        return
                    if "name" in patch:
                        rec["name"] = patch["name"]
                    if "trashed" in patch:
                        rec["trashed"] = bool(patch["trashed"])
                    if isinstance(patch.get("appProperties"), dict):
                        props = dict(rec.get("appProperties") or {})
                        for k, v in patch["appProperties"].items():
                            if v is None:
                                props.pop(k, None)
                            else:
                                props[str(k)] = str(v)
                        rec["appProperties"] = props
                    rec["modifiedTime"] = time.strftime("%Y-%m-%dT%H:%M:%S.000Z", time.gmtime())
                    snap = json.loads(json.dumps(rec))
                self._send_json(200, snap)

            def do_PATCH(self) -> None:  # noqa: N802
                pu = urllib.parse.urlsplit(self.path)
                body = self._read_body()
                if outer.reject_raw_patch:
                    self._send_json(405, {"error": {"code": 405, "message": "Method Not Allowed (proxy)"}})
                    return
                if pu.path.startswith("/drive/v3/files/"):
                    self._handle_patch(pu.path, body)
                    return
                self._send_json(404, {"error": {"code": 404, "message": "not found"}})

            def do_PUT(self) -> None:  # noqa: N802
                pu = urllib.parse.urlsplit(self.path)
                body = self._read_body()
                if not self._check_auth_and_quota("PUT", pu.path):
                    return
                if not pu.path.startswith("/upload/session/"):
                    self._send_json(404, {"error": {"code": 404, "message": "not found"}})
                    return
                sid = pu.path[len("/upload/session/"):]
                cr = str(self.headers.get("Content-Range") or "").strip()

                with outer._lock:
                    sess = outer.sessions.get(sid)
                    if sess is None:
                        self._send_json(404, {"error": {"code": 404, "message": "Upload session expired"}})
                        return

                    # Status query (`bytes */*` or `bytes */<total>`)
                    mq = _CR_QUERY_RE.match(cr)
                    if mq:
                        cfid = sess.get("completed_file_id")
                        if cfid and cfid in outer.files:
                            snap = json.loads(json.dumps(outer.files[cfid]))
                            self._send_json(200, snap)
                            return
                        cur_len = len(sess["buf"])
                        hdrs = {"Range": f"bytes=0-{cur_len - 1}"} if cur_len > 0 else {}
                        self._send_empty(308, hdrs)
                        return

                    mc = _CR_CHUNK_RE.match(cr)
                    if not mc:
                        self._send_json(400, {"error": {"code": 400, "message": f"Bad Content-Range: {cr}"}})
                        return
                    start, end, tot_s = int(mc.group(1)), int(mc.group(2)), mc.group(3)
                    if (end - start + 1) != len(body):
                        self._send_json(400, {"error": {"code": 400, "message": "Range length mismatch"}})
                        return
                    is_final = tot_s != "*"
                    if not is_final:
                        outer.non_final_chunk_sizes.append(len(body))
                        outer.non_final_chunk_ranges.append((start, end))

                    fault = outer.upload_faults.pop(0) if outer.upload_faults else None

                    if fault and fault.get("kind") == "status":
                        code = int(fault.get("code", 503))
                        if code == 404:
                            outer.sessions.pop(sid, None)
                        if code == 401:
                            # Expire current bearer so client MUST mint a new one.
                            tok = str(self.headers.get("Authorization") or "")[7:].strip()
                            outer.valid_tokens.discard(tok)
                        self._send_json(code, {"error": {"code": code, "message": f"Injected HTTP {code}"}})
                        return

                    if fault and fault.get("kind") == "redirect_308_with_location":
                        cur_len = len(sess["buf"])
                        if start <= cur_len:
                            overlap = cur_len - start
                            sess["buf"].extend(body[overlap:])
                        new_len = len(sess["buf"])
                        self._send_empty(308, {
                            "Range": f"bytes=0-{new_len - 1}",
                            "Location": "http://evil.example.invalid/steal-auth",
                        })
                        return

                    if fault and fault.get("kind") == "missing_range_308":
                        self._send_empty(308, {})
                        return

                    if fault and fault.get("kind") == "partial":
                        take = max(0, min(len(body), int(fault.get("accept_bytes", 131072))))
                        cur_len = len(sess["buf"])
                        if start <= cur_len and take > 0:
                            overlap = cur_len - start
                            if take > overlap:
                                sess["buf"].extend(body[overlap:take])
                        new_len = len(sess["buf"])
                        hdrs = {"Range": f"bytes=0-{new_len - 1}"} if new_len > 0 else {}
                        self._send_empty(308, hdrs)
                        return

                    if fault and fault.get("kind") == "drop_without_save":
                        self.connection.close()
                        return

                    # Persist bytes (idempotent on overlapping re-send).
                    cur_len = len(sess["buf"])
                    if start > cur_len:
                        self._send_empty(308, {"Range": f"bytes=0-{cur_len - 1}"} if cur_len > 0 else {})
                        return
                    overlap = cur_len - start
                    if len(body) > overlap:
                        sess["buf"].extend(body[overlap:])
                    new_len = len(sess["buf"])

                    if fault and fault.get("kind") == "drop_after_save":
                        if is_final and new_len == int(tot_s):
                            frec = outer._create_file_record(sess["meta"], bytes(sess["buf"]))
                            sess["completed_file_id"] = frec["id"]
                        self._send_json(503, {"error": {"code": 503, "message": "Transient 503 after save"}})
                        return

                    if is_final:
                        total = int(tot_s)
                        if new_len != total:
                            self._send_json(400, {"error": {"code": 400, "message": "Final total mismatch"}})
                            return
                        corrupt = bool(fault and fault.get("kind") == "corrupt_md5")
                        frec = outer._create_file_record(sess["meta"], bytes(sess["buf"]), corrupt_md5=corrupt)
                        sess["completed_file_id"] = frec["id"]
                        snap = json.loads(json.dumps(frec))
                        self._send_json(200, snap)
                        return

                    self._send_empty(308, {"Range": f"bytes=0-{new_len - 1}"})

            def do_GET(self) -> None:  # noqa: N802
                pu = urllib.parse.urlsplit(self.path)
                qs = urllib.parse.parse_qs(pu.query)
                if not self._check_auth_and_quota("GET", pu.path):
                    return

                if pu.path == "/drive/v3/about":
                    with outer._lock:
                        sq: dict[str, Any] = {"usage": str(outer.quota_usage)}
                        if outer.quota_limit is not None:
                            sq["limit"] = str(outer.quota_limit)
                    self._send_json(200, {"storageQuota": sq})
                    return

                if pu.path == "/drive/v3/files":
                    q = (qs.get("q") or [""])[0]
                    with outer._lock:
                        matched = outer._query_files(q)
                    self._send_json(200, {"files": matched})
                    return

                if pu.path.startswith("/drive/v3/files/"):
                    fid = urllib.parse.unquote(pu.path[len("/drive/v3/files/"):])
                    alt = (qs.get("alt") or [""])[0]
                    with outer._lock:
                        rec = outer.files.get(fid)
                        blob = outer.blobs.get(fid, b"")
                        fault = outer.download_faults.pop(0) if (alt == "media" and outer.download_faults) else None
                        if alt == "media":
                            outer.download_requests += 1
                    if rec is None:
                        self._send_json(404, {"error": {"code": 404, "message": "File not found"}})
                        return
                    if alt == "media":
                        if fault and fault.get("kind") == "redirect_302":
                            self._send_empty(302, {"Location": "http://evil.example.invalid/leak"})
                            return
                        if fault and fault.get("kind") == "abusive":
                            self._send_json(403, {
                                "error": {
                                    "code": 403,
                                    "message": "Abusive file",
                                    "errors": [{"reason": "cannotDownloadAbusiveFile"}],
                                }
                            })
                            return
                        if fault and fault.get("kind") == "status":
                            code = int(fault.get("code", 503))
                            self._send_json(code, {"error": {"code": code, "message": "Transient"}})
                            return

                        rh = str(self.headers.get("Range") or "").strip()
                        start = 0
                        end = len(blob) - 1
                        status_code = 200
                        extra: dict[str, str] = {}
                        if rh:
                            mr = _DL_RANGE_RE.match(rh)
                            if not mr:
                                self._send_empty(416)
                                return
                            start = int(mr.group(1))
                            end = int(mr.group(2)) if mr.group(2) else len(blob) - 1
                            if start >= len(blob) or end < start:
                                self._send_empty(416)
                                return
                            end = min(end, len(blob) - 1)
                            status_code = 206
                            extra["Content-Range"] = f"bytes {start}-{end}/{len(blob)}"

                        seg = blob[start:end + 1]
                        if fault and fault.get("kind") == "truncate_bytes":
                            cut = max(1, min(len(seg) - 1, int(fault.get("bytes", len(seg) // 2))))
                            # Send honest smaller body + close so client detects short read vs expect_size!
                            self.send_response(status_code)
                            self.send_header("Content-Type", "application/octet-stream")
                            self.send_header("Content-Length", str(cut))
                            for k, v in extra.items():
                                self.send_header(k, v)
                            self.end_headers()
                            self.wfile.write(seg[:cut])
                            return

                        self.send_response(status_code)
                        self.send_header("Content-Type", "application/octet-stream")
                        self.send_header("Content-Length", str(len(seg)))
                        for k, v in extra.items():
                            self.send_header(k, v)
                        self.end_headers()
                        self.wfile.write(seg)
                        return

                    self._send_json(200, json.loads(json.dumps(rec)))
                    return

                self._send_json(404, {"error": {"code": 404, "message": "not found"}})

            def do_DELETE(self) -> None:  # noqa: N802
                pu = urllib.parse.urlsplit(self.path)
                if not self._check_auth_and_quota("DELETE", pu.path):
                    return
                if pu.path.startswith("/upload/session/"):
                    sid = pu.path[len("/upload/session/"):]
                    with outer._lock:
                        outer.sessions.pop(sid, None)
                        outer.cancelled_sessions.append(sid)
                    self._send_empty(204)
                    return
                if pu.path.startswith("/drive/v3/files/"):
                    fid = urllib.parse.unquote(pu.path[len("/drive/v3/files/"):])
                    with outer._lock:
                        existed = fid in outer.files
                        outer.files.pop(fid, None)
                        outer.blobs.pop(fid, None)
                    self._send_empty(204 if existed else 404)
                    return
                self._send_empty(404)

        self._srv = _ThreadedHTTPServer(("127.0.0.1", 0), _Handler)
        self.port = int(self._srv.server_address[1])
        self.base_url = f"http://127.0.0.1:{self.port}"
        self.api_base = f"{self.base_url}/drive/v3"
        self.upload_base = f"{self.base_url}/upload/drive/v3"
        self.token_uri = f"{self.base_url}/token"
        self._thread = threading.Thread(target=self._srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)

    def _create_file_record(
        self, meta: dict[str, Any], blob: bytes, *, corrupt_md5: bool = False
    ) -> dict[str, Any]:
        self._seq += 1
        fid = f"drvfile_{self._seq:04d}_{uuid.uuid4().hex[:6]}"
        iso = time.strftime(f"%Y-%m-%dT%H:%M:{self._seq % 60:02d}.000Z", time.gmtime())
        md5_hex = hashlib.md5(blob).hexdigest()
        if corrupt_md5:
            md5_hex = ("0" if md5_hex[0] != "0" else "1") + md5_hex[1:]
        is_folder = meta.get("mimeType") == "application/vnd.google-apps.folder"
        rec: dict[str, Any] = {
            "id": fid,
            "name": str(meta.get("name") or fid),
            "mimeType": str(meta.get("mimeType") or "application/octet-stream"),
            "trashed": bool(meta.get("trashed", False)),
            "createdTime": iso,
            "modifiedTime": iso,
            "parents": list(meta.get("parents") or []),
            "appProperties": {str(k): str(v) for k, v in (meta.get("appProperties") or {}).items()},
        }
        if not is_folder:
            rec["size"] = str(len(blob))
            rec["md5Checksum"] = md5_hex
        self.files[fid] = rec
        self.blobs[fid] = blob
        return rec

    def _query_files(self, q: str) -> list[dict[str, Any]]:
        need_not_trashed = "trashed = false" in q
        m_name = _NAME_Q_RE.search(q)
        m_mime = _MIME_Q_RE.search(q)
        props_req = _APP_PROP_Q_RE.findall(q)
        out: list[dict[str, Any]] = []
        for rec in self.files.values():
            if need_not_trashed and rec.get("trashed") is True:
                continue
            if m_name and rec.get("name") != m_name.group(1):
                continue
            if m_mime and rec.get("mimeType") != m_mime.group(1):
                continue
            rp = rec.get("appProperties") or {}
            if any(rp.get(k) != v for k, v in props_req):
                continue
            out.append(json.loads(json.dumps(rec)))
        out.sort(key=lambda r: (str(r.get("createdTime") or ""), str(r.get("id") or "")))
        return out

    def mint_token(self) -> Any:
        from ztc_workfusion.colab_drive import NarrowedToken

        with self._lock:
            self.token_counter += 1
            tok = f"FAKE-DRIVE-TOK-{self.token_counter}-{uuid.uuid4().hex[:8]}"
            self.valid_tokens.add(tok)
            sc = self.token_scope_response
        return NarrowedToken(access_token=tok, scope=sc, expires_at=time.monotonic() + 3599.0)

    def start(self) -> "FakeDriveServer":
        self._thread.start()
        return self

    def close(self) -> None:
        self._srv.shutdown()
        self._srv.server_close()
        self._thread.join(timeout=3.0)

    def __enter__(self) -> "FakeDriveServer":
        return self.start()

    def __exit__(self, *args: Any) -> None:
        self.close()


class FakeWsRejectingProxy:
    """Loopback HTTP proxy reproducing agy.exe's `HTTP 403 Forbidden: WebSocket upgrades are not allowed.`"""

    def __init__(self) -> None:
        self.ws_rejected_count = 0
        self.http_seen_count = 0
        self._lock = threading.Lock()
        outer = self

        class _ProxyHandler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                pass

            def _handle_any(self) -> None:
                upg = str(self.headers.get("Upgrade") or "").lower()
                if upg == "websocket":
                    with outer._lock:
                        outer.ws_rejected_count += 1
                    body = b"WebSocket upgrades are not allowed."
                    self.send_response(403, "Forbidden")
                    self.send_header("Content-Type", "text/plain")
                    self.send_header("Content-Length", str(len(body)))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(body)
                    self.close_connection = True
                    return
                with outer._lock:
                    outer.http_seen_count += 1
                body = b"OK"
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:  # noqa: N802
                self._handle_any()

            def do_CONNECT(self) -> None:  # noqa: N802
                with outer._lock:
                    outer.ws_rejected_count += 1
                body = b"WebSocket upgrades are not allowed."
                self.send_response(403, "Forbidden")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self._srv = _ThreadedHTTPServer(("127.0.0.1", 0), _ProxyHandler)
        self.port = int(self._srv.server_address[1])
        self.url = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(target=self._srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)

    def start(self) -> "FakeWsRejectingProxy":
        self._thread.start()
        return self

    def close(self) -> None:
        self._srv.shutdown()
        self._srv.server_close()
        self._thread.join(timeout=3.0)

    def __enter__(self) -> "FakeWsRejectingProxy":
        return self.start()

    def __exit__(self, *args: Any) -> None:
        self.close()
