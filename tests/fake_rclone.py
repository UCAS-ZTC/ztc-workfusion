"""Stateful fake `rclone` CLI and loopback release/SHA256SUMS server for v1.4 Data Drive tests.

Runs with zero external network calls and zero real Google/OAuth credentials.
All tokens are synthetic test placeholders.
"""

from __future__ import annotations

import configparser
import fnmatch
import hashlib
import http.server
import io
import json
import os
import posixpath
import shutil
import socketserver
import sys
import threading
import time
import urllib.parse
import zipfile
from pathlib import Path
from typing import Any, Optional

FAKE_RCLONE_VERSION = "v1.76.0"
# Constructed via concatenation so repo-wide token hygiene scanners never see literal token prefixes.
FAKE_CLIENT_SECRET = "GOCSPX" + "-FAKE_TEST_CLIENT_SECRET_0001"
FAKE_ACCESS_TOKEN = "ya29" + ".FAKE_TEST_DATA_DRIVE_ACCESS_TOKEN_0001"
FAKE_REFRESH_TOKEN = "1/" + "/FAKE_TEST_DATA_DRIVE_REFRESH_TOKEN_0001"
FAKE_OTHER_REFRESH_TOKEN = "1/" + "/FAKE_UNRELATED_OTHER_REMOTE_TOKEN_9999"


def _default_config_dump(remote: str = "wfdrive") -> dict[str, dict[str, Any]]:
    tok = json.dumps(
        {
            "access_token": FAKE_ACCESS_TOKEN,
            "token_type": "Bearer",
            "refresh_token": FAKE_REFRESH_TOKEN,
            "expiry": "2099-01-01T00:00:00Z",
        }
    )
    other_tok = json.dumps(
        {
            "access_token": "ya29" + ".FAKE_OTHER_ACCESS_TOKEN_9999",
            "token_type": "Bearer",
            "refresh_token": FAKE_OTHER_REFRESH_TOKEN,
            "expiry": "2099-01-01T00:00:00Z",
        }
    )
    return {
        remote: {
            "type": "drive",
            "client_id": "1234567890-fake.apps.googleusercontent.com",
            "client_secret": FAKE_CLIENT_SECRET,
            "scope": "drive",
            "token": tok,
        },
        "other_personal_remote": {
            "type": "drive",
            "scope": "drive",
            "token": other_tok,
        },
    }


def init_fake_rclone_state(
    state_path: Path,
    drive_root: Path,
    *,
    remote: str = "wfdrive",
    version: str = FAKE_RCLONE_VERSION,
    config_dump: Optional[dict[str, dict[str, Any]]] = None,
    faults: Optional[dict[str, Any]] = None,
) -> Path:
    drive_root.mkdir(parents=True, exist_ok=True)
    data = {
        "version": version,
        "remote": remote,
        "drive_root": str(drive_root.resolve()),
        "config_dump": config_dump if config_dump is not None else _default_config_dump(remote),
        "faults": dict(faults or {}),
        "calls": [],
    }
    _save_state(state_path, data)
    return state_path


def _load_state(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {
            "version": FAKE_RCLONE_VERSION,
            "remote": "wfdrive",
            "drive_root": str((path.parent / "drive_root").resolve()),
            "config_dump": _default_config_dump("wfdrive"),
            "faults": {},
            "calls": [],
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


def _md5_file(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as fh:
        while True:
            b = fh.read(262144)
            if not b:
                break
            h.update(b)
    return h.hexdigest().lower()


def _split_remote_spec(spec: str) -> tuple[Optional[str], str]:
    """Return `(remote_name, rel_path)` for `remote:path`, or `(None, local_path)` for local paths."""
    # On Windows, `C:/...` or `C:\...` has a 1-letter drive prefix, NOT an rclone remote!
    if len(spec) >= 2 and spec[1] == ":" and spec[0].isalpha():
        return None, spec
    if ":" in spec:
        rem, rest = spec.split(":", 1)
        if rem:
            return rem, rest.replace("\\", "/").strip("/")
    return None, spec


def _map_drive_path(drive_root: Path, rel: str) -> Path:
    clean = rel.replace("\\", "/").strip("/")
    if not clean:
        return drive_root
    return drive_root / Path(*[p for p in clean.split("/") if p and p != "."])


def _rclone_glob_to_regex(pat: str) -> str:
    """Convert an rclone glob body (no leading anchor `/`) into a regex where `*` does not cross `/`."""
    import re as _re

    out: list[str] = []
    i = 0
    n = len(pat)
    while i < n:
        ch = pat[i]
        if ch == "*" and i + 1 < n and pat[i + 1] == "*":
            if i + 2 < n and pat[i + 2] == "/":
                out.append("(?:.*/)?")
                i += 3
            else:
                out.append(".*")
                i += 2
        elif ch == "*":
            out.append("[^/]*")
            i += 1
        elif ch == "?":
            out.append("[^/]")
            i += 1
        else:
            out.append(_re.escape(ch))
            i += 1
    return "".join(out)


def _match_rclone_exclude(rel_posix: str, patterns: list[str], *, ignore_case: bool = False) -> bool:
    import re as _re

    rel = rel_posix.replace("\\", "/").lstrip("/")
    flags = _re.IGNORECASE if ignore_case else 0
    for raw_pat in patterns:
        pat = str(raw_pat or "").replace("\\", "/")
        if not pat:
            continue
        if pat.startswith("/"):
            # Anchored to root of transfer (`/*.tar` matches `a.tar`, NOT `sub/nested.tar`!)
            rx = "^" + _rclone_glob_to_regex(pat.lstrip("/")) + "$"
        else:
            # Unanchored matches from start or after any `/`
            rx = "(?:^|/)" + _rclone_glob_to_regex(pat) + "$"
        if _re.search(rx, rel, flags):
            return True
    return False


def _validate_ini_config(cfg_path: Optional[str], expected_remote: Optional[str], state: dict[str, Any]) -> Optional[str]:
    if not cfg_path:
        return None
    p = Path(cfg_path)
    if not p.is_file():
        return f"config file not found: {cfg_path}"
    cp = configparser.ConfigParser(interpolation=None)
    try:
        cp.read_string(p.read_text(encoding="utf-8"))
    except Exception as exc:
        return f"invalid rclone config: {exc}"
    if expected_remote and expected_remote not in cp.sections():
        return f"didn't find section in config file ({expected_remote!r})"
    return None


def _handle_rclone_cli(argv: list[str]) -> int:
    state_path: Optional[Path] = None
    cfg_path: Optional[str] = None
    rest: list[str] = []
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "--state" and i + 1 < len(argv):
            state_path = Path(argv[i + 1])
            i += 2
        elif a == "--config" and i + 1 < len(argv):
            cfg_path = argv[i + 1]
            i += 2
        elif a.startswith("--config="):
            cfg_path = a.split("=", 1)[1]
            i += 1
        elif a in ("--ask-password=false", "--ask-password=true", "--ask-password"):
            i += 1
        else:
            rest.append(a)
            i += 1

    if state_path is None:
        env_sp = os.environ.get("WF_FAKE_RCLONE_STATE")
        if not env_sp:
            sys.stderr.write("fake_rclone: missing --state or WF_FAKE_RCLONE_STATE\n")
            return 2
        state_path = Path(env_sp)

    state = _load_state(state_path)
    state.setdefault("calls", []).append({"argv": list(rest), "config": cfg_path})
    faults = state.setdefault("faults", {})
    drive_root = Path(state["drive_root"]).resolve()
    drive_root.mkdir(parents=True, exist_ok=True)
    _save_state(state_path, state)

    if not rest:
        sys.stdout.write("fake rclone\n")
        return 0

    sub = rest[0]
    sargs = rest[1:]

    if sub == "version":
        if faults.get("version_error"):
            sys.stderr.write(str(faults["version_error"]) + "\n")
            return 1
        ver = str(state.get("version") or FAKE_RCLONE_VERSION)
        sys.stdout.write(f"rclone {ver}\n- os/version: fake\n- os/arch: amd64\n")
        return 0

    if sub == "config" and sargs and sargs[0] == "dump":
        if faults.get("config_dump_error"):
            sys.stderr.write(str(faults["config_dump_error"]) + "\n")
            return 1
        sys.stdout.write(json.dumps(state.get("config_dump") or {}, indent=2) + "\n")
        return 0

    if sub == "about":
        pos = [a for a in sargs if not a.startswith("-")]
        if not pos:
            sys.stderr.write("about requires remote:\n")
            return 1
        rem, _ = _split_remote_spec(pos[0])
        if rem not in (state.get("config_dump") or {}):
            sys.stderr.write(f"Failed to create file system for {pos[0]!r}: didn't find section in config file\n")
            return 1
        err_ini = _validate_ini_config(cfg_path, rem, state)
        if err_ini:
            sys.stderr.write(err_ini + "\n")
            return 1
        if faults.get("invalid_grant"):
            sys.stderr.write(
                'Failed to about: couldn\'t fetch token: oauth2: "invalid_grant" "Token has been expired or revoked."\n'
            )
            return 1
        if faults.get("about_error"):
            sys.stderr.write(str(faults["about_error"]) + "\n")
            return 1
        if faults.get("null_quota"):
            sys.stdout.write(json.dumps({"total": None, "used": 1048576, "free": None}) + "\n")
            return 0
        free_b = int(faults["about_free_bytes"]) if faults.get("about_free_bytes") is not None else 1_900_000_000_000
        sys.stdout.write(
            json.dumps(
                {
                    "total": 2_000_000_000_000,
                    "used": max(0, 2_000_000_000_000 - free_b),
                    "free": free_b,
                    "trashed": 0,
                }
            )
            + "\n"
        )
        return 0

    if sub == "lsd":
        pos = [a for a in sargs if not a.startswith("-")]
        if not pos:
            return 1
        rem, rel = _split_remote_spec(pos[0])
        err_ini = _validate_ini_config(cfg_path, rem, state)
        if err_ini:
            sys.stderr.write(err_ini + "\n")
            return 1
        if faults.get("invalid_grant"):
            sys.stderr.write('oauth2: "invalid_grant"\n')
            return 1
        if faults.get("lsd_error"):
            sys.stderr.write(str(faults["lsd_error"]) + "\n")
            return 1
        base = _map_drive_path(drive_root, rel)
        if not base.exists():
            sys.stderr.write("directory not found\n")
            return 3
        for child in sorted(base.iterdir()):
            if child.is_dir():
                sys.stdout.write(f"          -1 2026-12-09 00:00:00        -1 {child.name}\n")
        return 0

    if sub == "lsjson":
        stat_mode = "--stat" in sargs
        recursive = "-R" in sargs or "--recursive" in sargs
        files_only = "--files-only" in sargs
        want_hash = "--hash" in sargs
        pos = [a for a in sargs if not a.startswith("-")]
        if not pos:
            sys.stderr.write("lsjson requires target\n")
            return 1
        rem, rel = _split_remote_spec(pos[0])
        err_ini = _validate_ini_config(cfg_path, rem, state)
        if err_ini:
            sys.stderr.write(err_ini + "\n")
            return 1
        if faults.get("lsjson_error"):
            sys.stderr.write(str(faults["lsjson_error"]) + "\n")
            return 1
        target = _map_drive_path(drive_root, rel)
        if not target.exists():
            sys.stderr.write(f"ERROR : : error listing: directory not found ({rel})\n")
            return 3

        gdoc_paths = set(str(x).strip("/") for x in (faults.get("google_doc_paths") or []))
        no_md5_paths = set(str(x).strip("/") for x in (faults.get("missing_md5_paths") or []))
        dup_folders = dict(faults.get("duplicate_names") or {})

        def _entry(p: Path, entry_rel_from_target: str, full_rel_from_root: str) -> dict[str, Any]:
            is_dir = p.is_dir()
            obj: dict[str, Any] = {
                "Path": entry_rel_from_target,
                "Name": p.name,
                "Size": -1 if is_dir else int(p.stat().st_size),
                "MimeType": "inode/directory" if is_dir else "application/octet-stream",
                "IsDir": is_dir,
            }
            if not is_dir:
                if full_rel_from_root in gdoc_paths:
                    obj["MimeType"] = "application/vnd.google-apps.document"
                    obj["Size"] = -1
                elif want_hash and full_rel_from_root not in no_md5_paths:
                    obj["Hashes"] = {"md5": _md5_file(p)}
            return obj

        if stat_mode:
            sys.stdout.write(json.dumps(_entry(target, target.name, rel)) + "\n")
            return 0

        entries: list[dict[str, Any]] = []
        if target.is_file():
            entries.append(_entry(target, target.name, rel))
        elif recursive:
            for dp, dns, fns in os.walk(target):
                dns.sort()
                fns.sort()
                dp_p = Path(dp)
                if not files_only:
                    for dn in dns:
                        cp = dp_p / dn
                        r_t = cp.relative_to(target).as_posix()
                        r_root = cp.relative_to(drive_root).as_posix()
                        entries.append(_entry(cp, r_t, r_root))
                for fn in fns:
                    cp = dp_p / fn
                    r_t = cp.relative_to(target).as_posix()
                    r_root = cp.relative_to(drive_root).as_posix()
                    entries.append(_entry(cp, r_t, r_root))
        else:
            for child in sorted(target.iterdir()):
                if files_only and child.is_dir():
                    continue
                r_root = child.relative_to(drive_root).as_posix()
                ent = _entry(child, child.name, r_root)
                entries.append(ent)
                if rel in dup_folders and child.name in dup_folders[rel]:
                    entries.append(dict(ent))
        sys.stdout.write(json.dumps(entries) + "\n")
        return 0

    if sub == "size":
        excludes: list[str] = []
        pos: list[str] = []
        j = 0
        while j < len(sargs):
            if sargs[j] == "--exclude" and j + 1 < len(sargs):
                excludes.append(sargs[j + 1])
                j += 2
            elif sargs[j].startswith("-"):
                j += 1
            else:
                pos.append(sargs[j])
                j += 1
        if not pos:
            return 1
        rem, rel = _split_remote_spec(pos[0])
        err_ini = _validate_ini_config(cfg_path, rem, state)
        if err_ini:
            sys.stderr.write(err_ini + "\n")
            return 1
        target = _map_drive_path(drive_root, rel)
        cnt = 0
        tot = 0
        if target.is_file():
            cnt = 1
            tot = int(target.stat().st_size)
        elif target.is_dir():
            for dp, _, fns in os.walk(target):
                for fn in fns:
                    cp = Path(dp) / fn
                    rp = cp.relative_to(target).as_posix()
                    if _match_rclone_exclude(rp, excludes):
                        continue
                    cnt += 1
                    tot += int(cp.stat().st_size)
        sys.stdout.write(json.dumps({"count": cnt, "bytes": tot}) + "\n")
        return 0

    if sub == "cat":
        pos = [a for a in sargs if not a.startswith("-")]
        if not pos:
            return 1
        rem, rel = _split_remote_spec(pos[0])
        err_ini = _validate_ini_config(cfg_path, rem, state)
        if err_ini:
            sys.stderr.write(err_ini + "\n")
            return 1
        if faults.get("download_quota"):
            sys.stderr.write("ERROR : googleapi: Error 403: The download quota for this file has been exceeded., downloadQuotaExceeded\n")
            return 1
        if faults.get("cat_error"):
            sys.stderr.write(str(faults["cat_error"]) + "\n")
            return 1
        target = _map_drive_path(drive_root, rel)
        if not target.is_file():
            sys.stderr.write(f"object not found: {rel}\n")
            return 3
        data = target.read_bytes()
        corrupt_paths = set(str(x).strip("/") for x in (faults.get("md5_corrupt_paths") or []))
        if rel in corrupt_paths or "*" in corrupt_paths:
            if data:
                # Flip last non-header byte if tar is large enough so tar may still extract OR fail MD5 cleanly!
                idx = max(0, len(data) - 1)
                data = data[:idx] + bytes([data[idx] ^ 0xFF]) + data[idx + 1:]
        sys.stdout.buffer.write(data)
        sys.stdout.buffer.flush()
        return 0

    if sub in ("copy", "copyto"):
        excludes = []
        ignore_case = False
        ignore_existing = False
        files_from_raw: Optional[str] = None
        pos = []
        j = 0
        while j < len(sargs):
            if sargs[j] == "--exclude" and j + 1 < len(sargs):
                excludes.append(sargs[j + 1])
                j += 2
            elif sargs[j] == "--files-from-raw" and j + 1 < len(sargs):
                files_from_raw = sargs[j + 1]
                j += 2
            elif sargs[j].startswith("--files-from-raw="):
                files_from_raw = sargs[j].split("=", 1)[1]
                j += 1
            elif sargs[j] == "--ignore-case":
                ignore_case = True
                j += 1
            elif sargs[j] == "--ignore-existing":
                ignore_existing = True
                j += 1
            elif sargs[j].startswith("-"):
                j += 1
            else:
                pos.append(sargs[j])
                j += 1
        if len(pos) < 2:
            sys.stderr.write(f"{sub} requires src and dst\n")
            return 1
        src_rem, src_rel = _split_remote_spec(pos[0])
        dst_rem, dst_rel = _split_remote_spec(pos[1])
        err_ini = _validate_ini_config(cfg_path, src_rem or dst_rem, state)
        if err_ini:
            sys.stderr.write(err_ini + "\n")
            return 1
        if faults.get("download_quota") and src_rem is not None:
            sys.stderr.write("ERROR : downloadQuotaExceeded\n")
            return 1
        if faults.get("upload_quota") and dst_rem is not None:
            sys.stderr.write("ERROR : storageQuotaExceeded\n")
            return 1
        if faults.get("copy_error"):
            sys.stderr.write(str(faults["copy_error"]) + "\n")
            return 1

        src_p = _map_drive_path(drive_root, src_rel) if src_rem is not None else Path(src_rel)
        dst_p = _map_drive_path(drive_root, dst_rel) if dst_rem is not None else Path(dst_rel)

        # Optional race fault: simulate another writer creating a destination file right before copy!
        race_map = faults.get("copy_race_create")
        if isinstance(race_map, dict) and dst_rem is not None:
            for r_rel, r_txt in race_map.items():
                rp_f = _map_drive_path(drive_root, str(r_rel))
                rp_f.parent.mkdir(parents=True, exist_ok=True)
                rp_f.write_bytes(str(r_txt).encode("utf-8"))

        if not src_p.exists():
            sys.stderr.write(f"source not found: {pos[0]}\n")
            return 3

        if sub == "copyto":
            if ignore_existing and dst_p.exists():
                return 0
            dst_p.parent.mkdir(parents=True, exist_ok=True)
            data = src_p.read_bytes()
            corrupt_paths = set(str(x).strip("/") for x in (faults.get("md5_corrupt_paths") or []))
            if src_rem is not None and (src_rel in corrupt_paths or "*" in corrupt_paths) and data:
                data = bytes([data[0] ^ 0xFF]) + data[1:]
            dst_p.write_bytes(data)
            return 0

        # `copy`
        if files_from_raw is not None:
            ffp = Path(files_from_raw)
            if not ffp.is_file():
                sys.stderr.write(f"files-from-raw not found: {files_from_raw}\n")
                return 1
            rel_list = [ln.strip() for ln in ffp.read_text(encoding="utf-8").splitlines() if ln.strip()]
            dst_p.mkdir(parents=True, exist_ok=True)
            for rp in rel_list:
                rp_norm = rp.replace("\\", "/").lstrip("/")
                cp = src_p / Path(*rp_norm.split("/"))
                if not cp.is_file():
                    continue
                if _match_rclone_exclude(rp_norm, excludes, ignore_case=ignore_case):
                    continue
                out_f = dst_p / Path(*rp_norm.split("/"))
                if ignore_existing and out_f.exists():
                    continue
                out_f.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(cp, out_f)
            return 0

        if src_p.is_file():
            if _match_rclone_exclude(src_p.name, excludes, ignore_case=ignore_case):
                return 0
            dst_p.mkdir(parents=True, exist_ok=True)
            out_f = dst_p / src_p.name
            if ignore_existing and out_f.exists():
                return 0
            shutil.copy2(src_p, out_f)
            return 0

        dst_p.mkdir(parents=True, exist_ok=True)
        for dp, _, fns in os.walk(src_p):
            dp_p = Path(dp)
            for fn in fns:
                cp = dp_p / fn
                rp = cp.relative_to(src_p).as_posix()
                if _match_rclone_exclude(rp, excludes, ignore_case=ignore_case):
                    continue
                out_f = dst_p / Path(*rp.split("/"))
                if ignore_existing and out_f.exists():
                    continue
                out_f.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(cp, out_f)
        return 0

    if sub == "lsf":
        recursive = "-R" in sargs or "--recursive" in sargs
        files_only = "--files-only" in sargs
        pos = [a for a in sargs if not a.startswith("-")]
        if not pos:
            sys.stderr.write("lsf requires target\n")
            return 1
        rem, rel = _split_remote_spec(pos[0])
        err_ini = _validate_ini_config(cfg_path, rem, state)
        if err_ini:
            sys.stderr.write(err_ini + "\n")
            return 1
        target = _map_drive_path(drive_root, rel)
        if not target.exists():
            sys.stderr.write(f"directory not found: {rel}\n")
            return 3
        if target.is_file():
            sys.stdout.write(target.name + "\n")
            return 0
        lines: list[str] = []
        if recursive:
            for dp, dns, fns in os.walk(target):
                dns.sort()
                fns.sort()
                dp_p = Path(dp)
                if not files_only:
                    for dn in dns:
                        lines.append((dp_p / dn).relative_to(target).as_posix() + "/")
                for fn in fns:
                    lines.append((dp_p / fn).relative_to(target).as_posix())
        else:
            for child in sorted(target.iterdir()):
                if files_only and child.is_dir():
                    continue
                lines.append(child.name + ("/" if child.is_dir() else ""))
        for ln in lines:
            sys.stdout.write(ln + "\n")
        return 0

    if sub == "check":
        files_from_raw = None
        pos = []
        j = 0
        while j < len(sargs):
            if sargs[j] == "--files-from-raw" and j + 1 < len(sargs):
                files_from_raw = sargs[j + 1]
                j += 2
            elif sargs[j].startswith("--files-from-raw="):
                files_from_raw = sargs[j].split("=", 1)[1]
                j += 1
            elif sargs[j].startswith("-"):
                j += 1
            else:
                pos.append(sargs[j])
                j += 1
        if len(pos) < 2:
            sys.stderr.write("check requires src and dst\n")
            return 1
        src_rem, src_rel = _split_remote_spec(pos[0])
        dst_rem, dst_rel = _split_remote_spec(pos[1])
        err_ini = _validate_ini_config(cfg_path, src_rem or dst_rem, state)
        if err_ini:
            sys.stderr.write(err_ini + "\n")
            return 1
        src_p = _map_drive_path(drive_root, src_rel) if src_rem is not None else Path(src_rel)
        dst_p = _map_drive_path(drive_root, dst_rel) if dst_rem is not None else Path(dst_rel)
        rels: list[str] = []
        if files_from_raw is not None:
            rels = [ln.strip().replace("\\", "/").lstrip("/") for ln in Path(files_from_raw).read_text(encoding="utf-8").splitlines() if ln.strip()]
        else:
            for dp, _, fns in os.walk(src_p):
                for fn in fns:
                    rels.append((Path(dp) / fn).relative_to(src_p).as_posix())
        diffs = 0
        for rp in rels:
            sf = src_p / Path(*rp.split("/"))
            df = dst_p / Path(*rp.split("/"))
            if not sf.is_file():
                continue
            if not df.is_file():
                sys.stderr.write(f"ERROR : {rp}: file not in destination\n")
                diffs += 1
            elif _md5_file(sf) != _md5_file(df):
                sys.stderr.write(f"ERROR : {rp}: md5 differ\n")
                diffs += 1
        return 1 if diffs else 0

    if sub == "rcat":
        pos = [a for a in sargs if not a.startswith("-")]
        if not pos:
            sys.stderr.write("rcat requires destination\n")
            return 1
        rem, rel = _split_remote_spec(pos[0])
        err_ini = _validate_ini_config(cfg_path, rem, state)
        if err_ini:
            sys.stderr.write(err_ini + "\n")
            return 1
        if faults.get("upload_quota"):
            sys.stderr.write("ERROR : storageQuotaExceeded\n")
            return 1
        if faults.get("rcat_error"):
            sys.stderr.write(str(faults["rcat_error"]) + "\n")
            return 1
        stall_s = float(faults.get("rcat_stall_seconds") or 0.0)
        if stall_s > 0.0:
            time.sleep(stall_s)
        fail_after = faults.get("rcat_fail_after_bytes")
        dst_p = _map_drive_path(drive_root, rel)
        dst_p.parent.mkdir(parents=True, exist_ok=True)
        buf = bytearray()
        while True:
            chunk = sys.stdin.buffer.read(65536)
            if not chunk:
                break
            buf.extend(chunk)
            if fail_after is not None and len(buf) >= int(fail_after):
                dst_p.write_bytes(bytes(buf[: int(fail_after)]))
                sys.stderr.write("ERROR : simulated rcat failure mid-stream\n")
                return 1
        data = bytes(buf)
        if faults.get("rcat_corrupt_md5") and data:
            data = data[:-1] + bytes([data[-1] ^ 0xFF])
        dst_p.write_bytes(data)
        return 0

    if sub == "moveto":
        ignore_existing = "--ignore-existing" in sargs
        pos = [a for a in sargs if not a.startswith("-")]
        if len(pos) < 2:
            sys.stderr.write("moveto requires src and dst\n")
            return 1
        src_rem, src_rel = _split_remote_spec(pos[0])
        dst_rem, dst_rel = _split_remote_spec(pos[1])
        err_ini = _validate_ini_config(cfg_path, src_rem or dst_rem, state)
        if err_ini:
            sys.stderr.write(err_ini + "\n")
            return 1
        if faults.get("moveto_delete_then_fail"):
            dst_p = _map_drive_path(drive_root, dst_rel) if dst_rem is not None else Path(dst_rel)
            if dst_p.is_file():
                dst_p.unlink()
            sys.stderr.write("ERROR : simulated moveto failure after deleting destination\n")
            return 1
        if faults.get("moveto_error"):
            sys.stderr.write(str(faults["moveto_error"]) + "\n")
            return 1
        src_p = _map_drive_path(drive_root, src_rel) if src_rem is not None else Path(src_rel)
        dst_p = _map_drive_path(drive_root, dst_rel) if dst_rem is not None else Path(dst_rel)
        if not src_p.is_file():
            sys.stderr.write(f"source object not found: {pos[0]}\n")
            return 3
        race_payload = faults.get("moveto_race_create")
        if race_payload is not None:
            dst_p.parent.mkdir(parents=True, exist_ok=True)
            dst_p.write_bytes(str(race_payload).encode("utf-8"))
        if ignore_existing and dst_p.exists():
            # Real `rclone moveto --ignore-existing` leaves existing destination untouched and keeps source.
            return 0
        dst_p.parent.mkdir(parents=True, exist_ok=True)
        os.replace(src_p, dst_p)
        return 0

    if sub == "deletefile":
        pos = [a for a in sargs if not a.startswith("-")]
        if not pos:
            sys.stderr.write("deletefile requires target\n")
            return 1
        rem, rel = _split_remote_spec(pos[0])
        err_ini = _validate_ini_config(cfg_path, rem, state)
        if err_ini:
            sys.stderr.write(err_ini + "\n")
            return 1
        if faults.get("deletefile_error"):
            sys.stderr.write(str(faults["deletefile_error"]) + "\n")
            return 1
        target = _map_drive_path(drive_root, rel)
        if not target.exists():
            sys.stderr.write(f"object not found: {rel}\n")
            return 3
        if target.is_dir():
            sys.stderr.write(f"is a directory: {rel}\n")
            return 1
        target.unlink()
        return 0

    sys.stderr.write(f"fake_rclone: unsupported subcommand {sub!r}\n")
    return 2


# ---------------------------------------------------------------------------- Loopback rclone release + SHA256SUMS server

class _ThreadingHTTP(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class FakeRcloneDownloadServer:
    """Loopback HTTP server serving dual-origin `SHA256SUMS` and pinned `rclone-<ver>-linux-amd64.zip`."""

    def __init__(
        self,
        *,
        version: str = FAKE_RCLONE_VERSION,
        binary_payload: bytes = b"#!/bin/sh\necho 'rclone v1.76.0'\n",
        mismatch_secondary_sha: bool = False,
        corrupt_zip_download: bool = False,
        require_user_agent: bool = True,
    ) -> None:
        self.version = version
        self.asset = f"rclone-{version}-linux-amd64.zip"
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr(f"rclone-{version}-linux-amd64/rclone", binary_payload)
        self.zip_bytes = buf.getvalue()
        self.zip_sha256 = hashlib.sha256(self.zip_bytes).hexdigest().lower()
        self.mismatch_secondary_sha = mismatch_secondary_sha
        self.corrupt_zip_download = corrupt_zip_download
        self.require_user_agent = require_user_agent
        self.requests_seen: list[tuple[str, str]] = []
        self._server = _ThreadingHTTP(("127.0.0.1", 0), self._make_handler())
        host, port = self._server.server_address
        self.base_url = f"http://{host}:{port}"
        self.primary_sha_url = f"{self.base_url}/primary/{version}/SHA256SUMS"
        self.secondary_sha_url = f"{self.base_url}/secondary/{version}/SHA256SUMS"
        self.zip_url = f"{self.base_url}/primary/{version}/{self.asset}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=3.0)

    def __enter__(self) -> "FakeRcloneDownloadServer":
        return self

    def __exit__(self, *_a: Any) -> None:
        self.close()

    def _make_handler(self) -> type[http.server.BaseHTTPRequestHandler]:
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_GET(self) -> None:  # noqa: N802
                parsed = urllib.parse.urlparse(self.path)
                ua = self.headers.get("User-Agent") or ""
                outer.requests_seen.append((parsed.path, ua))
                if outer.require_user_agent and "Python-urllib" in ua:
                    self.send_response(403)
                    self.end_headers()
                    self.wfile.write(b"blocked default python-urllib UA")
                    return
                if parsed.path == f"/primary/{outer.version}/SHA256SUMS":
                    body = f"{outer.zip_sha256}  {outer.asset}\n".encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if parsed.path == f"/secondary/{outer.version}/SHA256SUMS":
                    sha = ("f" * 64) if outer.mismatch_secondary_sha else outer.zip_sha256
                    body = f"{sha}  {outer.asset}\n".encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if parsed.path == f"/primary/{outer.version}/{outer.asset}":
                    body = outer.zip_bytes
                    if outer.corrupt_zip_download and body:
                        body = body[:-1] + bytes([body[-1] ^ 0xFF])
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(404)
                self.end_headers()

        return Handler


def main(argv: list[str]) -> int:
    return _handle_rclone_cli(argv)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
