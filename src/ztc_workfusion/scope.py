"""Write-scope lease parsing, normalization, overlap detection, and containment checks.

Scope entries are either:
  - a local path (absolute Windows/POSIX/UNC, `~/...`, or relative resolved against `workspace_dir`), or
  - a host-qualified remote path (`<host>:/abs/path` or `<host>:~/path`).

A directory entry covers everything beneath it. Single-segment `*` / `?` globs and recursive `**`
segments are supported. Local Windows paths (and drive-letter paths on any OS) are normalized
case-insensitively with `/` separators; remote POSIX paths stay case-sensitive.
"""

from __future__ import annotations

import os
import posixpath
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Optional, Sequence

from .guardrails import is_remote_spec

_CTRL_RE = re.compile(r"[\x00-\x1f]")
_WIN_DRIVE_RE = re.compile(r"^([A-Za-z]:)(?:/(.*))?$")
_MSYS_DRIVE_RE = re.compile(r"^/(?:cygdrive/)?([A-Za-z])(?:/(.*))?$")
_ALPHA_FILE_EXT_RE = re.compile(r"\.[A-Za-z]{1,8}$")
_HOME_ROOT_SEGS = frozenset({"home", "root", "users"})
_MAX_GLOB_SEG_LEN = 255
_MAX_PATH_SEGS = 128


@dataclass(frozen=True)
class ScopeEntry:
    """Normalized representation of a single write_scope entry."""

    raw: str
    display: str
    host: str  # "local" or lower-cased remote SSH host alias
    root: str  # e.g. "d:", "//server/share", "", or "~"
    segments: tuple[str, ...]  # normalized comparison segments (lowercased if case_insensitive)
    is_glob: bool
    is_explicit_dir: bool
    case_insensitive: bool


def _has_glob(text: str) -> bool:
    return "*" in text or "?" in text


def _normalize_segments(raw_segs: list[str], *, allow_root_clamp: bool) -> list[str]:
    """Collapse `.` / empty segments and resolve `..` when no wildcard precedes it."""
    out: list[str] = []
    for seg in raw_segs:
        if not seg or seg == ".":
            continue
        if seg == "..":
            if out and _has_glob(out[-1]):
                raise ValueError(f"Ambiguous '..' after wildcard segment '{out[-1]}' in write_scope entry.")
            if out and out[-1] != "..":
                out.pop()
            elif not allow_root_clamp:
                raise ValueError("write_scope path escapes its root with '..'.")
            continue
        # Collapse redundant consecutive `**`
        if seg == "**" and out and out[-1] == "**":
            continue
        out.append(seg)
    return out


def parse_scope_entry(
    raw: str,
    *,
    workspace_dir: Optional[str | Path] = None,
    allowed_hosts: Optional[Iterable[str]] = None,
    validate_host: bool = False,
) -> ScopeEntry:
    """Parse and normalize a single `write_scope` entry. Raises `ValueError` on invalid input."""
    if not isinstance(raw, str):
        raise ValueError(f"write_scope entry must be a string, got {type(raw).__name__}.")
    trimmed = raw.strip()
    if not trimmed:
        raise ValueError("write_scope entries must be non-empty strings.")
    if _CTRL_RE.search(trimmed):
        raise ValueError(f"write_scope entry contains control characters: {raw!r}.")

    if re.match(r"^-[A-Za-z0-9_.\-]+:", trimmed):
        raise ValueError(f"Invalid remote write_scope host: {raw!r}.")
    rs = is_remote_spec(trimmed, transfer_context=False)
    if rs is not None:
        raw_host, raw_rpath = rs[0].strip(), rs[1].strip()
        if not raw_host or raw_host.startswith("-"):
            raise ValueError(f"Invalid remote write_scope host: {raw!r}.")
        canon_host = raw_host
        if allowed_hosts is not None:
            allowed_list = list(allowed_hosts)
            match = next((h for h in allowed_list if h.lower() == raw_host.lower()), None)
            if match is not None:
                canon_host = match
            elif validate_host:
                allowed_s = ", ".join(allowed_list) or "(none allowed for this job)"
                raise ValueError(
                    f"write_scope host '{raw_host}' is not allowed for this job. Allowed: {allowed_s}."
                )
        rpath = raw_rpath.replace("\\", "/")
        if not (rpath.startswith("/") or rpath == "~" or rpath.startswith("~/")):
            raise ValueError(
                f"Remote write_scope entry must use host:/abs/path (or host:~/path), got {raw!r}."
            )
        explicit_dir = rpath.endswith("/") and rpath not in ("/", "~/")
        if rpath.startswith("~/") or rpath == "~":
            root = "~"
            body = rpath[2:] if rpath.startswith("~/") else ""
            segs = _normalize_segments(body.split("/"), allow_root_clamp=False)
            disp_path = "~" if not segs else ("~/" + "/".join(segs))
        else:
            root = ""
            segs = _normalize_segments(rpath.lstrip("/").split("/"), allow_root_clamp=True)
            disp_path = "/" if not segs else ("/" + "/".join(segs))
        if explicit_dir and segs:
            disp_path += "/"
        return ScopeEntry(
            raw=trimmed,
            display=f"{canon_host}:{disp_path}",
            host=canon_host.lower(),
            root=root,
            segments=tuple(segs),
            is_glob=any(_has_glob(s) for s in segs),
            is_explicit_dir=explicit_dir or not segs,
            case_insensitive=False,
        )

    # Local path
    lp = trimmed.replace("\\", "/")
    explicit_dir = lp.endswith("/") and lp != "/" and not re.fullmatch(r"[A-Za-z]:/", lp)
    if lp == "~" or lp.startswith("~/"):
        lp = os.path.expanduser(lp).replace("\\", "/")
    # On Windows, map Git-Bash/MSYS (`/d/foo`) and Cygwin (`/cygdrive/d/foo`) paths to `D:/foo`.
    if os.name == "nt" and lp.startswith("/") and not lp.startswith("//"):
        m_msys = _MSYS_DRIVE_RE.match(lp)
        if m_msys:
            rest_m = m_msys.group(2) or ""
            lp = f"{m_msys.group(1).upper()}:/{rest_m}"
            explicit_dir = lp.endswith("/") and not re.fullmatch(r"[A-Za-z]:/", lp)

    is_unc = lp.startswith("//")
    if re.match(r"^[A-Za-z]:(?!/|$)", lp):
        raise ValueError(f"Local Windows write_scope entry must be absolute (e.g. 'D:/path'), got {raw!r}.")
    m_drv = _WIN_DRIVE_RE.match(lp)
    is_posix_abs = lp.startswith("/") and not is_unc

    if not is_unc and not m_drv and not is_posix_abs:
        if workspace_dir is not None and str(workspace_dir).strip():
            ws = str(workspace_dir).strip().replace("\\", "/").rstrip("/")
            lp = f"{ws}/{lp}"
            is_unc = lp.startswith("//")
            m_drv = _WIN_DRIVE_RE.match(lp)
            is_posix_abs = lp.startswith("/") and not is_unc
        else:
            # Resolve relative path against cwd only when workspace_dir wasn't supplied
            base = os.getcwd().replace("\\", "/").rstrip("/")
            lp = f"{base}/{lp}"
            is_unc = lp.startswith("//")
            m_drv = _WIN_DRIVE_RE.match(lp)
            is_posix_abs = lp.startswith("/") and not is_unc

    if m_drv:
        drv = m_drv.group(1)
        rest = m_drv.group(2) or ""
        # Reject drive-relative syntax like `C:foo` (must be `C:/foo` or `C:\foo`)
        if len(lp) > 2 and lp[2] != "/":
            raise ValueError(f"Local Windows write_scope entry must be absolute (e.g. 'D:/path'), got {raw!r}.")
        segs_disp = _normalize_segments(rest.split("/"), allow_root_clamp=True)
        disp = f"{drv.upper()}/" + "/".join(segs_disp)
        if explicit_dir and segs_disp:
            disp += "/"
        segs_cmp = tuple(s.lower() for s in segs_disp)
        return ScopeEntry(
            raw=trimmed,
            display=disp,
            host="local",
            root=drv.lower(),
            segments=segs_cmp,
            is_glob=any(_has_glob(s) for s in segs_cmp),
            is_explicit_dir=explicit_dir or not segs_cmp,
            case_insensitive=True,
        )

    if is_unc:
        parts = [p for p in lp.lstrip("/").split("/") if p]
        if len(parts) < 2:
            raise ValueError(f"Invalid UNC write_scope path (expected //server/share/...): {raw!r}.")
        server, share = parts[0], parts[1]
        segs_disp = _normalize_segments(parts[2:], allow_root_clamp=True)
        disp = f"//{server}/{share}" + (("/" + "/".join(segs_disp)) if segs_disp else "/")
        if explicit_dir and segs_disp:
            disp += "/"
        segs_cmp = tuple(s.lower() for s in segs_disp)
        return ScopeEntry(
            raw=trimmed,
            display=disp,
            host="local",
            root=f"//{server.lower()}/{share.lower()}",
            segments=segs_cmp,
            is_glob=any(_has_glob(s) for s in segs_cmp),
            is_explicit_dir=explicit_dir or not segs_cmp,
            case_insensitive=True,
        )

    # POSIX absolute local path
    segs_disp = _normalize_segments(lp.lstrip("/").split("/"), allow_root_clamp=True)
    disp = "/" if not segs_disp else ("/" + "/".join(segs_disp))
    if explicit_dir and segs_disp:
        disp += "/"
    ci = os.name == "nt"
    segs_cmp = tuple(s.lower() if ci else s for s in segs_disp)
    return ScopeEntry(
        raw=trimmed,
        display=disp,
        host="local",
        root="",
        segments=segs_cmp,
        is_glob=any(_has_glob(s) for s in segs_cmp),
        is_explicit_dir=explicit_dir or not segs_cmp,
        case_insensitive=ci,
    )


def parse_concrete_target(
    host: str,
    path: str,
    *,
    workspace_dir: Optional[str | Path] = None,
    cwd: Optional[str] = None,
) -> Optional[ScopeEntry]:
    """Parse a concrete written target `(host, path)` into a `ScopeEntry` for containment checks.

    Returns `None` if the target is unresolvable (e.g. a remote relative path with no known `cwd`).
    """
    raw = str(path or "").strip().strip("'\"`")
    if not raw or _CTRL_RE.search(raw):
        return None
    h = (host or "").strip()
    is_local = not h or h.lower() in ("local", "localhost", "pc", "windows")
    if is_local:
        base = cwd if cwd else (str(workspace_dir) if workspace_dir else None)
        p = raw.replace("\\", "/")
        if not (_WIN_DRIVE_RE.match(p) or p.startswith(("/", "//", "~/")) or p == "~"):
            if not base:
                return None
        try:
            return parse_scope_entry(p, workspace_dir=base, validate_host=False)
        except ValueError:
            return None

    rp = raw.replace("\\", "/")
    if not (rp.startswith("/") or rp == "~" or rp.startswith("~/")):
        if cwd and (cwd.startswith("/") or cwd == "~" or cwd.startswith("~/")):
            rp = cwd.rstrip("/") + "/" + rp
        else:
            return None
    try:
        # Collapse `..` safely on remote path without rejecting literal glob chars
        if not _has_glob(rp):
            if rp.startswith("~/"):
                norm = posixpath.normpath(rp[2:])
                rp = "~" if norm == "." else f"~/{norm}"
            elif rp.startswith("/"):
                rp = posixpath.normpath(rp)
        return parse_scope_entry(f"{h}:{rp}", validate_host=False)
    except ValueError:
        return None


def normalize_write_scope(
    raw_scope: Optional[Sequence[str]],
    *,
    read_only: bool,
    workspace_dir: Optional[str | Path] = None,
    allowed_hosts: Optional[Iterable[str]] = None,
    job_hosts: Optional[Iterable[str]] = None,
) -> Optional[list[str]]:
    """Validate and normalize `write_scope` for job submission.

    - `read_only=True`: returns `[]` (raises `ValueError` if a non-empty `write_scope` was passed).
    - `read_only=False` and `raw_scope` is `None` or empty `[]`: returns `None` (undeclared scope).
    - `read_only=False` and non-empty `raw_scope`: returns deduplicated list of normalized strings.
    """
    if raw_scope is not None:
        if isinstance(raw_scope, (str, bytes)) or not isinstance(raw_scope, (list, tuple)):
            raise ValueError("write_scope must be a list of path strings (or None).")
    if read_only:
        if raw_scope:
            raise ValueError("read_only=True jobs have an empty write_scope and cannot declare writable paths.")
        return []
    if not raw_scope:
        return None
    host_pool = list(job_hosts) if job_hosts is not None else (list(allowed_hosts) if allowed_hosts is not None else None)
    seen: set[tuple[str, str, tuple[str, ...], bool]] = set()
    out: list[str] = []
    for item in raw_scope:
        entry = parse_scope_entry(
            item,
            workspace_dir=workspace_dir,
            allowed_hosts=host_pool,
            validate_host=(host_pool is not None),
        )
        key = (entry.host, entry.root, entry.segments, entry.is_explicit_dir)
        if key not in seen:
            seen.add(key)
            out.append(entry.display)
    return out


def _collapse_stars(pat: str) -> str:
    return re.sub(r"\*+", "*", pat)


@lru_cache(maxsize=4096)
def _seg_overlap(p: str, q: str) -> bool:
    """True iff there exists at least one non-empty string (no `/`) matching both `*`/`?` patterns `p` and `q`.

    Iterative BFS over `(i, j, non_empty)` states so deep patterns never hit Python's recursion limit.
    """
    p = _collapse_stars(p)
    q = _collapse_stars(q)
    if p == q:
        return p != ""
    if len(p) > _MAX_GLOB_SEG_LEN or len(q) > _MAX_GLOB_SEG_LEN:
        return True  # conservative fallback for pathological pattern lengths
    np, nq = len(p), len(q)
    start = (0, 0, False)
    visited: set[tuple[int, int, bool]] = {start}
    stack: list[tuple[int, int, bool]] = [start]
    while stack:
        i, j, non_empty = stack.pop()
        if i == np and j == nq:
            if non_empty:
                return True
            continue
        cp = p[i] if i < np else ""
        cq = q[j] if j < nq else ""
        nxt_states: list[tuple[int, int, bool]] = []
        if cp == "*":
            nxt_states.append((i + 1, j, non_empty))
            if j < nq:
                if cq == "*":
                    nxt_states.append((i, j + 1, non_empty))
                    if not non_empty:
                        nxt_states.append((i, j, True))
                else:
                    nxt_states.append((i, j + 1, True))
        elif cq == "*":
            nxt_states.append((i, j + 1, non_empty))
            if i < np:
                nxt_states.append((i + 1, j, True))
        elif i < np and j < nq and (cp == "?" or cq == "?" or cp == cq):
            nxt_states.append((i + 1, j + 1, True))
        for st in nxt_states:
            if st not in visited:
                visited.add(st)
                stack.append(st)
    return False


@lru_cache(maxsize=4096)
def _seg_matches_literal(pat: str, text: str) -> bool:
    """True iff concrete segment `text` matches single-segment `*`/`?` glob `pat` (`text` wildcards are literal)."""
    if not text:
        return False
    pat = _collapse_stars(pat)
    if not _has_glob(pat):
        return pat == text
    if len(pat) > _MAX_GLOB_SEG_LEN or len(text) > _MAX_GLOB_SEG_LEN:
        return False
    np, nt = len(pat), len(text)
    i = j = 0
    star = -1
    match_j = 0
    while j < nt:
        if i < np and (pat[i] == "?" or pat[i] == text[j]):
            i += 1
            j += 1
        elif i < np and pat[i] == "*":
            star = i
            match_j = j
            i += 1
        elif star != -1:
            i = star + 1
            match_j += 1
            j = match_j
        else:
            return False
    while i < np and pat[i] == "*":
        i += 1
    return i == np


def _looks_like_file_leaf(entry: ScopeEntry) -> bool:
    """True only for wildcard file-extension leaves (e.g. `*.py`, `foo_*.json`).

    Literal leaves (e.g. `repo.git`, `exp.backup`, `model.best`) keep conservative directory-prefix
    semantics so directories whose names contain dots never miss a conflict or fail containment.
    """
    if entry.is_explicit_dir or not entry.segments:
        return False
    last = entry.segments[-1]
    if not _has_glob(last) or last in ("*", "**") or last.endswith(("*", "?")):
        return False
    return bool(_ALPHA_FILE_EXT_RE.search(last))


def _tilde_abs_overlap(tilde_entry: ScopeEntry, abs_entry: ScopeEntry) -> bool:
    """Conservative overlap check between remote `~/...` and `/...` entries on the same host."""
    sa = abs_entry.segments
    if not sa or sa[0] == "**":
        return True  # `/` or `/**` covers `$HOME`
    first = sa[0].lower()
    if _has_glob(first):
        if any(_seg_overlap(first, hr) for hr in _HOME_ROOT_SEGS):
            return True
        return False
    if first not in _HOME_ROOT_SEGS:
        return False
    # Strip `/root` (1 seg) or `/home/<user>` / `/Users/<user>` (2 segs) and compare against `~/` suffix.
    home_depth = 1 if first == "root" else 2
    if len(sa) <= home_depth:
        return True  # `/home` or `/home/<user>` covers `~/...`
    stripped = ScopeEntry(
        raw=abs_entry.raw,
        display=abs_entry.display,
        host=abs_entry.host,
        root="~",
        segments=sa[home_depth:],
        is_glob=any(_has_glob(s) for s in sa[home_depth:]),
        is_explicit_dir=abs_entry.is_explicit_dir,
        case_insensitive=abs_entry.case_insensitive,
    )
    return entries_overlap(tilde_entry, stripped)


def entries_overlap(a: ScopeEntry, b: ScopeEntry) -> bool:
    """True if scope entries `a` and `b` can cover any common path (prefix or glob intersection)."""
    if a.host != b.host:
        return False
    if a.root != b.root:
        if a.host != "local" and {a.root, b.root} == {"~", ""}:
            t_e, a_e = (a, b) if a.root == "~" else (b, a)
            return _tilde_abs_overlap(t_e, a_e)
        return False
    sa, sb = a.segments, b.segments
    # Fast exact path when neither entry contains wildcards: segment-boundary prefix check.
    if not a.is_glob and not b.is_glob:
        k = min(len(sa), len(sb))
        return sa[:k] == sb[:k]
    if len(sa) > _MAX_PATH_SEGS or len(sb) > _MAX_PATH_SEGS:
        return True  # conservative fallback

    na, nb = len(sa), len(sb)
    a_file = _looks_like_file_leaf(a)
    b_file = _looks_like_file_leaf(b)

    def all_doublestar(segs: tuple[str, ...], start: int) -> bool:
        return all(segs[idx] == "**" for idx in range(start, len(segs)))

    @lru_cache(maxsize=None)
    def dp(i: int, j: int) -> bool:
        if i == na and j == nb:
            return True
        if i == na:
            # `a` finished; covers descendants under `a` unless `a` is a file-leaf pattern and `b` expects deeper segments.
            return True if all_doublestar(sb, j) else (not a_file)
        if j == nb:
            return True if all_doublestar(sa, i) else (not b_file)
        pa, pb = sa[i], sb[j]
        if pa == "**":
            return dp(i + 1, j) or dp(i, j + 1)
        if pb == "**":
            return dp(i, j + 1) or dp(i + 1, j)
        if _seg_overlap(pa, pb):
            return dp(i + 1, j + 1)
        return False

    return dp(0, 0)


def find_scope_overlaps(
    new_entries: Sequence[ScopeEntry],
    existing_entries: Sequence[ScopeEntry],
) -> list[tuple[str, str]]:
    """Return all overlapping `(new_display, existing_display)` pairs."""
    hits: list[tuple[str, str]] = []
    for a in new_entries:
        for b in existing_entries:
            if entries_overlap(a, b):
                hits.append((a.display, b.display))
    return hits


def entry_covers_target(entry: ScopeEntry, target: ScopeEntry) -> bool:
    """True if `entry` covers the concrete path `target` (itself or a descendant under `entry`)."""
    if entry.host != target.host or entry.root != target.root:
        return False
    se, st = entry.segments, target.segments
    if not entry.is_glob:
        return len(st) >= len(se) and st[: len(se)] == se
    if len(se) > _MAX_PATH_SEGS or len(st) > _MAX_PATH_SEGS:
        return False
    ne, nt = len(se), len(st)

    @lru_cache(maxsize=None)
    def dp(i: int, j: int) -> bool:
        if i == ne:
            if j == nt:
                return True
            return not _looks_like_file_leaf(entry)
        if j == nt:
            return all(se[k] == "**" for k in range(i, ne))
        pe = se[i]
        if pe == "**":
            return dp(i + 1, j) or dp(i, j + 1)
        return _seg_matches_literal(pe, st[j]) and dp(i + 1, j + 1)

    return dp(0, 0)


def path_in_scope(
    host: str,
    path: str,
    entries: Sequence[ScopeEntry],
    *,
    workspace_dir: Optional[str | Path] = None,
    cwd: Optional[str] = None,
) -> Optional[bool]:
    """Check whether `(host, path)` lies inside any entry of `entries`.

    Returns `None` if `(host, path)` cannot be resolved to an absolute path (e.g. a remote relative
    path without a known `cwd`).
    """
    target = parse_concrete_target(host, path, workspace_dir=workspace_dir, cwd=cwd)
    if target is None:
        return None
    return any(entry_covers_target(e, target) for e in entries)


def entry_is_file_or_file_glob(entry: ScopeEntry) -> bool:
    """True when `entry` targets a file or file-glob (not a bare directory lease)."""
    if entry.is_explicit_dir or not entry.segments:
        return False
    last = entry.segments[-1]
    if last in ("*", "**"):
        return False
    if _ALPHA_FILE_EXT_RE.search(last):
        return True
    return _has_glob(last)


def path_in_file_scope(
    host: str,
    path: str,
    entries: Sequence[ScopeEntry],
    *,
    workspace_dir: Optional[str | Path] = None,
    cwd: Optional[str] = None,
) -> bool:
    """True iff `(host, path)` is covered by a file or file-glob `ScopeEntry` (not a bare dir entry)."""
    target = parse_concrete_target(host, path, workspace_dir=workspace_dir, cwd=cwd)
    if target is None:
        return False
    return any(entry_is_file_or_file_glob(e) and entry_covers_target(e, target) for e in entries)


def glob_target_in_scope(
    host: str,
    path: str,
    entries: Sequence[ScopeEntry],
    *,
    workspace_dir: Optional[str | Path] = None,
    cwd: Optional[str] = None,
) -> Optional[bool]:
    """Check whether EVERY concrete filename matched by a single-segment `*`-glob `path`
    (e.g. `src/pkg/mod_*.py`) lies strictly inside `entries`.

    Exact necessary-and-sufficient subset check for `*`-only filename globs (no `**`, `?`, `[`, or `..`,
    and no wildcards in parent directory segments): replace every `*` in the final segment with a
    fresh sentinel character `\\x01` (not occurring in any scope pattern) AND with `""`; both probes
    must match a scope entry whose corresponding segment has no `?` (pure `*` / literal pattern).
    """
    raw = str(path or "").strip().replace("\\", "/")
    if not raw or "*" not in raw:
        return None
    parts = [p for p in raw.split("/") if p]
    if not parts or ".." in parts:
        return False
    last = parts[-1]
    parent_parts = parts[:-1]
    # Only single-segment `*` globs in the filename (never `**`, `?`, `[`, or parent wildcards)
    if "**" in last or "?" in last or "[" in last or any(_has_glob(p) for p in parent_parts):
        return False
    if "\ue001" in raw:
        return False
    # Replace `*` in final segment only
    idx_slash = raw.rfind("/")
    prefix = raw[:idx_slash + 1] if idx_slash >= 0 else ""
    base = raw[idx_slash + 1:] if idx_slash >= 0 else raw
    probe_sent = prefix + base.replace("*", "\ue001")
    probe_empty = prefix + base.replace("*", "")
    t_sent = parse_concrete_target(host, probe_sent, workspace_dir=workspace_dir, cwd=cwd)
    if t_sent is None:
        return None
    t_empty = parse_concrete_target(host, probe_empty, workspace_dir=workspace_dir, cwd=cwd) if base.replace("*", "") else None
    for e in entries:
        # Reject entries containing `?` in any segment (conservative against single-char `?` mismatching multi-char `*`)
        if any("?" in seg for seg in e.segments):
            continue
        if not entry_covers_target(e, t_sent):
            continue
        if t_empty is not None and not entry_covers_target(e, t_empty):
            continue
        return True
    return False


def is_file_lease_parent_dir(
    host: str,
    path: str,
    declared: Sequence[ScopeEntry],
    *,
    workspace_dir: Optional[str | Path] = None,
    cwd: Optional[str] = None,
) -> bool:
    """True iff `(host, path)` is the exact immediate parent directory of at least one declared
    file or file-glob `ScopeEntry` (`entry_is_file_or_file_glob(e)` is True).

    Used ONLY to allow idempotent directory creation (`mkdir -p`, `Path.mkdir(..., exist_ok=True)`,
    `os.makedirs(..., exist_ok=True)`, `New-Item -ItemType Directory -Force`) of the parent directory
    needed to write a leased file — NEVER allowed for directory leases, deletions, or file writes."""
    target = parse_concrete_target(host, path, workspace_dir=workspace_dir, cwd=cwd)
    if target is None or not target.segments:
        return False
    for e in declared:
        if e.host != target.host or e.root != target.root:
            continue
        if not entry_is_file_or_file_glob(e):
            continue
        if len(e.segments) != len(target.segments) + 1:
            continue
        parent_segs = e.segments[:-1]
        if all(_seg_matches_literal(p, t) for p, t in zip(parent_segs, target.segments)):
            return True
    return False


def truncated_path_could_be_in_scope(
    host: str,
    prefix_path: str,
    entries: Sequence[ScopeEntry],
    *,
    workspace_dir: Optional[str | Path] = None,
    cwd: Optional[str] = None,
) -> Optional[bool]:
    """Check whether a stream-truncated path prefix (`prefix_path` before `…`) could still match some
    entry in `entries` once its missing suffix is restored.

    Returns `False` if the visible prefix has already diverged from every entry on `host` (or contains `..`).
    Returns `True` if at least one entry could still cover an extension of `prefix_path`.
    Returns `None` if the prefix cannot be anchored to a root (e.g. remote relative path without cwd).
    """
    raw = str(prefix_path or "").strip().replace("\\", "/")
    host_l = host.strip().lower()
    if not host_l:
        return None
    matching_host = [e for e in entries if e.host == host_l]
    if not matching_host:
        return False
    if not raw:
        return True

    # A partial prefix containing `..` is treated as diverged (prevents `..` traversal hides).
    raw_parts = [p for p in raw.split("/") if p]
    if ".." in raw_parts:
        return False

    # Bare truncated Windows drive prefix (`D` or `D:`) on local host
    if host_l == "local" and (len(raw) == 1 and raw.isalpha() or (len(raw) == 2 and raw[0].isalpha() and raw[1] == ":")):
        drv = raw[0].lower() + ":"
        return any(e.root == drv for e in matching_host)

    trailing_slash = raw.endswith("/")
    # Anchor via parse_concrete_target on the prefix itself
    target = parse_concrete_target(host, raw, workspace_dir=workspace_dir, cwd=cwd)
    if target is None:
        # Handle bare `/` on remote host or partial relative path on remote host
        if host_l != "local" and raw == "/":
            return any(e.root == "" for e in matching_host)
        return None

    t_segs = target.segments
    if trailing_slash:
        complete = t_segs
        partial = ""
    elif t_segs:
        complete = t_segs[:-1]
        partial = t_segs[-1]
    else:
        complete = ()
        partial = ""

    # Construct a synthetic ScopeEntry representing `complete` + (`partial*` if partial else `**`)
    pat_segs = complete + ((partial + "*",) if partial else ("**",))
    probe = ScopeEntry(
        raw=raw,
        display=raw,
        host=target.host,
        root=target.root,
        segments=pat_segs,
        is_glob=True,
        is_explicit_dir=False,
        case_insensitive=target.case_insensitive,
    )
    return any(entries_overlap(e, probe) for e in matching_host)
