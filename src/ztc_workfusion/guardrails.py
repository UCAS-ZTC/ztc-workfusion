"""Opt-in research guardrails loaded from an untracked local JSON file, plus shared quote-aware
shell parsing helpers used by both guardrails and verification script-execution detection.

Rules file resolution:
  1. `ZTC_WF_RULES_FILE` (if explicitly set — missing/unreadable file is reported as an error);
  2. `<workspace_dir>/.workfusion/rules.json` (if it exists);
  3. otherwise no rules active.

Validation never raises: a malformed file is reported via `health_check` and `verification.checked.rules`
without crashing job submission or completion.
"""

from __future__ import annotations

import hashlib
import json
import os
import posixpath
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional

_ALLOWED_TOP_KEYS = frozenset({"test_set", "no_bulk_pull", "append_only"})
_NULL_SINKS = frozenset({"/dev/null", "$null", "null", "nul"})
_WIN_DRIVE_RE = re.compile(r"^[A-Za-z]:(?:[/\\]|$)")
_PS_DRIVE_PREFIXES = frozenset({
    "env", "variable", "function", "alias", "cert", "hkcu", "hklm",
    "wsman", "filesystem", "registry", "microsoft.powershell.core",
})
_WEB_URL_RE = re.compile(r"^(?:https?|ftps?|file|data|mailto|about|chrome|ws|wss)://", re.IGNORECASE)
_TRANSFER_URL_RE = re.compile(r"^(?:scp|ssh|sftp|rsync)://([^/?#]+)(/.*)?$", re.IGNORECASE)
_URL_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.\-]*://")
_REMOTE_SPEC_RE = re.compile(r"^(\[[^\]]+\]|[A-Za-z0-9_.\-@]{2,}):(.*)$")
_RSYNC_DAEMON_RE = re.compile(r"^(\[[^\]]+\]|[A-Za-z0-9_.\-@]{2,})::(.*)$")
_IPV4_RE = re.compile(r"^(?:\d{1,3}\.){3}\d{1,3}$")
_GREP_FILE_EXT_RE = re.compile(
    r"\.(?:py|pyw|sh|bash|ps1|psm1|md|txt|json|jsonl|log|csv|tsv|yaml|yml|toml|tex|bib|diff|patch|c|h|cc|cpp|hpp|rs|go|js|ts|jsx|tsx|java|rb|pl|r|sql|xml|html|css|cfg|ini|conf)$",
    re.IGNORECASE,
)
_ENV_ASSIGN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=.*$")
_SPLAT_RE = re.compile(r"^@[A-Za-z_][A-Za-z0-9_]*$")
_PATHISH_RE = re.compile(
    r"(?:[A-Za-z]:[/\\]|~/|/(?=[\w.\-~])|\./|\.\./)[^\s'\"`()\[\]{},;<>|&]+"
    r"|[\w.\-~]+(?:[/\\][\w.\-~]+)+"
)
_STDOUT_REDIR_OPS = frozenset({">", ">>", ">|", "<>", "1>", "1>>", "1>|", "&>", "&>>", "*>", "*>>"})
_ANY_REDIR_OPS = frozenset({">", ">>", ">|", "<>", "1>", "1>>", "1>|", "2>", "2>>", "2>|", "&>", "&>>", "*>", "*>>"})
_SHELL_KEYWORDS = frozenset({"if", "then", "elif", "else", "do", "while", "until", "!", "{"})

DEFAULT_BULK_PULL_MAX_BYTES = 50_000_000
DEFAULT_BULK_PULL_BLOCKED_EXT: tuple[str, ...] = (
    # Weights / checkpoints / ML models
    ".pt", ".pth", ".ckpt", ".safetensors", ".onnx", ".bin", ".weights", ".model", ".pb", ".tflite",
    ".gguf", ".keras", ".joblib",
    # Scientific / binary arrays & tabular blobs
    ".npy", ".npz", ".h5", ".hdf5", ".pkl", ".pickle", ".parquet", ".feather", ".arrow", ".mat",
    ".rds", ".rdata", ".lmdb", ".mdb", ".tfrecord", ".db", ".sqlite", ".sqlite3", ".idx",
    ".bag", ".mcap", ".nc", ".nii", ".fits", ".avro", ".orc", ".dat",
    # Archives / compressed files
    ".tar", ".tgz", ".tbz2", ".txz", ".zip", ".7z", ".gz", ".bz2", ".xz", ".zst", ".lz4", ".rar",
    # Raster images / video / audio media
    ".mp4", ".avi", ".mov", ".mkv", ".webm", ".flv", ".wmv",
    ".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp", ".gif", ".raw",
    ".wav", ".mp3", ".flac", ".ogg", ".m4a", ".opus",
)
DEFAULT_BULK_PULL_ALLOWED_EXT: tuple[str, ...] = (
    ".json", ".jsonl", ".md", ".txt", ".csv", ".tsv", ".log",
    ".diff", ".patch", ".py", ".sh", ".ps1", ".yaml", ".yml",
    ".toml", ".tex", ".bib", ".cfg", ".ini", ".out", ".err", ".sentinel", ".pdf",
)
_ALLOWED_EXTENSIONLESS_PULL_NAMES = frozenset({
    "md5sums", "sha256sums", "sha1sums", "checksums", "readme", "license", "makefile", "dockerfile",
})
_TF_CKPT_RE = re.compile(r"\.ckpt(?:-[0-9]+)?(?:\.(?:data-\d+-of-\d+|index|meta))?$", re.IGNORECASE)
_COMPOUND_EXT_SPLIT_RE = re.compile(r"\.[A-Za-z0-9_]+")
_BLOCKED_MAGIC_PREFIXES: tuple[bytes, ...] = (
    b"\x89PNG\r\n\x1a\n",       # PNG
    b"\xff\xd8\xff",             # JPEG
    b"GIF87a", b"GIF89a",        # GIF
    b"PK\x03\x04", b"PK\x05\x06",  # ZIP / PyTorch .pt zip
    b"\x1f\x8b",                 # GZIP
    b"\xfd7zXZ\x00",             # XZ
    b"7z\xbc\xaf\x27\x1c",       # 7z
    b"\x28\xb5\x2f\xfd",         # ZSTD
    b"BZh",                      # BZIP2
    b"\x04\"M\x18",              # LZ4 frame
    b"\x89HDF\r\n\x1a\n",        # HDF5
    b"\x93NUMPY",                # NPY
    b"PAR1",                     # Parquet
    b"ARROW1",                   # Apache Arrow IPC
    b"GGUF",                     # GGUF model weights
    b"SQLite format 3\x00",      # SQLite
    b"Rar!\x1a\x07",             # RAR
    b"RIFF",                     # WAV / AVI / WebP
    b"fLaC",                     # FLAC
    b"OggS",                     # OGG / Opus
    b"ID3",                      # MP3 ID3
    b"II*\x00", b"MM\x00*",      # TIFF
    b"MATLAB 5.0",               # MATLAB .mat v5
    b"CDF\x01", b"CDF\x02",      # NetCDF classic
    b"#ROSBAG",                  # ROS bag
)
_PS_COMMON_VAL_FLAGS = frozenset({
    "-erroraction", "-ea", "-warningaction", "-wa", "-informationaction", "-infa",
    "-errorvariable", "-ev", "-warningvariable", "-wv", "-outvariable", "-ov",
    "-outbuffer", "-ob", "-pipelinevariable", "-pv", "-progressaction",
})

_SSH_VAL_FLAGS = frozenset({
    "-b", "-c", "-D", "-E", "-e", "-F", "-I", "-i", "-J", "-L", "-l",
    "-m", "-O", "-o", "-P", "-p", "-Q", "-R", "-S", "-W", "-w",
})
_SCP_VAL_FLAGS = frozenset({"-c", "-D", "-F", "-i", "-J", "-l", "-o", "-P", "-S", "-X"})
_SFTP_VAL_FLAGS = frozenset({
    "-b", "-B", "-c", "-D", "-F", "-i", "-J", "-l", "-o", "-P", "-R", "-S", "-s", "-X",
})
_RSYNC_VAL_FLAGS = frozenset({
    "-e", "--rsh", "--bwlimit", "--exclude", "--exclude-from", "--include", "--include-from",
    "--filter", "-f", "--files-from", "--compare-dest", "--copy-dest", "--link-dest",
    "--backup-dir", "--suffix", "--chmod", "--chown", "--log-file", "--out-format",
    "--port", "--password-file", "--temp-dir", "-T", "--timeout", "--contimeout",
    "--max-size", "--min-size", "--info", "--debug", "--address", "--sockopts",
})
_WRAPPERS_NO_ARG = frozenset({"nohup", "setsid", "time", "command", "builtin", "exec", "call"})
_WRAPPERS_WITH_OPT_ARGS = frozenset({"env", "sudo", "stdbuf", "nice", "ionice", "timeout", "flock"})

_PY_OPEN_WRITE_RE = re.compile(
    r"(?:open\s*\([^,()]+,\s*(?:mode\s*=\s*)?['\"][rbtuU]*[wax+][^'\"]*['\"]"
    r"|\.write_(?:text|bytes)\s*\()",
)
_RECURSIVE_FLAGS = frozenset({"-r", "-R", "--recursive", "-a", "--archive"})
_NON_SHELL_SCRIPT_EXTS = frozenset({".py", ".pyw", ".js", ".mjs", ".cjs"})
_NON_SHELL_SHEBANG_RE = re.compile(r"\b(?:python\d*|node)\b", re.IGNORECASE)
_MAX_RECURSIVE_STAT_FILES = 2000


def _norm_slash(p: str) -> str:
    return p.replace("\\", "/")


def _basename(path: str) -> str:
    s = _norm_slash(str(path or "")).rstrip("/")
    return s.rsplit("/", 1)[-1] if s else ""


def _one_line(text: str, limit: int = 140) -> str:
    return " ".join(str(text).split())[:limit]


# ---------------------------------------------------------------------------- quote-aware shell helpers

def _is_pwsh_trailing_backslash_quote(text: str, bs_idx: int) -> bool:
    """True when `\"` inside a double-quoted PowerShell token closes a Windows path like `"C:\\a\\b\\"`."""
    # Check what follows the closing `"` (end-of-string, whitespace, or shell separator)
    after = text[bs_idx + 2] if bs_idx + 2 < len(text) else ""
    if after and not (after.isspace() or after in (";", "|", "&", ")", ">", "<")):
        return False
    # Look back to the opening `"` for a Windows drive prefix (`C:\`) or UNC/relative backslash path
    look = text[max(0, bs_idx - 120): bs_idx]
    return bool(re.search(r"[A-Za-z]:\\|\\\\", look))


def _match_pwsh_herestring_open(text: str, idx: int) -> Optional[tuple[str, int]]:
    """If `text[idx:]` starts a PowerShell here-string (`@'\\n` or `@\"\\n`), return `(quote_char, body_start)`."""
    if idx + 1 >= len(text) or text[idx] != "@" or text[idx + 1] not in ("'", '"'):
        return None
    q = text[idx + 1]
    j = idx + 2
    n = len(text)
    while j < n and text[j] in (" ", "\t"):
        j += 1
    if j < n and text[j] in ("\r", "\n"):
        if text[j] == "\r" and j + 1 < n and text[j + 1] == "\n":
            return q, j + 2
        return q, j + 1
    return None


def _find_pwsh_herestring_close(text: str, body_start: int, q: str) -> tuple[int, int]:
    """Return `(body_end, after_close)` for a PowerShell here-string starting at `body_start`.
    If unterminated (e.g. truncated by `…`), returns `(len(text), len(text))`."""
    marker = q + "@"
    n = len(text)
    pos = body_start
    while pos < n:
        if text.startswith(marker, pos):
            after = pos + 2
            if after >= n or text[after].isspace() or text[after] in (";", "|", "&", ")", ",", "}", "."):
                return pos, after
        nl = text.find("\n", pos)
        if nl == -1:
            return n, n
        pos = nl + 1
    return n, n


def split_segments(text: str, *, split_pipe: bool = True, dialect: str = "pwsh") -> list[str]:
    """Split a shell/PowerShell command into top-level segments without splitting inside quotes,
    PowerShell here-strings (`@'...'@` / `@\"...\"@`), block comments (`<#...#>`), or `#` comments.

    `dialect="pwsh"` keeps unquoted `\\` as a Windows path separator and handles trailing-backslash
    paths like `"C:\\dir\\"; cmd`. `dialect="posix"` honors bash unquoted `\\x` escapes (e.g. `'it'\\''s'`).
    Never raises on truncated/unmatched quotes. Keeps leading PowerShell `& <cmd>` intact.
    """
    out: list[str] = []
    buf: list[str] = []
    quote: Optional[str] = None
    ps_arr_depth = 0
    i = 0
    n = len(text)

    def flush() -> None:
        seg = "".join(buf).strip()
        buf.clear()
        if seg:
            out.append(seg)

    while i < n:
        ch = text[i]
        if quote == "'":
            buf.append(ch)
            if ch == "'":
                if dialect != "posix" and i + 1 < n and text[i + 1] == "'":
                    buf.append("'")
                    i += 2
                    continue
                quote = None
            i += 1
            continue
        if quote == "$'":
            buf.append(ch)
            if ch == "\\" and i + 1 < n:
                buf.append(text[i + 1])
                i += 2
                continue
            if ch == "'":
                quote = None
            i += 1
            continue
        if quote == '"':
            if ch == "\\" and i + 1 < n:
                nxt = text[i + 1]
                if dialect == "posix" and nxt in ('"', "\\", "$", "`"):
                    buf.append(ch)
                    buf.append(nxt)
                    i += 2
                    continue
                if dialect != "posix":
                    if nxt == "\\":
                        buf.append(ch)
                        buf.append(nxt)
                        i += 2
                        continue
                    if nxt == '"' and not _is_pwsh_trailing_backslash_quote(text, i):
                        buf.append(ch)
                        buf.append(nxt)
                        i += 2
                        continue
            if dialect != "posix" and ch == "`" and i + 1 < n and text[i + 1] in ('"', "`"):
                buf.append(ch)
                buf.append(text[i + 1])
                i += 2
                continue
            if dialect != "posix" and ch == '"' and i + 1 < n and text[i + 1] == '"':
                buf.append('""')
                i += 2
                continue
            buf.append(ch)
            if ch == '"':
                quote = None
            i += 1
            continue

        # PowerShell block comment `<# ... #>`
        if dialect != "posix" and ch == "<" and i + 1 < n and text[i + 1] == "#":
            end_c = text.find("#>", i + 2)
            i = (end_c + 2) if end_c != -1 else n
            continue

        # PowerShell here-string `@'...'@` or `@"..."@` and multiline `@(...)` array literal
        if dialect != "posix" and ch == "@":
            hs = _match_pwsh_herestring_open(text, i)
            if hs is not None:
                hq, body_start = hs
                _, after = _find_pwsh_herestring_close(text, body_start, hq)
                buf.append(text[i:after])
                i = after
                continue
            if i + 1 < n and text[i + 1] == "(":
                ps_arr_depth += 1
                buf.append("@(")
                i += 2
                continue

        # PowerShell backtick line continuation (`` ` `` followed by optional spaces + newline)
        if dialect != "posix" and ch == "`":
            j_bt = i + 1
            while j_bt < n and text[j_bt] in (" ", "\t"):
                j_bt += 1
            if j_bt < n and text[j_bt] in ("\r", "\n"):
                if text[j_bt] == "\r" and j_bt + 1 < n and text[j_bt + 1] == "\n":
                    j_bt += 2
                else:
                    j_bt += 1
                buf.append(" ")
                i = j_bt
                continue

        if dialect != "posix" and ps_arr_depth > 0:
            if ch == "(":
                ps_arr_depth += 1
                buf.append(ch)
                i += 1
                continue
            if ch == ")":
                ps_arr_depth -= 1
                buf.append(ch)
                i += 1
                continue

        # Unquoted `#` comment (at start of line/segment or preceded by whitespace)
        if ch == "#":
            prv = text[i - 1] if i > 0 else ""
            if not prv or prv.isspace() or prv in (";", "|", "&", "{", "("):
                nl = text.find("\n", i + 1)
                if nl == -1:
                    break
                i = nl
                continue

        # POSIX ANSI-C quoting `$'...'`
        if dialect == "posix" and ch == "$" and i + 1 < n and text[i + 1] == "'":
            quote = "$'"
            buf.append("$'")
            i += 2
            continue

        if dialect == "posix" and ch == "\\" and i + 1 < n:
            buf.append(ch)
            buf.append(text[i + 1])
            i += 2
            continue
        if ch in ("'", '"'):
            quote = ch
            buf.append(ch)
            i += 1
            continue
        if ch in ("\r", "\n"):
            if ps_arr_depth > 0:
                buf.append(" ")
                i += 1
                continue
            flush()
            i += 1
            continue
        if ch == ";":
            if ps_arr_depth > 0:
                buf.append(ch)
                i += 1
                continue
            flush()
            i += 1
            continue
        # Standalone block braces `{ ... }` (not brace expansion `dir/{a,b}` or `${VAR}`)
        if ch == "{":
            prv = text[i - 1] if i > 0 else ""
            nxt = text[i + 1] if i + 1 < n else ""
            if (not prv or prv.isspace() or prv in (";", ")", "|", "&")) and (not nxt or nxt.isspace() or nxt in ("\r", "\n")):
                flush()
                i += 1
                continue
        if ch == "}":
            prv = text[i - 1] if i > 0 else ""
            nxt = text[i + 1] if i + 1 < n else ""
            if (not prv or prv.isspace() or prv in (";", "\r", "\n", "'", '"')) and (
                    not nxt or nxt.isspace() or nxt in (";", "|", "&", "\r", "\n", ")")):
                # Only treat as block close if there is no unmatched `{` in current buf (avoid breaking `{a,b}`)
                if "{" not in "".join(buf):
                    flush()
                    i += 1
                    continue
        if ch == "&":
            nxt = text[i + 1] if i + 1 < n else ""
            prv = text[i - 1] if i > 0 else ""
            if nxt == "&":
                flush()
                i += 2
                continue
            if prv in (">", "<") or nxt == ">":
                buf.append(ch)
                i += 1
                continue
            if not "".join(buf).strip():
                # Leading PowerShell call operator: `& ./script.ps1`
                buf.append(ch)
                i += 1
                continue
            flush()
            i += 1
            continue
        if ch == "|":
            nxt = text[i + 1] if i + 1 < n else ""
            if nxt == "|":
                flush()
                i += 2
                continue
            if split_pipe:
                flush()
                i += 1
                continue
        buf.append(ch)
        i += 1
    flush()
    return out


def shell_tokens(seg: str, *, dialect: str = "pwsh") -> list[str]:
    """Tokenize one shell segment while preserving Windows backslashes (in `pwsh` dialect) or honoring
    POSIX `\\x` escapes (in `posix` dialect), and separating unquoted redirection operators.
    Handles PowerShell here-strings, `<#...#>`, `#` comments, POSIX `[[ ... ]]` and safe `(( ... ))`.
    Never raises on unmatched quotes."""
    tokens: list[str] = []
    cur: list[str] = []
    has_token = False
    quote: Optional[str] = None
    in_double_bracket = False
    in_arith = False
    i = 0
    n = len(seg)

    def push() -> None:
        nonlocal has_token
        if has_token or cur:
            tokens.append("".join(cur))
            cur.clear()
            has_token = False

    while i < n:
        ch = seg[i]
        if quote == "'":
            if ch == "'":
                if dialect != "posix" and i + 1 < n and seg[i + 1] == "'":
                    cur.append("'")
                    i += 2
                    continue
                quote = None
            else:
                cur.append(ch)
            i += 1
            continue
        if quote == "$'":
            if ch == "\\" and i + 1 < n:
                cur.append(seg[i + 1])
                i += 2
                continue
            if ch == "'":
                quote = None
            else:
                cur.append(ch)
            i += 1
            continue
        if quote == '"':
            if ch == "\\" and i + 1 < n:
                nxt = seg[i + 1]
                if dialect == "posix" and nxt in ('"', "\\", "$", "`"):
                    cur.append(nxt)
                    i += 2
                    continue
                if dialect != "posix":
                    if nxt == "\\" and i + 2 < n and seg[i + 2] == '"':
                        cur.append("\\")
                        i += 2
                        continue
                    if nxt == '"' and not _is_pwsh_trailing_backslash_quote(seg, i):
                        cur.append('"')
                        i += 2
                        continue
            if dialect != "posix" and ch == "`" and i + 1 < n and seg[i + 1] in ('"', "`"):
                cur.append(seg[i + 1])
                i += 2
                continue
            if dialect != "posix" and ch == '"' and i + 1 < n and seg[i + 1] == '"':
                cur.append('"')
                i += 2
                continue
            if ch == '"':
                quote = None
            else:
                cur.append(ch)
            i += 1
            continue

        # PowerShell block comment `<# ... #>`
        if dialect != "posix" and ch == "<" and i + 1 < n and seg[i + 1] == "#":
            end_c = seg.find("#>", i + 2)
            i = (end_c + 2) if end_c != -1 else n
            continue

        # PowerShell here-string `@'...'@` or `@"..."@` -> single token with body
        if dialect != "posix" and ch == "@":
            hs = _match_pwsh_herestring_open(seg, i)
            if hs is not None:
                hq, body_start = hs
                body_end, after = _find_pwsh_herestring_close(seg, body_start, hq)
                push()
                tokens.append(seg[body_start:body_end])
                i = after
                continue

        # Unquoted `#` comment to end of line
        if ch == "#" and not cur and not has_token:
            nl = seg.find("\n", i + 1)
            if nl == -1:
                break
            i = nl + 1
            continue

        # POSIX ANSI-C quoting `$'...'`
        if dialect == "posix" and ch == "$" and i + 1 < n and seg[i + 1] == "'":
            quote = "$'"
            has_token = True
            i += 2
            continue

        if dialect == "posix" and ch == "\\" and i + 1 < n:
            cur.append(seg[i + 1])
            has_token = True
            i += 2
            continue
        if ch.isspace():
            push()
            i += 1
            continue
        if ch == "'":
            quote = "'"
            has_token = True
            i += 1
            continue
        if ch == '"':
            quote = '"'
            has_token = True
            i += 1
            continue

        # POSIX `[[ ... ]]` and safe `(( ... ))` arithmetic (no `;` or `|` inside)
        if dialect == "posix" and not cur and seg[i:i + 2] == "[[":
            in_double_bracket = True
            tokens.append("[[")
            i += 2
            continue
        if in_double_bracket and not cur and seg[i:i + 2] == "]]":
            in_double_bracket = False
            tokens.append("]]")
            i += 2
            continue
        if dialect == "posix" and not cur and seg[i:i + 2] == "((":
            close_ar = seg.find("))", i + 2)
            inner_ar = seg[i + 2:close_ar] if close_ar != -1 else seg[i + 2:]
            if ";" not in inner_ar and "|" not in inner_ar:
                in_arith = True
                tokens.append("((")
                i += 2
                continue
        if in_arith and seg[i:i + 2] == "))":
            push()
            in_arith = False
            tokens.append("))")
            i += 2
            continue

        if ch in ("(", ")"):
            # Separate leading/trailing shell subshell parens when unquoted
            if not cur and ch == "(":
                i += 1
                continue
            if ch == ")":
                push()
                i += 1
                continue

        if in_double_bracket or in_arith:
            cur.append(ch)
            has_token = True
            i += 1
            continue

        if ch == ">":
            cur_str = "".join(cur)
            if cur_str in ("1", "2", "&", "*"):
                op = cur_str
                cur.clear()
                has_token = False
            elif cur_str.endswith("-"):
                # Keep `->` intact
                cur.append(ch)
                has_token = True
                i += 1
                continue
            else:
                push()
                op = ""
            if i + 1 < n and seg[i + 1] == ">":
                tokens.append(op + ">>")
                i += 2
            elif i + 1 < n and seg[i + 1] == "|":
                tokens.append(op + ">|")
                i += 2
            elif i + 2 < n and seg[i + 1] == "&" and (seg[i + 2].isdigit() or seg[i + 2] == "\u2026"):
                tokens.append(op + ">&" + seg[i + 2])
                i += 3
            elif i + 1 < n and seg[i + 1] == "&" and i + 2 == n:
                # Truncated `2>&` at end of line
                tokens.append(op + ">&")
                i += 2
            else:
                tokens.append(op + ">")
                i += 1
            continue
        if ch == "<":
            if i + 1 < n and seg[i + 1] == ">":
                push()
                tokens.append("<>")
                i += 2
            elif i + 1 < n and seg[i + 1] == "<":
                push()
                if i + 2 < n and seg[i + 2] == "-":
                    tokens.append("<<-")
                    i += 3
                elif i + 2 < n and seg[i + 2] == "<":
                    tokens.append("<<<")
                    i += 3
                else:
                    tokens.append("<<")
                    i += 2
            else:
                push()
                tokens.append("<")
                i += 1
            continue
        cur.append(ch)
        has_token = True
        i += 1
    push()
    return tokens


def split_redirections(tokens: list[str]) -> tuple[list[str], list[tuple[str, str]]]:
    """Separate command tokens from `(op, target)` output redirections (e.g. `('>', 'out.log')`)."""
    args: list[str] = []
    redirs: list[tuple[str, str]] = []
    i = 0
    n = len(tokens)
    while i < n:
        tok = tokens[i]
        if tok in _ANY_REDIR_OPS:
            if i + 1 < n:
                redirs.append((tok, tokens[i + 1]))
                i += 2
            else:
                i += 1
            continue
        if tok in ("<", "<<", "<<-", "<<<"):
            i += 2 if i + 1 < n else 1
            continue
        if tok.startswith(("1>&", "2>&", "*>&", "&>&", ">&")) and (
                tok[-1:].isdigit() or tok[-1:] == "\u2026" or tok.endswith(">&")):
            i += 1
            continue
        args.append(tok)
        i += 1
    return args, redirs


def strip_command_wrappers(args: list[str]) -> list[str]:
    """Peel leading shell control keywords, `VAR=val`, `env`, `nohup`, `setsid`, `time`, `sudo`, `nice`,
    `timeout`, `flock`, `xargs`, `watch`, `script -c`, `wsl`, `cmd /c`, etc."""
    cur = list(args)
    for _ in range(16):
        if not cur:
            break
        first = cur[0]
        if first in _SHELL_KEYWORDS:
            cur = cur[1:]
            continue
        if _ENV_ASSIGN_RE.match(first):
            cur = cur[1:]
            continue
        low = _basename(first).lower()
        if low.endswith(".exe"):
            low = low[:-4]
        if low in _WRAPPERS_NO_ARG:
            cur = cur[1:]
            continue
        if low == "env":
            j = 1
            while j < len(cur):
                if cur[j] in ("-u", "-C", "-S"):
                    j += 2
                elif cur[j].startswith("-") or _ENV_ASSIGN_RE.match(cur[j]):
                    j += 1
                else:
                    break
            cur = cur[j:]
            continue
        if low == "sudo":
            j = 1
            while j < len(cur):
                if cur[j] in ("-u", "-g", "-C", "-D", "-h", "-p", "-r", "-t", "-T"):
                    j += 2
                elif cur[j].startswith("-"):
                    j += 1
                else:
                    break
            cur = cur[j:]
            continue
        if low == "stdbuf":
            j = 1
            while j < len(cur):
                if cur[j] in ("-i", "-o", "-e"):
                    j += 2
                elif cur[j].startswith("-"):
                    j += 1
                else:
                    break
            cur = cur[j:]
            continue
        if low == "nice":
            j = 1
            while j < len(cur):
                if cur[j] == "-n":
                    j += 2
                elif cur[j].startswith("-"):
                    j += 1
                else:
                    break
            cur = cur[j:]
            continue
        if low == "ionice":
            j = 1
            while j < len(cur):
                if cur[j] in ("-c", "-n", "-p", "-P", "-u"):
                    j += 2
                elif cur[j].startswith("-"):
                    j += 1
                else:
                    break
            cur = cur[j:]
            continue
        if low == "timeout":
            j = 1
            while j < len(cur):
                if cur[j] in ("-k", "-s", "--kill-after", "--signal"):
                    j += 2
                elif cur[j].startswith("-"):
                    j += 1
                else:
                    break
            # Skip duration token
            cur = cur[j + 1:] if j < len(cur) else []
            continue
        if low == "flock":
            j = 1
            while j < len(cur):
                if cur[j] in ("-w", "--timeout", "-E", "--conflict-exit-code"):
                    j += 2
                elif cur[j] == "-c":
                    # flock <lockfile> -c <cmd> handled below; unusual flag ordering
                    j += 1
                elif cur[j].startswith("-"):
                    j += 1
                else:
                    break
            if j < len(cur):
                j += 1  # skip lockfile (or fd)
                if j < len(cur) and cur[j] == "-c":
                    cur = ["sh", "-c"] + cur[j + 1:]
                else:
                    cur = cur[j:]
            else:
                cur = []
            continue
        if low == "xargs":
            j = 1
            while j < len(cur):
                if cur[j] in ("-I", "-J", "-L", "-n", "-P", "-s", "-d", "-E", "-a",
                              "--replace", "--max-args", "--max-lines", "--max-procs", "--delimiter", "--arg-file"):
                    j += 2
                elif cur[j].startswith("-"):
                    j += 1
                else:
                    break
            cur = cur[j:]
            continue
        if low == "watch":
            j = 1
            while j < len(cur):
                if cur[j] in ("-n", "--interval", "-d", "--differences"):
                    j += 2
                elif cur[j].startswith("-"):
                    j += 1
                else:
                    break
            cur = cur[j:]
            continue
        if low == "script":
            j = 1
            c_cmd: Optional[str] = None
            while j < len(cur):
                if cur[j] in ("-c", "--command") and j + 1 < len(cur):
                    c_cmd = cur[j + 1]
                    break
                if cur[j].startswith("--command="):
                    c_cmd = cur[j].split("=", 1)[1]
                    break
                j += 1
            if c_cmd is not None:
                cur = ["sh", "-c", c_cmd]
                continue
            break
        if low == "wsl":
            j = 1
            while j < len(cur):
                if cur[j] in ("-d", "--distribution", "-u", "--user", "--cd"):
                    j += 2
                elif cur[j] in ("-e", "--exec", "--"):
                    j += 1
                    break
                elif cur[j].startswith("-"):
                    j += 1
                else:
                    break
            cur = cur[j:]
            continue
        if low == "srun":
            j = 1
            while j < len(cur):
                if cur[j] in ("-n", "-N", "-c", "-p", "-t", "-J", "-w", "-x", "--gres", "--mem",
                              "--cpus-per-task", "--ntasks", "--nodes", "--partition", "--time"):
                    j += 2
                elif cur[j].startswith("-"):
                    j += 1
                else:
                    break
            cur = cur[j:]
            continue
        if low == "uv" and len(cur) >= 2 and cur[1] == "run":
            j = 2
            while j < len(cur):
                if cur[j] in ("--directory", "--project", "--python", "-p", "--with", "--group",
                              "--extra", "--env-file", "-C"):
                    j += 2
                elif cur[j].startswith("-"):
                    j += 1
                else:
                    break
            cur = cur[j:]
            continue
        if low in ("conda", "mamba", "micromamba") and len(cur) >= 2 and cur[1] == "run":
            j = 2
            while j < len(cur):
                if cur[j] in ("-n", "--name", "-p", "--prefix", "--cwd"):
                    j += 2
                elif cur[j].startswith("-"):
                    j += 1
                else:
                    break
            cur = cur[j:]
            continue
        if low == "cmd" and len(cur) >= 3 and cur[1].lower() in ("/c", "/k"):
            cur = cur[2:]
            continue
        break
    return cur


def cmd_name(tok: str) -> str:
    low = _basename(tok).lower()
    return low[:-4] if low.endswith(".exe") else low


def _is_pwsh_splat(tok: str) -> bool:
    return bool(_SPLAT_RE.match(tok))


def is_truncated_command(cmd: str) -> bool:
    """True when `cmd` appears truncated by the runner/stream command cap (`…` at end-of-string)."""
    return bool(cmd) and cmd.endswith("\u2026") and len(cmd) >= 480


def _strip_ssh_url_host(raw: str) -> str:
    """Extract host (or `user@host`) from `ssh://user@host:port/path` or return `raw`."""
    m = _TRANSFER_URL_RE.match(raw.strip())
    if not m:
        return raw
    auth = m.group(1)
    # Strip trailing `:port` (preserving `[ipv6]`)
    if auth.startswith("["):
        end_b = auth.find("]")
        return auth[1:end_b] if end_b != -1 else auth
    if ":" in auth:
        auth = auth.rsplit(":", 1)[0]
    return auth


def _ssh_host_part(host: str) -> str:
    """Return bare lowercase host part of `[user@]host[.]`, stripping `user@`, brackets, and trailing dot."""
    h = host.strip()
    if "@" in h:
        h = h.rsplit("@", 1)[1]
    if h.startswith("[") and h.endswith("]"):
        h = h[1:-1]
    return h.rstrip(".").lower()


def extract_ssh_option_hosts(args: list[str]) -> list[str]:
    """Extract extra target/jump hosts specified via `-o HostName=...`, `-J ...`, `-o ProxyJump=...`,
    or `rsync -e 'ssh ...'` options."""
    extra: list[str] = []
    i = 1
    n = len(args)
    while i < n:
        tok = args[i]
        if tok == "--":
            break
        if _is_pwsh_splat(tok):
            i += 1
            continue
        if tok == "-J" and i + 1 < n:
            for hop in args[i + 1].split(","):
                h = hop.strip()
                if h and h.lower() != "none":
                    extra.append(h.split(":", 1)[0] if not h.startswith("[") else h)
            i += 2
            continue
        if tok.startswith("-J") and len(tok) > 2:
            for hop in tok[2:].split(","):
                h = hop.strip()
                if h and h.lower() != "none":
                    extra.append(h.split(":", 1)[0] if not h.startswith("[") else h)
            i += 1
            continue
        opt_val: Optional[str] = None
        if tok == "-o" and i + 1 < n:
            opt_val = args[i + 1]
            i += 2
        elif tok.startswith("-o") and len(tok) > 2:
            opt_val = tok[2:]
            i += 1
        elif tok in ("-e", "--rsh") and i + 1 < n:
            sub = shell_tokens(args[i + 1], dialect="posix")
            if sub:
                extra.extend(extract_ssh_option_hosts(sub))
            i += 2
            continue
        elif tok.startswith("--rsh="):
            sub = shell_tokens(tok.split("=", 1)[1], dialect="posix")
            if sub:
                extra.extend(extract_ssh_option_hosts(sub))
            i += 1
            continue
        else:
            i += 1
            continue
        if opt_val:
            ov = opt_val.strip()
            if "=" in ov:
                k, v = ov.split("=", 1)
            else:
                parts = ov.split(None, 1)
                k, v = (parts[0], parts[1]) if len(parts) == 2 else (ov, "")
            kl = k.strip().lower()
            v = v.strip().strip("'\"")
            if kl == "hostname" and v:
                extra.append(v)
            elif kl == "proxyjump" and v and v.lower() != "none":
                for hop in v.split(","):
                    h = hop.strip()
                    if h and h.lower() != "none":
                        extra.append(h.split(":", 1)[0] if not h.startswith("[") else h)
            elif kl == "proxycommand" and v and v.lower() != "none":
                # Check if ProxyCommand itself invokes ssh to another jump host
                sub_toks = shell_tokens(v, dialect="posix")
                sub_ssh = unwrap_ssh(strip_command_wrappers(sub_toks))
                if sub_ssh and sub_ssh[0] not in ("%h", "%n"):
                    extra.append(sub_ssh[0])
                extra.extend(extract_ssh_option_hosts(sub_toks))
    return extra


def unwrap_ssh(args: list[str]) -> Optional[tuple[str, str]]:
    """If `args` invokes `ssh <opts> <host> <remote_cmd...>`, return `(host, remote_cmd)`.
    Skips PowerShell `@splat` arguments and exempts non-connecting `-V`/`-G`/`-Q` queries."""
    if not args or cmd_name(args[0]) not in ("ssh", "plink", "mosh", "autossh"):
        return None
    i = 1
    n = len(args)
    while i < n:
        tok = args[i]
        if tok == "--":
            i += 1
            break
        if _is_pwsh_splat(tok):
            i += 1
            continue
        if tok in ("-V", "-G"):
            return None
        if tok == "-Q":
            return None
        if tok in _SSH_VAL_FLAGS or (cmd_name(args[0]) == "autossh" and tok in ("-M",)):
            i += 2
            continue
        if tok.startswith("-") and len(tok) > 1:
            if tok[:2] in _SSH_VAL_FLAGS:
                i += 1
                continue
            i += 1
            continue
        break
    if i >= n:
        return None
    host = _strip_ssh_url_host(args[i])
    rest, _ = split_redirections(args[i + 1:])
    if not rest:
        return host, ""
    if len(rest) == 1:
        return host, rest[0]
    joined = " ".join(
        t if not any(c.isspace() or c in "'\"" for c in t)
        else "'" + t.replace("'", "'\\''") + "'"
        for t in rest
    )
    return host, joined


def is_remote_spec(tok: str, *, transfer_context: bool = True) -> Optional[tuple[str, str]]:
    """If `tok` is `<host>:<path>` (or tool URL / rsync `host::mod` in `transfer_context=True`),
    return `(host, path)`. Rejects Windows drives, PowerShell drives, web URLs, and (in non-transfer
    contexts) grep `file:line:` / numeric `12:34` / `key: value` strings."""
    s = tok.strip()
    if not s or s == "\u2026" or _WIN_DRIVE_RE.match(s) or _WEB_URL_RE.match(s):
        return None
    # Reject PowerShell drive prefixes (`env:PATH`, `HKLM:\...`, `variable:x`, etc.)
    if ":" in s:
        head = s.split(":", 1)[0].strip().lower()
        if head in _PS_DRIVE_PREFIXES:
            return None
    if transfer_context:
        um = _TRANSFER_URL_RE.match(s)
        if um:
            host = _strip_ssh_url_host(s)
            path = (um.group(2) or "/").lstrip("/") if um.group(2) else ""
            # Preserve leading `/` for absolute paths like `scp://host//srv/a.pt` or `scp://host/srv/a.pt`
            if um.group(2):
                path = um.group(2)
            return host, path
        dm = _RSYNC_DAEMON_RE.match(s)
        if dm:
            host = dm.group(1)
            if host.startswith("[") and host.endswith("]"):
                host = host[1:-1]
            return host, dm.group(2)
    if _URL_RE.match(s):
        return None
    m = _REMOTE_SPEC_RE.match(s)
    if not m:
        return None
    host, path = m.group(1), m.group(2)
    if host.startswith("[") and host.endswith("]"):
        host = host[1:-1]
    if not host or host.startswith(("-", ".")) or host.endswith(("-", ".")):
        return None
    if not transfer_context:
        # Reject pure numeric tokens (`100000:`, `12:34`), grep `file.py:42:`, and `key: value`
        if host.isdigit() and not _IPV4_RE.match(host):
            return None
        if _GREP_FILE_EXT_RE.search(host) and (not path or path[0].isdigit()):
            return None
        if path and path[0].isspace():
            return None
    else:
        # Even in transfer context, a host before `/` is invalid (already excluded by regex) and bare digits aren't a hostname
        if host.isdigit():
            return None
    return host, path


def parse_transfer_args(args: list[str]) -> Optional[tuple[str, list[str], str]]:
    """For `scp`, `pscp`, or `rsync`, return `(tool, sources, dest)` skipping option flags and `@splat`."""
    if not args:
        return None
    tool = cmd_name(args[0])
    if tool in ("scp", "pscp"):
        val_flags = _SCP_VAL_FLAGS
    elif tool == "rsync":
        val_flags = _RSYNC_VAL_FLAGS
    else:
        return None
    pos: list[str] = []
    i = 1
    n = len(args)
    while i < n:
        tok = args[i]
        if tok == "--":
            pos.extend(args[i + 1:])
            break
        if _is_pwsh_splat(tok):
            i += 1
            continue
        if tok in val_flags:
            i += 2
            continue
        if tok.startswith("--") and "=" in tok:
            i += 1
            continue
        if tok.startswith("-") and len(tok) > 1:
            if len(tok) > 2 and tok[:2] in val_flags and tool in ("scp", "pscp"):
                i += 1
                continue
            i += 1
            continue
        pos.append(tok)
        i += 1
    if len(pos) < 2:
        return None
    return tool, pos[:-1], pos[-1]


def parse_sftp_args(args: list[str]) -> Optional[tuple[str, Optional[str]]]:
    """For `sftp`/`psftp [opts] host:path [local_dst]`, return `(remote_spec, local_dst)`."""
    if not args or cmd_name(args[0]) not in ("sftp", "psftp"):
        return None
    pos: list[str] = []
    i = 1
    n = len(args)
    while i < n:
        tok = args[i]
        if tok == "--":
            pos.extend(args[i + 1:])
            break
        if _is_pwsh_splat(tok):
            i += 1
            continue
        if tok in _SFTP_VAL_FLAGS:
            i += 2
            continue
        if tok.startswith("-") and len(tok) > 1:
            i += 1
            continue
        pos.append(tok)
        i += 1
    if not pos:
        return None
    if is_remote_spec(pos[0], transfer_context=True) is None:
        return None
    return pos[0], (pos[1] if len(pos) >= 2 else ".")


def _is_null_sink(target: str) -> bool:
    t = target.strip().lower()
    if t in _NULL_SINKS:
        return True
    return False


def is_truncated_null_sink(target: str, *, allow_truncated: bool = False) -> bool:
    """True when `target` is a null sink, or (when `allow_truncated`) a truncated prefix of one (`…`)."""
    t = target.strip().lower()
    if t in _NULL_SINKS:
        return True
    if allow_truncated and t.endswith("\u2026"):
        pre = t[:-1]
        if not pre:
            return True
        if any(ns.startswith(pre) for ns in _NULL_SINKS):
            return True
        if pre in ("&", "&1", "&2", "2>&", "1>&"):
            return True
    return False


def split_pwsh_csv_arg(tok: str) -> list[str]:
    """Split a PowerShell comma-separated path token (`a,b` or trailing `a,`) into clean items."""
    raw = tok.strip()
    if not raw:
        return []
    if "," not in raw:
        return [raw]
    # Preserve brace expansions like `dir/{a,b}`
    if "{" in raw and "}" in raw:
        return [raw]
    return [p.strip().strip("'\"") for p in raw.split(",") if p.strip().strip("'\"")]


def parse_pwsh_flag_value(rest: list[str], names: Iterable[str]) -> Optional[str]:
    """Extract PowerShell parameter value supporting `-Param val`, `-Param:val`, `-Param=val`,
    and case-insensitive aliases/prefixes listed in `names`."""
    name_set = {n.lower() for n in names}
    for i, t in enumerate(rest):
        tl = t.lower()
        if tl in name_set and i + 1 < len(rest):
            return rest[i + 1]
        for nm in name_set:
            if tl.startswith(nm + ":") or tl.startswith(nm + "="):
                return t[len(nm) + 1:]
    return None


def _local_pipe_write_targets(stage_args: list[str], *, dialect: str = "pwsh") -> list[str]:
    """If a pipeline stage writes stdin to file(s) (`tee`, `Tee-Object`, `Out-File`, `Set-Content`, `Add-Content`),
    return those target paths. PowerShell short aliases `sc`/`ac` are only recognized in non-POSIX dialects."""
    if not stage_args:
        return []
    name = cmd_name(stage_args[0])
    targets: list[str] = []
    if name in ("tee", "tee-object"):
        i = 1
        while i < len(stage_args):
            t = stage_args[i]
            tl = t.lower()
            if t == "--":
                targets.extend(stage_args[i + 1:])
                break
            if tl in ("-filepath", "-literalpath") and i + 1 < len(stage_args):
                targets.append(stage_args[i + 1])
                i += 2
                continue
            if tl.startswith(("-filepath:", "-filepath=", "-literalpath:", "-literalpath=")):
                targets.append(t.split(":", 1)[1] if ":" in t else t.split("=", 1)[1])
                i += 1
                continue
            if tl in ("-variable", "-encoding") or tl in _PS_COMMON_VAL_FLAGS:
                i += 2
                continue
            if t.startswith("-"):
                i += 1
                continue
            targets.append(t)
            i += 1
        return [t for t in targets if not _is_null_sink(t)]
    ps_writers = {"out-file", "set-content", "add-content"}
    if dialect != "posix":
        ps_writers |= {"sc", "ac"}
    if name in ps_writers:
        i = 1
        while i < len(stage_args):
            t = stage_args[i]
            tl = t.lower()
            if tl in ("-filepath", "-path", "-literalpath", "-lp", "-pspath"):
                if i + 1 < len(stage_args):
                    targets.extend(split_pwsh_csv_arg(stage_args[i + 1]))
                i += 2
                continue
            if any(tl.startswith(p) for p in ("-filepath:", "-filepath=", "-path:", "-path=", "-literalpath:", "-literalpath=")):
                sep = ":" if ":" in t else "="
                targets.extend(split_pwsh_csv_arg(t.split(sep, 1)[1]))
                i += 1
                continue
            if tl in ("-encoding", "-width", "-value", "-stream", "-delimiter", "-filter",
                      "-include", "-exclude") or tl in _PS_COMMON_VAL_FLAGS:
                i += 2
                continue
            if t.startswith("-"):
                i += 1
                continue
            targets.extend(split_pwsh_csv_arg(t))
            i += 1
            break  # first positional arg is the path
        return [t for t in targets if not _is_null_sink(t)]
    return []


# ---------------------------------------------------------------------------- heredocs, vars, brace & remote extraction

_HEREDOC_OP_RE = re.compile(r"<<(-?)\s*(['\"]?)([A-Za-z_][A-Za-z0-9_]*)\2")


def _find_heredocs_on_line(line: str) -> list[tuple[str, bool, bool]]:
    """Return `[(delim, strip_tabs, is_quoted)]` for POSIX heredocs opened outside quotes on `line`."""
    out: list[tuple[str, bool, bool]] = []
    quote: Optional[str] = None
    i = 0
    n = len(line)
    while i < n:
        ch = line[i]
        if quote:
            if quote == '"' and ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == quote:
                quote = None
            i += 1
            continue
        if ch == "\\":
            i += 2
            continue
        if ch == "#":
            prv = line[i - 1] if i > 0 else ""
            if not prv or prv.isspace():
                break
        if ch in ("'", '"'):
            quote = ch
            i += 1
            continue
        if ch == "<" and i + 1 < n and line[i + 1] == "<":
            if i + 2 < n and line[i + 2] == "<":
                i += 3
                continue
            m = _HEREDOC_OP_RE.match(line, i)
            if m:
                strip_tabs = m.group(1) == "-"
                q = m.group(2)
                delim = m.group(3)
                # Also handle backslash-escaped delimiter `<<\EOF`
                out.append((delim, strip_tabs, bool(q)))
                i = m.end()
                continue
            if i + 2 < n and line[i + 2] == "\\":
                m2 = re.match(r"<<(-?)\s*\\([A-Za-z_][A-Za-z0-9_]*)", line[i:])
                if m2:
                    out.append((m2.group(2), m2.group(1) == "-", True))
                    i += m2.end()
                    continue
        i += 1
    return out


def _advance_posix_quote(line: str, quote: Optional[str]) -> Optional[str]:
    """Advance POSIX shell quote state (`'`, `\"`, `$'`, or `None`) across one line."""
    i = 0
    n = len(line)
    while i < n:
        c = line[i]
        if quote == "'":
            if c == "'":
                quote = None
            i += 1
            continue
        if quote == "$'":
            if c == "\\" and i + 1 < n:
                i += 2
                continue
            if c == "'":
                quote = None
            i += 1
            continue
        if quote == '"':
            if c == "\\" and i + 1 < n and line[i + 1] in ('"', "\\", "$", "`"):
                i += 2
                continue
            if c == '"':
                quote = None
            i += 1
            continue
        if c == "#" and (i == 0 or line[i - 1].isspace() or line[i - 1] in (";", "|", "&", "{", "(")):
            break
        if c == "\\" and i + 1 < n:
            i += 2
            continue
        if c == "$" and i + 1 < n and line[i + 1] == "'":
            quote = "$'"
            i += 2
            continue
        if c in ("'", '"'):
            quote = c
        i += 1
    return quote


def split_heredocs_and_commands(
    text: str, *, dialect: str = "posix"
) -> list[tuple[str, list[tuple[str, str, bool]]]]:
    """Parse shell script or multiline command into `[(logical_cmd, [(delim, body, is_quoted)])]`.

    - POSIX (`dialect="posix"`): consumes `<< 'EOF'` / `<<EOF` heredoc bodies so body lines are
      NEVER misparsed as shell commands, while returning `(delim, body, is_quoted)` attached to the
      command that opened the heredoc. Keeps multiline quoted strings (e.g. `$PY -c \"\\n...\\n\"`)
      and `\\` line continuations joined into one logical command and skips `#` comment lines.
    - PowerShell (`dialect="pwsh"`): keeps `@'...'@` / `@\"...\"@` here-strings, multiline `@(...)`
      arrays, and multiline single/double-quoted strings (e.g. multiline `ssh host '...'`) joined
      into one logical command, skips `<# ... #>` block comments and `#` comments, and joins `` ` ``
      continuations seamlessly.
    """
    lines = text.splitlines()
    if dialect != "posix":
        out: list[tuple[str, list[tuple[str, str, bool]]]] = []
        in_block_comment = False
        in_hs_q: Optional[str] = None
        quote: Optional[str] = None
        arr_depth = 0
        cont_next = False
        buf: list[str] = []
        for raw_ln in lines:
            s = raw_ln.strip()
            if in_hs_q is not None:
                buf.append(raw_ln)
                if raw_ln.startswith(in_hs_q + "@") and (
                        len(raw_ln) == 2 or raw_ln[2].isspace() or raw_ln[2] in (";", "|", "&", ")", ",", "}", ".")):
                    in_hs_q = None
                continue
            if in_block_comment:
                if "#>" in s:
                    in_block_comment = False
                continue
            if not buf and quote is None and arr_depth == 0 and not cont_next:
                if not s or s.startswith("#"):
                    continue
                if s.startswith("<#"):
                    if "#>" not in s[2:]:
                        in_block_comment = True
                    continue
            if cont_next and buf:
                buf[-1] = buf[-1] + " " + raw_ln.lstrip()
                cont_next = False
            else:
                buf.append(raw_ln)
            # Scan line to update quote / here-string / @(...) state
            j = 0
            q_scan: Optional[str] = quote
            opened_hs: Optional[str] = None
            while j < len(raw_ln):
                c = raw_ln[j]
                if q_scan == "'":
                    if c == "'":
                        if j + 1 < len(raw_ln) and raw_ln[j + 1] == "'":
                            j += 2
                            continue
                        q_scan = None
                    j += 1
                    continue
                if q_scan == '"':
                    if c == "`" and j + 1 < len(raw_ln):
                        j += 2
                        continue
                    if c == '"':
                        if j + 1 < len(raw_ln) and raw_ln[j + 1] == '"':
                            j += 2
                            continue
                        q_scan = None
                    j += 1
                    continue
                if c == "#" and (j == 0 or raw_ln[j - 1].isspace()):
                    break
                if c == "@" and j + 1 < len(raw_ln):
                    if raw_ln[j + 1] in ("'", '"') and raw_ln[j + 2:].strip() == "":
                        opened_hs = raw_ln[j + 1]
                        break
                    if raw_ln[j + 1] == "(":
                        arr_depth += 1
                        j += 2
                        continue
                if arr_depth > 0:
                    if c == "(":
                        arr_depth += 1
                    elif c == ")":
                        arr_depth -= 1
                if c in ("'", '"'):
                    q_scan = c
                j += 1
            quote = q_scan
            if opened_hs is not None:
                in_hs_q = opened_hs
                continue
            if quote is not None or arr_depth > 0:
                continue
            stripped_r = raw_ln.rstrip()
            if stripped_r.endswith("`") and not stripped_r.endswith("``"):
                buf[-1] = buf[-1].rstrip()[:-1].rstrip()
                cont_next = True
                continue
            joined = "\n".join(buf).strip()
            buf.clear()
            if joined:
                out.append((joined, []))
        if buf:
            joined = "\n".join(buf).strip()
            if joined:
                out.append((joined, []))
        return out

    # POSIX shell script / multiline command
    out = []
    idx = 0
    total = len(lines)
    while idx < total:
        raw_ln = lines[idx]
        idx += 1
        s = raw_ln.strip()
        if not s or s.startswith("#"):
            continue
        cmd_line = raw_ln.rstrip()
        quote = _advance_posix_quote(cmd_line, None)
        while idx < total and (
            quote is not None or (cmd_line.endswith("\\") and not cmd_line.endswith("\\\\"))
        ):
            nxt_ln = lines[idx]
            idx += 1
            if quote is not None:
                cmd_line = cmd_line + "\n" + nxt_ln
                quote = _advance_posix_quote(nxt_ln, quote)
            else:
                cmd_line = cmd_line[:-1].rstrip() + " " + nxt_ln.strip()
                quote = _advance_posix_quote(nxt_ln.strip(), None)
        hspecs = _find_heredocs_on_line(cmd_line)
        heredocs: list[tuple[str, str, bool]] = []
        for delim, strip_tabs, is_quoted in hspecs:
            body_lines: list[str] = []
            while idx < total:
                bl = lines[idx]
                idx += 1
                check = bl.lstrip("\t") if strip_tabs else bl
                if check.rstrip("\r") == delim:
                    break
                body_lines.append(bl)
            heredocs.append((delim, "\n".join(body_lines), is_quoted))
        out.append((cmd_line, heredocs))
    return out


def extract_shell_substitutions(text: str, *, dialect: str = "posix") -> list[str]:
    """Extract command substitutions `$(...)` and backtick `` `...` `` outside single quotes."""
    out: list[str] = []
    quote: Optional[str] = None
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if quote == "'":
            if ch == "'":
                quote = None
            i += 1
            continue
        if dialect != "posix" and quote is None and ch == "@":
            hs = _match_pwsh_herestring_open(text, i)
            if hs is not None:
                hq, bs = hs
                _, after = _find_pwsh_herestring_close(text, bs, hq)
                i = after
                continue
        if ch == "\\" and dialect == "posix" and i + 1 < n:
            i += 2
            continue
        if ch == "`" and dialect != "posix" and i + 1 < n:
            i += 2
            continue
        if quote is None and ch == "'":
            quote = "'"
            i += 1
            continue
        if ch == '"':
            quote = None if quote == '"' else '"'
            i += 1
            continue
        if ch == "$" and i + 1 < n and text[i + 1] == "(":
            # Avoid bash arithmetic `$((...))`
            if i + 2 < n and text[i + 2] == "(":
                i += 3
                continue
            depth = 1
            j = i + 2
            inner_q: Optional[str] = None
            while j < n and depth > 0:
                c = text[j]
                if inner_q:
                    if inner_q == '"' and c == "\\" and j + 1 < n:
                        j += 2
                        continue
                    if c == inner_q:
                        inner_q = None
                else:
                    if c in ("'", '"'):
                        inner_q = c
                    elif c == "(":
                        depth += 1
                    elif c == ")":
                        depth -= 1
                j += 1
            if depth == 0:
                inner = text[i + 2:j - 1].strip()
                if inner:
                    out.append(inner)
                i = j
                continue
        if dialect == "posix" and ch == "`":
            j = i + 1
            while j < n:
                if text[j] == "\\" and j + 1 < n:
                    j += 2
                    continue
                if text[j] == "`":
                    break
                j += 1
            if j < n:
                inner = text[i + 1:j].strip()
                if inner:
                    out.append(inner)
                i = j + 1
                continue
        i += 1
    return out


_VAR_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_PS_ASSIGN_RE = re.compile(r"^\$([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.+)$", re.DOTALL)
_PS_FOREACH_RE = re.compile(r"^\s*foreach\s*\(\s*\$([A-Za-z_][A-Za-z0-9_]*)\s+in\s+(.+)\s*\)\s*$", re.IGNORECASE | re.DOTALL)
_POSIX_FOR_RE = re.compile(r"^\s*for\s+([A-Za-z_][A-Za-z0-9_]*)\s+in\s+(.+)$")
_VAR_REF_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::?-([^}]*))?\}|\$([A-Za-z_][A-Za-z0-9_]*)")


def _extract_ps_array_literals(expr: str, env: dict[str, list[str]]) -> Optional[list[str]]:
    """Extract literal string items from `@('a', 'b')` or `$arr` in PowerShell."""
    s = expr.strip()
    if s.startswith("$") and _VAR_NAME_RE.match(s[1:]):
        return list(env.get(s[1:].lower(), [])) or None
    if s.startswith("@(") and s.endswith(")"):
        inner = s[2:-1].strip()
        if not inner:
            return []
        items: list[str] = []
        # Extract quoted or bare comma/newline-separated items
        toks = shell_tokens(inner, dialect="pwsh")
        for t in toks:
            for part in split_pwsh_csv_arg(t):
                if part and not part.startswith("$"):
                    items.append(part)
        return items or None
    return None


def expand_vars_candidates(
    tok: str,
    env: dict[str, list[str]],
    *,
    dialect: str = "pwsh",
    max_expansions: int = 32,
) -> list[str]:
    """Expand known literal shell/PowerShell variables (`$VAR`, `${VAR}`, `${VAR:-def}`) in `tok`.
    Also maps `$HOME` / `${HOME}` to `~` when `HOME` is not explicitly bound in `env`.
    Uses longest-identifier matching (`$VAR_x` looks up `VAR_x`, not `VAR`). Never leaks unbound vars."""
    if not tok or "$" not in tok:
        return [tok]
    has_home_ref = "$HOME" in tok or "${HOME}" in tok or (dialect != "posix" and "$home" in tok.lower())
    if not env and not has_home_ref:
        return [tok]
    results = [tok]
    for _ in range(4):
        next_results: list[str] = []
        changed = False
        for cur in results:
            m = _VAR_REF_RE.search(cur)
            if not m:
                next_results.append(cur)
                continue
            vname = m.group(1) or m.group(3)
            default_val = m.group(2)
            key = vname.lower() if dialect != "posix" else vname
            vals = env.get(key)
            if not vals and (vname == "HOME" or (dialect != "posix" and vname.lower() == "home")):
                vals = ["~"]
            if not vals:
                if default_val is not None:
                    vals = [default_val]
                else:
                    # Leave unbound var untouched and try later refs in string
                    pos = m.end()
                    sub_tail = expand_vars_candidates(cur[pos:], env, dialect=dialect, max_expansions=max_expansions)
                    for st in sub_tail:
                        if st != cur[pos:]:
                            changed = True
                        next_results.append(cur[:pos] + st)
                    continue
            changed = True
            for val in vals:
                if default_val is not None and val == "":
                    next_results.append(cur[:m.start()] + default_val + cur[m.end():])
                next_results.append(cur[:m.start()] + val + cur[m.end():])
                if len(next_results) >= max_expansions:
                    break
            if len(next_results) >= max_expansions:
                break
        # Deduplicate preserving order
        dedup: list[str] = []
        seen: set[str] = set()
        for r in next_results[:max_expansions]:
            if r not in seen:
                seen.add(r)
                dedup.append(r)
        results = dedup or [tok]
        if not changed:
            break
    return results or [tok]


def expand_brace_candidates(path: str, *, max_expansions: int = 32) -> list[str]:
    """Expand bash brace expressions like `/dir/{a.json,b.json}` or `/dir/{,../other}`."""
    m = re.search(r"\{([^{}]*,[^{}]*)\}", path)
    if not m:
        return [path]
    pre = path[:m.start()]
    post = path[m.end():]
    alts = [a.strip() for a in m.group(1).split(",")]
    out: list[str] = []
    for alt in alts:
        for tail in expand_brace_candidates(post, max_expansions=max_expansions):
            out.append(pre + alt + tail)
            if len(out) >= max_expansions:
                return out
    return out


def update_var_env(
    seg_raw: str,
    args: list[str],
    env: dict[str, list[str]],
    *,
    dialect: str = "pwsh",
) -> bool:
    """Update `env` from standalone literal variable assignments or loop headers.
    Returns True if `seg_raw` was purely an assignment/loop header (not an executable command).
    Prefix assignments (`VAR=val cmd ...`) are NOT bound for `cmd`'s own arguments."""
    s = seg_raw.strip()
    if not s:
        return False

    if dialect != "posix":
        # PowerShell `foreach ($f in @('a', 'b'))` or `foreach ($f in $fns)`
        fm = _PS_FOREACH_RE.match(s)
        if fm:
            vname = fm.group(1).lower()
            items = _extract_ps_array_literals(fm.group(2), env)
            if items:
                env[vname] = items[:32]
            return True
        # PowerShell `$var = ...`
        am = _PS_ASSIGN_RE.match(s)
        if am:
            vname = am.group(1).lower()
            rhs = am.group(2).strip()
            # Reject command substitutions / complex expressions except simple strings & arrays
            arr = _extract_ps_array_literals(rhs, env)
            if arr is not None:
                if arr:
                    env[vname] = arr[:32]
                return True
            if rhs.startswith("'") and rhs.endswith("'") and "'" not in rhs[1:-1]:
                env[vname] = [rhs[1:-1]]
                return True
            if rhs.startswith('"') and rhs.endswith('"') and '"' not in rhs[1:-1] and "$(" not in rhs:
                vals = expand_vars_candidates(rhs[1:-1], env, dialect="pwsh")
                if all("$" not in v for v in vals):
                    env[vname] = vals[:8]
                return True
            if rhs.startswith("@'") or rhs.startswith('@"'):
                return True
            # PowerShell `$p = Join-Path $base 'child'`
            jp_toks = shell_tokens(rhs, dialect="pwsh")
            if jp_toks and jp_toks[0].lower() == "join-path":
                jp_pos = _positional_args(jp_toks[1:], {"-path", "-childpath", "-additionalchildpath"})
                jp_p = parse_pwsh_flag_value(jp_toks[1:], ("-path",))
                jp_c = parse_pwsh_flag_value(jp_toks[1:], ("-childpath",))
                parts_jp = [x for x in ([jp_p, jp_c] if (jp_p or jp_c) else jp_pos) if x]
                if len(parts_jp) >= 2:
                    exp0 = expand_vars_candidates(parts_jp[0], env, dialect="pwsh")
                    exp1 = expand_vars_candidates(parts_jp[1], env, dialect="pwsh")
                    joined_vals = [
                        a.rstrip("/\\") + "/" + b.lstrip("/\\")
                        for a in exp0 for b in exp1
                        if "$" not in a and "$" not in b
                    ]
                    if joined_vals:
                        env[vname] = joined_vals[:8]
                return True
            return False
        return False

    # POSIX `for x in a b c`
    pfm = _POSIX_FOR_RE.match(s)
    if pfm:
        vname = pfm.group(1)
        rhs_toks = shell_tokens(pfm.group(2), dialect="posix")
        vals: list[str] = []
        for t in rhs_toks:
            if t in ("do", ";"):
                break
            for exp in expand_vars_candidates(t, env, dialect="posix"):
                vals.append(exp)
        if vals:
            env[vname] = vals[:32]
        return True

    # POSIX standalone `VAR=val` or `export VAR=val` (NOT `VAR=val cmd ...`)
    if not args:
        return False
    check = args[1:] if args[0] in ("export", "local", "readonly", "declare", "typeset") else args
    if check and all(_ENV_ASSIGN_RE.match(t) for t in check):
        for t in check:
            k, v = t.split("=", 1)
            if "$(" in v or "`" in v:
                continue
            vals = expand_vars_candidates(v, env, dialect="posix")
            env[k] = vals[:8]
        return True
    return False


_DIRECT_REMOTE_TOOLS = frozenset({"ssh", "scp", "rsync", "sftp", "plink", "pscp", "psftp", "sshfs", "mosh", "autossh"})
_GIT_REMOTE_SUBCMDS = frozenset({"clone", "fetch", "pull", "push", "ls-remote"})


def extract_remote_invocations(
    cmd: str,
    *,
    dialect: str = "pwsh",
    cmd_truncated: bool = False,
    var_env: Optional[dict[str, list[str]]] = None,
    depth: int = 0,
) -> list[dict[str, Any]]:
    """Structured extractor for remote host invocations in a shell/PowerShell command.

    Returns a list of dicts:
      `{"tool": str, "hosts": list[str], "requires_remote": bool, "truncated_tail": bool, "segment": str}`
    Only triggers on actual remote-capable commands (`ssh`, `scp`, `rsync`, `sftp`, `plink`, `pscp`,
    `psftp`, `sshfs`, `mosh`, `autossh`, `git clone/fetch/pull/push` with remote spec, PowerShell
    remoting cmdlets, `Start-Process ssh`, and nested hops inside `ssh host '...'` or `sh -c`/`bash -c`).
    """
    if depth > 4 or not cmd.strip():
        return []
    env: dict[str, list[str]] = {k: list(v) for k, v in (var_env or {}).items()}
    out: list[dict[str, Any]] = []
    segs = split_segments(cmd, split_pipe=True, dialect=dialect)

    for seg_idx, seg in enumerate(segs):
        is_last_seg = (seg_idx == len(segs) - 1) and cmd_truncated
        # Also inspect `$(...)` / backtick command substitutions inside the segment
        for sub in extract_shell_substitutions(seg, dialect=dialect):
            out.extend(extract_remote_invocations(
                sub, dialect=dialect, cmd_truncated=False, var_env=env, depth=depth + 1,
            ))
        toks = shell_tokens(seg, dialect=dialect)
        args, _ = split_redirections(toks)
        if dialect != "posix" and args and args[0] == "&":
            args = args[1:]
        if update_var_env(seg, args, env, dialect=dialect):
            continue
        args = strip_command_wrappers(args)
        if not args:
            continue
        # Resolve `& $ssh ...` where `$ssh` was bound to a launcher name
        first_cands = expand_vars_candidates(args[0], env, dialect=dialect) if args[0].startswith("$") else [args[0]]
        cn = cmd_name(first_cands[0])

        # Unwrap nested shells (`sh -c`, `bash -c`, `pwsh -Command`)
        if cn in ("sh", "bash", "zsh", "dash", "ksh"):
            for idx, t in enumerate(args[1:], 1):
                if t == "--":
                    break
                if (t == "-c" or (t.startswith("-") and not t.startswith("--") and "c" in t[1:])) and idx + 1 < len(args):
                    out.extend(extract_remote_invocations(
                        args[idx + 1], dialect="posix", cmd_truncated=is_last_seg, var_env=None, depth=depth + 1,
                    ))
                    break
            continue
        if cn in ("pwsh", "powershell"):
            for idx, t in enumerate(args[1:], 1):
                if t.lower() in ("-command", "-c") and idx + 1 < len(args):
                    out.extend(extract_remote_invocations(
                        args[idx + 1], dialect="pwsh", cmd_truncated=is_last_seg, var_env=env, depth=depth + 1,
                    ))
                    break
            continue

        # PowerShell `Start-Process ssh -ArgumentList ...`
        if dialect != "posix" and cn in ("start-process", "saps", "start"):
            fp = parse_pwsh_flag_value(args[1:], ("-filepath",)) or next(
                (a for a in args[1:] if not a.startswith("-")), ""
            )
            if cmd_name(fp) in _DIRECT_REMOTE_TOOLS:
                arg_list = parse_pwsh_flag_value(args[1:], ("-argumentlist", "-args")) or ""
                sub_cmd = f"{fp} {arg_list}".strip()
                out.extend(extract_remote_invocations(
                    sub_cmd, dialect="pwsh", cmd_truncated=is_last_seg, var_env=env, depth=depth + 1,
                ))
            continue

        # PowerShell remoting (`Invoke-Command`, `New-PSSession`, `Enter-PSSession`, `Copy-Item -ToSession/-FromSession`)
        if dialect != "posix" and cn in ("invoke-command", "icm", "new-pssession", "nsn", "enter-pssession", "etsn"):
            host_val = parse_pwsh_flag_value(args[1:], ("-computername", "-hostname", "-cn"))
            if host_val:
                hosts_found: list[str] = []
                unresolved_h = False
                for raw_h in split_pwsh_csv_arg(host_val):
                    for cand in expand_vars_candidates(raw_h, env, dialect=dialect):
                        if not cand:
                            continue
                        if "$" in cand:
                            unresolved_h = True
                        else:
                            hosts_found.append(cand)
                out.append({
                    "tool": cn,
                    "hosts": hosts_found,
                    "requires_remote": True,
                    "unresolved_host": unresolved_h,
                    "truncated_tail": is_last_seg,
                    "segment": seg,
                })
            continue
        if dialect != "posix" and cn in ("copy-item", "cpi", "copy"):
            if any(a.lower() in ("-tosession", "-fromsession") or a.lower().startswith(("-tosession:", "-fromsession:"))
                   for a in args[1:]):
                out.append({
                    "tool": "copy-item-session",
                    "hosts": [],
                    "requires_remote": True,
                    "truncated_tail": is_last_seg,
                    "segment": seg,
                })
            continue

        # `git clone/fetch/pull/push` with SSH remote (`host:repo` or `ssh://host/repo`)
        if cn == "git":
            j = 1
            while j < len(args):
                if args[j] in ("-C", "-c", "--git-dir", "--work-tree"):
                    j += 2
                elif args[j].startswith("-"):
                    j += 1
                else:
                    break
            if j < len(args) and args[j] in _GIT_REMOTE_SUBCMDS:
                git_hosts: list[str] = []
                for a in args[j + 1:]:
                    if a.startswith("-"):
                        continue
                    rs = is_remote_spec(a, transfer_context=True)
                    if rs is not None:
                        git_hosts.append(rs[0])
                if git_hosts:
                    out.append({
                        "tool": "git",
                        "hosts": git_hosts,
                        "requires_remote": True,
                        "truncated_tail": is_last_seg,
                        "segment": seg,
                    })
            continue

        # `ssh` / `plink` / `mosh` / `autossh`
        if cn in ("ssh", "plink", "mosh", "autossh"):
            # Skip non-connecting info flags
            if any(a in ("-V", "-G", "-Q") for a in args[1:]):
                continue
            has_custom_cfg = any(
                a == "-F" or (a.startswith("-F") and len(a) > 2)
                for a in args[1:]
            )
            extra_hosts = extract_ssh_option_hosts(args)
            info = unwrap_ssh(args)
            found_hosts: list[str] = []
            unresolved_h = False
            if info is not None and info[0]:
                for cand in expand_vars_candidates(info[0], env, dialect=dialect):
                    if not cand:
                        continue
                    if "$" in cand:
                        unresolved_h = True
                    else:
                        found_hosts.append(cand)
            found_hosts.extend(extra_hosts)
            out.append({
                "tool": cn,
                "hosts": found_hosts,
                "requires_remote": True,
                "unresolved_host": unresolved_h,
                "custom_ssh_config": has_custom_cfg,
                "truncated_tail": is_last_seg,
                "segment": seg,
            })
            # Recurse into remote command to catch nested hops (`ssh allowed 'ssh evil ...'`)
            if info is not None and info[1]:
                out.extend(extract_remote_invocations(
                    info[1], dialect="posix", cmd_truncated=is_last_seg, var_env=None, depth=depth + 1,
                ))
            continue

        # `scp` / `pscp` / `rsync` / `sftp` / `psftp` / `sshfs`
        if cn in ("scp", "pscp", "rsync", "sftp", "psftp", "sshfs"):
            has_custom_cfg = cn in ("scp", "sftp") and any(
                a == "-F" or (a.startswith("-F") and len(a) > 2)
                for a in args[1:]
            )
            found_hosts = extract_ssh_option_hosts(args)
            unresolved_h = False
            val_flags = (
                _SCP_VAL_FLAGS if cn in ("scp", "pscp")
                else _RSYNC_VAL_FLAGS if cn == "rsync"
                else _SFTP_VAL_FLAGS
            )
            pos: list[str] = []
            i = 1
            while i < len(args):
                tok = args[i]
                if tok == "--":
                    pos.extend(args[i + 1:])
                    break
                if _is_pwsh_splat(tok):
                    i += 1
                    continue
                if tok in val_flags:
                    i += 2
                    continue
                if tok.startswith("--") and "=" in tok:
                    i += 1
                    continue
                if tok.startswith("-") and len(tok) > 1:
                    i += 1
                    continue
                pos.append(tok)
                i += 1
            for p in pos:
                for cand in expand_vars_candidates(p, env, dialect=dialect):
                    rs = is_remote_spec(cand, transfer_context=True)
                    if rs is not None and rs[0]:
                        if "$" in rs[0]:
                            unresolved_h = True
                        else:
                            found_hosts.append(rs[0])
                    elif ":" in cand and not _WIN_DRIVE_RE.match(cand) and not cand.startswith(("/", ".", "~", "\u2026")):
                        host_before_colon = cand.split(":", 1)[0]
                        if "$" in host_before_colon:
                            unresolved_h = True
                    elif cn in ("sftp", "psftp") and p is pos[0] and not _WIN_DRIVE_RE.match(cand) and not cand.startswith(("/", ".", "\u2026")) and "/" not in cand and "\\" not in cand:
                        if "$" in cand:
                            unresolved_h = True
                        else:
                            # `sftp host` without `:path`
                            found_hosts.append(_strip_ssh_url_host(cand))
            out.append({
                "tool": cn,
                "hosts": found_hosts,
                "requires_remote": cn != "rsync" or bool(found_hosts) or unresolved_h,
                "unresolved_host": unresolved_h,
                "custom_ssh_config": has_custom_cfg,
                "truncated_tail": is_last_seg,
                "segment": seg,
            })
            continue

    return out


# ---------------------------------------------------------------------------- rules schema & loading

@dataclass(frozen=True)
class TestSetRule:
    patterns: tuple[re.Pattern[str], ...] = ()
    raw_patterns: tuple[str, ...] = ()
    ledger: Optional[str] = None
    allow_token: str = "TEST-SET-ALLOWED"
    command_patterns: tuple[re.Pattern[str], ...] = ()
    raw_command_patterns: tuple[str, ...] = ()


@dataclass(frozen=True)
class NoBulkPullRule:
    allowed_ext: tuple[str, ...] = ()
    blocked_ext: tuple[str, ...] = ()
    max_bytes: Optional[int] = None


@dataclass(frozen=True)
class AppendOnlyRule:
    name: str
    lock_hint: str


@dataclass(frozen=True)
class ValidatedRules:
    test_set: Optional[TestSetRule] = None
    no_bulk_pull: Optional[NoBulkPullRule] = None
    append_only: tuple[AppendOnlyRule, ...] = ()

    @property
    def active_names(self) -> tuple[str, ...]:
        names: list[str] = []
        if self.test_set is not None:
            names.append("test_set")
        if self.no_bulk_pull is not None:
            names.append("no_bulk_pull")
        if self.append_only:
            names.append("append_only")
        return tuple(names)


@dataclass(frozen=True)
class RulesLoadResult:
    path: Optional[Path] = None
    explicit: bool = False
    rules: Optional[ValidatedRules] = None
    error: Optional[str] = None
    sha256: Optional[str] = None

    @property
    def active_names(self) -> tuple[str, ...]:
        return self.rules.active_names if self.rules else ()

    @property
    def ok(self) -> Optional[bool]:
        if self.path is None:
            return None
        return self.error is None


def resolve_rules_path(
    configured: Optional[Path | str], workspace_dir: Optional[Path | str]
) -> tuple[Optional[Path], bool]:
    """Return `(path_or_none, explicit)`. `explicit=True` when set via `ZTC_WF_RULES_FILE`."""
    if configured is not None and str(configured).strip():
        raw = str(configured).strip()
        if raw.lower() not in {"off", "none", "-"}:
            return Path(raw).expanduser(), True
    if workspace_dir is not None and str(workspace_dir).strip():
        candidate = Path(str(workspace_dir).strip()) / ".workfusion" / "rules.json"
        if candidate.exists():
            return candidate, False
    return None, False


def _compile_regex_list(
    raw: Any, field_name: str
) -> tuple[list[re.Pattern[str]], list[str], Optional[str]]:
    if not isinstance(raw, list):
        return [], [], f"{field_name} must be a list of regex strings"
    compiled: list[re.Pattern[str]] = []
    raw_strs: list[str] = []
    for idx, p in enumerate(raw):
        if not isinstance(p, str) or not p.strip():
            return [], [], f"{field_name}[{idx}] must be a non-empty string"
        try:
            compiled.append(re.compile(p, re.IGNORECASE))
        except (re.error, OverflowError, ValueError) as exc:
            return [], [], f"{field_name}[{idx}] invalid regex ({exc})"
        raw_strs.append(p)
    return compiled, raw_strs, None


def _validate_rules_dict(data: Any) -> tuple[Optional[ValidatedRules], Optional[str]]:
    if not isinstance(data, dict):
        return None, "rules file root must be a JSON object"
    unknown = sorted(k for k in data if not str(k).startswith("$") and k not in _ALLOWED_TOP_KEYS)
    if unknown:
        return None, f"unknown top-level key(s): {', '.join(unknown)}"

    ts_rule: Optional[TestSetRule] = None
    raw_ts = data.get("test_set")
    if raw_ts is not None:
        if not isinstance(raw_ts, dict):
            return None, "test_set must be an object"
        compiled: list[re.Pattern[str]] = []
        raw_strs: list[str] = []
        if "patterns" in raw_ts and raw_ts["patterns"] is not None:
            compiled, raw_strs, err = _compile_regex_list(raw_ts["patterns"], "test_set.patterns")
            if err:
                return None, err
        compiled_cmd: list[re.Pattern[str]] = []
        raw_cmd_strs: list[str] = []
        if "command_patterns" in raw_ts and raw_ts["command_patterns"] is not None:
            compiled_cmd, raw_cmd_strs, err = _compile_regex_list(
                raw_ts["command_patterns"], "test_set.command_patterns"
            )
            if err:
                return None, err
        if not compiled and not compiled_cmd:
            return None, "test_set must specify a non-empty patterns and/or command_patterns list"
        raw_ledger = raw_ts.get("ledger")
        ledger: Optional[str] = None
        if raw_ledger is not None:
            if not isinstance(raw_ledger, str):
                return None, "test_set.ledger must be a string"
            ledger = raw_ledger.strip() or None
        raw_token = raw_ts.get("allow_token", "TEST-SET-ALLOWED")
        if not isinstance(raw_token, str) or not raw_token.strip():
            return None, "test_set.allow_token must be a non-empty string"
        ts_rule = TestSetRule(
            patterns=tuple(compiled),
            raw_patterns=tuple(raw_strs),
            ledger=ledger,
            allow_token=raw_token.strip(),
            command_patterns=tuple(compiled_cmd),
            raw_command_patterns=tuple(raw_cmd_strs),
        )

    bp_rule: Optional[NoBulkPullRule] = None
    raw_bp = data.get("no_bulk_pull")
    if raw_bp is not None:
        if not isinstance(raw_bp, dict):
            return None, "no_bulk_pull must be an object"
        exts: list[str] = []
        if "allowed_ext" in raw_bp and raw_bp["allowed_ext"] is not None:
            raw_exts = raw_bp["allowed_ext"]
            if not isinstance(raw_exts, list):
                return None, "no_bulk_pull.allowed_ext must be a list of extension strings"
            for idx, e in enumerate(raw_exts):
                if not isinstance(e, str) or not e.strip():
                    return None, f"no_bulk_pull.allowed_ext[{idx}] must be a non-empty string"
                cleaned = e.strip().lower()
                if not cleaned.startswith("."):
                    cleaned = "." + cleaned
                exts.append(cleaned)
        blocked_exts: list[str] = []
        if "blocked_ext" in raw_bp and raw_bp["blocked_ext"] is not None:
            raw_bexts = raw_bp["blocked_ext"]
            if not isinstance(raw_bexts, list):
                return None, "no_bulk_pull.blocked_ext must be a list of extension strings"
            for idx, e in enumerate(raw_bexts):
                if not isinstance(e, str) or not e.strip():
                    return None, f"no_bulk_pull.blocked_ext[{idx}] must be a non-empty string"
                cleaned = e.strip().lower()
                if not cleaned.startswith("."):
                    cleaned = "." + cleaned
                blocked_exts.append(cleaned)
        max_bytes: Optional[int] = None
        if "max_bytes" in raw_bp and raw_bp["max_bytes"] is not None:
            mb = raw_bp["max_bytes"]
            if isinstance(mb, bool) or not isinstance(mb, int) or mb <= 0:
                return None, "no_bulk_pull.max_bytes must be a positive integer"
            max_bytes = mb
        if not exts and not blocked_exts and max_bytes is None:
            return None, "no_bulk_pull must specify allowed_ext, blocked_ext, and/or max_bytes"
        if max_bytes is None:
            max_bytes = DEFAULT_BULK_PULL_MAX_BYTES
        bp_rule = NoBulkPullRule(allowed_ext=tuple(exts), blocked_ext=tuple(blocked_exts), max_bytes=max_bytes)

    ao_rules: list[AppendOnlyRule] = []
    raw_ao = data.get("append_only")
    if raw_ao is not None:
        if not isinstance(raw_ao, list):
            return None, "append_only must be a list of {name, lock_hint} objects"
        for idx, entry in enumerate(raw_ao):
            if not isinstance(entry, dict):
                return None, f"append_only[{idx}] must be an object"
            name = entry.get("name")
            lock_hint = entry.get("lock_hint")
            if not isinstance(name, str) or not name.strip():
                return None, f"append_only[{idx}].name must be a non-empty string"
            if not isinstance(lock_hint, str) or not lock_hint.strip():
                return None, f"append_only[{idx}].lock_hint must be a non-empty string"
            ao_rules.append(AppendOnlyRule(name=name.strip(), lock_hint=lock_hint.strip()))

    return ValidatedRules(test_set=ts_rule, no_bulk_pull=bp_rule, append_only=tuple(ao_rules)), None


def _decode_rules_bytes(raw: bytes) -> str:
    """Decode rules JSON bytes tolerating UTF-8 BOM and UTF-16 BOM (PowerShell `>` default)."""
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16")
    return raw.decode("utf-8-sig")


def load_rules(
    configured: Optional[Path | str] = None, workspace_dir: Optional[Path | str] = None
) -> RulesLoadResult:
    """Resolve, read, and validate the rules file. Never raises."""
    path: Optional[Path] = None
    explicit = False
    sha256_hex: Optional[str] = None
    try:
        path, explicit = resolve_rules_path(configured, workspace_dir)
        if path is None:
            return RulesLoadResult()
        raw_bytes = path.read_bytes()
        sha256_hex = hashlib.sha256(raw_bytes).hexdigest()
        raw_text = _decode_rules_bytes(raw_bytes)
    except Exception as exc:  # noqa: BLE001
        return RulesLoadResult(path=path, explicit=explicit, error=f"cannot read rules file: {exc}")
    try:
        data = json.loads(raw_text)
    except Exception as exc:  # noqa: BLE001 - also catches RecursionError on deeply nested JSON
        return RulesLoadResult(path=path, explicit=explicit, error=f"invalid JSON: {exc}", sha256=sha256_hex)
    try:
        rules, err = _validate_rules_dict(data)
    except Exception as exc:  # noqa: BLE001
        return RulesLoadResult(path=path, explicit=explicit, error=f"validation failed: {exc}", sha256=sha256_hex)
    if err:
        return RulesLoadResult(path=path, explicit=explicit, error=err, sha256=sha256_hex)
    return RulesLoadResult(path=path, explicit=explicit, rules=rules, sha256=sha256_hex)


# ---------------------------------------------------------------------------- rule evaluation

def _path_candidates_from_text(text: str) -> list[str]:
    """Extract normalized-slash path candidates from a shell command or script line."""
    cands: list[str] = []
    seen: set[str] = set()

    def add(raw: str) -> None:
        s = _norm_slash(raw.strip().strip("'\"`(),;"))
        if not s:
            return
        rs = is_remote_spec(s)
        if rs is not None and rs[1]:
            if rs[1] not in seen:
                seen.add(rs[1])
                cands.append(rs[1])
        if "=" in s and not s.startswith(("/", "~/", "./", "../")) and not _WIN_DRIVE_RE.match(s):
            rhs = s.split("=", 1)[1].strip("'\"`")
            if rhs:
                add(rhs)
        if s not in seen:
            seen.add(s)
            cands.append(s)

    for tok in shell_tokens(text):
        add(tok)
    for m in _PATHISH_RE.findall(text):
        add(m)
    return cands


def _command_candidates(cmd: str, *, dialect: str = "pwsh") -> list[str]:
    """Return the raw command string plus any unwrapped `ssh <host> <remote_cmd>` bodies."""
    cands = [cmd]
    seen = {cmd}
    for seg in split_segments(cmd, split_pipe=True, dialect=dialect):
        tokens = shell_tokens(seg, dialect=dialect)
        args, _ = split_redirections(tokens)
        if dialect != "posix" and args and args[0] == "&":
            args = args[1:]
        args_clean = strip_command_wrappers(args)
        ssh_info = unwrap_ssh(args_clean)
        if ssh_info is not None:
            _, remote_cmd = ssh_info
            if remote_cmd and remote_cmd not in seen:
                seen.add(remote_cmd)
                cands.append(remote_cmd)
    return cands


def _is_shell_script_source(spath: str, text: str) -> bool:
    ext = Path(spath).suffix.lower()
    if ext in _NON_SHELL_SCRIPT_EXTS:
        return False
    first_line = text.split("\n", 1)[0]
    if first_line.startswith("#!") and _NON_SHELL_SHEBANG_RE.search(first_line):
        return False
    return True


def _matches_any(cands: Iterable[str], patterns: tuple[re.Pattern[str], ...]) -> bool:
    for c in cands:
        for pat in patterns:
            if pat.search(c):
                return True
    return False


def _strip_rel_prefix(p: str) -> str:
    return re.sub(r"^(?:\.{1,2}/)+", "", p)


def _ledger_targets(ledger: str, workspace_dir: Optional[str]) -> list[str]:
    norm_ledger = _norm_slash(ledger).strip().rstrip("/").lower()
    if not norm_ledger:
        return []
    targets = [norm_ledger]
    if workspace_dir and not norm_ledger.startswith(("/", "~/")) and not _WIN_DRIVE_RE.match(norm_ledger):
        ws_norm = _norm_slash(str(workspace_dir)).rstrip("/").lower()
        rel = _strip_rel_prefix(norm_ledger)
        if rel:
            targets.append(f"{ws_norm}/{rel}")
    return targets


def _matches_ledger(path_or_text: str, ledger: str, workspace_dir: Optional[str]) -> bool:
    norm_text = _norm_slash(path_or_text).lower()
    for t in _ledger_targets(ledger, workspace_dir):
        if re.search(rf"(?<![\w.\-]){re.escape(t)}(?![\w.\-])", norm_text):
            return True
    return False


def _command_writes_ledger(cmd: str, ledger: str, workspace_dir: Optional[str], *, dialect: str = "pwsh") -> bool:
    """Destination-aware check that `cmd` actually writes to `ledger` (not a read/cp-from/scp-pull)."""
    targets = _ledger_targets(ledger, workspace_dir)
    if not targets:
        return False
    for seg in split_segments(cmd, split_pipe=True, dialect=dialect):
        tokens = shell_tokens(seg, dialect=dialect)
        args, redirs = split_redirections(tokens)
        args_clean = strip_command_wrappers(args)
        ssh_info = unwrap_ssh(args_clean) if dialect != "posix" else None
        if ssh_info is not None:
            if any(any(_target_is_name(tgt, t) for t in targets) for _, tgt in redirs):
                return True
            _, remote_cmd = ssh_info
            if remote_cmd and any(
                    _shell_writes_name(remote_cmd, t, dialect="posix", allow_bare_dir_copy=False)
                    for t in targets):
                return True
            continue
        tr = parse_transfer_args(args_clean)
        if tr is not None:
            _, srcs, dst = tr
            # Only destination matters (scp host:LEDGER.md . is a read unless pushing onto ledger)
            if any(_target_is_name(dst, t) or _remote_dir_target_gets_name(dst, srcs, t, allow_bare=False)
                   for t in targets):
                if is_remote_spec(dst) is None and any(is_remote_spec(s) is not None for s in srcs):
                    continue
                return True
            continue
        if any(_segment_writes_name(seg, t, dialect=dialect, allow_bare_dir_copy=False) for t in targets):
            return True
    return False


def _brief_has_allow_token(brief_text: str, allow_token: str) -> bool:
    if not brief_text or not allow_token:
        return False
    return allow_token in brief_text


def _check_test_set(
    rule: TestSetRule,
    commands: list[str],
    tool_paths: list[tuple[str, str]],
    writes: list[str],
    scripts: dict[str, str],
    brief_text: str,
    workspace_dir: Optional[str],
) -> list[str]:
    hits: list[str] = []
    if rule.patterns:
        for tool_name, p in tool_paths:
            cands = [_norm_slash(p)]
            if _matches_any(cands, rule.patterns):
                hits.append(f"{tool_name}: {p}")
    for cmd in commands:
        matched = bool(rule.patterns) and _matches_any(_path_candidates_from_text(cmd), rule.patterns)
        if not matched and rule.command_patterns:
            matched = _matches_any(_command_candidates(cmd), rule.command_patterns)
        if matched:
            hits.append(cmd)
    for spath, text in scripts.items():
        sbase = _basename(spath)
        ext = Path(spath).suffix.lower()
        is_shell_script = _is_shell_script_source(spath, text)
        sdialect = "pwsh" if ext in (".ps1", ".psm1", ".bat", ".cmd") else "posix"
        for ln in text.splitlines():
            stripped = ln.lstrip()
            if not stripped or stripped.startswith("#"):
                continue
            matched = bool(rule.patterns) and _matches_any(_path_candidates_from_text(ln), rule.patterns)
            if not matched and rule.command_patterns:
                line_cands = _command_candidates(ln, dialect=sdialect) if is_shell_script else (ln,)
                matched = _matches_any(line_cands, rule.command_patterns)
            if matched:
                hits.append(f"[script {sbase}] {stripped}")
    if not hits:
        return []
    first = _one_line(hits[0], 130)
    if not _brief_has_allow_token(brief_text, rule.allow_token):
        return [f"test-set path touched ({len(hits)}x), e.g.: {first}"]
    if rule.ledger:
        ledger_written = any(_matches_ledger(w, rule.ledger, workspace_dir) for w in writes)
        if not ledger_written:
            ledger_written = any(
                _command_writes_ledger(cmd, rule.ledger, workspace_dir, dialect="pwsh")
                for cmd in commands
            )
        if not ledger_written:
            for spath, text in scripts.items():
                sdialect = "pwsh" if Path(spath).suffix.lower() in (".ps1", ".psm1", ".bat", ".cmd") else "posix"
                for ln in text.splitlines():
                    if ln.lstrip().startswith("#"):
                        continue
                    if _command_writes_ledger(ln, rule.ledger, workspace_dir, dialect=sdialect):
                        ledger_written = True
                        break
                    # Python script opening ledger directly with write/append mode
                    if _matches_ledger(ln, rule.ledger, workspace_dir) and _PY_OPEN_WRITE_RE.search(ln):
                        ledger_written = True
                        break
                if ledger_written:
                    break
        if not ledger_written:
            return [f"test-set used but no ledger entry written ({rule.ledger}), e.g.: {first}"]
    return []


def _all_suffixes_lower(name: str) -> list[str]:
    """Return every dot-suffix component in `name` (e.g. `a.pth.tar.gz` -> `['.pth', '.tar', '.gz']`)."""
    base = _basename(name).lower()
    if not base or "." not in base:
        return []
    # Drop leading dot for dotfiles like `.gitignore`
    if base.startswith("."):
        base = base[1:]
    if "." not in base:
        return []
    return [m.group(0).lower() for m in _COMPOUND_EXT_SPLIT_RE.finditer(base)]


def _is_blocked_pull_ext(remote_path: str, rule: NoBulkPullRule) -> bool:
    """Extension policy:
      - Always block data/weights/media/archives (`rule.blocked_ext` or `DEFAULT_BULK_PULL_BLOCKED_EXT`)
        on ANY dot-suffix (catching `.tar.gz`, `.pt.bak`, `.json.gz`, TensorFlow `.ckpt-1000.data-*`),
        unless explicitly overridden in `rule.allowed_ext`.
      - When `rule.allowed_ext` is configured without explicit `rule.blocked_ext`, preserve allowlist
        semantics: any final extension outside `rule.allowed_ext ∪ DEFAULT_BULK_PULL_ALLOWED_EXT`
        (e.g. `.mdb`, `.bag`, `.nc`, `.keras`, `.joblib`, `.dat`, `.xyz`) is blocked, while
        standard text/readout types (`.diff`, `.patch`, `.sentinel`, `.pdf`, `MD5SUMS`) remain allowed."""
    p = _norm_slash(remote_path).strip().rstrip("/")
    if not p:
        return False
    # Truncated source path (`…`) with no blocked suffix yet in visible prefix -> inconclusive, not blocked
    is_trunc_src = p.endswith("\u2026")
    if is_trunc_src:
        p = p[:-1]
        if not p:
            return False
    low = _basename(p).lower()
    if not low:
        return False
    blocked = set(rule.blocked_ext) if rule.blocked_ext else set(DEFAULT_BULK_PULL_BLOCKED_EXT)
    allowed_override = set(rule.allowed_ext)
    # Explicit allowed_ext overrides default blocked_ext (only when final suffix is not a blocked wrapper)
    if allowed_override and any(low.endswith(ext) for ext in allowed_override):
        sufs = _all_suffixes_lower(low)
        if not (sufs and sufs[-1] in blocked and sufs[-1] not in allowed_override):
            return False
    if _TF_CKPT_RE.search(low) and (".ckpt" in blocked or not rule.blocked_ext):
        return True
    sufs = _all_suffixes_lower(low)
    for suf in sufs:
        if suf in blocked and suf not in allowed_override:
            return True
    # Preserve allowlist semantics for unlisted extensions (unless truncated mid-filename or extensionless text)
    if not is_trunc_src and rule.allowed_ext and not rule.blocked_ext:
        effective_allowed = allowed_override | set(DEFAULT_BULK_PULL_ALLOWED_EXT)
        if sufs:
            if sufs[-1] not in effective_allowed:
                return True
        elif low not in _ALLOWED_EXTENSIONLESS_PULL_NAMES and not any(c in low for c in ("*", "?", "[")):
            return True
    return False


def _has_blocked_magic_bytes(path: Path) -> bool:
    """Inspect leading 512 bytes of an existing local file to catch renamed binary/archive/weight/media blobs."""
    try:
        with path.open("rb") as fh:
            head = fh.read(512)
    except OSError:
        return False
    if not head:
        return False
    for magic in _BLOCKED_MAGIC_PREFIXES:
        if head.startswith(magic):
            return True
    # POSIX tar archive (`ustar` at offset 257)
    if len(head) >= 262 and head[257:262] == b"ustar":
        return True
    # MP4 / MOV ISO Base Media (`....ftyp`)
    if len(head) >= 8 and head[4:8] == b"ftyp":
        return True
    # Python pickle protocol 2..5 (`\x80\x02` .. `\x80\x05`)
    if len(head) >= 2 and head[0] == 0x80 and head[1] in (2, 3, 4, 5):
        return True
    # Safetensors binary format (`<8-byte LE uint64 header_len>{"..."` with dtype/data_offsets)
    if len(head) >= 24 and head[8:10] == b'{"' and (b'"dtype"' in head or b'"data_offsets"' in head):
        return True
    return False


def _has_allowed_ext(remote_path: str, allowed_ext: tuple[str, ...]) -> bool:
    """Backward-compatible wrapper checking whether `remote_path` passes `NoBulkPullRule(allowed_ext=...)`."""
    return not _is_blocked_pull_ext(remote_path, NoBulkPullRule(allowed_ext=allowed_ext))


def _cat_remote_sources(remote_cmd: str) -> list[str]:
    """Extract remote file path args if `remote_cmd` streams remote files to stdout
    (`cat`, `zcat`, `bzcat`, `xzcat`, `head`, `tail`, `base64`, `gzip -c`, `dd if=`, `tar c*` to stdout)."""
    out: list[str] = []
    for seg in split_segments(remote_cmd, split_pipe=True, dialect="posix"):
        args, _ = split_redirections(shell_tokens(seg, dialect="posix"))
        args = strip_command_wrappers(args)
        if not args:
            continue
        cn = cmd_name(args[0])
        if cn in ("cat", "zcat", "bzcat", "xzcat", "base64", "head", "tail"):
            val_f = {"-n", "-c", "--lines", "--bytes"} if cn in ("head", "tail") else {"-w", "--wrap"} if cn == "base64" else set()
            i = 1
            while i < len(args):
                t = args[i]
                if t == "--":
                    out.extend(a for a in args[i + 1:] if a != "-")
                    break
                if t in val_f:
                    i += 2
                    continue
                if t.startswith("-") and t != "-":
                    i += 1
                    continue
                if t != "-":
                    out.append(t)
                i += 1
        elif cn in ("gzip", "bzip2", "xz", "zstd"):
            if any(t in ("-c", "--stdout", "--to-stdout") for t in args[1:]):
                for t in args[1:]:
                    if not t.startswith("-") and t != "-":
                        out.append(t)
        elif cn == "dd":
            for t in args[1:]:
                if t.startswith("if=") and len(t) > 3:
                    out.append(t[3:])
        elif cn == "tar":
            is_create = any(
                a in ("-c", "--create") or (a.startswith("-") and not a.startswith("--") and "c" in a[1:])
                for a in args[1:]
            ) or (len(args) >= 2 and not args[1].startswith("-") and "c" in args[1])
            if is_create:
                # `tar cf - dir` streams an archive to stdout
                out.append("stdout.tar")
        elif cn == "zip":
            if "-" in args[1:]:
                out.append("stdout.zip")
    return out


def _bounded_dir_size(root: Path, limit_bytes: int) -> int:
    """Sum file bytes under `root`, stopping early once `limit_bytes` or file cap is exceeded."""
    total = 0
    seen = 0
    try:
        for dirpath, _, filenames in os.walk(root):
            for fn in filenames:
                seen += 1
                if seen > _MAX_RECURSIVE_STAT_FILES:
                    return total
                try:
                    total += os.path.getsize(os.path.join(dirpath, fn))
                except OSError:
                    continue
                if total > limit_bytes:
                    return total
    except OSError:
        return total
    return total


def _walk_bounded_files(root: Path, max_files: int = _MAX_RECURSIVE_STAT_FILES) -> list[Path]:
    out: list[Path] = []
    try:
        for dirpath, _, filenames in os.walk(root):
            for fn in filenames:
                out.append(Path(dirpath) / fn)
                if len(out) >= max_files:
                    return out
    except OSError:
        return out
    return out


def _has_recursive_flag(args: list[str]) -> bool:
    for t in args[1:]:
        if t == "--":
            break
        if t in _RECURSIVE_FLAGS:
            return True
        if t.startswith("-") and not t.startswith("--") and any(c in t[1:] for c in ("r", "R", "a")):
            return True
    return False


def _resolve_local_files(dst: str, src_paths: list[str], cwd: Optional[Path]) -> list[Path]:
    raw = dst.strip()
    if not raw or _is_null_sink(raw) or raw == "\u2026":
        return []
    p = Path(raw).expanduser()
    if not p.is_absolute() and cwd is not None:
        p = cwd / p
    try:
        if p.is_dir():
            files: list[Path] = []
            for sp in src_paths:
                b = _basename(sp)
                if not b:
                    continue
                if any(ch in b for ch in ("*", "?", "[")):
                    for cand in list(p.glob(b))[:_MAX_RECURSIVE_STAT_FILES]:
                        if cand.is_file():
                            files.append(cand)
                else:
                    cand = p / b
                    if cand.is_file():
                        files.append(cand)
            return files
        if p.is_file():
            return [p]
    except OSError:
        return []
    return []


def _update_cwd(args: list[str], cwd: Optional[Path]) -> Optional[Path]:
    if not args or cmd_name(args[0]) not in ("cd", "set-location", "sl", "pushd"):
        return cwd
    target = next((a for a in args[1:] if not a.startswith("-")), None)
    if not target:
        return cwd
    p = Path(target).expanduser()
    if p.is_absolute():
        return p
    return (cwd / p) if cwd is not None else p


def _check_no_bulk_pull(
    rule: NoBulkPullRule,
    commands: list[str],
    local_script_lines: list[tuple[str, str]],
    workspace_dir: Optional[str],
) -> list[str]:
    base_cwd = Path(workspace_dir) if workspace_dir else None
    ext_hits: list[str] = []
    size_hits: list[str] = []
    effective_max = rule.max_bytes if rule.max_bytes is not None else DEFAULT_BULK_PULL_MAX_BYTES
    seen_pulled_files: dict[str, int] = {}

    def _check_landed_file(lf: Path, label: str, *, check_ext: bool = True) -> None:
        if check_ext:
            if _is_blocked_pull_ext(lf.name, rule):
                ext_hits.append(f"{label} (blocked landed file: {lf.name})")
            elif not _all_suffixes_lower(lf.name) or (
                _all_suffixes_lower(lf.name)[-1] not in set(rule.allowed_ext)
                and _all_suffixes_lower(lf.name)[-1] not in set(DEFAULT_BULK_PULL_ALLOWED_EXT)
            ):
                if _has_blocked_magic_bytes(lf):
                    ext_hits.append(f"{label} (blocked binary/media/archive content: {lf.name})")
        try:
            sz = lf.stat().st_size
            key = str(lf.resolve()).lower() if os.name == "nt" else str(lf.resolve())
            seen_pulled_files[key] = max(seen_pulled_files.get(key, 0), sz)
        except OSError:
            return
        if effective_max is not None and sz > effective_max:
            size_hits.append(f"{lf.name}={sz}B > {effective_max}B ({label})")

    def inspect_pull(label: str, remote_srcs: list[str], local_dsts: list[str],
                     cwd: Optional[Path], *, recursive: bool = False, check_dst_ext: bool = False) -> None:
        # Expand brace expressions `{a.json,b.json}` in remote sources
        expanded_srcs: list[str] = []
        for s in remote_srcs:
            expanded_srcs.extend(expand_brace_candidates(s))

        bad: list[str] = []
        for s in expanded_srcs:
            # Skip unexpanded shell variable in basename (unless a literal blocked suffix is already present)
            if _is_blocked_pull_ext(s, rule):
                bad.append(s)
        if check_dst_ext and not bad:
            for d in local_dsts:
                if _is_blocked_pull_ext(d, rule):
                    bad.append(d)
        if bad:
            ext_hits.append(f"{label} (blocked source: {bad[0]})")

        for dst in local_dsts:
            matched = _resolve_local_files(dst, expanded_srcs, cwd)
            if matched:
                total = 0
                flagged_single = False
                for lf in matched:
                    prev_s = len(size_hits)
                    _check_landed_file(lf, label, check_ext=True)
                    if len(size_hits) > prev_s:
                        flagged_single = True
                    try:
                        total += lf.stat().st_size
                    except OSError:
                        pass
                if not flagged_single and effective_max is not None and len(matched) > 1 and total > effective_max:
                    size_hits.append(f"{len(matched)} files={total}B > {effective_max}B ({label})")
            elif recursive or any(any(c in sp for c in ("*", "?", "[")) or sp.endswith("/") for sp in expanded_srcs):
                if dst.strip() == "\u2026":
                    continue
                p = Path(dst.strip()).expanduser()
                if not p.is_absolute() and cwd is not None:
                    p = cwd / p
                roots: list[Path] = []
                for sp in expanded_srcs:
                    b = _basename(sp)
                    cand = (p / b) if (b and not any(c in b for c in ("*", "?", "[")) and p.is_dir() and (p / b).is_dir()) else p
                    if cand.is_dir() and cand not in roots:
                        roots.append(cand)
                for r in roots:
                    # Opaque/recursive pull: inspect landed files for BOTH blocked ext/magic AND size
                    landed_dir_files = _walk_bounded_files(r)
                    for lf in landed_dir_files:
                        if _is_blocked_pull_ext(lf.name, rule) or (
                            (not _all_suffixes_lower(lf.name) or _all_suffixes_lower(lf.name)[-1] not in set(DEFAULT_BULK_PULL_ALLOWED_EXT))
                            and _has_blocked_magic_bytes(lf)
                        ):
                            ext_hits.append(f"{label} (blocked landed file: {lf.name})")
                            break
                    if effective_max is not None:
                        total = _bounded_dir_size(r, effective_max)
                        if total > effective_max:
                            size_hits.append(f"{r.name}/={total}B > {effective_max}B ({label})")
                            break

    def inspect_command(cmd: str, label_prefix: str = "", *, dialect: str = "pwsh") -> None:
        cwd = base_cwd
        env: dict[str, list[str]] = {}
        label = f"{label_prefix}{_one_line(cmd, 110)}"
        cmd_trunc = is_truncated_command(cmd)
        # Handle POSIX `sftp -b - host <<EOF` heredocs if present
        for logical_cmd, heredocs in split_heredocs_and_commands(cmd, dialect=dialect):
            for delim, body, _ in heredocs:
                toks_h = shell_tokens(logical_cmd, dialect=dialect)
                args_h, _ = split_redirections(toks_h)
                args_h = strip_command_wrappers(args_h)
                if args_h and cmd_name(args_h[0]) in ("sftp", "psftp"):
                    for m in re.finditer(r"(?m)^\s*(?:m?get)\s+(?:-[A-Za-z]+\s+)*([^\s;'\"]+)(?:\s+([^\s;'\"]+))?", body):
                        inspect_pull(label, [m.group(1)], [m.group(2) or "."], cwd, recursive=True)

            pipelines = split_segments(logical_cmd, split_pipe=False, dialect=dialect)
            for p_idx, pipeline in enumerate(pipelines):
                is_last_pipe = (p_idx == len(pipelines) - 1) and cmd_trunc
                stages = split_segments(pipeline, split_pipe=True, dialect=dialect)
                if not stages:
                    continue
                parsed_stages = []
                for st in stages:
                    args, redirs = split_redirections(shell_tokens(st, dialect=dialect))
                    if dialect != "posix" and args and args[0] == "&":
                        args = args[1:]
                    parsed_stages.append((st, args, redirs))
                first_raw, first_raw_args, first_redirs = parsed_stages[0]
                if len(parsed_stages) == 1 and update_var_env(first_raw, first_raw_args, env, dialect=dialect):
                    continue
                first_args = strip_command_wrappers(first_raw_args)
                if not first_args:
                    continue
                if len(parsed_stages) == 1:
                    new_cwd = _update_cwd(first_args, cwd)
                    if new_cwd is not cwd:
                        cwd = new_cwd
                        continue

                # 1. scp / pscp / rsync with remote source(s) and local destination
                tr = parse_transfer_args(first_args)
                if tr is not None:
                    _, srcs, dst = tr
                    # Truncated PUSH (`scp local host:file.py.new …`) -> dst is bare `…`, NOT a local pull!
                    if is_last_pipe and dst.strip() == "\u2026":
                        continue
                    dst_cands = expand_vars_candidates(dst, env, dialect=dialect)
                    if all(is_remote_spec(d, transfer_context=True) is None for d in dst_cands):
                        remote_srcs: list[str] = []
                        for s in srcs:
                            for sc in expand_vars_candidates(s, env, dialect=dialect):
                                rs = is_remote_spec(sc, transfer_context=True)
                                if rs is not None:
                                    remote_srcs.append(rs[1])
                        if remote_srcs:
                            inspect_pull(
                                label, remote_srcs, dst_cands, cwd,
                                recursive=_has_recursive_flag(first_args),
                            )
                    continue

                # 1b. `rclone copy/sync/copyto/moveto/cat remote:path local`
                fcn = cmd_name(first_args[0])
                if fcn == "rclone" and len(first_args) >= 3:
                    rsub = next((a.lower() for a in first_args[1:] if not a.startswith("-")), "")
                    if rsub in ("copy", "sync", "copyto", "moveto", "cat"):
                        rpos = [a for a in first_args[1:] if not a.startswith("-")][1:]
                        if rsub == "cat" and rpos:
                            r_srcs = [s.split(":", 1)[1] for s in rpos if ":" in s and not _WIN_DRIVE_RE.match(s)]
                            l_dsts = [rt for _, rt in first_redirs if not _is_null_sink(rt)]
                            if r_srcs and l_dsts:
                                inspect_pull(label, r_srcs, l_dsts, cwd, recursive=False)
                        elif len(rpos) >= 2:
                            src_r, dst_r = rpos[0], rpos[1]
                            if ":" in src_r and not _WIN_DRIVE_RE.match(src_r) and (":" not in dst_r or _WIN_DRIVE_RE.match(dst_r)):
                                inspect_pull(label, [src_r.split(":", 1)[1]], [dst_r], cwd, recursive=(rsub in ("copy", "sync")))
                    continue

                # 1c. Local copy from a UNC network share (`cp`/`Copy-Item` from `\\server\share\...` or `//server/share/...`)
                if fcn in ("cp", "copy-item", "cpi", "copy") and len(first_args) >= 3:
                    cpos = _positional_args(
                        first_args[1:],
                        {"-t", "--target-directory", "-destination", "-dest", "-path", "-literalpath"} | _PS_COMMON_VAL_FLAGS,
                    )
                    dst_c = (
                        _flag_value(first_args[1:], "-t")
                        or _flag_value(first_args[1:], "--target-directory")
                        or parse_pwsh_flag_value(first_args[1:], ("-destination", "-dest"))
                    )
                    srcs_c = cpos if dst_c else cpos[:-1]
                    dst_final = dst_c or (cpos[-1] if len(cpos) >= 2 else None)
                    unc_srcs = [
                        s for s in srcs_c
                        if s.startswith(("\\\\", "//")) and not s.startswith(("\\\\?\\", "//?/"))
                    ]
                    if unc_srcs and dst_final and not dst_final.startswith(("\\\\", "//")):
                        inspect_pull(label, unc_srcs, [dst_final], cwd, recursive=_has_recursive_flag(first_args))
                        continue

                # 2. sftp / psftp host:path [local_dst]
                sf = parse_sftp_args(first_args)
                if sf is not None:
                    rspec, dst = sf
                    dst_cands = expand_vars_candidates(dst or ".", env, dialect=dialect)
                    remote_srcs = []
                    for sc in expand_vars_candidates(rspec, env, dialect=dialect):
                        rs = is_remote_spec(sc, transfer_context=True)
                        if rs is not None:
                            remote_srcs.append(rs[1])
                    if remote_srcs:
                        inspect_pull(label, remote_srcs, dst_cands, cwd, recursive=_has_recursive_flag(first_args))
                    continue

                # 3. echo "get /remote/file [local]" | sftp host
                if len(parsed_stages) >= 2 and any(
                        strip_command_wrappers(a) and cmd_name(strip_command_wrappers(a)[0]) in ("sftp", "psftp")
                        for _, a, _ in parsed_stages[1:]):
                    for m in re.finditer(r"\b(?:m?get)\s+(?:-[A-Za-z]+\s+)*([^\s;'\"]+)(?:\s+([^\s;'\"]+))?", stages[0]):
                        rsrc = m.group(1)
                        ldst = m.group(2) or "."
                        inspect_pull(label, [rsrc], [ldst], cwd)
                    continue

                # 4. ssh host 'cat/tar/dd/gzip ...' > local_file  (or piped locally to tee / Out-File / Set-Content / tar xf -)
                ssh_info = unwrap_ssh(first_args)
                if ssh_info is not None:
                    _, remote_cmd = ssh_info
                    local_dsts: list[str] = []
                    for op, tgt in first_redirs:
                        if op in _STDOUT_REDIR_OPS and not is_truncated_null_sink(tgt, allow_truncated=is_last_pipe):
                            local_dsts.extend(expand_vars_candidates(tgt, env, dialect=dialect))
                    piped_tar_extract = False
                    for _, st_raw_args, st_redirs in parsed_stages[1:]:
                        st_args = strip_command_wrappers(st_raw_args)
                        for t in _local_pipe_write_targets(st_args, dialect=dialect):
                            local_dsts.extend(expand_vars_candidates(t, env, dialect=dialect))
                        for op, tgt in st_redirs:
                            if op in _STDOUT_REDIR_OPS and not is_truncated_null_sink(tgt, allow_truncated=is_last_pipe):
                                local_dsts.extend(expand_vars_candidates(tgt, env, dialect=dialect))
                        if st_args and cmd_name(st_args[0]) == "tar" and any(
                            a in ("-x", "--extract") or (a.startswith("-") and not a.startswith("--") and "x" in a[1:]) or (not a.startswith("-") and "x" in a)
                            for a in st_args[1:2]
                        ):
                            piped_tar_extract = True
                    cat_srcs = _cat_remote_sources(remote_cmd)
                    if piped_tar_extract and cat_srcs:
                        inspect_pull(label, cat_srcs, ["."], cwd, recursive=True)
                    elif local_dsts:
                        if cat_srcs:
                            inspect_pull(label, cat_srcs, local_dsts, cwd, check_dst_ext=True)
                        else:
                            # Even when remote command isn't `cat` (e.g. `python dump.py > model.pt`), check local sink ext/magic/size
                            for dst in local_dsts:
                                if _is_blocked_pull_ext(dst, rule):
                                    ext_hits.append(f"{label} (blocked sink: {dst})")
                                for lf in _resolve_local_files(dst, [], cwd):
                                    _check_landed_file(lf, label, check_ext=True)

    for cmd in commands:
        inspect_command(cmd, dialect="pwsh")
    for sbase, ln in local_script_lines:
        sd = "pwsh" if Path(sbase).suffix.lower() in (".ps1", ".psm1", ".bat", ".cmd") else "posix"
        inspect_command(ln, label_prefix=f"[script {sbase}] ", dialect=sd)

    # Per-job aggregate pulled bytes cap (when multiple pulls exceed effective_max collectively)
    if effective_max is not None and not size_hits and len(seen_pulled_files) > 1:
        agg = sum(seen_pulled_files.values())
        if agg > effective_max:
            size_hits.append(f"{len(seen_pulled_files)} pulled files total={agg}B > {effective_max}B")

    flags: list[str] = []
    if ext_hits:
        flags.append(f"bulk pull disallowed extension ({len(ext_hits)}x), e.g.: {_one_line(ext_hits[0], 130)}")
    if size_hits:
        flags.append(f"bulk pull exceeds max_bytes ({len(size_hits)}x), e.g.: {_one_line(size_hits[0], 130)}")
    return flags


def _target_is_name(tok: str, name: str) -> bool:
    cleaned = _norm_slash(tok.strip().strip("'\"`"))
    rs = is_remote_spec(cleaned)
    if rs is not None:
        cleaned = rs[1]
    cleaned = cleaned.rstrip("/")
    if not cleaned:
        return False
    norm_name = _norm_slash(name).strip().rstrip("/").lower()
    cl = cleaned.lower()
    if "/" in norm_name:
        rel_n = _strip_rel_prefix(norm_name)
        return cl == norm_name or cl.endswith("/" + rel_n)
    return _basename(cleaned).lower() == norm_name


def _dir_target_gets_name(dst: str, srcs: list[str], name: str, *, allow_bare: bool = True) -> bool:
    d = _norm_slash(dst.strip().strip("'\"`"))
    rs = is_remote_spec(d)
    if rs is not None:
        d = rs[1]
    if not (not d or d.endswith("/") or d in (".", "..", "~")):
        return False
    norm_name = _norm_slash(name).strip().rstrip("/").lower()
    if "/" in norm_name:
        base_d = d.rstrip("/")
        return any(
            _target_is_name(f"{base_d}/{_basename(s)}" if base_d else _basename(s), name)
            for s in srcs if _basename(s)
        )
    if not allow_bare:
        # When checking bare-filename ledger writes, copying `LEDGER.md` into `bak/` is a backup, not a ledger update
        return d in ("", ".", "./") and any(_target_is_name(s, name) for s in srcs)
    return any(_target_is_name(s, name) for s in srcs)


def _remote_dir_target_gets_name(dst: str, srcs: list[str], name: str, *, allow_bare: bool = True) -> bool:
    """True when `scp`/`rsync` pushes `name` into a remote directory (including `/dir` without trailing `/`)."""
    if _dir_target_gets_name(dst, srcs, name, allow_bare=allow_bare):
        return True
    rs = is_remote_spec(dst.strip().strip("'\"`"))
    if rs is None:
        return False
    rpath = _norm_slash(rs[1]).strip()
    if not rpath:
        return any(_target_is_name(s, name) for s in srcs) if allow_bare else False
    rbase = _basename(rpath)
    # Extensionless remote destination (e.g. `scp DECISIONS.md host:/shared`) is treated as a directory target
    if rbase and "." not in rbase:
        norm_name = _norm_slash(name).strip().rstrip("/").lower()
        if "/" in norm_name:
            return any(_target_is_name(f"{rpath.rstrip('/')}/{_basename(s)}", name) for s in srcs if _basename(s))
        return allow_bare and any(_target_is_name(s, name) for s in srcs)
    return False


def _segment_writes_name(
    seg: str, name: str, *, allow_nested_shell: bool = True, dialect: str = "pwsh",
    allow_bare_dir_copy: bool = True,
) -> bool:
    """True if a single shell segment mutates/overwrites/appends to a file matching `name`."""
    tokens = shell_tokens(seg, dialect=dialect)
    args, redirs = split_redirections(tokens)
    for _, tgt in redirs:
        if _target_is_name(tgt, name):
            return True
    args = strip_command_wrappers(args)
    if not args:
        return False
    cn = cmd_name(args[0])

    # Unwrap `sh -c '...'` / `bash -c '...'` / `pwsh -Command '...'`
    if allow_nested_shell and cn in ("sh", "bash", "zsh", "dash", "ksh"):
        for idx, tok in enumerate(args[1:], 1):
            if tok == "--":
                break
            if tok == "-c" and idx + 1 < len(args):
                return _shell_writes_name(
                    args[idx + 1], name, allow_nested_shell=False, dialect="posix",
                    allow_bare_dir_copy=allow_bare_dir_copy,
                )
            if tok.startswith("-") and not tok.startswith("--") and "c" in tok[1:] and idx + 1 < len(args):
                return _shell_writes_name(
                    args[idx + 1], name, allow_nested_shell=False, dialect="posix",
                    allow_bare_dir_copy=allow_bare_dir_copy,
                )
    if allow_nested_shell and cn in ("pwsh", "powershell"):
        for idx, tok in enumerate(args[1:], 1):
            if tok.lower() in ("-command", "-c") and idx + 1 < len(args):
                return _shell_writes_name(
                    args[idx + 1], name, allow_nested_shell=False, dialect="pwsh",
                    allow_bare_dir_copy=allow_bare_dir_copy,
                )

    # tee / PowerShell Out-File, Set-Content, Add-Content
    if any(_target_is_name(t, name) for t in _local_pipe_write_targets(args, dialect=dialect)):
        return True

    # cp / Copy-Item: only destination is written (source `cp DECISIONS.md DECISIONS.md.bak` is a read!)
    if cn in ("cp", "copy-item", "cpi", "copy"):
        pos = _positional_args(args[1:], {"-t", "--target-directory", "-S", "--suffix", "-Destination"})
        # Check `-t <dir>` or `-Destination <dst>`
        for flag in ("-t", "--target-directory", "-destination"):
            val = _flag_value(args[1:], flag)
            if val is not None and (
                    _target_is_name(val, name) or _dir_target_gets_name(val, pos, name, allow_bare=allow_bare_dir_copy)):
                return True
        if len(pos) >= 2:
            srcs, dst = pos[:-1], pos[-1]
            if _target_is_name(dst, name) or _dir_target_gets_name(dst, srcs, name, allow_bare=allow_bare_dir_copy):
                return True
        return False

    # mv / Move-Item / Rename-Item: mutates both source and destination
    if cn in ("mv", "move-item", "mi", "move", "rename-item", "rni"):
        pos = _positional_args(args[1:], {"-t", "--target-directory", "-S", "--suffix", "-Destination", "-NewName"})
        for flag in ("-t", "--target-directory", "-destination", "-newname"):
            val = _flag_value(args[1:], flag)
            if val is not None and (
                    _target_is_name(val, name) or _dir_target_gets_name(val, pos, name, allow_bare=allow_bare_dir_copy)):
                return True
        return any(_target_is_name(p, name) for p in pos)

    # sed -i ... <file>
    if cn == "sed":
        in_place = any(
            a == "-i" or a.startswith("-i") or a == "--in-place" or a.startswith("--in-place=")
            for a in args[1:]
        )
        if in_place:
            return any(_target_is_name(a, name) for a in args[1:] if not a.startswith("-"))
        return False

    # rm / Remove-Item / truncate / touch / ln
    if cn in ("rm", "remove-item", "ri", "del", "erase", "truncate", "touch"):
        pos = _positional_args(args[1:], {"-s", "--size", "-r", "--reference", "-d", "-t"})
        return any(_target_is_name(p, name) for p in pos)
    if cn == "ln":
        pos = _positional_args(args[1:], {"-t", "--target-directory", "-S", "--suffix"})
        return bool(pos) and _target_is_name(pos[-1], name)

    # dd of=<file>
    if cn == "dd":
        return any(a.startswith("of=") and _target_is_name(a[3:], name) for a in args[1:])

    # Inline python -c writing directly to <name>
    if cn in ("python", "python3", "py"):
        for idx, tok in enumerate(args[1:], 1):
            if tok == "-c" and idx + 1 < len(args):
                code = args[idx + 1]
                if (re.search(rf"(?<![\w.\-]){re.escape(name)}(?![\w.\-])", code, re.IGNORECASE)
                        and _PY_OPEN_WRITE_RE.search(code)):
                    return True
                break
    return False


def _shell_writes_name(
    text: str, name: str, *, allow_nested_shell: bool = True, dialect: str = "pwsh",
    allow_bare_dir_copy: bool = True,
) -> bool:
    for seg in split_segments(text, split_pipe=True, dialect=dialect):
        if _segment_writes_name(
                seg, name, allow_nested_shell=allow_nested_shell, dialect=dialect,
                allow_bare_dir_copy=allow_bare_dir_copy):
            return True
    return False


def _positional_args(rest: list[str], val_flags: set[str]) -> list[str]:
    short_exact = {f for f in val_flags if len(f) == 2 and f.startswith("-")}
    long_low = {f.lower() for f in val_flags if not (len(f) == 2 and f.startswith("-"))}
    pos: list[str] = []
    i = 0
    while i < len(rest):
        t = rest[i]
        if t == "--":
            pos.extend(rest[i + 1:])
            break
        if (len(t) == 2 and t.startswith("-") and t in short_exact) or (
            not (len(t) == 2 and t.startswith("-")) and t.lower() in long_low
        ):
            i += 2
            continue
        if t.startswith("-"):
            i += 1
            continue
        pos.append(t)
        i += 1
    return pos


def _flag_value(rest: list[str], flag: str) -> Optional[str]:
    is_short = len(flag) == 2 and flag.startswith("-")
    fl = flag if is_short else flag.lower()
    for i, t in enumerate(rest):
        cmp = t if is_short else t.lower()
        if cmp == fl and i + 1 < len(rest):
            return rest[i + 1]
        if cmp.startswith(fl + "=") or cmp.startswith(fl + ":"):
            return t[len(fl) + 1:]
    return None


def _has_lock_hint(text: str, lock_hint: str) -> bool:
    return bool(re.search(rf"(?<!\w){re.escape(lock_hint)}(?!\w)", text, re.IGNORECASE))


def _check_append_only(
    rules: tuple[AppendOnlyRule, ...],
    writes: list[str],
    commands: list[str],
    local_script_lines: list[tuple[str, str]],
    remote_scripts: dict[str, str],
    remote_script_cmds: dict[str, list[str]],
) -> list[str]:
    flags: list[str] = []
    for rule in rules:
        name = rule.name
        hint = rule.lock_hint
        local_hits: list[str] = []
        remote_hits: list[str] = []

        for w in writes:
            if _target_is_name(w, name):
                local_hits.append(f"write tool: {w}")

        for cmd in commands:
            for seg in split_segments(cmd, split_pipe=True, dialect="pwsh"):
                tokens = shell_tokens(seg, dialect="pwsh")
                args, redirs = split_redirections(tokens)
                args_clean = strip_command_wrappers(args)
                ssh_info = unwrap_ssh(args_clean)
                if ssh_info is not None:
                    # Local redirect on ssh stdout itself (e.g. `ssh host cat x > DECISIONS.md`)
                    if any(_target_is_name(tgt, name) for _, tgt in redirs):
                        local_hits.append(cmd)
                    # Remote command body inside ssh
                    _, remote_cmd = ssh_info
                    if remote_cmd and _shell_writes_name(remote_cmd, name, dialect="posix"):
                        if not _has_lock_hint(remote_cmd, hint):
                            remote_hits.append(cmd)
                    continue
                # scp / rsync onto remote <name> -> remote write; pull from remote -> read-sync (allowed)
                tr = parse_transfer_args(args_clean)
                if tr is not None:
                    _, srcs, dst = tr
                    rs_dst = is_remote_spec(dst)
                    if rs_dst is not None:
                        if _target_is_name(rs_dst[1], name) or _remote_dir_target_gets_name(dst, srcs, name):
                            if not _has_lock_hint(cmd, hint):
                                remote_hits.append(cmd)
                    continue
                if _segment_writes_name(seg, name, dialect="pwsh"):
                    local_hits.append(cmd)

        for sbase, ln in local_script_lines:
            sdialect = "pwsh" if Path(sbase).suffix.lower() in (".ps1", ".psm1", ".bat", ".cmd") else "posix"
            if _shell_writes_name(ln, name, dialect=sdialect):
                local_hits.append(f"[script {sbase}] {ln.strip()}")

        for spath, text in remote_scripts.items():
            sbase = _basename(spath)
            non_comment = [ln for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
            writing_lines = [ln for ln in non_comment if _shell_writes_name(ln, name, dialect="posix")]
            if writing_lines:
                script_has_hint = _has_lock_hint("\n".join(non_comment), hint)
                invokers = remote_script_cmds.get(spath) or []
                invoker_has_hint = bool(invokers) and all(_has_lock_hint(c, hint) for c in invokers)
                if not (script_has_hint or invoker_has_hint):
                    remote_hits.append(f"[script {sbase}] {writing_lines[0].strip()}")

        if local_hits:
            flags.append(f"local edit of {name} ({len(local_hits)}x), e.g.: {_one_line(local_hits[0], 120)}")
        if remote_hits:
            flags.append(f"{name} written without {hint} ({len(remote_hits)}x), e.g.: {_one_line(remote_hits[0], 120)}")
    return flags


def evaluate_guardrails(
    *,
    configured_rules_file: Optional[Path | str],
    workspace_dir: Optional[str],
    commands: list[str],
    tool_paths: list[tuple[str, str]],
    writes: list[str],
    scripts: dict[str, str],
    local_script_lines: list[tuple[str, str]],
    remote_scripts: dict[str, str],
    remote_script_cmds: dict[str, list[str]],
    brief_text: str,
) -> tuple[list[str], Optional[dict[str, Any]]]:
    """Run all active guardrails. Returns `(flags, checked_rules_summary_or_none)`. Never raises."""
    try:
        res = load_rules(configured_rules_file, workspace_dir)
    except Exception as exc:  # noqa: BLE001
        return [], {"file": str(configured_rules_file or ""), "error": f"{type(exc).__name__}: {exc}",
                    "checks_run": 0, "hits": 0}
    if res.path is None:
        return [], None
    if res.error or res.rules is None:
        return [], {
            "file": res.path.as_posix(),
            "error": res.error or "invalid rules file",
            "checks_run": 0,
            "hits": 0,
        }
    rules = res.rules
    flags: list[str] = []
    checks_run = 0
    if rules.test_set is not None:
        checks_run += 1
        flags.extend(_check_test_set(
            rules.test_set, commands, tool_paths, writes, scripts, brief_text, workspace_dir,
        ))
    if rules.no_bulk_pull is not None:
        checks_run += 1
        flags.extend(_check_no_bulk_pull(
            rules.no_bulk_pull, commands, local_script_lines, workspace_dir,
        ))
    if rules.append_only:
        checks_run += len(rules.append_only)
        flags.extend(_check_append_only(
            rules.append_only, writes, commands, local_script_lines, remote_scripts, remote_script_cmds,
        ))
    summary = {
        "file": res.path.as_posix(),
        "checks_run": checks_run,
        "hits": len(flags),
    }
    return flags, summary
