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

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional

_ALLOWED_TOP_KEYS = frozenset({"test_set", "no_bulk_pull", "append_only"})
_NULL_SINKS = frozenset({"/dev/null", "$null", "null", "nul"})
_WIN_DRIVE_RE = re.compile(r"^[A-Za-z]:(?:[/\\]|$)")
_URL_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.\-]*://")
_REMOTE_SPEC_RE = re.compile(r"^([A-Za-z0-9_.\-@]{2,}):(.*)$")
_ENV_ASSIGN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=.*$")
_PATHISH_RE = re.compile(
    r"(?:[A-Za-z]:[/\\]|~/|/(?=[\w.\-~])|\./|\.\./)[^\s'\"`()\[\]{},;<>|&]+"
    r"|[\w.\-~]+(?:[/\\][\w.\-~]+)+"
)
_STDOUT_REDIR_OPS = frozenset({">", ">>", "1>", "1>>", "&>", "&>>", "*>", "*>>"})
_ANY_REDIR_OPS = frozenset({">", ">>", "1>", "1>>", "2>", "2>>", "&>", "&>>", "*>", "*>>"})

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


def split_segments(text: str, *, split_pipe: bool = True, dialect: str = "pwsh") -> list[str]:
    """Split a shell/PowerShell command into top-level segments without splitting inside quotes.

    `dialect="pwsh"` keeps unquoted `\\` as a Windows path separator and handles trailing-backslash
    paths like `"C:\\dir\\"; cmd`. `dialect="posix"` honors bash unquoted `\\x` escapes (e.g. `'it'\\''s'`).
    Never raises on truncated/unmatched quotes. Keeps leading PowerShell `& <cmd>` intact.
    """
    out: list[str] = []
    buf: list[str] = []
    quote: Optional[str] = None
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
            buf.append(ch)
            if ch == '"':
                quote = None
            i += 1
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
        if ch in ("\r", "\n", ";"):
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
    Never raises on unmatched quotes."""
    tokens: list[str] = []
    cur: list[str] = []
    has_token = False
    quote: Optional[str] = None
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
            if ch == '"':
                quote = None
            else:
                cur.append(ch)
            i += 1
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
        if ch in ("(", ")"):
            # Separate leading/trailing shell subshell parens when unquoted
            if not cur and ch == "(":
                i += 1
                continue
            if ch == ")":
                push()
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
            elif i + 2 < n and seg[i + 1] == "&" and seg[i + 2].isdigit():
                tokens.append(op + ">&" + seg[i + 2])
                i += 3
            else:
                tokens.append(op + ">")
                i += 1
            continue
        if ch == "<":
            if i + 1 < n and seg[i + 1] == "<":
                push()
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
        if tok in ("<", "<<"):
            i += 2 if i + 1 < n else 1
            continue
        if tok.startswith(("1>&", "2>&", "*>&", "&>&", ">&")) and tok[-1:].isdigit():
            i += 1
            continue
        args.append(tok)
        i += 1
    return args, redirs


def strip_command_wrappers(args: list[str]) -> list[str]:
    """Peel leading `VAR=val`, `env`, `nohup`, `setsid`, `time`, `sudo`, `nice`, `timeout`, `flock`."""
    cur = list(args)
    for _ in range(12):
        if not cur:
            break
        first = cur[0]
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


def unwrap_ssh(args: list[str]) -> Optional[tuple[str, str]]:
    """If `args` invokes `ssh <opts> <host> <remote_cmd...>`, return `(host, remote_cmd)`."""
    if not args or cmd_name(args[0]) != "ssh":
        return None
    i = 1
    n = len(args)
    while i < n:
        tok = args[i]
        if tok == "--":
            i += 1
            break
        if tok in _SSH_VAL_FLAGS:
            i += 2
            continue
        if tok.startswith("-") and len(tok) > 1:
            # Combined flag like -oBatchMode=yes or -p2222
            if tok[:2] in _SSH_VAL_FLAGS:
                i += 1
                continue
            i += 1
            continue
        break
    if i >= n:
        return None
    host = args[i]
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


def is_remote_spec(tok: str) -> Optional[tuple[str, str]]:
    """If `tok` is `<host>:<path>` (and not a Windows drive or URL), return `(host, path)`."""
    s = tok.strip()
    if not s or _WIN_DRIVE_RE.match(s) or _URL_RE.match(s):
        return None
    m = _REMOTE_SPEC_RE.match(s)
    if not m:
        return None
    host, path = m.group(1), m.group(2)
    return host, path


def parse_transfer_args(args: list[str]) -> Optional[tuple[str, list[str], str]]:
    """For `scp` or `rsync`, return `(tool, sources, dest)` skipping option flags."""
    if not args:
        return None
    tool = cmd_name(args[0])
    if tool == "scp":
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
        if tok in val_flags:
            i += 2
            continue
        if tok.startswith("--") and "=" in tok:
            i += 1
            continue
        if tok.startswith("-") and len(tok) > 1:
            if len(tok) > 2 and tok[:2] in val_flags and tool == "scp":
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
    """For `sftp [opts] host:path [local_dst]`, return `(remote_spec, local_dst)`."""
    if not args or cmd_name(args[0]) != "sftp":
        return None
    pos: list[str] = []
    i = 1
    n = len(args)
    while i < n:
        tok = args[i]
        if tok == "--":
            pos.extend(args[i + 1:])
            break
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
    if is_remote_spec(pos[0]) is None:
        return None
    return pos[0], (pos[1] if len(pos) >= 2 else ".")


def _is_null_sink(target: str) -> bool:
    return target.strip().lower() in _NULL_SINKS


def _local_pipe_write_targets(stage_args: list[str]) -> list[str]:
    """If a local pipeline stage writes stdin to file(s) (`tee`, `Out-File`, `Set-Content`, `Add-Content`),
    return those target paths."""
    if not stage_args:
        return []
    name = cmd_name(stage_args[0])
    targets: list[str] = []
    if name == "tee":
        i = 1
        while i < len(stage_args):
            t = stage_args[i]
            if t == "--":
                targets.extend(stage_args[i + 1:])
                break
            if t.startswith("-"):
                if t in ("-FilePath", "-Variable"):
                    if t == "-FilePath" and i + 1 < len(stage_args):
                        targets.append(stage_args[i + 1])
                    i += 2
                    continue
                i += 1
                continue
            targets.append(t)
            i += 1
        return [t for t in targets if not _is_null_sink(t)]
    if name in ("out-file", "set-content", "add-content", "sc", "ac"):
        i = 1
        while i < len(stage_args):
            t = stage_args[i]
            tl = t.lower()
            if tl in ("-filepath", "-path", "-literalpath"):
                if i + 1 < len(stage_args):
                    targets.append(stage_args[i + 1])
                i += 2
                continue
            if tl in ("-encoding", "-width", "-value", "-stream", "-delimiter", "-filter",
                      "-include", "-exclude"):
                i += 2
                continue
            if t.startswith("-"):
                i += 1
                continue
            targets.append(t)
            i += 1
            break  # first positional arg is the path
        return [t for t in targets if not _is_null_sink(t)]
    return []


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
        max_bytes: Optional[int] = None
        if "max_bytes" in raw_bp and raw_bp["max_bytes"] is not None:
            mb = raw_bp["max_bytes"]
            if isinstance(mb, bool) or not isinstance(mb, int) or mb <= 0:
                return None, "no_bulk_pull.max_bytes must be a positive integer"
            max_bytes = mb
        if not exts and max_bytes is None:
            return None, "no_bulk_pull must specify allowed_ext and/or max_bytes"
        bp_rule = NoBulkPullRule(allowed_ext=tuple(exts), max_bytes=max_bytes)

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
    try:
        path, explicit = resolve_rules_path(configured, workspace_dir)
        if path is None:
            return RulesLoadResult()
        raw_bytes = path.read_bytes()
        raw_text = _decode_rules_bytes(raw_bytes)
    except Exception as exc:  # noqa: BLE001
        return RulesLoadResult(path=path, explicit=explicit, error=f"cannot read rules file: {exc}")
    try:
        data = json.loads(raw_text)
    except Exception as exc:  # noqa: BLE001 - also catches RecursionError on deeply nested JSON
        return RulesLoadResult(path=path, explicit=explicit, error=f"invalid JSON: {exc}")
    try:
        rules, err = _validate_rules_dict(data)
    except Exception as exc:  # noqa: BLE001
        return RulesLoadResult(path=path, explicit=explicit, error=f"validation failed: {exc}")
    if err:
        return RulesLoadResult(path=path, explicit=explicit, error=err)
    return RulesLoadResult(path=path, explicit=explicit, rules=rules)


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


def _has_allowed_ext(remote_path: str, allowed_ext: tuple[str, ...]) -> bool:
    if not allowed_ext:
        return True
    p = _norm_slash(remote_path).strip().rstrip("/")
    if not p:
        return False
    low = p.lower()
    return any(low.endswith(ext) for ext in allowed_ext)


def _cat_remote_sources(remote_cmd: str) -> list[str]:
    """Extract remote file path args if `remote_cmd` runs `cat` (or `zcat`/`bzcat`/`xzcat`)."""
    out: list[str] = []
    for seg in split_segments(remote_cmd, split_pipe=True, dialect="posix"):
        args, _ = split_redirections(shell_tokens(seg, dialect="posix"))
        args = strip_command_wrappers(args)
        if not args:
            continue
        cn = cmd_name(args[0])
        if cn in ("cat", "zcat", "bzcat", "xzcat"):
            i = 1
            while i < len(args):
                t = args[i]
                if t == "--":
                    out.extend(args[i + 1:])
                    break
                if t.startswith("-") and t != "-":
                    i += 1
                    continue
                if t != "-":
                    out.append(t)
                i += 1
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
    if not raw or _is_null_sink(raw):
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

    def inspect_pull(label: str, remote_srcs: list[str], local_dsts: list[str],
                     cwd: Optional[Path], *, recursive: bool = False) -> None:
        bad = [s for s in remote_srcs if not _has_allowed_ext(s, rule.allowed_ext)]
        if bad:
            ext_hits.append(f"{label} (blocked source: {bad[0]})")
        if rule.max_bytes is not None:
            for dst in local_dsts:
                matched = _resolve_local_files(dst, remote_srcs, cwd)
                if matched:
                    total = 0
                    flagged_single = False
                    for lf in matched:
                        try:
                            sz = lf.stat().st_size
                        except OSError:
                            continue
                        total += sz
                        if sz > rule.max_bytes:
                            size_hits.append(f"{lf.name}={sz}B > {rule.max_bytes}B ({label})")
                            flagged_single = True
                            break
                    if not flagged_single and len(matched) > 1 and total > rule.max_bytes:
                        size_hits.append(f"{len(matched)} files={total}B > {rule.max_bytes}B ({label})")
                elif recursive:
                    p = Path(dst.strip()).expanduser()
                    if not p.is_absolute() and cwd is not None:
                        p = cwd / p
                    roots: list[Path] = []
                    for sp in remote_srcs:
                        b = _basename(sp)
                        cand = (p / b) if (b and p.is_dir() and (p / b).is_dir()) else p
                        if cand.is_dir() and cand not in roots:
                            roots.append(cand)
                    for r in roots:
                        total = _bounded_dir_size(r, rule.max_bytes)
                        if total > rule.max_bytes:
                            size_hits.append(f"{r.name}/={total}B > {rule.max_bytes}B ({label})")
                            break

    def inspect_command(cmd: str, label_prefix: str = "") -> None:
        cwd = base_cwd
        label = f"{label_prefix}{_one_line(cmd, 110)}"
        for pipeline in split_segments(cmd, split_pipe=False):
            stages = split_segments(pipeline, split_pipe=True)
            if not stages:
                continue
            parsed_stages = []
            for st in stages:
                args, redirs = split_redirections(shell_tokens(st))
                args = strip_command_wrappers(args)
                parsed_stages.append((args, redirs))
            first_args, first_redirs = parsed_stages[0]
            if not first_args:
                continue
            if len(parsed_stages) == 1:
                new_cwd = _update_cwd(first_args, cwd)
                if new_cwd is not cwd:
                    cwd = new_cwd
                    continue

            # 1. scp / rsync with remote source(s) and local destination
            tr = parse_transfer_args(first_args)
            if tr is not None:
                _, srcs, dst = tr
                if is_remote_spec(dst) is None:
                    remote_srcs = []
                    for s in srcs:
                        rs = is_remote_spec(s)
                        if rs is not None:
                            remote_srcs.append(rs[1])
                    if remote_srcs:
                        inspect_pull(label, remote_srcs, [dst], cwd, recursive=_has_recursive_flag(first_args))
                continue

            # 2. sftp host:path [local_dst]
            sf = parse_sftp_args(first_args)
            if sf is not None:
                rspec, dst = sf
                rs = is_remote_spec(rspec)
                if rs is not None:
                    inspect_pull(label, [rs[1]], [dst or "."], cwd)
                continue

            # 3. echo "get /remote/file [local]" | sftp host
            if len(parsed_stages) >= 2 and any(cmd_name(a[0]) == "sftp" for a, _ in parsed_stages[1:] if a):
                for m in re.finditer(r"\b(?:m?get)\s+(?:-[A-Za-z]+\s+)*([^\s;'\"]+)(?:\s+([^\s;'\"]+))?", stages[0]):
                    rsrc = m.group(1)
                    ldst = m.group(2) or "."
                    inspect_pull(label, [rsrc], [ldst], cwd)
                continue

            # 4. ssh host 'cat ...' > local_file  (or piped locally to tee / Out-File / Set-Content)
            ssh_info = unwrap_ssh(first_args)
            if ssh_info is not None:
                _, remote_cmd = ssh_info
                local_dsts = [
                    tgt for op, tgt in first_redirs
                    if op in _STDOUT_REDIR_OPS and not _is_null_sink(tgt)
                ]
                for st_args, st_redirs in parsed_stages[1:]:
                    local_dsts.extend(_local_pipe_write_targets(st_args))
                    local_dsts.extend(
                        tgt for op, tgt in st_redirs
                        if op in _STDOUT_REDIR_OPS and not _is_null_sink(tgt)
                    )
                if local_dsts:
                    cat_srcs = _cat_remote_sources(remote_cmd)
                    if cat_srcs:
                        inspect_pull(label, cat_srcs, local_dsts, cwd)
                    elif rule.max_bytes is not None:
                        # Any other ssh ... > local_file exceeding max_bytes
                        for dst in local_dsts:
                            for lf in _resolve_local_files(dst, [], cwd):
                                try:
                                    sz = lf.stat().st_size
                                except OSError:
                                    continue
                                if sz > rule.max_bytes:
                                    size_hits.append(f"{lf.name}={sz}B > {rule.max_bytes}B ({label})")

    for cmd in commands:
        inspect_command(cmd)
    for sbase, ln in local_script_lines:
        inspect_command(ln, label_prefix=f"[script {sbase}] ")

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
    if any(_target_is_name(t, name) for t in _local_pipe_write_targets(args)):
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
    low_vf = {f.lower() for f in val_flags}
    pos: list[str] = []
    i = 0
    while i < len(rest):
        t = rest[i]
        if t == "--":
            pos.extend(rest[i + 1:])
            break
        if t.lower() in low_vf:
            i += 2
            continue
        if t.startswith("-"):
            i += 1
            continue
        pos.append(t)
        i += 1
    return pos


def _flag_value(rest: list[str], flag_lower: str) -> Optional[str]:
    for i, t in enumerate(rest):
        if t.lower() == flag_lower and i + 1 < len(rest):
            return rest[i + 1]
        if t.lower().startswith(flag_lower + "="):
            return t.split("=", 1)[1]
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
