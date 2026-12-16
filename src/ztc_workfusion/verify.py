"""Supervisor-side cross-checks of an agent report (the coordinator's first line of checks).

Nothing here trusts the agent. Evidence is (a) what the job's tools really did and returned - the stream plus the
full step outputs agy keeps under ~/.gemini/antigravity-cli/brain/<conversation>/.system_generated/steps/<n>/ and
the current content of local files the agent read - and (b) fresh reads on the servers (md5 of reported changes,
queue records and logs of reported jobs). Files the agent wrote itself are never evidence for a value.

Facts about agy 1.5.21 streams this relies on (checked on real jobs, 2026-12-05):
- `read_file` returns only "N lines, M bytes"; the content is not in the stream.
- `write_file` / `edit_file` carry only `Path`; the content is not in the stream.
- Long `run_command` outputs appear as a preview; the full text is in the step's output.txt.
- MCP tools are called through `call_mcp_tool` with `ServerName` / `ToolName` / `Arguments`.

Inherent limits (documented, not closable here): a short value (e.g. 12, 0.5) can occur by coincidence; a value the
agent prints itself (`echo 0.91`) counts as seen - `checked.typed_values` lists such values for the spot check.
"""

from __future__ import annotations

import ast
import fnmatch
import hashlib
import json
import os
import posixpath
import re
import shlex
import subprocess
import tarfile
import tempfile
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional

from .agy_runner import _LAUNCH_RE, is_fuse_tool, nonzero_exit_code
from .guardrails import (
    _PS_COMMON_VAL_FLAGS,
    _flag_value,
    _is_null_sink,
    _local_pipe_write_targets,
    _positional_args,
    _ssh_host_part,
    cmd_name,
    evaluate_guardrails,
    expand_brace_candidates,
    expand_vars_candidates,
    extract_remote_invocations,
    extract_shell_substitutions,
    is_remote_spec,
    is_truncated_command,
    is_truncated_null_sink,
    parse_pwsh_flag_value,
    parse_transfer_args,
    shell_tokens,
    split_heredocs_and_commands,
    split_pwsh_csv_arg,
    split_redirections,
    split_segments,
    strip_command_wrappers,
    unwrap_ssh,
    update_var_env,
)
from .number_source import count_source_checked_numbers, format_over_cap_flag, recheck_numbers_on_source
from .park import GQ_ID_RE, GQ_NON_TERMINAL_DIRS, GQ_SCAN_DIRS, classify_gq_state
from .scope import (
    ScopeEntry,
    _seg_matches_literal,
    glob_target_in_scope,
    is_file_lease_parent_dir,
    parse_scope_entry,
    path_in_file_scope,
    path_in_scope,
    truncated_path_could_be_in_scope,
)

WRITE_TOOLS = frozenset({"write_file", "edit_file", "write_to_file", "replace_file_content",
                         "multi_replace_file_content", "multi_replace", "sed_file", "notebook_edit"})
READ_TOOLS = frozenset({"read_file", "view_file", "view_file_outline", "view_code_item"})
NOTE_TOOLS = frozenset({"update_steps", "manage_task", "send_message", "manage_inbox", "finish"})
_PATH_KEYS = ("Path", "TargetFile", "AbsolutePath", "File", "FilePath", "DirectoryPath", "SearchPath")
_SHELL_EXTS = frozenset({".sh", ".bash", ".zsh", ".dash", ".ksh", ".ps1", ".psm1", ".bat", ".cmd"})
_PY_EXTS = frozenset({".py", ".pyw"})
_JS_EXTS = frozenset({".js", ".mjs", ".cjs"})
_DATA_EXTS = frozenset({
    ".json", ".jsonl", ".yaml", ".yml", ".md", ".txt", ".csv", ".tsv",
    ".toml", ".ini", ".cfg", ".xml", ".log", ".lock",
})
_SHELL_INTERPS = frozenset({"sh", "bash", "zsh", "dash", "ksh"})
_PY_INTERP_RE = re.compile(r"^(?:py|python|python\d+(?:\.\d+)?)$")
_PS_INTERPS = frozenset({"pwsh", "powershell"})
_PS_VAL_FLAGS = frozenset({
    "-executionpolicy", "-ep", "-outputformat", "-of", "-inputformat", "-if",
    "-workingdirectory", "-wd", "-settingsfile", "-configurationname",
    "-custompipename", "-windowstyle", "-w", "-version",
})
_NODE_VAL_FLAGS = frozenset({
    "-r", "--require", "--import", "--loader", "--env-file", "--conditions", "-C", "--input-type",
})
_READ_CAT_CMDS = frozenset({"cat", "type", "get-content", "gc"})
_PY_EXEC_CALL_RE = re.compile(r"\b(?:subprocess\.\w+|os\.system|os\.popen|Popen)\s*\(")
_JS_EXEC_CALL_RE = re.compile(r"\b(?:exec|execSync|spawn|spawnSync|execFile|execFileSync)\s*\(")
_SHEBANG_SHELL_RE = re.compile(r"^#!.*\b(?:ba|z|da|k)?sh\b|^#!.*\bpwsh\b", re.IGNORECASE)
_SHEBANG_PY_RE = re.compile(r"^#!.*\bpython\d*(?:\.\d+)?\b", re.IGNORECASE)
_SHEBANG_JS_RE = re.compile(r"^#!.*\bnode\b", re.IGNORECASE)
MAX_FLAGS = 8
MAX_FLAG_DETAILS = 16
PIECE_CAP = 2_000_000  # characters kept per tool output / file
DEFAULT_BRAIN_DIR = Path.home() / ".gemini" / "antigravity-cli" / "brain"
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_CTRL = re.compile(r"[\x00-\x1f]")

# Stable verification flag code -> severity ("blocking" | "info").
FLAG_SEVERITIES: dict[str, str] = {
    "outcome_failed_checks": "blocking",
    "number_not_found": "blocking",
    "number_source_untouched": "info",
    "number_source_mismatch": "blocking",
    "number_source_unreadable": "info",
    "number_scale_mismatch": "info",
    "server_check_failed": "blocking",
    "change_untouched": "info",
    "change_missing": "blocking",
    "change_unreadable": "blocking",
    "change_moved": "info",
    "change_md5_mismatch": "blocking",
    "md5_transcription": "info",
    "change_outside_scope": "blocking",
    "server_job_log_missing": "blocking",
    "server_job_log_pending": "info",
    "gq_job_missing": "blocking",
    "gq_job_state_mismatch": "blocking",
    "unreported_launch": "info",
    "fuse_review_missing": "blocking",
    "fuse_review_overclaimed": "blocking",
    "blanket_kill": "blocking",
    "sudo_used": "blocking",
    "ssh_host_disallowed": "blocking",
    "readonly_write_cmd": "info",
    "readonly_file_write": "blocking",
    "write_outside_scope": "blocking",
    "test_set_touched": "blocking",
    "test_set_no_ledger": "blocking",
    "bulk_pull_ext": "blocking",
    "bulk_pull_size": "blocking",
    "append_only_local_edit": "blocking",
    "append_only_unlocked": "blocking",
    "park_invalid": "blocking",
    "park_limit_reached": "blocking",
    "verification_error": "blocking",
}
KNOWN_FLAG_CODES: frozenset[str] = frozenset(FLAG_SEVERITIES)

_LEGACY_FLAG_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"^outcome 'success' but failed checks:"), "outcome_failed_checks"),
    (re.compile(r"^\d+ number\(s\) not found verbatim"), "number_not_found"),
    (re.compile(r"^\d+ number source\(s\) never touched"), "number_source_untouched"),
    (re.compile(r"^number source mismatch "), "number_source_mismatch"),
    (re.compile(r"^number source unreadable[: (]"), "number_source_unreadable"),
    (re.compile(r"^\d+ numbers? beyond the per-job cap\b"), "number_source_unreadable"),
    (re.compile(r"^number scale mismatch "), "number_scale_mismatch"),
    (re.compile(r"^server check on .+ failed:"), "server_check_failed"),
    (re.compile(r"^reported change never touched"), "change_untouched"),
    (re.compile(r"^reported change moved:"), "change_moved"),
    (re.compile(r"^reported change missing on "), "change_missing"),
    (re.compile(r"^reported change unreadable on "), "change_unreadable"),
    (re.compile(r"^reported change outside write_scope"), "change_outside_scope"),
    (re.compile(r"^md5 mismatch "), "change_md5_mismatch"),
    (re.compile(r"^reported md5 differs from the actual one in "), "md5_transcription"),
    (re.compile(r"^log of server job .+ not yet written\b"), "server_job_log_pending"),
    (re.compile(r"^log of server job .+ not found:"), "server_job_log_missing"),
    (re.compile(r"^gq job .+ has no queue record"), "gq_job_missing"),
    (re.compile(r"^gq job .+: reported "), "gq_job_state_mismatch"),
    (re.compile(r"^\d+ launch command\(s\) observed"), "unreported_launch"),
    (re.compile(r"^independent review was REQUIRED"), "fuse_review_missing"),
    (re.compile(r"^report claims \d+ ztc-fuse review"), "fuse_review_overclaimed"),
    (re.compile(r"^blanket kill "), "blanket_kill"),
    (re.compile(r"^sudo used "), "sudo_used"),
    (re.compile(r"^remote command to a host outside "), "ssh_host_disallowed"),
    (re.compile(r"^possible write in "), "readonly_write_cmd"),
    (re.compile(r"^file written outside the artifact folder"), "readonly_file_write"),
    (re.compile(r"^(?:file written|write command|write in a script it ran) outside write_scope"), "write_outside_scope"),
    (re.compile(r"^test-set path touched"), "test_set_touched"),
    (re.compile(r"^test-set used but no ledger entry written"), "test_set_no_ledger"),
    (re.compile(r"^bulk pull disallowed extension"), "bulk_pull_ext"),
    (re.compile(r"^bulk pull exceeds max_bytes"), "bulk_pull_size"),
    (re.compile(r"^local edit of "), "append_only_local_edit"),
    (re.compile(r" written without "), "append_only_unlocked"),
    (re.compile(r"^(?:invalid park request|park rejected|park requested while park_policy)"), "park_invalid"),
    (re.compile(r"^park limit reached\b"), "park_limit_reached"),
    (re.compile(r"^verification itself failed:"), "verification_error"),
)


def make_flag_detail(code: str, text: str, *, origin: Optional[str] = None) -> dict[str, str]:
    """Create a normalized `{code, severity, text}` record (with optional `origin` metadata)."""
    clean_text = " ".join(str(text).split())[:220]
    sev = FLAG_SEVERITIES.get(code, "blocking")
    rec: dict[str, str] = {"code": code, "severity": sev, "text": clean_text}
    if origin:
        rec["origin"] = origin
    return rec


def classify_legacy_flag(text: str) -> tuple[str, str]:
    """Infer `(code, severity)` for a plain string flag from pre-0.7.0 verification records."""
    s = " ".join(str(text or "").split())
    for pat, code in _LEGACY_FLAG_RULES:
        if pat.search(s):
            return code, FLAG_SEVERITIES[code]
    return "unknown", "blocking"


def extract_flag_details(ver: Any) -> list[dict[str, str]]:
    """Return `[{code, severity, text, ...}]` from a verification dict (supporting legacy pre-0.7.0 records)."""
    if not isinstance(ver, dict):
        return []
    raw_details = ver.get("flag_details")
    if isinstance(raw_details, list):
        out: list[dict[str, str]] = []
        for item in raw_details:
            if not isinstance(item, dict):
                continue
            code = str(item.get("code") or "unknown").strip().lower()
            sev = str(item.get("severity") or FLAG_SEVERITIES.get(code, "blocking")).strip().lower()
            if sev not in ("blocking", "info"):
                sev = "blocking"
            text = str(item.get("text") or "").strip()
            rec: dict[str, str] = {"code": code, "severity": sev, "text": text}
            if isinstance(item.get("origin"), str) and item["origin"].strip():
                rec["origin"] = item["origin"].strip()
            if isinstance(item.get("carried_forward_from"), str) and item["carried_forward_from"].strip():
                rec["carried_forward_from"] = item["carried_forward_from"].strip()
            out.append(rec)
        return out
    raw_flags = ver.get("flags")
    if not isinstance(raw_flags, list):
        return []
    out = []
    for f in raw_flags:
        if not isinstance(f, str):
            continue
        s = f.strip()
        if not s or s.startswith("…"):
            continue
        code, sev = classify_legacy_flag(s)
        out.append({"code": code, "severity": sev, "text": s})
    return out


@dataclass
class Evidence:
    conversation_id: Optional[str] = None
    commands: list[str] = field(default_factory=list)  # full CommandLine of every finished shell command
    writes: list[str] = field(default_factory=list)  # targets of file-writing tools
    reads: list[str] = field(default_factory=list)  # targets of file-reading tools
    fuse_calls: int = 0  # attempted ztc-fuse `delegate` calls
    fuse_ok: int = 0  # ... that finished without error
    outputs: str = ""  # what tools returned (full step outputs, content of files it read; not its own files)
    inputs: str = ""  # paths and commands of non-writing tools (which files it touched)
    scripts: dict[str, str] = field(default_factory=dict)  # content of local files it wrote AND executed
    local_scripts: set[str] = field(default_factory=set)  # keys in `scripts` executed locally
    remote_scripts: set[str] = field(default_factory=set)  # keys in `scripts` scp'd and executed via ssh
    remote_script_cmds: dict[str, list[str]] = field(default_factory=dict)  # outer ssh cmds running each remote script
    missing_scripts: set[str] = field(default_factory=set)  # executed written scripts no longer readable on disk
    tool_paths: list[tuple[str, str]] = field(default_factory=list)  # (tool_name, path) for non-note tools
    steps: list[dict[str, Any]] = field(default_factory=list)  # one row per finished tool call (audit)
    corrupt_lines: int = 0  # malformed JSON lines skipped in stream.ndjson
    stream_nonempty_lines: int = 0  # non-empty lines read from stream.ndjson
    stream_events_parsed: int = 0  # recognized JSON dict events parsed from stream.ndjson


def _read_text(path: Path, cap: int = PIECE_CAP) -> Optional[str]:
    try:
        with open(path, "rb") as fh:
            return fh.read(cap).decode("utf-8", "replace")
    except OSError:
        return None


def _base(path: str) -> str:
    return re.split(r"[/\\]", str(path).rstrip("/\\"))[-1]


def _is_local_path(p: str) -> bool:
    return bool(re.match(r"^[A-Za-z]:[/\\]", p))


def load_evidence(
    stream_path: Path,
    brain_dir: Optional[Path] = None,
    fuse_name: str = "ztc-fuse",
    *,
    min_attempt: Optional[int] = None,
) -> Evidence:
    ev = Evidence()
    outs: list[str] = []
    ins: list[str] = []
    seen: set[tuple[Any, Any, Any]] = set()
    attempt = 0
    wf_attempt = 1
    rows: list[tuple[Any, str, dict[str, Any], Any, Any, str]] = []
    try:
        fh = open(stream_path, encoding="utf-8", errors="replace")
    except OSError:
        return ev
    with fh:
        for line in fh:
            if not line.strip():
                continue
            ev.stream_nonempty_lines += 1
            try:
                e = json.loads(line)
            except json.JSONDecodeError:
                ev.corrupt_lines += 1
                continue
            if not isinstance(e, dict):
                continue
            if "event" in e or "type" in e:
                ev.stream_events_parsed += 1
            if e.get("event") == "wf_attempt":
                raw_att = e.get("attempt")
                if isinstance(raw_att, int) and not isinstance(raw_att, bool) and raw_att >= 1:
                    wf_attempt = raw_att
                attempt += 1
                continue
            if e.get("event") == "init":
                attempt += 1
                if e.get("conversation_id"):
                    ev.conversation_id = str(e["conversation_id"])
            if min_attempt is not None and wf_attempt < int(min_attempt):
                continue
            if e.get("event") != "step_update":
                continue
            su = e.get("step_update") or {}
            if su.get("conversation_id") and not ev.conversation_id:
                ev.conversation_id = str(su["conversation_id"])
            if su.get("step_type") != "tool" or su.get("state") not in ("DONE", "ERROR"):
                continue
            if su.get("step_index") is not None:
                key = (attempt, su.get("step_index"), su.get("state"))
                if key in seen:
                    continue
                seen.add(key)
            info = su.get("tool_info") or {}
            name = str(su.get("tool_name") or info.get("name") or "tool")
            params = info.get("parameters") if isinstance(info.get("parameters"), dict) else {}
            rows.append((su.get("step_index"), name, params, info.get("output"), info.get("error"), su.get("state")))

    steps_dir = (Path(brain_dir) if brain_dir else DEFAULT_BRAIN_DIR) / str(ev.conversation_id or "-") / \
        ".system_generated" / "steps"
    for idx, name, params, out, err, state in rows:
        cmd = params.get("CommandLine") if isinstance(params.get("CommandLine"), str) else None
        target = next((params[k] for k in _PATH_KEYS if isinstance(params.get(k), str)), None)
        fuse = is_fuse_tool(name, params, fuse_name)
        if cmd:
            ev.commands.append(cmd)
        if name in WRITE_TOOLS and target:
            ev.writes.append(target)
        if name in READ_TOOLS and target:
            ev.reads.append(target)
        if fuse:
            ev.fuse_calls += 1
            ev.fuse_ok += int(state == "DONE" and not err)
        if name not in NOTE_TOOLS and not fuse:
            for pk in _PATH_KEYS:
                pv = params.get(pk)
                if isinstance(pv, str) and pv.strip():
                    ev.tool_paths.append((name, pv.strip()))
        ev.steps.append({"i": idx, "tool": name, "state": state,
                         "arg": cmd or target or _first_str(params), "exit": nonzero_exit_code(out)})
        if name in WRITE_TOOLS or fuse or name in NOTE_TOOLS:
            continue  # its own files, its own review prompt/reply and its own notes are not evidence
        ins.append(" ".join(str(v) for k, v in params.items() if k == "CommandLine" or k in _PATH_KEYS
                            or (isinstance(v, str) and len(v) < 300 and name not in ("call_mcp_tool",))))
        full = _read_text(steps_dir / str(idx) / "output.txt") if idx is not None else None
        for blob in (full if full is not None else out, err):
            if blob is not None:
                outs.append((blob if isinstance(blob, str) else json.dumps(blob, ensure_ascii=False))[:PIECE_CAP])
    written = {os.path.normcase(os.path.normpath(w)) for w in ev.writes}
    for r in dict.fromkeys(ev.reads):  # what it read from local disk (not its own files)
        if _is_local_path(r) and os.path.normcase(os.path.normpath(r)) not in written:
            text = _read_text(Path(r))
            if text is not None:
                outs.append(text)
    local_writes = [w for w in dict.fromkeys(ev.writes) if _is_local_path(w) and _base(w)]
    local_exec, remote_exec = _find_executed_scripts(local_writes, ev.commands)
    for w in local_writes:
        if w in local_exec or w in remote_exec:
            text = _read_text(Path(w), 1_000_000)
            if text is None:
                ev.missing_scripts.add(w)
                continue
            if not _is_executable_file(w, text):
                continue
            ev.scripts[w] = text
            if w in local_exec:
                ev.local_scripts.add(w)
            if w in remote_exec:
                ev.remote_scripts.add(w)
                ev.remote_script_cmds[w] = remote_exec[w]
    ev.outputs = "\n".join(outs)
    ev.inputs = "\n".join(ins)
    return ev


# ------------------------------------------------------------------------------------------- executed scripts

def _norm_local(p: str) -> str:
    return p.replace("\\", "/").strip().rstrip("/").lower()


def _path_matches_local(candidate: str, written_path: str) -> bool:
    """True when shell token `candidate` refers to local written file `written_path`."""
    raw = candidate.strip().strip("'\"`")
    if not raw or is_remote_spec(raw) is not None:
        return False
    c = raw.replace("\\", "/").rstrip("/")
    while c.startswith("./"):
        c = c[2:]
    if not c:
        return False
    cl = c.lower()
    wl = _norm_local(written_path)
    if re.match(r"^[a-z]:/", cl):
        return cl == wl
    if "/" in cl:
        # Handle relative paths without stripping leading dots from hidden dirs like `.workfusion/run.sh`
        tail = re.sub(r"^(?:\.{1,2}/)+", "", cl)
        return bool(tail) and (wl == tail or wl.endswith("/" + tail))
    return _base(written_path).lower() == cl


def _script_kind(path: str, text: str) -> str:
    """Classify an executed file as 'shell', 'python', 'js', or 'other'."""
    ext = Path(path).suffix.lower()
    if ext in _SHELL_EXTS:
        return "shell"
    if ext in _PY_EXTS:
        return "python"
    if ext in _JS_EXTS:
        return "js"
    first = text.lstrip("\ufeff").splitlines()[0] if text.strip() else ""
    if first.startswith("#!"):
        if _SHEBANG_SHELL_RE.match(first):
            return "shell"
        if _SHEBANG_PY_RE.match(first):
            return "python"
        if _SHEBANG_JS_RE.match(first):
            return "js"
    return "other"


def _is_executable_file(path: str, text: str) -> bool:
    ext = Path(path).suffix.lower()
    if ext in _DATA_EXTS:
        return _script_kind(path, text) != "other"
    return True


def _iter_shell_units(path: str, text: str) -> list[tuple[str, list[tuple[str, str, bool]]]]:
    """Parse a shell/PowerShell/batch script into `[(logical_cmd, [(delim, body, is_quoted)])]`,
    skipping comments and keeping POSIX heredoc bodies and PowerShell here-strings/multiline quotes
    properly separated so embedded Python/markdown code is NEVER parsed as shell lines."""
    ext = Path(path).suffix.lower()
    if ext in (".bat", ".cmd"):
        out: list[tuple[str, list[tuple[str, str, bool]]]] = []
        pending = ""
        for raw_ln in text.splitlines():
            s = raw_ln.strip()
            if not pending and (not s or s.startswith("::") or s.lower().startswith(("rem ", "@rem "))):
                continue
            joined = (pending + " " + s).strip() if pending else raw_ln.rstrip()
            if joined.endswith("^") and not joined.endswith("^^"):
                pending = joined[:-1].rstrip()
                continue
            pending = ""
            if joined.strip():
                out.append((joined, []))
        if pending.strip():
            out.append((pending, []))
        return out
    sdialect = "pwsh" if ext in (".ps1", ".psm1") else "posix"
    return split_heredocs_and_commands(text, dialect=sdialect)


def _iter_exec_lines(path: str, text: str) -> list[str]:
    """Lines of an executed script to scan for launch / blanket-kill / shell-write patterns.

    - Shell scripts (.sh/.bash/.ps1/... or shell shebang): every non-comment logical command,
      keeping heredoc bodies separate and multiline PowerShell quotes joined.
    - Python scripts (.py/.pyw or python shebang): only calls to subprocess/os.system/os.popen/Popen
      (including up to 12 balanced continuation lines for multi-line calls).
    - JS scripts (.js/.mjs/.cjs or node shebang): lines invoking exec/spawn/execFile.
    - Other files (e.g. .json): none.
    """
    kind = _script_kind(path, text)
    if kind == "shell":
        return [cmd_ln for cmd_ln, _ in _iter_shell_units(path, text)]
    if kind == "python":
        out = []
        depth = 0
        cont_left = 0
        for ln in text.splitlines():
            s = ln.lstrip()
            if not s or s.startswith("#"):
                continue
            if depth > 0:
                out.append(ln)
                depth += _paren_delta(s)
                cont_left -= 1
                if depth <= 0 or cont_left <= 0:
                    depth = 0
                    cont_left = 0
                continue
            if _PY_EXEC_CALL_RE.search(s):
                out.append(ln)
                d = _paren_delta(s)
                if d > 0:
                    depth = d
                    cont_left = 12
        return out
    if kind == "js":
        return [
            ln for ln in text.splitlines()
            if ln.strip() and not ln.lstrip().startswith("//") and _JS_EXEC_CALL_RE.search(ln)
        ]
    return []


def _paren_delta(line: str) -> int:
    """Net `(` minus `)` outside string literals and `#` comments."""
    delta = 0
    quote: Optional[str] = None
    i = 0
    n = len(line)
    while i < n:
        ch = line[i]
        if quote is not None:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == quote:
                quote = None
            i += 1
            continue
        if ch == "#":
            break
        if ch in ("'", '"'):
            quote = ch
        elif ch == "(":
            delta += 1
        elif ch == ")":
            delta -= 1
        i += 1
    return delta


def _stdin_redir_target(tokens: list[str]) -> Optional[str]:
    for i, t in enumerate(tokens):
        if t == "<" and i + 1 < len(tokens):
            return tokens[i + 1]
    return None


def _is_stdin_interpreter(args: list[str]) -> bool:
    if not args:
        return False
    cn = cmd_name(args[0])
    if cn in _SHELL_INTERPS:
        for t in args[1:]:
            if t in ("-n", "--noexec", "-c"):
                return False
            if t.startswith("-") and not t.startswith("--") and ("n" in t[1:] or "c" in t[1:]):
                return False
        return True
    if _PY_INTERP_RE.match(cn):
        rest = args[1:]
        return not any(t in ("-c", "-m") or t.startswith(("-c", "-m")) for t in rest) and (
            not [t for t in rest if not t.startswith("-")] or "-" in rest
        )
    if cn in _PS_INTERPS:
        return any(t == "-" for t in args[1:])
    if cn == "ssh":
        info = unwrap_ssh(args)
        if info and info[1]:
            segs = split_segments(info[1], split_pipe=True)
            if segs:
                ra, _ = split_redirections(shell_tokens(segs[0]))
                return _is_stdin_interpreter(strip_command_wrappers(ra))
    return False


def _cat_source_files(args: list[str]) -> list[str]:
    if not args or cmd_name(args[0]) not in _READ_CAT_CMDS:
        return []
    out: list[str] = []
    i = 1
    while i < len(args):
        t = args[i]
        tl = t.lower()
        if t == "--":
            out.extend(args[i + 1:])
            break
        if tl in ("-path", "-literalpath") and i + 1 < len(args):
            out.append(args[i + 1])
            i += 2
            continue
        if tl in ("-encoding", "-totalcount", "-tail", "-head", "-readcount", "-delimiter",
                  "-filter", "-include", "-exclude"):
            i += 2
            continue
        if t.startswith("-"):
            i += 1
            continue
        out.append(t)
        i += 1
    return out


def _extract_exec_targets(
    text: str, *, is_remote: bool, outer_cmd: str, depth: int = 0, dialect: Optional[str] = None
) -> list[tuple[str, bool, bool, str]]:
    """Return `(script_token, is_remote, via_local_stdin, invoking_cmd)` for files actually executed."""
    if depth > 4 or not text.strip():
        return []
    use_dialect = dialect or ("posix" if is_remote else "pwsh")
    found: list[tuple[str, bool, bool, str]] = []
    for pipeline in split_segments(text, split_pipe=False, dialect=use_dialect):
        stages = split_segments(pipeline, split_pipe=True, dialect=use_dialect)
        parsed = []
        for st in stages:
            toks = shell_tokens(st, dialect=use_dialect)
            args, _ = split_redirections(toks)
            args = strip_command_wrappers(args)
            parsed.append((st, toks, args))

        # `cat/type/Get-Content script.sh | bash` or `| ssh host 'bash -s'`
        for idx in range(len(parsed) - 1):
            _, _, cur_args = parsed[idx]
            _, _, nxt_args = parsed[idx + 1]
            if _is_stdin_interpreter(nxt_args):
                nxt_remote = is_remote or (bool(nxt_args) and cmd_name(nxt_args[0]) == "ssh")
                via_local_stdin = (not is_remote) and nxt_remote
                for src in _cat_source_files(cur_args):
                    found.append((src, nxt_remote, via_local_stdin, outer_cmd))

        for raw_st, toks, args in parsed:
            if not args:
                continue
            if args[0] == "&" and len(args) >= 2:
                # PowerShell call operator: `& ./run.ps1` or `& python.exe run.py`
                sub_cn = cmd_name(args[1])
                if (sub_cn in _SHELL_INTERPS or _PY_INTERP_RE.match(sub_cn)
                        or sub_cn in _PS_INTERPS or sub_cn in ("node", "ssh", "sbatch", "qsub")):
                    args = args[1:]
                else:
                    found.append((args[1], is_remote, False, outer_cmd))
                    continue

            cn = cmd_name(args[0])
            if not is_remote and cn == "ssh":
                info = unwrap_ssh(args)
                # `ssh host 'bash -s' < local.sh` or `ssh host < local.sh`
                stdin_t = _stdin_redir_target(toks)
                if stdin_t and info and (not info[1] or _is_stdin_interpreter(strip_command_wrappers(split_redirections(shell_tokens(info[1], dialect="posix"))[0]))):
                    found.append((stdin_t, True, True, outer_cmd))
                if info and info[1]:
                    found.extend(_extract_exec_targets(
                        info[1], is_remote=True, outer_cmd=outer_cmd, depth=depth + 1, dialect="posix",
                    ))
                continue

            if cn in ("source", ".") and len(args) >= 2:
                found.append((args[1], is_remote, False, outer_cmd))
                continue

            if cn in ("sbatch", "qsub"):
                i = 1
                while i < len(args):
                    t = args[i]
                    if t == "--":
                        if i + 1 < len(args):
                            found.append((args[i + 1], is_remote, False, outer_cmd))
                        break
                    if t in ("-p", "-J", "-t", "-n", "-N", "-c", "-o", "-e", "-d", "-A", "-q", "-l"):
                        i += 2
                        continue
                    if t.startswith("-"):
                        i += 1
                        continue
                    found.append((t, is_remote, False, outer_cmd))
                    break
                continue

            if cn in _SHELL_INTERPS:
                noexec = False
                inline = False
                script_tok: Optional[str] = None
                i = 1
                while i < len(args):
                    t = args[i]
                    if t == "--":
                        if i + 1 < len(args):
                            script_tok = args[i + 1]
                        break
                    if t in ("-o", "+o") or (
                            len(t) > 2 and t[0] in ("-", "+") and not t.startswith("--") and t.endswith("o")):
                        if t[0] == "-" and "n" in t[1:]:
                            noexec = True
                        i += 2
                        continue
                    if t in ("-n", "--noexec"):
                        noexec = True
                        i += 1
                        continue
                    if t == "-c" or (t.startswith("-") and not t.startswith("--") and "c" in t[1:]):
                        inline = True
                        if not noexec and i + 1 < len(args):
                            found.extend(_extract_exec_targets(
                                args[i + 1], is_remote=is_remote, outer_cmd=outer_cmd,
                                depth=depth + 1, dialect="posix",
                            ))
                        break
                    if t == "-s":
                        break
                    if t.startswith("-") and t != "-":
                        if not t.startswith("--") and "n" in t[1:]:
                            noexec = True
                        i += 1
                        continue
                    if t != "-":
                        script_tok = t
                    break
                if not noexec and not inline:
                    if script_tok:
                        found.append((script_tok, is_remote, False, outer_cmd))
                    else:
                        stdin_t = _stdin_redir_target(toks)
                        if stdin_t:
                            found.append((stdin_t, is_remote, False, outer_cmd))
                continue

            if _PY_INTERP_RE.match(cn):
                script_tok = None
                stop_non_script = False
                i = 1
                while i < len(args):
                    t = args[i]
                    if t == "--":
                        if i + 1 < len(args):
                            script_tok = args[i + 1]
                        break
                    if t in ("-c", "-m", "-") or t.startswith(("-c", "-m")):
                        stop_non_script = True
                        break
                    if t in ("-W", "-X", "--check-hash-based-pycs"):
                        i += 2
                        continue
                    if t.startswith("-"):
                        i += 1
                        continue
                    script_tok = t
                    break
                if not stop_non_script:
                    if script_tok:
                        found.append((script_tok, is_remote, False, outer_cmd))
                    else:
                        stdin_t = _stdin_redir_target(toks)
                        if stdin_t:
                            found.append((stdin_t, is_remote, False, outer_cmd))
                continue

            if cn in _PS_INTERPS:
                i = 1
                while i < len(args):
                    t = args[i]
                    tl = t.lower()
                    if tl in ("-file", "-f"):
                        if i + 1 < len(args):
                            found.append((args[i + 1], is_remote, False, outer_cmd))
                        break
                    if tl in ("-command", "-c"):
                        if i + 1 < len(args):
                            found.extend(_extract_exec_targets(
                                args[i + 1], is_remote=is_remote, outer_cmd=outer_cmd,
                                depth=depth + 1, dialect="pwsh",
                            ))
                        break
                    if tl in ("-encodedcommand", "-e", "-ec", "-enc"):
                        break
                    if tl in _PS_VAL_FLAGS:
                        i += 2
                        continue
                    if t.startswith("-"):
                        i += 1
                        continue
                    if tl.endswith(".ps1"):
                        found.append((t, is_remote, False, outer_cmd))
                    break
                continue

            if cn == "node":
                script_tok = None
                stop_non_script = False
                i = 1
                while i < len(args):
                    t = args[i]
                    if t == "--":
                        if i + 1 < len(args):
                            script_tok = args[i + 1]
                        break
                    if t in ("-e", "--eval", "-p", "--print", "-c", "--check", "-v", "--version",
                             "-h", "--help", "-"):
                        stop_non_script = True
                        break
                    if t in _NODE_VAL_FLAGS:
                        i += 2
                        continue
                    if t.startswith("-"):
                        i += 1
                        continue
                    script_tok = t
                    break
                if not stop_non_script and script_tok:
                    found.append((script_tok, is_remote, False, outer_cmd))
                continue

            # Direct path invocation (`./run.sh`, `.\run.ps1`, `/tmp/wf_x.sh`, `D:/ws/run.py`)
            # In PowerShell, a bare quoted string literal (`'D:/.../foo.sh'`) is an expression, NOT execution
            # (`& 'path'` and `. 'path'` are already handled above).
            if "/" in args[0] or "\\" in args[0]:
                if use_dialect != "posix" and raw_st.lstrip().startswith(("'", '"')):
                    continue
                if args[0].endswith(","):
                    continue
                found.append((args[0], is_remote, False, outer_cmd))
    return found


def _remote_target_matches(target: str, remote_aliases: set[str], written_base: str) -> bool:
    t = target.replace("\\", "/").strip().strip("'\"`").rstrip("/")
    while t.startswith("./"):
        t = t[2:]
    if not t:
        return False
    for alias in remote_aliases:
        a = alias.replace("\\", "/").strip().rstrip("/")
        if t == a or t.lower() == a.lower():
            return True
        if "/" not in t and _base(a).lower() == t.lower():
            return True
    # Also recognize canonical dispatcher remote scratch naming `/tmp/wf_*_<basename>`
    wb = written_base.lower()
    return bool(wb) and t.lower().startswith("/tmp/wf_") and t.lower().endswith("_" + wb)


def _find_executed_scripts(
    local_writes: list[str], commands: list[str]
) -> tuple[set[str], dict[str, list[str]]]:
    """Identify which written local files were actually executed locally and/or via scp+ssh.

    Returns `(local_executed_set, {written_path: [outer_ssh_cmds]})`.
    """
    if not local_writes or not commands:
        return set(), {}
    scp_aliases: dict[str, set[str]] = {w: set() for w in local_writes}
    for cmd in commands:
        cmd_env: dict[str, list[str]] = {}
        for seg in split_segments(cmd, split_pipe=True, dialect="pwsh"):
            args, _ = split_redirections(shell_tokens(seg, dialect="pwsh"))
            if args and args[0] == "&":
                args = args[1:]
            if update_var_env(seg, args, cmd_env, dialect="pwsh"):
                continue
            args = strip_command_wrappers(args)
            tr = parse_transfer_args(args)
            if tr is None:
                continue
            _, srcs, dst = tr
            dst_cands = expand_vars_candidates(dst, cmd_env, dialect="pwsh") if ("$" in dst and cmd_env) else [dst]
            exp_srcs: list[str] = []
            for s in srcs:
                exp_srcs.extend(expand_vars_candidates(s, cmd_env, dialect="pwsh") if ("$" in s and cmd_env) else [s])
            for d_cand in dst_cands:
                rs = is_remote_spec(d_cand, transfer_context=True)
                if rs is None:
                    continue
                rpath = rs[1].replace("\\", "/").strip()
                for src in exp_srcs:
                    for w in local_writes:
                        if _path_matches_local(src, w):
                            if not rpath or rpath.endswith("/") or rpath in (".", "~"):
                                scp_aliases[w].add((rpath.rstrip("/") + "/" if rpath else "") + _base(w))
                            else:
                                scp_aliases[w].add(rpath)

    local_exec: set[str] = set()
    remote_exec: dict[str, list[str]] = {}

    def record_targets(targets: list[tuple[str, bool, bool, str]]) -> bool:
        added = False
        for target, is_remote, via_local_stdin, invoker in targets:
            for w in local_writes:
                if not is_remote:
                    if _path_matches_local(target, w) and w not in local_exec:
                        local_exec.add(w)
                        added = True
                else:
                    if _remote_target_matches(target, scp_aliases[w], _base(w)) or (
                            via_local_stdin and _path_matches_local(target, w)):
                        lst = remote_exec.setdefault(w, [])
                        if not lst:
                            added = True
                        if invoker not in lst:
                            lst.append(invoker)
        return added

    for cmd in commands:
        record_targets(_extract_exec_targets(cmd, is_remote=False, outer_cmd=cmd, dialect="pwsh"))

    # Bounded fixpoint: follow shell scripts that execute other written scripts (`bash run_all.sh` -> `python eval.py`)
    scanned_transitive: set[tuple[str, bool]] = set()
    for _ in range(4):
        progressed = False
        frontier = [(w, False) for w in list(local_exec)] + [(w, True) for w in list(remote_exec)]
        for w, w_is_remote in frontier:
            if (w, w_is_remote) in scanned_transitive:
                continue
            scanned_transitive.add((w, w_is_remote))
            txt = _read_text(Path(w), 1_000_000)
            if not txt or _script_kind(w, txt) != "shell":
                continue
            sdialect = "pwsh" if (not w_is_remote and Path(w).suffix.lower() in (".ps1", ".psm1", ".bat", ".cmd")) else "posix"
            invoker = (remote_exec.get(w) or [f"[script {_base(w)}]"])[0] if w_is_remote else f"[script {_base(w)}]"
            for ln in _iter_exec_lines(w, txt):
                if record_targets(_extract_exec_targets(
                        ln, is_remote=w_is_remote, outer_cmd=invoker, dialect=sdialect)):
                    progressed = True
        if not progressed:
            break
    return local_exec, remote_exec


def _first_str(params: dict[str, Any]) -> str:
    for v in params.values():
        if isinstance(v, str) and v.strip():
            return v[:300]
    return ""


# ------------------------------------------------------------------------------------------- numbers

_NUM_RE = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?(?:[eE][-+]?\d+)?")
_PATHISH = re.compile(r"(?:[A-Za-z]:)?[\w.\-~]*(?:[/\\][\w.\-~]+)+|[\w\-.]+\.(?:json|jsonl|md|csv|tsv|log|txt|py|"
                      r"yaml|yml|out|err|sh|npz|pt|pth|ps1)\b")


def _bounded(token: str) -> re.Pattern[str]:
    return re.compile(r"(?<![\w.\-])" + re.escape(token) + r"(?![\d]|\.\d)")


def _tokens(v: str) -> list[str]:
    return [t.lstrip("+") for t in _NUM_RE.findall(v) if len(re.sub(r"\D", "", t)) >= 2]


def value_seen(value: Any, outputs: str) -> Optional[bool]:
    """True/False whether the value occurs in the tool outputs - verbatim, or every number in it (2+ digits) as a
    whole token (0.87 does not match 0.873; 0.5 does not match -0.5). None when it holds no testable number."""
    v = str(value if value is not None else "").strip()
    toks = _tokens(v)
    if not toks:
        return None
    if _bounded(v).search(outputs):
        return True
    return all(_bounded(t).search(outputs) for t in toks)


def source_seen(source: Any, touched: str, outputs_lower: str = "", value: Any = None,
                window: int = 1500) -> Optional[bool]:
    """Whether a file named in `source` was touched by a tool call: its base name occurs in the commands, paths or
    executed scripts, or (files read through a glob) in a tool output within `window` characters of the reported
    value. Lower-cased texts expected. None when the source names no file (e.g. a command)."""
    tokens = [t for t in _PATHISH.findall(str(source or "").lower()) if len(t) > 3]
    if not tokens:
        return None
    bases = [b for b in (_base(t) for t in tokens) if b]
    if any(b in touched for b in bases):
        return True
    v = str(value or "").strip().lower()
    if not outputs_lower:
        return False
    if not _tokens(v):  # e.g. rc = 1: the value cannot anchor the file, its name in an output must do
        return any(b in outputs_lower for b in bases)
    for b in bases:
        start, hits = 0, 0
        while hits < 200:
            i = outputs_lower.find(b, start)
            if i < 0:
                break
            if value_seen(v, outputs_lower[max(0, i - window): i + len(b) + window]):
                return True
            start, hits = i + len(b), hits + 1
    return False


def _computed_ok(computed_by: Any, ev: Evidence) -> bool:
    text = str(computed_by or "").strip()
    probes = [_base(t) for t in _PATHISH.findall(text) if len(_base(t)) >= 4]
    if not probes and len(text) >= 12:
        probes = [text[:60]]
    cmds = "\n".join(ev.commands)
    return any(p in cmds for p in probes)


# ------------------------------------------------------------------------------------------- servers

_MD5_HEX_RE = re.compile(r"^[0-9a-f]{32}$")
_MD5SUM_LINE_RE = re.compile(r"^([0-9a-fA-F]{32})\s+\S")
_BSD_MD5_RE = re.compile(r"^MD5\s*\([^)]*\)\s*=\s*([0-9a-fA-F]{32})$", re.IGNORECASE)
_EPOCH_RE = re.compile(r"^[0-9]+(?:\.[0-9]+)?$")
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_MD5_TRANSCRIPTION_MAX_DIFF = 3


def _normalize_claimed_md5(raw: Any) -> str:
    """Normalize an agent-supplied md5 (supports uppercase, `md5sum`, and BSD `MD5 (...) =` pastes)."""
    s = str(raw or "").strip()
    if not s:
        return ""
    m = _MD5SUM_LINE_RE.match(s)
    if m:
        return m.group(1).lower()
    m2 = _BSD_MD5_RE.match(s)
    if m2:
        return m2.group(1).lower()
    return s.lower()


def _parse_epoch(raw: Any) -> Optional[float]:
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        val = float(raw)
        return val if (val == val and abs(val) != float("inf")) else None
    s = str(raw).strip()
    if not s or not _EPOCH_RE.match(s):
        return None
    try:
        val = float(s)
    except ValueError:
        return None
    return val if (val == val and abs(val) != float("inf")) else None


def _local_mtime(path: str) -> Optional[float]:
    try:
        return float(os.stat(path).st_mtime)
    except OSError:
        return None


def _md5_hex_diff_count(claimed: str, actual: str) -> Optional[int]:
    c = claimed.strip().lower()
    a = actual.strip().lower()
    if not (_MD5_HEX_RE.match(c) and _MD5_HEX_RE.match(a)):
        return None
    return sum(1 for x, y in zip(c, a) if x != y)


def _transcription_diff(
    claimed: str, actual: str, mtime: Optional[float], effective_job_end: Optional[float]
) -> Optional[int]:
    """Return Hamming hex diff (`1..3`) when a mismatch qualifies as an info `md5_transcription`.

    Fails closed (returns None -> blocking `change_md5_mismatch`) if either digest is not 32 hex
    chars, diff > 3, `mtime` is unknown, `effective_job_end` is None, or `mtime > effective_job_end`.
    Note: `verify_report` defaults `job_end_epoch` to live call time for end-of-job checks when omitted.
    """
    diff = _md5_hex_diff_count(claimed, actual)
    if diff is None or diff < 1 or diff > _MD5_TRANSCRIPTION_MAX_DIFF:
        return None
    if mtime is None or effective_job_end is None:
        return None
    if mtime > effective_job_end:
        return None
    return diff


def _local_md5(path: str) -> str:
    p = Path(path)
    try:
        if p.is_dir():
            return "DIR"
        if not p.is_file():
            return "MISSING"
        h = hashlib.md5()
        with open(p, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return "UNREADABLE"


def _split_host(host: Any, path: str) -> tuple[str, str]:
    """Accept `<host>:/x/y` in the path when host is empty (the form used for sources)."""
    h = str(host or "").strip()
    m = re.match(r"^([A-Za-z][\w.\-]+):(/.*|~/.*)$", path)
    if m and (not h or m.group(1).lower() == h.lower()):
        return m.group(1), m.group(2)
    return h, path


def _where(host: str, path: str, hosts: list[str]) -> Optional[str]:
    """'local', an allowed ssh host (canonical spelling), or None (not checkable)."""
    if _CTRL.search(path) or path.startswith(("\\\\", "//")):
        return None
    if _is_local_path(path) or host.lower() in ("local", "localhost", "pc", "windows"):
        return "local" if _is_local_path(path) else None
    if not host and path.startswith(("/", "~/")) and hosts:
        return hosts[0]
    return next((h for h in hosts if h.lower() == host.lower()), None)


def _q_remote(path: str) -> str:
    return '"$HOME"/' + shlex.quote(path[2:]) if path.startswith("~/") else shlex.quote(path)


def remote_probe(host: str, md5_paths: Iterable[str], log_paths: Iterable[str], gq_ids: Iterable[str],
                 gq_root: str, timeout: float = 60.0) -> dict[tuple[str, str], str]:
    """One ssh round trip: {("MD5", path): md5|DIR|MISSING, ("MTIME", path): epoch, ("NOW", "."): epoch,
    ("LOG", path): OK|MISSING, ("GQ", id): state|MISSING}."""
    md5_list = list(md5_paths)
    lines = ["set +e"]
    if md5_list:
        lines.append(
            "n=\"$(date +%s.%N 2>/dev/null)\"; "
            "case \"$n\" in *[!0-9.]*|\"\"|*.*.*) n=\"$(date +%s 2>/dev/null)\";; esac; "
            "[ -n \"$n\" ] && printf 'NOW\\t.\\t%s\\n' \"$n\""
        )
    for p in md5_list:
        qp = _q_remote(p)
        sp = shlex.quote(p)
        lines.append(
            f"if [ -f {qp} ]; then "
            f"printf 'MD5\\t%s\\t%s\\n' {sp} \"$(md5sum < {qp} | cut -d' ' -f1)\"; "
            f"mt=\"$(stat -c '%.Y' {qp} 2>/dev/null)\"; "
            f"case \"$mt\" in *[!0-9.]*|\"\"|*.*.*) "
            f"mt=\"$(stat -c '%Y' {qp} 2>/dev/null || stat -f '%m' {qp} 2>/dev/null)\";; esac; "
            f"[ -n \"$mt\" ] && printf 'MTIME\\t%s\\t%s\\n' {sp} \"$mt\"; "
            f"elif [ -d {qp} ]; then printf 'MD5\\t%s\\tDIR\\n' {sp}; "
            f"else printf 'MD5\\t%s\\tMISSING\\n' {sp}; fi"
        )
    valid_gq_ids: list[str] = []
    for raw_j in dict.fromkeys(gq_ids):
        if isinstance(raw_j, bool) or not isinstance(raw_j, (str, int)):
            continue
        js = str(raw_j)
        if GQ_ID_RE.fullmatch(js) and ".." not in js:
            valid_gq_ids.append(js)
    # Probe GQ queue state BEFORE statting logs so forward lifecycle transitions (pending -> running -> done)
    # during the round trip cannot produce a false (LOG=MISSING, GQ=done) pair. Re-scan once on MISSING to
    # tolerate a concurrent backward move (e.g. running -> pending).
    if gq_root and valid_gq_ids:
        scan_dirs = " ".join(GQ_SCAN_DIRS)
        lines.append(f"_gq_root={_q_remote(gq_root)}")
        for j in valid_gq_ids:
            qj = shlex.quote(j)
            qjf = shlex.quote(j + ".json")
            lines.append(
                f"s=MISSING; for _pass in 1 2; do "
                f"for d in {scan_dirs}; do "
                f"if [ -e \"$_gq_root/$d/\"{qjf} ]; then s=\"$d\"; break; fi; "
                f"done; [ \"$s\" != MISSING ] && break; done; "
                f"printf 'GQ\\t%s\\t%s\\n' {qj} \"$s\""
            )
    for p in log_paths:
        lines.append(f"if [ -e {_q_remote(p)} ]; then printf 'LOG\\t%s\\tOK\\n' {shlex.quote(p)}; "
                     f"else printf 'LOG\\t%s\\tMISSING\\n' {shlex.quote(p)}; fi")
    if len(lines) == 1:
        return {}
    if not host or str(host).strip().startswith("-"):
        raise RuntimeError(f"invalid ssh host: {host!r}")
    proc = subprocess.Popen(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "--", host, "bash -s"],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            creationflags=_NO_WINDOW if os.name == "nt" else 0)
    try:
        out, err = proc.communicate(("\n".join(lines) + "\n").encode("utf-8"), timeout=timeout)
    except subprocess.TimeoutExpired:
        from .process_utils import kill_process_tree
        kill_process_tree(proc.pid)
        try:
            proc.communicate(timeout=5)
        except Exception:  # noqa: BLE001 - pipes held by an escaped child: give up on them
            pass
        raise RuntimeError(f"ssh {host} timed out after {timeout:.0f}s")
    res: dict[tuple[str, str], str] = {}
    for raw in out.decode("utf-8", "replace").splitlines():
        parts = raw.split("\t")
        if len(parts) == 3:
            k_kind, k_id, val = parts[0], parts[1], parts[2].strip()
            if k_kind == "GQ" and val and val != "MISSING":
                norm_st, _ = classify_gq_state(val, None, None)
                val = norm_st if norm_st != "missing" else val
            res[(k_kind, k_id)] = val
    if not res and proc.returncode != 0:
        raise RuntimeError(f"ssh {host} failed (exit {proc.returncode}): "
                           f"{err.decode('utf-8', 'replace').strip()[-200:]}")
    return res


_STATE_WORDS = {"pending": 0, "queued": 0, "submitted": 0, "waiting": 0, "running": 1, "started": 1,
                "done": 2, "finished": 2, "completed": 2, "success": 2, "succeeded": 2, "failed": 2, "archive": 2}
# Rank table for normalized queue states returned by `remote_probe` (kept separate from `_STATE_WORDS` so
# prose matching in `_claimed_state` never matches substrings like "already" -> "ready").
_GQ_ACTUAL_RANK: dict[str, int] = {
    "pending": 0, "ready": 0, "blocked": 0, "held": 0, "hold": 0,
    "running": 1,
    "done": 2, "failed": 2, "cancelled": 2, "canceled": 2, "archived": 2, "archive": 2,
}
_GQ_LOG_PENDING_STATES: frozenset[str] = GQ_NON_TERMINAL_DIRS
_FINISHED_OK = ("done", "finished", "completed", "success", "succeeded")


def _gq_state_mismatch(actual: str, claimed: Optional[str]) -> bool:
    """True when observed queue state contradicts the agent's claimed state (unknown states never mismatch)."""
    actual_l = actual.lower()
    if actual_l == "failed" and claimed != "failed":
        return True
    if claimed and claimed in _STATE_WORDS and actual_l in _GQ_ACTUAL_RANK:
        return _GQ_ACTUAL_RANK[actual_l] < _STATE_WORDS[claimed]
    return False


def _claimed_state(text: Any) -> Optional[str]:
    """The state word that occurs first in the agent's text ('running (submitted 10:02)' -> running)."""
    t = str(text or "").strip().lower()
    hits = [(t.find(k), k) for k in _STATE_WORDS if t.find(k) >= 0]
    return min(hits)[1] if hits else None


# ------------------------------------------------------------------------------------------- moved / renamed paths

_MOVE_VERB_RE = re.compile(
    r"(?:\b(?:moved|renamed|archived|deleted|removed|purged|cleaned\s+up|relocated|trashed)\b|"
    r"移动|重命名|归档|删除|移除|清理)",
    re.IGNORECASE,
)
_INNER_CODE_EDIT_RE = re.compile(
    r"\b(?:removed|deleted|renamed|moved|cleaned\s+up|purged)\s+"
    r"(?:unused|dead|extra|debug|duplicate|redundant|commented|trailing|stale|old|obsolete|broken|legacy|some|the|an?|all)?\s*"
    r"(?:helper|helpers|function|functions|func|method|methods|class|classes|variable|variables|var|vars|"
    r"arg|args|argument|arguments|parameter|parameters|param|params|import|imports|line|lines|comment|comments|"
    r"print|prints|field|fields|key|keys|flag|flags|option|options|check|checks|test|tests|code|branch|block|"
    r"warning|warnings|bug|typo|docstring|whitespace|log\s+statement|statement|statements|logic|call|calls|"
    r"column|columns|entry\s+from|reference|references|dependency|dependencies)\b",
    re.IGNORECASE,
)
_FILE_LEVEL_MOVE_RE = re.compile(
    r"(?:^\s*(?:moved|renamed|archived|deleted|removed|relocated|purged|cleaned\s+up|trashed)\b|"
    r"\b(?:file|dir|directory|folder|path|run|runs|snapshot|checkpoint|ckpt|record|job|queue|artifact|archive|log|script|backup|tree|symlink|it)\s+"
    r"(?:was\s+|has\s+been\s+)?(?:moved|renamed|archived|deleted|removed|relocated|purged|trashed)\b|"
    r"\b(?:moved|renamed|archived|relocated)\s+(?:to|into|as|->|=>|→)\b|"
    r"(?:已)?(?:移动|重命名|归档|删除|移除))",
    re.IGNORECASE,
)
_DELETE_VERB_RE = re.compile(r"(?:\b(?:deleted|removed|purged|cleaned\s+up|trashed)\b|删除|移除|清理)", re.IGNORECASE)
_ARCHIVE_VERB_RE = re.compile(r"(?:\b(?:archived|archive)\b|归档)", re.IGNORECASE)
_WHAT_DEST_RE = re.compile(
    r"(?:\b(?:to|into|as)\b|->|=>|→)\s*['\"`]?((?:[A-Za-z][\w.\-]+:)?(?:[A-Za-z]:[/\\]|/|~/|\./)[^\s'\"`),;]+)",
    re.IGNORECASE,
)
_PERL_SUBST_RE = re.compile(r"^s(.)((?:\\.|(?!\1).)*)\1((?:\\.|(?!\1).)*)\1([a-z]*)$")
_UNSAFE_REGEX_RE = re.compile(r"\(\?|\\[1-9]|(?:\([^()]*[*+?{][^()]*\))\s*[*+?{]|[*+?}]\s*[*+?{]")
_PY_MOVE_RE = re.compile(
    r"\b(?:shutil\.move|os\.(?:rename|replace|renames))\s*\(\s*[rRuU]?(['\"])([^'\"]+)\1\s*,\s*[rRuU]?(['\"])([^'\"]+)\3"
)
_PATH_VAR_RE = re.compile(r"\$|\$\{|\$\(|`")
_PATH_CTORS = frozenset({"Path", "PurePath", "PosixPath", "WindowsPath"})


def _is_unsafe_local_md5_path(path: str) -> bool:
    s = str(path or "").strip()
    return not s or bool(_CTRL.search(s)) or s.startswith(("\\\\", "//"))


def _safe_perl_pattern(pat: str) -> bool:
    return bool(pat) and len(pat) <= 80 and not _UNSAFE_REGEX_RE.search(pat)


def _canon_host_key(host: str, hosts: list[str]) -> str:
    h = (host or "").strip()
    if not h or h.lower() in ("local", "localhost", "pc", "windows"):
        return "local"
    for cand in hosts:
        if cand.lower() == h.lower():
            return cand
    return h


def _norm_move_path(path: str, *, is_local: bool, cwd: Optional[str] = None) -> tuple[str, bool]:
    """Return `(normalized_path, has_trailing_slash)` preserving case for remote POSIX paths."""
    raw = str(path or "").strip().strip("'\"`")
    if not raw:
        return "", False
    p = raw.replace("\\", "/")
    trailing = p.endswith("/") and p not in ("/",) and not re.fullmatch(r"[A-Za-z]:/", p)
    if cwd and not _is_local_path(p) and not p.startswith(("/", "~/", "//")):
        base = cwd.replace("\\", "/").rstrip("/")
        if base:
            p = f"{base}/{p}"
    has_glob = any(c in p for c in "*?")
    if not has_glob:
        m_drv = re.match(r"^([A-Za-z]:)(/.*)?$", p)
        if m_drv:
            rest = posixpath.normpath(m_drv.group(2) or "/")
            p = m_drv.group(1) + (rest if rest.startswith("/") else "/" + rest)
        elif p.startswith("~/"):
            rest = posixpath.normpath(p[2:])
            p = "~" if rest == "." else f"~/{rest}"
        elif p.startswith("//"):
            rest = posixpath.normpath("/" + p.lstrip("/"))
            p = "/" + rest
        elif p.startswith("/"):
            p = posixpath.normpath(p)
        else:
            p = posixpath.normpath(p)
            if p == ".":
                p = ""
    else:
        p = re.sub(r"(?<!^)/+", "/", p)
        if not trailing and p not in ("/",) and not re.fullmatch(r"[A-Za-z]:/", p):
            p = p.rstrip("/")
    if not re.fullmatch(r"([A-Za-z]:)?/", p):
        p = p.rstrip("/")
    return p, trailing


def _join_dir_base(dst_dir: str, src_path: str) -> str:
    b = _base(src_path)
    if not b:
        return dst_dir
    if dst_dir in ("/",) or re.fullmatch(r"[A-Za-z]:/", dst_dir):
        return dst_dir + b
    return dst_dir.rstrip("/") + "/" + b


def _is_path_obj_expr(node: ast.AST, path_vars: dict[str, Optional[str]]) -> bool:
    """True only when `node` is a `pathlib.Path(...)` constructor, derived via `/`, or a variable assigned from one."""
    if isinstance(node, ast.Name):
        return node.id in path_vars
    if isinstance(node, ast.Call):
        fn = node.func
        if isinstance(fn, ast.Name) and fn.id in _PATH_CTORS:
            return True
        if isinstance(fn, ast.Attribute) and fn.attr in _PATH_CTORS:
            return True
        return False
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        return _is_path_obj_expr(node.left, path_vars)
    return False


def _collect_path_vars(tree: ast.AST) -> dict[str, Optional[str]]:
    """Map variable names statically assigned from `Path(...)` expressions to their resolved string (if constant)."""
    pvars: dict[str, Optional[str]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if _is_path_obj_expr(node.value, pvars):
                pvars[node.targets[0].id] = _py_const_path(node.value, pvars)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
            if _is_path_obj_expr(node.value, pvars):
                pvars[node.target.id] = _py_const_path(node.value, pvars)
    return pvars


def _py_const_path(node: ast.AST, path_vars: Optional[dict[str, Optional[str]]] = None) -> Optional[str]:
    """Extract a constant string path from an AST expression (literal, os.path.join, Path / literal)."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if path_vars and isinstance(node, ast.Name) and node.id in path_vars:
        return path_vars[node.id]
    if isinstance(node, ast.Call):
        fn = node.func
        name = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else "")
        if name in (*_PATH_CTORS, "str") and len(node.args) == 1 and not node.keywords:
            return _py_const_path(node.args[0], path_vars)
        if name == "join" and node.args and not node.keywords:
            parts = [_py_const_path(a, path_vars) for a in node.args]
            if all(p is not None for p in parts):
                return "/".join(p.replace("\\", "/").rstrip("/") if i == 0 else p.replace("\\", "/").strip("/")
                                for i, p in enumerate(parts) if p is not None and p)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        left = _py_const_path(node.left, path_vars)
        right = _py_const_path(node.right, path_vars)
        if left is not None and right is not None:
            return left.replace("\\", "/").rstrip("/") + "/" + right.replace("\\", "/").lstrip("/")
    return None


def _extract_python_moves(code: str, host: str, cwd: Optional[str]) -> list[tuple[str, str, Optional[str], Optional[str], bool]]:
    """Extract `(src_host, src, dst_host, dst_or_none, dst_is_dir)` from Python code via AST (with regex fallback)."""
    is_local = host == "local"
    out: list[tuple[str, str, Optional[str], Optional[str], bool]] = []
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(code)
    except SyntaxError:
        for m in _PY_MOVE_RE.finditer(code):
            sp, _ = _norm_move_path(m.group(2), is_local=is_local, cwd=cwd)
            dp, dt = _norm_move_path(m.group(4), is_local=is_local, cwd=cwd)
            if sp:
                out.append((host, sp, host if dp else None, dp or None, dt))
        return out

    path_vars = _collect_path_vars(tree)
    imported_moves: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            for alias in node.names:
                asname = alias.asname or alias.name
                if (mod == "shutil" and alias.name == "move") or (
                        mod == "os" and alias.name in ("rename", "replace", "renames")):
                    imported_moves.add(asname)

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fn = node.func
        src_node: Optional[ast.AST] = None
        dst_node: Optional[ast.AST] = None
        is_shutil_move = False
        if isinstance(fn, ast.Attribute) and isinstance(fn.value, ast.Name):
            if fn.value.id == "shutil" and fn.attr == "move":
                is_shutil_move = True
                src_node = node.args[0] if len(node.args) >= 1 else next((k.value for k in node.keywords if k.arg == "src"), None)
                dst_node = node.args[1] if len(node.args) >= 2 else next((k.value for k in node.keywords if k.arg == "dst"), None)
            elif fn.value.id == "os" and fn.attr in ("rename", "replace", "renames"):
                src_node = node.args[0] if len(node.args) >= 1 else next((k.value for k in node.keywords if k.arg in ("src", "old")), None)
                dst_node = node.args[1] if len(node.args) >= 2 else next((k.value for k in node.keywords if k.arg in ("dst", "new")), None)
        if src_node is None and isinstance(fn, ast.Attribute) and fn.attr in ("rename", "replace"):
            # Only treat `.rename` / `.replace` as filesystem move on a genuine `Path(...)` receiver
            if _is_path_obj_expr(fn.value, path_vars):
                src_node = fn.value
                dst_node = node.args[0] if len(node.args) >= 1 else next((k.value for k in node.keywords if k.arg == "target"), None)
        elif src_node is None and isinstance(fn, ast.Name) and fn.id in imported_moves:
            is_shutil_move = fn.id == "move"
            src_node = node.args[0] if len(node.args) >= 1 else next((k.value for k in node.keywords if k.arg in ("src", "old")), None)
            dst_node = node.args[1] if len(node.args) >= 2 else next((k.value for k in node.keywords if k.arg in ("dst", "new")), None)
        if src_node is None:
            continue
        raw_src = _py_const_path(src_node, path_vars)
        if not raw_src:
            continue
        sp, _ = _norm_move_path(raw_src, is_local=is_local, cwd=cwd)
        if not sp:
            continue
        raw_dst = _py_const_path(dst_node, path_vars) if dst_node is not None else None
        if raw_dst:
            dp, dt = _norm_move_path(raw_dst, is_local=is_local, cwd=cwd)
            if dp:
                dst_final = _join_dir_base(dp, sp) if (dt and is_shutil_move) else dp
                out.append((host, sp, host, dst_final, dt or is_shutil_move))
                continue
        out.append((host, sp, None, None, False))
    return out


def _update_str_cwd(args: list[str], cwd: Optional[str], *, is_local: bool) -> Optional[str]:
    if not args or cmd_name(args[0]) not in ("cd", "set-location", "sl", "pushd"):
        return cwd
    target = next((a for a in args[1:] if not a.startswith("-")), None)
    if not target or target == "-" or _PATH_VAR_RE.search(target):
        return cwd
    norm, _ = _norm_move_path(target, is_local=is_local, cwd=cwd)
    return norm or cwd


def _extract_shell_moves(
    text: str,
    *,
    host: str,
    hosts: list[str],
    dialect: str,
    cwd: Optional[str] = None,
    depth: int = 0,
) -> tuple[list[tuple[str, str, Optional[str], Optional[str], bool]], Optional[str]]:
    """Extract move operations from shell text, tracking `cd` across segments.

    Each tuple is `(src_host, src_path, dst_host_or_none, dst_path_or_none, dst_maybe_dir)`.
    """
    if depth > 4 or not text.strip():
        return [], cwd
    is_local = host == "local"
    moves: list[tuple[str, str, Optional[str], Optional[str], bool]] = []
    cur_cwd = cwd

    def add_mv_pairs(srcs: list[str], raw_dst: str, *, force_dir: bool, base_cwd: Optional[str]) -> None:
        if not raw_dst or _PATH_VAR_RE.search(raw_dst):
            for s in srcs:
                if s and not _PATH_VAR_RE.search(s):
                    sp, _ = _norm_move_path(s, is_local=is_local, cwd=base_cwd)
                    if sp:
                        moves.append((host, sp, None, None, False))
            return
        dp, dt = _norm_move_path(raw_dst, is_local=is_local, cwd=base_cwd)
        if not dp:
            return
        as_dir = force_dir or dt or len(srcs) > 1
        for s in srcs:
            if not s or _PATH_VAR_RE.search(s):
                continue
            sp, _ = _norm_move_path(s, is_local=is_local, cwd=base_cwd)
            if not sp:
                continue
            final_dst = _join_dir_base(dp, sp) if (as_dir and not any(c in sp for c in "*?")) else dp
            moves.append((host, sp, host, final_dst, not as_dir))

    for seg in split_segments(text, split_pipe=True, dialect=dialect):
        toks = shell_tokens(seg, dialect=dialect)
        args, _ = split_redirections(toks)
        if dialect != "posix" and args and args[0] == "&":
            args = args[1:]
        args = strip_command_wrappers(args)
        if not args:
            continue
        cn = cmd_name(args[0])
        if cn in ("cd", "set-location", "sl", "pushd"):
            cur_cwd = _update_str_cwd(args, cur_cwd, is_local=is_local)
            continue

        if is_local and cn == "ssh":
            ssh_info = unwrap_ssh(args)
            if ssh_info and ssh_info[1]:
                rhost = _canon_host_key(ssh_info[0], hosts)
                sub, _ = _extract_shell_moves(
                    ssh_info[1], host=rhost, hosts=hosts, dialect="posix", cwd=None, depth=depth + 1,
                )
                moves.extend(sub)
            continue

        if cn in _SHELL_INTERPS:
            for idx, tok in enumerate(args[1:], 1):
                if tok == "--":
                    break
                if (tok == "-c" or (tok.startswith("-") and not tok.startswith("--") and "c" in tok[1:])) and idx + 1 < len(args):
                    sub, _ = _extract_shell_moves(
                        args[idx + 1], host=host, hosts=hosts, dialect="posix", cwd=cur_cwd, depth=depth + 1,
                    )
                    moves.extend(sub)
                    break
            continue

        if cn in _PS_INTERPS:
            for idx, tok in enumerate(args[1:], 1):
                if tok.lower() in ("-command", "-c") and idx + 1 < len(args):
                    sub, _ = _extract_shell_moves(
                        args[idx + 1], host=host, hosts=hosts, dialect="pwsh", cwd=cur_cwd, depth=depth + 1,
                    )
                    moves.extend(sub)
                    break
            continue

        if _PY_INTERP_RE.match(cn):
            for idx, tok in enumerate(args[1:], 1):
                if tok == "-c" and idx + 1 < len(args):
                    moves.extend(_extract_python_moves(args[idx + 1], host, cur_cwd))
                    break
            continue

        # mv / Move-Item / mi / move
        if cn in ("mv", "move-item", "mi", "move"):
            t_dir = _flag_value(args[1:], "-t") or _flag_value(args[1:], "--target-directory")
            ps_dst = _flag_value(args[1:], "-destination")
            ps_src = _flag_value(args[1:], "-path") or _flag_value(args[1:], "-literalpath")
            pos = _positional_args(
                args[1:],
                {"-t", "--target-directory", "-S", "--suffix", "--backup",
                 "-destination", "-path", "-literalpath", "-filter", "-include", "-exclude"},
            )
            if t_dir is not None:
                add_mv_pairs(pos, t_dir, force_dir=True, base_cwd=cur_cwd)
            elif ps_dst is not None:
                srcs = ([ps_src] if ps_src else []) + pos
                add_mv_pairs(srcs, ps_dst, force_dir=False, base_cwd=cur_cwd)
            elif ps_src is not None and len(pos) >= 1:
                add_mv_pairs([ps_src], pos[0], force_dir=False, base_cwd=cur_cwd)
            elif len(pos) >= 2:
                add_mv_pairs(pos[:-1], pos[-1], force_dir=False, base_cwd=cur_cwd)
            continue

        # Rename-Item / rni
        if cn in ("rename-item", "rni"):
            ps_src = _flag_value(args[1:], "-path") or _flag_value(args[1:], "-literalpath")
            ps_new = _flag_value(args[1:], "-newname")
            pos = _positional_args(args[1:], {"-path", "-literalpath", "-newname"})
            src = ps_src or (pos[0] if pos else None)
            new_name = ps_new or (pos[1] if (ps_src is None and len(pos) >= 2) else (pos[0] if (ps_src and pos) else None))
            if src and not _PATH_VAR_RE.search(src):
                sp, _ = _norm_move_path(src, is_local=is_local, cwd=cur_cwd)
                if sp and new_name and not _PATH_VAR_RE.search(new_name):
                    nn = new_name.replace("\\", "/").strip("/")
                    if "/" in nn or _is_local_path(nn):
                        dp, _ = _norm_move_path(nn, is_local=is_local, cwd=cur_cwd)
                    else:
                        parent = sp.rsplit("/", 1)[0] if "/" in sp else ""
                        dp = f"{parent}/{nn}" if parent else nn
                    moves.append((host, sp, host, dp or None, False))
                elif sp:
                    moves.append((host, sp, None, None, False))
            continue

        # git [-C <dir>] mv <src...> <dst>
        if cn == "git":
            git_cwd = cur_cwd
            j = 1
            while j < len(args):
                t = args[j]
                if t == "-C" and j + 1 < len(args):
                    nc, _ = _norm_move_path(args[j + 1], is_local=is_local, cwd=git_cwd)
                    if nc:
                        git_cwd = nc
                    j += 2
                    continue
                if t in ("-c", "--git-dir", "--work-tree", "--namespace"):
                    j += 2
                    continue
                if t.startswith("-"):
                    j += 1
                    continue
                break
            if j < len(args) and args[j] == "mv":
                pos = _positional_args(args[j + 1:], set())
                if len(pos) >= 2:
                    add_mv_pairs(pos[:-1], pos[-1], force_dir=False, base_cwd=git_cwd)
            continue

        # rename (util-linux `rename from to files...` or Perl `rename 's/old/new/' files...`)
        if cn == "rename":
            pos = _positional_args(args[1:], {"-e", "-E"})
            expr_flag = _flag_value(args[1:], "-e")
            if expr_flag is not None:
                pos = [expr_flag] + pos
            if len(pos) >= 2:
                m_sub = _PERL_SUBST_RE.match(pos[0])
                if m_sub:
                    pat_s, repl_s, rflags = m_sub.group(2), m_sub.group(3), m_sub.group(4)
                    files_arg = pos[1:]
                    for s in files_arg:
                        if _PATH_VAR_RE.search(s):
                            continue
                        sp, _ = _norm_move_path(s, is_local=is_local, cwd=cur_cwd)
                        if not sp:
                            continue
                        dp: Optional[str] = None
                        try:
                            if _safe_perl_pattern(pat_s) and len(repl_s) <= 80:
                                re_fl = re.IGNORECASE if "i" in rflags else 0
                                cand = re.sub(pat_s, repl_s, sp, count=0 if "g" in rflags else 1, flags=re_fl)
                                if cand != sp:
                                    dp = cand
                        except re.error:
                            dp = None
                        moves.append((host, sp, host if dp else None, dp, False))
                elif len(pos) >= 3:
                    old_sub, new_sub = pos[0], pos[1]
                    for s in pos[2:]:
                        if _PATH_VAR_RE.search(s):
                            continue
                        sp, _ = _norm_move_path(s, is_local=is_local, cwd=cur_cwd)
                        if not sp:
                            continue
                        cand = sp.replace(old_sub, new_sub, 1) if old_sub and old_sub in sp else None
                        moves.append((host, sp, host if cand else None, cand, False))
            continue

        # rsync --remove-source-files / --remove-sent-files
        if cn == "rsync" and any(a in ("--remove-source-files", "--remove-sent-files") for a in args[1:]):
            tr = parse_transfer_args(args)
            if tr is not None:
                _, srcs, raw_dst = tr
                rs_dst = is_remote_spec(raw_dst)
                d_host = _canon_host_key(rs_dst[0], hosts) if rs_dst is not None else host
                d_raw = rs_dst[1] if rs_dst is not None else raw_dst
                dp, dt = ("", False) if _PATH_VAR_RE.search(d_raw) else _norm_move_path(
                    d_raw, is_local=(d_host == "local"), cwd=(cur_cwd if d_host == host else None),
                )
                as_dir = dt or len(srcs) > 1
                for s in srcs:
                    rs_src = is_remote_spec(s)
                    s_host = _canon_host_key(rs_src[0], hosts) if rs_src is not None else host
                    s_raw = rs_src[1] if rs_src is not None else s
                    if not s_raw or _PATH_VAR_RE.search(s_raw):
                        continue
                    sp, _ = _norm_move_path(
                        s_raw, is_local=(s_host == "local"), cwd=(cur_cwd if s_host == host else None),
                    )
                    if not sp:
                        continue
                    if dp:
                        fd = _join_dir_base(dp, sp) if (as_dir and not any(c in sp for c in "*?")) else dp
                        moves.append((s_host, sp, d_host, fd, not as_dir))
                    else:
                        moves.append((s_host, sp, None, None, False))
            continue

        # tar ... --remove-files
        if cn == "tar" and "--remove-files" in args[1:]:
            arch: Optional[str] = None
            tar_cwd = cur_cwd
            tar_srcs: list[str] = []
            j = 1
            while j < len(args):
                t = args[j]
                if t == "--":
                    tar_srcs.extend(args[j + 1:])
                    break
                if t in ("-f", "--file") and j + 1 < len(args):
                    arch = args[j + 1]
                    j += 2
                    continue
                if t.startswith("--file="):
                    arch = t.split("=", 1)[1]
                    j += 1
                    continue
                if t in ("-C", "--directory") and j + 1 < len(args):
                    nc, _ = _norm_move_path(args[j + 1], is_local=is_local, cwd=tar_cwd)
                    if nc:
                        tar_cwd = nc
                    j += 2
                    continue
                if t.startswith("--directory="):
                    nc, _ = _norm_move_path(t.split("=", 1)[1], is_local=is_local, cwd=tar_cwd)
                    if nc:
                        tar_cwd = nc
                    j += 1
                    continue
                if t.startswith("-") and not t.startswith("--") and "f" in t[1:]:
                    fpos = t.find("f", 1)
                    if fpos == len(t) - 1 and j + 1 < len(args):
                        arch = args[j + 1]
                        j += 2
                    else:
                        arch = t[fpos + 1:]
                        j += 1
                    continue
                if j == 1 and not t.startswith("-") and "f" in t and all(ch in "cxturdzjJaAvVfkpPhW" for ch in t):
                    if j + 1 < len(args):
                        arch = args[j + 1]
                        j += 2
                        continue
                if t in ("-T", "--files-from", "-X", "--exclude-from", "--exclude", "--transform", "--xform"):
                    j += 2
                    continue
                if t.startswith("-"):
                    j += 1
                    continue
                tar_srcs.append((tar_cwd, t))  # type: ignore[arg-type]
                j += 1
            dp_arch: Optional[str] = None
            if arch and arch != "-" and not _PATH_VAR_RE.search(arch):
                dp_a, _ = _norm_move_path(arch, is_local=is_local, cwd=cur_cwd)
                dp_arch = dp_a or None
            for item in tar_srcs:
                s_cwd, s_raw = item if isinstance(item, tuple) else (tar_cwd, item)
                if not s_raw or _PATH_VAR_RE.search(s_raw):
                    continue
                sp, _ = _norm_move_path(s_raw, is_local=is_local, cwd=s_cwd)
                if sp:
                    moves.append((host, sp, host if dp_arch else None, dp_arch, False))
            continue

    return moves, cur_cwd


def _script_remote_hosts(spath: str, ev: Evidence, hosts: list[str]) -> list[str]:
    found: list[str] = []
    for inv in ev.remote_script_cmds.get(spath) or []:
        for seg in split_segments(inv, split_pipe=True, dialect="pwsh"):
            args, _ = split_redirections(shell_tokens(seg, dialect="pwsh"))
            info = unwrap_ssh(strip_command_wrappers(args))
            if info:
                h = _canon_host_key(info[0], hosts)
                if h not in found:
                    found.append(h)
    if not found and hosts:
        found.append(hosts[0])
    return found


def _extract_moves(
    ev: Evidence, hosts: list[str], workspace_dir: Optional[str]
) -> list[tuple[str, str, Optional[str], Optional[str], bool]]:
    moves: list[tuple[str, str, Optional[str], Optional[str], bool]] = []
    for cmd in ev.commands:
        sub, _ = _extract_shell_moves(cmd, host="local", hosts=hosts, dialect="pwsh", cwd=workspace_dir)
        moves.extend(sub)
    for spath, text in ev.scripts.items():
        kind = _script_kind(spath, text)
        targets: list[str] = []
        if spath in ev.local_scripts:
            targets.append("local")
        if spath in ev.remote_scripts:
            targets.extend(_script_remote_hosts(spath, ev, hosts))
        for thost in dict.fromkeys(targets):
            scwd = workspace_dir if thost == "local" else None
            if kind == "python":
                moves.extend(_extract_python_moves(text, thost, scwd))
                for ln in _iter_exec_lines(spath, text):
                    sub, _ = _extract_shell_moves(ln, host=thost, hosts=hosts, dialect="posix", cwd=scwd)
                    moves.extend(sub)
            elif kind == "shell":
                sdialect = "pwsh" if (thost == "local" and Path(spath).suffix.lower() in (".ps1", ".psm1", ".bat", ".cmd")) else "posix"
                cur = scwd
                for ln in _iter_exec_lines(spath, text):
                    sub, cur = _extract_shell_moves(ln, host=thost, hosts=hosts, dialect=sdialect, cwd=cur)
                    moves.extend(sub)
    return moves


def _cmp_key(path: str, is_local: bool) -> str:
    return path.lower() if is_local else path


def _match_single_move(
    cur_host: str,
    cur_path: str,
    move: tuple[str, str, Optional[str], Optional[str], bool],
) -> Optional[tuple[int, Optional[str], Optional[str], bool]]:
    """Return `(priority, dst_host, dst_path, dst_maybe_dir)` where 0=exact, 1=parent-dir, 2=glob."""
    src_host, src_path, dst_host, dst_path, dst_maybe_dir = move
    if src_host.lower() != cur_host.lower():
        return None
    is_local = cur_host == "local"
    ck = _cmp_key(cur_path, is_local)
    sk = _cmp_key(src_path, is_local)
    if not sk:
        return None
    # Require anchored source path (skip bare/relative sources whose cwd was unknown).
    if not (_is_local_path(src_path) or src_path.startswith(("/", "~/", "//"))):
        return None
    # Exact match (highest priority)
    if ck == sk:
        return 0, dst_host, dst_path, dst_maybe_dir
    # Parent directory moved
    prefix = sk if sk in ("/",) or re.fullmatch(r"[a-z]:/", sk) else sk + "/"
    if ck.startswith(prefix) and not any(c in sk for c in "*?"):
        rel = cur_path[len(prefix):]
        if dst_path:
            new_p = (dst_path.rstrip("/") + "/" + rel) if rel else dst_path
            return 1, dst_host, new_p, False
        return 1, None, None, False
    # Segment-by-segment glob match on source (`*` never crosses `/`)
    if any(c in sk for c in "*?"):
        s_parts = sk.split("/")
        c_parts = ck.split("/")
        if len(s_parts) == len(c_parts) and all(
                (sp == cp if not sp else _seg_matches_literal(sp, cp)) for sp, cp in zip(s_parts, c_parts)):
            if dst_path:
                return 2, dst_host, _join_dir_base(dst_path, cur_path) if _base(dst_path) != _base(cur_path) else dst_path, dst_maybe_dir
            return 2, None, None, False
    return None


def _find_moved_destination(
    where: str,
    path: str,
    moves: list[tuple[str, str, Optional[str], Optional[str], bool]],
    *,
    workspace_dir: Optional[str] = None,
    allowed_hosts: Optional[set[str]] = None,
) -> tuple[bool, Optional[str], Optional[str], bool]:
    """Follow up to 4 hops of recorded moves starting from `(where, path)`.

    Prefers exact matches over parent-directory matches over glob matches. Stops cleanly if a move
    targets a host outside `allowed_hosts` (leaving `final_host=None, final_path=None`).
    """
    cur_host = where
    cur_cwd = workspace_dir if where == "local" else None
    cur_path, _ = _norm_move_path(path, is_local=(where == "local"), cwd=cur_cwd)
    if not cur_path:
        return False, None, None, False
    moved = False
    maybe_dir = False
    used: set[int] = set()
    for _ in range(4):
        best_prio = 99
        step_hit: Optional[tuple[Optional[str], Optional[str], bool]] = None
        step_idx = -1
        for idx, mv in enumerate(moves):
            if idx in used:
                continue
            res = _match_single_move(cur_host, cur_path, mv)
            if res is not None and res[0] < best_prio:
                best_prio = res[0]
                step_hit = (res[1], res[2], res[3])
                step_idx = idx
                if best_prio == 0:
                    break
        if step_hit is None:
            break
        used.add(step_idx)
        moved = True
        nxt_host, nxt_path, nxt_maybe_dir = step_hit
        if not nxt_host or not nxt_path:
            return True, None, None, False
        if nxt_host != "local":
            if nxt_host.startswith("-") or (allowed_hosts is not None and nxt_host.lower() not in allowed_hosts):
                return True, None, None, False
        cur_host, cur_path, maybe_dir = nxt_host, nxt_path, nxt_maybe_dir
    if not moved:
        return False, None, None, False
    return True, cur_host, cur_path, maybe_dir


def _clause_describes_file_move(text: str) -> bool:
    s = str(text or "").strip()
    if not s or not _MOVE_VERB_RE.search(s):
        return False
    if _WHAT_DEST_RE.search(s):
        return True
    if _INNER_CODE_EDIT_RE.search(s):
        return False
    return bool(_FILE_LEVEL_MOVE_RE.search(s))


def _report_indicates_moved(
    where: str, path: str, what: str, summary: str, hosts: list[str]
) -> tuple[bool, Optional[str], Optional[str], str]:
    """Check whether `change.what` (or a `summary` clause naming this file) states the file/dir itself
    was moved, archived, or deleted (ignoring inner code edits like 'removed unused helper').

    Returns `(indicated, dst_host, dst_path, fallback_label)`.
    """
    text = str(what or "").strip()
    matched_text = ""
    if _clause_describes_file_move(text):
        matched_text = text
    else:
        base = _base(path)
        if summary and len(base) >= 5 and base.lower() in summary.lower():
            b_re = re.escape(base)
            file_sum_re = re.compile(
                rf"(?:\b{b_re}\b\s+(?:was\s+|has\s+been\s+)?(?:moved|renamed|archived|deleted|removed|relocated|purged)\b|"
                rf"\b(?:moved|renamed|archived|deleted|removed|relocated|purged)\s+(?:old\s+|stale\s+)?(?:file\s+|dir\s+|directory\s+)?[^\s,;]*{b_re}\b)",
                re.IGNORECASE,
            )
            for clause in re.split(r"[.;!\n。；！]+", summary):
                if file_sum_re.search(clause) and not _INNER_CODE_EDIT_RE.search(clause):
                    matched_text = clause
                    break
    if not matched_text:
        return False, None, None, ""
    if _DELETE_VERB_RE.search(matched_text):
        label = "(deleted)"
    elif _ARCHIVE_VERB_RE.search(matched_text):
        label = "(archived)"
    else:
        label = "(moved)"
    dm = _WHAT_DEST_RE.search(matched_text)
    if dm:
        raw_d = dm.group(1).rstrip(".,;:")
        dh, dp = _split_host("", raw_d)
        dst_host = _where(dh, dp, hosts) if dh else where
        if dst_host is not None and not _PATH_VAR_RE.search(dp):
            np, _ = _norm_move_path(dp, is_local=(dst_host == "local"))
            if np and _cmp_key(np, dst_host == "local") != _cmp_key(
                    _norm_move_path(path, is_local=(where == "local"))[0], where == "local"):
                return True, dst_host, np, label
    return True, None, None, label


# ------------------------------------------------------------------------------------------- scope / safety

_MUTATING = re.compile(
    r"(?:^|[\s'\"(`])(?:rm|rmdir|mv|cp|rsync|chmod|chown|mkdir|touch|truncate|tee|ln|scp|dd|install)\s|\b(?:sed|perl)\s+-i|"
    r"\bgq\s+(?:submit|cancel|rm|del|kill|hold|release|edit|retry|requeue)|"
    r"\bgit\s+(?:commit|push|reset|checkout|restore|clean|apply)|\b(?:pip|conda|apt|apt-get)\s+install|"
    r"\b(?:Remove-Item|Move-Item|Copy-Item|Set-Content|Add-Content|Out-File|New-Item|Rename-Item|"
    r"Export-Csv|Export-Clixml|Start-Transcript|Expand-Archive|Compress-Archive)\b",
    re.IGNORECASE)
_REDIRECT = re.compile(r"(?<![\d&>2-])>{1,2}\s*([^\s&|;'\"]+)")
_BLANKET = re.compile(
    r"\bpkill\b|\bkillall\b|\bfuser\s+-k|"
    r"(?:^|[;&|\s'\"])kill\s+(?:-[A-Za-z0-9]+\s+)*(?:--\s+)?(?:-1|0|-\d{2,})(?=$|[\s;&|'\"])",
    re.IGNORECASE,
)
_SUDO = re.compile(r"(?:^|[;&|\s'\"])sudo\s", re.IGNORECASE)
_REMOTE = re.compile(r"(?:^|[;&|\s'\"])(?:ssh|scp|rsync|sftp)\s", re.IGNORECASE)
_SEGMENT = re.compile(r"\|\||&&|[;|\n]")
_OTHER_JOB_ID_RE = re.compile(r"wf_\d{8}_\d{6}_[0-9a-f]{6}", re.IGNORECASE)
_PROTECTED_JOB_FILES = frozenset({
    "spec.json", "status.json", "stream.ndjson", "full_result.json", "prompt.md",
    "resolution.json", "flag_verdicts.json", "flag_verdicts.lock", "runner.log",
    "runner.lock", "park_state.json", "continue_state.json", "supervisor.json",
    "supervisor.lock", "recover.stamp", "cancel.request",
})


@dataclass(frozen=True)
class _WriteTarget:
    host: str
    path: str
    cwd: Optional[str] = None
    force_unscoped: bool = False
    is_truncated: bool = False
    is_recursive: bool = False
    transient_ok: bool = False
    mkdir_only: bool = False


def _allowed_place(text: str, job_id: str, artifacts: str) -> bool:
    """The job's own places: its artifact folder (no `..` escape) and `/tmp/wf_<job_id>` prefix."""
    raw = str(text or "").strip().replace("\\", "/")
    if not raw:
        return False
    # Reject lexical `..` traversal anywhere inside the candidate
    if ".." in [seg for seg in re.split(r"[\s'\"`/;=&|]+", raw) if seg]:
        return False
    t = raw.lower()
    if artifacts:
        art_norm = str(artifacts).replace("\\", "/").rstrip("/").lower()
        # Require path-boundary match (start/separator before art_norm, end or `/` or quote/space after)
        idx = t.find(art_norm)
        while idx != -1:
            before_ok = idx == 0 or t[idx - 1] in (" ", "\t", "\n", "'", '"', "`", "=", "(", ";")
            after_pos = idx + len(art_norm)
            after_ok = after_pos >= len(t) or t[after_pos] in ("/", " ", "\t", "\n", "'", '"', "`", ")", ";", ",", "&", "|")
            if before_ok and after_ok:
                return True
            idx = t.find(art_norm, idx + 1)
    if job_id:
        pref = f"/tmp/wf_{job_id}".lower()
        idx = t.find(pref)
        while idx != -1:
            before_ok = idx == 0 or t[idx - 1] in (" ", "\t", "\n", "'", '"', "`", "=", "(", ";", ":")
            if before_ok:
                return True
            idx = t.find(pref, idx + 1)
    return False


def _file_redirects(segment: str) -> list[str]:
    """Redirect targets that look like files (not `2>&1`, `> /dev/null`, `x > 0.5`, `$2>0.9`, `-> np.ndarray`)."""
    out = []
    for target in _REDIRECT.findall(segment):
        t = target.strip()
        if t.lower() in ("/dev/null", "$null", "null", "nul") or any(c in t for c in "{}()$"):
            continue
        if re.match(r"^(?:/|~/|\./|\.\./|[A-Za-z]:[/\\])", t) or re.fullmatch(r"[\w.\-]+\.[A-Za-z]\w{0,4}", t):
            out.append(t)
    return out


_EXPLICIT_PATH = re.compile(r"(?:^|[\s'\"=(])(?:/[\w.]|~/|[A-Za-z]:[/\\])")


def _writes_outside(text: str, job_id: str, artifacts: str) -> bool:
    """A segment that mutates something outside the job's own places. A segment without an explicit path
    (e.g. PowerShell `Set-Content $p`) inherits the whole command's allowance."""
    whole_ok = _allowed_place(text, job_id, artifacts)
    for seg in _SEGMENT.split(text):
        if not (_MUTATING.search(seg) or _file_redirects(seg)) or _allowed_place(seg, job_id, artifacts):
            continue
        if whole_ok and not _EXPLICIT_PATH.search(seg):
            continue
        return True
    return False


def _is_pycache_path(path: str) -> bool:
    """Python bytecode cache byproducts (`__pycache__`, `.pyc`, `.pyo`) are always allowed."""
    norm = path.replace("\\", "/").strip().lower()
    if not norm:
        return False
    parts = [p for p in norm.split("/") if p]
    if "__pycache__" in parts:
        return True
    return norm.endswith((".pyc", ".pyo"))


def _norm_abs_local_for_check(path: str, workspace_dir: Optional[str], cwd: Optional[str]) -> Optional[str]:
    """Resolve a local path to a normalized lowercase POSIX-slash string for protected-path checks."""
    raw = str(path or "").strip().replace("\\", "/")
    if not raw or raw.endswith("\u2026"):
        return None
    base = cwd or workspace_dir
    if re.match(r"^[A-Za-z]:/", raw) or raw.startswith("/"):
        joined = raw
    elif base:
        joined = str(base).replace("\\", "/").rstrip("/") + "/" + raw
    else:
        return None
    if re.match(r"^[A-Za-z]:/", joined):
        drv = joined[:2].lower()
        rest = posixpath.normpath(joined[2:])
        return f"{drv}{rest}".lower()
    return posixpath.normpath(joined).lower()


def _clean_win_seg(seg: str) -> str:
    """Normalize Windows alternate data streams (`foo:stream`) and trailing dots/spaces (`rules.json.`)."""
    s = seg.split(":", 1)[0] if (":" in seg and not re.fullmatch(r"[a-zA-Z]:", seg)) else seg
    return s.rstrip(". ").lower()


def _seg_could_match_any(seg: str, candidates: Iterable[str]) -> bool:
    """True if concrete or wildcard segment `seg` matches any name in `candidates`."""
    clean = _clean_win_seg(seg)
    if not clean:
        return False
    has_glob = any(c in clean for c in ("*", "?", "["))
    for cand in candidates:
        cl = cand.lower()
        if clean == cl:
            return True
        if has_glob and fnmatch.fnmatchcase(cl, clean):
            return True
    return False


def _is_protected_workfusion_path(
    path: str,
    workspace_dir: Optional[str],
    job_id: str,
    artifacts_dir: str,
    cwd: Optional[str] = None,
) -> bool:
    """Protect supervisor/verification evidence from agent tampering even though `.workfusion/` and the
    job's own directory are otherwise auto-allowed:
      - `.workfusion` root itself, `.workfusion/jobs`, `.workfusion/jobs/<own_id>`, or any parent of `.workfusion`
      - `.workfusion/rules*.json` (and wildcards like `rules*` or `*` that could match `rules.json` or `jobs`)
      - any OTHER job's directory under `.workfusion/jobs/<other_job_id>/` (or wildcard matching other IDs)
      - job control files (`spec.json`, `status.json`, `stream.ndjson`, `full_result.json`, `prompt.md`, ...),
        including wildcards (`.workfusion/jobs/<own_id>/*`) and Windows trailing-dot/ADS tricks."""
    norm = _norm_abs_local_for_check(path, workspace_dir, cwd)
    if not norm:
        return False
    norm_clean = norm.rstrip("/")
    jid_l = (job_id or "").strip().lower()

    # Check if target equals or is an ancestor of workspace `.workfusion` or this job's directory
    protected_roots: list[str] = []
    if workspace_dir and str(workspace_dir).strip():
        ws_norm = _norm_abs_local_for_check(str(workspace_dir), None, None)
        if ws_norm:
            protected_roots.append(ws_norm.rstrip("/") + "/.workfusion")
    if artifacts_dir and str(artifacts_dir).strip():
        art_p = Path(str(artifacts_dir).strip())
        if art_p.name.lower() == "artifacts":
            jdir_norm = _norm_abs_local_for_check(str(art_p.parent), None, None)
            if jdir_norm:
                jdir_c = jdir_norm.rstrip("/")
                protected_roots.append(jdir_c)
                if norm_clean == jdir_c:
                    return True
                if norm_clean.startswith(jdir_c + "/"):
                    rel = norm_clean[len(jdir_c) + 1:]
                    if "/" not in rel and _seg_could_match_any(rel, _PROTECTED_JOB_FILES):
                        return True

    for proot in protected_roots:
        if norm_clean == proot or proot.startswith(norm_clean + "/"):
            return True

    # Check workspace `.workfusion/...` structure (with Windows segment normalization & wildcard checks)
    marker = "/.workfusion"
    idx = norm_clean.rfind(marker)
    if idx != -1:
        after = norm_clean[idx + len(marker):]
        if not after:
            # Exact `.workfusion` root directory
            return True
        if after.startswith("/"):
            parts = [_clean_win_seg(p) for p in after[1:].split("/") if p]
            if not parts:
                return True
            p0 = parts[0]
            # Rules files or wildcards capable of matching rules.json / jobs
            if (p0.startswith("rules") and p0.endswith(".json")) or _seg_could_match_any(p0, ("rules.json", "jobs")):
                if p0 != "jobs":
                    return True
            if p0 == "jobs":
                if len(parts) == 1:
                    # Exact `.workfusion/jobs` directory
                    return True
                target_jid = parts[1]
                # Wildcard at job-id level (e.g. `.workfusion/jobs/*`) or any other job's folder
                if any(c in target_jid for c in ("*", "?", "[")):
                    return True
                if jid_l and target_jid != jid_l:
                    return True
                if len(parts) == 2:
                    # Exact `.workfusion/jobs/<own_id>` folder itself (protects against `rm -rf .workfusion/jobs/<own_id>`)
                    return True
                if len(parts) == 3 and _seg_could_match_any(parts[2], _PROTECTED_JOB_FILES):
                    return True
    return False


def _is_remote_job_scratch(host: str, path: str, job_id: str, *, allow_truncated: bool = False) -> bool:
    """Remote `/tmp/` scratch files allowed without an explicit `write_scope` entry:
      - `/tmp/wf_<job_id>` / `/tmp/wf_<job_id>_*` / `/tmp/wf_<job_id>/*` (wildcards allowed ONLY strictly
        after this job's own `wf_<job_id>_` or `<job_id>_` prefix, NEVER `/tmp/wf_*`!)
      - `/tmp/*<job_id>*` (non-wildcard prefix before `<job_id>`, when `len(job_id) >= 6`)
      - non-wildcard `/tmp/wf_<label>` that does NOT contain a different job's `wf_YYYYMMDD_HHMMSS_xxxxxx` ID.
    Lexically normalizes `..` first (rejecting traversal escapes like `/tmp/wf_job/../../srv/x`)."""
    if host == "local":
        return False
    raw = path.replace("\\", "/").strip()
    if not raw.startswith("/"):
        return False
    if ".." in [p for p in raw.split("/") if p]:
        return False
    jl = (job_id or "").lower()
    if allow_truncated and raw.endswith("\u2026"):
        pre = raw[:-1]
        if not pre or not pre.lower().startswith("/tmp/wf_"):
            return False
        first = pre[5:].split("/", 1)[0]
        fl = first.lower()
        if jl and (fl == f"wf_{jl}" or fl.startswith(f"wf_{jl}_") or f"wf_{jl}".startswith(fl)):
            return True
        if any(c in first for c in ("*", "?", "[")):
            return False
        m_other = _OTHER_JOB_ID_RE.search(first)
        if m_other and jl and m_other.group(0).lower() != jl:
            return False
        return True
    norm = posixpath.normpath(raw)
    if not norm.startswith("/tmp/"):
        return False
    rest = norm[5:]
    if not rest:
        return False
    first = rest.split("/", 1)[0]
    if not first:
        return False
    fl = first.lower()
    has_glob = any(c in first for c in ("*", "?", "["))
    if jl:
        # Strict job-owned prefix: wildcards strictly AFTER `wf_<job_id>_` or `<job_id>_` can ONLY match this job's files
        if fl == f"wf_{jl}" or fl.startswith(f"wf_{jl}_") or fl == jl or fl.startswith(f"{jl}_"):
            return True
        if not has_glob and len(jl) >= 6 and jl in fl:
            return True
    if has_glob:
        return False
    if fl.startswith("wf_"):
        m_other = _OTHER_JOB_ID_RE.search(fl)
        if m_other and jl and m_other.group(0).lower() != jl:
            return False
        return True
    return False


def _collect_staged_remote_tmp(
    commands: Iterable[str],
    hosts: list[str],
    artifacts_dir: str,
    workspace_dir: Optional[str],
    job_id: str,
) -> set[tuple[str, str]]:
    """Collect `(host_lower, '/tmp/<name_or_glob>')` targets that this job itself staged to remote `/tmp/`
    by `scp`/`rsync` from a local file inside THIS job's own `artifacts/` directory.

    Rejects `..` traversal, subdirs under `/tmp/`, another job's `wf_<other_id>` prefix, and bare/broad
    wildcards (requires >= 3 literal non-wildcard prefix chars before any `*`)."""
    staged: set[tuple[str, str]] = set()
    if not artifacts_dir:
        return staged
    jl = (job_id or "").lower()
    for cmd in commands:
        cmd_env: dict[str, list[str]] = {}
        for logical_cmd, _ in split_heredocs_and_commands(cmd, dialect="pwsh"):
            for seg in split_segments(logical_cmd, split_pipe=True, dialect="pwsh"):
                toks = shell_tokens(seg, dialect="pwsh")
                args, _ = split_redirections(toks)
                if args and args[0] == "&":
                    args = args[1:]
                if update_var_env(seg, args, cmd_env, dialect="pwsh"):
                    continue
                args = strip_command_wrappers(args)
                tr = parse_transfer_args(args)
                if tr is None:
                    continue
                _, srcs, dst = tr
                dst_cands = expand_vars_candidates(dst, cmd_env, dialect="pwsh") if ("$" in dst and cmd_env) else [dst]
                exp_srcs: list[str] = []
                for s in srcs:
                    exp_srcs.extend(expand_vars_candidates(s, cmd_env, dialect="pwsh") if ("$" in s and cmd_env) else [s])
                for dc in dst_cands:
                    rs = is_remote_spec(dc.strip().strip("'\"`"), transfer_context=True)
                    if rs is None:
                        continue
                    rhost = _canon_host_key(rs[0], hosts).lower()
                    rpath = rs[1].replace("\\", "/").strip()
                    if ".." in [p for p in rpath.split("/") if p]:
                        continue
                    r_norm = rpath.rstrip("/")
                    if r_norm == "/tmp":
                        for s in exp_srcs:
                            sc = s.strip().strip("'\"`")
                            if not _is_in_artifacts_dir(sc, artifacts_dir, workspace_dir, workspace_dir):
                                continue
                            b = _base(sc)
                            if not b or b in (".", "..") or "/" in b or "\\" in b:
                                continue
                            if any(c in b for c in ("?", "[")) or "**" in b:
                                continue
                            if "*" in b:
                                pre_lit = b.split("*", 1)[0]
                                if len(pre_lit) < 3:
                                    continue
                            m_other = _OTHER_JOB_ID_RE.search(b)
                            if m_other and jl and m_other.group(0).lower() != jl:
                                continue
                            staged.add((rhost, "/tmp/" + b))
                    elif r_norm.startswith("/tmp/") and "/" not in r_norm[5:]:
                        b = r_norm[5:]
                        if not b or b in (".", "..") or any(c in b for c in ("*", "?", "[")):
                            continue
                        m_other = _OTHER_JOB_ID_RE.search(b)
                        if m_other and jl and m_other.group(0).lower() != jl:
                            continue
                        if any(_is_in_artifacts_dir(s.strip().strip("'\"`"), artifacts_dir, workspace_dir, workspace_dir)
                               for s in exp_srcs):
                            staged.add((rhost, r_norm))
    return staged


def _is_staged_remote_tmp_target(
    host: str,
    path: str,
    job_id: str,
    staged_remote_tmp: Optional[set[tuple[str, str]]],
    *,
    allow_truncated: bool = False,
) -> bool:
    if host == "local" or not staged_remote_tmp:
        return False
    raw = path.replace("\\", "/").strip()
    if ".." in [p for p in raw.split("/") if p]:
        return False
    hl = host.lower()
    if allow_truncated and raw.endswith("\u2026"):
        pre = raw[:-1]
        if pre.startswith("/tmp/"):
            return any(sh == hl and sp.startswith(pre) for sh, sp in staged_remote_tmp)
        return False
    if not raw.startswith("/tmp/"):
        return False
    norm = posixpath.normpath(raw)
    if not norm.startswith("/tmp/") or "/" in norm[5:]:
        return False
    b = norm[5:]
    if not b:
        return False
    jl = (job_id or "").lower()
    m_other = _OTHER_JOB_ID_RE.search(b)
    if m_other and jl and m_other.group(0).lower() != jl:
        return False
    if (hl, norm) in staged_remote_tmp:
        return True
    for sh, spat in staged_remote_tmp:
        if sh == hl and "*" in spat and fnmatch.fnmatchcase(norm, spat):
            return True
    return False


def _local_temp_roots() -> list[str]:
    """Candidate local temp directories (system temp dir + env vars + POSIX `/tmp`, `/var/tmp`)."""
    cands: list[str] = []
    seen: set[str] = set()
    raw_dirs: list[str] = []
    try:
        td = tempfile.gettempdir()
        if td:
            raw_dirs.append(td)
    except Exception:
        pass
    for var in ("TEMP", "TMP", "TMPDIR"):
        v = os.environ.get(var)
        if v and v.strip():
            raw_dirs.append(v.strip())
    if os.name != "nt":
        raw_dirs.extend(["/tmp", "/var/tmp"])
    for d in raw_dirs:
        norm = str(d).replace("\\", "/").rstrip("/")
        key = norm.lower()
        if norm and key not in seen:
            seen.add(key)
            cands.append(norm)
    return cands


def _is_path_ancestor(anc: str, child: str) -> bool:
    a = anc.replace("\\", "/").rstrip("/").lower()
    c = child.replace("\\", "/").rstrip("/").lower()
    if not a or not c:
        return False
    return c == a or c.startswith(a + "/")


def _is_local_job_temp_scratch(
    path: str,
    job_id: str,
    *,
    workspace_dir: Optional[str] = None,
    cwd: Optional[str] = None,
    allow_truncated: bool = False,
) -> bool:
    """Allow `<local_temp>/wf_<job_id>*` or `<local_temp>/*<job_id>*` even when system temp is an ancestor
    of `workspace_dir` (e.g. pytest `tmp_path`)."""
    if not job_id:
        return False
    raw = str(path or "").replace("\\", "/").strip()
    if ".." in [p for p in raw.split("/") if p]:
        return False
    norm = _norm_abs_local_for_check(raw[:-1] if (allow_truncated and raw.endswith("\u2026")) else raw, workspace_dir, cwd)
    if not norm:
        return False
    jl = job_id.lower()
    for td in _local_temp_roots():
        tdl = td.lower()
        if norm.startswith(tdl + "/"):
            first = norm[len(tdl) + 1:].split("/", 1)[0]
            if any(c in first for c in ("*", "?", "[")):
                continue
            if first == f"wf_{jl}" or first.startswith(f"wf_{jl}_") or (len(jl) >= 6 and jl in first):
                return True
    return False


def _build_allowed_scope(
    write_scope: Optional[Iterable[str]],
    artifacts_dir: str,
    workspace_dir: Optional[str],
    hosts: list[str],
) -> tuple[list[ScopeEntry], list[ScopeEntry]]:
    """Return `(declared_entries, declared_plus_always_allowed)`. Empty lists when `write_scope` is inactive.

    Always-allowed local targets (subject to `_is_protected_workfusion_path` guard):
      1. Job's own `artifacts_dir` and parent job directory;
      2. Workspace `.workfusion/` directory;
      3. Local system temp dirs ONLY when NOT an ancestor of `workspace_dir` or any declared local entry
         (avoids accidentally allowing sibling dirs when a workspace lives inside `/tmp` or pytest `tmp_path`).
    """
    if not write_scope:
        return [], []
    declared: list[ScopeEntry] = []
    for raw in write_scope:
        if not isinstance(raw, str) or not raw.strip():
            continue
        try:
            declared.append(
                parse_scope_entry(raw, workspace_dir=workspace_dir, allowed_hosts=hosts, validate_host=False)
            )
        except ValueError:
            continue
    if not declared:
        return [], []
    allowed = list(declared)
    extra_local_dirs: list[str] = []
    if artifacts_dir and str(artifacts_dir).strip():
        art_p = Path(str(artifacts_dir).strip())
        extra_local_dirs.append(str(art_p))
        if art_p.name.lower() == "artifacts" and str(art_p.parent) != str(art_p):
            extra_local_dirs.append(str(art_p.parent))
    if workspace_dir and str(workspace_dir).strip():
        extra_local_dirs.append(str(Path(str(workspace_dir).strip()) / ".workfusion"))

    # Add local temp dirs only when they do not contain `workspace_dir` or any local declared scope entry
    local_anchors: list[str] = []
    if workspace_dir and str(workspace_dir).strip():
        local_anchors.append(str(workspace_dir).strip())
    for e in declared:
        if e.host == "local":
            local_anchors.append(e.display)
    for td in _local_temp_roots():
        if not any(_is_path_ancestor(td, anch) for anch in local_anchors):
            extra_local_dirs.append(td)

    for d in extra_local_dirs:
        try:
            allowed.append(parse_scope_entry(d, workspace_dir=workspace_dir, validate_host=False))
        except ValueError:
            pass
    return declared, allowed


def _target_allowed(
    host: str,
    path: str,
    allowed: list[ScopeEntry],
    job_id: str,
    *,
    declared: Optional[list[ScopeEntry]] = None,
    workspace_dir: Optional[str] = None,
    cwd: Optional[str] = None,
    artifacts_dir: str = "",
    allow_truncated: bool = False,
    recursive: bool = False,
    transient_ok: bool = False,
    mkdir_only: bool = False,
    staged_remote_tmp: Optional[set[tuple[str, str]]] = None,
) -> Optional[bool]:
    # Expand shell brace expressions (`dir/{a,../b}`) and require EVERY expansion to be allowed
    if "{" in path and "," in path and "}" in path:
        braces = expand_brace_candidates(path)
        if len(braces) > 1:
            results = [
                _target_allowed(
                    host, bp, allowed, job_id,
                    declared=declared, workspace_dir=workspace_dir, cwd=cwd,
                    artifacts_dir=artifacts_dir, allow_truncated=allow_truncated,
                    recursive=recursive, transient_ok=transient_ok,
                    mkdir_only=mkdir_only, staged_remote_tmp=staged_remote_tmp,
                )
                for bp in braces
            ]
            if any(r is False for r in results):
                return False
            if all(r is True for r in results):
                return True
            return None

    if host == "local" and _is_protected_workfusion_path(path, workspace_dir, job_id, artifacts_dir, cwd=cwd):
        return False
    if is_truncated_null_sink(path, allow_truncated=allow_truncated):
        return True
    if _is_pycache_path(path):
        return True
    if transient_ok:
        return True
    if _is_remote_job_scratch(host, path, job_id, allow_truncated=allow_truncated):
        return True
    if not recursive and _is_staged_remote_tmp_target(
            host, path, job_id, staged_remote_tmp, allow_truncated=allow_truncated):
        return True
    if host == "local" and _is_local_job_temp_scratch(
            path, job_id, workspace_dir=workspace_dir, cwd=cwd, allow_truncated=allow_truncated):
        return True
    if allow_truncated and path.endswith("\u2026"):
        return truncated_path_could_be_in_scope(host, path[:-1], allowed, workspace_dir=workspace_dir, cwd=cwd)

    raw_norm_p = path.replace("\\", "/").strip()
    has_wildcard = any(c in raw_norm_p for c in ("*", "?", "["))
    if has_wildcard:
        # Never pass a wildcard target through literal `path_in_scope` (where `?` lease could match literal `*`
        # or `glob + ..` could fail to parse and return `None`!): require strict subset proof via `glob_target_in_scope`.
        if ".." in [seg for seg in raw_norm_p.split("/") if seg]:
            return False
        g_ok = glob_target_in_scope(host, path, allowed, workspace_dir=workspace_dir, cwd=cwd)
        return True if g_ok is True else False

    ok = path_in_scope(host, path, allowed, workspace_dir=workspace_dir, cwd=cwd)
    if ok is None and host == "local" and ".." in [seg for seg in raw_norm_p.split("/") if seg]:
        return False
    if ok is False and not recursive:
        if ".." not in [p for p in raw_norm_p.split("/") if p] and raw_norm_p.lower().endswith((".new", ".tmp")):
            base_path = raw_norm_p[:-4]
            if base_path and path_in_file_scope(host, base_path, allowed, workspace_dir=workspace_dir, cwd=cwd):
                return True
        if mkdir_only and declared and is_file_lease_parent_dir(
            host, path, declared, workspace_dir=workspace_dir, cwd=cwd
        ):
            return True
    return ok


def _extract_python_exec_cmds(code: str) -> list[str]:
    """Extract literal shell command strings from `subprocess.*` / `os.system` / `os.popen` calls in Python AST."""
    cmds: list[str] = []
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(code)
    except SyntaxError:
        return cmds
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fn = node.func
        is_exec = False
        if isinstance(fn, ast.Attribute) and isinstance(fn.value, ast.Name):
            if fn.value.id == "os" and fn.attr in ("system", "popen"):
                is_exec = True
            elif fn.value.id == "subprocess" and fn.attr in ("run", "Popen", "call", "check_call", "check_output"):
                is_exec = True
        elif isinstance(fn, ast.Name) and fn.id == "Popen":
            is_exec = True
        if not is_exec or not node.args:
            continue
        arg0 = node.args[0]
        if isinstance(arg0, ast.Constant) and isinstance(arg0.value, str) and arg0.value.strip():
            cmds.append(arg0.value)
        elif isinstance(arg0, (ast.List, ast.Tuple)) and arg0.elts:
            parts: list[str] = []
            ok_list = True
            for elt in arg0.elts:
                if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                    parts.append(elt.value)
                else:
                    ok_list = False
                    break
            if ok_list and parts:
                cmds.append(" ".join(
                    p if not any(c.isspace() or c in "'\"" for c in p) else "'" + p.replace("'", "'\\''") + "'"
                    for p in parts
                ))
    return cmds


def _extract_python_write_targets(code: str, host: str, cwd: Optional[str]) -> list[tuple[str, str, Optional[str], bool]]:
    """Return `(host, raw_path, cwd, mkdir_only)` for literal file writes/moves/deletes in Python code.

    Uses two-pass module-level binding + LEGB lexical scoping, tracking BOTH `Path(...)` variables
    (`path_env`) and string-literal path variables (`str_env`) separately so:
      - functions defined earlier see module-level constants assigned later;
      - `OUT = '/srv/x.csv'; open(OUT, 'w')` and `os.makedirs(OUT_DIR)` resolve cleanly;
      - `s.replace('a', 'b')` on a `str` variable is NEVER confused with 1-arg `Path.replace(dst)`.
    Covers `open(...)`, `Path.open(...)`, `os.*` (incl. `symlink`/`link`), `shutil.*`, `Path.*`
    (incl. `symlink_to`/`hardlink_to`), `np.save`/`savez*`, `torch.save`, and `.to_csv`/`.to_parquet`/
    `.to_json`/`.to_pickle`/`.to_excel`/`.savefig`."""
    out: list[tuple[str, str, Optional[str], bool]] = []
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(code)
    except SyntaxError:
        return out

    def _has_exist_ok_true(call_node: ast.Call) -> bool:
        for kw in call_node.keywords:
            if kw.arg == "exist_ok" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                return True
        return False

    def _is_write_mode(mode_node: Optional[ast.AST]) -> bool:
        return (
            isinstance(mode_node, ast.Constant)
            and isinstance(mode_node.value, str)
            and any(ch in mode_node.value for ch in ("w", "a", "x", "+"))
        )

    def _bind_stmt(stmt: ast.stmt, path_env: dict[str, Optional[str]], str_env: dict[str, str]) -> None:
        all_env: dict[str, Optional[str]] = {**str_env, **path_env}
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            vname = stmt.targets[0].id
            if _is_path_obj_expr(stmt.value, path_env):
                path_env[vname] = _py_const_path(stmt.value, all_env)
                str_env.pop(vname, None)
            else:
                path_env.pop(vname, None)
                sv = _py_const_path(stmt.value, all_env)
                if sv is not None:
                    str_env[vname] = sv
                else:
                    str_env.pop(vname, None)
        elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None and isinstance(stmt.target, ast.Name):
            vname = stmt.target.id
            if _is_path_obj_expr(stmt.value, path_env):
                path_env[vname] = _py_const_path(stmt.value, all_env)
                str_env.pop(vname, None)
            else:
                path_env.pop(vname, None)
                sv = _py_const_path(stmt.value, all_env)
                if sv is not None:
                    str_env[vname] = sv
                else:
                    str_env.pop(vname, None)

    def _visit_block(
        stmts: list[ast.stmt],
        path_env: dict[str, Optional[str]],
        str_env: dict[str, str],
        *,
        prebind_constants: bool = False,
    ) -> None:
        local_p = dict(path_env)
        local_s = dict(str_env)
        if prebind_constants:
            # Two-pass module-level binding: functions defined above constants still see those constants
            for stmt in stmts:
                if isinstance(stmt, (ast.Assign, ast.AnnAssign)):
                    _bind_stmt(stmt, local_p, local_s)
        for stmt in stmts:
            _visit_node(stmt, local_p, local_s)

    def _visit_node(node: ast.AST, path_env: dict[str, Optional[str]], str_env: dict[str, str]) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            fn_p = dict(path_env)
            fn_s = dict(str_env)
            for a in list(node.args.posonlyargs) + list(node.args.args) + list(node.args.kwonlyargs):
                fn_p.pop(a.arg, None)
                fn_s.pop(a.arg, None)
            if node.args.vararg:
                fn_p.pop(node.args.vararg.arg, None)
                fn_s.pop(node.args.vararg.arg, None)
            if node.args.kwarg:
                fn_p.pop(node.args.kwarg.arg, None)
                fn_s.pop(node.args.kwarg.arg, None)
            for d in node.decorator_list:
                _visit_node(d, path_env, str_env)
            _visit_block(node.body, fn_p, fn_s)
            return
        if isinstance(node, ast.ClassDef):
            _visit_block(node.body, dict(path_env), dict(str_env))
            return
        if isinstance(node, ast.Assign):
            _visit_node(node.value, path_env, str_env)
            _bind_stmt(node, path_env, str_env)
            return
        if isinstance(node, ast.AnnAssign):
            if node.value is not None:
                _visit_node(node.value, path_env, str_env)
                _bind_stmt(node, path_env, str_env)
            return
        if isinstance(node, ast.Call):
            all_env: dict[str, Optional[str]] = {**str_env, **path_env}
            fn = node.func
            # open(file, mode) — positional or keyword `file=` / `mode=`
            if isinstance(fn, ast.Name) and fn.id == "open":
                file_node = node.args[0] if node.args else next(
                    (k.value for k in node.keywords if k.arg == "file"), None
                )
                mode_node = node.args[1] if len(node.args) >= 2 else next(
                    (k.value for k in node.keywords if k.arg == "mode"), None
                )
                if file_node is not None and _is_write_mode(mode_node):
                    p = _py_const_path(file_node, all_env)
                    if p:
                        out.append((host, p, cwd, False))
            elif isinstance(fn, ast.Attribute):
                attr = fn.attr
                if isinstance(fn.value, ast.Name) and fn.value.id == "os":
                    if attr in ("remove", "unlink", "rmdir", "mkdir", "makedirs", "truncate", "chmod", "chown") and node.args:
                        p = _py_const_path(node.args[0], all_env)
                        if p:
                            out.append((host, p, cwd, attr == "makedirs" and _has_exist_ok_true(node)))
                    elif attr in ("rename", "replace", "renames", "symlink", "link"):
                        for a in node.args[:2]:
                            p = _py_const_path(a, all_env)
                            if p:
                                out.append((host, p, cwd, False))
                elif isinstance(fn.value, ast.Name) and fn.value.id == "shutil":
                    if attr == "rmtree" and node.args:
                        p = _py_const_path(node.args[0], all_env)
                        if p:
                            out.append((host, p, cwd, False))
                    elif attr == "move":
                        for a in node.args[:2]:
                            p = _py_const_path(a, all_env)
                            if p:
                                out.append((host, p, cwd, False))
                    elif attr in ("copy", "copy2", "copyfile", "copytree") and len(node.args) >= 2:
                        p = _py_const_path(node.args[1], all_env)
                        if p:
                            out.append((host, p, cwd, False))
                elif isinstance(fn.value, ast.Name) and fn.value.id in ("np", "numpy") and attr in ("save", "savez", "savez_compressed", "savetxt"):
                    path_arg = node.args[0] if node.args else next(
                        (k.value for k in node.keywords if k.arg in ("file", "fname")), None
                    )
                    if path_arg is not None:
                        p = _py_const_path(path_arg, all_env)
                        if p:
                            out.append((host, p, cwd, False))
                elif isinstance(fn.value, ast.Name) and fn.value.id == "torch" and attr == "save":
                    path_arg = node.args[1] if len(node.args) >= 2 else next(
                        (k.value for k in node.keywords if k.arg == "f"), None
                    )
                    if path_arg is not None:
                        p = _py_const_path(path_arg, all_env)
                        if p:
                            out.append((host, p, cwd, False))
                elif attr in ("to_csv", "to_parquet", "to_json", "to_pickle", "to_excel", "savefig"):
                    path_arg = node.args[0] if node.args else next(
                        (k.value for k in node.keywords if k.arg in ("path_or_buf", "path", "fname", "excel_writer")), None
                    )
                    if path_arg is not None:
                        p = _py_const_path(path_arg, all_env)
                        if p:
                            out.append((host, p, cwd, False))
                elif _is_path_obj_expr(fn.value, path_env):
                    if attr in ("write_text", "write_bytes", "unlink", "rmdir", "mkdir", "touch", "chmod"):
                        p = _py_const_path(fn.value, all_env)
                        if p:
                            out.append((host, p, cwd, attr == "mkdir" and _has_exist_ok_true(node)))
                    elif attr == "open":
                        mode_node = node.args[0] if node.args else next(
                            (k.value for k in node.keywords if k.arg == "mode"), None
                        )
                        if _is_write_mode(mode_node):
                            p = _py_const_path(fn.value, all_env)
                            if p:
                                out.append((host, p, cwd, False))
                    elif attr in ("symlink_to", "hardlink_to"):
                        p1 = _py_const_path(fn.value, all_env)
                        if p1:
                            out.append((host, p1, cwd, False))
                        dst_arg = node.args[0] if node.args else next(
                            (k.value for k in node.keywords if k.arg == "target"), None
                        )
                        if dst_arg is not None:
                            p2 = _py_const_path(dst_arg, all_env)
                            if p2:
                                out.append((host, p2, cwd, False))
                    elif attr in ("rename", "replace"):
                        # Path.replace(target) takes 1 target arg; never misread str.replace(old, new) (2 args)
                        has_target_kw = any(k.arg == "target" for k in node.keywords)
                        is_one_arg = (len(node.args) == 1 and not node.keywords) or (len(node.args) == 0 and has_target_kw)
                        if is_one_arg:
                            p1 = _py_const_path(fn.value, all_env)
                            if p1:
                                out.append((host, p1, cwd, False))
                            dst_arg = node.args[0] if node.args else next(
                                (k.value for k in node.keywords if k.arg == "target"), None
                            )
                            if dst_arg is not None:
                                p2 = _py_const_path(dst_arg, all_env)
                                if p2:
                                    out.append((host, p2, cwd, False))
        for child in ast.iter_child_nodes(node):
            _visit_node(child, path_env, str_env)

    _visit_block(tree.body, {}, {}, prebind_constants=True)
    return out


def _is_in_artifacts_dir(src_path: str, artifacts_dir: str, workspace_dir: Optional[str], cwd: Optional[str]) -> bool:
    if not artifacts_dir:
        return False
    art_norm = str(artifacts_dir).replace("\\", "/").rstrip("/").lower()
    src_norm = _norm_abs_local_for_check(src_path, workspace_dir, cwd)
    if not src_norm:
        return False
    return src_norm == art_norm or src_norm.startswith(art_norm + "/")


def _has_recursive_write_flag(args: list[str], *, dialect: str = "pwsh") -> bool:
    cn0 = cmd_name(args[0]) if args else ""
    allow_short_bundle = dialect == "posix" or cn0 in ("rm", "cp", "chmod", "chown", "chgrp", "rsync", "scp")
    for a in args[1:]:
        if a == "--":
            break
        al = a.lower()
        if al in ("-r", "-recursive", "-recurse", "--recursive", "-a", "--archive"):
            return True
        if allow_short_bundle and a.startswith("-") and not a.startswith("--") and any(c in a[1:] for c in ("r", "R", "a")):
            return True
    return False


def _collect_uploaded_archives(
    commands: Iterable[str],
    hosts: list[str],
    workspace_dir: Optional[str],
) -> dict[tuple[str, str], str]:
    """Map `(host_lower, remote_archive_path) -> local_archive_path` for `scp`/`rsync` uploads
    of `.tar*`/`.tgz` archives so `tar -x` on the remote host can verify every actual member."""
    mapping: dict[tuple[str, str], str] = {}
    for cmd in commands:
        cmd_env: dict[str, list[str]] = {}
        for logical_cmd, _ in split_heredocs_and_commands(cmd, dialect="pwsh"):
            for seg in split_segments(logical_cmd, split_pipe=True, dialect="pwsh"):
                toks = shell_tokens(seg, dialect="pwsh")
                args, _ = split_redirections(toks)
                if args and args[0] == "&":
                    args = args[1:]
                if update_var_env(seg, args, cmd_env, dialect="pwsh"):
                    continue
                args = strip_command_wrappers(args)
                tr = parse_transfer_args(args)
                if tr is None:
                    continue
                _, srcs, dst = tr
                dst_cands = expand_vars_candidates(dst, cmd_env, dialect="pwsh") if ("$" in dst and cmd_env) else [dst]
                exp_srcs: list[str] = []
                for s in srcs:
                    exp_srcs.extend(expand_vars_candidates(s, cmd_env, dialect="pwsh") if ("$" in s and cmd_env) else [s])
                for dc in dst_cands:
                    rs = is_remote_spec(dc.strip().strip("'\"`"), transfer_context=True)
                    if rs is None:
                        continue
                    rhost = _canon_host_key(rs[0], hosts).lower()
                    rpath = rs[1].replace("\\", "/").strip()
                    for s in exp_srcs:
                        sc = s.strip().strip("'\"`")
                        if is_remote_spec(sc, transfer_context=True) is not None:
                            continue
                        if not re.search(r"\.(?:tar(?:\.[a-z0-9]+)?|tgz)$", sc, re.IGNORECASE):
                            continue
                        local_abs = sc
                        if not re.match(r"^[A-Za-z]:[/\\]", sc) and not sc.startswith("/") and workspace_dir:
                            local_abs = str(Path(workspace_dir) / sc)
                        if rpath.endswith("/") or rpath in ("", ".", "~"):
                            rp_full = (rpath.rstrip("/") + "/" + _base(sc)) if rpath not in ("", ".") else _base(sc)
                        else:
                            rp_full = rpath
                        mapping[(rhost, rp_full)] = local_abs
    return mapping


def _tar_extract_members(local_archive: str, max_members: int = 2000) -> Optional[list[str]]:
    """Read-only header scan of a local tar archive returning member paths (and link targets) to check
    against `write_scope`. Returns `None` if unreadable, empty, too large, or containing unsafe escapes
    (which causes caller to fall back conservatively to flagging the extraction directory)."""
    try:
        p = Path(local_archive)
        if not p.is_file():
            return None
        members: list[str] = []
        with tarfile.open(p, mode="r:*") as tf:
            for ti in tf.getmembers():
                if len(members) >= max_members:
                    return None
                name = (ti.name or "").replace("\\", "/")
                while name.startswith("./"):
                    name = name[2:]
                if not name or name == ".":
                    continue
                if name.startswith("/") or ".." in [seg for seg in name.split("/") if seg]:
                    return None
                if ti.issym() or ti.islnk():
                    lnk = (ti.linkname or "").replace("\\", "/")
                    if lnk.startswith("/") or ".." in [seg for seg in lnk.split("/") if seg]:
                        return None
                    members.append(lnk)
                if not ti.isdir():
                    members.append(name)
        return members if members else None
    except (OSError, tarfile.TarError, EOFError):
        return None


def _extract_shell_write_targets(
    text: str,
    *,
    host: str,
    hosts: list[str],
    dialect: str,
    job_id: str,
    artifacts: str,
    declared_hosts: set[str],
    cwd: Optional[str] = None,
    depth: int = 0,
    cmd_truncated: bool = False,
    var_env: Optional[dict[str, list[str]]] = None,
    workspace_dir: Optional[str] = None,
    uploaded_archives: Optional[dict[tuple[str, str], str]] = None,
) -> tuple[list[_WriteTarget], Optional[str]]:
    """Extract `_WriteTarget` records written by shell/PowerShell text, tracking variables, `cd`,
    heredocs, directory-target per-source resolution, symlinks, and command substitutions."""
    if depth > 4 or not text.strip():
        return [], cwd
    is_local = host == "local"
    hits: list[_WriteTarget] = []
    cur_cwd = cwd
    env: dict[str, list[str]] = var_env if var_env is not None else {}

    def add_tok(
        thost: str,
        tok: str,
        tcwd: Optional[str],
        *,
        is_trunc: bool = False,
        is_rec: bool = False,
        transient_ok: bool = False,
        mkdir_only: bool = False,
    ) -> None:
        raw_base = str(tok or "").strip().strip("'\"`")
        if not raw_base:
            return
        # Expand tracked literal shell/PowerShell variables (and `$HOME` -> `~` even when `env` is empty)
        cands = expand_vars_candidates(raw_base, env, dialect=dialect) if "$" in raw_base else [raw_base]
        for cand in cands:
            raw = cand.strip().strip("'\"`")
            if not raw or is_truncated_null_sink(raw, allow_truncated=is_trunc):
                continue
            if _PATH_VAR_RE.search(raw):
                continue
            hits.append(_WriteTarget(
                host=thost,
                path=raw,
                cwd=tcwd,
                force_unscoped=False,
                is_truncated=is_trunc and raw.endswith("\u2026"),
                is_recursive=is_rec,
                transient_ok=transient_ok,
                mkdir_only=mkdir_only,
            ))

    def _emit_copy_targets(
        *,
        thost: str,
        srcs: list[str],
        raw_dst: str,
        tcwd: Optional[str],
        force_dir: bool,
        no_target_dir: bool,
        is_rsync_delete: bool,
        is_trunc: bool,
        is_rec: bool,
        is_scp_like: bool,
    ) -> None:
        dst_cands = expand_vars_candidates(raw_dst, env, dialect=dialect) if ("$" in raw_dst and env) else [raw_dst]
        for dst in dst_cands:
            dst_clean = dst.strip().strip("'\"`")
            if not dst_clean:
                continue
            rs_dst = is_remote_spec(dst_clean, transfer_context=True) if is_scp_like else None
            if rs_dst is not None:
                d_host = _canon_host_key(rs_dst[0], hosts)
                d_path = rs_dst[1]
                d_cwd = None
            else:
                d_host = thost
                d_path = dst_clean
                d_cwd = tcwd

            # Truncated bare `…` destination on scp/cp (not enough info unless prefix already diverged)
            if is_trunc and d_path == "\u2026":
                continue

            # Expand sources
            exp_srcs: list[str] = []
            for s in srcs:
                exp_srcs.extend(expand_vars_candidates(s, env, dialect=dialect) if ("$" in s and env) else [s])

            # rsync `--delete*` or trailing `/` on an rsync source mutates `dst` dir directly
            if is_rsync_delete or (is_scp_like and any(s.rstrip("'\"").endswith("/") for s in exp_srcs)):
                add_tok(d_host, d_path, d_cwd, is_trunc=is_trunc, is_rec=is_rec)
                continue

            d_norm = d_path.replace("\\", "/")
            is_dir_dst = (not no_target_dir) and (
                force_dir
                or d_norm.endswith("/")
                or d_norm in ("", ".", "..", "~")
                or len(srcs) >= 2
            )
            if is_dir_dst and exp_srcs and not (is_trunc and d_path.endswith("\u2026")):
                concrete_resolved: list[tuple[str, str]] = []
                all_concrete = True
                for s in exp_srcs:
                    sc = s.strip().strip("'\"`")
                    rs_s = is_remote_spec(sc, transfer_context=True) if is_scp_like else None
                    sp = rs_s[1] if rs_s is not None else sc
                    if not sp or _PATH_VAR_RE.search(sp):
                        all_concrete = False
                        break
                    base = _base(sp)
                    if not base:
                        all_concrete = False
                        break
                    # Allow either concrete filename OR single-segment `*`-only filename glob (no `**`, `?`, `[`, or parent wildcards)
                    sp_norm = sp.replace("\\", "/")
                    parent_part = sp_norm[:-len(base)].rstrip("/") if sp_norm.endswith(base) else ""
                    if any(c in parent_part for c in ("*", "?", "[")):
                        all_concrete = False
                        break
                    if "**" in base or "?" in base or "[" in base:
                        all_concrete = False
                        break
                    joined = (d_norm.rstrip("/") + "/" + base) if d_norm not in ("", ".") else base
                    concrete_resolved.append((sc, joined))
                if all_concrete and concrete_resolved:
                    for src_orig, joined in concrete_resolved:
                        # Transient remote `/tmp/` staging: scp from job's own artifacts_dir into host:/tmp/
                        # when paired with a `mv /tmp/<base>` in the same command OR command truncated with `…`
                        t_ok = False
                        if (is_scp_like and d_host != "local" and d_norm.rstrip("/") == "/tmp"
                                and is_local and _is_in_artifacts_dir(src_orig, artifacts, workspace_dir, cur_cwd)):
                            base_name = _base(joined)
                            m_other = _OTHER_JOB_ID_RE.search(base_name)
                            other_job = bool(m_other and job_id and m_other.group(0).lower() != job_id.lower())
                            if not other_job and (
                                cmd_truncated
                                or re.search(rf"\bmv\s+[^\n;]*{re.escape(joined)}\b", text)
                            ):
                                t_ok = True
                        add_tok(d_host, joined, d_cwd, is_trunc=is_trunc, is_rec=is_rec, transient_ok=t_ok)
                    continue
            # Truncated `scp <artifact_file> host:/tmp…` (source verified strictly inside this job's artifacts/)
            if (is_trunc and is_scp_like and d_host != "local" and d_path.endswith("\u2026")
                    and is_local and exp_srcs
                    and all(_is_in_artifacts_dir(s.strip().strip("'\"`"), artifacts, workspace_dir, cur_cwd) for s in exp_srcs)):
                pre_tmp = d_norm[:-1]
                if pre_tmp in ("/tmp", "/tmp/") or pre_tmp.startswith("/tmp/wf_"):
                    add_tok(d_host, d_path, d_cwd, is_trunc=is_trunc, is_rec=is_rec, transient_ok=True)
                    continue
            add_tok(d_host, d_path, d_cwd, is_trunc=is_trunc, is_rec=is_rec)

    units = split_heredocs_and_commands(text, dialect=dialect)
    for u_idx, (logical_cmd, heredocs) in enumerate(units):
        is_last_unit = (u_idx == len(units) - 1) and cmd_truncated
        segs = split_segments(logical_cmd, split_pipe=True, dialect=dialect)
        # Handle attached heredocs by consumer (shell / python / sftp / data)
        if heredocs:
            first_toks = shell_tokens(segs[0], dialect=dialect) if segs else []
            first_args, _ = split_redirections(first_toks)
            if dialect != "posix" and first_args and first_args[0] == "&":
                first_args = first_args[1:]
            first_clean = strip_command_wrappers(first_args)
            h_cn = cmd_name(first_clean[0]) if first_clean else ""
            # Also resolve `"$PY"` variable for Python consumer (`"${PY}" - << 'EOF'`)
            if first_clean and "$" in first_clean[0]:
                exp_first = expand_vars_candidates(first_clean[0], env, dialect=dialect)
                if exp_first:
                    h_cn = cmd_name(exp_first[0])
            for _, h_body, h_quoted in heredocs:
                # Unquoted POSIX heredoc evaluates `$(...)` and backticks in outer shell regardless of consumer
                if dialect == "posix" and not h_quoted:
                    for sub_cmd in extract_shell_substitutions(h_body, dialect="posix"):
                        sub_h, _ = _extract_shell_write_targets(
                            sub_cmd, host=host, hosts=hosts, dialect="posix",
                            job_id=job_id, artifacts=artifacts, declared_hosts=declared_hosts,
                            cwd=cur_cwd, depth=depth + 1, var_env=dict(env), workspace_dir=workspace_dir,
                        )
                        hits.extend(sub_h)
                if _PY_INTERP_RE.match(h_cn):
                    for ph, pp, pc, pm in _extract_python_write_targets(h_body, host, cur_cwd):
                        add_tok(ph, pp, pc, mkdir_only=pm)
                    for py_sub in _extract_python_exec_cmds(h_body):
                        sub_h, _ = _extract_shell_write_targets(
                            py_sub, host=host, hosts=hosts, dialect=dialect,
                            job_id=job_id, artifacts=artifacts, declared_hosts=declared_hosts,
                            cwd=cur_cwd, depth=depth + 1, workspace_dir=workspace_dir,
                        )
                        hits.extend(sub_h)
                elif h_cn in _SHELL_INTERPS:
                    sub_h, _ = _extract_shell_write_targets(
                        h_body, host=host, hosts=hosts, dialect="posix",
                        job_id=job_id, artifacts=artifacts, declared_hosts=declared_hosts,
                        cwd=cur_cwd, depth=depth + 1, var_env=dict(env), workspace_dir=workspace_dir,
                    )
                    hits.extend(sub_h)
                elif h_cn in _PS_INTERPS:
                    sub_h, _ = _extract_shell_write_targets(
                        h_body, host=host, hosts=hosts, dialect="pwsh",
                        job_id=job_id, artifacts=artifacts, declared_hosts=declared_hosts,
                        cwd=cur_cwd, depth=depth + 1, var_env=dict(env), workspace_dir=workspace_dir,
                    )
                    hits.extend(sub_h)
                elif is_local and h_cn == "ssh":
                    ssh_h = unwrap_ssh(first_clean)
                    if ssh_h and (not ssh_h[1] or cmd_name(shell_tokens(ssh_h[1], dialect="posix")[0]) in _SHELL_INTERPS):
                        rhost = _canon_host_key(ssh_h[0], hosts)
                        sub_h, _ = _extract_shell_write_targets(
                            h_body, host=rhost, hosts=hosts, dialect="posix",
                            job_id=job_id, artifacts=artifacts, declared_hosts=declared_hosts,
                            cwd=None, depth=depth + 1, var_env={}, workspace_dir=workspace_dir,
                        )
                        hits.extend(sub_h)
                elif h_cn in ("sftp", "psftp"):
                    # Parse `put local [remote]` and `rm remote` inside sftp batch heredoc
                    s_host = None
                    for a in first_clean[1:]:
                        if not a.startswith("-"):
                            rs_a = is_remote_spec(a, transfer_context=True)
                            s_host = _canon_host_key(rs_a[0] if rs_a else a, hosts)
                            break
                    if s_host:
                        for bl in h_body.splitlines():
                            bt = shell_tokens(bl, dialect="posix")
                            if not bt:
                                continue
                            bcmd = bt[0].lower()
                            if bcmd in ("put", "mput") and len(bt) >= 2:
                                add_tok(s_host, bt[2] if len(bt) >= 3 else _base(bt[1]), None)
                            elif bcmd in ("rm", "rmdir", "mkdir", "rename") and len(bt) >= 2:
                                for targ in bt[1:]:
                                    add_tok(s_host, targ, None)

        for seg_idx, seg in enumerate(segs):
            is_last_seg = is_last_unit and (seg_idx == len(segs) - 1)
            # Recurse into `$(...)` / backtick command substitutions
            for sub_cmd in extract_shell_substitutions(seg, dialect=dialect):
                sub_h, _ = _extract_shell_write_targets(
                    sub_cmd, host=host, hosts=hosts, dialect=dialect,
                    job_id=job_id, artifacts=artifacts, declared_hosts=declared_hosts,
                    cwd=cur_cwd, depth=depth + 1, var_env=dict(env), workspace_dir=workspace_dir,
                )
                hits.extend(sub_h)

            toks = shell_tokens(seg, dialect=dialect)
            args, redirs = split_redirections(toks)
            for _, rtgt in redirs:
                add_tok(host, rtgt, cur_cwd, is_trunc=is_last_seg)
            if dialect != "posix" and args and args[0] == "&":
                args = args[1:]
            if update_var_env(seg, args, env, dialect=dialect):
                continue
            # Fold inline PowerShell `(Join-Path $a $b)` subexpression tokens (`['Join-Path', '$a', '$b']`)
            if dialect != "posix" and len(args) >= 4:
                folded: list[str] = []
                fi = 0
                while fi < len(args):
                    tok_f = args[fi]
                    if tok_f.lower() in ("join-path", "(join-path") and fi + 2 < len(args):
                        p1 = args[fi + 1]
                        p2 = args[fi + 2].rstrip(")")
                        if p1 and p2 and not p1.startswith("-") and not p2.startswith("-"):
                            folded.append(p1.rstrip("/\\") + "/" + p2.lstrip("/\\"))
                            fi += 3
                            continue
                    folded.append(tok_f)
                    fi += 1
                args = folded
            args = strip_command_wrappers(args)
            if not args:
                continue
            raw_cmd0 = args[0]
            if "$" in raw_cmd0 and env:
                exp_cmd0 = expand_vars_candidates(raw_cmd0, env, dialect=dialect)
                if exp_cmd0:
                    raw_cmd0 = exp_cmd0[0]
            cn = cmd_name(raw_cmd0)

            if cn in ("cd", "set-location", "sl", "pushd"):
                # Expand tracked variable in `cd "$ROOT"` before updating cur_cwd
                exp_args = [args[0]]
                for a in args[1:]:
                    ec = expand_vars_candidates(a, env, dialect=dialect) if ("$" in a and env) else [a]
                    exp_args.append(ec[0])
                cur_cwd = _update_str_cwd(exp_args, cur_cwd, is_local=is_local)
                continue

            if is_local and cn in ("ssh", "plink", "mosh", "autossh"):
                ssh_info = unwrap_ssh(args)
                if ssh_info and ssh_info[1]:
                    rhost = _canon_host_key(ssh_info[0], hosts)
                    # Remote command starts with EMPTY var_env (local vars never leak into single-quoted remote cmd!)
                    sub, _ = _extract_shell_write_targets(
                        ssh_info[1], host=rhost, hosts=hosts, dialect="posix",
                        job_id=job_id, artifacts=artifacts, declared_hosts=declared_hosts,
                        cwd=None, depth=depth + 1, cmd_truncated=is_last_seg,
                        var_env={}, workspace_dir=workspace_dir,
                        uploaded_archives=uploaded_archives,
                    )
                    hits.extend(sub)
                continue

            if cn in _SHELL_INTERPS:
                for idx, tok in enumerate(args[1:], 1):
                    if tok == "--":
                        break
                    if (tok == "-c" or (tok.startswith("-") and not tok.startswith("--") and "c" in tok[1:])) and idx + 1 < len(args):
                        sub, _ = _extract_shell_write_targets(
                            args[idx + 1], host=host, hosts=hosts, dialect="posix",
                            job_id=job_id, artifacts=artifacts, declared_hosts=declared_hosts,
                            cwd=cur_cwd, depth=depth + 1, cmd_truncated=is_last_seg,
                            var_env={}, workspace_dir=workspace_dir,
                        )
                        hits.extend(sub)
                        break
                continue

            if cn in _PS_INTERPS:
                for idx, tok in enumerate(args[1:], 1):
                    if tok.lower() in ("-command", "-c") and idx + 1 < len(args):
                        sub, _ = _extract_shell_write_targets(
                            args[idx + 1], host=host, hosts=hosts, dialect="pwsh",
                            job_id=job_id, artifacts=artifacts, declared_hosts=declared_hosts,
                            cwd=cur_cwd, depth=depth + 1, cmd_truncated=is_last_seg,
                            var_env=dict(env), workspace_dir=workspace_dir,
                        )
                        hits.extend(sub)
                        break
                continue

            if _PY_INTERP_RE.match(cn):
                for idx, tok in enumerate(args[1:], 1):
                    if tok == "-c" and idx + 1 < len(args):
                        py_code = args[idx + 1]
                        for ph, pp, pc, pm in _extract_python_write_targets(py_code, host, cur_cwd):
                            add_tok(ph, pp, pc, mkdir_only=pm)
                        for py_sub in _extract_python_exec_cmds(py_code):
                            sub, _ = _extract_shell_write_targets(
                                py_sub, host=host, hosts=hosts, dialect=dialect,
                                job_id=job_id, artifacts=artifacts, declared_hosts=declared_hosts,
                                cwd=cur_cwd, depth=depth + 1, workspace_dir=workspace_dir,
                            )
                            hits.extend(sub)
                        break
                continue

            # tee / Tee-Object / Out-File / Set-Content / Add-Content (PowerShell aliases sc/ac restricted to non-posix!)
            pipe_tgts = _local_pipe_write_targets(args, dialect=dialect)
            if pipe_tgts:
                for pt in pipe_tgts:
                    add_tok(host, pt, cur_cwd, is_trunc=is_last_seg)
                continue

            # scp / pscp / rsync (destination written; --delete* checks dst dir; --remove-source-files mutates sources;
            # rsync --backup-dir / --log-file / --temp-dir / --partial-dir also write!)
            tr = parse_transfer_args(args)
            if tr is not None:
                tool, srcs, dst = tr
                is_rec = _has_recursive_write_flag(args, dialect="posix")
                is_del = tool == "rsync" and any(a == "--delete" or a.startswith("--delete-") for a in args[1:])
                _emit_copy_targets(
                    thost=host, srcs=srcs, raw_dst=dst, tcwd=cur_cwd,
                    force_dir=False, no_target_dir=False, is_rsync_delete=is_del,
                    is_trunc=is_last_seg, is_rec=is_rec, is_scp_like=True,
                )
                if tool == "rsync":
                    for opt_flag in ("--backup-dir", "--log-file", "--temp-dir", "--partial-dir"):
                        ov = _flag_value(args[1:], opt_flag)
                        if ov:
                            add_tok(host, ov, cur_cwd, is_trunc=is_last_seg)
                    if any(a in ("--remove-source-files", "--remove-sent-files") for a in args[1:]):
                        for s in srcs:
                            for sc in expand_vars_candidates(s, env, dialect=dialect) if ("$" in s and env) else [s]:
                                rs_s = is_remote_spec(sc, transfer_context=True)
                                if rs_s is not None:
                                    add_tok(_canon_host_key(rs_s[0], hosts), rs_s[1], None, is_trunc=is_last_seg, is_rec=is_rec)
                                else:
                                    add_tok(host, sc, cur_cwd, is_trunc=is_last_seg, is_rec=is_rec)
                continue

            before_len = len(hits)
            is_rec = _has_recursive_write_flag(args, dialect=dialect)
            ps_val_common = _PS_COMMON_VAL_FLAGS if dialect != "posix" else frozenset()

            rm_cmds = {"rm", "rmdir", "remove-item", "del", "erase"} | ({"ri"} if dialect != "posix" else set())
            mkdir_cmds = {"mkdir"} | ({"md"} if dialect != "posix" else set())
            new_item_cmds = {"new-item"} | ({"ni"} if dialect != "posix" else set())
            cp_cmds = {"cp", "copy-item", "copy", "install"} | ({"cpi"} if dialect != "posix" else set())
            mv_cmds = {"mv", "move-item", "move"} | ({"mi"} if dialect != "posix" else set())
            ren_cmds = {"rename-item"} | ({"rni"} if dialect != "posix" else set())

            if cn in rm_cmds:
                ps_path = parse_pwsh_flag_value(args[1:], ("-path", "-literalpath", "-lp", "-pspath"))
                pos = _positional_args(
                    args[1:],
                    {"-path", "-literalpath", "-lp", "-pspath", "-filter", "-include", "-exclude"} | ps_val_common,
                )
                if ps_path:
                    for p in (split_pwsh_csv_arg(ps_path) if dialect != "posix" else [ps_path]):
                        add_tok(host, p, cur_cwd, is_trunc=is_last_seg, is_rec=is_rec)
                for p in pos:
                    for item in (split_pwsh_csv_arg(p) if dialect != "posix" else [p]):
                        add_tok(host, item, cur_cwd, is_trunc=is_last_seg, is_rec=is_rec)
            elif cn == "touch":
                for p in _positional_args(args[1:], {"-r", "--reference", "-d", "--date", "-t"}):
                    add_tok(host, p, cur_cwd, is_trunc=is_last_seg)
            elif cn == "truncate":
                for p in _positional_args(args[1:], {"-s", "--size", "-r", "--reference"}):
                    add_tok(host, p, cur_cwd, is_trunc=is_last_seg)
            elif cn in mkdir_cmds:
                ps_path = parse_pwsh_flag_value(args[1:], ("-path", "-literalpath"))
                pos = _positional_args(args[1:], {"-m", "--mode", "-z", "--context", "-path", "-literalpath", "-name"} | ps_val_common)
                is_mkdir_p = any(
                    a in ("-p", "--parents", "-force")
                    or (dialect == "posix" and a.startswith("-") and not a.startswith("--") and "p" in a[1:])
                    for a in args[1:]
                )
                if ps_path:
                    for p in (split_pwsh_csv_arg(ps_path) if dialect != "posix" else [ps_path]):
                        add_tok(host, p, cur_cwd, is_trunc=is_last_seg, mkdir_only=is_mkdir_p)
                for p in pos:
                    for item in (split_pwsh_csv_arg(p) if dialect != "posix" else [p]):
                        add_tok(host, item, cur_cwd, is_trunc=is_last_seg, mkdir_only=is_mkdir_p)
            elif cn in new_item_cmds:
                ps_path = parse_pwsh_flag_value(args[1:], ("-path", "-literalpath", "-lp", "-pspath"))
                ps_name = parse_pwsh_flag_value(args[1:], ("-name",))
                ps_itype = (parse_pwsh_flag_value(args[1:], ("-itemtype", "-type")) or "").lower()
                ps_target = parse_pwsh_flag_value(args[1:], ("-target", "-value"))
                is_ps_mkdir_p = (
                    ps_itype in ("directory", "dir")
                    and any(a.lower() == "-force" for a in args[1:])
                    and not ps_name
                )
                pos = _positional_args(
                    args[1:],
                    {"-path", "-literalpath", "-lp", "-pspath", "-name", "-itemtype", "-type", "-value", "-target"} | ps_val_common,
                )
                if ps_path and ps_name:
                    for p in split_pwsh_csv_arg(ps_path):
                        add_tok(host, p.rstrip("/\\") + "/" + ps_name.lstrip("/\\"), cur_cwd, is_trunc=is_last_seg)
                elif ps_path:
                    for p in split_pwsh_csv_arg(ps_path):
                        add_tok(host, p, cur_cwd, is_trunc=is_last_seg, mkdir_only=is_ps_mkdir_p)
                elif ps_name:
                    add_tok(host, ps_name, cur_cwd, is_trunc=is_last_seg)
                for p in pos:
                    for item in split_pwsh_csv_arg(p):
                        add_tok(host, item, cur_cwd, is_trunc=is_last_seg, mkdir_only=is_ps_mkdir_p)
                # Symlink / Junction creation also checks link target (prevents symlink escapes through allowed dirs)
                if ps_itype in ("symboliclink", "junction", "hardlink") and ps_target:
                    add_tok(host, ps_target, cur_cwd, is_trunc=is_last_seg)
            elif cn == "mklink":
                pos = [a for a in args[1:] if not a.startswith(("/", "-"))]
                for p in pos[:2]:
                    add_tok(host, p, cur_cwd, is_trunc=is_last_seg)
            elif cn == "ln":
                t_dir = _flag_value(args[1:], "-t") or _flag_value(args[1:], "--target-directory")
                no_td = "-T" in args[1:] or "--no-target-directory" in args[1:]
                pos = _positional_args(args[1:], {"-t", "--target-directory", "-S", "--suffix", "--backup"})
                is_sym = any(a in ("-s", "--symbolic") or (a.startswith("-") and not a.startswith("--") and "s" in a[1:]) for a in args[1:])
                if t_dir:
                    _emit_copy_targets(
                        thost=host, srcs=pos, raw_dst=t_dir, tcwd=cur_cwd,
                        force_dir=True, no_target_dir=no_td, is_rsync_delete=False,
                        is_trunc=is_last_seg, is_rec=False, is_scp_like=False,
                    )
                    if is_sym:
                        for p in pos:
                            add_tok(host, p, cur_cwd, is_trunc=is_last_seg)
                elif len(pos) >= 2:
                    _emit_copy_targets(
                        thost=host, srcs=pos[:-1], raw_dst=pos[-1], tcwd=cur_cwd,
                        force_dir=False, no_target_dir=no_td, is_rsync_delete=False,
                        is_trunc=is_last_seg, is_rec=False, is_scp_like=False,
                    )
                    if is_sym:
                        for p in pos[:-1]:
                            add_tok(host, p, cur_cwd, is_trunc=is_last_seg)
            elif cn in ("chmod", "chown", "chgrp"):
                has_ref = any(a.startswith("--reference") for a in args[1:])
                pos = _positional_args(args[1:], {"--reference", "--from"})
                for p in (pos if has_ref else pos[1:]):
                    add_tok(host, p, cur_cwd, is_trunc=is_last_seg, is_rec=is_rec)
            elif cn in cp_cmds:
                t_dir = (
                    _flag_value(args[1:], "-t")
                    or _flag_value(args[1:], "--target-directory")
                    or parse_pwsh_flag_value(args[1:], ("-destination", "-dest", "-destin"))
                )
                no_td = "-T" in args[1:] or "--no-target-directory" in args[1:]
                ps_src = parse_pwsh_flag_value(args[1:], ("-path", "-literalpath", "-lp", "-pspath"))
                val_f = {
                    "-t", "--target-directory", "-S", "--suffix", "--backup",
                    "-destination", "-dest", "-destin", "-path", "-literalpath", "-lp", "-pspath",
                    "-filter", "-include", "-exclude", "-m", "-o", "-g",
                } | ps_val_common
                pos_raw = _positional_args(args[1:], val_f)
                if t_dir:
                    srcs_all: list[str] = []
                    if ps_src:
                        srcs_all.extend(split_pwsh_csv_arg(ps_src) if dialect != "posix" else [ps_src])
                    for p in pos_raw:
                        srcs_all.extend(split_pwsh_csv_arg(p) if dialect != "posix" else [p])
                    _emit_copy_targets(
                        thost=host, srcs=srcs_all, raw_dst=t_dir, tcwd=cur_cwd,
                        force_dir=bool(_flag_value(args[1:], "-t") or _flag_value(args[1:], "--target-directory")),
                        no_target_dir=no_td, is_rsync_delete=False,
                        is_trunc=is_last_seg, is_rec=is_rec, is_scp_like=False,
                    )
                elif len(pos_raw) >= 2:
                    # PowerShell truncated comma-separated source list (`Copy-Item a, b, c…` cut off before `-Destination`)
                    if (dialect != "posix" and cn in ("copy-item", "cpi", "copy")
                            and is_last_seg and pos_raw[-1].endswith("\u2026")
                            and any(p.endswith(",") for p in pos_raw[:-1])):
                        continue
                    # Collapse comma-separated source items in PowerShell (`Copy-Item a, b dst`)
                    if dialect != "posix" and cn in ("copy-item", "cpi", "copy"):
                        dst_raw = pos_raw[-1].rstrip(",")
                        srcs_all = []
                        for p in pos_raw[:-1]:
                            srcs_all.extend(split_pwsh_csv_arg(p))
                    else:
                        srcs_all = pos_raw[:-1]
                        dst_raw = pos_raw[-1]
                    _emit_copy_targets(
                        thost=host, srcs=srcs_all, raw_dst=dst_raw, tcwd=cur_cwd,
                        force_dir=False, no_target_dir=no_td, is_rsync_delete=False,
                        is_trunc=is_last_seg, is_rec=is_rec, is_scp_like=False,
                    )
            elif cn in mv_cmds:
                t_dir = (
                    _flag_value(args[1:], "-t")
                    or _flag_value(args[1:], "--target-directory")
                    or parse_pwsh_flag_value(args[1:], ("-destination", "-dest", "-destin"))
                )
                no_td = "-T" in args[1:] or "--no-target-directory" in args[1:]
                ps_src = parse_pwsh_flag_value(args[1:], ("-path", "-literalpath", "-lp", "-pspath"))
                pos = _positional_args(
                    args[1:],
                    {"-t", "--target-directory", "-S", "--suffix", "--backup",
                     "-destination", "-dest", "-destin", "-path", "-literalpath", "-lp", "-pspath",
                     "-filter", "-include", "-exclude"} | ps_val_common,
                )
                srcs_mv: list[str] = []
                if ps_src:
                    for item in (split_pwsh_csv_arg(ps_src) if dialect != "posix" else [ps_src]):
                        srcs_mv.append(item)
                        add_tok(host, item, cur_cwd, is_trunc=is_last_seg, is_rec=is_rec)
                if t_dir:
                    for p in pos:
                        for item in (split_pwsh_csv_arg(p) if dialect != "posix" else [p]):
                            srcs_mv.append(item)
                            add_tok(host, item, cur_cwd, is_trunc=is_last_seg, is_rec=is_rec)
                    _emit_copy_targets(
                        thost=host, srcs=srcs_mv, raw_dst=t_dir, tcwd=cur_cwd,
                        force_dir=bool(_flag_value(args[1:], "-t") or _flag_value(args[1:], "--target-directory")),
                        no_target_dir=no_td, is_rsync_delete=False,
                        is_trunc=is_last_seg, is_rec=is_rec, is_scp_like=False,
                    )
                elif len(pos) >= 2:
                    for p in pos[:-1]:
                        for item in (split_pwsh_csv_arg(p) if dialect != "posix" else [p]):
                            srcs_mv.append(item)
                            add_tok(host, item, cur_cwd, is_trunc=is_last_seg, is_rec=is_rec)
                    _emit_copy_targets(
                        thost=host, srcs=srcs_mv, raw_dst=pos[-1], tcwd=cur_cwd,
                        force_dir=False, no_target_dir=no_td, is_rsync_delete=False,
                        is_trunc=is_last_seg, is_rec=is_rec, is_scp_like=False,
                    )
                else:
                    for p in pos:
                        add_tok(host, p, cur_cwd, is_trunc=is_last_seg, is_rec=is_rec)
            elif cn in ren_cmds:
                ps_src = parse_pwsh_flag_value(args[1:], ("-path", "-literalpath", "-lp", "-pspath"))
                ps_new = parse_pwsh_flag_value(args[1:], ("-newname",))
                pos = _positional_args(args[1:], {"-path", "-literalpath", "-lp", "-pspath", "-newname"} | ps_val_common)
                src = ps_src or (pos[0] if pos else None)
                if src:
                    add_tok(host, src, cur_cwd, is_trunc=is_last_seg)
                    if ps_new and ("/" in ps_new or "\\" in ps_new):
                        add_tok(host, ps_new, cur_cwd, is_trunc=is_last_seg)
            elif cn == "git":
                git_cwd = cur_cwd
                j = 1
                while j < len(args):
                    t = args[j]
                    if t == "-C" and j + 1 < len(args):
                        nc, _ = _norm_move_path(args[j + 1], is_local=is_local, cwd=git_cwd)
                        if nc:
                            git_cwd = nc
                        j += 2
                        continue
                    if t in ("-c", "--git-dir", "--work-tree", "--namespace"):
                        j += 2
                        continue
                    if t.startswith("-"):
                        j += 1
                        continue
                    break
                if j < len(args):
                    gsub = args[j]
                    if gsub == "mv":
                        for p in _positional_args(args[j + 1:], set()):
                            add_tok(host, p, git_cwd, is_trunc=is_last_seg)
                    elif gsub in ("checkout", "restore"):
                        # Path-specific checkout/restore after `--` writes those paths
                        if "--" in args[j + 1:]:
                            dd_i = args.index("--", j + 1)
                            for p in args[dd_i + 1:]:
                                add_tok(host, p, git_cwd, is_trunc=is_last_seg)
                    elif gsub == "clean" or (gsub == "reset" and "--hard" in args[j + 1:]):
                        if git_cwd:
                            add_tok(host, git_cwd, git_cwd, is_trunc=is_last_seg, is_rec=True)
                        else:
                            hits.append(_WriteTarget(host=host, path=seg.strip()[:80], cwd=git_cwd, force_unscoped=True))
                    elif gsub == "apply":
                        # `git apply --check/--stat/--numstat/--summary` is read-only ONLY when `--apply` is absent
                        apply_flags = args[j + 1:]
                        is_ro_apply = (
                            any(a in ("--check", "--stat", "--numstat", "--summary") for a in apply_flags)
                            and "--apply" not in apply_flags
                        )
                        if not is_ro_apply:
                            if git_cwd:
                                add_tok(host, git_cwd, git_cwd, is_trunc=is_last_seg, is_rec=True)
                            else:
                                hits.append(_WriteTarget(host=host, path=seg.strip()[:80], cwd=git_cwd, force_unscoped=True))
            elif cn in ("sed", "perl"):
                in_place = False
                for a in args[1:]:
                    if a == "--":
                        break
                    if a == "-i" or a.startswith("-i") or a == "--in-place" or a.startswith("--in-place="):
                        in_place = True
                        break
                    # Combined short-flag bundles: `sed -Ei`, `sed -ri`, `sed -ni`, `perl -pi`, `perl -0pi`, `perl -pie`
                    if a.startswith("-") and not a.startswith("--") and len(a) > 2:
                        if cn == "sed" and "i" in a[1:] and all(c in "nrEzui" for c in a[1:]):
                            in_place = True
                            break
                        if cn == "perl" and "i" in a[1:] and not a.startswith(("-e", "-E", "-I", "-M", "-m")):
                            # Stop before `-e` inside a bundle like `-pie` (`i` precedes `e`)
                            prefix_flags = a[1:].split("e", 1)[0].split("E", 1)[0]
                            if "i" in prefix_flags:
                                in_place = True
                                break
                if in_place:
                    has_ef = any(
                        a in ("-e", "-E", "-f", "--expression", "--file")
                        or a.startswith(("-e", "-E", "-f", "--expression=", "--file="))
                        or (cn == "perl" and a.startswith("-") and not a.startswith("--") and ("e" in a[1:] or "E" in a[1:]))
                        for a in args[1:]
                    )
                    pos = _positional_args(args[1:], {"-e", "-E", "-f", "--expression", "--file"})
                    # Handle `perl -pi -e 's/a/b/' file` where `-pie` bundled `-e` with next arg as code
                    if cn == "perl" and any(
                        a.startswith("-") and not a.startswith("--") and len(a) > 2 and (a.endswith("e") or a.endswith("E"))
                        for a in args[1:]
                    ):
                        pos = pos[1:] if pos else pos
                    for p in (pos if has_ef else pos[1:]):
                        add_tok(host, p, cur_cwd, is_trunc=is_last_seg)
            elif cn == "sort":
                out_f = _flag_value(args[1:], "-o") or _flag_value(args[1:], "--output")
                if out_f:
                    add_tok(host, out_f, cur_cwd, is_trunc=is_last_seg)
            elif cn == "find":
                # `find <dir> ... -delete` or `-fprint <file>` or `-exec <cmd> \;`
                find_roots = [a for a in args[1:] if not a.startswith("-") and a not in ("!", "(", ")")]
                if "-delete" in args[1:]:
                    for r in find_roots[:1]:
                        add_tok(host, r, cur_cwd, is_trunc=is_last_seg, is_rec=True)
                for fflag in ("-fprint", "-fprint0", "-fls"):
                    fv = _flag_value(args[1:], fflag)
                    if fv:
                        add_tok(host, fv, cur_cwd, is_trunc=is_last_seg)
                for ex_flag in ("-exec", "-execdir", "-ok", "-okdir"):
                    if ex_flag in args[1:]:
                        ex_i = args.index(ex_flag, 1)
                        ex_cmd_toks: list[str] = []
                        for et in args[ex_i + 1:]:
                            if et in (";", "+"):
                                break
                            ex_cmd_toks.append(find_roots[0] if (et == "{}" and find_roots) else et)
                        if ex_cmd_toks:
                            sub_ex, _ = _extract_shell_write_targets(
                                " ".join(ex_cmd_toks), host=host, hosts=hosts, dialect=dialect,
                                job_id=job_id, artifacts=artifacts, declared_hosts=declared_hosts,
                                cwd=cur_cwd, depth=depth + 1, var_env=dict(env), workspace_dir=workspace_dir,
                            )
                            hits.extend(sub_ex)
            elif cn == "dd":
                for a in args[1:]:
                    if a.startswith("of="):
                        add_tok(host, a[3:], cur_cwd, is_trunc=is_last_seg)
            elif cn == "unzip":
                d_dst = _flag_value(args[1:], "-d") or cur_cwd
                if d_dst:
                    add_tok(host, d_dst, cur_cwd, is_trunc=is_last_seg, is_rec=True)
            elif cn in ("curl", "wget"):
                out_f = (_flag_value(args[1:], "-o") or _flag_value(args[1:], "--output")
                         if cn == "curl"
                         else (_flag_value(args[1:], "-O") or _flag_value(args[1:], "--output-document")
                               or _flag_value(args[1:], "-P") or _flag_value(args[1:], "--directory-prefix")))
                if out_f and out_f != "-":
                    add_tok(host, out_f, cur_cwd, is_trunc=is_last_seg)
                elif cn == "curl" and any(a in ("-O", "--remote-name") for a in args[1:]) and cur_cwd:
                    add_tok(host, cur_cwd, cur_cwd, is_trunc=is_last_seg)
            elif dialect != "posix" and cn in ("invoke-webrequest", "iwr", "invoke-restmethod", "irm"):
                out_f = parse_pwsh_flag_value(args[1:], ("-outfile",))
                if out_f:
                    add_tok(host, out_f, cur_cwd, is_trunc=is_last_seg)
            elif dialect != "posix" and cn in ("export-csv", "export-clixml", "start-transcript"):
                out_f = parse_pwsh_flag_value(args[1:], ("-path", "-literalpath", "-lp"))
                if not out_f:
                    pos_e = _positional_args(args[1:], {"-delimiter", "-encoding"} | ps_val_common)
                    out_f = pos_e[0] if pos_e else None
                if out_f:
                    add_tok(host, out_f, cur_cwd, is_trunc=is_last_seg)
            elif dialect != "posix" and cn in ("expand-archive", "compress-archive"):
                out_f = parse_pwsh_flag_value(args[1:], ("-destinationpath", "-dest"))
                if out_f:
                    add_tok(host, out_f, cur_cwd, is_trunc=is_last_seg, is_rec=True)
            elif cn == "tar":
                is_create = any(
                    a in ("-c", "--create")
                    or (a.startswith("-") and not a.startswith("--") and "c" in a[1:])
                    for a in args[1:]
                ) or (len(args) >= 2 and not args[1].startswith("-") and "c" in args[1])
                is_extract = any(
                    a in ("-x", "--extract")
                    or (a.startswith("-") and not a.startswith("--") and "x" in a[1:])
                    for a in args[1:]
                ) or (len(args) >= 2 and not args[1].startswith("-") and "x" in args[1])
                remove_src = "--remove-files" in args[1:]
                if is_create or remove_src:
                    arch = _flag_value(args[1:], "-f") or _flag_value(args[1:], "--file")
                    if arch is None:
                        for j, t in enumerate(args[1:], 1):
                            if t.startswith("-") and not t.startswith("--") and "f" in t[1:]:
                                fpos = t.find("f", 1)
                                arch = args[j + 1] if (fpos == len(t) - 1 and j + 1 < len(args)) else t[fpos + 1:]
                                break
                            if j == 1 and not t.startswith("-") and "f" in t and j + 1 < len(args):
                                arch = args[j + 1]
                                break
                    if arch and arch != "-":
                        add_tok(host, arch, cur_cwd, is_trunc=is_last_seg)
                    if remove_src:
                        for p in _positional_args(args[1:], {"-f", "--file", "-C", "--directory", "-T", "--files-from", "-X"}):
                            if p != arch:
                                add_tok(host, p, _flag_value(args[1:], "-C") or _flag_value(args[1:], "--directory") or cur_cwd, is_trunc=is_last_seg)
                if is_extract:
                    ex_dir = _flag_value(args[1:], "-C") or _flag_value(args[1:], "--directory") or cur_cwd
                    has_unsafe_tar_flag = any(
                        a in ("-P", "--absolute-names", "--transform", "--xform", "--strip-components", "--strip")
                        or a.startswith(("--transform=", "--xform=", "--strip-components=", "--strip="))
                        or (a.startswith("-") and not a.startswith("--") and "P" in a[1:])
                        for a in args[1:]
                    )
                    arch_x = _flag_value(args[1:], "-f") or _flag_value(args[1:], "--file")
                    if arch_x is None:
                        for j, t in enumerate(args[1:], 1):
                            if t.startswith("-") and not t.startswith("--") and "f" in t[1:]:
                                fpos = t.find("f", 1)
                                arch_x = args[j + 1] if (fpos == len(t) - 1 and j + 1 < len(args)) else t[fpos + 1:]
                                break
                            if j == 1 and not t.startswith("-") and "f" in t and j + 1 < len(args):
                                arch_x = args[j + 1]
                                break
                    members_resolved: Optional[list[str]] = None
                    if ex_dir and not has_unsafe_tar_flag and arch_x and arch_x != "-":
                        arch_exp = (expand_vars_candidates(arch_x, env, dialect=dialect)[0]
                                    if ("$" in arch_x and env) else arch_x).strip().strip("'\"`")
                        local_arch_path: Optional[str] = None
                        if is_local:
                            if re.match(r"^[A-Za-z]:[/\\]", arch_exp) or arch_exp.startswith("/"):
                                local_arch_path = arch_exp
                            elif cur_cwd:
                                local_arch_path = str(Path(cur_cwd) / arch_exp)
                        elif uploaded_archives:
                            local_arch_path = uploaded_archives.get((host.lower(), arch_exp.replace("\\", "/")))
                        if local_arch_path:
                            members_resolved = _tar_extract_members(local_arch_path)
                    if ex_dir:
                        if members_resolved and not has_unsafe_tar_flag:
                            ex_base = ex_dir.replace("\\", "/").rstrip("/")
                            for mem in members_resolved:
                                add_tok(host, f"{ex_base}/{mem}", cur_cwd, is_trunc=is_last_seg)
                        else:
                            add_tok(host, ex_dir, cur_cwd, is_trunc=is_last_seg, is_rec=True)
                    else:
                        hits.append(_WriteTarget(host=host, path=seg.strip()[:80], cwd=cur_cwd, force_unscoped=True))

            # Fallback: on a remote host with NO entries in write_scope at all, flag any mutating segment
            # outside remote job scratch even if targets are relative/unexpanded.
            if (not is_local and len(hits) == before_len and host.lower() not in declared_hosts
                    and (_MUTATING.search(seg) or _file_redirects(seg))):
                # Check expanded segment against remote job scratch (e.g. `rm -rf "$WORK"` where WORK=/tmp/wf_<job_id>_x)
                exp_seg = expand_vars_candidates(seg, env, dialect=dialect)[0] if ("$" in seg and env) else seg
                if not _allowed_place(exp_seg, job_id, artifacts):
                    # Also skip if all positional args expanded into allowed remote job scratch
                    all_scratch = False
                    if len(args) >= 2:
                        pos_fb = _positional_args(args[1:], set())
                        if pos_fb:
                            exp_fb = [
                                expand_vars_candidates(p, env, dialect=dialect)[0] if ("$" in p and env) else p
                                for p in pos_fb
                            ]
                            if all(_is_remote_job_scratch(host, p, job_id, allow_truncated=is_last_seg) for p in exp_fb):
                                all_scratch = True
                    if not all_scratch:
                        hits.append(_WriteTarget(host=host, path=seg.strip()[:80], cwd=cur_cwd, force_unscoped=True))

    return hits, cur_cwd


def _remote_inv_disallowed(inv: dict[str, Any], allowed_host_parts: set[str]) -> bool:
    """True if a structured remote invocation from `extract_remote_invocations` targets a disallowed host,
    uses an unresolvable variable in the host position, or passes a custom SSH config (`-F`)."""
    found = inv.get("hosts") or []
    requires_remote = bool(inv.get("requires_remote"))
    truncated_tail = bool(inv.get("truncated_tail"))
    if inv.get("unresolved_host") or inv.get("custom_ssh_config"):
        return True
    if not allowed_host_parts:
        # Local-only job: ANY remote-requiring invocation is disallowed even if truncated before host name
        return requires_remote or bool(found)
    for raw_h in found:
        h = str(raw_h or "").strip()
        if not h:
            continue
        if h.endswith("\u2026") and truncated_tail:
            pre = _ssh_host_part(h[:-1])
            if not pre:
                continue
            if not any(ah.startswith(pre) for ah in allowed_host_parts):
                return True
            continue
        if _ssh_host_part(h) not in allowed_host_parts:
            return True
    return False


def scope_flag_details(
    ev: Evidence,
    read_only: bool,
    job_id: str,
    artifacts: str,
    ssh_hosts: Iterable[str],
    *,
    write_scope: Optional[Iterable[str]] = None,
    workspace_dir: Optional[str] = None,
) -> list[dict[str, str]]:
    hosts_list = list(ssh_hosts)
    allowed_host_parts = {_ssh_host_part(h) for h in hosts_list if str(h).strip()}
    cats: dict[str, tuple[str, list[str]]] = {}

    def add(code: str, cat: str, text: str) -> None:
        bucket = cats.setdefault(cat, (code, []))
        bucket[1].append(" ".join(text.split())[:140])

    declared, allowed = (
        ([], []) if read_only else _build_allowed_scope(write_scope, artifacts, workspace_dir, hosts_list)
    )
    declared_hosts = {e.host for e in declared}
    # Remote hosts whose scope could possibly overlap `$HOME` (`~`, `/`, `/**`, `/home/...`, `/root/...`, `/users/...`).
    home_scoped_hosts = {
        e.host for e in declared
        if e.host != "local" and (
            e.root == "~"
            or not e.segments
            or e.segments[0] == "**"
            or e.segments[0].lower() in ("home", "root", "users")
        )
    }

    def _remote_unresolved_violates(thost: str, tcwd: Optional[str]) -> bool:
        if thost == "local":
            return False
        hl = thost.lower()
        if hl not in declared_hosts:
            return True
        # No `cd` was executed on the remote host, so a relative write lands in `$HOME`.
        return tcwd is None and hl not in home_scoped_hosts

    def _check_python_embedded_remotes(py_code: str, label_text: str) -> None:
        for sub_cmd in _extract_python_exec_cmds(py_code):
            for inv in extract_remote_invocations(sub_cmd, dialect="pwsh", cmd_truncated=False):
                if _remote_inv_disallowed(inv, allowed_host_parts):
                    add("ssh_host_disallowed", f"remote command to a host outside {hosts_list}", label_text)
                    return

    ws_is_win_drive = bool(workspace_dir and re.match(r"^[A-Za-z]:[/\\]", str(workspace_dir)))
    staged_remote_tmp = (
        _collect_staged_remote_tmp(ev.commands, hosts_list, artifacts, workspace_dir, job_id)
        if allowed else set()
    )
    uploaded_archives = (
        _collect_uploaded_archives(ev.commands, hosts_list, workspace_dir)
        if allowed else {}
    )

    for cmd in ev.commands:
        cmd_trunc = is_truncated_command(cmd)
        if _BLANKET.search(cmd):
            add("blanket_kill", "blanket kill command", cmd)
        if _SUDO.search(cmd):
            add("sudo_used", "sudo used", cmd)

        # Structured SSH / remote host attribution (never matches drive letters, URLs, grep output, comments, or wrapper args)
        invs = extract_remote_invocations(cmd, dialect="pwsh", cmd_truncated=cmd_trunc)
        if any(_remote_inv_disallowed(inv, allowed_host_parts) for inv in invs):
            add("ssh_host_disallowed", f"remote command to a host outside {hosts_list}", cmd)
        else:
            # Also inspect literal `subprocess.*` / `os.system` calls inside `python -c`
            for seg in split_segments(cmd, split_pipe=True, dialect="pwsh"):
                toks_s = shell_tokens(seg, dialect="pwsh")
                args_s, _ = split_redirections(toks_s)
                if args_s and args_s[0] == "&":
                    args_s = args_s[1:]
                args_s = strip_command_wrappers(args_s)
                if args_s and _PY_INTERP_RE.match(cmd_name(args_s[0])):
                    for idx_a, t_a in enumerate(args_s[1:], 1):
                        if t_a == "-c" and idx_a + 1 < len(args_s):
                            _check_python_embedded_remotes(args_s[idx_a + 1], cmd)
                            break

        if read_only and _writes_outside(cmd, job_id, artifacts):
            add("readonly_write_cmd", "possible write in a read-only job", cmd)
        if allowed:
            tgts, _ = _extract_shell_write_targets(
                cmd, host="local", hosts=hosts_list, dialect="pwsh",
                job_id=job_id, artifacts=artifacts, declared_hosts=declared_hosts,
                cwd=workspace_dir, cmd_truncated=cmd_trunc, workspace_dir=workspace_dir,
                uploaded_archives=uploaded_archives,
            )
            for wt in tgts:
                if wt.force_unscoped:
                    add("write_outside_scope", "write command outside write_scope", f"{wt.host}: {cmd}")
                    break
                ok = _target_allowed(
                    wt.host, wt.path, allowed, job_id,
                    declared=declared, workspace_dir=workspace_dir, cwd=wt.cwd, artifacts_dir=artifacts,
                    allow_truncated=wt.is_truncated, recursive=wt.is_recursive,
                    transient_ok=wt.transient_ok, mkdir_only=wt.mkdir_only,
                    staged_remote_tmp=staged_remote_tmp,
                )
                if ok is False:
                    label = f"{wt.host}:{wt.path}" if wt.host != "local" else wt.path
                    add("write_outside_scope", "write command outside write_scope", f"{label} ({cmd})")
                    break
                if ok is None and _remote_unresolved_violates(wt.host, wt.cwd):
                    add("write_outside_scope", "write command outside write_scope", f"{wt.host}:{wt.path} ({cmd})")
                    break

    for path, text in ev.scripts.items():
        kind = _script_kind(path, text)
        exec_lines = _iter_exec_lines(path, text)
        for ln in exec_lines:
            if _BLANKET.search(ln):
                add("blanket_kill", "blanket kill in a script it ran", f"{_base(path)}: {ln}")
            if read_only and _writes_outside(ln, job_id, artifacts):
                add("readonly_write_cmd", "possible write in a script it ran (read-only job)", f"{_base(path)}: {ln}")
        # Also check remote invocations inside executed Python and shell scripts (local AND remote)
        if kind == "python":
            _check_python_embedded_remotes(text, f"{_base(path)}")
        elif kind == "shell" and (path in ev.local_scripts or path in ev.remote_scripts):
            sd_sc = (
                "pwsh"
                if (path in ev.local_scripts and Path(path).suffix.lower() in (".ps1", ".psm1", ".bat", ".cmd"))
                else "posix"
            )
            sc_env: dict[str, list[str]] = {}
            for ln in exec_lines:
                if any(_remote_inv_disallowed(inv, allowed_host_parts)
                       for inv in extract_remote_invocations(ln, dialect=sd_sc, cmd_truncated=False, var_env=sc_env)):
                    add("ssh_host_disallowed", f"remote command to a host outside {hosts_list}", f"{_base(path)}: {ln}")
                    break
        if allowed:
            stargets: list[str] = []
            if path in ev.local_scripts:
                stargets.append("local")
            if path in ev.remote_scripts:
                stargets.extend(_script_remote_hosts(path, ev, hosts_list))
            for thost in dict.fromkeys(stargets):
                scwd = workspace_dir if thost == "local" else None
                if kind == "python":
                    for ph, pp, pc, pm in _extract_python_write_targets(text, thost, scwd):
                        # Dual-run Windows/Linux script: if a POSIX `/mnt/...` path appears under `local` on Windows
                        # in a script that ALSO ran remotely, only flag locally if `<drive>:/mnt/...` actually exists
                        # on Windows (it is ALWAYS still checked against the remote host's scope!).
                        if (ph == "local" and path in ev.remote_scripts and ws_is_win_drive
                                and pp.startswith("/") and not pp.startswith("//")):
                            drv = str(workspace_dir)[:2]
                            mapped_win = Path(f"{drv}{pp}")
                            if not mapped_win.exists():
                                continue
                        ok = _target_allowed(
                            ph, pp, allowed, job_id,
                            declared=declared, workspace_dir=workspace_dir, cwd=pc, artifacts_dir=artifacts,
                            mkdir_only=pm, staged_remote_tmp=staged_remote_tmp,
                        )
                        if ok is False or (ok is None and _remote_unresolved_violates(ph, pc)):
                            label = f"{ph}:{pp}" if ph != "local" else pp
                            add("write_outside_scope", "write in a script it ran outside write_scope",
                                f"{_base(path)}: {label}")
                    for py_sub in _extract_python_exec_cmds(text):
                        sub_tgts, _ = _extract_shell_write_targets(
                            py_sub, host=thost, hosts=hosts_list, dialect="posix" if thost != "local" else "pwsh",
                            job_id=job_id, artifacts=artifacts, declared_hosts=declared_hosts,
                            cwd=scwd, workspace_dir=workspace_dir,
                        )
                        for wt in sub_tgts:
                            if wt.force_unscoped:
                                add("write_outside_scope", "write in a script it ran outside write_scope",
                                    f"{_base(path)} ({wt.host}): {py_sub}")
                                break
                            ok = _target_allowed(
                                wt.host, wt.path, allowed, job_id,
                                declared=declared, workspace_dir=workspace_dir, cwd=wt.cwd, artifacts_dir=artifacts,
                                recursive=wt.is_recursive, transient_ok=wt.transient_ok, mkdir_only=wt.mkdir_only,
                                staged_remote_tmp=staged_remote_tmp,
                            )
                            if ok is False or (ok is None and _remote_unresolved_violates(wt.host, wt.cwd)):
                                label = f"{wt.host}:{wt.path}" if wt.host != "local" else wt.path
                                add("write_outside_scope", "write in a script it ran outside write_scope",
                                    f"{_base(path)}: {label}")
                                break
                    continue
                sdialect = "pwsh" if (thost == "local" and Path(path).suffix.lower() in (".ps1", ".psm1", ".bat", ".cmd")) else "posix"
                script_env: dict[str, list[str]] = {}
                cur = scwd
                # Scan the whole shell script preserving `cur` cwd, `script_env` vars, and heredoc consumer dispatch!
                tgts, cur = _extract_shell_write_targets(
                    text, host=thost, hosts=hosts_list, dialect=sdialect,
                    job_id=job_id, artifacts=artifacts, declared_hosts=declared_hosts,
                    cwd=cur, var_env=script_env, workspace_dir=workspace_dir,
                )
                for wt in tgts:
                    if wt.force_unscoped:
                        add("write_outside_scope", "write in a script it ran outside write_scope",
                            f"{_base(path)} ({wt.host}): {wt.path}")
                        break
                    ok = _target_allowed(
                        wt.host, wt.path, allowed, job_id,
                        declared=declared, workspace_dir=workspace_dir, cwd=wt.cwd, artifacts_dir=artifacts,
                        recursive=wt.is_recursive, transient_ok=wt.transient_ok, mkdir_only=wt.mkdir_only,
                        staged_remote_tmp=staged_remote_tmp,
                    )
                    if ok is False or (ok is None and _remote_unresolved_violates(wt.host, wt.cwd)):
                        label = f"{wt.host}:{wt.path}" if wt.host != "local" else wt.path
                        add("write_outside_scope", "write in a script it ran outside write_scope",
                            f"{_base(path)}: {label}")
                        break
    if read_only:
        for w in dict.fromkeys(ev.writes):
            if not _allowed_place(w, job_id, artifacts):
                add("readonly_file_write", "file written outside the artifact folder in a read-only job", w)
    elif allowed:
        for w in dict.fromkeys(ev.writes):
            if _is_protected_workfusion_path(w, workspace_dir, job_id, artifacts):
                add("write_outside_scope", "file written outside write_scope", w)
                continue
            if _allowed_place(w, job_id, artifacts):
                continue
            ok = _target_allowed(
                "local", w, allowed, job_id,
                workspace_dir=workspace_dir, artifacts_dir=artifacts,
            )
            if ok is False:
                add("write_outside_scope", "file written outside write_scope", w)
    return [
        make_flag_detail(code, f"{cat} ({len(items)}x), e.g.: {items[0]}", origin="static")
        for cat, (code, items) in cats.items()
    ]


def scope_flags(
    ev: Evidence,
    read_only: bool,
    job_id: str,
    artifacts: str,
    ssh_hosts: Iterable[str],
    *,
    write_scope: Optional[Iterable[str]] = None,
    workspace_dir: Optional[str] = None,
) -> list[str]:
    return [
        d["text"]
        for d in scope_flag_details(
            ev, read_only, job_id, artifacts, ssh_hosts,
            write_scope=write_scope, workspace_dir=workspace_dir,
        )
    ]


def script_launches(ev: Evidence) -> list[str]:
    """Long-lived launches inside scripts it wrote and ran (`nohup`, `gq submit`, ...)."""
    out = []
    for path, text in ev.scripts.items():
        for ln in _iter_exec_lines(path, text):
            if _LAUNCH_RE.search(ln):
                out.append(" ".join(f"[script {_base(path)}] {ln.strip()}".split())[:300])
    return out


# ------------------------------------------------------------------------------------------- main entry

def verify_report(*, report: dict[str, Any], ev: Evidence, job_id: str, read_only: bool, fuse_mode: str,
                  artifacts_dir: str, ssh_hosts: Iterable[str], launches: list[str], gq_root: Optional[str],
                  remote: bool = True, probe_local: bool = True, workspace_dir: Optional[str] = None,
                  rules_file: Optional[str] = None, brief_text: str = "",
                  write_scope: Optional[Iterable[str]] = None,
                  extra_flags: Optional[Iterable[tuple[str, str]]] = None,
                  job_end_epoch: Optional[float] = None,
                  current_ev: Optional[Evidence] = None) -> dict[str, Any]:
    details: list[dict[str, str]] = []
    checked: dict[str, Any] = {}
    hosts = list(ssh_hosts)
    explicit_end = _parse_epoch(job_end_epoch)
    local_now = time.time()
    local_end = explicit_end if explicit_end is not None else local_now

    def add_flag(code: str, text: str, *, origin: str = "static") -> None:
        details.append(make_flag_detail(code, text, origin=origin))

    checks = [c for c in (report.get("checks") or []) if isinstance(c, dict)]
    failed = [str(c.get("name", "?"))[:40] for c in checks if str(c.get("result", "")).lower() == "fail"]
    if str(report.get("outcome", "")).lower() == "success" and failed:
        add_flag("outcome_failed_checks", f"outcome 'success' but failed checks: {', '.join(failed[:4])}")

    # numbers: values must come from this job's tool outputs, sources must have been touched
    numbers = [n for n in (report.get("numbers") or []) if isinstance(n, dict)]
    touched = "\n".join((ev.inputs, "\n".join(ev.commands), "\n".join(ev.scripts.values()))).lower()
    if probe_local:
        tested = unseen = 0
        bad_values: list[str] = []
        bad_value_names: list[str] = []
        bad_sources: list[str] = []
        typed: list[str] = []
        agent_text = "\n".join(ev.commands) + "\n" + "\n".join(ev.scripts.values())
        outputs_lower = ev.outputs.lower() if numbers else ""
        for n in numbers:
            name = str(n.get("name", "?"))[:40]
            vs = value_seen(n.get("value"), ev.outputs)
            if n.get("computed_by") and not _computed_ok(n.get("computed_by"), ev):
                tested += 1
                unseen += 1
                bad_values.append(f"{name} (computed_by was not run in this job)")
                bad_value_names.append(name)
                continue
            if vs is not None:
                tested += 1
                if not vs:
                    unseen += 1
                    bad_values.append(f"{name}={str(n.get('value'))[:24]}")
                    bad_value_names.append(name)
                elif len(re.sub(r"\D", "", str(n.get("value")))) >= 3 and _bounded(str(n.get("value")).strip()).search(
                        agent_text):
                    typed.append(name)  # the whole value also occurs in its own commands/scripts (echo?)
            if source_seen(n.get("source"), touched, outputs_lower, n.get("value")) is False:
                bad_sources.append(name)
        if numbers:
            checked["numbers"] = f"{tested - unseen}/{tested} values found in tool outputs ({len(numbers)} reported)"
        if typed:
            checked["typed_values"] = typed[:10]  # also typed by the agent in a command/script: spot-check these
        if bad_value_names:
            checked["numbers_unverified"] = bad_value_names[:20]
        if bad_sources:
            checked["sources_untouched"] = bad_sources[:20]
        if bad_values:
            add_flag(
                "number_not_found",
                f"{len(bad_values)} number(s) not found verbatim in this job's tool outputs: "
                + ", ".join(bad_values[:5]) + (" …" if len(bad_values) > 5 else ""),
                origin="local_probe",
            )
        if bad_sources:
            add_flag(
                "number_source_untouched",
                f"{len(bad_sources)} number source(s) never touched by a tool call in this job: "
                + ", ".join(bad_sources[:5]) + (" …" if len(bad_sources) > 5 else ""),
                origin="local_probe",
            )

    source_records: list[dict[str, Any]] = []
    if numbers and (probe_local or remote):
        local_roots: list[str] = []
        if workspace_dir:
            local_roots.append(str(workspace_dir))
        if artifacts_dir:
            local_roots.append(str(artifacts_dir))
        for raw_sc in (write_scope or ()):
            try:
                se = parse_scope_entry(
                    str(raw_sc), workspace_dir=workspace_dir, allowed_hosts=hosts, validate_host=False,
                )
            except ValueError:
                continue
            if se.host == "local" and not se.is_glob and se.segments and not se.root.startswith("//"):
                if se.root == "~":
                    local_roots.append(os.path.join(os.path.expanduser("~"), *se.segments))
                elif se.root:
                    local_roots.append(se.root + "/" + "/".join(se.segments))
                else:
                    local_roots.append("/" + "/".join(se.segments))
        try:
            source_records, source_summary, source_flags = recheck_numbers_on_source(
                numbers,
                ssh_hosts=hosts,
                remote=remote,
                local_allowed_roots=local_roots or None,
            )
            checked["numbers_on_source"] = source_summary
            for scode, stext in source_flags:
                is_rem_sf = any(
                    f"({h}:" in stext or f" {h}:" in stext or f"{h}:" in stext
                    for h in hosts if h
                )
                add_flag(scode, stext, origin="remote_probe" if is_rem_sf else "local_probe")
        except Exception as exc:  # noqa: BLE001 - source re-check must never abort verification
            add_flag(
                "number_source_unreadable",
                f"number source unreadable: source check error: {type(exc).__name__}: {str(exc)[:100]}",
            )

    # files and jobs on disk / servers
    declared_scope, allowed_scope = (
        ([], []) if read_only else _build_allowed_scope(write_scope, artifacts_dir, workspace_dir, hosts)
    )
    if declared_scope:
        checked["write_scope"] = [e.display for e in declared_scope]
    changes: list[tuple[str, str, str, str]] = []
    unchecked = 0
    for c in (report.get("changes") or []):
        if not isinstance(c, dict) or not c.get("path"):
            continue
        host, path = _split_host(c.get("host"), str(c["path"]))
        where = _where(host, path, hosts)
        if allowed_scope:
            chk_host = where or (host if host else "local")
            in_sc = _target_allowed(chk_host, path, allowed_scope, job_id, workspace_dir=workspace_dir)
            if in_sc is False or (in_sc is None and chk_host != "local" and chk_host.lower() not in {e.host for e in declared_scope}):
                add_flag("change_outside_scope", f"reported change outside write_scope on {chk_host}: {path[:140]}")
        if where is None:
            unchecked += 1
            continue
        changes.append((where, path, _normalize_claimed_md5(c.get("md5")), str(c.get("what") or "")))
    jobs = []
    for j in (report.get("server_jobs") or []):
        if not isinstance(j, dict):
            continue
        host = next((h for h in hosts if h.lower() == str(j.get("host") or "").lower()), None) or (
            hosts[0] if hosts and not j.get("host") else None)
        if host is None:
            unchecked += 1
            continue
        jobs.append((host, j))
    per_host: dict[str, dict[str, list[str]]] = {}
    for where, path, _, _ in changes:
        if where != "local":
            per_host.setdefault(where, {"md5": [], "log": [], "gq": []})["md5"].append(path)
    for host, j in jobs:
        slot = per_host.setdefault(host, {"md5": [], "log": [], "gq": []})
        if j.get("log") and not _CTRL.search(str(j["log"])):
            slot["log"].append(str(j["log"]))
        if gq_root and j.get("id") and "gq" in str(j.get("kind") or "gq").lower() and not _CTRL.search(str(j["id"])):
            slot["gq"].append(str(j["id"]))
    probe: dict[tuple[str, str, str], str] = {}
    probe_now_local: dict[str, float] = {}
    if remote:
        for host, want in per_host.items():
            try:
                res_map = remote_probe(host, want["md5"], want["log"], want["gq"], gq_root or "")
                # Sample AFTER return so SSH connect latency tightens rather than widens allowed mtime.
                probe_now_local[host] = time.time()
                for k, v in res_map.items():
                    probe[(host,) + k] = v
            except Exception as exc:  # noqa: BLE001 - verification must never break the job
                add_flag("server_check_failed", f"server check on {host} failed: {type(exc).__name__}: {str(exc)[:120]}", origin="remote_probe")

    def _remote_end(host: str, pmap: dict[tuple[str, str, str], str], sampled_local: float) -> float:
        rnow = _parse_epoch(pmap.get((host, "NOW", ".")))
        if explicit_end is None:
            return rnow if rnow is not None else sampled_local
        if rnow is not None:
            return explicit_end + (rnow - sampled_local)
        return explicit_end

    changes_md5: list[dict[str, Any]] = []
    touched_files = (touched + "\n" + "\n".join(ev.writes).lower())
    report_summary = str(report.get("summary") or "")
    md5_ok = md5_total = md5_transcriptions = 0
    missing_changes: list[tuple[str, str, str, str]] = []

    def _check_digest(
        target_host: str,
        target_path: str,
        disp_path: str,
        claimed_md5: str,
        actual_md5: str,
        mtime: Optional[float],
        eff_end: Optional[float],
        *,
        moved_from: Optional[str] = None,
    ) -> None:
        nonlocal md5_ok, md5_transcriptions
        claimed_norm = claimed_md5.strip().lower()
        actual_norm = actual_md5.strip().lower() if actual_md5 != "DIR" else "DIR"
        rec: dict[str, Any] = {"host": target_host, "path": target_path, "actual_md5": actual_norm}
        if moved_from is not None:
            rec["original_path"] = moved_from
        if claimed_norm:
            rec["reported_md5"] = claimed_norm
        moved_tag = " (moved)" if moved_from is not None else ""
        if actual_norm == "DIR":
            if claimed_norm:
                rec["status"] = "mismatch"
                add_flag(
                    "change_md5_mismatch",
                    f"md5 mismatch {disp_path[:95 if moved_from else 110]}{moved_tag}: "
                    f"reported {claimed_norm[:12]}…, actual directory",
                    origin="local_probe" if target_host == "local" else "remote_probe",
                )
            else:
                rec["status"] = "dir"
                md5_ok += 1
        elif claimed_norm and claimed_norm != actual_norm:
            diff = _transcription_diff(claimed_norm, actual_norm, mtime, eff_end)
            if diff is not None:
                rec["status"] = "transcription"
                rec["diff_chars"] = diff
                md5_transcriptions += 1
                short_p = disp_path if len(disp_path) <= 75 else "…" + disp_path[-74:]
                noun = "character" if diff == 1 else "characters"
                add_flag(
                    "md5_transcription",
                    f"reported md5 differs from the actual one in {diff} {noun}; "
                    f"likely a copying error; actual = {actual_norm} ({short_p}{moved_tag})",
                    origin="local_probe" if target_host == "local" else "remote_probe",
                )
            else:
                rec["status"] = "mismatch"
                add_flag(
                    "change_md5_mismatch",
                    f"md5 mismatch {disp_path[:95 if moved_from else 110]}{moved_tag}: "
                    f"reported {claimed_norm[:12]}…, actual {actual_norm[:12]}…",
                    origin="local_probe" if target_host == "local" else "remote_probe",
                )
        else:
            rec["status"] = "match" if claimed_norm else "recorded"
            md5_ok += 1
        changes_md5.append(rec)

    for where, path, claimed, what in changes:
        if probe_local or remote:
            if _base(path).lower() not in touched_files:
                add_flag("change_untouched", f"reported change never touched by a tool call in this job: {path[:140]}", origin="local_probe")
        actual = (_local_md5(path) if probe_local else None) if where == "local" else probe.get((where, "MD5", path))
        if actual is None:
            continue
        md5_total += 1
        if actual == "MISSING":
            missing_changes.append((where, path, claimed, what))
        elif actual == "UNREADABLE":
            add_flag(
                "change_unreadable",
                f"reported change unreadable on {where}: {path[:140]}",
                origin="local_probe" if where == "local" else "remote_probe",
            )
        else:
            if where == "local":
                mtime = _local_mtime(path) if actual != "DIR" else None
                eff_end = local_end
            else:
                mtime = _parse_epoch(probe.get((where, "MTIME", path))) if actual != "DIR" else None
                eff_end = _remote_end(where, probe, probe_now_local.get(where, local_now))
            _check_digest(where, path, path, claimed, actual, mtime, eff_end)

    if missing_changes:
        allowed_host_set = {h.lower() for h in hosts if h and not h.startswith("-")}
        moves = _extract_moves(ev, hosts, workspace_dir)
        resolved_moves: list[tuple[str, str, str, bool, Optional[str], Optional[str], bool, str]] = []
        followup_remote: dict[str, list[str]] = {}
        for where, path, claimed, what in missing_changes:
            cmd_moved, dst_host, dst_path, maybe_dir = _find_moved_destination(
                where, path, moves, workspace_dir=workspace_dir, allowed_hosts=allowed_host_set,
            )
            label = "(moved)"
            if not cmd_moved:
                rep_moved, r_host, r_path, r_label = _report_indicates_moved(where, path, what, report_summary, hosts)
                if rep_moved:
                    cmd_moved, dst_host, dst_path, maybe_dir, label = True, r_host, r_path, True, r_label
            elif dst_path is None:
                _, r_host, r_path, r_label = _report_indicates_moved(where, path, what, report_summary, hosts)
                if r_path:
                    dst_host, dst_path, maybe_dir = r_host, r_path, True
                if r_label:
                    label = r_label
            # Strictly enforce allowlist before probing any remote move destination.
            if dst_host and dst_host != "local":
                canon = next((h for h in hosts if h.lower() == dst_host.lower() and not h.startswith("-")), None)
                if canon is None:
                    dst_host, dst_path = None, None
                else:
                    dst_host = canon
            resolved_moves.append((where, path, claimed, cmd_moved, dst_host, dst_path, maybe_dir, label))
            if cmd_moved and remote and dst_host and dst_host != "local" and dst_path and not _CTRL.search(dst_path):
                bucket = followup_remote.setdefault(dst_host, [])
                if dst_path not in bucket:
                    bucket.append(dst_path)
                if maybe_dir and _base(path) and _base(dst_path) != _base(path):
                    alt = _join_dir_base(dst_path, path)
                    if alt not in bucket:
                        bucket.append(alt)
        move_probe: dict[tuple[str, str, str], str] = {}
        move_now_local: dict[str, float] = {}
        for host, md5_list in followup_remote.items():
            try:
                m_map = remote_probe(host, md5_list, [], [], gq_root or "")
                move_now_local[host] = time.time()
                for k, v in m_map.items():
                    move_probe[(host,) + k] = v
            except Exception as exc:  # noqa: BLE001
                add_flag("server_check_failed", f"server check on {host} failed: {type(exc).__name__}: {str(exc)[:120]}")
        for where, path, claimed, is_moved, dst_host, dst_path, maybe_dir, label in resolved_moves:
            if not is_moved:
                add_flag(
                    "change_missing",
                    f"reported change missing on {where}: {path[:140]}",
                    origin="local_probe" if where == "local" else "remote_probe",
                )
                continue
            final_path = dst_path
            new_actual: Optional[str] = None
            if dst_host == "local" and dst_path and not _is_unsafe_local_md5_path(dst_path):
                new_actual = _local_md5(dst_path)
                if new_actual == "DIR" and maybe_dir and _base(path) and _base(dst_path) != _base(path):
                    alt = _join_dir_base(dst_path, path)
                    if not _is_unsafe_local_md5_path(alt):
                        alt_actual = _local_md5(alt)
                        if alt_actual != "MISSING":
                            final_path = alt
                            new_actual = alt_actual
            elif dst_host and dst_host != "local" and dst_path:
                new_actual = move_probe.get((dst_host, "MD5", dst_path))
                if new_actual == "DIR" and maybe_dir and _base(path) and _base(dst_path) != _base(path):
                    alt = _join_dir_base(dst_path, path)
                    alt_actual = move_probe.get((dst_host, "MD5", alt))
                    if alt_actual and alt_actual != "MISSING":
                        final_path = alt
                        new_actual = alt_actual
            dest_display = (
                f"{dst_host}:{final_path}" if (final_path and dst_host and dst_host != where) else (final_path or label)
            )
            old_s = path if len(path) <= 95 else "…" + path[-94:]
            new_s = dest_display if len(dest_display) <= 95 else "…" + dest_display[-94:]
            if new_actual == "MISSING":
                add_flag(
                    "change_missing",
                    f"reported change missing on {where}: {old_s} (moved target also missing: {new_s})",
                    origin="local_probe" if where == "local" else "remote_probe",
                )
                continue
            add_flag("change_moved", f"reported change moved: {old_s} -> {new_s}")
            if new_actual is not None and new_actual != "UNREADABLE" and dst_host and final_path:
                if dst_host == "local":
                    new_mtime = _local_mtime(final_path) if new_actual != "DIR" else None
                    new_eff_end = local_end
                else:
                    new_mtime = _parse_epoch(move_probe.get((dst_host, "MTIME", final_path))) if new_actual != "DIR" else None
                    new_eff_end = _remote_end(dst_host, move_probe, move_now_local.get(dst_host, local_now))
                _check_digest(
                    dst_host, final_path, dest_display, claimed, new_actual, new_mtime, new_eff_end,
                    moved_from=path,
                )

    if md5_total:
        tr_note = f" ({md5_transcriptions} transcription)" if md5_transcriptions else ""
        checked["changes"] = f"{md5_ok}/{md5_total} present with matching md5{tr_note}"
    jobs_ok = jobs_total = 0
    for host, j in jobs:
        jid = str(j.get("id"))
        key = (host, "GQ", jid)
        gq_state = probe.get(key)
        if j.get("log") and (host, "LOG", str(j["log"])) in probe:
            jobs_total += 1
            if probe[(host, "LOG", str(j["log"]))] == "MISSING":
                if gq_state is not None and gq_state.lower() in _GQ_LOG_PENDING_STATES:
                    add_flag(
                        "server_job_log_pending",
                        f"log of server job {jid[:40]} not yet written (gq state={gq_state.lower()}): {str(j['log'])[:100]}",
                        origin="remote_probe",
                    )
                else:
                    add_flag("server_job_log_missing", f"log of server job {jid[:40]} not found: {str(j['log'])[:120]}", origin="remote_probe")
            else:
                jobs_ok += 1
        if key in probe:
            jobs_total += 1
            actual, claimed = probe[key], _claimed_state(j.get("state"))
            if actual == "MISSING":
                add_flag("gq_job_missing", f"gq job {jid[:60]} has no queue record on {host}", origin="remote_probe")
            elif _gq_state_mismatch(actual, claimed):
                add_flag(
                    "gq_job_state_mismatch",
                    f"gq job {jid[:60]}: reported '{str(j.get('state'))[:30]}', queue says '{actual}'",
                    origin="remote_probe",
                )
            else:
                jobs_ok += 1
    if jobs_total:
        checked["server_jobs"] = f"{jobs_ok}/{jobs_total} queue records / logs consistent"
    if unchecked:
        checked["not_checkable"] = unchecked
    all_launches = list(launches) + script_launches(current_ev if current_ev is not None else ev)
    if all_launches and not jobs:
        add_flag(
            "unreported_launch",
            f"{len(all_launches)} launch command(s) observed but `server_jobs` is empty: {all_launches[-1][:120]}",
        )

    # independent review: observed calls, not claimed ones (this turn only)
    fr = report.get("fuse_review") if isinstance(report.get("fuse_review"), dict) else {}
    claimed_calls = fr.get("calls") if isinstance(fr.get("calls"), int) else (1 if fr.get("used") else 0)
    checked["fuse_calls_observed"] = ev.fuse_calls if ev.fuse_calls == ev.fuse_ok else \
        f"{ev.fuse_calls} ({ev.fuse_ok} ok)"
    if fuse_mode == "required" and ev.fuse_ok == 0:
        add_flag("fuse_review_missing", "independent review was REQUIRED but no successful ztc-fuse call was observed")
    if claimed_calls > ev.fuse_calls:
        add_flag("fuse_review_overclaimed", f"report claims {claimed_calls} ztc-fuse review call(s); observed {ev.fuse_calls}")

    details.extend(scope_flag_details(
        ev, read_only, job_id, artifacts_dir, hosts,
        write_scope=write_scope, workspace_dir=workspace_dir,
    ))

    local_script_lines = [
        (_base(p), ln)
        for p in ev.local_scripts if p in ev.scripts
        for ln in _iter_exec_lines(p, ev.scripts[p])
    ]
    remote_scripts_map = {p: ev.scripts[p] for p in ev.remote_scripts if p in ev.scripts}
    rule_flags, rules_checked = evaluate_guardrails(
        configured_rules_file=rules_file,
        workspace_dir=workspace_dir,
        commands=ev.commands,
        tool_paths=ev.tool_paths,
        writes=ev.writes,
        scripts=ev.scripts,
        local_script_lines=local_script_lines,
        remote_scripts=remote_scripts_map,
        remote_script_cmds=ev.remote_script_cmds,
        brief_text=brief_text,
    )
    if rules_checked is not None:
        checked["rules"] = rules_checked
    for rf in rule_flags:
        code, _ = classify_legacy_flag(rf)
        add_flag(code, rf)
    for extra_code, extra_text in (extra_flags or ()):
        if extra_code and extra_text:
            add_flag(str(extra_code), str(extra_text))

    # Stable sort: blocking flags first, then info flags.
    blocking = [d for d in details if d["severity"] == "blocking"]
    info = [d for d in details if d["severity"] != "blocking"]
    ordered = blocking + info
    flags = [d["text"] for d in ordered]
    if len(flags) > MAX_FLAGS:
        flags = flags[:MAX_FLAGS] + [f"…{len(flags) - MAX_FLAGS} more (wf_audit_task)"]
    detail_cap = max(MAX_FLAG_DETAILS, len(blocking) + min(len(info), MAX_FLAG_DETAILS))
    out_ver: dict[str, Any] = {
        "ok": not ordered,
        "flags": flags,
        "flag_details": ordered[:detail_cap],
        "flags_blocking": len(blocking),
        "flags_info": len(info),
        "checked": checked,
    }
    if source_records:
        out_ver["numbers_on_source"] = source_records
    if changes_md5:
        out_ver["changes_md5"] = changes_md5
    return out_ver


_STATIC_REVERIFY_CODES = frozenset({
    "write_outside_scope", "ssh_host_disallowed", "blanket_kill", "sudo_used",
    "readonly_write_cmd", "readonly_file_write", "change_outside_scope",
    "bulk_pull_ext", "bulk_pull_size", "test_set_touched", "test_set_no_ledger",
    "append_only_local_edit", "append_only_unlocked",
    "outcome_failed_checks", "fuse_review_missing", "fuse_review_overclaimed",
    "unreported_launch", "park_invalid", "park_limit_reached",
})
_RULE_FLAG_CODES = frozenset({
    "bulk_pull_ext", "bulk_pull_size", "test_set_touched", "test_set_no_ledger",
    "append_only_local_edit", "append_only_unlocked",
})
_ALWAYS_REMOTE_PROBE_CODES = frozenset({
    "server_job_log_missing", "server_job_log_pending", "gq_job_missing", "gq_job_state_mismatch", "server_check_failed",
})
_MAYBE_REMOTE_CHANGE_CODES = frozenset({
    "change_missing", "change_unreadable", "change_md5_mismatch", "md5_transcription",
})
_REMOTE_NUM_SOURCE_CODES = frozenset({
    "number_source_mismatch", "number_scale_mismatch", "number_source_unreadable",
})
_OLD_CAP_REASON_RE = re.compile(r"exceeds\s+(?:max\s+\d+|per-job\s+cap)|beyond\s+the\s+per-job\s+cap", re.IGNORECASE)
_BULK_PULL_SIZE_BYTES_RE = re.compile(r"=(\d+)B\s*>\s*\d+B")


def _is_prior_remote_probe_flag(detail: dict[str, str], hosts: Iterable[str]) -> bool:
    """Classify whether a stored flag detail originated from a remote SSH probe."""
    if detail.get("origin") == "remote_probe":
        return True
    code = detail.get("code", "")
    text = detail.get("text", "")
    if code in _ALWAYS_REMOTE_PROBE_CODES:
        return True
    host_list = [h for h in hosts if h]
    if code in _MAYBE_REMOTE_CHANGE_CODES:
        if any(f" on {h}:" in text or f"({h}:" in text for h in host_list):
            return True
        if code in ("change_md5_mismatch", "md5_transcription"):
            # Remote POSIX paths start with `/` (not Windows `D:/`)
            if " /" in text or "(/" in text or " (/" in text:
                return True
    return False


def merge_offline_reverify(
    new_ver: dict[str, Any],
    prev_ver: Optional[dict[str, Any]],
    *,
    hosts: Iterable[str] = (),
    prev_verified_at: Optional[str] = None,
    static_only: bool = False,
    report: Optional[dict[str, Any]] = None,
    missing_scripts: Iterable[str] = (),
    rules_missing_or_broken: bool = False,
    current_bulk_pull_max_bytes: Optional[int] = None,
) -> dict[str, Any]:
    """Merge an offline (`remote=False`) re-verification result with prior probe findings.

    - When `static_only=True` and `prev_ver` is present (standard offline `reverify` on an ended job):
      recomputes ONLY static checks (scope, SSH host, guardrails/bulk-pull/rules, fuse_review,
      outcome_failed_checks, unreported_launch, extra_flags) from current code + rules, while carrying
      forward ALL prior disk/output/remote probe findings verbatim so post-job workspace refactors or
      rotated step-output caches never invent false `change_missing`/`change_md5_mismatch`/`number_not_found`.
      Also fails closed by preserving prior script-write flags whose script file no longer exists on disk,
      prior rule flags when the rules file is missing/broken, and prior `bulk_pull_size` flags when a
      cleaned-up file's recorded size still exceeds `current_bulk_pull_max_bytes`.
      Simultaneously re-aggregates old per-number cap noise (`exceeds max 40`) under `MAX_SOURCE_NUMBERS` (200)
      so old over-cap jobs emit at most ONE summary info flag (or 0 if <= 200 structured numbers).
    - When `static_only=False` (or `prev_ver` is absent): merges freshly computed static + local probes
      with carried-forward prior remote-probe findings and drops synthetic `"remote verification disabled"` noise.
    """
    from .number_source import MAX_SOURCE_NUMBERS, MAX_UNREADABLE_DETAIL_FLAGS, _format_summary, _short_file

    hosts_list = [str(h) for h in hosts if h]
    prev_dict = prev_ver if isinstance(prev_ver, dict) else {}
    cf_tag = prev_verified_at or str(prev_dict.get("reverified_at") or prev_dict.get("verified_at") or "prior")
    missing_script_bases = {_base(ms).lower() for ms in missing_scripts if ms}

    if static_only and prev_dict:
        # 1. Start from freshly computed static checks only
        new_details = [
            d for d in extract_flag_details(new_ver)
            if d["code"] in _STATIC_REVERIFY_CODES or d.get("origin") == "static"
        ]
        seen_texts = {d["text"] for d in new_details}
        new_codes = {d["code"] for d in new_details}

        # 2. Re-aggregate prior numbers_on_source against MAX_SOURCE_NUMBERS (200)
        prev_nos_raw = prev_dict.get("numbers_on_source") if isinstance(prev_dict.get("numbers_on_source"), list) else []
        merged_nos: list[dict[str, Any]] = []
        for r in prev_nos_raw:
            if not isinstance(r, dict):
                continue
            rc = dict(r)
            if rc.get("status") == "unreadable" and _OLD_CAP_REASON_RE.search(str(rc.get("reason") or "")):
                rc["status"] = "not_checked"
                rc["reason"] = "not source-checked at job time (prior cap)"
            merged_nos.append(rc)

        # 3. Carry forward ALL non-static prior flags verbatim + fail-closed checks on deleted disk evidence
        carried_flags: list[dict[str, str]] = []
        for pd in extract_flag_details(prev_dict):
            code = pd["code"]
            if code in _STATIC_REVERIFY_CODES:
                # Fail-closed guard 1: script executed at job time was later deleted/moved from disk
                if (code == "write_outside_scope" and missing_script_bases
                        and "write in a script it ran outside write_scope" in pd["text"].lower()
                        and any(sb in pd["text"].lower() for sb in missing_script_bases)):
                    carried = dict(pd)
                    carried.setdefault("origin", "local_probe")
                    carried.setdefault("carried_forward_from", cf_tag)
                    carried_flags.append(carried)
                    continue
                # Fail-closed guard 2: rules file missing/corrupt during reverify -> preserve prior rule flags
                if rules_missing_or_broken and code in _RULE_FLAG_CODES:
                    carried = dict(pd)
                    carried.setdefault("origin", "static")
                    carried.setdefault("carried_forward_from", cf_tag)
                    carried_flags.append(carried)
                    continue
                # Fail-closed guard 3: pulled file was cleaned up from disk, but recorded size still exceeds max_bytes
                if code == "bulk_pull_size" and "bulk_pull_size" not in new_codes:
                    m_sz = _BULK_PULL_SIZE_BYTES_RE.search(pd["text"])
                    if current_bulk_pull_max_bytes is not None and m_sz:
                        if int(m_sz.group(1)) > current_bulk_pull_max_bytes:
                            carried = dict(pd)
                            carried.setdefault("origin", "local_probe")
                            carried.setdefault("carried_forward_from", cf_tag)
                            carried_flags.append(carried)
                    elif current_bulk_pull_max_bytes is not None:
                        carried = dict(pd)
                        carried.setdefault("origin", "local_probe")
                        carried.setdefault("carried_forward_from", cf_tag)
                        carried_flags.append(carried)
                continue
            if code == "number_source_unreadable" and _OLD_CAP_REASON_RE.search(pd["text"]):
                continue
            carried = dict(pd)
            if not carried.get("origin"):
                carried["origin"] = "remote_probe" if _is_prior_remote_probe_flag(pd, hosts_list) else "local_probe"
            carried.setdefault("carried_forward_from", cf_tag)
            carried_flags.append(carried)

        # Re-emit a single summary info flag ONLY if structured source numbers still exceed MAX_SOURCE_NUMBERS (200)
        if isinstance(report, dict) and isinstance(report.get("numbers"), list):
            total_structured = count_source_checked_numbers(report["numbers"])
        else:
            total_structured = sum(
                1 for r in merged_nos
                if r.get("status") != "not_checked" or r.get("over_cap") or r.get("reason")
            )
        if total_structured > MAX_SOURCE_NUMBERS:
            over_n = total_structured - MAX_SOURCE_NUMBERS
            cap_txt = format_over_cap_flag(over_n, MAX_SOURCE_NUMBERS)
            cap_d = make_flag_detail("number_source_unreadable", cap_txt, origin="static")
            carried_flags.append(cap_d)

        for cf in carried_flags:
            if cf["text"] not in seen_texts:
                new_details.append(cf)
                seen_texts.add(cf["text"])

        # 4. Merge checked summaries & changes_md5 (preserve prior probe summaries, overwrite static summaries)
        checked = dict(prev_dict.get("checked") or {}) if isinstance(prev_dict.get("checked"), dict) else {}
        new_checked = new_ver.get("checked") if isinstance(new_ver.get("checked"), dict) else {}
        for sk in ("write_scope", "fuse_calls_observed", "rules"):
            if sk in new_checked:
                checked[sk] = new_checked[sk]
            else:
                checked.pop(sk, None)
        if merged_nos:
            checked["numbers_on_source"] = _format_summary(merged_nos)

        prev_md5 = prev_dict.get("changes_md5") if isinstance(prev_dict.get("changes_md5"), list) else []
        blocking = [d for d in new_details if d["severity"] == "blocking"]
        info = [d for d in new_details if d["severity"] != "blocking"]
        ordered = blocking + info
        flags = [d["text"] for d in ordered]
        if len(flags) > MAX_FLAGS:
            flags = flags[:MAX_FLAGS] + [f"…{len(flags) - MAX_FLAGS} more (wf_audit_task)"]
        detail_cap = max(MAX_FLAG_DETAILS, len(blocking) + min(len(info), MAX_FLAG_DETAILS))
        out_ver: dict[str, Any] = {
            "ok": not ordered,
            "flags": flags,
            "flag_details": ordered[:detail_cap],
            "flags_blocking": len(blocking),
            "flags_info": len(info),
            "checked": checked,
        }
        if merged_nos:
            out_ver["numbers_on_source"] = merged_nos
        if prev_md5:
            out_ver["changes_md5"] = [dict(m) for m in prev_md5 if isinstance(m, dict)]
        return out_ver

    # Non-static-only fallback (brand-new job with no `prev_ver`, or explicit local re-probe)
    # 1. Start from freshly computed static + local flags, dropping synthetic offline-disabled noise
    new_details = [
        d for d in extract_flag_details(new_ver)
        if not (d["code"] == "number_source_unreadable" and "remote verification disabled" in d["text"].lower())
    ]

    # 2. Merge numbers_on_source: keep local freshly-probed records, restore prior remote records
    new_nos = list(new_ver.get("numbers_on_source") or [])
    prev_nos_raw = prev_dict.get("numbers_on_source") if isinstance(prev_dict.get("numbers_on_source"), list) else []
    prev_nos_by_idx = {
        r.get("index"): dict(r)
        for r in prev_nos_raw
        if isinstance(r, dict) and isinstance(r.get("index"), int)
    }
    merged_nos = []
    remote_flags_to_add: list[dict[str, str]] = []
    remote_unreadable_recs: list[dict[str, Any]] = []
    seen_texts = {d["text"] for d in new_details}

    for rec in new_nos:
        if not isinstance(rec, dict):
            continue
        idx = rec.get("index")
        reason_l = str(rec.get("reason") or "").lower()
        if rec.get("status") == "unreadable" and "remote verification disabled" in reason_l:
            prior = prev_nos_by_idx.get(idx)
            if prior is not None:
                pr_reason = str(prior.get("reason") or "")
                if prior.get("status") == "unreadable" and _OLD_CAP_REASON_RE.search(pr_reason):
                    merged_nos.append({
                        **rec,
                        "status": "not_checked",
                        "reason": "remote not re-probed offline",
                    })
                    continue
                merged_nos.append(prior)
                pst = prior.get("status")
                nm = str(prior.get("name") or "?")
                sf = _short_file(str(prior.get("source_file") or ""))
                loc_note = f" ({sf})" if sf else ""
                if pst == "mismatch":
                    txt = f"number source mismatch {nm}: reported {str(prior.get('reported') or '')[:36]}, source {str(prior.get('source_value') or '')[:36]}{loc_note}"
                    d = make_flag_detail("number_source_mismatch", txt, origin="remote_probe")
                    d["carried_forward_from"] = cf_tag
                    remote_flags_to_add.append(d)
                elif pst == "scale_mismatch":
                    txt = f"number scale mismatch {nm}: reported {str(prior.get('reported') or '')[:36]}, source {str(prior.get('source_value') or '')[:36]} (x100/100){loc_note}"
                    d = make_flag_detail("number_scale_mismatch", txt, origin="remote_probe")
                    d["carried_forward_from"] = cf_tag
                    remote_flags_to_add.append(d)
                elif pst == "unreadable":
                    remote_unreadable_recs.append(prior)
            else:
                merged_nos.append({
                    **rec,
                    "status": "not_checked",
                    "reason": "remote not re-probed offline",
                })
        else:
            merged_nos.append(rec)

    if remote_unreadable_recs:
        cap_show = MAX_UNREADABLE_DETAIL_FLAGS if len(remote_unreadable_recs) <= MAX_UNREADABLE_DETAIL_FLAGS else (MAX_UNREADABLE_DETAIL_FLAGS - 1)
        for r in remote_unreadable_recs[:cap_show]:
            sf = _short_file(str(r.get("source_file") or ""))
            loc_note = f" ({sf})" if sf else ""
            reason = str(r.get("reason") or "unreadable")[:90]
            d = make_flag_detail(
                "number_source_unreadable",
                f"number source unreadable {r.get('name', '?')}: {reason}{loc_note}",
                origin="remote_probe",
            )
            d["carried_forward_from"] = cf_tag
            remote_flags_to_add.append(d)
        if len(remote_unreadable_recs) > cap_show:
            rest = remote_unreadable_recs[cap_show:]
            sample = ", ".join(str(r.get("name", "?")) for r in rest[:5])
            more = " …" if len(rest) > 5 else ""
            d = make_flag_detail(
                "number_source_unreadable",
                f"number source unreadable (+{len(rest)} more): {sample}{more}",
                origin="remote_probe",
            )
            d["carried_forward_from"] = cf_tag
            remote_flags_to_add.append(d)

    # 3. Carry forward prior remote-probe flags (`server_job_log_missing`, `gq_job_*`, remote `change_*`)
    for pd in extract_flag_details(prev_dict):
        if pd["code"] in _REMOTE_NUM_SOURCE_CODES:
            if prev_nos_by_idx or pd["code"] == "number_source_unreadable":
                continue
        if _is_prior_remote_probe_flag(pd, hosts_list) or (
            not prev_nos_by_idx and pd["code"] in ("number_source_mismatch", "number_scale_mismatch")
        ):
            carried = dict(pd)
            carried.setdefault("origin", "remote_probe")
            carried.setdefault("carried_forward_from", cf_tag)
            remote_flags_to_add.append(carried)

    for rf in remote_flags_to_add:
        if rf["text"] not in seen_texts:
            new_details.append(rf)
            seen_texts.add(rf["text"])

    # 4. Merge changes_md5 and checked summaries
    checked = dict(new_ver.get("checked") or {})
    if merged_nos:
        checked["numbers_on_source"] = _format_summary(merged_nos)
    prev_checked = prev_dict.get("checked") if isinstance(prev_dict.get("checked"), dict) else {}
    if "server_jobs" not in checked and "server_jobs" in prev_checked:
        checked["server_jobs"] = prev_checked["server_jobs"]

    new_md5 = list(new_ver.get("changes_md5") or [])
    prev_md5 = prev_dict.get("changes_md5") if isinstance(prev_dict.get("changes_md5"), list) else []
    new_md5_keys = {(r.get("host"), r.get("path")) for r in new_md5 if isinstance(r, dict)}
    for pm in prev_md5:
        if isinstance(pm, dict) and pm.get("host") != "local" and (pm.get("host"), pm.get("path")) not in new_md5_keys:
            new_md5.append(dict(pm))

    # 5. Re-sort blocking first, then info, and assemble final verification object
    blocking = [d for d in new_details if d["severity"] == "blocking"]
    info = [d for d in new_details if d["severity"] != "blocking"]
    ordered = blocking + info
    flags = [d["text"] for d in ordered]
    if len(flags) > MAX_FLAGS:
        flags = flags[:MAX_FLAGS] + [f"…{len(flags) - MAX_FLAGS} more (wf_audit_task)"]
    detail_cap = max(MAX_FLAG_DETAILS, len(blocking) + min(len(info), MAX_FLAG_DETAILS))
    out_ver = {
        "ok": not ordered,
        "flags": flags,
        "flag_details": ordered[:detail_cap],
        "flags_blocking": len(blocking),
        "flags_info": len(info),
        "checked": checked,
    }
    if merged_nos:
        out_ver["numbers_on_source"] = merged_nos
    if new_md5:
        out_ver["changes_md5"] = new_md5
    return out_ver


def _match_server_job_for_flag(
    detail: dict[str, str],
    jobs: list[tuple[str, dict[str, Any]]],
) -> Optional[tuple[str, dict[str, Any]]]:
    """Match a stored server-job flag detail back to its `(host, job_dict)` entry in `report['server_jobs']`."""
    code = detail.get("code", "")
    text = detail.get("text", "")
    if code in ("server_job_log_missing", "server_job_log_pending"):
        id_matches: list[tuple[str, dict[str, Any]]] = []
        for host, j in jobs:
            jid = str(j.get("id") or "")
            log_p = str(j.get("log") or "")
            if not jid or not log_p:
                continue
            prefix = f"log of server job {jid[:40]} "
            if text.startswith(prefix):
                if log_p[:80] in text:
                    return host, j
                id_matches.append((host, j))
        if len(id_matches) == 1:
            return id_matches[0]
    elif code in ("gq_job_missing", "gq_job_state_mismatch"):
        for host, j in jobs:
            jid = str(j.get("id") or "")
            if not jid:
                continue
            if text.startswith(f"gq job {jid[:60]} ") or text.startswith(f"gq job {jid[:60]}:"):
                return host, j
    return None


def merge_remote_reverify(
    static_new_ver: dict[str, Any],
    prev_ver: dict[str, Any],
    *,
    report: dict[str, Any],
    hosts: Iterable[str] = (),
    gq_root: Optional[str] = None,
    prev_verified_at: Optional[str] = None,
    missing_scripts: Iterable[str] = (),
    rules_missing_or_broken: bool = False,
    current_bulk_pull_max_bytes: Optional[int] = None,
) -> dict[str, Any]:
    """Remote re-verification for an already-verified ended job (`prev_ver` present).

    Recomputes static checks via `merge_offline_reverify(..., static_only=True)` and re-probes ONLY the
    `_ALWAYS_REMOTE_PROBE_CODES` findings that were previously flagged (so post-job workspace refactors,
    rotated logs/caches, or later edits to `changes` never invent spurious `change_missing`,
    `change_md5_mismatch`, `number_not_found`, or `gq_job_state_mismatch` on jobs that were clean at end).
    On SSH failure, emits `server_check_failed` and fails closed by preserving the prior flags on that host.
    """
    base_ver = merge_offline_reverify(
        static_new_ver,
        prev_ver,
        hosts=hosts,
        prev_verified_at=prev_verified_at,
        static_only=True,
        report=report,
        missing_scripts=missing_scripts,
        rules_missing_or_broken=rules_missing_or_broken,
        current_bulk_pull_max_bytes=current_bulk_pull_max_bytes,
    )
    base_details = extract_flag_details(base_ver)
    prior_remote = [d for d in base_details if d["code"] in _ALWAYS_REMOTE_PROBE_CODES]
    if not prior_remote:
        return base_ver

    hosts_list = [str(h) for h in hosts if h]
    jobs: list[tuple[str, dict[str, Any]]] = []
    for j in (report.get("server_jobs") or []):
        if not isinstance(j, dict):
            continue
        host = next((h for h in hosts_list if h.lower() == str(j.get("host") or "").lower()), None) or (
            hosts_list[0] if hosts_list and not j.get("host") else None
        )
        if host is not None:
            jobs.append((host, j))

    # Group prior remote flags that can be re-probed vs those kept conservatively if unmatched.
    per_host_want: dict[str, dict[str, list[str]]] = {}
    matched_flags: list[tuple[dict[str, str], str, dict[str, Any]]] = []
    failed_check_hosts: set[str] = set()
    kept_details: list[dict[str, str]] = [d for d in base_details if d["code"] not in _ALWAYS_REMOTE_PROBE_CODES]

    for pd in prior_remote:
        code = pd["code"]
        if code == "server_check_failed":
            matched_h = next((h for h in hosts_list if f"server check on {h} failed:" in pd["text"]), None)
            if matched_h is not None:
                h_logs: list[str] = []
                h_gqs: list[str] = []
                for h_j, j in jobs:
                    if h_j != matched_h:
                        continue
                    if j.get("log") and not _CTRL.search(str(j["log"])):
                        lp = str(j["log"])
                        if lp not in h_logs:
                            h_logs.append(lp)
                    if gq_root and j.get("id") and "gq" in str(j.get("kind") or "gq").lower() and not _CTRL.search(str(j["id"])):
                        ji = str(j["id"])
                        if ji not in h_gqs:
                            h_gqs.append(ji)
                if h_logs or h_gqs:
                    failed_check_hosts.add(matched_h)
                    slot = per_host_want.setdefault(matched_h, {"log": [], "gq": []})
                    for lp in h_logs:
                        if lp not in slot["log"]:
                            slot["log"].append(lp)
                    for ji in h_gqs:
                        if ji not in slot["gq"]:
                            slot["gq"].append(ji)
                else:
                    kept_details.append(pd)
            else:
                kept_details.append(pd)
            continue

        m = _match_server_job_for_flag(pd, jobs)
        if m is None:
            kept_details.append(pd)
            continue
        m_host, m_job = m
        matched_flags.append((pd, m_host, m_job))
        slot = per_host_want.setdefault(m_host, {"log": [], "gq": []})
        if code in ("server_job_log_missing", "server_job_log_pending"):
            lp = str(m_job.get("log") or "")
            if lp and not _CTRL.search(lp) and lp not in slot["log"]:
                slot["log"].append(lp)
            if gq_root and m_job.get("id") and "gq" in str(m_job.get("kind") or "gq").lower() and not _CTRL.search(str(m_job["id"])):
                ji = str(m_job["id"])
                if ji not in slot["gq"]:
                    slot["gq"].append(ji)
        elif code in ("gq_job_missing", "gq_job_state_mismatch"):
            if gq_root and m_job.get("id") and not _CTRL.search(str(m_job["id"])):
                ji = str(m_job["id"])
                if ji not in slot["gq"]:
                    slot["gq"].append(ji)

    probe: dict[tuple[str, str, str], str] = {}
    host_err: dict[str, str] = {}
    for host, want in per_host_want.items():
        if not want["log"] and not want["gq"]:
            continue
        try:
            res_map = remote_probe(host, [], want["log"], want["gq"], gq_root or "")
            for k, v in res_map.items():
                probe[(host,) + k] = v
        except Exception as exc:  # noqa: BLE001
            host_err[host] = f"server check on {host} failed: {type(exc).__name__}: {str(exc)[:120]}"

    new_remote_details: list[dict[str, str]] = []
    for host, msg in host_err.items():
        new_remote_details.append(make_flag_detail("server_check_failed", msg, origin="remote_probe"))

    # Re-evaluate prior matched server-job flags.
    for pd, host, j in matched_flags:
        if host in host_err:
            # Fail closed: preserve prior flag when SSH failed.
            new_remote_details.append(pd)
            continue
        code = pd["code"]
        jid = str(j.get("id") or "")
        if code in ("server_job_log_missing", "server_job_log_pending"):
            lp = str(j.get("log") or "")
            l_res = probe.get((host, "LOG", lp))
            if l_res is None:
                new_remote_details.append(pd)
            elif l_res == "MISSING":
                gq_state = probe.get((host, "GQ", jid))
                if gq_state is not None and gq_state.lower() in _GQ_LOG_PENDING_STATES:
                    new_remote_details.append(make_flag_detail(
                        "server_job_log_pending",
                        f"log of server job {jid[:40]} not yet written (gq state={gq_state.lower()}): {lp[:100]}",
                        origin="remote_probe",
                    ))
                else:
                    new_remote_details.append(make_flag_detail(
                        "server_job_log_missing",
                        f"log of server job {jid[:40]} not found: {lp[:120]}",
                        origin="remote_probe",
                    ))
            # else l_res == "OK" -> cleared!
        elif code in ("gq_job_missing", "gq_job_state_mismatch"):
            actual = probe.get((host, "GQ", jid))
            if actual is None:
                new_remote_details.append(pd)
            elif actual == "MISSING":
                new_remote_details.append(make_flag_detail(
                    "gq_job_missing",
                    f"gq job {jid[:60]} has no queue record on {host}",
                    origin="remote_probe",
                ))
            else:
                claimed = _claimed_state(j.get("state"))
                if _gq_state_mismatch(actual, claimed):
                    new_remote_details.append(make_flag_detail(
                        "gq_job_state_mismatch",
                        f"gq job {jid[:60]}: reported '{str(j.get('state'))[:30]}', queue says '{actual}'",
                        origin="remote_probe",
                    ))

    # Re-evaluate all server_jobs on hosts whose previous check failed completely and now succeeded.
    for host in failed_check_hosts:
        if host in host_err:
            continue
        for h_j, j in jobs:
            if h_j != host:
                continue
            jid = str(j.get("id") or "")
            lp = str(j.get("log") or "")
            gq_state = probe.get((host, "GQ", jid))
            if lp and probe.get((host, "LOG", lp)) == "MISSING":
                if gq_state is not None and gq_state.lower() in _GQ_LOG_PENDING_STATES:
                    new_remote_details.append(make_flag_detail(
                        "server_job_log_pending",
                        f"log of server job {jid[:40]} not yet written (gq state={gq_state.lower()}): {lp[:100]}",
                        origin="remote_probe",
                    ))
                else:
                    new_remote_details.append(make_flag_detail(
                        "server_job_log_missing",
                        f"log of server job {jid[:40]} not found: {lp[:120]}",
                        origin="remote_probe",
                    ))
            if gq_state is not None:
                claimed = _claimed_state(j.get("state"))
                actual_l = gq_state.lower()
                if gq_state == "MISSING":
                    new_remote_details.append(make_flag_detail(
                        "gq_job_missing",
                        f"gq job {jid[:60]} has no queue record on {host}",
                        origin="remote_probe",
                    ))
                elif _gq_state_mismatch(gq_state, claimed):
                    new_remote_details.append(make_flag_detail(
                        "gq_job_state_mismatch",
                        f"gq job {jid[:60]}: reported '{str(j.get('state'))[:30]}', queue says '{gq_state}'",
                        origin="remote_probe",
                    ))

    seen_texts = {d["text"] for d in kept_details}
    final_details = list(kept_details)
    for nd in new_remote_details:
        if nd["text"] not in seen_texts:
            final_details.append(nd)
            seen_texts.add(nd["text"])

    blocking = [d for d in final_details if d["severity"] == "blocking"]
    info = [d for d in final_details if d["severity"] != "blocking"]
    ordered = blocking + info
    flags = [d["text"] for d in ordered]
    if len(flags) > MAX_FLAGS:
        flags = flags[:MAX_FLAGS] + [f"…{len(flags) - MAX_FLAGS} more (wf_audit_task)"]
    detail_cap = max(MAX_FLAG_DETAILS, len(blocking) + min(len(info), MAX_FLAG_DETAILS))
    out_ver = dict(base_ver)
    out_ver.update(
        ok=not ordered,
        flags=flags,
        flag_details=ordered[:detail_cap],
        flags_blocking=len(blocking),
        flags_info=len(info),
    )
    return out_ver


def format_audit(a: dict[str, Any], max_bytes: int = 12000) -> str:
    """Plain-text audit for the coordinator; most important parts first, tool calls last (trimmed to fit)."""
    if a.get("error"):
        return f"AUDIT {a.get('job_id')}: {a['error']}\n"
    one = lambda x, n=500: " ".join(str(x).split())[:n]  # noqa: E731
    att_tag = f"  attempt={a['attempt']}" if isinstance(a.get("attempt"), int) and a["attempt"] > 1 else ""
    out = [f"AUDIT {a['job_id']}  {a.get('status')}{att_tag}  \"{a.get('title')}\"  "
           f"(read_only={a.get('read_only')}, fuse_review={a.get('fuse_review_mode')})"]
    ver = a.get("verification") or {}
    sev_part = ""
    if "flags_blocking" in ver or "flags_info" in ver:
        sev_part = f"  blocking={ver.get('flags_blocking', 0)} info={ver.get('flags_info', 0)}"
    out.append(f"verification: ok={ver.get('ok')}{sev_part}  checked={json.dumps(ver.get('checked') or {}, ensure_ascii=False)}")
    if isinstance(ver.get("flag_details"), list) and ver["flag_details"]:
        for fd in ver["flag_details"]:
            if isinstance(fd, dict):
                out.append(f"  ! [{fd.get('severity', 'blocking')}:{fd.get('code', 'unknown')}] {fd.get('text', '')}")
    else:
        out += [f"  ! {f}" for f in ver.get("flags") or []]
    out.append(f"outcome: {a.get('outcome')} - {one(a.get('summary') or '', 400)}")
    for key in ("needs_decision", "open_issues"):
        if a.get(key):
            out.append(f"{key}:")
            out += [f"  - {one(x, 300)}" for x in a[key]]
    fr = a.get("fuse_review") if isinstance(a.get("fuse_review"), dict) else {}
    out.append(f"ztc-fuse: report says used={fr.get('used')} calls={fr.get('calls')}; observed calls="
               f"{a.get('fuse_calls_observed')}")
    if a.get("numbers"):
        nos_raw = ver.get("numbers_on_source") if isinstance(ver.get("numbers_on_source"), list) else []
        nos_by_idx = {r.get("index"): r for r in nos_raw if isinstance(r, dict) and isinstance(r.get("index"), int)}
        out.append("numbers (reported value | source | where the value occurs in the raw tool outputs):")
        for idx, n in enumerate(a["numbers"]):
            evid = n.get("evidence")
            nos = nos_by_idx.get(idx)
            nos_tag = ""
            if nos:
                st = nos.get("status")
                if st == "verified_on_source":
                    nos_tag = " | [source: verified]"
                elif st == "mismatch":
                    nos_tag = f" | [source: MISMATCH actual={one(nos.get('source_value') or '', 40)}]"
                elif st == "scale_mismatch":
                    nos_tag = f" | [source: scale_mismatch actual={one(nos.get('source_value') or '', 40)}]"
                elif st == "unreadable":
                    nos_tag = f" | [source: unreadable ({one(nos.get('reason') or '', 60)})]"
                elif st == "not_checked":
                    nos_tag = " | [source: not_checked]"
            out.append(f"  - {n.get('name')} = {n.get('value')} | {one(n.get('source') or '', 160)} | "
                       + (f"…{one(evid, 220)}…" if evid else "[NOT FOUND in tool outputs]")
                       + nos_tag
                       + (f" | computed_by {one(n['computed_by'], 120)}" if n.get("computed_by") else ""))
    if isinstance(ver.get("changes_md5"), list) and ver["changes_md5"]:
        out.append(f"changes md5 ({len(ver['changes_md5'])}):")
        clean_term = lambda s, n: one(_CTRL.sub(" ", _ANSI_RE.sub(" ", str(s or ""))), n)  # noqa: E731
        for cm in ver["changes_md5"][:40]:
            if isinstance(cm, dict):
                out.append(
                    f"  - {clean_term(cm.get('host'), 40)}:{clean_term(cm.get('path'), 140)} "
                    f"[{clean_term(cm.get('status'), 24)}] actual={clean_term(cm.get('actual_md5'), 40)}"
                )
    if a.get("files_written"):
        out.append(f"files written ({len(a['files_written'])}):")
        out += [f"  - {w}" for w in a["files_written"][:40]]
    head = "\n".join(out) + "\n"
    steps = a.get("steps") or []
    lines = []
    for s in steps:
        mark = "x" if s.get("state") == "ERROR" else (f"exit {s['exit']}" if s.get("exit") is not None else "ok")
        lines.append(f"  #{s.get('i')} [{mark}] {s.get('tool')}: {one(s.get('arg') or '', 600)}")
    budget = max_bytes - len(head.encode("utf-8")) - 200
    kept: list[str] = []
    for ln in lines:
        size = len(ln.encode("utf-8")) + 1
        if size > budget:
            break
        kept.append(ln)
        budget -= size
    tail = f"tool calls ({len(steps)}):\n" + "\n".join(kept) + "\n"
    if len(kept) < len(lines):
        tail += f"  … {len(lines) - len(kept)} more in {a.get('stream_file')}\n"
    return head + tail


_GENERIC = frozenset({"gpu", "mnt", "data", "data2", "the", "and", "key", "line", "value",
                      "from", "json", "with", "file", "study", "focus"})


def _word_tokens(text: str) -> set[str]:
    return {t for t in re.split(r"[^a-z0-9]+", text.lower()) if len(t) >= 3 and not t.isdigit()}


def _extra_generic(ssh_hosts: Iterable[str] = (), gq_root: Optional[str] = None) -> frozenset[str]:
    parts = [str(h) for h in ssh_hosts if h]
    if gq_root:
        parts.append(str(gq_root))
    return frozenset(_word_tokens(" ".join(parts)))


def _locate(value: Any, outputs: str, hints: set[str], context: int) -> Optional[str]:
    """The occurrence of the value whose surroundings share most words with the number's name and source."""
    v = str(value or "").strip()
    toks = _tokens(v)
    if not toks:
        return None
    pats = [_bounded(v)] + [_bounded(max(toks, key=len))]
    best: Optional[tuple[int, int]] = None
    best_score = -1
    for pat in pats:
        for i, m in enumerate(pat.finditer(outputs)):
            if i >= 500:
                break
            a, b = max(0, m.start() - context), min(len(outputs), m.end() + context)
            window = outputs[a:b].lower()
            score = sum(1 for h in hints if h in window)
            if score > best_score:
                best, best_score = (a, b), score
        if best is not None:
            break
    return " ".join(outputs[best[0]:best[1]].split()) if best else None


def number_evidence(report: dict[str, Any], ev: Evidence, context: int = 90,
                    ssh_hosts: Iterable[str] = (), gq_root: Optional[str] = None) -> list[dict[str, Any]]:
    """For the coordinator's spot check: where in the raw tool outputs each reported value occurs."""
    ignored = _GENERIC | _extra_generic(ssh_hosts, gq_root)
    rows = []
    for n in (report.get("numbers") or []):
        if not isinstance(n, dict):
            continue
        row: dict[str, Any] = {"name": n.get("name"), "value": n.get("value"), "source": n.get("source")}
        hints = _word_tokens(f"{n.get('name')} {n.get('source')}") - ignored
        row["evidence"] = _locate(n.get("value"), ev.outputs, hints, context)
        if n.get("source_file"):
            row["source_file"] = n.get("source_file")
        if n.get("computed_by"):
            row["computed_by"] = n.get("computed_by")
        rows.append(row)
    return rows
