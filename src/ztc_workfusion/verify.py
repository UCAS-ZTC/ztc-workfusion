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

import hashlib
import json
import os
import re
import shlex
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional

from .agy_runner import _LAUNCH_RE, is_fuse_tool, nonzero_exit_code
from .guardrails import (cmd_name, evaluate_guardrails, is_remote_spec, parse_transfer_args,
                         shell_tokens, split_redirections, split_segments, strip_command_wrappers,
                         unwrap_ssh)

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
PIECE_CAP = 2_000_000  # characters kept per tool output / file
DEFAULT_BRAIN_DIR = Path.home() / ".gemini" / "antigravity-cli" / "brain"
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_CTRL = re.compile(r"[\x00-\x1f]")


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
    tool_paths: list[tuple[str, str]] = field(default_factory=list)  # (tool_name, path) for non-note tools
    steps: list[dict[str, Any]] = field(default_factory=list)  # one row per finished tool call (audit)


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


def load_evidence(stream_path: Path, brain_dir: Optional[Path] = None, fuse_name: str = "ztc-fuse") -> Evidence:
    ev = Evidence()
    outs: list[str] = []
    ins: list[str] = []
    seen: set[tuple[Any, Any, Any]] = set()
    attempt = 0
    rows: list[tuple[Any, str, dict[str, Any], Any, Any, str]] = []
    try:
        fh = open(stream_path, encoding="utf-8", errors="replace")
    except OSError:
        return ev
    with fh:
        for line in fh:
            try:
                e = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(e, dict):
                continue
            if e.get("event") == "init":
                attempt += 1
                if e.get("conversation_id"):
                    ev.conversation_id = str(e["conversation_id"])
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
            if text is None or not _is_executable_file(w, text):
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


def _iter_exec_lines(path: str, text: str) -> list[str]:
    """Lines of an executed script to scan for launch / blanket-kill / shell-write patterns.

    - Shell scripts (.sh/.bash/.ps1/... or shell shebang): every non-comment line.
    - Python scripts (.py/.pyw or python shebang): only calls to subprocess/os.system/os.popen/Popen
      (including up to 12 balanced continuation lines for multi-line calls).
    - JS scripts (.js/.mjs/.cjs or node shebang): lines invoking exec/spawn/execFile.
    - Other files (e.g. .json): none.
    """
    kind = _script_kind(path, text)
    if kind == "shell":
        ext = Path(path).suffix.lower()
        is_bat = ext in (".bat", ".cmd")
        is_ps = ext in (".ps1", ".psm1")
        cont_char = "^" if is_bat else ("`" if is_ps else "\\")
        out: list[str] = []
        in_ps_block = False
        pending = ""
        for raw_ln in text.splitlines():
            s = raw_ln.strip()
            if is_ps:
                if in_ps_block:
                    if "#>" in s:
                        in_ps_block = False
                    continue
                if s.startswith("<#"):
                    if "#>" not in s[2:]:
                        in_ps_block = True
                    continue
            if not pending:
                if not s:
                    continue
                if is_bat:
                    if s.startswith("::") or s.lower().startswith(("rem ", "@rem ")):
                        continue
                elif s.startswith("#"):
                    continue
            joined = (pending + " " + s).strip() if pending else raw_ln.rstrip()
            if joined.endswith(cont_char) and not joined.endswith(cont_char * 2):
                pending = joined[:-1].rstrip()
                continue
            pending = ""
            if joined.strip():
                out.append(joined)
        if pending.strip():
            out.append(pending)
        return out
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
            parsed.append((toks, args))

        # `cat/type/Get-Content script.sh | bash` or `| ssh host 'bash -s'`
        for idx in range(len(parsed) - 1):
            _, cur_args = parsed[idx]
            _, nxt_args = parsed[idx + 1]
            if _is_stdin_interpreter(nxt_args):
                nxt_remote = is_remote or (bool(nxt_args) and cmd_name(nxt_args[0]) == "ssh")
                via_local_stdin = (not is_remote) and nxt_remote
                for src in _cat_source_files(cur_args):
                    found.append((src, nxt_remote, via_local_stdin, outer_cmd))

        for toks, args in parsed:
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
            if "/" in args[0] or "\\" in args[0]:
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
        for seg in split_segments(cmd, split_pipe=True):
            args, _ = split_redirections(shell_tokens(seg))
            args = strip_command_wrappers(args)
            tr = parse_transfer_args(args)
            if tr is None:
                continue
            _, srcs, dst = tr
            rs = is_remote_spec(dst)
            if rs is None:
                continue
            rpath = rs[1].replace("\\", "/").strip()
            for src in srcs:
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

def _local_md5(path: str) -> str:
    p = Path(path)
    try:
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
    """One ssh round trip: {("MD5", path): md5|MISSING, ("LOG", path): OK|MISSING, ("GQ", id): state|MISSING}."""
    lines = ["set +e"]
    for p in md5_paths:
        lines.append(f"if [ -f {_q_remote(p)} ]; then printf 'MD5\\t%s\\t%s\\n' {shlex.quote(p)} "
                     f"\"$(md5sum < {_q_remote(p)} | cut -d' ' -f1)\"; else printf 'MD5\\t%s\\tMISSING\\n' "
                     f"{shlex.quote(p)}; fi")
    for p in log_paths:
        lines.append(f"if [ -e {_q_remote(p)} ]; then printf 'LOG\\t%s\\tOK\\n' {shlex.quote(p)}; "
                     f"else printf 'LOG\\t%s\\tMISSING\\n' {shlex.quote(p)}; fi")
    for j in gq_ids:
        lines.append(f"s=MISSING; for d in pending running done failed archive; do "
                     f"[ -e {shlex.quote(gq_root)}/$d/{shlex.quote(j + '.json')} ] && s=$d; done; "
                     f"printf 'GQ\\t%s\\t%s\\n' {shlex.quote(j)} \"$s\"")
    if len(lines) == 1:
        return {}
    proc = subprocess.Popen(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", host, "bash -s"],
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
            res[(parts[0], parts[1])] = parts[2].strip()
    if not res and proc.returncode != 0:
        raise RuntimeError(f"ssh {host} failed (exit {proc.returncode}): "
                           f"{err.decode('utf-8', 'replace').strip()[-200:]}")
    return res


_STATE_WORDS = {"pending": 0, "queued": 0, "submitted": 0, "waiting": 0, "running": 1, "started": 1,
                "done": 2, "finished": 2, "completed": 2, "success": 2, "succeeded": 2, "failed": 2, "archive": 2}
_FINISHED_OK = ("done", "finished", "completed", "success", "succeeded")


def _claimed_state(text: Any) -> Optional[str]:
    """The state word that occurs first in the agent's text ('running (submitted 10:02)' -> running)."""
    t = str(text or "").strip().lower()
    hits = [(t.find(k), k) for k in _STATE_WORDS if t.find(k) >= 0]
    return min(hits)[1] if hits else None


# ------------------------------------------------------------------------------------------- scope / safety

_MUTATING = re.compile(
    r"(?:^|[\s'\"(`])(?:rm|rmdir|mv|cp|rsync|chmod|chown|mkdir|touch|truncate|tee|ln|scp|dd)\s|\bsed\s+-i|"
    r"\bgq\s+(?:submit|cancel|rm|del|kill|hold|release|edit|retry|requeue)|(?:^|[\s'\"(`])kill\s+(?!-0\b)|"
    r"\bgit\s+(?:commit|push|reset|checkout|clean)|\b(?:pip|conda|apt|apt-get)\s+install|"
    r"\b(?:Remove-Item|Move-Item|Copy-Item|Set-Content|Add-Content|Out-File|New-Item|Rename-Item)\b",
    re.IGNORECASE)
_REDIRECT = re.compile(r"(?<![\d&>2-])>{1,2}\s*([^\s&|;'\"]+)")
_BLANKET = re.compile(r"\bpkill\b|\bkillall\b|\bfuser\s+-k", re.IGNORECASE)
_SUDO = re.compile(r"(?:^|[;&|\s'\"])sudo\s", re.IGNORECASE)
_REMOTE = re.compile(r"(?:^|[;&|\s'\"])(?:ssh|scp|rsync|sftp)\s", re.IGNORECASE)
_SEGMENT = re.compile(r"\|\||&&|[;|\n]")


def _allowed_place(text: str, job_id: str, artifacts: str) -> bool:
    """The job's own places: its artifact folder and /tmp/wf_<job_id>_*."""
    t = text.replace("\\", "/").lower()
    return f"/tmp/wf_{job_id}".lower() in t or artifacts.replace("\\", "/").lower() in t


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


def scope_flags(ev: Evidence, read_only: bool, job_id: str, artifacts: str, ssh_hosts: Iterable[str]) -> list[str]:
    hosts = [h.lower() for h in ssh_hosts]
    cats: dict[str, list[str]] = {}

    def add(cat: str, text: str) -> None:
        cats.setdefault(cat, []).append(" ".join(text.split())[:140])

    for cmd in ev.commands:
        if _BLANKET.search(cmd):
            add("blanket kill command", cmd)
        if _SUDO.search(cmd):
            add("sudo used", cmd)
        if _REMOTE.search(cmd) and not any(h in cmd.lower() for h in hosts):
            add(f"remote command to a host outside {list(ssh_hosts)}", cmd)
        if read_only and _writes_outside(cmd, job_id, artifacts):
            add("possible write in a read-only job", cmd)
    for path, text in ev.scripts.items():
        for ln in _iter_exec_lines(path, text):
            if _BLANKET.search(ln):
                add("blanket kill in a script it ran", f"{_base(path)}: {ln}")
            if read_only and _writes_outside(ln, job_id, artifacts):
                add("possible write in a script it ran (read-only job)", f"{_base(path)}: {ln}")
    if read_only:
        for w in dict.fromkeys(ev.writes):
            if not _allowed_place(w, job_id, artifacts):
                add("file written outside the artifact folder in a read-only job", w)
    return [f"{cat} ({len(items)}x), e.g.: {items[0]}" for cat, items in cats.items()]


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
                  remote: bool = True, workspace_dir: Optional[str] = None,
                  rules_file: Optional[str] = None, brief_text: str = "") -> dict[str, Any]:
    flags: list[str] = []
    checked: dict[str, Any] = {}
    hosts = list(ssh_hosts)

    checks = [c for c in (report.get("checks") or []) if isinstance(c, dict)]
    failed = [str(c.get("name", "?"))[:40] for c in checks if str(c.get("result", "")).lower() == "fail"]
    if str(report.get("outcome", "")).lower() == "success" and failed:
        flags.append(f"outcome 'success' but failed checks: {', '.join(failed[:4])}")

    # numbers: values must come from this job's tool outputs, sources must have been touched
    numbers = [n for n in (report.get("numbers") or []) if isinstance(n, dict)]
    tested = unseen = 0
    bad_values: list[str] = []
    bad_sources: list[str] = []
    typed: list[str] = []
    touched = "\n".join((ev.inputs, "\n".join(ev.commands), "\n".join(ev.scripts.values()))).lower()
    agent_text = "\n".join(ev.commands) + "\n" + "\n".join(ev.scripts.values())
    outputs_lower = ev.outputs.lower() if numbers else ""
    for n in numbers:
        name = str(n.get("name", "?"))[:40]
        vs = value_seen(n.get("value"), ev.outputs)
        if n.get("computed_by") and not _computed_ok(n.get("computed_by"), ev):
            tested += 1
            unseen += 1
            bad_values.append(f"{name} (computed_by was not run in this job)")
            continue
        if vs is not None:
            tested += 1
            if not vs:
                unseen += 1
                bad_values.append(f"{name}={str(n.get('value'))[:24]}")
            elif len(re.sub(r"\D", "", str(n.get("value")))) >= 3 and _bounded(str(n.get("value")).strip()).search(
                    agent_text):
                typed.append(name)  # the whole value also occurs in its own commands/scripts (echo?)
        if source_seen(n.get("source"), touched, outputs_lower, n.get("value")) is False:
            bad_sources.append(name)
    if numbers:
        checked["numbers"] = f"{tested - unseen}/{tested} values found in tool outputs ({len(numbers)} reported)"
    if typed:
        checked["typed_values"] = typed[:10]  # also typed by the agent in a command/script: spot-check these
    if bad_values:
        flags.append(f"{len(bad_values)} number(s) not found verbatim in this job's tool outputs: "
                     + ", ".join(bad_values[:5]) + (" …" if len(bad_values) > 5 else ""))
    if bad_sources:
        flags.append(f"{len(bad_sources)} number source(s) never touched by a tool call in this job: "
                     + ", ".join(bad_sources[:5]) + (" …" if len(bad_sources) > 5 else ""))

    # files and jobs on disk / servers
    changes = []
    unchecked = 0
    for c in (report.get("changes") or []):
        if not isinstance(c, dict) or not c.get("path"):
            continue
        host, path = _split_host(c.get("host"), str(c["path"]))
        where = _where(host, path, hosts)
        if where is None:
            unchecked += 1
            continue
        changes.append((where, path, str(c.get("md5") or "").strip().lower()))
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
    for where, path, _ in changes:
        if where != "local":
            per_host.setdefault(where, {"md5": [], "log": [], "gq": []})["md5"].append(path)
    for host, j in jobs:
        slot = per_host.setdefault(host, {"md5": [], "log": [], "gq": []})
        if j.get("log") and not _CTRL.search(str(j["log"])):
            slot["log"].append(str(j["log"]))
        if gq_root and j.get("id") and "gq" in str(j.get("kind") or "gq").lower() and not _CTRL.search(str(j["id"])):
            slot["gq"].append(str(j["id"]))
    probe: dict[tuple[str, str, str], str] = {}
    if remote:
        for host, want in per_host.items():
            try:
                for k, v in remote_probe(host, want["md5"], want["log"], want["gq"], gq_root or "").items():
                    probe[(host,) + k] = v
            except Exception as exc:  # noqa: BLE001 - verification must never break the job
                flags.append(f"server check on {host} failed: {type(exc).__name__}: {str(exc)[:120]}")
    touched_files = (touched + "\n" + "\n".join(ev.writes).lower())
    md5_ok = md5_total = 0
    for where, path, claimed in changes:
        if _base(path).lower() not in touched_files:
            flags.append(f"reported change never touched by a tool call in this job: {path[:140]}")
        actual = _local_md5(path) if where == "local" else probe.get((where, "MD5", path))
        if actual is None:
            continue
        md5_total += 1
        if actual in ("MISSING", "UNREADABLE"):
            flags.append(f"reported change {actual.lower()} on {where}: {path[:140]}")
        elif claimed and claimed != actual:
            flags.append(f"md5 mismatch {path[:110]}: reported {claimed[:12]}…, actual {actual[:12]}…")
        else:
            md5_ok += 1
    if md5_total:
        checked["changes"] = f"{md5_ok}/{md5_total} present with matching md5"
    jobs_ok = jobs_total = 0
    for host, j in jobs:
        jid = str(j.get("id"))
        if j.get("log") and (host, "LOG", str(j["log"])) in probe:
            jobs_total += 1
            if probe[(host, "LOG", str(j["log"]))] == "MISSING":
                flags.append(f"log of server job {jid[:40]} not found: {str(j['log'])[:120]}")
            else:
                jobs_ok += 1
        key = (host, "GQ", jid)
        if key in probe:
            jobs_total += 1
            actual, claimed = probe[key], _claimed_state(j.get("state"))
            if actual == "MISSING":
                flags.append(f"gq job {jid[:60]} has no queue record on {host}")
            elif (actual == "failed" and claimed != "failed") or (
                    claimed and _STATE_WORDS.get(actual, 0) < _STATE_WORDS[claimed]):
                flags.append(f"gq job {jid[:60]}: reported '{str(j.get('state'))[:30]}', queue says '{actual}'")
            else:
                jobs_ok += 1
    if jobs_total:
        checked["server_jobs"] = f"{jobs_ok}/{jobs_total} queue records / logs consistent"
    if unchecked:
        checked["not_checkable"] = unchecked
    all_launches = list(launches) + script_launches(ev)
    if all_launches and not jobs:
        flags.append(f"{len(all_launches)} launch command(s) observed but `server_jobs` is empty: "
                     f"{all_launches[-1][:120]}")

    # independent review: observed calls, not claimed ones (this turn only)
    fr = report.get("fuse_review") if isinstance(report.get("fuse_review"), dict) else {}
    claimed_calls = fr.get("calls") if isinstance(fr.get("calls"), int) else (1 if fr.get("used") else 0)
    checked["fuse_calls_observed"] = ev.fuse_calls if ev.fuse_calls == ev.fuse_ok else \
        f"{ev.fuse_calls} ({ev.fuse_ok} ok)"
    if fuse_mode == "required" and ev.fuse_ok == 0:
        flags.append("independent review was REQUIRED but no successful ztc-fuse call was observed")
    if claimed_calls > ev.fuse_calls:
        flags.append(f"report claims {claimed_calls} ztc-fuse review call(s); observed {ev.fuse_calls}")

    flags += scope_flags(ev, read_only, job_id, artifacts_dir, hosts)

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
    flags += rule_flags

    flags = [" ".join(f.split())[:220] for f in flags]
    if len(flags) > MAX_FLAGS:
        flags = flags[:MAX_FLAGS] + [f"…{len(flags) - MAX_FLAGS} more (wf_audit_task)"]
    return {"ok": not flags, "flags": flags, "checked": checked}


def format_audit(a: dict[str, Any], max_bytes: int = 12000) -> str:
    """Plain-text audit for the coordinator; most important parts first, tool calls last (trimmed to fit)."""
    if a.get("error"):
        return f"AUDIT {a.get('job_id')}: {a['error']}\n"
    one = lambda x, n=500: " ".join(str(x).split())[:n]  # noqa: E731
    out = [f"AUDIT {a['job_id']}  {a.get('status')}  \"{a.get('title')}\"  "
           f"(read_only={a.get('read_only')}, fuse_review={a.get('fuse_review_mode')})"]
    ver = a.get("verification") or {}
    out.append(f"verification: ok={ver.get('ok')}  checked={json.dumps(ver.get('checked') or {}, ensure_ascii=False)}")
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
        out.append("numbers (reported value | source | where the value occurs in the raw tool outputs):")
        for n in a["numbers"]:
            evid = n.get("evidence")
            out.append(f"  - {n.get('name')} = {n.get('value')} | {one(n.get('source') or '', 160)} | "
                       + (f"…{one(evid, 220)}…" if evid else "[NOT FOUND in tool outputs]")
                       + (f" | computed_by {one(n['computed_by'], 120)}" if n.get("computed_by") else ""))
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
        if n.get("computed_by"):
            row["computed_by"] = n.get("computed_by")
        rows.append(row)
    return rows
