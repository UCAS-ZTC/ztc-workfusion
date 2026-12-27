"""Pure helpers for driving the unmodified OpenAI Codex CLI (`codex exec --json`) as a second engine.

Event schema (codex-cli 0.153.x `exec --json`, from the upstream `exec_events.rs` names found in the binary;
UNVERIFIED against a real signed-in run until the Phase-B E2E — see `tests/fixtures/codex_stream_probe.ndjson`):
  {"type":"thread.started","thread_id":"<uuid>"}
  {"type":"turn.started"}
  {"type":"item.started"|"item.updated"|"item.completed","item":{"id":"item_0","type":<item type>,...}}
      agent_message{text} | reasoning{text} | command_execution{command,aggregated_output,exit_code,status}
      | file_change{changes:[{path,kind:add|delete|update}],status} | mcp_tool_call{server,tool,arguments,
      result{content,structured_content},error{message},status} | web_search{query} | todo_list{items}
      | collab_tool_call{...} | error{message}
  {"type":"turn.completed","usage":{"input_tokens","cached_input_tokens","output_tokens","reasoning_output_tokens"}}
  {"type":"turn.failed","error":{"message":...}}
  {"type":"error","message":...}

`CodexEventTranslator` turns these lines into the agy-shaped events the rest of the tool already understands
(`init` / `step_update` / `result`, see agy_runner.py), so stream.ndjson, verification, number sourcing, park,
quota and stall handling stay engine-independent. The raw codex lines are kept in `codex_events.ndjson`.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
from pathlib import Path
from typing import Any, Iterable, Optional

from .engines import codex_model_allowed, split_codex_model
from .models import JobStatus
from .process_utils import kill_process_tree

_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
# Environment never passed to codex: API keys would switch codex from the ChatGPT login to API billing and
# would be visible to the worker shell.
CODEX_SCRUBBED_ENV_NAMES: frozenset[str] = frozenset({
    "OPENAI_API_KEY",
    "CODEX_API_KEY",
    "OPENAI_BASE_URL",
    "CODEX_THREAD_ID",
    "CODEX_SESSION_ID",
    "CODEX_CI",
})
# Proxy variables forwarded by NAME to the ztc-fuse MCP server (codex starts MCP servers with a minimal env).
_PROXY_ENV_NAMES: tuple[str, ...] = ("HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "ALL_PROXY",
                                     "http_proxy", "https_proxy", "no_proxy", "all_proxy")
# `turn.completed.usage`: per turn (True) or cumulative per thread (False). Checked in the real E2E (Phase B).
CODEX_USAGE_PER_TURN: bool = True
_UUID_RE = re.compile(r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$")


def is_codex_thread_id(value: Any) -> bool:
    return isinstance(value, str) and bool(_UUID_RE.match(value.strip()))


# --------------------------------------------------------------------------------------------
# TOML values for `-c key=value` overrides
# --------------------------------------------------------------------------------------------

def toml_str(value: str) -> str:
    """TOML basic string (escapes per the TOML spec; non-ASCII stays literal UTF-8, never surrogate pairs)."""
    out = ['"']
    for ch in str(value):
        cp = ord(ch)
        if ch == '"':
            out.append('\\"')
        elif ch == "\\":
            out.append("\\\\")
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\r":
            out.append("\\r")
        elif ch == "\t":
            out.append("\\t")
        elif cp < 0x20 or cp == 0x7F:
            out.append(f"\\u{cp:04X}")
        else:
            out.append(ch)
    out.append('"')
    return "".join(out)


def toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return repr(value)
    if isinstance(value, str):
        return toml_str(value)
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(toml_value(v) for v in value) + "]"
    if isinstance(value, dict):
        return "{" + ", ".join(f"{toml_str(str(k))} = {toml_value(v)}" for k, v in value.items()) + "}"
    raise TypeError(f"unsupported TOML value type: {type(value).__name__}")


def _toml_key(name: str) -> str:
    return name if re.fullmatch(r"[A-Za-z0-9_-]+", name) else toml_str(name)


# --------------------------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------------------------

def read_fuse_server_entry(agy_mcp_config: Optional[Path], fuse_name: str) -> Optional[dict[str, Any]]:
    """The ztc-fuse entry of agy's MCP registry (the single source of truth for how workers start ztc-fuse)."""
    if agy_mcp_config is None:
        return None
    try:
        data = json.loads(Path(agy_mcp_config).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    servers = data.get("mcpServers", data) if isinstance(data, dict) else None
    entry = servers.get(fuse_name) if isinstance(servers, dict) else None
    if not isinstance(entry, dict) or entry.get("disabled") is True:
        return None
    if not isinstance(entry.get("command"), str) or not entry["command"].strip():
        return None
    return entry


def build_fuse_overrides(agy_mcp_config: Optional[Path], fuse_name: str) -> list[str]:
    """`-c mcp_servers.<fuse>.*` overrides mirroring agy's registry entry (command/args/env/timeout).

    Proxy variables are forwarded by name (`env_vars`) so their values never appear on a command line.
    """
    entry = read_fuse_server_entry(agy_mcp_config, fuse_name)
    if entry is None:
        return []
    key = f"mcp_servers.{_toml_key(fuse_name)}"
    out = ["-c", f"{key}.command={toml_str(entry['command'])}"]
    args = [str(a) for a in entry.get("args") or [] if isinstance(a, (str, int, float))]
    out += ["-c", f"{key}.args={toml_value(args)}"]
    env = {str(k): str(v) for k, v in (entry.get("env") or {}).items()
           if isinstance(k, str) and isinstance(v, (str, int, float)) and not isinstance(v, bool)}
    if env:
        out += ["-c", f"{key}.env={toml_value(env)}"]
    out += ["-c", f"{key}.env_vars={toml_value(list(_PROXY_ENV_NAMES))}"]
    raw_to = entry.get("timeoutSeconds")
    if isinstance(raw_to, (int, float)) and not isinstance(raw_to, bool) and raw_to > 0:
        out += ["-c", f"{key}.tool_timeout_sec={int(raw_to)}"]
    out += ["-c", f"{key}.startup_timeout_sec=60"]
    return out


def codex_version_tuple(text: Any) -> Optional[tuple[int, int, int]]:
    """`codex-cli 0.177.3` -> (0, 177, 3); None when no version is found."""
    m = re.search(r"(\d+)\.(\d+)\.(\d+)", str(text or ""))
    return (int(m.group(1)), int(m.group(2)), int(m.group(3))) if m else None


def project_trust_override(workspace_dir: Path) -> str:
    """`projects={ "<dir>" = { trust_level = "trusted" }, ... }` for the workspace (as given, resolved, and the
    lower-case form codex uses as its key on Windows): an in-memory trust entry, never written to disk."""
    keys: list[str] = []
    raw = str(workspace_dir)
    try:
        resolved = str(Path(workspace_dir).resolve())
    except OSError:
        resolved = raw
    git_root = None
    try:
        cur = Path(resolved)
        for cand in [cur, *cur.parents]:
            if (cand / ".git").exists():
                git_root = str(cand)
                break
    except OSError:
        git_root = None
    cands = [raw, resolved, resolved.lower() if os.name == "nt" else resolved]
    if git_root:  # codex keys project trust by the repository root when the directory is inside a git repo
        cands += [git_root, git_root.lower() if os.name == "nt" else git_root]
    for k in cands:
        if k and k not in keys:
            keys.append(k)
    body = ", ".join(f"{toml_str(k)} = {{ trust_level = {toml_str('trusted')} }}" for k in keys)
    return f"projects={{ {body} }}"


def build_codex_command(
    *,
    codex_argv: list[str],
    model: str,
    workspace_dir: Path,
    resume_thread_id: Optional[str],
    fuse_overrides: Iterable[str] = (),
    read_only: bool = False,
    bypass_sandbox: bool = True,
    omit_model_args: bool = False,
) -> list[str]:
    """`codex exec --json ... -` (new thread) or `codex exec resume --json ... <thread_id> -`; prompt on stdin.

    Isolation from the user's ~/.codex (shared ChatGPT login, never modified by this tool):
      --ignore-user-config  : do not load $CODEX_HOME/config.toml (user MCP servers, profiles, hook trust);
                              auth still comes from CODEX_HOME, so codex refreshes the one shared login in place.
      --disable hooks       : hook engine off (third-party hooks in ~/.codex/hooks.json never run).
      --ignore-rules        : no user/project execpolicy .rules files.
      --disable plugins/apps/remote_plugin : no ChatGPT-account connectors/plugins (they start remote MCP servers
                              such as connector apps; verified on real stderr that `--disable plugins` stops them).
      -c projects={<workspace> = trusted} : the workspace is trusted in-memory, so no codex build persists a
                              `[projects.'<dir>']` trust stanza into the user's config.toml (codex 0.153 did).
      -c shell_environment_policy.ignore_default_excludes=false : keep Codex's built-in *KEY*/*SECRET*/*TOKEN*
                              shell filtering active (we also scrub sensitive/cross-engine vars before spawn,
                              and do not force shell_environment_policy.inherit="all").
    ztc-fuse stays available through explicit `-c mcp_servers.<fuse>...` overrides.
    Sandbox policy:
      - `read_only=True`: ALWAYS enforces a read-only sandbox (never passes bypass even if `bypass_sandbox=True`),
        using `-s read-only` on `exec` and `-c sandbox_mode="read-only"` on `exec resume`, with `approval_policy="never"`.
      - `read_only=False`: uses `--dangerously-bypass-approvals-and-sandbox` when `bypass_sandbox=True` (default
        for write jobs that run SSH/artifact writes outside `workspace_dir`), or `workspace-write` + `approval_policy="never"`
        when `bypass_sandbox=False` (`ZTC_WF_CODEX_BYPASS_SANDBOX=0`).
    """
    if resume_thread_id is not None and not is_codex_thread_id(resume_thread_id):
        raise ValueError(f"refusing to resume codex thread with a non-UUID id: {resume_thread_id!r}")
    if not omit_model_args:
        if not codex_model_allowed(model):
            raise ValueError(f"codex model {model!r} is below the model floor (gpt-6.3-astra / gpt-6.2-sol, effort "
                             "high / xhigh)")
        base_model, effort = split_codex_model(model)
    else:
        base_model, effort = "", None
    cmd = list(codex_argv) + ["exec"]
    if resume_thread_id:
        cmd.append("resume")
    cmd += [
        "--json",
        "--skip-git-repo-check",
        "--ignore-user-config",
        "--ignore-rules",
        "--disable", "hooks",
        "--disable", "plugins",
        "--disable", "apps",
        "--disable", "remote_plugin",
    ]
    if read_only:
        if resume_thread_id:
            cmd += ["-c", f"sandbox_mode={toml_str('read-only')}"]
        else:
            cmd += ["-s", "read-only"]
        cmd += ["-c", f"approval_policy={toml_str('never')}"]
    elif bypass_sandbox:
        cmd.append("--dangerously-bypass-approvals-and-sandbox")
    else:
        if resume_thread_id:
            cmd += ["-c", f"sandbox_mode={toml_str('workspace-write')}"]
        else:
            cmd += ["-s", "workspace-write"]
        cmd += ["-c", f"approval_policy={toml_str('never')}"]
    if not omit_model_args:
        cmd += ["-m", base_model]
        if effort:
            cmd += ["-c", f"model_reasoning_effort={toml_str(effort)}"]
    cmd += [
        "-c", f"project_doc_fallback_filenames={toml_value(['GEMINI.md'])}",
        "-c", "shell_environment_policy.ignore_default_excludes=false",
        "-c", project_trust_override(workspace_dir),
    ]
    cmd += list(fuse_overrides)
    if resume_thread_id:
        cmd += [resume_thread_id, "-"]
    else:
        cmd += ["-C", str(workspace_dir), "-"]
    return cmd


def codex_extra_env(codex_argv: list[str]) -> dict[str, str]:
    """Environment the npm launcher would set when we start the native binary directly."""
    exe = Path(codex_argv[0]) if codex_argv else None
    if exe is None or exe.suffix.lower() != ".exe":
        return {}
    parts = [p.lower() for p in exe.parts]
    if "node_modules" not in parts:
        return {}
    try:
        idx = len(parts) - 1 - parts[::-1].index("codex")  # .../@openai/codex/...
        root = Path(*exe.parts[: idx + 1])
    except ValueError:
        return {}
    for cand in (root, ):
        if (cand / "package.json").is_file():
            return {"CODEX_MANAGED_BY_NPM": "1", "CODEX_MANAGED_PACKAGE_ROOT": str(cand)}
    return {"CODEX_MANAGED_BY_NPM": "1"}


# --------------------------------------------------------------------------------------------
# Probes (health check)
# --------------------------------------------------------------------------------------------

def _run_quick(cmd: list[str], timeout: float) -> tuple[Optional[int], str, str]:
    from .agy_runner import build_clean_worker_env
    from .engines import ENGINE_CODEX

    env = build_clean_worker_env(engine=ENGINE_CODEX)
    env = {k: v for k, v in env.items() if k.upper() not in CODEX_SCRUBBED_ENV_NAMES}
    try:
        proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                env=env, creationflags=_NO_WINDOW if os.name == "nt" else 0)
    except OSError as exc:
        return None, "", str(exc)
    try:
        out, err = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        kill_process_tree(proc.pid)
        try:
            proc.communicate(timeout=5)
        except Exception:  # noqa: BLE001
            pass
        return None, "", f"timeout after {timeout}s"
    return proc.returncode, out.decode("utf-8", "replace"), err.decode("utf-8", "replace")


def probe_codex_version(codex_argv: list[str], timeout: float = 15.0) -> tuple[bool, Optional[str], Optional[str]]:
    rc, out, err = _run_quick(list(codex_argv) + ["--version"], timeout)
    if rc == 0:
        return True, (out.strip() or None), None
    from .quota import redact_emails
    return False, None, redact_emails((err or out).strip())[-200:] or f"exit={rc}"


def parse_codex_login_status(text: str) -> dict[str, Any]:
    """`codex login status` -> {logged_in, method, plan}; never returns raw text (it may contain an email)."""
    low = " ".join(str(text or "").lower().split())
    if not low:
        return {"logged_in": None, "method": None, "plan": None}
    if "not logged in" in low or "logged out" in low:
        return {"logged_in": False, "method": None, "plan": None}
    logged = "logged in" in low
    method = None
    if "chatgpt" in low:
        method = "chatgpt"
    elif "api key" in low or "api-key" in low:
        method = "api_key"
    plan = None
    m = re.search(r"\b(plus|pro|team|business|enterprise|edu|free)\b(?:\s+plan)?", low)
    if m and logged:
        plan = m.group(1)
    return {"logged_in": logged if logged else None, "method": method, "plan": plan}


def probe_codex_login(codex_argv: list[str], timeout: float = 20.0) -> dict[str, Any]:
    rc, out, err = _run_quick(list(codex_argv) + ["login", "status"], timeout)
    res = parse_codex_login_status(f"{out}\n{err}")
    if rc is None:
        res["error"] = "codex login status could not run"
    return res


# --------------------------------------------------------------------------------------------
# Failure classification and report extraction
# --------------------------------------------------------------------------------------------

_CODEX_QUOTA_RE = re.compile(
    r"usage\s+limit|usage_limit|hit\s+your\s+usage|rate[\s_-]?limit|\b429\b|too\s+many\s+requests|"
    r"quota[\s_]exceeded|out\s+of\s+credits|spend\s+cap",
    re.IGNORECASE,
)
_CODEX_AUTH_RE = re.compile(
    r"not\s+logged\s+in|\b401\b|unauthori[sz]ed|could\s+not\s+be\s+refreshed|refresh\s+token|"
    r"log\s*in\s+again|sign\s+in\s+again|codex\s+login|invalid_grant|token_expired|authentication\s+required|"
    r"usage_not_included|not\s+included\s+in\s+your\s+plan",
    re.IGNORECASE,
)


_CODEX_MODEL_UNAVAILABLE_RE = re.compile(
    r"model_not_found|model_not_in_accessible_catalog|not\s+supported\s+when\s+using\s+codex\s+with\s+a\s+chatgpt",
    re.IGNORECASE,
)


def classify_codex_failure(text: str) -> Optional[tuple[JobStatus, str]]:
    """Classify codex error channels (turn.failed / error events / stderr; never tool outputs)."""
    from .quota import redact_emails

    scrubbed = redact_emails(text or "")
    if _CODEX_MODEL_UNAVAILABLE_RE.search(scrubbed):  # a request error, not quota/auth: retrying cannot help
        one = " ".join(scrubbed.split())
        return (JobStatus.FAILED,
                "The requested GPT model is not available to this ChatGPT account in Codex (model_not_found). "
                "Use a model listed by `codex debug models` / ZTC_WF_CODEX_MODELS. Detail: " + one[-300:])
    if _CODEX_AUTH_RE.search(scrubbed) and not re.search(r"usage\s+limit|hit\s+your\s+usage", scrubbed, re.I):
        return (JobStatus.AUTH_REQUIRED,
                "Codex CLI sign-in missing or expired (or the ChatGPT plan does not include Codex). The user must "
                "run `codex login` in a terminal, then retry (continue the job).")
    if _CODEX_QUOTA_RE.search(scrubbed):
        one = " ".join(scrubbed.split())
        return (JobStatus.QUOTA_EXCEEDED, f"ChatGPT/codex usage limit hit: {one[-400:]}")
    return None


def _report_candidates(text: str) -> list[dict[str, Any]]:
    dec = json.JSONDecoder()
    out: list[dict[str, Any]] = []
    i = text.find("{")
    while i != -1:
        try:
            obj, end = dec.raw_decode(text, i)
        except ValueError:
            i = text.find("{", i + 1)
            continue
        if isinstance(obj, dict):
            out.append(obj)
            i = text.find("{", end)
        else:
            i = text.find("{", i + 1)
    return out


def parse_codex_report(text: Optional[str]) -> Optional[dict[str, Any]]:
    """The final JSON report from a codex agent message: whole text, fenced block, or the LAST top-level object
    that looks like a report (has `outcome` and `summary`). None when no such object exists."""
    s = str(text or "").strip()
    if not s:
        return None
    try:
        whole = json.loads(s)
        if isinstance(whole, dict) and "outcome" in whole:
            return whole
    except ValueError:
        pass
    fenced = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", s, flags=re.S)
    for blk in reversed(fenced):
        try:
            obj = json.loads(blk)
        except ValueError:
            continue
        if isinstance(obj, dict) and "outcome" in obj:
            return obj
    cands = [c for c in _report_candidates(s) if "outcome" in c and isinstance(c.get("summary"), str)]
    return cands[-1] if cands else None


# --------------------------------------------------------------------------------------------
# Event translation
# --------------------------------------------------------------------------------------------

_SHELLS_PS = {"powershell", "powershell.exe", "pwsh", "pwsh.exe"}
_SHELLS_SH = {"bash", "bash.exe", "sh", "sh.exe", "zsh", "dash"}


def _split_windows_cmdline(raw: str) -> list[str]:
    """CommandLineToArgvW-style split: backslashes are literal except before a double quote."""
    toks: list[str] = []
    cur: list[str] = []
    in_q = False
    have = False
    i, n = 0, len(raw)
    while i < n:
        c = raw[i]
        if c == "\\":
            j = i
            while j < n and raw[j] == "\\":
                j += 1
            nb = j - i
            if j < n and raw[j] == '"':
                cur.append("\\" * (nb // 2))
                if nb % 2:
                    cur.append('"')
                    i = j + 1
                else:
                    i = j
                have = True
                continue
            cur.append("\\" * nb)
            have = True
            i = j
            continue
        if c == '"':
            in_q = not in_q
            have = True
        elif c in " \t" and not in_q:
            if have:
                toks.append("".join(cur))
                cur, have = [], False
        else:
            cur.append(c)
            have = True
        i += 1
    if have:
        toks.append("".join(cur))
    return toks


def unwrap_shell_command(command: Any) -> str:
    """`powershell -NoProfile -Command <script>` / `bash -lc <script>` / `cmd /c <script>` -> <script>."""
    raw = command if isinstance(command, str) else (" ".join(map(str, command)) if isinstance(command, list) else "")
    raw = raw.strip()
    if not raw:
        return ""
    def _exe(tokens: list[str]) -> str:
        return os.path.basename(tokens[0].replace("\\", "/")).lower() if tokens else ""

    known = _SHELLS_PS | _SHELLS_SH | {"cmd", "cmd.exe"}
    if isinstance(command, list):
        toks = [str(x) for x in command]
    else:
        # codex prints a POSIX-shell-quoted line ("C:\\...\\pwsh.exe" -Command 'script'): try that first; an
        # unquoted Windows path (backslashes would be dropped) falls back to Windows command-line splitting.
        toks = []
        # codex style (quoted exe and/or single-quoted script) -> POSIX; bare Windows paths -> Windows rules
        if raw[:1] in ("\"", "'") or "'" in raw or "\\" not in raw:
            try:
                toks = shlex.split(raw, posix=True)
            except ValueError:
                toks = []
        if _exe(toks) not in known:
            win = _split_windows_cmdline(raw)
            if _exe(win) in known:
                toks = win
            elif not toks:
                return raw
    if not toks:
        return raw
    exe = os.path.basename(toks[0].replace("\\", "/")).lower()
    if exe in _SHELLS_PS:
        for i, t in enumerate(toks[1:], start=1):
            tl = t.lower()
            if tl in ("-encodedcommand", "-enc", "-e", "-ec"):
                return raw
            if tl in ("-command", "-c") and i + 1 < len(toks):
                return " ".join(toks[i + 1:]) if len(toks) > i + 2 else toks[i + 1]
        return raw
    if exe in _SHELLS_SH:
        for i, t in enumerate(toks[1:], start=1):
            if re.fullmatch(r"-[a-z]*c[a-z]*", t) and i + 1 < len(toks):
                return toks[i + 1]
        return raw
    if exe in ("cmd", "cmd.exe"):
        for i, t in enumerate(toks[1:], start=1):
            if t.lower() in ("/c", "/k") and i + 1 < len(toks):
                return " ".join(toks[i + 1:])
    return raw


def _mcp_result_text(result: Any) -> str:
    if not isinstance(result, dict):
        return "" if result is None else (result if isinstance(result, str) else json.dumps(result, ensure_ascii=False))
    parts: list[str] = []
    for c in result.get("content") or []:
        if isinstance(c, dict) and isinstance(c.get("text"), str):
            parts.append(c["text"])
    if not parts and result.get("structured_content") is not None:
        parts.append(json.dumps(result["structured_content"], ensure_ascii=False))
    return "\n".join(parts)


class CodexEventTranslator:
    """Stateful translator for ONE codex process (one turn). Feed raw decoded JSON objects; get agy-shaped events.

    `init` is emitted lazily on the first item / turn.completed after `thread.started` ("delivered"): a turn that
    fails before any item never records a conversation id, so a pre-delivery quota error replays the prompt.
    """

    def __init__(
        self,
        *,
        requested_model: str,
        workspace_dir: Path,
        step_seq_start: int = 0,
        resume_thread_id: Optional[str] = None,
        usage_baselines: Optional[dict[str, dict[str, int]]] = None,
    ) -> None:
        self.requested_model = requested_model
        self.workspace_dir = Path(workspace_dir)
        self.thread_id: Optional[str] = resume_thread_id
        self.resumed = resume_thread_id is not None
        self.delivered = False
        self._init_emitted = False
        self._seq = int(step_seq_start)
        self._items: dict[str, int] = {}
        self.last_agent_text: Optional[str] = None
        self.result_emitted = False
        self.final_answer_text: str = ""
        self.errors: list[str] = []
        self.usage_baselines = usage_baselines if usage_baselines is not None else {}

    # -- helpers ---------------------------------------------------------------------------
    def _next_idx(self) -> int:
        idx = self._seq
        self._seq += 1
        return idx

    def _idx_for(self, item_id: Any) -> int:
        key = str(item_id) if item_id is not None else f"_anon{self._seq}"
        if key not in self._items:
            self._items[key] = self._next_idx()
        return self._items[key]

    def _maybe_init(self, out: list[dict[str, Any]]) -> None:
        self.delivered = True
        if self._init_emitted:
            return
        self._init_emitted = True
        out.append({
            "event": "init",
            "conversation_id": self.thread_id,
            "init": {"model": self.requested_model, "permission_mode": "always-proceed", "engine": "codex",
                     "resumed": self.resumed},
        })

    def _step(self, idx: int, state: str, stype: str, **extra: Any) -> dict[str, Any]:
        su: dict[str, Any] = {"step_index": idx, "state": state, "step_type": stype}
        if self.thread_id and self.delivered:  # an undelivered thread must not become the resume target
            su["conversation_id"] = self.thread_id
        su.update(extra)
        return {"event": "step_update", "engine": "codex", "step_update": su}

    def _abs(self, path: Any) -> str:
        p = str(path or "")
        if not p:
            return p
        pp = Path(p)
        return str(pp if pp.is_absolute() else (self.workspace_dir / pp))

    # -- main ------------------------------------------------------------------------------
    def feed(self, ev: dict[str, Any]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        et = ev.get("type")
        if et == "thread.started":
            tid = ev.get("thread_id")
            if isinstance(tid, str) and tid.strip():
                self.thread_id = tid.strip()
            return out
        if et == "turn.started":
            return out
        if et in ("item.started", "item.updated", "item.completed"):
            item = ev.get("item") if isinstance(ev.get("item"), dict) else {}
            self._maybe_init(out)
            self._translate_item(et, item, out)
            return out
        if et == "turn.completed":
            self._maybe_init(out)
            usage = ev.get("usage") if isinstance(ev.get("usage"), dict) else {}
            turn_usage, agy_usage = self._usage(usage)
            out.append(self._step(self._next_idx(), "DONE", "agent_response", usage=agy_usage))
            out.append({"event": "wf_usage", "engine": "codex", "conversation_id": self.thread_id,
                        "turn": turn_usage})
            final_text = self.final_answer_text or self.last_agent_text
            report = parse_codex_report(final_text)
            res: dict[str, Any] = {
                "conversation_id": self.thread_id,
                "status": "SUCCESS",
                "response": final_text or "",
                "usage": turn_usage,
                "engine": "codex",
            }
            if report is not None:
                res["structured_output"] = report
            out.append({"event": "result", "result": res})
            self.result_emitted = True
            return out
        if et == "turn.failed":
            err = ev.get("error") if isinstance(ev.get("error"), dict) else {}
            msg = str(err.get("message") or ev.get("message") or "codex turn failed")
            out.append(self._step(self._next_idx(), "ERROR", "agent_response", error={"message": msg}))
            res = {"status": "ERROR", "error": msg, "engine": "codex"}
            if self.delivered and self.thread_id:
                res["conversation_id"] = self.thread_id
            out.append({"event": "result", "result": res})
            self.result_emitted = True
            return out
        if et == "error":
            msg = str(ev.get("message") or "")
            if msg:
                self.errors.append(msg[:2000])
                del self.errors[:-20]
            out.append({"event": "wf_warning", "engine": "codex", "message": msg[:2000]})
            return out
        return out

    def finish(self) -> list[dict[str, Any]]:
        """Synthetic ERROR result when the process ended without turn.completed / turn.failed."""
        if self.result_emitted:
            return []
        self.result_emitted = True
        msg = " | ".join(self.errors[-3:]) if self.errors else ""
        res: dict[str, Any] = {"status": "ERROR", "error": msg or "codex exited without a turn result",
                               "engine": "codex", "synthetic": True}
        if self.delivered and self.thread_id:
            res["conversation_id"] = self.thread_id
        return [{"event": "result", "result": res}]

    def _usage(self, usage: dict[str, Any]) -> tuple[dict[str, int], dict[str, int]]:
        def _i(k: str) -> int:
            v = usage.get(k)
            return int(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0 else 0

        cur = {"input": _i("input_tokens"), "cached_input": _i("cached_input_tokens"),
               "cache_write_input": _i("cache_write_input_tokens"),
               "output": _i("output_tokens"), "reasoning_output": _i("reasoning_output_tokens")}
        turn = dict(cur)
        if not CODEX_USAGE_PER_TURN and self.thread_id:
            base = self.usage_baselines.get(self.thread_id) or {}
            if all(cur[k] >= int(base.get(k) or 0) for k in cur):
                turn = {k: cur[k] - int(base.get(k) or 0) for k in cur}
            self.usage_baselines[self.thread_id] = dict(cur)
        cached = min(turn["cached_input"], turn["input"])
        agy_usage = {"input_tokens": turn["input"] - cached, "cache_read_tokens": cached,
                     "output_tokens": turn["output"]}
        return turn, agy_usage

    def _translate_item(self, et: str, item: dict[str, Any], out: list[dict[str, Any]]) -> None:
        itype = item.get("type")
        iid = item.get("id")
        status = str(item.get("status") or "").lower()
        if itype == "agent_message":
            if et == "item.completed":
                text = str(item.get("text") or "")
                self.last_agent_text = text
                if str(item.get("phase") or "") == "final_answer":  # codex >= 0.177 marks the final message
                    self.final_answer_text = text
                out.append(self._step(self._idx_for(iid), "DONE", "agent_response", text_delta="\n" + text))
            return
        if itype in ("reasoning", "todo_list"):
            return
        if itype == "error":
            msg = str(item.get("message") or "")
            if msg:
                self.errors.append(msg[:2000])
                del self.errors[:-20]
            out.append({"event": "wf_warning", "engine": "codex", "message": msg[:2000]})
            return
        if itype == "command_execution":
            raw_cmd = item.get("command")
            params = {"CommandLine": unwrap_shell_command(raw_cmd)}
            raw_s = raw_cmd if isinstance(raw_cmd, str) else json.dumps(raw_cmd, ensure_ascii=False)
            if raw_s != params["CommandLine"]:
                params["RawCommand"] = raw_s
            idx = self._idx_for(iid)
            if et != "item.completed":
                out.append(self._step(idx, "ACTIVE", "tool", tool_name="run_command",
                                      tool_info={"name": "run_command", "parameters": params}))
                return
            code = item.get("exit_code")
            agg = str(item.get("aggregated_output") or "")
            if isinstance(code, int) and not isinstance(code, bool) and status != "declined":
                output = f"Command exited with code {code}.\n\nCommand output:\n{agg}"
                out.append(self._step(idx, "DONE", "tool", tool_name="run_command",
                                      tool_info={"name": "run_command", "parameters": params, "output": output}))
            else:
                reason = "declined" if status == "declined" else (agg.strip()[-400:] or f"command {status or 'failed'}")
                out.append(self._step(idx, "ERROR", "tool", tool_name="run_command",
                                      tool_info={"name": "run_command", "parameters": params,
                                                 "output": agg, "error": {"type": "TOOL_ERROR", "message": reason}}))
            return
        if itype == "file_change":
            changes = [c for c in (item.get("changes") or []) if isinstance(c, dict)]
            if et != "item.completed":
                return
            ok = status in ("completed", "")
            for ch in changes:
                kind = str(ch.get("kind") or "update").lower()
                targets = [(self._abs(ch.get("path")), kind)]
                if ch.get("move_path"):
                    targets = [(self._abs(ch.get("path")), "delete"), (self._abs(ch.get("move_path")), "add")]
                for path, k in targets:
                    name = "write_file" if k == "add" else "edit_file"
                    params = {"TargetFile": path, "Operation": k}
                    idx = self._next_idx()
                    info: dict[str, Any] = {"name": name, "parameters": params}
                    if ok:
                        out.append(self._step(idx, "DONE", "tool", tool_name=name, tool_info=info))
                    else:
                        info["error"] = {"type": "TOOL_ERROR", "message": f"file change {status}"}
                        out.append(self._step(idx, "ERROR", "tool", tool_name=name, tool_info=info))
            return
        if itype == "mcp_tool_call":
            params = {"ServerName": str(item.get("server") or ""), "ToolName": str(item.get("tool") or ""),
                      "Arguments": item.get("arguments")}
            idx = self._idx_for(iid)
            if et != "item.completed":
                out.append(self._step(idx, "ACTIVE", "tool", tool_name="call_mcp_tool",
                                      tool_info={"name": "call_mcp_tool", "parameters": params}))
                return
            err = item.get("error")
            info = {"name": "call_mcp_tool", "parameters": params, "output": _mcp_result_text(item.get("result"))}
            if (isinstance(err, dict) and err.get("message")) or status == "failed":
                info["error"] = {"type": "TOOL_ERROR",
                                 "message": str((err or {}).get("message") if isinstance(err, dict) else err or "failed")}
                out.append(self._step(idx, "ERROR", "tool", tool_name="call_mcp_tool", tool_info=info))
            else:
                out.append(self._step(idx, "DONE", "tool", tool_name="call_mcp_tool", tool_info=info))
            return
        if itype in ("web_search", "collab_tool_call"):
            name = "search_web" if itype == "web_search" else "collab_tool_call"
            params = {"Query": str(item.get("query") or "")} if itype == "web_search" else {
                "Detail": json.dumps({k: v for k, v in item.items() if k not in ("id", "type")}, ensure_ascii=False)[:300]}
            idx = self._idx_for(iid)
            state = "ACTIVE" if et != "item.completed" else ("ERROR" if status == "failed" else "DONE")
            out.append(self._step(idx, state, "tool", tool_name=name, tool_info={"name": name, "parameters": params}))
            return


# --------------------------------------------------------------------------------------------
# Turn input (stdin) and handover documents
# --------------------------------------------------------------------------------------------

CODEX_ENGINE_NOTES = (
    "## Engine notes (you are the OpenAI Codex engine of ztc-workfusion)\n"
    "- You run headless via `codex exec`: nobody can answer questions or approve anything; decide the safe option "
    "or list it under `needs_decision`.\n"
    "- Shell commands run in Windows PowerShell through your shell tool. Keep each command short-lived; start long "
    "work detached on the server (as the brief says) instead of waiting in the foreground.\n"
    "- Project rules: the workspace `GEMINI.md` (and `AGENTS.md` if present) apply to you exactly as to the Gemini "
    "engine. If `GEMINI.md` was not loaded into your context automatically, read it now.\n"
    "- Where the brief names the independent reviewer, it is the MCP server `ztc-fuse`, tool `delegate` "
    "(available only when the brief says the reviewer is not OFF).\n"
    "- User MCP servers (such as Keenable) are disabled in this isolated session; read shared skills directly from "
    "`~/.agents/skills/<name>/SKILL.md` (or `~/.gemini/config/skills/<name>/SKILL.md`) and use the `keenable` CLI "
    "from PowerShell for live web search / page fetch / X (`x.com`) scouting when on PATH.\n"
    "- If the brief enables GPU remote build offload (`gpu_build`), follow its `## GPU remote build backend` "
    "section (and read `~/.gemini/config/skills/gpu-remote-build/SKILL.md` when needed); always call the full "
    "`ztc-build` path on non-interactive SSH.\n"
)


def final_answer_rule(schema_path: Optional[Path]) -> str:
    where = f" in `{Path(schema_path).as_posix()}`" if schema_path else ""
    return (
        "## Final answer format (mandatory)\n"
        f"Your last message must be exactly ONE JSON object matching the report schema{where} "
        "(`outcome`, `summary` <= 600 chars, optional `details`, `changes`, `checks`, `numbers` with "
        "`source_file` + one locator, `server_jobs`, `artifacts`, `fuse_review`, `open_issues`, "
        "`needs_decision`; `park` when `outcome` is `parked`). No prose before or after it and no code fences."
    )


def extract_hard_rules(prompt_text: str) -> str:
    """The '## Hard rules ...' section of a job brief (repeated inline in every codex resume turn)."""
    m = re.search(r"^## Hard rules[^\n]*\n.*?(?=^## |\Z)", prompt_text or "", flags=re.S | re.M)
    return m.group(0).strip() if m else ""


def compose_codex_input(
    head: str,
    docs: Iterable[tuple[str, Path]] = (),
    *,
    schema_path: Optional[Path] = None,
    hard_rules: str = "",
    max_doc_chars: int = 200_000,
) -> str:
    """stdin text for a codex turn: pointer line, engine notes, the referenced documents INLINE (codex truncates
    long tool outputs, so a brief read with a shell command could lose its middle), hard rules, answer format."""
    parts = [head.strip(), "", CODEX_ENGINE_NOTES]
    for label, path in docs:
        try:
            text = Path(path).read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            text = f"(could not read {Path(path).as_posix()}: {exc}; read the file yourself)"
        if len(text) > max_doc_chars:
            text = text[:max_doc_chars] + f"\n…[cut; read the rest from {Path(path).as_posix()}]"
        parts += [f"=== BEGIN {label} (`{Path(path).as_posix()}`) ===", text.rstrip(), f"=== END {label} ===", ""]
    if hard_rules:
        parts += ["## Reminder: hard rules of this job (still in force)", hard_rules, ""]
    parts.append(final_answer_rule(schema_path))
    return "\n".join(parts) + "\n"


def build_handover_document(
    *,
    job_id: str,
    handover_num: int,
    from_engine: str,
    to_engine: str,
    to_model: str,
    prompt_file: Path,
    resumed: bool,
    reason: str,
    coordinator_message: Optional[str],
    facts: dict[str, Any],
) -> str:
    """Bounded factual summary handed to the engine taking over a job (no model-authored prose beyond the
    recorded last assistant text tail; everything else comes from the job's own records)."""
    from .quota import _clean_text

    lines = [
        f"# Engine handover #{handover_num} for job `{job_id}`: {from_engine} -> {to_engine} (`{to_model}`)",
        "",
        f"- Reason: {_clean_text(reason, 300)}",
        ("- You are RESUMING your own earlier conversation of this job; another engine worked on it since your "
         "last turn. The facts below cover what happened meanwhile."
         if resumed else
         "- You are a NEW engineer on this job. Another engine worked on it before; the facts below are taken from "
         "the job's records. Inspect the current state of files, processes and queue jobs before redoing anything."),
        f"- The original task brief (complete, with its hard rules) is `{prompt_file.as_posix()}`; it is included "
        "in full in this message when you start fresh. Its hard rules, write scope and GEMINI.md apply to you.",
        "",
    ]
    if coordinator_message and coordinator_message.strip():
        lines += ["## Coordinator instructions for this turn", "", coordinator_message.strip(), ""]
    undelivered = facts.get("undelivered")
    if isinstance(undelivered, dict) and undelivered.get("text"):
        lines += [f"## Instructions that never reached the previous engine (`{undelivered.get('file')}`)", "",
                  str(undelivered["text"]).strip()[:12000], ""]
    prev = facts.get("previous") or {}
    if prev:
        lines += ["## Previous attempts", ""]
        for p in prev if isinstance(prev, list) else [prev]:
            if not isinstance(p, dict):
                continue
            bits = [f"attempt {p.get('attempt')}", f"engine `{p.get('engine') or '?'}`", f"status `{p.get('status')}`"]
            if p.get("outcome"):
                bits.append(f"outcome `{p['outcome']}`")
            lines.append("- " + " | ".join(bits))
            for key in ("summary", "error"):
                if p.get(key):
                    lines.append(f"  - {key}: {_clean_text(p[key], 400)}")
            for key in ("open_issues", "needs_decision"):
                for x in (p.get(key) or [])[:6]:
                    lines.append(f"  - {key}: {_clean_text(x, 300)}")
        lines.append("")
    park = facts.get("park")
    if isinstance(park, dict) and park:
        lines += ["## Park / wait state when the handover happened", ""]
        for k, v in park.items():
            lines.append(f"- {k}: {_clean_text(json.dumps(v, ensure_ascii=False) if not isinstance(v, str) else v, 600)}")
        lines.append("")
    server_jobs = facts.get("server_jobs") or []
    if server_jobs:
        lines += ["## Remote work reported earlier (check its state; do not start it again)", ""]
        for sj in server_jobs[:20]:
            lines.append(f"- {_clean_text(json.dumps(sj, ensure_ascii=False), 300)}")
        lines.append("")
    launches = facts.get("launches") or []
    if launches:
        lines += ["## Commands that started long-lived work", ""]
        lines += [f"- `{_clean_text(x, 240)}`" for x in launches[-15:]]
        lines.append("")
    colab = facts.get("colab_runtimes") or []
    if colab:
        lines += ["## Colab runtimes owned by this job (LIVE ones keep running: do not stop or recreate them; "
                  "pull their results first)", ""]
        lines += [f"- {_clean_text(json.dumps(r, ensure_ascii=False), 300)}" for r in colab[:10]]
        lines.append("")
    cmds = facts.get("commands") or []
    if cmds:
        lines += ["## Last tool commands (most recent last; exit code when non-zero)", ""]
        for c in cmds[-15:]:
            if isinstance(c, dict):
                ex = f" -> exit {c['exit']}" if c.get("exit") not in (None, 0) else ""
                lines.append(f"- `{_clean_text(c.get('cmd'), 220)}`{ex}")
        lines.append("")
    writes = facts.get("writes") or []
    if writes:
        lines += ["## Files written by this job (most recent last)", ""]
        lines += [f"- `{w}`" for w in writes[-25:]]
        lines.append("")
    last_text = facts.get("last_text")
    if last_text:
        lines += ["## Last assistant text of the previous engine (tail, verbatim)", "",
                  "> " + _clean_text(last_text, 1200), ""]
    lines += [
        "## What to do",
        "- Inspect the real state first (files, processes, gq jobs, Colab runtimes) — the records above can be stale.",
        "- Then continue the task per the coordinator instructions and the original brief, and finish with the "
        "required JSON report.",
        "",
    ]
    return "\n".join(lines)
