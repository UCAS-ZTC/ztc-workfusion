"""Single enforcement point for every use of the shared ChatGPT/codex account on this machine.

`ztc-wf codex-exec [--wait-sec N] -- <codex args>`  (also `python -m ztc_workfusion.codex_exec ...`)

1. Takes the machine-wide account lock (the same lock ztc-workfusion's codex jobs hold), so codex never runs
   twice at once on the account (the ChatGPT quota is small). While it waits it prints one line to stderr.
2. Enforces the model floor (`engines.CODEX_ALLOWED_BASES` x `CODEX_ALLOWED_EFFORTS`): no `-m` / effort -> the
   default `gpt-6.3-astra` with effort `xhigh`; an `-m` outside the floor, or an effort other than high/xhigh,
   is refused before codex starts.
3. Adds the worker isolation flags (user config/rules ignored, hooks and account connectors/plugins off, the
   working directory trusted in memory so nothing is written to the user's config.toml).
4. Runs the configured codex executable (`ZTC_WF_CODEX`) with stdin/stdout/stderr passed through, propagates its
   exit code, kills its process tree if the wrapper is terminated (Windows job object), and releases the lock on
   any exit (an OS-level lock dies with the process).

Account lock protocol (for other tools): open the lock file (default `%LOCALAPPDATA%/ztc-codex/account.lock`,
env `ZTC_WF_CODEX_ACCOUNT_LOCK`) in binary append mode, lock byte 0 exclusively (`msvcrt.locking(fd,
LK_NBLCK, 1)` after `seek(0)`, retried in a polling loop; `fcntl.flock(LOCK_EX)` on POSIX), keep the handle open
until the codex process has exited, then unlock and close. Optionally write a one-line JSON description of the
holder to `<lock>.owner` (shown to waiters; never required).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Optional

from .agy_runner import build_clean_worker_env
from .codex_runner import CODEX_SCRUBBED_ENV_NAMES, codex_extra_env, project_trust_override
from .engines import (CODEX_ALLOWED_BASES, CODEX_ALLOWED_EFFORTS, CODEX_EFFORTS, DEFAULT_CODEX_BASE,
                      DEFAULT_CODEX_EFFORT, split_codex_model)
from .fsutil import FileLock

EXIT_USAGE = 64  # refused before codex started (model floor, unsupported subcommand/flag)
EXIT_LOCK_TIMEOUT = 75  # the account lock was not free within --wait-sec
EXIT_NO_CODEX = 127  # no codex executable configured/found
EXIT_START_FAILED = 70  # codex could not be started safely (job object)
DEFAULT_WAIT_SEC = 3600.0

# `codex exec` options that take a value (so the scan never mistakes a value for the prompt).
_VALUE_OPTS = {"-c", "--config", "--enable", "--disable", "--env", "--remote", "--remote-auth-token-env", "-i",
               "--image", "-m", "--model", "--local-provider", "-p", "--profile", "-s", "--sandbox", "-C", "--cd",
               "--add-dir", "--thread-source", "--cyber-access-program", "--output-schema", "--color", "-o",
               "--output-last-message"}
# Options that would leave the account/model floor or write the user's codex home.
_REFUSED_OPTS = {"--oss", "--local-provider", "-p", "--profile", "--trust", "--dangerously-bypass-hook-trust",
                 "--cloud", "--remote", "--env", "--last"}
# `-c` roots that could leave the account/model floor, re-enable hooks/connectors, or replace the trust table.
_REFUSED_CONFIG_ROOTS = {"model_provider", "model_providers", "profile", "profiles", "features", "projects"}
_REFUSED_SUBCOMMANDS = {"fork", "review", "apply", "help"}
_PROTECTED_FEATURES = {"hooks", "plugins", "apps", "remote_plugin"}
ISOLATION_FEATURES: tuple[str, ...] = ("hooks", "plugins", "apps", "remote_plugin")


class CodexArgError(ValueError):
    """The codex arguments violate the model floor or the isolation rules."""


def account_lock_path() -> Path:
    raw = os.environ.get("ZTC_WF_CODEX_ACCOUNT_LOCK", "").strip()
    if raw:
        return Path(raw).expanduser()
    base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
    return Path(base) / "ztc-codex" / "account.lock"


def _owner_path(lock_path: Path) -> Path:
    return lock_path.with_name(lock_path.name + ".owner")


def write_lock_owner(lock_path: Path, info: dict[str, Any]) -> None:
    try:
        rec = {"pid": os.getpid(), "since": round(time.time(), 1), **info}
        _owner_path(lock_path).write_text(json.dumps(rec, ensure_ascii=False) + "\n", encoding="utf-8")
    except OSError:
        pass


def describe_lock_owner(lock_path: Path) -> str:
    try:
        rec = json.loads(_owner_path(lock_path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return "another process"
    if not isinstance(rec, dict):
        return "another process"
    who = str(rec.get("tool") or "a codex user")
    extra = f" job {rec['job_id']}" if rec.get("job_id") else ""
    pid = f" pid {rec['pid']}" if rec.get("pid") else ""
    return f"{who}{extra}{pid}"


def try_account_lock(lock_path: Path, owner: Optional[dict[str, Any]] = None) -> Optional[FileLock]:
    """Non-blocking attempt; returns the held lock or None."""
    lk = FileLock(lock_path)
    if lk.try_acquire():
        if owner:
            write_lock_owner(lock_path, owner)
        return lk
    return None


def acquire_account_lock(
    lock_path: Path,
    *,
    wait_sec: float,
    owner: Optional[dict[str, Any]] = None,
    on_wait: Optional[Callable[[str], None]] = None,
    poll: float = 0.5,
) -> Optional[FileLock]:
    """Poll for the lock up to `wait_sec` (<= 0: one try). `on_wait(holder)` is called once when it must wait."""
    deadline = time.monotonic() + max(0.0, float(wait_sec))
    announced = False
    while True:
        lk = try_account_lock(lock_path, owner)
        if lk is not None:
            return lk
        if not announced and on_wait is not None:
            on_wait(describe_lock_owner(lock_path))
            announced = True
        if time.monotonic() >= deadline:
            return None
        time.sleep(poll)


def _effort_from_value(raw: str) -> str:
    v = raw.strip()
    if len(v) >= 2 and v[0] == v[-1] and v[0] in "\"'":
        v = v[1:-1]
    return v.strip().lower()


def enforce_codex_args(args: list[str], *, cwd: Optional[str] = None) -> list[str]:
    """Validate `codex exec ...` args against the model floor and return them with the isolation flags added.

    Raises CodexArgError with a user-facing message when the call must not run."""
    if not args or args[0] != "exec":
        raise CodexArgError("only `codex exec ...` / `codex exec resume ...` calls are allowed through codex-exec")
    head = ["exec"]
    raw_rest = list(args[1:])
    if raw_rest[:1] == ["resume"]:
        head.append("resume")
        raw_rest = raw_rest[1:]

    # Canonical form: `--opt=v` / `-Xv` / `-X=v` -> `opt`, `v` (clap accepts all of them), so nothing slips past.
    short_value = {o for o in _VALUE_OPTS if len(o) == 2}
    rest: list[str] = []
    passthrough_tail: list[str] = []
    for j, tok in enumerate(raw_rest):
        if tok == "--":
            passthrough_tail = raw_rest[j:]
            break
        if tok.startswith("--") and "=" in tok:
            opt, _, val = tok.partition("=")
            rest += [opt, val] if opt in _VALUE_OPTS else [tok]
        elif tok.startswith("-") and not tok.startswith("--") and len(tok) > 2:
            opt, val = tok[:2], tok[2:]
            if opt not in short_value:
                raise CodexArgError(f"combined short options {tok!r} are not allowed through codex-exec")
            rest += [opt, val[1:] if val.startswith("=") else val]
        else:
            rest.append(tok)

    model_vals: list[tuple[int, str]] = []  # (index of the value in `rest`, value)
    efforts: list[str] = []
    approval_set = False
    sandbox_modes: list[str] = []
    ignore_default_excludes_set = False
    workdir: Optional[str] = None
    present: set[str] = set()
    disabled: set[str] = set()
    positionals = 0
    i = 0
    n = len(rest)
    while i < n:
        tok = rest[i]
        if tok in _REFUSED_OPTS or (tok.startswith("--") and tok.partition("=")[0] in _REFUSED_OPTS):
            raise CodexArgError(f"codex option {tok} is not allowed through codex-exec")
        if tok in _VALUE_OPTS:
            if i + 1 >= n:
                raise CodexArgError(f"codex option {tok} needs a value")
            val = rest[i + 1]
            if tok in ("-m", "--model"):
                model_vals.append((i + 1, val))
            elif tok in ("-c", "--config"):
                key, _, cval = val.partition("=")
                key = key.strip().strip("\"'")
                root = key.split(".", 1)[0].strip().strip("\"'")
                if root == "model":
                    raise CodexArgError("pass the model with -m (config override `model=` is not allowed)")
                if root in _REFUSED_CONFIG_ROOTS:
                    raise CodexArgError(f"config override {key} is not allowed through codex-exec")
                if key == "model_reasoning_effort":
                    efforts.append(_effort_from_value(cval))
                if key == "approval_policy":
                    approval_set = True
                if key == "sandbox_mode":
                    sandbox_modes.append(_effort_from_value(cval))
                if key == "shell_environment_policy.ignore_default_excludes":
                    ignore_default_excludes_set = True
            elif tok in ("-s", "--sandbox"):
                sandbox_modes.append(val.strip().lower())
            elif tok in ("-C", "--cd"):
                workdir = val
            elif tok == "--enable" and val.strip() in _PROTECTED_FEATURES:
                raise CodexArgError(f"--enable {val.strip()} is not allowed through codex-exec")
            elif tok == "--disable":
                disabled.add(val.strip())
            i += 2
            continue
        if tok.startswith("-") and tok != "-":
            present.add(tok)
        else:
            positionals += 1
            if positionals == 1 and head == ["exec"] and tok in _REFUSED_SUBCOMMANDS:
                raise CodexArgError(f"`codex exec {tok}` is not allowed through codex-exec")
        i += 1

    model_val = model_vals[-1][1] if model_vals else None
    effort = efforts[-1] if efforts else None
    for _, mv in model_vals[:-1]:  # every -m given must pass the floor, not only the last one
        b0, e0 = split_codex_model(mv)
        if b0 not in CODEX_ALLOWED_BASES or (e0 is not None and e0 not in CODEX_ALLOWED_EFFORTS):
            raise CodexArgError(f"model '{mv}' is below the floor")
    for e0 in efforts:
        if e0 not in CODEX_ALLOWED_EFFORTS:
            raise CodexArgError(f"reasoning effort '{e0}' is not allowed: use {' or '.join(CODEX_ALLOWED_EFFORTS)}")
    if model_val is None:
        base, m_effort = DEFAULT_CODEX_BASE, None
    else:
        base, m_effort = split_codex_model(model_val)
    if m_effort is not None and effort is not None and m_effort != effort:
        raise CodexArgError(f"model suffix effort '{m_effort}' contradicts model_reasoning_effort='{effort}'")
    eff = effort or m_effort or DEFAULT_CODEX_EFFORT
    if base not in CODEX_ALLOWED_BASES:
        raise CodexArgError(
            f"model '{model_val}' is below the floor: allowed models are {', '.join(CODEX_ALLOWED_BASES)} "
            f"with effort {'/'.join(CODEX_ALLOWED_EFFORTS)}")
    if eff not in CODEX_ALLOWED_EFFORTS:
        known = "" if eff in CODEX_EFFORTS else " (unknown effort)"
        raise CodexArgError(f"reasoning effort '{eff}'{known} is not allowed: use "
                            f"{' or '.join(CODEX_ALLOWED_EFFORTS)}")

    out_rest = list(rest) + passthrough_tail
    for idx, mv in model_vals:  # strip an effort suffix from -m (the effort goes into the config override)
        out_rest[idx] = split_codex_model(mv)[0]
    added: list[str] = []
    for flag in ("--skip-git-repo-check", "--ignore-user-config", "--ignore-rules"):
        if flag not in present:
            added.append(flag)
    for feat in ISOLATION_FEATURES:
        if feat not in disabled:
            added += ["--disable", feat]
    if model_val is None:
        added += ["-m", base]
    if effort is None:
        added += ["-c", f'model_reasoning_effort="{eff}"']
    if "--dangerously-bypass-approvals-and-sandbox" in present and "read-only" in sandbox_modes:
        raise CodexArgError("cannot combine --dangerously-bypass-approvals-and-sandbox with read-only sandbox")
    if not approval_set and "--dangerously-bypass-approvals-and-sandbox" not in present:
        added += ["-c", 'approval_policy="never"']  # non-interactive: never wait for a human approval
    if not ignore_default_excludes_set:
        added += ["-c", "shell_environment_policy.ignore_default_excludes=false"]
    trust_dir = workdir or cwd or os.getcwd()
    if head == ["exec", "resume"]:
        trust_dir = cwd or os.getcwd()
    added += ["-c", project_trust_override(Path(trust_dir))]
    return head + added + out_rest


def _resolve_codex_argv() -> Optional[list[str]]:
    from .config import load_local_env, resolve_default_codex_bin

    load_local_env()
    prefix = os.environ.get("ZTC_WF_CODEX_COMMAND_PREFIX_JSON", "").strip()  # tests: ["python", "fake_codex.py"]
    if prefix:
        try:
            val = json.loads(prefix)
            if isinstance(val, list) and val and all(isinstance(x, str) for x in val):
                return list(val)
        except ValueError:
            pass
    exe = resolve_default_codex_bin()
    if not exe:
        return None
    if exe.lower().endswith(".py"):
        return [sys.executable, exe]
    return [exe]


def run_codex_exec(argv: list[str]) -> int:
    wait_sec = DEFAULT_WAIT_SEC
    args = list(argv)
    while args and args[0] != "--":
        a = args.pop(0)
        if a == "--wait-sec":
            try:
                wait_sec = float(args.pop(0))
            except (ValueError, IndexError):
                sys.stderr.write("codex-exec: --wait-sec needs a number\n")
                return EXIT_USAGE
        elif a.startswith("--wait-sec="):
            try:
                wait_sec = float(a.split("=", 1)[1])
            except ValueError:
                sys.stderr.write("codex-exec: --wait-sec needs a number\n")
                return EXIT_USAGE
        elif a in ("-h", "--help"):
            sys.stdout.write(__doc__ or "")
            return 0
        elif a == "exec":  # forgiving: `codex-exec exec ...` without the `--` separator
            args.insert(0, a)
            break
        else:
            sys.stderr.write(f"codex-exec: unknown option {a!r} (usage: codex-exec [--wait-sec N] -- exec ...)\n")
            return EXIT_USAGE
    if args[:1] == ["--"]:
        args = args[1:]
    if args in (["--version"], ["-V"]):
        cx = _resolve_codex_argv()
        if not cx:
            sys.stderr.write("codex-exec: codex executable not found (set ZTC_WF_CODEX)\n")
            return EXIT_NO_CODEX
        return subprocess.call(cx + args)

    # Anti-recursion & engine-isolation guard (v1.7.0): refuse spawning Codex from inside an active
    # worker job, under a Codex host client, or when ZTC_WF_ALLOWED_ENGINES excludes "codex".
    if (os.environ.get("ZTC_WF_JOB_ID") or "").strip():
        sys.stderr.write(
            "codex-exec: refused (anti-recursion: cannot invoke codex-exec from inside an active "
            "ztc-workfusion worker process where ZTC_WF_JOB_ID is set)\n"
        )
        return EXIT_USAGE
    host_env = (os.environ.get("ZTC_WF_HOST_CLIENT") or "").strip().lower()
    if host_env in ("codex", "gpt"):
        sys.stderr.write(
            f"codex-exec: refused (anti-recursion: codex engine is disabled when ZTC_WF_HOST_CLIENT={host_env!r})\n"
        )
        return EXIT_USAGE
    allowed_env = os.environ.get("ZTC_WF_ALLOWED_ENGINES")
    if allowed_env is not None:
        allowed_set = {p.strip().lower() for p in allowed_env.split(",") if p.strip()}
        if "codex" not in allowed_set:
            sys.stderr.write(
                f"codex-exec: refused (engine 'codex' is not permitted by ZTC_WF_ALLOWED_ENGINES={allowed_env!r})\n"
            )
            return EXIT_USAGE

    try:
        full = enforce_codex_args(args, cwd=os.getcwd())
    except CodexArgError as exc:
        sys.stderr.write(f"codex-exec: refused: {exc}\n")
        return EXIT_USAGE
    codex_argv = _resolve_codex_argv()
    if not codex_argv:
        sys.stderr.write("codex-exec: codex executable not found (set ZTC_WF_CODEX to codex.exe)\n")
        return EXIT_NO_CODEX

    lock_path = account_lock_path()

    def _announce(holder: str) -> None:
        sys.stderr.write(f"codex-exec: waiting for the ChatGPT account lock (held by {holder}) ...\n")
        sys.stderr.flush()

    lk = acquire_account_lock(lock_path, wait_sec=wait_sec, owner={"tool": "codex-exec"}, on_wait=_announce)
    if lk is None:
        sys.stderr.write(f"codex-exec: the ChatGPT account lock was not free within {wait_sec:g} s; not started\n")
        return EXIT_LOCK_TIMEOUT
    job = None
    try:
        env = build_clean_worker_env(dict(os.environ), engine="codex")
        env = {k: v for k, v in env.items() if k.upper() not in CODEX_SCRUBBED_ENV_NAMES}
        env.update(codex_extra_env(codex_argv))
        kwargs: dict[str, Any] = {"env": env}
        if os.name == "nt":
            from .process_utils import KillOnCloseJob, resume_process

            job = KillOnCloseJob()
            kwargs["creationflags"] = 0x00000004  # CREATE_SUSPENDED until the child is inside the job
            proc = subprocess.Popen(codex_argv + full, **kwargs)
            try:
                started = job.assign(proc.pid) and resume_process(proc)
            except Exception:  # noqa: BLE001
                started = False
            if not started:  # never leave a suspended codex (holding the account) or one outside the job
                proc.kill()
                proc.wait()
                sys.stderr.write("codex-exec: could not start codex inside a Windows job object\n")
                return EXIT_START_FAILED
        else:  # pragma: no cover
            proc = subprocess.Popen(codex_argv + full, **kwargs)
        try:
            return int(proc.wait())
        except KeyboardInterrupt:
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
            return 130
    finally:
        if job is not None:
            job.close()  # kill-on-close: no codex child outlives the wrapper
        try:
            _owner_path(lock_path).unlink()
        except OSError:
            pass
        lk.release()


def main(argv: Optional[list[str]] = None) -> int:
    return run_codex_exec(list(sys.argv[1:] if argv is None else argv))


if __name__ == "__main__":
    sys.exit(main())
