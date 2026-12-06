"""Read-only re-verification of reported numbers directly against their source files.

Each item in ``report["numbers"]`` keeps its free-text ``source`` field (backward compatible) and may
optionally declare ``source_file`` (``"<host>:/abs/path"``, ``"<host>:~/path"``, or a local absolute
path) together with **exactly one** locator:

* ``json_key``: dot/bracket path for ``.json`` (e.g. ``metrics.ap50``, ``rows[3].val``,
  ``metrics["val/ap50"]``) and for ``.jsonl``/``.ndjson`` with a leading ``[N]`` (0-based non-empty
  record index) or ``last``.
* ``pattern``: regex with **exactly one** capturing group (first match wins, optional 1-based
  ``line`` restriction), bounded by length and static ReDoS checks plus POSIX timer guard.
* ``csv``: ``{"row": <0-based data row int | {"col": "<name>", "equals": "<value>"}>, "col": "<name>"}``
  (uses ``\\t`` for ``.tsv`` files, ``,`` otherwise).

Security invariants:
* Strictly read-only: files are opened read-only only after verifying they are regular files
  (``S_ISREG``) and within ``MAX_SOURCE_FILE_BYTES`` (20 MiB).
* Remote reads execute **one** ``ssh -o BatchMode=yes`` call per allowlisted host using a fixed
  read-only ``python3`` script passed via a temporary file on stdin (avoiding Windows anonymous-pipe
  deadlocks past 4 KiB). Agent-supplied paths, keys, patterns, and CSV selectors travel strictly as
  JSON data parsed by ``json.loads`` — never interpolated into shell arguments or Python source code.
"""

from __future__ import annotations

import csv as _csv
import io
import json
import os
import re
import signal
import stat
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, ROUND_HALF_EVEN, ROUND_HALF_UP, localcontext
from typing import Any, Callable, Iterable, Optional

from .process_utils import KillOnCloseJob, kill_process_tree

MAX_SOURCE_NUMBERS = 40
MAX_SOURCE_FILE_BYTES = 20 * 1024 * 1024  # 20 MiB
REMOTE_SOURCE_TIMEOUT_S = 30.0
REMOTE_CONNECT_TIMEOUT_S = 10
MAX_PATTERN_LEN = 300
REGEX_TIMEOUT_S = 2.0
MAX_JSON_KEY_LEN = 256
MAX_JSON_KEY_STEPS = 64
MAX_PATH_LEN = 1024
MAX_CSV_COL_LEN = 256
MAX_CSV_ROWS = 250_000
MAX_EXTRACTED_VALUE_LEN = 512
MAX_DISPLAY_LEN = 120
MAX_REASON_LEN = 180
MAX_QUANTIFIER_BOUND = 1000
MAX_OPTIONAL_QUANTIFIERS = 12
MAX_DOT_WILDCARDS = 2
MAX_REMOTE_STDOUT_BYTES = 1 * 1024 * 1024  # 1 MiB
MAX_REMOTE_STDERR_BYTES = 16 * 1024  # 16 KiB

_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_CTRL_RE = re.compile(r"[\x00-\x1f\x7f]")
_WIN_DRIVE_RE = re.compile(r"^[A-Za-z]:[/\\]")
_REMOTE_PATH_RE = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*):(/.*|~/.*)$")
_WIN_RESERVED_NAMES = frozenset(
    {"con", "prn", "aux", "nul"}
    | {f"com{i}" for i in range(1, 10)}
    | {f"lpt{i}" for i in range(1, 10)}
)
_LOCAL_HOST_ALIASES = frozenset({"local", "localhost"})

_NON_FINITE_RE = re.compile(r"^[+-]?(?:[sq]?nan|inf|infinity)%?$", re.IGNORECASE)
_THOUSANDS_RE = re.compile(r"^[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?$")
_PLAIN_NUM_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE]([+-]?\d+))?$")
_MAX_DECIMAL_EXP = 1000

_BEGIN_MARKER = "===WF_SRC_BEGIN==="
_END_MARKER = "===WF_SRC_END==="

# Pure-ASCII bootstrap: reads byte length line `n`, compiles `n` bytes of fixed code, then passes the
# remaining stdin bytes strictly through `json.loads` as `PAYLOAD`. No single quotes inside so POSIX
# `ssh host "python3 -c '...'"` works identically across sh/bash/zsh/dash.
REMOTE_BOOTSTRAP_PY = (
    'import json,sys;b=sys.stdin.buffer;n=int(b.readline());'
    'c=b.read(n);exec(compile(c,"<wf_src>","exec"),'
    '{"PAYLOAD":json.loads(b.read().decode("utf-8"))})'
)
REMOTE_SSH_COMMAND = f"python3 -c '{REMOTE_BOOTSTRAP_PY}'"

RemoteProbeFn = Callable[[str, list[dict[str, Any]], float], tuple[bool, dict[int, dict[str, Any]], Optional[str]]]


def _sanitize_text(raw: Any, limit: int = MAX_REASON_LEN) -> str:
    s = str(raw or "")
    s = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", " ", s)
    s = _CTRL_RE.sub(" ", s)
    s = " ".join(s.split())
    if len(s) > limit:
        return s[: max(1, limit - 1)] + "…"
    return s


# -------------------------------------------------------------------------------------- regex validation

class _RegexTimeoutError(Exception):
    pass


def _parse_brace_quantifier(pattern: str, pos: int) -> Optional[tuple[int, int, Optional[int]]]:
    """Parse `{m}`, `{m,}`, or `{m,n}` starting at `pos`. Returns `(end_pos, min_r, max_r)` or None."""
    m = re.match(r"\{(\d+)(?:,(\d*))?\}", pattern[pos:])
    if not m:
        return None
    min_r = int(m.group(1))
    g2 = m.group(2)
    if g2 is None:
        max_r: Optional[int] = min_r
    elif g2 == "":
        max_r = None
    else:
        max_r = int(g2)
    return pos + m.end(), min_r, max_r


def validate_regex_pattern(pattern: Any) -> tuple[Optional[re.Pattern[str]], Optional[str]]:
    """Validate an agent-supplied regex pattern for safety (ReDoS guard) and capture-group count.

    Returns ``(compiled, None)`` when valid, or ``(None, reason)`` when rejected.
    """
    if not isinstance(pattern, str) or not pattern:
        return None, "pattern must be a non-empty string"
    if len(pattern) > MAX_PATTERN_LEN:
        return None, f"pattern exceeds max length ({len(pattern)} > {MAX_PATTERN_LEN})"
    if "\x00" in pattern:
        return None, "pattern contains NUL byte"

    # Frame tracks state for each open `(` group (plus frame 0 for top-level):
    # [has_var_quant, has_alt, has_multi_repeat, is_lookaround]
    frames: list[list[bool]] = [[False, False, False, False]]
    last_atom: str = "none"  # "none" | "simple" | "dot" | "group"
    last_group_flags: tuple[bool, bool, bool] = (False, False, False)
    optional_count = 0
    dot_wildcards = 0
    has_dotall = False

    i = 0
    n = len(pattern)
    in_class = False
    class_start = -1

    while i < n:
        ch = pattern[i]
        if in_class:
            if ch == "\\":
                i += 2
                continue
            if ch == "]" and i > class_start:
                cls_body = pattern[class_start:i]
                is_broad = (
                    ("\\s" in cls_body and "\\S" in cls_body)
                    or ("\\d" in cls_body and "\\D" in cls_body)
                    or ("\\w" in cls_body and "\\W" in cls_body)
                )
                in_class = False
                last_atom = "dot" if is_broad else "simple"
            i += 1
            continue

        if ch == "\\":
            if i + 1 >= n:
                return None, "invalid regex: trailing backslash"
            nxt = pattern[i + 1]
            if nxt.isdigit() and nxt != "0":
                return None, "pattern disallows backreferences"
            if nxt in ("x", "u", "U", "N"):
                # Advance past standard escape prefix; re.compile validates exact syntax.
                step = {"x": 4, "u": 6, "U": 10}.get(nxt, 2)
                if nxt == "N" and i + 2 < n and pattern[i + 2] == "{":
                    end_brace = pattern.find("}", i + 3)
                    step = (end_brace - i + 1) if end_brace > 0 else 2
                i += step
            else:
                i += 2
            last_atom = "simple"
            continue

        if ch == "[":
            in_class = True
            class_start = i + 1
            if class_start < n and pattern[class_start] == "^":
                class_start += 1
            i += 1
            continue

        if ch == "(":
            is_lookaround = False
            if i + 1 < n and pattern[i + 1] == "?":
                if i + 2 >= n:
                    return None, "invalid regex: incomplete group"
                c2 = pattern[i + 2]
                if c2 == "#":
                    end_c = pattern.find(")", i + 3)
                    if end_c < 0:
                        return None, "invalid regex: unclosed comment group"
                    i = end_c + 1
                    continue
                if c2 == "(":
                    return None, "pattern disallows conditional groups"
                if c2 == "P":
                    if i + 3 < n and pattern[i + 3] == "=":
                        return None, "pattern disallows backreferences"
                    if i + 3 < n and pattern[i + 3] == "<":
                        end_nm = pattern.find(">", i + 4)
                        if end_nm < 0:
                            return None, "invalid regex: unclosed named group"
                        i = end_nm + 1
                    else:
                        return None, "invalid regex: malformed (?P...) group"
                elif c2 == ":":
                    i += 3
                elif c2 in ("=", "!"):
                    is_lookaround = True
                    i += 3
                elif c2 == "<" and i + 3 < n and pattern[i + 3] in ("=", "!"):
                    is_lookaround = True
                    i += 4
                elif c2 in ("a", "i", "L", "m", "s", "u", "x", "-"):
                    m_fl = re.match(r"\(\?([aiLmsux]*(?:-[imsx]+)?)([:)])", pattern[i:])
                    if not m_fl:
                        return None, "invalid regex: unsupported inline flags"
                    fl = m_fl.group(1)
                    if "L" in fl:
                        return None, "pattern disallows locale flag (?L)"
                    plus_fl = fl.split("-", 1)[0]
                    if "s" in plus_fl:
                        has_dotall = True
                    if m_fl.group(2) == ")":
                        i += m_fl.end()
                        continue
                    i += m_fl.end()
                else:
                    return None, "invalid regex: unsupported group extension"
            else:
                i += 1
            if len(frames) > 32:
                return None, "pattern nesting too deep"
            frames.append([False, False, False, is_lookaround])
            last_atom = "none"
            continue

        if ch == ")":
            if len(frames) <= 1:
                return None, "invalid regex: unmatched ')'"
            g_var, g_alt, g_multi, _ = frames.pop()
            # Propagate inner properties upward to enclosing group so `((a|aa))+` is caught.
            parent = frames[-1]
            parent[0] = parent[0] or g_var
            parent[1] = parent[1] or g_alt
            parent[2] = parent[2] or g_multi
            last_group_flags = (g_var, g_alt, g_multi)
            last_atom = "group"
            i += 1
            continue

        if ch == "|":
            frames[-1][1] = True
            last_atom = "none"
            i += 1
            continue

        if ch in ("*", "+", "?") or (ch == "{" and _parse_brace_quantifier(pattern, i) is not None):
            if ch == "*":
                min_r, max_r, end_q = 0, None, i + 1
            elif ch == "+":
                min_r, max_r, end_q = 1, None, i + 1
            elif ch == "?":
                min_r, max_r, end_q = 0, 1, i + 1
            else:
                parsed = _parse_brace_quantifier(pattern, i)
                assert parsed is not None
                end_q, min_r, max_r = parsed
                if min_r > MAX_QUANTIFIER_BOUND or (max_r is not None and max_r > MAX_QUANTIFIER_BOUND):
                    return None, f"pattern quantifier bound exceeds {MAX_QUANTIFIER_BOUND}"
                if max_r is not None and max_r < min_r:
                    return None, "invalid regex: min repeat greater than max repeat"

            # Consume optional lazy `?` or possessive `+` modifier (Python 3.11+ supports possessive).
            if end_q < n and pattern[end_q] in ("?", "+"):
                end_q += 1

            is_variable = max_r is None or max_r != min_r
            is_multi = max_r is None or max_r > 1
            if is_variable and max_r == 1 and min_r == 0:
                optional_count += 1
                if optional_count > MAX_OPTIONAL_QUANTIFIERS:
                    return None, "pattern has too many optional quantifiers (ReDoS guard)"

            if last_atom == "dot" and max_r is None:
                dot_wildcards += 1
                if dot_wildcards > MAX_DOT_WILDCARDS or (has_dotall and dot_wildcards > 1):
                    return None, "pattern has too many unbounded dot wildcards (ReDoS guard)"

            if last_atom == "group" and is_multi:
                g_var, g_alt, g_multi = last_group_flags
                if g_var or g_alt or g_multi:
                    return None, "pattern rejected: nested quantifier or repeated alternation (ReDoS guard)"

            if is_variable:
                frames[-1][0] = True
            if is_multi and last_atom == "group":
                frames[-1][2] = True
            last_atom = "none"
            i = end_q
            continue

        if ch == ".":
            last_atom = "dot"
        elif ch in ("^", "$"):
            last_atom = "none"
        else:
            last_atom = "simple"
        i += 1

    if in_class:
        return None, "invalid regex: unclosed character class"
    if len(frames) != 1:
        return None, "invalid regex: unclosed group"

    try:
        compiled = re.compile(pattern)
    except re.error as exc:
        return None, f"invalid regex: {_sanitize_text(exc, 120)}"

    if compiled.groups != 1:
        return None, f"pattern must have exactly 1 capturing group, found {compiled.groups}"
    return compiled, None


def _can_scan_line_by_line(pattern: str, flags: int) -> bool:
    if flags & re.DOTALL:
        return False
    for tok in ("\\n", "\\r", "\\s", "\\Z", "\\A", "[^"):
        if tok in pattern:
            return False
    return True


def _search_regex_with_timeout(
    compiled: re.Pattern[str], text: str, *, line_num: Optional[int], timeout_s: float = REGEX_TIMEOUT_S
) -> tuple[bool, Optional[str], Optional[str]]:
    """Return `(matched, group1_or_none, error_or_none)`."""
    if line_num is not None:
        lines = text.splitlines()
        if line_num < 1 or line_num > len(lines):
            return False, None, f"line {line_num} out of range (file has {len(lines)} lines)"
        target = lines[line_num - 1]
        scan_lines = False
    else:
        target = text
        scan_lines = _can_scan_line_by_line(compiled.pattern, compiled.flags)

    use_alarm = (
        hasattr(signal, "SIGALRM")
        and hasattr(signal, "setitimer")
        and threading.current_thread() is threading.main_thread()
        and timeout_s > 0
    )
    prev_handler = None
    prev_timer = (0.0, 0.0)

    def _on_alarm(_signum: int, _frame: Any) -> None:
        raise _RegexTimeoutError()

    try:
        if use_alarm:
            prev_handler = signal.signal(signal.SIGALRM, _on_alarm)
            prev_timer = signal.setitimer(signal.ITIMER_REAL, float(timeout_s))
        if scan_lines:
            deadline = time.monotonic() + float(timeout_s)
            for idx, ln in enumerate(target.splitlines()):
                if (idx & 1023) == 1023 and time.monotonic() > deadline:
                    return False, None, f"regex search timed out after {timeout_s:.1f}s"
                m = compiled.search(ln)
                if m is not None:
                    val = m.group(1)
                    if val is None:
                        return False, None, "regex capture group did not participate in match"
                    if len(val) > MAX_EXTRACTED_VALUE_LEN:
                        return False, None, f"matched value too long (>{MAX_EXTRACTED_VALUE_LEN} chars)"
                    return True, val, None
            return False, None, "pattern did not match"
        m = compiled.search(target)
        if m is None:
            return False, None, "pattern did not match"
        val = m.group(1)
        if val is None:
            return False, None, "regex capture group did not participate in match"
        if len(val) > MAX_EXTRACTED_VALUE_LEN:
            return False, None, f"matched value too long (>{MAX_EXTRACTED_VALUE_LEN} chars)"
        return True, val, None
    except _RegexTimeoutError:
        return False, None, f"regex search timed out after {timeout_s:.1f}s"
    finally:
        if use_alarm:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
            if prev_handler is not None:
                signal.signal(signal.SIGALRM, prev_handler)
            if prev_timer[0] > 0.0 or prev_timer[1] > 0.0:
                signal.setitimer(signal.ITIMER_REAL, prev_timer[0], prev_timer[1])


# -------------------------------------------------------------------------------------- json_key parser

JsonStep = tuple[str, Any]


def is_jsonl_path(path: str) -> bool:
    low = path.lower()
    return low.endswith(".jsonl") or low.endswith(".ndjson")


def parse_json_key_path(key: Any, *, is_jsonl: bool = False) -> tuple[Optional[list[JsonStep]], Optional[str]]:
    """Parse dot/bracket JSON path (and optional leading ``[N]`` or ``last`` for JSONL).

    Returns ``(steps, None)`` or ``(None, error_reason)``.
    """
    if not isinstance(key, str):
        return None, "json_key must be a string"
    s = key.strip()
    if not s:
        return None, "json_key must be non-empty"
    if len(s) > MAX_JSON_KEY_LEN:
        return None, f"json_key exceeds max length ({len(s)} > {MAX_JSON_KEY_LEN})"
    if _CTRL_RE.search(s):
        return None, "json_key contains control characters"

    steps: list[JsonStep] = []
    i = 0
    n = len(s)
    expect_segment = True

    while i < n:
        ch = s[i]
        if ch == ".":
            if expect_segment:
                return None, f"invalid json_key syntax near position {i}"
            i += 1
            if i >= n:
                return None, "json_key has trailing dot"
            if s[i] == "[":
                return None, f"invalid json_key syntax '.[' at position {i - 1}"
            expect_segment = True
            continue
        if ch == "[":
            i += 1
            if i >= n:
                return None, "json_key has unclosed '['"
            if s[i] in ('"', "'"):
                q = s[i]
                i += 1
                buf: list[str] = []
                closed = False
                while i < n:
                    c = s[i]
                    if c == "\\":
                        if i + 1 >= n:
                            return None, "json_key has dangling escape"
                        buf.append(s[i + 1])
                        i += 2
                        continue
                    if c == q:
                        i += 1
                        closed = True
                        break
                    buf.append(c)
                    i += 1
                if not closed or i >= n or s[i] != "]":
                    return None, "json_key has unclosed quoted bracket key"
                i += 1
                steps.append(("key", "".join(buf)))
            else:
                end = s.find("]", i)
                if end < 0:
                    return None, "json_key has unclosed '['"
                raw_idx = s[i:end].strip()
                if not raw_idx:
                    return None, "json_key has empty '[]'"
                if raw_idx.startswith("-") and raw_idx[1:].isdigit():
                    return None, "negative array index not supported in json_key (use 'last' for jsonl)"
                if not raw_idx.isdigit():
                    return None, f"invalid bracket index {raw_idx!r} in json_key"
                steps.append(("idx", int(raw_idx)))
                i = end + 1
            expect_segment = False
        else:
            if not expect_segment:
                return None, f"expected '.' or '[' at position {i} in json_key"
            start = i
            while i < n and s[i] not in (".", "[", "]"):
                i += 1
            if i == start:
                return None, f"invalid json_key character near position {i}"
            seg = s[start:i]
            steps.append(("key", seg))
            expect_segment = False

        if len(steps) > MAX_JSON_KEY_STEPS:
            return None, f"json_key exceeds max depth ({MAX_JSON_KEY_STEPS})"

    if not steps:
        return None, "json_key must be non-empty"

    if is_jsonl:
        first_kind, first_val = steps[0]
        if first_kind == "idx":
            steps[0] = ("line_idx", first_val)
        elif first_kind == "key" and first_val == "last":
            steps[0] = ("line_last", None)
        else:
            return None, "jsonl json_key must start with [N] or 'last'"
    return steps, None


def _walk_json_steps(obj: Any, steps: list[JsonStep]) -> tuple[bool, Optional[str], Optional[str]]:
    cur = obj
    for kind, arg in steps:
        if kind == "key":
            if not isinstance(cur, dict):
                return False, None, f"expected JSON object before key {arg!r}"
            if arg not in cur:
                return False, None, f"missing JSON key {arg!r}"
            cur = cur[arg]
        elif kind == "idx":
            if not isinstance(cur, list):
                return False, None, f"expected JSON array before [{arg}]"
            if arg < 0 or arg >= len(cur):
                return False, None, f"JSON index [{arg}] out of range (len={len(cur)})"
            cur = cur[arg]
        else:
            return False, None, f"invalid JSON step {kind!r}"
    if cur is None:
        return False, None, "JSON value is null"
    if isinstance(cur, bool):
        return False, None, "JSON value is boolean (not a number)"
    if isinstance(cur, (dict, list)):
        return False, None, f"JSON path resolved to {type(cur).__name__}, not a scalar"
    s = str(cur)
    if len(s) > MAX_EXTRACTED_VALUE_LEN:
        return False, None, f"JSON scalar too long (>{MAX_EXTRACTED_VALUE_LEN} chars)"
    return True, s, None


# -------------------------------------------------------------------------------------- numeric comparison

@dataclass(frozen=True)
class _ParsedNum:
    value: Decimal
    is_int: bool
    quant_exp: int
    has_percent: bool


def _parse_numeric(raw: str) -> Optional[_ParsedNum]:
    s = raw.strip()
    if not s or len(s) > 120 or "_" in s:
        return None
    has_percent = False
    if s.endswith("%"):
        has_percent = True
        s = s[:-1].strip()
        if not s or s.endswith("%"):
            return None
    if "," in s:
        if not _THOUSANDS_RE.match(s):
            return None
        clean = s.replace(",", "")
        sci_exp = 0
        mantissa = clean
    else:
        m = _PLAIN_NUM_RE.match(s)
        if not m:
            return None
        clean = s
        if m.group(1) is not None:
            try:
                sci_exp = int(m.group(1))
            except ValueError:
                return None
            if abs(sci_exp) > _MAX_DECIMAL_EXP:
                return None
            mantissa = re.split(r"[eE]", clean, maxsplit=1)[0]
        else:
            sci_exp = 0
            mantissa = clean

    try:
        val = Decimal(clean)
    except InvalidOperation:
        return None
    if not val.is_finite():
        return None

    has_dot = "." in mantissa
    frac_digits = len(mantissa.split(".", 1)[1]) if has_dot else 0
    if not has_dot and sci_exp >= 0:
        is_int = True
        quant_exp = 0
    else:
        is_int = False
        quant_exp = sci_exp - frac_digits
        if abs(quant_exp) > _MAX_DECIMAL_EXP:
            return None
    return _ParsedNum(value=val, is_int=is_int, quant_exp=quant_exp, has_percent=has_percent)


def _matches_reported_precision(src_val: Decimal, rep: _ParsedNum) -> bool:
    if rep.is_int:
        return src_val == rep.value
    src_digits = len(src_val.as_tuple().digits)
    rep_digits = len(rep.value.as_tuple().digits)
    src_exp = src_val.as_tuple().exponent
    exp_span = abs(rep.quant_exp) + (abs(src_exp) if isinstance(src_exp, int) else 0)
    prec = max(64, src_digits + rep_digits + exp_span + 16)
    with localcontext() as ctx:
        ctx.prec = min(prec, 5000)
        q = Decimal((0, (1,), rep.quant_exp))
        try:
            r_up = src_val.quantize(q, rounding=ROUND_HALF_UP)
            r_even = src_val.quantize(q, rounding=ROUND_HALF_EVEN)
        except InvalidOperation:
            return False
    return r_up == rep.value or r_even == rep.value


def _non_finite_kind(s: str) -> Optional[str]:
    low = s.strip().rstrip("%").strip().lower()
    if not _NON_FINITE_RE.match(s.strip()):
        return None
    if "nan" in low:
        return "nan"
    if low.startswith("-"):
        return "-inf"
    return "+inf"


def compare_number_values(reported: Any, source_raw: Any) -> tuple[str, str]:
    """Compare a reported value against the extracted source scalar.

    Returns ``(status, detail)`` with ``status`` in:
    ``"verified_on_source"``, ``"mismatch"``, ``"scale_mismatch"``, ``"unreadable"``.
    """
    if source_raw is None or isinstance(source_raw, (bool, dict, list)):
        return "unreadable", "source value is not a scalar"
    if reported is None or isinstance(reported, (bool, dict, list)):
        return "unreadable", "reported value is not a scalar"

    rep_s = str(reported).strip()
    src_s = str(source_raw).strip()
    if not rep_s:
        return "unreadable", "empty reported value"
    if not src_s:
        return "unreadable", "empty source value"

    # NaN / Inf are NEVER marked verified_on_source (even on identical spelling).
    rep_nf = _non_finite_kind(rep_s)
    src_nf = _non_finite_kind(src_s)
    if rep_nf is not None or src_nf is not None:
        if rep_nf == src_nf:
            return "unreadable", f"non-finite value ({src_s}) cannot be verified"
        return "mismatch", f"reported {rep_s} != source {src_s} (non-finite)"

    # Exact string equality after trimming.
    if rep_s == src_s:
        return "verified_on_source", "exact string match"

    rep_num = _parse_numeric(rep_s)
    src_num = _parse_numeric(src_s)
    if rep_num is None or src_num is None:
        return "mismatch", f"reported {rep_s!r} != source {src_s!r}"

    if _matches_reported_precision(src_num.value, rep_num):
        return "verified_on_source", "numeric match"

    # Check factor-of-100 percent vs fraction mismatch (never on zero values).
    if rep_num.value != 0 and src_num.value != 0:
        with localcontext() as ctx:
            ctx.prec = max(64, len(src_num.value.as_tuple().digits) + len(rep_num.value.as_tuple().digits) + 20)
            src_x100 = src_num.value * Decimal(100)
            src_d100 = src_num.value / Decimal(100)
        if _matches_reported_precision(src_x100, rep_num) or _matches_reported_precision(src_d100, rep_num):
            return "scale_mismatch", f"reported {rep_s} differs from source {src_s} by factor of 100"

    return "mismatch", f"reported {rep_s} != source {src_s}"


# -------------------------------------------------------------------------------------- path & spec parsing

def _has_dotdot(path: str) -> bool:
    return any(seg == ".." for seg in re.split(r"[/\\]", path))


def _is_unsafe_win_path(path: str) -> bool:
    # Reject ADS streams after drive prefix (`C:\foo:bar`) and reserved DOS device names.
    rest = path[2:]
    if ":" in rest:
        return True
    for seg in re.split(r"[/\\]", rest):
        if not seg:
            continue
        stem = seg.split(".", 1)[0].strip().lower()
        if stem in _WIN_RESERVED_NAMES:
            return True
    return False


def _parse_source_file(
    raw: Any, ssh_hosts: list[str]
) -> tuple[Optional[str], Optional[str], Optional[str]]:
    """Parse ``source_file`` into ``(where, path, error)`` where ``where`` is ``'local'`` or a canonical host."""
    if not isinstance(raw, str):
        return None, None, "source_file must be a string"
    s = raw.strip()
    if not s:
        return None, None, "source_file is empty"
    if len(s) > MAX_PATH_LEN:
        return None, None, f"source_file exceeds max length ({MAX_PATH_LEN})"
    if _CTRL_RE.search(s):
        return None, None, "source_file contains control characters"
    if s.startswith(("\\\\", "//")):
        return None, None, "UNC and double-slash paths are not allowed"

    # Windows absolute drive path (`C:/...` or `C:\...`)
    if _WIN_DRIVE_RE.match(s):
        if _has_dotdot(s):
            return None, None, "source_file must not contain '..' segments"
        if _is_unsafe_win_path(s):
            return None, None, "source_file targets a disallowed Windows device or stream"
        return "local", s, None

    # Optional `local:<win-drive>` prefix
    if s.lower().startswith("local:") and _WIN_DRIVE_RE.match(s[6:]):
        sub = s[6:]
        if _has_dotdot(sub) or _is_unsafe_win_path(sub):
            return None, None, "unsafe local Windows source_file"
        return "local", sub, None

    # `<host>:/abs/path` or `<host>:~/path`
    m = _REMOTE_PATH_RE.match(s)
    if m:
        host_raw, rpath = m.group(1), m.group(2)
        if rpath.startswith("//"):
            return None, None, "double-slash remote path is not allowed"
        if _has_dotdot(rpath):
            return None, None, "source_file must not contain '..' segments"
        if host_raw.lower() in _LOCAL_HOST_ALIASES:
            if os.name != "nt" and rpath.startswith("/"):
                return "local", rpath, None
            return None, None, f"invalid local path for this OS: {rpath[:100]}"
        canon = next(
            (h for h in ssh_hosts if h and not h.startswith("-") and h.lower() == host_raw.lower()),
            None,
        )
        if canon is None:
            return None, None, f"host '{host_raw}' is not in job ssh_hosts"
        return canon, rpath, None

    # Bare POSIX absolute path
    if s.startswith("/"):
        if _has_dotdot(s):
            return None, None, "source_file must not contain '..' segments"
        if os.name != "nt":
            return "local", s, None
        return None, None, "remote paths must include '<host>:/abs/path' (or use a local absolute path)"

    return None, None, "source_file must be '<host>:/abs/path' or a local absolute path"


def _validate_csv_spec(spec: Any) -> tuple[Optional[dict[str, Any]], Optional[str], str]:
    if not isinstance(spec, dict):
        return None, "csv locator must be an object", "csv"
    extra = set(spec.keys()) - {"row", "col"}
    if extra:
        return None, f"csv locator has unknown key(s): {', '.join(sorted(map(str, extra))[:4])}", "csv"
    if "row" not in spec or "col" not in spec:
        return None, "csv locator requires both 'row' and 'col'", "csv"
    col = spec["col"]
    if not isinstance(col, str) or not col or len(col) > MAX_CSV_COL_LEN or _CTRL_RE.search(col):
        return None, "csv.col must be a non-empty string without control characters", "csv"
    row = spec["row"]
    if isinstance(row, int) and not isinstance(row, bool):
        if row < 0:
            return None, "csv.row index must be >= 0", "csv"
        return {"row": row, "col": col}, None, f"csv:row={row},col={col}"
    if isinstance(row, dict):
        r_extra = set(row.keys()) - {"col", "equals"}
        if r_extra or "col" not in row or "equals" not in row:
            return None, "csv.row object must have exact keys 'col' and 'equals'", "csv"
        mcol = row["col"]
        meq = row["equals"]
        if not isinstance(mcol, str) or not mcol or len(mcol) > MAX_CSV_COL_LEN or _CTRL_RE.search(mcol):
            return None, "csv.row.col must be a non-empty string without control characters", "csv"
        if meq is None or isinstance(meq, (bool, dict, list)):
            return None, "csv.row.equals must be a string or number", "csv"
        meq_s = str(meq)
        if len(meq_s) > MAX_CSV_COL_LEN or "\x00" in meq_s:
            return None, "csv.row.equals is invalid or too long", "csv"
        norm = {"row": {"col": mcol, "equals": meq_s}, "col": col}
        return norm, None, f"csv:{mcol}={meq_s[:30]},col={col}"
    return None, "csv.row must be a 0-based integer or {'col': ..., 'equals': ...}", "csv"


# -------------------------------------------------------------------------------------- local extraction

def _read_regular_file_bounded(path: str, max_bytes: int = MAX_SOURCE_FILE_BYTES) -> tuple[Optional[bytes], Optional[str]]:
    """Open a regular file read-only and read at most ``max_bytes`` bytes without hanging on FIFOs."""
    if os.name != "nt":
        flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0)
        try:
            fd = os.open(path, flags)
        except FileNotFoundError:
            return None, "file not found"
        except PermissionError:
            return None, "permission denied"
        except OSError as exc:
            return None, f"open failed: {_sanitize_text(exc, 100)}"
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                return None, "not a regular file"
            if st.st_size > max_bytes:
                return None, f"file exceeds {max_bytes // (1024 * 1024)} MB limit ({st.st_size} bytes)"
            with os.fdopen(fd, "rb") as fh:
                fd = -1
                data = fh.read(max_bytes + 1)
        except OSError as exc:
            return None, f"read failed: {_sanitize_text(exc, 100)}"
        finally:
            if fd >= 0:
                try:
                    os.close(fd)
                except OSError:
                    pass
    else:
        try:
            st = os.stat(path)
        except FileNotFoundError:
            return None, "file not found"
        except PermissionError:
            return None, "permission denied"
        except OSError as exc:
            return None, f"stat failed: {_sanitize_text(exc, 100)}"
        if not stat.S_ISREG(st.st_mode):
            return None, "not a regular file"
        if st.st_size > max_bytes:
            return None, f"file exceeds {max_bytes // (1024 * 1024)} MB limit ({st.st_size} bytes)"
        try:
            with open(path, "rb") as fh:
                data = fh.read(max_bytes + 1)
        except OSError as exc:
            return None, f"read failed: {_sanitize_text(exc, 100)}"

    if len(data) > max_bytes:
        return None, f"file exceeds {max_bytes // (1024 * 1024)} MB limit"
    return data, None


def _extract_csv_value(text: str, delimiter: str, spec: dict[str, Any]) -> tuple[bool, Optional[str], Optional[str]]:
    reader = _csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    try:
        header = next(reader)
    except StopIteration:
        return False, None, "csv file is empty"
    except _csv.Error as exc:
        return False, None, f"csv parse error: {_sanitize_text(exc, 100)}"
    col = spec["col"]
    if col not in header:
        return False, None, f"csv column {col!r} not found"
    col_idx = header.index(col)
    row_spec = spec["row"]
    try:
        if isinstance(row_spec, int):
            for idx, r in enumerate(reader):
                if idx >= MAX_CSV_ROWS:
                    return False, None, f"csv exceeds max {MAX_CSV_ROWS} rows"
                if idx == row_spec:
                    if col_idx >= len(r):
                        return False, None, f"csv row {row_spec} missing column {col!r}"
                    val = r[col_idx]
                    if len(val) > MAX_EXTRACTED_VALUE_LEN:
                        return False, None, f"csv value too long (>{MAX_EXTRACTED_VALUE_LEN} chars)"
                    return True, val, None
            return False, None, f"csv row index {row_spec} out of range"
        mcol = row_spec["col"]
        meq = row_spec["equals"]
        if mcol not in header:
            return False, None, f"csv match column {mcol!r} not found"
        m_idx = header.index(mcol)
        for idx, r in enumerate(reader):
            if idx >= MAX_CSV_ROWS:
                return False, None, f"csv exceeds max {MAX_CSV_ROWS} rows"
            if m_idx < len(r) and r[m_idx] == meq:
                if col_idx >= len(r):
                    return False, None, f"matched csv row missing column {col!r}"
                val = r[col_idx]
                if len(val) > MAX_EXTRACTED_VALUE_LEN:
                    return False, None, f"csv value too long (>{MAX_EXTRACTED_VALUE_LEN} chars)"
                return True, val, None
        return False, None, f"no csv row matched {mcol!r} == {meq!r}"
    except _csv.Error as exc:
        return False, None, f"csv parse error: {_sanitize_text(exc, 100)}"


def _execute_local_queries(
    queries: list[dict[str, Any]], *, max_bytes: int = MAX_SOURCE_FILE_BYTES
) -> dict[int, dict[str, Any]]:
    """Read and extract local source files grouped by path (at most one file buffered in RAM)."""
    grouped: dict[str, list[dict[str, Any]]] = {}
    for q in queries:
        grouped.setdefault(q["path"], []).append(q)

    results: dict[int, dict[str, Any]] = {}
    for path, items in grouped.items():
        raw, err = _read_regular_file_bounded(path, max_bytes=max_bytes)
        if err is not None or raw is None:
            for q in items:
                results[q["id"]] = {"ok": False, "error": err or "read failed"}
            continue
        text_cache: Optional[str] = None
        text_bom_cache: Optional[str] = None
        json_loaded = False
        json_obj: Any = None
        json_err: Optional[str] = None
        jsonl_lines: Optional[list[str]] = None

        for q in items:
            qid = q["id"]
            kind = q["kind"]
            if kind == "json":
                if text_bom_cache is None:
                    text_bom_cache = raw.decode("utf-8-sig", errors="replace")
                if not json_loaded:
                    json_loaded = True
                    try:
                        json_obj = json.loads(
                            text_bom_cache,
                            parse_float=str,
                            parse_int=str,
                            parse_constant=str,
                        )
                    except (ValueError, RecursionError) as exc:
                        json_err = f"invalid JSON: {_sanitize_text(exc, 100)}"
                if json_err is not None:
                    results[qid] = {"ok": False, "error": json_err}
                    continue
                ok, val, kerr = _walk_json_steps(json_obj, q["steps"])
                results[qid] = {"ok": True, "value": val} if ok else {"ok": False, "error": kerr}
            elif kind == "jsonl":
                if text_bom_cache is None:
                    text_bom_cache = raw.decode("utf-8-sig", errors="replace")
                if jsonl_lines is None:
                    jsonl_lines = [ln for ln in text_bom_cache.splitlines() if ln.strip()]
                if not jsonl_lines:
                    results[qid] = {"ok": False, "error": "jsonl file has no records"}
                    continue
                first_kind, first_arg = q["steps"][0]
                if first_kind == "line_last":
                    line_txt = jsonl_lines[-1]
                else:
                    if first_arg < 0 or first_arg >= len(jsonl_lines):
                        results[qid] = {
                            "ok": False,
                            "error": f"jsonl record [{first_arg}] out of range (count={len(jsonl_lines)})",
                        }
                        continue
                    line_txt = jsonl_lines[first_arg]
                try:
                    rec = json.loads(
                        line_txt,
                        parse_float=str,
                        parse_int=str,
                        parse_constant=str,
                    )
                except (ValueError, RecursionError) as exc:
                    results[qid] = {"ok": False, "error": f"invalid JSONL record: {_sanitize_text(exc, 100)}"}
                    continue
                ok, val, kerr = _walk_json_steps(rec, q["steps"][1:])
                results[qid] = {"ok": True, "value": val} if ok else {"ok": False, "error": kerr}
            elif kind == "pattern":
                if text_cache is None:
                    text_cache = raw.decode("utf-8", errors="replace")
                ok, val, perr = _search_regex_with_timeout(
                    q["compiled"], text_cache, line_num=q.get("line"), timeout_s=REGEX_TIMEOUT_S
                )
                results[qid] = {"ok": True, "value": val} if ok else {"ok": False, "error": perr}
            elif kind == "csv":
                if text_bom_cache is None:
                    text_bom_cache = raw.decode("utf-8-sig", errors="replace")
                delim = "\t" if path.lower().endswith(".tsv") else ","
                ok, val, cerr = _extract_csv_value(text_bom_cache, delim, q["csv"])
                results[qid] = {"ok": True, "value": val} if ok else {"ok": False, "error": cerr}
            else:
                results[qid] = {"ok": False, "error": f"unknown locator kind {kind!r}"}
    return results


# -------------------------------------------------------------------------------------- remote execution

# Pure-ASCII, strictly read-only stdlib script sent via stdin to `python3`.
# Receives `PAYLOAD` exclusively via `json.loads(...)` from REMOTE_BOOTSTRAP_PY — zero interpolation.
_REMOTE_SCRIPT = r'''
import csv
import io
import json
import os
import re
import signal
import stat
import sys
import time

BEGIN = "===WF_SRC_BEGIN==="
END = "===WF_SRC_END==="
HARD_MAX_BYTES = 20 * 1024 * 1024
HARD_MAX_QUERIES = 40
HARD_MAX_PATTERN = 300
HARD_MAX_VAL = 512
HARD_MAX_CSV_ROWS = 250000
CTRL = re.compile(r"[\x00-\x1f\x7f]")


def clean(msg, lim=140):
    s = CTRL.sub(" ", str(msg or ""))
    s = " ".join(s.split())
    return s[:lim]


class RegexTimeout(Exception):
    pass


def read_regular(path, max_bytes):
    if not isinstance(path, str) or not path or len(path) > 1024 or CTRL.search(path):
        return None, "invalid path"
    if path.startswith("//"):
        return None, "double-slash path not allowed"
    if any(seg == ".." for seg in re.split(r"[/\\]", path)):
        return None, "path must not contain '..'"
    if path.startswith("~/"):
        real_path = os.path.join(os.path.expanduser("~"), path[2:])
    elif path.startswith("/"):
        real_path = path
    elif os.name == "nt" and re.match(r"^[A-Za-z]:[/\\]", path):
        real_path = path
    else:
        return None, "path must be absolute"

    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0)
    if os.name == "nt":
        try:
            st = os.stat(real_path)
        except FileNotFoundError:
            return None, "file not found"
        except PermissionError:
            return None, "permission denied"
        except OSError as exc:
            return None, "stat failed: " + clean(exc, 90)
        if not stat.S_ISREG(st.st_mode):
            return None, "not a regular file"
        if st.st_size > max_bytes:
            return None, "file exceeds %d MB limit (%d bytes)" % (max_bytes // (1024 * 1024), st.st_size)
        try:
            with open(real_path, "rb") as fh:
                data = fh.read(max_bytes + 1)
        except OSError as exc:
            return None, "read failed: " + clean(exc, 90)
    else:
        try:
            fd = os.open(real_path, flags)
        except FileNotFoundError:
            return None, "file not found"
        except PermissionError:
            return None, "permission denied"
        except OSError as exc:
            return None, "open failed: " + clean(exc, 90)
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                return None, "not a regular file"
            if st.st_size > max_bytes:
                return None, "file exceeds %d MB limit (%d bytes)" % (max_bytes // (1024 * 1024), st.st_size)
            with os.fdopen(fd, "rb") as fh:
                fd = -1
                data = fh.read(max_bytes + 1)
        except OSError as exc:
            return None, "read failed: " + clean(exc, 90)
        finally:
            if fd >= 0:
                try:
                    os.close(fd)
                except OSError:
                    pass
    if len(data) > max_bytes:
        return None, "file exceeds %d MB limit" % (max_bytes // (1024 * 1024))
    return data, None


def walk_json(obj, steps):
    cur = obj
    for st in steps:
        kind, arg = st[0], st[1]
        if kind == "key":
            if not isinstance(cur, dict):
                return False, None, "expected JSON object before key %r" % (arg,)
            if arg not in cur:
                return False, None, "missing JSON key %r" % (arg,)
            cur = cur[arg]
        elif kind == "idx":
            if not isinstance(cur, list):
                return False, None, "expected JSON array before [%s]" % (arg,)
            if not isinstance(arg, int) or isinstance(arg, bool) or arg < 0 or arg >= len(cur):
                return False, None, "JSON index [%s] out of range (len=%d)" % (arg, len(cur))
            cur = cur[arg]
        else:
            return False, None, "invalid JSON step"
    if cur is None:
        return False, None, "JSON value is null"
    if isinstance(cur, bool):
        return False, None, "JSON value is boolean (not a number)"
    if isinstance(cur, (dict, list)):
        return False, None, "JSON path resolved to %s, not a scalar" % (type(cur).__name__,)
    s = str(cur)
    if len(s) > HARD_MAX_VAL:
        return False, None, "JSON scalar too long (>%d chars)" % HARD_MAX_VAL
    return True, s, None


def run_regex(pat, text, line_num, regex_timeout):
    if not isinstance(pat, str) or not pat or len(pat) > HARD_MAX_PATTERN or "\x00" in pat:
        return False, None, "invalid pattern"
    try:
        comp = re.compile(pat)
    except re.error as exc:
        return False, None, "invalid regex: " + clean(exc, 90)
    if comp.groups != 1:
        return False, None, "pattern must have exactly 1 capturing group"
    if line_num is not None:
        lines = text.splitlines()
        if not isinstance(line_num, int) or isinstance(line_num, bool) or line_num < 1 or line_num > len(lines):
            return False, None, "line %s out of range (file has %d lines)" % (line_num, len(lines))
        target = lines[line_num - 1]
        scan_lines = False
    else:
        target = text
        scan_lines = (
            not (comp.flags & re.DOTALL)
            and not any(t in pat for t in ("\\n", "\\r", "\\s", "\\Z", "\\A", "[^"))
        )

    use_alarm = hasattr(signal, "SIGALRM") and hasattr(signal, "setitimer") and regex_timeout > 0
    prev_h = None

    def _alrm(_s, _f):
        raise RegexTimeout()

    try:
        if use_alarm:
            prev_h = signal.signal(signal.SIGALRM, _alrm)
            signal.setitimer(signal.ITIMER_REAL, float(regex_timeout))
        if scan_lines:
            deadline = time.monotonic() + float(regex_timeout)
            for idx, ln in enumerate(target.splitlines()):
                if (idx & 1023) == 1023 and time.monotonic() > deadline:
                    return False, None, "regex search timed out"
                m = comp.search(ln)
                if m is not None:
                    v = m.group(1)
                    if v is None:
                        return False, None, "regex capture group did not participate in match"
                    if len(v) > HARD_MAX_VAL:
                        return False, None, "matched value too long (>%d chars)" % HARD_MAX_VAL
                    return True, v, None
            return False, None, "pattern did not match"
        m = comp.search(target)
        if m is None:
            return False, None, "pattern did not match"
        v = m.group(1)
        if v is None:
            return False, None, "regex capture group did not participate in match"
        if len(v) > HARD_MAX_VAL:
            return False, None, "matched value too long (>%d chars)" % HARD_MAX_VAL
        return True, v, None
    except RegexTimeout:
        return False, None, "regex search timed out"
    finally:
        if use_alarm:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
            if prev_h is not None:
                signal.signal(signal.SIGALRM, prev_h)


def run_csv(text, delim, spec):
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delim)
    try:
        header = next(reader)
    except StopIteration:
        return False, None, "csv file is empty"
    except csv.Error as exc:
        return False, None, "csv parse error: " + clean(exc, 90)
    col = spec.get("col")
    if col not in header:
        return False, None, "csv column %r not found" % (col,)
    col_idx = header.index(col)
    row_spec = spec.get("row")
    try:
        if isinstance(row_spec, int) and not isinstance(row_spec, bool):
            for idx, r in enumerate(reader):
                if idx >= HARD_MAX_CSV_ROWS:
                    return False, None, "csv exceeds max %d rows" % HARD_MAX_CSV_ROWS
                if idx == row_spec:
                    if col_idx >= len(r):
                        return False, None, "csv row %d missing column %r" % (row_spec, col)
                    v = r[col_idx]
                    if len(v) > HARD_MAX_VAL:
                        return False, None, "csv value too long (>%d chars)" % HARD_MAX_VAL
                    return True, v, None
            return False, None, "csv row index %d out of range" % (row_spec,)
        if isinstance(row_spec, dict):
            mcol = row_spec.get("col")
            meq = str(row_spec.get("equals", ""))
            if mcol not in header:
                return False, None, "csv match column %r not found" % (mcol,)
            m_idx = header.index(mcol)
            for idx, r in enumerate(reader):
                if idx >= HARD_MAX_CSV_ROWS:
                    return False, None, "csv exceeds max %d rows" % HARD_MAX_CSV_ROWS
                if m_idx < len(r) and r[m_idx] == meq:
                    if col_idx >= len(r):
                        return False, None, "matched csv row missing column %r" % (col,)
                    v = r[col_idx]
                    if len(v) > HARD_MAX_VAL:
                        return False, None, "csv value too long (>%d chars)" % HARD_MAX_VAL
                    return True, v, None
            return False, None, "no csv row matched %r == %r" % (mcol, meq)
    except csv.Error as exc:
        return False, None, "csv parse error: " + clean(exc, 90)
    return False, None, "invalid csv row locator"


def main():
    payload = PAYLOAD if isinstance(PAYLOAD, dict) else {}
    max_bytes = min(HARD_MAX_BYTES, max(1, int(payload.get("max_bytes") or HARD_MAX_BYTES)))
    regex_timeout = min(5.0, max(0.1, float(payload.get("regex_timeout") or 2.0)))
    queries = list(payload.get("queries") or [])[:HARD_MAX_QUERIES]
    grouped = {}
    for q in queries:
        grouped.setdefault(q.get("path", ""), []).append(q)
    out = []
    for path, items in grouped.items():
        raw, err = read_regular(path, max_bytes)
        if err is not None or raw is None:
            for q in items:
                out.append({"id": q["id"], "ok": False, "error": err or "read failed"})
            continue
        txt = None
        txt_bom = None
        j_loaded = False
        j_obj = None
        j_err = None
        jl_lines = None
        for q in items:
            qid = q["id"]
            kind = q.get("kind")
            if kind == "json":
                if txt_bom is None:
                    txt_bom = raw.decode("utf-8-sig", errors="replace")
                if not j_loaded:
                    j_loaded = True
                    try:
                        j_obj = json.loads(txt_bom, parse_float=str, parse_int=str, parse_constant=str)
                    except (ValueError, RecursionError) as exc:
                        j_err = "invalid JSON: " + clean(exc, 90)
                if j_err is not None:
                    out.append({"id": qid, "ok": False, "error": j_err})
                    continue
                ok, val, kerr = walk_json(j_obj, q.get("steps") or [])
                out.append({"id": qid, "ok": True, "value": val} if ok else {"id": qid, "ok": False, "error": clean(kerr)})
            elif kind == "jsonl":
                if txt_bom is None:
                    txt_bom = raw.decode("utf-8-sig", errors="replace")
                if jl_lines is None:
                    jl_lines = [ln for ln in txt_bom.splitlines() if ln.strip()]
                if not jl_lines:
                    out.append({"id": qid, "ok": False, "error": "jsonl file has no records"})
                    continue
                steps = q.get("steps") or []
                if not steps:
                    out.append({"id": qid, "ok": False, "error": "empty jsonl steps"})
                    continue
                fk, fa = steps[0][0], steps[0][1]
                if fk == "line_last":
                    ltxt = jl_lines[-1]
                elif fk == "line_idx" and isinstance(fa, int) and not isinstance(fa, bool) and 0 <= fa < len(jl_lines):
                    ltxt = jl_lines[fa]
                else:
                    out.append({"id": qid, "ok": False, "error": "jsonl record [%s] out of range (count=%d)" % (fa, len(jl_lines))})
                    continue
                try:
                    rec = json.loads(ltxt, parse_float=str, parse_int=str, parse_constant=str)
                except (ValueError, RecursionError) as exc:
                    out.append({"id": qid, "ok": False, "error": "invalid JSONL record: " + clean(exc, 90)})
                    continue
                ok, val, kerr = walk_json(rec, steps[1:])
                out.append({"id": qid, "ok": True, "value": val} if ok else {"id": qid, "ok": False, "error": clean(kerr)})
            elif kind == "pattern":
                if txt is None:
                    txt = raw.decode("utf-8", errors="replace")
                ok, val, perr = run_regex(q.get("pattern"), txt, q.get("line"), regex_timeout)
                out.append({"id": qid, "ok": True, "value": val} if ok else {"id": qid, "ok": False, "error": clean(perr)})
            elif kind == "csv":
                if txt_bom is None:
                    txt_bom = raw.decode("utf-8-sig", errors="replace")
                delim = "\t" if str(path).lower().endswith(".tsv") else ","
                ok, val, cerr = run_csv(txt_bom, delim, q.get("csv") or {})
                out.append({"id": qid, "ok": True, "value": val} if ok else {"id": qid, "ok": False, "error": clean(cerr)})
            else:
                out.append({"id": qid, "ok": False, "error": "unknown locator kind"})
    sys.stdout.write("\n" + BEGIN + "\n")
    sys.stdout.write(json.dumps({"results": out}, ensure_ascii=True, allow_nan=False))
    sys.stdout.write("\n" + END + "\n")
    sys.stdout.flush()


main()
'''.lstrip().replace("\r\n", "\n")

assert _REMOTE_SCRIPT.isascii(), "_REMOTE_SCRIPT must remain pure ASCII"


def build_remote_stdin_bytes(
    queries: list[dict[str, Any]],
    *,
    max_bytes: int = MAX_SOURCE_FILE_BYTES,
    regex_timeout: float = REGEX_TIMEOUT_S,
) -> bytes:
    """Frame ``_REMOTE_SCRIPT`` and JSON ``queries`` for ``REMOTE_BOOTSTRAP_PY``.

    Agent-supplied data appears ONLY in the trailing JSON segment parsed by ``json.loads``.
    """
    code_bytes = _REMOTE_SCRIPT.encode("ascii")
    wire_queries: list[dict[str, Any]] = []
    for q in queries:
        item: dict[str, Any] = {"id": int(q["id"]), "path": str(q["path"]), "kind": str(q["kind"])}
        if q["kind"] in ("json", "jsonl"):
            item["steps"] = [[k, v] for k, v in q["steps"]]
        elif q["kind"] == "pattern":
            item["pattern"] = str(q["pattern"])
            if q.get("line") is not None:
                item["line"] = int(q["line"])
        elif q["kind"] == "csv":
            item["csv"] = q["csv"]
        wire_queries.append(item)
    data_bytes = json.dumps(
        {"max_bytes": int(max_bytes), "regex_timeout": float(regex_timeout), "queries": wire_queries},
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return f"{len(code_bytes)}\n".encode("ascii") + code_bytes + data_bytes


def _read_bounded_stream(stream: Any, max_bytes: int, dest: list[bytes], overflow_flag: list[bool]) -> None:
    buf = bytearray()
    try:
        while True:
            chunk = stream.read(16384)
            if not chunk:
                break
            if len(buf) < max_bytes:
                take = max_bytes - len(buf)
                buf.extend(chunk[:take])
                if len(chunk) > take:
                    overflow_flag[0] = True
            else:
                overflow_flag[0] = True
    except (OSError, ValueError):
        pass
    finally:
        dest.append(bytes(buf))
        try:
            stream.close()
        except OSError:
            pass


def _parse_remote_output(stdout: str, host: str) -> tuple[bool, dict[int, dict[str, Any]], Optional[str]]:
    in_body = False
    saw_end = False
    body_lines: list[str] = []
    for raw_ln in stdout.splitlines():
        ln = raw_ln.rstrip("\r")
        if ln == _BEGIN_MARKER:
            in_body = True
            body_lines = []
            continue
        if ln == _END_MARKER:
            if in_body:
                saw_end = True
                break
            continue
        if in_body:
            body_lines.append(ln)
    if not in_body or not saw_end:
        tail = _sanitize_text(stdout[-300:], 120)
        return False, {}, f"incomplete source probe output from {host}: {tail or '(empty)'}"
    try:
        parsed = json.loads("\n".join(body_lines))
    except ValueError as exc:
        return False, {}, f"malformed source probe JSON from {host}: {_sanitize_text(exc, 100)}"
    rows = parsed.get("results") if isinstance(parsed, dict) else None
    if not isinstance(rows, list):
        return False, {}, f"invalid source probe payload from {host}"
    out: dict[int, dict[str, Any]] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        qid = row.get("id")
        if not isinstance(qid, int) or isinstance(qid, bool):
            continue
        if row.get("ok") is True and isinstance(row.get("value"), str):
            val = row["value"]
            if len(val) > MAX_EXTRACTED_VALUE_LEN:
                out[qid] = {"ok": False, "error": f"extracted value too long (>{MAX_EXTRACTED_VALUE_LEN} chars)"}
            else:
                out[qid] = {"ok": True, "value": val}
        else:
            out[qid] = {"ok": False, "error": _sanitize_text(row.get("error") or "unreadable", MAX_REASON_LEN)}
    return True, out, None


def probe_remote_sources(
    host: str,
    queries: list[dict[str, Any]],
    timeout: float = REMOTE_SOURCE_TIMEOUT_S,
    *,
    max_bytes: int = MAX_SOURCE_FILE_BYTES,
    regex_timeout: float = REGEX_TIMEOUT_S,
    connect_timeout: int = REMOTE_CONNECT_TIMEOUT_S,
    ssh_cmd_override: Optional[list[str]] = None,
) -> tuple[bool, dict[int, dict[str, Any]], Optional[str]]:
    """Execute one read-only SSH call against ``host`` to resolve ``queries``.

    Never raises. Returns ``(ok, results_by_id, error_or_none)``.
    """
    if not host or str(host).strip().startswith("-") or str(host).strip().lower() in _LOCAL_HOST_ALIASES:
        return False, {}, f"invalid ssh host: {host!r}"
    if not queries:
        return True, {}, None

    payload = build_remote_stdin_bytes(queries, max_bytes=max_bytes, regex_timeout=regex_timeout)
    ct = max(1, int(min(connect_timeout, max(1.0, float(timeout)))))
    cmd = list(ssh_cmd_override) if ssh_cmd_override is not None else [
        "ssh",
        "-o", "BatchMode=yes",
        "-o", f"ConnectTimeout={ct}",
        "-o", "ServerAliveInterval=5",
        "-o", "ServerAliveCountMax=2",
        "--",
        host,
        REMOTE_SSH_COMMAND,
    ]
    job = KillOnCloseJob()
    proc: Optional[subprocess.Popen[bytes]] = None
    stdin_fh = None
    out_holder: list[bytes] = []
    err_holder: list[bytes] = []
    out_overflow = [False]
    err_overflow = [False]
    t_out: Optional[threading.Thread] = None
    t_err: Optional[threading.Thread] = None
    timed_out = False
    try:
        try:
            stdin_fh = tempfile.TemporaryFile(mode="w+b")
            stdin_fh.write(payload)
            stdin_fh.flush()
            stdin_fh.seek(0)
            proc = subprocess.Popen(
                cmd,
                stdin=stdin_fh,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                creationflags=_NO_WINDOW if os.name == "nt" else 0,
            )
        except OSError as exc:
            return False, {}, f"ssh launch failed for {host}: {_sanitize_text(exc, 120)}"
        job.assign(proc.pid)
        assert proc.stdout is not None and proc.stderr is not None
        t_out = threading.Thread(
            target=_read_bounded_stream,
            args=(proc.stdout, MAX_REMOTE_STDOUT_BYTES, out_holder, out_overflow),
            daemon=True,
        )
        t_err = threading.Thread(
            target=_read_bounded_stream,
            args=(proc.stderr, MAX_REMOTE_STDERR_BYTES, err_holder, err_overflow),
            daemon=True,
        )
        t_out.start()
        t_err.start()

        deadline = time.monotonic() + max(0.05, float(timeout))
        while True:
            if out_overflow[0]:
                job.terminate()
                kill_process_tree(proc.pid)
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                timed_out = True
                job.terminate()
                kill_process_tree(proc.pid)
                break
            try:
                proc.wait(timeout=min(0.25, remaining))
                break
            except subprocess.TimeoutExpired:
                continue
    finally:
        if proc is not None and proc.poll() is None:
            job.terminate()
            kill_process_tree(proc.pid)
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                pass
        job.close()
        if t_out is not None:
            t_out.join(timeout=2.0)
        if t_err is not None:
            t_err.join(timeout=2.0)
        if stdin_fh is not None:
            try:
                stdin_fh.close()
            except OSError:
                pass

    if timed_out:
        return False, {}, f"ssh {host} timed out after {timeout:.0f}s"
    if out_overflow[0]:
        return False, {}, f"ssh {host} output exceeded {MAX_REMOTE_STDOUT_BYTES // 1024} KiB limit"

    stdout_s = (out_holder[0] if out_holder else b"").decode("utf-8", errors="replace")
    stderr_s = (err_holder[0] if err_holder else b"").decode("utf-8", errors="replace")
    ok, parsed, err = _parse_remote_output(stdout_s, host)
    if ok:
        return True, parsed, None
    rc = proc.returncode if proc is not None else None
    if rc not in (0, None):
        err_tail = _sanitize_text(stderr_s[-240:], 120)
        if err_tail:
            return False, {}, f"ssh {host} failed (exit {rc}): {err_tail}"
        return False, {}, f"ssh {host} failed (exit {rc})"
    return False, {}, err


# -------------------------------------------------------------------------------------- main entry

def _short_file(path: str, limit: int = 80) -> str:
    s = _sanitize_text(path, 200)
    return s if len(s) <= limit else "…" + s[-(limit - 1):]


def _format_summary(records: list[dict[str, Any]]) -> str:
    counts = {
        "verified_on_source": 0,
        "mismatch": 0,
        "scale_mismatch": 0,
        "unreadable": 0,
        "not_checked": 0,
    }
    for r in records:
        st = r.get("status", "not_checked")
        if st in counts:
            counts[st] += 1
    labels = (
        ("verified_on_source", "verified"),
        ("mismatch", "mismatch"),
        ("scale_mismatch", "scale mismatch"),
        ("unreadable", "unreadable"),
        ("not_checked", "not checked"),
    )
    parts = [f"{counts[k]} {lbl}" for k, lbl in labels if counts[k] > 0]
    return ", ".join(parts) if parts else "0 numbers"


def recheck_numbers_on_source(
    numbers: list[dict[str, Any]],
    *,
    ssh_hosts: Iterable[str],
    remote: bool = True,
    remote_probe_fn: Optional[RemoteProbeFn] = None,
    max_numbers: int = MAX_SOURCE_NUMBERS,
    max_bytes: int = MAX_SOURCE_FILE_BYTES,
    host_timeout_s: float = REMOTE_SOURCE_TIMEOUT_S,
) -> tuple[list[dict[str, Any]], str, list[tuple[str, str]]]:
    """Re-read structured ``numbers[]`` entries at their declared source files.

    Returns ``(records, summary_string, flag_tuples)`` where ``flag_tuples`` contains
    ``(flag_code, flag_text)`` items using:
    * ``number_source_mismatch`` (blocking)
    * ``number_source_unreadable`` (info)
    * ``number_scale_mismatch`` (info)
    ``not_checked`` emits no flag.
    """
    if not numbers:
        return [], "", []

    hosts = [str(h) for h in ssh_hosts if h]
    if remote_probe_fn is not None:
        probe_fn = remote_probe_fn
    elif max_bytes == MAX_SOURCE_FILE_BYTES:
        probe_fn = lambda h, qs, t: probe_remote_sources(h, qs, t)  # noqa: E731
    else:
        probe_fn = lambda h, qs, t: probe_remote_sources(h, qs, t, max_bytes=max_bytes)  # noqa: E731

    records: list[Optional[dict[str, Any]]] = [None] * len(numbers)
    local_queries: list[dict[str, Any]] = []
    remote_queries: dict[str, list[dict[str, Any]]] = {}
    pending_meta: dict[int, tuple[str, Any, str, str]] = {}  # idx -> (name, raw_val, src_display, locator)
    structured_count = 0

    def _set_unreadable(idx: int, name: str, raw_val: Any, src_disp: str, loc: str, reason: str) -> None:
        rec: dict[str, Any] = {
            "index": idx,
            "name": name,
            "reported": _sanitize_text(raw_val, MAX_DISPLAY_LEN),
            "status": "unreadable",
            "reason": _sanitize_text(reason, MAX_REASON_LEN),
        }
        if src_disp:
            rec["source_file"] = _sanitize_text(src_disp, 200)
        if loc:
            rec["locator"] = _sanitize_text(loc, MAX_DISPLAY_LEN)
        records[idx] = rec

    for idx, n in enumerate(numbers):
        name = _sanitize_text(n.get("name") or "?", 40)
        raw_val = n.get("value")
        rep_disp = _sanitize_text("" if raw_val is None else raw_val, MAX_DISPLAY_LEN)

        sf_raw = n.get("source_file")
        has_sf = sf_raw is not None and (not isinstance(sf_raw, str) or bool(sf_raw.strip()))
        jk_raw = n.get("json_key")
        pat_raw = n.get("pattern")
        csv_raw = n.get("csv")
        line_raw = n.get("line")

        has_any_loc = (jk_raw is not None) or (pat_raw is not None) or (csv_raw is not None) or (line_raw is not None)
        if not has_sf and not has_any_loc:
            records[idx] = {
                "index": idx,
                "name": name,
                "reported": rep_disp,
                "status": "not_checked",
            }
            continue

        sf_disp = str(sf_raw).strip() if isinstance(sf_raw, str) else ""
        structured_count += 1
        if structured_count > max_numbers:
            _set_unreadable(
                idx, name, raw_val, sf_disp, "",
                f"exceeds max {max_numbers} source-checked numbers per job",
            )
            continue

        if not has_sf:
            _set_unreadable(idx, name, raw_val, "", "", "locator provided without source_file")
            continue

        present_locs = [
            lbl for lbl, v in (("json_key", jk_raw), ("pattern", pat_raw), ("csv", csv_raw)) if v is not None
        ]
        if len(present_locs) == 0:
            _set_unreadable(
                idx, name, raw_val, sf_disp, "",
                "source_file requires exactly one locator (json_key, pattern, or csv)",
            )
            continue
        if len(present_locs) > 1:
            _set_unreadable(
                idx, name, raw_val, sf_disp, ",".join(present_locs),
                f"multiple locators provided ({', '.join(present_locs)}); specify exactly one",
            )
            continue

        loc_type = present_locs[0]
        if line_raw is not None and loc_type != "pattern":
            _set_unreadable(idx, name, raw_val, sf_disp, loc_type, "line is only valid with pattern locator")
            continue

        where, norm_path, path_err = _parse_source_file(sf_raw, hosts)
        if path_err is not None or where is None or norm_path is None:
            _set_unreadable(idx, name, raw_val, sf_disp, loc_type, path_err or "invalid source_file")
            continue

        canon_disp = norm_path if where == "local" else f"{where}:{norm_path}"

        query: dict[str, Any]
        loc_disp: str
        if loc_type == "json_key":
            jsonl = is_jsonl_path(norm_path)
            steps, kerr = parse_json_key_path(jk_raw, is_jsonl=jsonl)
            loc_disp = f"json_key:{_sanitize_text(jk_raw, 100)}"
            if kerr is not None or steps is None:
                _set_unreadable(idx, name, raw_val, canon_disp, loc_disp, kerr or "invalid json_key")
                continue
            query = {"id": idx, "path": norm_path, "kind": "jsonl" if jsonl else "json", "steps": steps}
        elif loc_type == "pattern":
            line_num: Optional[int] = None
            if line_raw is not None:
                if isinstance(line_raw, bool) or not isinstance(line_raw, int) or line_raw < 1:
                    _set_unreadable(
                        idx, name, raw_val, canon_disp, "pattern",
                        "line must be a 1-based positive integer",
                    )
                    continue
                line_num = line_raw
            compiled, perr = validate_regex_pattern(pat_raw)
            loc_disp = f"pattern:line {line_num}" if line_num is not None else "pattern"
            if perr is not None or compiled is None:
                _set_unreadable(idx, name, raw_val, canon_disp, loc_disp, perr or "invalid pattern")
                continue
            query = {"id": idx, "path": norm_path, "kind": "pattern", "pattern": pat_raw, "compiled": compiled}
            if line_num is not None:
                query["line"] = line_num
        else:
            csv_norm, cerr, loc_disp = _validate_csv_spec(csv_raw)
            if cerr is not None or csv_norm is None:
                _set_unreadable(idx, name, raw_val, canon_disp, loc_disp, cerr or "invalid csv locator")
                continue
            query = {"id": idx, "path": norm_path, "kind": "csv", "csv": csv_norm}

        if where != "local" and not remote:
            _set_unreadable(idx, name, raw_val, canon_disp, loc_disp, "remote verification disabled")
            continue

        pending_meta[idx] = (name, raw_val, canon_disp, loc_disp)
        if where == "local":
            local_queries.append(query)
        else:
            remote_queries.setdefault(where, []).append(query)

    fetched: dict[int, dict[str, Any]] = {}
    if local_queries:
        fetched.update(_execute_local_queries(local_queries, max_bytes=max_bytes))

    for host, qs in remote_queries.items():
        try:
            ok, h_res, h_err = probe_fn(host, qs, host_timeout_s)
        except Exception as exc:  # noqa: BLE001 - verification must never raise
            ok, h_res, h_err = False, {}, f"remote probe failed on {host}: {type(exc).__name__}: {_sanitize_text(exc, 100)}"
        if not ok:
            for q in qs:
                fetched[q["id"]] = {"ok": False, "error": h_err or f"remote probe failed on {host}"}
        else:
            for q in qs:
                qid = q["id"]
                if qid in h_res:
                    fetched[qid] = h_res[qid]
                else:
                    fetched[qid] = {"ok": False, "error": f"missing probe result from {host}"}

    for idx, (name, raw_val, canon_disp, loc_disp) in pending_meta.items():
        res = fetched.get(idx) or {"ok": False, "error": "missing probe result"}
        if not res.get("ok"):
            _set_unreadable(idx, name, raw_val, canon_disp, loc_disp, str(res.get("error") or "unreadable"))
            continue
        src_val = res.get("value")
        status, detail = compare_number_values(raw_val, src_val)
        rec = {
            "index": idx,
            "name": name,
            "reported": _sanitize_text(raw_val, MAX_DISPLAY_LEN),
            "source_value": _sanitize_text(src_val, MAX_DISPLAY_LEN),
            "status": status,
            "source_file": _sanitize_text(canon_disp, 200),
            "locator": _sanitize_text(loc_disp, MAX_DISPLAY_LEN),
        }
        if status != "verified_on_source":
            rec["reason"] = _sanitize_text(detail, MAX_REASON_LEN)
        records[idx] = rec

    final_records = [r for r in records if r is not None]
    flags: list[tuple[str, str]] = []
    for rec in final_records:
        st = rec["status"]
        nm = rec["name"]
        sf = _short_file(rec.get("source_file") or "")
        loc_note = f" ({sf})" if sf else ""
        if st == "mismatch":
            rep_v = _sanitize_text(rec.get("reported"), 36)
            src_v = _sanitize_text(rec.get("source_value"), 36)
            flags.append((
                "number_source_mismatch",
                f"number source mismatch {nm}: reported {rep_v}, source {src_v}{loc_note}",
            ))
        elif st == "scale_mismatch":
            rep_v = _sanitize_text(rec.get("reported"), 36)
            src_v = _sanitize_text(rec.get("source_value"), 36)
            flags.append((
                "number_scale_mismatch",
                f"number scale mismatch {nm}: reported {rep_v}, source {src_v} (x100/100){loc_note}",
            ))
        elif st == "unreadable":
            reason = _sanitize_text(rec.get("reason") or "unreadable", 90)
            flags.append((
                "number_source_unreadable",
                f"number source unreadable {nm}: {reason}{loc_note}",
            ))

    summary = _format_summary(final_records)
    return final_records, summary, flags
