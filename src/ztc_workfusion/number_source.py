"""Read-only re-verification of reported numbers directly against their source files.

Each item in ``report["numbers"]`` keeps its free-text ``source`` field (backward compatible) and may
optionally declare ``source_file`` (``"<host>:/abs/path"``, ``"<host>:~/path"``, or a local absolute
path) together with **exactly one** locator:

* ``json_key``: dot/bracket path for ``.json`` (e.g. ``metrics.ap50``, ``rows[3].val``,
  ``metrics["val/ap50"]``) and for ``.jsonl``/``.ndjson`` with a leading ``[N]`` (0-based non-empty
  record index, split strictly on ``\\n``) or ``last``.
* ``pattern``: single-line regex with **exactly one** capturing group (searched line-by-line split
  strictly on ``\\n``, first match wins; optional 1-based ``line`` restriction), validated via
  CPython's own regex parser AST plus hard subprocess timeout.
* ``csv``: ``{"row": <0-based data row int | {"col": "<name>", "equals": "<value>"}>, "col": "<name>"}``
  (uses ``\\t`` for ``.tsv`` files, ``,`` otherwise).

Security invariants:
* Strictly read-only: POSIX paths under ``/dev``, ``/proc``, and ``/sys`` (including via symlink) are
  denied; ``os.stat`` verifies ``S_ISREG`` and size BEFORE ``os.open`` (with ``O_NONBLOCK|O_NOCTTY``),
  followed by ``os.fstat`` against TOCTOU races and a bounded ``read(max_bytes + 1)``.
* Local ``source_file`` reads are confined to ``local_allowed_roots`` (workspace, artifacts, local
  ``write_scope``) when supplied by ``verify_report``, so untrusted agents cannot echo unrelated local
  files into verification records or flags.
* Both local and remote extractions execute the SAME pure-ASCII stdlib script in an isolated Python
  subprocess (``python3 -I -S``, ignoring cwd/``$HOME``, ``PYTHON*``, user site-packages, and
  ``usercustomize``) inside a Windows ``KillOnCloseJob`` with bounded stdout/stderr reader threads and
  a per-call random nonce framing streaming JSONL results (so one slow query cannot suppress earlier
  completed mismatches).
* Agent-supplied paths, keys, patterns, and CSV selectors travel strictly as ASCII-escaped JSON data
  parsed by ``json.loads`` — never interpolated into shell arguments or Python source code.
* Residual remote trust: a compromised remote account controlling ``.bashrc`` or ``PATH`` wrappers
  around ``python3`` (same trust model as remote ``md5sum``) can still alter command output.
"""

from __future__ import annotations

import json
import os
import re
import secrets
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, ROUND_HALF_EVEN, ROUND_HALF_UP, localcontext
from typing import Any, Callable, Iterable, Optional

from .process_utils import KillOnCloseJob, kill_process_tree

try:
    from re import _parser as _re_parser  # type: ignore[attr-defined]
except ImportError:  # pragma: no cover - Python < 3.11 fallback
    import sre_parse as _re_parser  # type: ignore[no-redef]

MAX_SOURCE_NUMBERS = 200
MAX_SOURCE_FILE_BYTES = 20 * 1024 * 1024  # 20 MiB
REMOTE_SOURCE_TIMEOUT_S = 30.0
LOCAL_SOURCE_TIMEOUT_S = 15.0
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
MAX_BROAD_WILDCARDS = 2
MAX_OVERLAP_UNBOUNDED_RUN = 2  # reject >= 3 consecutive overlapping unbounded repeats
MAX_UNREADABLE_DETAIL_FLAGS = 5
MAX_REMOTE_STDOUT_BYTES = 1 * 1024 * 1024  # 1 MiB
MAX_REMOTE_STDERR_BYTES = 16 * 1024  # 16 KiB

_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_CTRL_RE = re.compile(r"[\x00-\x1f\x7f]")
_SURROGATE_RE = re.compile(r"[\ud800-\udfff]")
_WIN_DRIVE_RE = re.compile(r"^[A-Za-z]:[/\\]")
_REMOTE_PATH_RE = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*):(/.*|~/.*)$")
_WIN_RESERVED_NAMES = frozenset(
    {"con", "prn", "aux", "nul", "conin$", "conout$"}
    | {f"com{i}" for i in range(1, 10)}
    | {f"lpt{i}" for i in range(1, 10)}
)
_LOCAL_HOST_ALIASES = frozenset({"local", "localhost"})
_DENIED_POSIX_PREFIXES = ("/dev", "/proc", "/sys")

_NON_FINITE_RE = re.compile(
    r"^[+-]?(?:"
    r"(?:[sq]?nan(?:\([0-9a-z_]+\))?)"
    r"|(?:inf(?:inity)?)"
    r"|(?:1\.#(?:inf|ind|[sq]?nan))"
    r"|∞"
    r")%?$",
    re.IGNORECASE,
)
_THOUSANDS_RE = re.compile(r"^[+-]?[0-9]{1,3}(?:,[0-9]{3})+(?:\.[0-9]+)?$")
_PLAIN_NUM_RE = re.compile(r"^[+-]?(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)(?:[eE]([+-]?[0-9]+))?$")
_MAX_DECIMAL_EXP = 1000
_ASCII_ALL = (1 << 128) - 1

# Pure-ASCII isolated bootstrap: reads byte length line `n`, compiles `n` bytes of fixed code, then
# passes the remaining stdin bytes strictly through `json.loads` as `PAYLOAD`. No single quotes inside
# so POSIX `ssh ... "python3 -I -S -c '...'"` works identically across sh/bash/zsh/dash.
REMOTE_BOOTSTRAP_PY = (
    'import json,sys;b=sys.stdin.buffer;n=int(b.readline());'
    'c=b.read(n);exec(compile(c,"<wf_src>","exec"),'
    '{"PAYLOAD":json.loads(b.read().decode("utf-8"))})'
)
# Probe standard python3 interpreters (handles servers where `python3` is a dangling symlink or only
# versioned `python3.X` / conda python3 exists in non-interactive SSH PATH).
_REMOTE_PY_CANDIDATES = (
    "python3",
    "python3.14", "python3.13", "python3.12", "python3.11",
    "python3.10", "python3.9", "python3.8",
    "/usr/local/bin/python3", "/usr/bin/python3",
    "/opt/conda/bin/python3",
    '"$HOME"/miniconda3/bin/python3',
    '"$HOME"/miniforge3/bin/python3',
    '"$HOME"/mambaforge/bin/python3',
    '"$HOME"/anaconda3/bin/python3',
)
REMOTE_SSH_COMMAND = (
    'py=""; for c in ' + " ".join(_REMOTE_PY_CANDIDATES) + '; do '
    'p="$(command -v "$c" 2>/dev/null || true)"; '
    'if [ -n "$p" ] && [ -f "$p" ] && [ -x "$p" ]; then py="$p"; break; fi; '
    'done; '
    '[ -n "$py" ] || { echo "python3 not found on remote host" >&2; exit 127; }; '
    f'exec "$py" -I -S -c \'{REMOTE_BOOTSTRAP_PY}\''
)

RemoteProbeFn = Callable[[str, list[dict[str, Any]], float], tuple[bool, dict[int, dict[str, Any]], Optional[str]]]


def _has_surrogate(s: str) -> bool:
    return bool(_SURROGATE_RE.search(s))


def _sanitize_text(raw: Any, limit: int = MAX_REASON_LEN) -> str:
    s = str(raw or "")
    s = _SURROGATE_RE.sub("?", s)
    s = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", " ", s)
    s = _CTRL_RE.sub(" ", s)
    s = " ".join(s.split())
    if len(s) > limit:
        return s[: max(1, limit - 1)] + "…"
    return s


# -------------------------------------------------------------------------------------- AST regex validation

_REPEAT_OPS = frozenset(
    op for name in ("MAX_REPEAT", "MIN_REPEAT", "POSSESSIVE_REPEAT")
    if (op := getattr(_re_parser, name, None)) is not None
)
_MAXREPEAT = getattr(_re_parser, "MAXREPEAT", (1 << 32) - 1)


def _cat_mask(cat: Any) -> int:
    name = str(cat)
    m = 0
    if name == "CATEGORY_DIGIT":
        for c in range(ord("0"), ord("9") + 1):
            m |= 1 << c
        return m
    if name == "CATEGORY_NOT_DIGIT":
        return _ASCII_ALL ^ _cat_mask("CATEGORY_DIGIT")
    if name == "CATEGORY_SPACE":
        for c in (9, 10, 11, 12, 13, 32):
            m |= 1 << c
        return m
    if name == "CATEGORY_NOT_SPACE":
        return _ASCII_ALL ^ _cat_mask("CATEGORY_SPACE")
    if name == "CATEGORY_WORD":
        for c in range(128):
            ch = chr(c)
            if ch.isalnum() or ch == "_":
                m |= 1 << c
        return m
    if name == "CATEGORY_NOT_WORD":
        return _ASCII_ALL ^ _cat_mask("CATEGORY_WORD")
    return _ASCII_ALL


def _in_mask_and_broad(items: Any) -> tuple[int, bool]:
    neg = False
    m = 0
    cats: set[str] = set()
    for op, av in items:
        on = str(op)
        if on == "NEGATE":
            neg = True
        elif on == "LITERAL":
            if 0 <= av < 128:
                m |= 1 << av
            else:
                m |= _ASCII_ALL
        elif on == "RANGE":
            lo, hi = av
            if hi < 128:
                for c in range(max(0, lo), hi + 1):
                    m |= 1 << c
            else:
                m = _ASCII_ALL
        elif on == "CATEGORY":
            cats.add(str(av))
            m |= _cat_mask(av)
        else:
            m = _ASCII_ALL
    if neg:
        m = _ASCII_ALL ^ m
    has_comp = (
        ("CATEGORY_SPACE" in cats and "CATEGORY_NOT_SPACE" in cats)
        or ("CATEGORY_DIGIT" in cats and "CATEGORY_NOT_DIGIT" in cats)
        or ("CATEGORY_WORD" in cats and "CATEGORY_NOT_WORD" in cats)
    )
    return (m or _ASCII_ALL), (neg or has_comp)


def _sub_ascii_mask(sub: Any) -> tuple[int, bool]:
    items = list(sub)
    if len(items) != 1:
        return _ASCII_ALL, False
    op, av = items[0]
    on = str(op)
    if on == "ANY":
        return _ASCII_ALL, True
    if on == "LITERAL":
        return ((1 << av) if 0 <= av < 128 else _ASCII_ALL), False
    if on == "NOT_LITERAL":
        return ((_ASCII_ALL ^ (1 << av)) if 0 <= av < 128 else _ASCII_ALL), True
    if on == "IN":
        return _in_mask_and_broad(av)
    if on == "SUBPATTERN":
        return _sub_ascii_mask(av[3])
    return _ASCII_ALL, False


def _inspect_ast(nodes: Any, *, depth: int, state: dict[str, int]) -> tuple[bool, bool, bool, Optional[str]]:
    """Walk `re._parser` AST.

    Returns ``(has_var_repeat, has_branch, has_group_multi, error_or_none)``.
    """
    if depth > 32:
        return False, False, False, "pattern nesting too deep"
    has_var = False
    has_branch = False
    has_group_multi = False
    prev_unb_mask = 0
    overlap_run = 0

    for op, av in nodes:
        on = str(op)
        if on in ("GROUPREF", "GROUPREF_EXISTS", "GROUPREF_IGNORE"):
            return False, False, False, "pattern disallows backreferences and conditionals"
        if on == "LITERAL" and av in (10, 13):
            return False, False, False, "pattern matches single lines; \\n/\\r not supported"
        if op in _REPEAT_OPS:
            min_r, max_r, sub = av
            unbounded = max_r == _MAXREPEAT
            if min_r > MAX_QUANTIFIER_BOUND or (not unbounded and max_r > MAX_QUANTIFIER_BOUND):
                return False, False, False, f"pattern quantifier bound exceeds {MAX_QUANTIFIER_BOUND}"
            iv, ib, ig, err = _inspect_ast(sub, depth=depth + 1, state=state)
            if err is not None:
                return False, False, False, err
            is_variable = unbounded or max_r != min_r
            is_multi = unbounded or max_r > 1
            if min_r == 0 and max_r == 1:
                state["opt"] += 1
                if state["opt"] > MAX_OPTIONAL_QUANTIFIERS:
                    return False, False, False, "pattern has too many optional quantifiers (ReDoS guard)"
            sub_items = list(sub)
            is_group_like = len(sub_items) != 1 or str(sub_items[0][0]) in (
                "SUBPATTERN", "BRANCH", "ASSERT", "ASSERT_NOT", "ATOMIC_GROUP",
            ) or sub_items[0][0] in _REPEAT_OPS
            direct_nested_repeat = len(sub_items) == 1 and sub_items[0][0] in _REPEAT_OPS
            if is_multi and (iv or ib or ig or direct_nested_repeat):
                return False, False, False, "pattern rejected: nested quantifier or repeated alternation (ReDoS guard)"
            if is_multi and any(
                it[0] in _REPEAT_OPS and (it[1][1] == _MAXREPEAT or it[1][1] > 16)
                for it in sub_items
            ):
                return False, False, False, "pattern rejected: large nested repetition (ReDoS guard)"
            if unbounded:
                mask, is_broad = _sub_ascii_mask(sub)
                if is_broad:
                    state["broad"] += 1
                    if state["broad"] > MAX_BROAD_WILDCARDS:
                        return False, False, False, "pattern has too many unbounded broad wildcards (ReDoS guard)"
                if prev_unb_mask and (prev_unb_mask & mask):
                    overlap_run += 1
                    if overlap_run > MAX_OVERLAP_UNBOUNDED_RUN:
                        return False, False, False, "pattern has stacked overlapping unbounded quantifiers (ReDoS guard)"
                    prev_unb_mask = prev_unb_mask | mask
                else:
                    overlap_run = 1
                    prev_unb_mask = mask
            else:
                prev_unb_mask = 0
                overlap_run = 0
            if is_variable or iv:
                has_var = True
            if ib:
                has_branch = True
            if (is_multi and is_group_like) or ig:
                has_group_multi = True
        elif on == "SUBPATTERN":
            sub_nodes = av[3]
            add_flags = av[1]
            if add_flags & re.VERBOSE:
                return False, False, False, "pattern disallows verbose flag (?x)"
            if add_flags & re.LOCALE:
                return False, False, False, "pattern disallows locale flag (?L)"
            if add_flags & re.DOTALL:
                return False, False, False, "pattern matches single lines; (?s) not supported"
            iv, ib, ig, err = _inspect_ast(sub_nodes, depth=depth + 1, state=state)
            if err is not None:
                return False, False, False, err
            has_var = has_var or iv
            has_branch = has_branch or ib
            has_group_multi = has_group_multi or ig
            sub_list = list(sub_nodes)
            if len(sub_list) == 1 and sub_list[0][0] in _REPEAT_OPS and sub_list[0][1][1] == _MAXREPEAT:
                mask, _ = _sub_ascii_mask(sub_list[0][1][2])
                if prev_unb_mask and (prev_unb_mask & mask):
                    overlap_run += 1
                    if overlap_run > MAX_OVERLAP_UNBOUNDED_RUN:
                        return False, False, False, "pattern has stacked overlapping unbounded quantifiers (ReDoS guard)"
                    prev_unb_mask = prev_unb_mask | mask
                else:
                    overlap_run = 1
                    prev_unb_mask = mask
            else:
                prev_unb_mask = 0
                overlap_run = 0
        elif on == "BRANCH":
            has_branch = True
            prev_unb_mask = 0
            overlap_run = 0
            for br in av[1]:
                iv, _, ig, err = _inspect_ast(br, depth=depth + 1, state=state)
                if err is not None:
                    return False, False, False, err
                has_var = has_var or iv
                has_group_multi = has_group_multi or ig
        elif on in ("ASSERT", "ASSERT_NOT"):
            prev_unb_mask = 0
            overlap_run = 0
            iv, ib, ig, err = _inspect_ast(av[1], depth=depth + 1, state=state)
            if err is not None:
                return False, False, False, err
            has_var = has_var or iv
            has_branch = has_branch or ib
            has_group_multi = has_group_multi or ig
        elif on == "ATOMIC_GROUP":
            prev_unb_mask = 0
            overlap_run = 0
            iv, ib, ig, err = _inspect_ast(av, depth=depth + 1, state=state)
            if err is not None:
                return False, False, False, err
            has_var = has_var or iv
            has_branch = has_branch or ib
            has_group_multi = has_group_multi or ig
        else:
            prev_unb_mask = 0
            overlap_run = 0
    return has_var, has_branch, has_group_multi, None


def validate_regex_pattern(pattern: Any) -> tuple[Optional[re.Pattern[str]], Optional[str]]:
    """Validate an agent-supplied regex pattern using CPython's own regex parser AST.

    Returns ``(compiled, None)`` when valid, or ``(None, reason)`` when rejected.
    """
    if not isinstance(pattern, str) or not pattern:
        return None, "pattern must be a non-empty string"
    if len(pattern) > MAX_PATTERN_LEN:
        return None, f"pattern exceeds max length ({len(pattern)} > {MAX_PATTERN_LEN})"
    if _has_surrogate(pattern):
        return None, "pattern contains invalid Unicode surrogate"
    if _CTRL_RE.search(pattern):
        return None, "pattern must not contain control characters or raw newlines"
    if "(?#" in pattern:
        return None, "pattern disallows inline (?#...) comments"

    try:
        parsed = _re_parser.parse(pattern)
    except (re.error, OverflowError, ValueError, RecursionError) as exc:
        return None, f"invalid regex: {_sanitize_text(exc, 120)}"

    flags = parsed.state.flags
    if flags & re.VERBOSE:
        return None, "pattern disallows verbose flag (?x)"
    if flags & re.LOCALE:
        return None, "pattern disallows locale flag (?L)"
    if flags & re.DOTALL:
        return None, "pattern matches single lines; (?s) not supported"

    state = {"opt": 0, "broad": 0}
    _, _, _, err = _inspect_ast(parsed, depth=0, state=state)
    if err is not None:
        return None, err

    try:
        compiled = re.compile(pattern)
    except (re.error, OverflowError, ValueError, RecursionError) as exc:
        return None, f"invalid regex: {_sanitize_text(exc, 120)}"

    if compiled.groups != 1:
        return None, f"pattern must have exactly 1 capturing group, found {compiled.groups}"
    return compiled, None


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
    if _has_surrogate(key):
        return None, "json_key contains invalid Unicode surrogate"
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
                if raw_idx.startswith("-") and raw_idx[1:].isascii() and raw_idx[1:].isdecimal():
                    return None, "negative array index not supported in json_key (use 'last' for jsonl)"
                if not (raw_idx.isascii() and raw_idx.isdecimal()):
                    return None, f"invalid bracket index {raw_idx!r} in json_key"
                if len(raw_idx) > 9:
                    return None, "bracket index too large in json_key"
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
            steps.append(("key", s[start:i]))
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


# -------------------------------------------------------------------------------------- numeric comparison

@dataclass(frozen=True)
class _ParsedNum:
    value: Decimal
    is_int: bool
    quant_exp: int


def _parse_numeric(raw: str) -> Optional[_ParsedNum]:
    s = raw.strip()
    if not s or len(s) > 120 or "_" in s or not s.isascii():
        return None
    if s.endswith("%"):
        s = s[:-1].strip()
        if not s or s.endswith("%"):
            return None
    has_exp = False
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
            has_exp = True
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

    unsigned_mant = mantissa.lstrip("+-")
    has_dot = "." in unsigned_mant
    frac_digits = len(unsigned_mant.split(".", 1)[1]) if has_dot else 0
    # Unnormalized scientific notation (`0.0e3`, `0.1e1`, `.5e2`) requires exact equality so it
    # cannot widen the rounding window (e.g. `0.0e3` matching `37` or `0.1e1` matching `0.8734`).
    unnormalized_sci = has_exp and (val == 0 or not unsigned_mant or unsigned_mant[0] not in "123456789")
    if unnormalized_sci or (not has_dot and sci_exp >= 0):
        is_int = True
        quant_exp = 0
    else:
        is_int = False
        quant_exp = sci_exp - frac_digits
        if abs(quant_exp) > _MAX_DECIMAL_EXP:
            return None
    return _ParsedNum(value=val, is_int=is_int, quant_exp=quant_exp)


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
    st = s.strip()
    if not _NON_FINITE_RE.match(st):
        return None
    low = st.rstrip("%").strip().lower()
    if "nan" in low or "#ind" in low:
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
    if _has_surrogate(rep_s) or _has_surrogate(src_s):
        return "unreadable", "value contains invalid Unicode surrogate"
    if not rep_s:
        return "unreadable", "empty reported value"
    if not src_s:
        return "unreadable", "empty source value"

    # NaN / Inf (including MSVC 1.#INF, -nan(ind), ∞) are NEVER marked verified_on_source.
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


def _is_denied_posix_path(path: str) -> bool:
    norm = path.rstrip("/") or "/"
    return any(norm == p or norm.startswith(p + "/") for p in _DENIED_POSIX_PREFIXES)


def _is_unsafe_win_path(path: str) -> bool:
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


def _under_local_roots(path: str, allowed_roots: list[str]) -> bool:
    try:
        real_target = os.path.normcase(os.path.realpath(path))
    except (OSError, ValueError):
        return False
    for root in allowed_roots:
        if not root:
            continue
        try:
            real_root = os.path.normcase(os.path.realpath(root))
        except (OSError, ValueError):
            continue
        if real_target == real_root or real_target.startswith(real_root.rstrip("\\/") + os.sep):
            return True
    return False


def _parse_source_file(
    raw: Any, ssh_hosts: list[str]
) -> tuple[Optional[str], Optional[str], Optional[str]]:
    """Parse ``source_file`` into ``(where, path, error)`` where ``where`` is ``'local'`` or a canonical host."""
    if not isinstance(raw, str):
        return None, None, "source_file must be a string"
    if _has_surrogate(raw):
        return None, None, "source_file contains invalid Unicode surrogate"
    s = raw.strip()
    if not s:
        return None, None, "source_file is empty"
    if len(s) > MAX_PATH_LEN:
        return None, None, f"source_file exceeds max length ({MAX_PATH_LEN})"
    if _CTRL_RE.search(s):
        return None, None, "source_file contains control characters"
    if s.startswith(("\\\\", "//")):
        return None, None, "UNC and double-slash paths are not allowed"

    if _WIN_DRIVE_RE.match(s):
        if _has_dotdot(s):
            return None, None, "source_file must not contain '..' segments"
        if _is_unsafe_win_path(s):
            return None, None, "source_file targets a disallowed Windows device or stream"
        return "local", s, None

    if s.lower().startswith("local:") and _WIN_DRIVE_RE.match(s[6:]):
        sub = s[6:]
        if _has_dotdot(sub) or _is_unsafe_win_path(sub):
            return None, None, "unsafe local Windows source_file"
        return "local", sub, None

    m = _REMOTE_PATH_RE.match(s)
    if m:
        host_raw, rpath = m.group(1), m.group(2)
        if rpath.startswith("//"):
            return None, None, "double-slash remote path is not allowed"
        if _has_dotdot(rpath):
            return None, None, "source_file must not contain '..' segments"
        if _is_denied_posix_path(rpath):
            return None, None, "disallowed virtual/device path"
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

    if s.startswith("/"):
        if _has_dotdot(s):
            return None, None, "source_file must not contain '..' segments"
        if _is_denied_posix_path(s):
            return None, None, "disallowed virtual/device path"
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
    if (
        not isinstance(col, str)
        or not col
        or len(col) > MAX_CSV_COL_LEN
        or _CTRL_RE.search(col)
        or _has_surrogate(col)
    ):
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
        if (
            not isinstance(mcol, str)
            or not mcol
            or len(mcol) > MAX_CSV_COL_LEN
            or _CTRL_RE.search(mcol)
            or _has_surrogate(mcol)
        ):
            return None, "csv.row.col must be a non-empty string without control characters", "csv"
        if meq is None or isinstance(meq, (bool, dict, list)):
            return None, "csv.row.equals must be a string or number", "csv"
        meq_s = str(meq)
        if len(meq_s) > MAX_CSV_COL_LEN or "\x00" in meq_s or _has_surrogate(meq_s):
            return None, "csv.row.equals is invalid or too long", "csv"
        norm = {"row": {"col": mcol, "equals": meq_s}, "col": col}
        return norm, None, f"csv:{mcol}={meq_s[:30]},col={col}"
    return None, "csv.row must be a 0-based integer or {'col': ..., 'equals': ...}", "csv"


# -------------------------------------------------------------------------------------- unified extractor script

# Pure-ASCII, strictly read-only stdlib script executed BOTH locally (in an isolated child process)
# and remotely (over one SSH call per host). Receives `PAYLOAD` solely via `json.loads(...)` from
# REMOTE_BOOTSTRAP_PY — zero string interpolation of agent data.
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

HARD_MAX_BYTES = 20 * 1024 * 1024
HARD_MAX_QUERIES = 200
HARD_MAX_PATTERN = 300
HARD_MAX_VAL = 512
HARD_MAX_CSV_ROWS = 250000
CTRL = re.compile(r"[\x00-\x1f\x7f]")
DENIED_POSIX = ("/dev", "/proc", "/sys")


def clean(msg, lim=140):
    s = CTRL.sub(" ", str(msg or ""))
    s = " ".join(s.split())
    return s[:lim]


def split_lf(text):
    if not text:
        return []
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    return [ln[:-1] if ln.endswith("\r") else ln for ln in lines]


def is_denied_posix(p):
    norm = p.rstrip("/") or "/"
    return any(norm == d or norm.startswith(d + "/") for d in DENIED_POSIX)


class RegexTimeout(Exception):
    pass


def read_regular(path, max_bytes):
    if not isinstance(path, str) or not path or len(path) > 1024 or CTRL.search(path):
        return None, "invalid path"
    if path.startswith(("//", "\\\\")):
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

    if os.name != "nt":
        if is_denied_posix(real_path):
            return None, "disallowed virtual/device path"
        try:
            resolved = os.path.realpath(real_path)
        except (OSError, UnicodeEncodeError, ValueError) as exc:
            return None, "path error: " + clean(exc, 90)
        if is_denied_posix(resolved):
            return None, "disallowed virtual/device path"

    # Stat BEFORE opening so FIFOs, serial ttys, and watchdogs are never touched.
    try:
        st0 = os.stat(real_path)
    except FileNotFoundError:
        return None, "file not found"
    except PermissionError:
        return None, "permission denied"
    except (OSError, UnicodeEncodeError, ValueError) as exc:
        return None, "stat failed: " + clean(exc, 90)
    if not stat.S_ISREG(st0.st_mode):
        return None, "not a regular file"
    if st0.st_size > max_bytes:
        return None, "file exceeds %d-byte limit (%d bytes)" % (max_bytes, st0.st_size)

    if os.name == "nt":
        try:
            with open(real_path, "rb") as fh:
                st1 = os.fstat(fh.fileno())
                if not stat.S_ISREG(st1.st_mode):
                    return None, "not a regular file"
                data = fh.read(max_bytes + 1)
        except (OSError, ValueError) as exc:
            return None, "read failed: " + clean(exc, 90)
    else:
        flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOCTTY", 0)
        try:
            fd = os.open(real_path, flags)
        except FileNotFoundError:
            return None, "file not found"
        except PermissionError:
            return None, "permission denied"
        except (OSError, UnicodeEncodeError, ValueError) as exc:
            return None, "open failed: " + clean(exc, 90)
        try:
            st1 = os.fstat(fd)
            if not stat.S_ISREG(st1.st_mode):
                return None, "not a regular file"
            if st1.st_size > max_bytes:
                return None, "file exceeds %d-byte limit (%d bytes)" % (max_bytes, st1.st_size)
            with os.fdopen(fd, "rb") as fh:
                fd = -1
                data = fh.read(max_bytes + 1)
        except (OSError, ValueError) as exc:
            return None, "read failed: " + clean(exc, 90)
        finally:
            if fd >= 0:
                try:
                    os.close(fd)
                except OSError:
                    pass
    if len(data) > max_bytes:
        return None, "file exceeds %d-byte limit" % max_bytes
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


def run_regex(pat, lines, line_num, timeout_s):
    if not isinstance(pat, str) or not pat or len(pat) > HARD_MAX_PATTERN or CTRL.search(pat):
        return False, None, "invalid pattern"
    try:
        comp = re.compile(pat)
    except (re.error, OverflowError, ValueError, RecursionError) as exc:
        return False, None, "invalid regex: " + clean(exc, 90)
    if comp.groups != 1:
        return False, None, "pattern must have exactly 1 capturing group"
    if line_num is not None:
        if not isinstance(line_num, int) or isinstance(line_num, bool) or line_num < 1 or line_num > len(lines):
            return False, None, "line %s out of range (file has %d lines)" % (line_num, len(lines))
        scan = (lines[line_num - 1],)
    else:
        scan = lines

    use_alarm = hasattr(signal, "SIGALRM") and hasattr(signal, "setitimer") and timeout_s > 0
    prev_h = None

    def _alrm(_s, _f):
        raise RegexTimeout()

    try:
        if use_alarm:
            prev_h = signal.signal(signal.SIGALRM, _alrm)
            signal.setitimer(signal.ITIMER_REAL, float(timeout_s))
        deadline = time.monotonic() + float(timeout_s)
        for idx, ln in enumerate(scan):
            if (idx & 255) == 255 and time.monotonic() > deadline:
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
    except RegexTimeout:
        return False, None, "regex search timed out"
    finally:
        if use_alarm:
            while True:
                try:
                    signal.signal(signal.SIGALRM, signal.SIG_IGN)
                    signal.setitimer(signal.ITIMER_REAL, 0.0)
                    if prev_h is not None:
                        signal.signal(signal.SIGALRM, prev_h)
                    break
                except RegexTimeout:
                    continue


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


def emit(row):
    sys.stdout.write(json.dumps(row, ensure_ascii=True, allow_nan=False) + "\n")
    sys.stdout.flush()


def main():
    payload = PAYLOAD if isinstance(PAYLOAD, dict) else {}
    nonce = str(payload.get("nonce") or "")
    if not re.fullmatch(r"[0-9a-f]{16,64}", nonce):
        nonce = "invalid"
    max_bytes = min(HARD_MAX_BYTES, max(1, int(payload.get("max_bytes") or HARD_MAX_BYTES)))
    regex_timeout = min(5.0, max(0.05, float(payload.get("regex_timeout") or 2.0)))
    total_regex_budget = min(25.0, max(0.1, float(payload.get("total_regex_budget") or 20.0)))
    regex_used = 0.0
    queries = list(payload.get("queries") or [])[:HARD_MAX_QUERIES]
    grouped = {}
    for q in queries:
        grouped.setdefault(q.get("path", ""), []).append(q)

    sys.stdout.write("\n===WF_SRC_BEGIN_%s===\n" % nonce)
    sys.stdout.flush()
    for path, items in grouped.items():
        try:
            raw, err = read_regular(path, max_bytes)
        except (Exception, MemoryError) as exc:
            raw, err = None, "read error: " + clean(exc, 90)
        if err is not None or raw is None:
            for q in items:
                emit({"id": q["id"], "ok": False, "error": clean(err or "read failed")})
            continue
        lines_cache = None
        txt_bom = None
        j_loaded = False
        j_obj = None
        j_err = None
        jl_lines = None
        for q in items:
            qid = q["id"]
            try:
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
                        emit({"id": qid, "ok": False, "error": j_err})
                        continue
                    ok, val, kerr = walk_json(j_obj, q.get("steps") or [])
                    emit({"id": qid, "ok": True, "value": val} if ok else {"id": qid, "ok": False, "error": clean(kerr)})
                elif kind == "jsonl":
                    if txt_bom is None:
                        txt_bom = raw.decode("utf-8-sig", errors="replace")
                    if jl_lines is None:
                        jl_lines = [ln for ln in split_lf(txt_bom) if ln.strip()]
                    if not jl_lines:
                        emit({"id": qid, "ok": False, "error": "jsonl file has no records"})
                        continue
                    steps = q.get("steps") or []
                    if not steps:
                        emit({"id": qid, "ok": False, "error": "empty jsonl steps"})
                        continue
                    fk, fa = steps[0][0], steps[0][1]
                    if fk == "line_last":
                        ltxt = jl_lines[-1]
                    elif fk == "line_idx" and isinstance(fa, int) and not isinstance(fa, bool) and 0 <= fa < len(jl_lines):
                        ltxt = jl_lines[fa]
                    else:
                        emit({"id": qid, "ok": False, "error": "jsonl record [%s] out of range (count=%d)" % (fa, len(jl_lines))})
                        continue
                    try:
                        rec = json.loads(ltxt, parse_float=str, parse_int=str, parse_constant=str)
                    except (ValueError, RecursionError) as exc:
                        emit({"id": qid, "ok": False, "error": "invalid JSONL record: " + clean(exc, 90)})
                        continue
                    ok, val, kerr = walk_json(rec, steps[1:])
                    emit({"id": qid, "ok": True, "value": val} if ok else {"id": qid, "ok": False, "error": clean(kerr)})
                elif kind == "pattern":
                    rem = total_regex_budget - regex_used
                    if rem <= 0.01:
                        emit({"id": qid, "ok": False, "error": "host regex time budget exhausted"})
                        continue
                    if lines_cache is None:
                        lines_cache = split_lf(raw.decode("utf-8", errors="replace"))
                    t0 = time.monotonic()
                    ok, val, perr = run_regex(q.get("pattern"), lines_cache, q.get("line"), min(regex_timeout, rem))
                    regex_used += max(0.0, time.monotonic() - t0)
                    emit({"id": qid, "ok": True, "value": val} if ok else {"id": qid, "ok": False, "error": clean(perr)})
                elif kind == "csv":
                    if txt_bom is None:
                        txt_bom = raw.decode("utf-8-sig", errors="replace")
                    delim = "\t" if str(path).lower().endswith(".tsv") else ","
                    ok, val, cerr = run_csv(txt_bom, delim, q.get("csv") or {})
                    emit({"id": qid, "ok": True, "value": val} if ok else {"id": qid, "ok": False, "error": clean(cerr)})
                else:
                    emit({"id": qid, "ok": False, "error": "unknown locator kind"})
            except (Exception, MemoryError) as exc:
                emit({"id": qid, "ok": False, "error": "query error: " + clean(exc, 90)})
    sys.stdout.write("===WF_SRC_END_%s===\n" % nonce)
    sys.stdout.flush()


main()
'''.lstrip().replace("\r\n", "\n")

assert _REMOTE_SCRIPT.isascii(), "_REMOTE_SCRIPT must remain pure ASCII"


def build_remote_stdin_bytes(
    queries: list[dict[str, Any]],
    *,
    nonce: Optional[str] = None,
    max_bytes: int = MAX_SOURCE_FILE_BYTES,
    regex_timeout: float = REGEX_TIMEOUT_S,
    total_regex_budget: float = 20.0,
) -> bytes:
    """Frame ``_REMOTE_SCRIPT`` and ASCII-escaped JSON ``queries`` for ``REMOTE_BOOTSTRAP_PY``.

    Agent-supplied data appears ONLY in the trailing JSON segment parsed by ``json.loads``.
    """
    tok = nonce or secrets.token_hex(12)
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
        {
            "nonce": tok,
            "max_bytes": int(max_bytes),
            "regex_timeout": float(regex_timeout),
            "total_regex_budget": float(total_regex_budget),
            "queries": wire_queries,
        },
        ensure_ascii=True,
        allow_nan=False,
    ).encode("ascii")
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


def _parse_remote_output(
    stdout: str, label: str, nonce: str, expected_ids: set[int]
) -> tuple[bool, dict[int, dict[str, Any]], Optional[str]]:
    """Parse the LAST nonce-authenticated block; preserves partial rows if truncated/timed out."""
    begin_m = f"===WF_SRC_BEGIN_{nonce}==="
    end_m = f"===WF_SRC_END_{nonce}==="
    lines = [ln.rstrip("\r") for ln in stdout.split("\n")]
    begin_idx = -1
    for i, ln in enumerate(lines):
        if ln == begin_m:
            begin_idx = i
    if begin_idx < 0:
        tail = _sanitize_text(stdout[-300:], 120)
        return False, {}, f"incomplete source probe output from {label}: {tail or '(empty)'}"

    saw_end = False
    out: dict[int, dict[str, Any]] = {}
    for ln in lines[begin_idx + 1 :]:
        if ln == end_m:
            saw_end = True
            break
        if not ln.strip():
            continue
        try:
            row = json.loads(ln)
        except ValueError:
            continue
        if not isinstance(row, dict):
            continue
        qid = row.get("id")
        if not isinstance(qid, int) or isinstance(qid, bool) or qid not in expected_ids:
            continue
        if row.get("ok") is True and isinstance(row.get("value"), str):
            val = row["value"]
            if len(val) > MAX_EXTRACTED_VALUE_LEN:
                out[qid] = {"ok": False, "error": f"extracted value too long (>{MAX_EXTRACTED_VALUE_LEN} chars)"}
            else:
                out[qid] = {"ok": True, "value": val}
        else:
            out[qid] = {"ok": False, "error": _sanitize_text(row.get("error") or "unreadable", MAX_REASON_LEN)}

    if not saw_end:
        return False, out, f"incomplete source probe output from {label}"
    return True, out, None


def _run_probe_subprocess(
    cmd: list[str],
    label: str,
    queries: list[dict[str, Any]],
    timeout: float,
    *,
    max_bytes: int = MAX_SOURCE_FILE_BYTES,
    regex_timeout: float = REGEX_TIMEOUT_S,
) -> tuple[bool, dict[int, dict[str, Any]], Optional[str]]:
    if not queries:
        return True, {}, None
    nonce = secrets.token_hex(12)
    expected_ids = {int(q["id"]) for q in queries}
    total_budget = max(0.1, min(20.0, float(timeout) * 0.75))
    payload = build_remote_stdin_bytes(
        queries,
        nonce=nonce,
        max_bytes=max_bytes,
        regex_timeout=min(regex_timeout, total_budget),
        total_regex_budget=total_budget,
    )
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
            return False, {}, f"source probe launch failed for {label}: {_sanitize_text(exc, 120)}"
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

    stdout_s = (out_holder[0] if out_holder else b"").decode("utf-8", errors="replace")
    stderr_s = (err_holder[0] if err_holder else b"").decode("utf-8", errors="replace")
    ok, parsed, err = _parse_remote_output(stdout_s, label, nonce, expected_ids)

    if timed_out:
        return False, parsed, f"{label} timed out after {timeout:.0f}s"
    if out_overflow[0]:
        return False, parsed, f"{label} output exceeded {MAX_REMOTE_STDOUT_BYTES // 1024} KiB limit"
    if ok:
        return True, parsed, None
    rc = proc.returncode if proc is not None else None
    if rc not in (0, None):
        err_tail = _sanitize_text(stderr_s[-240:], 120)
        if err_tail:
            return False, parsed, f"{label} failed (exit {rc}): {err_tail}"
        return False, parsed, f"{label} failed (exit {rc})"
    return False, parsed, err


def probe_local_sources(
    queries: list[dict[str, Any]],
    timeout: float = LOCAL_SOURCE_TIMEOUT_S,
    *,
    max_bytes: int = MAX_SOURCE_FILE_BYTES,
    regex_timeout: float = REGEX_TIMEOUT_S,
) -> tuple[bool, dict[int, dict[str, Any]], Optional[str]]:
    """Run local source queries in an isolated child process with a hard wall-clock timeout."""
    cmd = [sys.executable, "-I", "-S", "-c", REMOTE_BOOTSTRAP_PY]
    return _run_probe_subprocess(
        cmd, "local source probe", queries, timeout,
        max_bytes=max_bytes, regex_timeout=regex_timeout,
    )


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
    """Execute one read-only isolated SSH call against ``host`` to resolve ``queries``.

    Never raises. Returns ``(ok, results_by_id, error_or_none)``. Partial completed rows are
    retained in ``results_by_id`` even when ``ok`` is ``False`` (e.g. mid-batch timeout).
    """
    if not host or str(host).strip().startswith("-") or str(host).strip().lower() in _LOCAL_HOST_ALIASES:
        return False, {}, f"invalid ssh host: {host!r}"
    if not queries:
        return True, {}, None
    ct = max(1, int(min(connect_timeout, max(1.0, float(timeout)))))
    cmd = list(ssh_cmd_override) if ssh_cmd_override is not None else [
        "ssh",
        "-T",
        "-o", "BatchMode=yes",
        "-o", "RequestTTY=no",
        "-o", "ClearAllForwardings=yes",
        "-o", f"ConnectTimeout={ct}",
        "-o", "ServerAliveInterval=5",
        "-o", "ServerAliveCountMax=2",
        "--",
        host,
        REMOTE_SSH_COMMAND,
    ]
    return _run_probe_subprocess(
        cmd, f"ssh {host}", queries, timeout,
        max_bytes=max_bytes, regex_timeout=regex_timeout,
    )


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


def _is_nonempty_locator(kind: str, val: Any) -> bool:
    if val is None:
        return False
    if kind in ("json_key", "pattern") and isinstance(val, str) and not val.strip():
        return False
    if kind == "csv" and isinstance(val, dict) and not val:
        return False
    return True


def recheck_numbers_on_source(
    numbers: list[Any],
    *,
    ssh_hosts: Iterable[str],
    remote: bool = True,
    remote_probe_fn: Optional[RemoteProbeFn] = None,
    local_allowed_roots: Optional[Iterable[str]] = None,
    max_numbers: int = MAX_SOURCE_NUMBERS,
    max_bytes: int = MAX_SOURCE_FILE_BYTES,
    host_timeout_s: float = REMOTE_SOURCE_TIMEOUT_S,
    local_timeout_s: float = LOCAL_SOURCE_TIMEOUT_S,
) -> tuple[list[dict[str, Any]], str, list[tuple[str, str]]]:
    """Re-read structured ``numbers[]`` entries at their declared source files.

    Never raises on malformed agent entries. Returns ``(records, summary_string, flag_tuples)``
    with flag codes ``number_source_mismatch`` (blocking), ``number_source_unreadable`` (info),
    and ``number_scale_mismatch`` (info). ``not_checked`` emits no flag.
    """
    if not numbers:
        return [], "", []

    hosts = [str(h) for h in ssh_hosts if h]
    allowed_roots: Optional[list[str]] = (
        [str(r) for r in local_allowed_roots if r] if local_allowed_roots is not None else None
    )

    records: list[Optional[dict[str, Any]]] = [None] * len(numbers)
    local_queries: list[dict[str, Any]] = []
    remote_queries: dict[str, list[dict[str, Any]]] = {}
    pending_meta: dict[int, tuple[str, Any, str, str]] = {}
    structured_count = 0
    over_cap_count = 0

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
        if not isinstance(n, dict):
            records[idx] = {"index": idx, "name": "?", "reported": "", "status": "not_checked"}
            continue
        name = _sanitize_text(n.get("name") or "?", 40)
        raw_val = n.get("value")
        rep_disp = _sanitize_text("" if raw_val is None else raw_val, MAX_DISPLAY_LEN)
        try:
            sf_raw = n.get("source_file")
            has_sf = sf_raw is not None and (not isinstance(sf_raw, str) or bool(sf_raw.strip()))
            jk_raw = n.get("json_key")
            pat_raw = n.get("pattern")
            csv_raw = n.get("csv")
            line_raw = n.get("line")

            # Structured-output models sometimes emit empty placeholders (`""`, `{}`, `line: 0`).
            nonempty_locs = [
                lbl for lbl, v in (("json_key", jk_raw), ("pattern", pat_raw), ("csv", csv_raw))
                if _is_nonempty_locator(lbl, v)
            ]
            line_present = line_raw is not None and not (
                isinstance(line_raw, int) and not isinstance(line_raw, bool) and line_raw == 0 and nonempty_locs != ["pattern"]
            )
            if not has_sf and not nonempty_locs and not line_present:
                records[idx] = {
                    "index": idx,
                    "name": name,
                    "reported": rep_disp,
                    "status": "not_checked",
                }
                continue

            sf_disp = _sanitize_text(sf_raw.strip(), 200) if isinstance(sf_raw, str) else ""
            structured_count += 1
            if structured_count > max_numbers:
                over_cap_count += 1
                rec_cap: dict[str, Any] = {
                    "index": idx,
                    "name": name,
                    "reported": rep_disp,
                    "status": "not_checked",
                    "reason": _sanitize_text(f"exceeds per-job cap ({max_numbers})", MAX_REASON_LEN),
                    "over_cap": True,
                }
                if sf_disp:
                    rec_cap["source_file"] = sf_disp
                records[idx] = rec_cap
                continue

            if not has_sf:
                _set_unreadable(idx, name, raw_val, "", "", "locator provided without source_file")
                continue

            if len(nonempty_locs) == 0:
                _set_unreadable(
                    idx, name, raw_val, sf_disp, "",
                    "source_file requires exactly one locator (json_key, pattern, or csv)",
                )
                continue
            if len(nonempty_locs) > 1:
                _set_unreadable(
                    idx, name, raw_val, sf_disp, ",".join(nonempty_locs),
                    f"multiple locators provided ({', '.join(nonempty_locs)}); specify exactly one",
                )
                continue

            loc_type = nonempty_locs[0]
            if line_present and loc_type != "pattern":
                _set_unreadable(idx, name, raw_val, sf_disp, loc_type, "line is only valid with pattern locator")
                continue

            where, norm_path, path_err = _parse_source_file(sf_raw, hosts)
            if path_err is not None or where is None or norm_path is None:
                _set_unreadable(idx, name, raw_val, sf_disp, loc_type, path_err or "invalid source_file")
                continue

            canon_disp = norm_path if where == "local" else f"{where}:{norm_path}"
            if where == "local" and allowed_roots and not _under_local_roots(norm_path, allowed_roots):
                _set_unreadable(
                    idx, name, raw_val, canon_disp, loc_type,
                    "local source_file outside allowed workspace/artifacts scope",
                )
                continue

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
                query = {"id": idx, "path": norm_path, "kind": "pattern", "pattern": pat_raw}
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
        except Exception as exc:  # noqa: BLE001 - malformed entry must never abort verification
            _set_unreadable(idx, name, raw_val, "", "", f"validation error: {type(exc).__name__}: {exc}")

    fetched: dict[int, dict[str, Any]] = {}
    if local_queries:
        try:
            l_ok, l_res, l_err = probe_local_sources(local_queries, local_timeout_s, max_bytes=max_bytes)
        except Exception as exc:  # noqa: BLE001
            l_ok, l_res, l_err = False, {}, f"local probe failed: {type(exc).__name__}: {_sanitize_text(exc, 100)}"
        for q in local_queries:
            qid = q["id"]
            if qid in l_res:
                fetched[qid] = l_res[qid]
            else:
                fetched[qid] = {"ok": False, "error": l_err or ("missing probe result" if l_ok else "local probe failed")}

    for host, qs in remote_queries.items():
        try:
            if remote_probe_fn is not None:
                ok, h_res, h_err = remote_probe_fn(host, qs, host_timeout_s)
            elif max_bytes == MAX_SOURCE_FILE_BYTES:
                ok, h_res, h_err = probe_remote_sources(host, qs, host_timeout_s)
            else:
                ok, h_res, h_err = probe_remote_sources(host, qs, host_timeout_s, max_bytes=max_bytes)
        except Exception as exc:  # noqa: BLE001 - verification must never raise
            ok, h_res, h_err = False, {}, f"remote probe failed on {host}: {type(exc).__name__}: {_sanitize_text(exc, 100)}"
        # Retain any completed streaming rows even when `ok` is False (e.g. later query timed out).
        for q in qs:
            qid = q["id"]
            if isinstance(h_res, dict) and qid in h_res:
                fetched[qid] = h_res[qid]
            else:
                fetched[qid] = {
                    "ok": False,
                    "error": h_err or (f"missing probe result from {host}" if ok else f"remote probe failed on {host}"),
                }

    for idx, (name, raw_val, canon_disp, loc_disp) in pending_meta.items():
        res = fetched.get(idx) or {"ok": False, "error": "missing probe result"}
        if not res.get("ok"):
            _set_unreadable(idx, name, raw_val, canon_disp, loc_disp, str(res.get("error") or "unreadable"))
            continue
        src_val = res.get("value")
        try:
            status, detail = compare_number_values(raw_val, src_val)
        except Exception as exc:  # noqa: BLE001
            _set_unreadable(idx, name, raw_val, canon_disp, loc_disp, f"compare error: {type(exc).__name__}")
            continue
        rec: dict[str, Any] = {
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
    unreadable_recs: list[dict[str, Any]] = []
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
            unreadable_recs.append(rec)

    if len(unreadable_recs) <= MAX_UNREADABLE_DETAIL_FLAGS:
        for rec in unreadable_recs:
            sf = _short_file(rec.get("source_file") or "")
            loc_note = f" ({sf})" if sf else ""
            reason = _sanitize_text(rec.get("reason") or "unreadable", 90)
            flags.append((
                "number_source_unreadable",
                f"number source unreadable {rec['name']}: {reason}{loc_note}",
            ))
    else:
        keep_n = MAX_UNREADABLE_DETAIL_FLAGS - 1
        for rec in unreadable_recs[:keep_n]:
            sf = _short_file(rec.get("source_file") or "")
            loc_note = f" ({sf})" if sf else ""
            reason = _sanitize_text(rec.get("reason") or "unreadable", 90)
            flags.append((
                "number_source_unreadable",
                f"number source unreadable {rec['name']}: {reason}{loc_note}",
            ))
        rest = unreadable_recs[keep_n:]
        sample = ", ".join(r["name"] for r in rest[:5])
        more = " …" if len(rest) > 5 else ""
        flags.append((
            "number_source_unreadable",
            f"number source unreadable (+{len(rest)} more): {sample}{more}",
        ))

    if over_cap_count > 0:
        flags.append(("number_source_unreadable", format_over_cap_flag(over_cap_count, max_numbers)))

    summary = _format_summary(final_records)
    return final_records, summary, flags


def count_source_checked_numbers(numbers: Iterable[Any]) -> int:
    """Count report numbers that enter source-check budgeting (exact same rule as `recheck_numbers_on_source`)."""
    cnt = 0
    for n in numbers:
        if not isinstance(n, dict):
            continue
        sf_raw = n.get("source_file")
        has_sf = isinstance(sf_raw, str) and bool(sf_raw.strip())
        jk_raw = n.get("json_key")
        pat_raw = n.get("pattern")
        csv_raw = n.get("csv")
        line_raw = n.get("line")
        nonempty_locs = [
            lbl for lbl, v in (("json_key", jk_raw), ("pattern", pat_raw), ("csv", csv_raw))
            if _is_nonempty_locator(lbl, v)
        ]
        line_present = line_raw is not None and not (
            isinstance(line_raw, int) and not isinstance(line_raw, bool) and line_raw == 0 and nonempty_locs != ["pattern"]
        )
        if has_sf or nonempty_locs or line_present:
            cnt += 1
    return cnt


def format_over_cap_flag(over_cap_count: int, max_numbers: int = MAX_SOURCE_NUMBERS) -> str:
    """Canonical singular/plural summary info flag text for numbers beyond the per-job source-check cap."""
    noun = "number" if over_cap_count == 1 else "numbers"
    verb = "was" if over_cap_count == 1 else "were"
    return f"{over_cap_count} {noun} beyond the per-job cap ({max_numbers}) {verb} not source-checked"
