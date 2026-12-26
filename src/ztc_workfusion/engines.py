"""Engine selection: which headless coding-agent CLI runs a job turn.

- `agy`   : Gemini models through the unmodified Antigravity CLI (whitelist `config.ALLOWED_MODELS`).
- `codex` : OpenAI GPT models through the OpenAI Codex CLI signed in with a ChatGPT account
            (whitelist from env `ZTC_WF_CODEX_MODELS`, default `DEFAULT_CODEX_MODELS`).

Default policy (user rule, 2026-12-18): by default, the GPT (codex) engine allows and defaults to ONLY
`gpt-6.3-astra-xhigh` (`DEFAULT_CODEX_EFFORT = "xhigh"`). Hard model floor: only the bases in
`CODEX_ALLOWED_BASES` with an effort in `CODEX_ALLOWED_EFFORTS`; `ZTC_WF_CODEX_MODELS` may explicitly list
other floor-passing ids, never anything outside the floor. The ChatGPT account is used by one codex
process at a time machine-wide (`codex_exec.account_lock_path`).

A codex model id may carry a reasoning-effort suffix (`-minimal|-low|-medium|-high|-xhigh`), mirroring the
Gemini naming (`gemini-4-neon-xhigh`): `gpt-x-xhigh` runs `codex exec -m gpt-x -c model_reasoning_effort="xhigh"`.
"""

from __future__ import annotations

import re
from typing import Any, Iterable, Optional

ENGINE_AGY = "agy"
ENGINE_CODEX = "codex"
ENGINE_GEMINI_WEB = "gemini_web"
DEFAULT_ENGINES: tuple[str, ...] = (ENGINE_AGY, ENGINE_CODEX)
ENGINES: tuple[str, ...] = (ENGINE_AGY, ENGINE_CODEX, ENGINE_GEMINI_WEB)

# Opt-in third engine: Gemini Web Ultra quota via local `gemini-web-bridge` + `Gemini-Web2API`.
# Uses the explicit `gemini-web-*` prefix so slugs never collide with `agy` (`gemini-4-neon-*`, etc.).
GEMINI_WEB_ALLOWED_BASES: tuple[str, ...] = (
    "gemini-neon-task",
    "gemini-carbon-task",
    "gemini-helium-task",
    "gemini-3.5-flash-lite",
    "gemini-auto",
)
GEMINI_WEB_EFFORTS: tuple[str, ...] = ("low", "medium", "high")
GEMINI_WEB_NON_THINKING_BASES: tuple[str, ...] = ("gemini-3.5-flash-lite", "gemini-auto")
DEFAULT_GEMINI_WEB_MODELS: tuple[str, ...] = (
    "gemini-web-neon-task-low",
    "gemini-web-neon-task-high",
    "gemini-web-carbon-task-low",
    "gemini-web-carbon-task-high",
    "gemini-web-helium-task-low",
    "gemini-web-helium-task-high",
    "gemini-web-3.5-flash-lite",
)
RECOMMENDED_GEMINI_WEB_MODEL: str = "gemini-web-neon-task-high"
GEMINI_WEB_SPECIALTY_MODELS: tuple[str, ...] = (
    "gemini-3.1-flash-image",
    "gemini-neon-deep-research",
    "gemini-carbon-deep-research",
    "gemini-helium-deep-research",
    "gemini-auto-deep-research",
    "gemini-deep-research",
    "gemini-video",
    "gemini-music",
    "gemini-gif",
    "gemini-video-gif",
)
GEMINI_WEB_REASONING_SPECIALTY_MODELS: frozenset[str] = frozenset({
    "gemini-neon-deep-research",
    "gemini-carbon-deep-research",
    "gemini-helium-deep-research",
    "gemini-deep-research",
})
DEFAULT_GEMINI_WEB_MAX_CONCURRENT: int = 1
MAX_GEMINI_WEB_CONCURRENT_CAP: int = 2

# User rule (2026-12-18): by default, the GPT (codex) engine allows and defaults to ONLY `gpt-6.3-astra-xhigh`
# (`DEFAULT_CODEX_EFFORT = "xhigh"`). The hard model floor (nothing weaker than `gpt-6.2-sol-high`) remains
# enforced in code for every path (workfusion jobs and `ztc-wf codex-exec`); `ZTC_WF_CODEX_MODELS` may still
# explicitly list other floor-passing ids, never anything below the floor.
CODEX_ALLOWED_BASES: tuple[str, ...] = ("gpt-6.3-astra", "gpt-6.2-sol")
CODEX_ALLOWED_EFFORTS: tuple[str, ...] = ("high", "xhigh")
DEFAULT_CODEX_MODELS: tuple[str, ...] = ("gpt-6.3-astra-xhigh",)
RECOMMENDED_CODEX_MODEL: str = "gpt-6.3-astra-xhigh"
DEFAULT_CODEX_BASE: str = "gpt-6.3-astra"
DEFAULT_CODEX_EFFORT: str = "xhigh"
# Oldest codex-cli this tool is tested with (older builds persist project trust into ~/.codex/config.toml and
# cannot use the current models).
MIN_CODEX_VERSION: tuple[int, int, int] = (0, 177, 0)

CODEX_EFFORTS: tuple[str, ...] = ("minimal", "low", "medium", "high", "xhigh", "max", "ultra")
# Antigravity CLI (`agy`) effort levels and opt-in extra Gemini models (verified on agy 1.6.1).
# Anthropic / Claude models are strictly forbidden in agy (Luma residential fence invariant).
AGY_EFFORTS: tuple[str, ...] = ("none", "low", "medium", "high", "xhigh", "max")
AGY_EXTRA_ALLOWED_MODELS: tuple[str, ...] = (
    "gemini-4-hydrogen-high",
    "gemini-4-hydrogen-xhigh",
    "gemini-helium-high",
    "gemini-helium-xhigh",
    "gemini-pro-orchestrator-neon",
    "gemini-pro-orchestrator",
)
_AGY_FORBIDDEN_SUBSTRINGS: tuple[str, ...] = ("claude", "opus", "sonnet", "anthropic", "gpt", "codex")
# The ChatGPT quota is small: codex never runs concurrently (pool of 1 + the machine-wide account lock).
DEFAULT_CODEX_MAX_CONCURRENT: int = 1
MAX_CODEX_CONCURRENT_CAP: int = 1

_MODEL_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,95}$")


def valid_model_id(model: Any) -> bool:
    return isinstance(model, str) and bool(_MODEL_ID_RE.match(model.strip()))


def agy_model_allowed(model: Any) -> bool:
    """True iff `model` is a safe Gemini-only model id for agy (never Claude/Anthropic/GPT)."""
    if not valid_model_id(model):
        return False
    low = str(model).strip().lower()
    if not low.startswith("gemini-"):
        return False
    return not any(bad in low for bad in _AGY_FORBIDDEN_SUBSTRINGS)


def agy_model_has_effort_suffix(model: Any) -> bool:
    """True when a Gemini model slug already encodes its effort (`-low`, `-medium`, `-high`, `-xhigh`, etc.).

    `agy 1.6.1` exits non-zero when `--effort` is passed alongside a model slug that already carries
    an effort suffix; callers must omit `--effort` whenever this returns True.
    """
    m = str(model or "").strip().lower()
    if not m:
        return False
    return any(m.endswith(f"-{eff}") and len(m) > len(eff) + 1 for eff in AGY_EFFORTS)


def parse_agy_extra_models(raw: Optional[str]) -> tuple[str, ...]:
    """Comma list of opt-in extra Gemini model ids -> de-duplicated tuple restricted to AGY_EXTRA_ALLOWED_MODELS."""
    if raw is None or not str(raw).strip():
        return ()
    out: list[str] = []
    for part in str(raw).split(","):
        it = part.strip()
        if it and agy_model_allowed(it) and it in AGY_EXTRA_ALLOWED_MODELS and it not in out:
            out.append(it)
    return tuple(out)


def uses_codex_protocol(engine: Optional[str]) -> bool:
    """True for engines driven through `codex exec --json` and `CodexEventTranslator`."""
    return engine in (ENGINE_CODEX, ENGINE_GEMINI_WEB)


def split_gemini_web_model(model: str) -> tuple[str, Optional[str]]:
    """`gemini-web-neon-task-high` -> (`gemini-neon-task`, `high`); `gemini-web-3.5-flash-lite` -> (`gemini-3.5-flash-lite`, None)."""
    m = str(model or "").strip()
    body = "gemini-" + m[len("gemini-web-"):] if m.lower().startswith("gemini-web-") else m
    for eff in sorted(GEMINI_WEB_EFFORTS, key=len, reverse=True):
        suffix = f"-{eff}"
        if body.lower().endswith(suffix) and len(body) > len(suffix):
            base = body[: -len(suffix)]
            if base in GEMINI_WEB_ALLOWED_BASES:
                return base, eff
    return body, None


def gemini_web_model_allowed(model: Any) -> bool:
    if not valid_model_id(model):
        return False
    m = str(model).strip()
    if not m.lower().startswith("gemini-web-"):
        return False
    base, eff = split_gemini_web_model(m)
    if base not in GEMINI_WEB_ALLOWED_BASES:
        return False
    if base in GEMINI_WEB_NON_THINKING_BASES:
        return eff is None
    return eff in GEMINI_WEB_EFFORTS


def parse_gemini_web_models(raw: Optional[str], default: Iterable[str] = DEFAULT_GEMINI_WEB_MODELS) -> tuple[str, ...]:
    if raw is None or not str(raw).strip():
        items = list(default)
    else:
        items = [p.strip() for p in str(raw).split(",")]
    out: list[str] = []
    for it in items:
        if it and gemini_web_model_allowed(it) and it not in out:
            out.append(it)
    return tuple(out)


def parse_allowed_engines(raw: Optional[str], *, default: Iterable[str] = DEFAULT_ENGINES) -> tuple[str, ...]:
    """Parse `ZTC_WF_ALLOWED_ENGINES` into a non-empty de-duplicated tuple of valid engine ids."""
    if raw is None or not str(raw).strip():
        items = list(default)
    else:
        items = [p.strip().lower() for p in str(raw).split(",") if p.strip()]
        bad = [it for it in items if it not in ENGINES]
        if bad:
            raise ValueError(f"Unsupported engine(s) in ZTC_WF_ALLOWED_ENGINES: {', '.join(bad)}. "
                             f"Allowed: {', '.join(ENGINES)}.")
    out: list[str] = []
    for it in items:
        if it in ENGINES and it not in out:
            out.append(it)
    if not out:
        raise ValueError(f"allowed_engines must contain at least one of {ENGINES}.")
    return tuple(out)


def codex_model_allowed(model: Any) -> bool:
    """True when `model` = `<allowed base>-<allowed effort>` (the model floor)."""
    if not valid_model_id(model):
        return False
    base, effort = split_codex_model(str(model).strip())
    return base in CODEX_ALLOWED_BASES and effort in CODEX_ALLOWED_EFFORTS


def parse_codex_models(raw: Optional[str], default: Iterable[str] = DEFAULT_CODEX_MODELS) -> tuple[str, ...]:
    """Comma list -> de-duplicated tuple of ids that pass the model floor (other entries are dropped)."""
    if raw is None or not str(raw).strip():
        items = list(default)
    else:
        items = [p.strip() for p in str(raw).split(",")]
    out: list[str] = []
    for it in items:
        if it and codex_model_allowed(it) and it not in out:
            out.append(it)
    return tuple(out)


def split_codex_model(model: str) -> tuple[str, Optional[str]]:
    """`gpt-x-high` -> (`gpt-x`, `high`); an id without a known effort suffix -> (id, None)."""
    m = str(model or "").strip()
    for eff in sorted(CODEX_EFFORTS, key=len, reverse=True):
        suffix = f"-{eff}"
        if m.lower().endswith(suffix) and len(m) > len(suffix):
            return m[: -len(suffix)], eff
    return m, None


def engine_for_model(
    model: Optional[str],
    *,
    agy_models: Iterable[str] = (),
    codex_models: Iterable[str] = (),
    gemini_web_models: Iterable[str] = (),
    default: str = ENGINE_AGY,
) -> str:
    """Engine that runs `model`. Explicit whitelists win; otherwise prefix-based fallback."""
    m = str(model or "").strip()
    if not m:
        return default
    if m in set(gemini_web_models):
        return ENGINE_GEMINI_WEB
    if m in set(agy_models):
        return ENGINE_AGY
    if m in set(codex_models):
        return ENGINE_CODEX
    low = m.lower()
    if low.startswith("gemini-web-"):
        return ENGINE_GEMINI_WEB
    if low.startswith("gemini") or "neon" in low:
        return ENGINE_AGY
    if low.startswith(("gpt", "codex", "o1", "o3", "o4", "o5")):
        return ENGINE_CODEX
    return default


def engine_for_runtime(model: Optional[str], rt: Optional[dict[str, Any]]) -> str:
    """Engine for `model` using the whitelists frozen in a job's spec.json runtime dict."""
    rt = rt if isinstance(rt, dict) else {}
    agy = rt.get("allowed_models") if isinstance(rt.get("allowed_models"), list) else ()
    cdx = rt.get("codex_models") if isinstance(rt.get("codex_models"), list) else ()
    gwb = rt.get("gemini_web_models") if isinstance(rt.get("gemini_web_models"), list) else ()
    return engine_for_model(model, agy_models=agy or (), codex_models=cdx or (), gemini_web_models=gwb or ())


def engine_label(engine: Optional[str]) -> str:
    if engine == ENGINE_CODEX:
        return "GPT (codex)"
    if engine == ENGINE_GEMINI_WEB:
        return "Gemini Web (bridge)"
    return "Gemini (agy)"


def normalize_attempts(
    attempts: Any,
    *,
    submitted_model: Optional[str] = None,
    current_model: Optional[str] = None,
    rt: Optional[dict[str, Any]] = None,
) -> list[dict[str, Any]]:
    """Copy of `attempts` where every entry carries `engine` and `model`.

    Entries archived before v1.6 may lack them. `model` falls back to the entry's
    `actual_model`, then to the submitted model, then to the current model, taking
    the first one whose engine agrees with the entry's recorded engine (if any).
    `engine` falls back to the last of `engines`, then to the engine of the model.
    """
    if not isinstance(attempts, list):
        return []
    out: list[dict[str, Any]] = []
    for a in attempts:
        if not isinstance(a, dict):
            continue
        e = dict(a)
        engs = e.get("engines") if isinstance(e.get("engines"), list) else []
        eng = e.get("engine") if e.get("engine") in ENGINES else None
        if eng is None and engs and engs[-1] in ENGINES:
            eng = engs[-1]
        model = e.get("model") if valid_model_id(e.get("model")) else None
        if model is None:
            for cand in (e.get("actual_model"), submitted_model, current_model):
                if valid_model_id(cand) and (eng is None or engine_for_runtime(cand, rt) == eng):
                    model = str(cand).strip()
                    break
        if eng is None and model:
            eng = engine_for_runtime(model, rt)
        e["model"] = model
        e["engine"] = eng
        out.append(e)
    return out


def status_models(st: Any, spec: Any = None) -> tuple[Optional[str], Optional[str]]:
    """(model of the current attempt, submitted model) for a status.json dict.

    Status files written before v1.6 kept the submitted model in `model` after an engine
    switch; for those (no `submitted_model` key) `engine_model` names the current model.
    """
    st = st if isinstance(st, dict) else {}
    spec_m = spec.get("model") if isinstance(spec, dict) and valid_model_id(spec.get("model")) else None
    top = st.get("model") if valid_model_id(st.get("model")) else None
    submitted = st.get("submitted_model") if valid_model_id(st.get("submitted_model")) else None
    if submitted is None:
        submitted = spec_m or top
        em = st.get("engine_model")
        if valid_model_id(em):
            top = em
    return (top or submitted), submitted
