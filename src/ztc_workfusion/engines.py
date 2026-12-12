"""Engine selection: which headless coding-agent CLI runs a job turn.

- `agy`   : Gemini models through the unmodified Antigravity CLI (whitelist `config.ALLOWED_MODELS`).
- `codex` : OpenAI GPT models through the OpenAI Codex CLI signed in with a ChatGPT account
            (whitelist from env `ZTC_WF_CODEX_MODELS`, default `DEFAULT_CODEX_MODELS`).

Model floor (user rule): only the bases in `CODEX_ALLOWED_BASES` with an effort in `CODEX_ALLOWED_EFFORTS`;
`ZTC_WF_CODEX_MODELS` can only narrow this set, never widen it. The ChatGPT account is used by one codex
process at a time machine-wide (`codex_exec.account_lock_path`).

A codex model id may carry a reasoning-effort suffix (`-minimal|-low|-medium|-high|-xhigh`), mirroring the
Gemini naming (`gemini-4-neon-high`): `gpt-x-high` runs `codex exec -m gpt-x -c model_reasoning_effort="high"`.
"""

from __future__ import annotations

import re
from typing import Any, Iterable, Optional

ENGINE_AGY = "agy"
ENGINE_CODEX = "codex"
ENGINES: tuple[str, ...] = (ENGINE_AGY, ENGINE_CODEX)

# Model floor (user rule, 2026-12-12): nothing weaker than gpt-6.2-sol-high. Enforced in code for every path
# (workfusion jobs and `ztc-wf codex-exec`); ZTC_WF_CODEX_MODELS may only narrow the default list.
CODEX_ALLOWED_BASES: tuple[str, ...] = ("gpt-6.3-astra", "gpt-6.2-sol")
CODEX_ALLOWED_EFFORTS: tuple[str, ...] = ("high", "xhigh")
DEFAULT_CODEX_MODELS: tuple[str, ...] = ("gpt-6.3-astra-high", "gpt-6.3-astra-xhigh", "gpt-6.2-sol-high",
                                         "gpt-6.2-sol-xhigh")
RECOMMENDED_CODEX_MODEL: str = "gpt-6.3-astra-high"
DEFAULT_CODEX_BASE: str = "gpt-6.3-astra"
DEFAULT_CODEX_EFFORT: str = "high"
# Oldest codex-cli this tool is tested with (older builds persist project trust into ~/.codex/config.toml and
# cannot use the current models).
MIN_CODEX_VERSION: tuple[int, int, int] = (0, 177, 0)

CODEX_EFFORTS: tuple[str, ...] = ("minimal", "low", "medium", "high", "xhigh", "max", "ultra")
# The ChatGPT quota is small: codex never runs concurrently (pool of 1 + the machine-wide account lock).
DEFAULT_CODEX_MAX_CONCURRENT: int = 1
MAX_CODEX_CONCURRENT_CAP: int = 1

_MODEL_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,95}$")


def valid_model_id(model: Any) -> bool:
    return isinstance(model, str) and bool(_MODEL_ID_RE.match(model.strip()))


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
    default: str = ENGINE_AGY,
) -> str:
    """Engine that runs `model`. Explicit whitelists win; otherwise Gemini-looking ids -> agy, other ids -> codex."""
    m = str(model or "").strip()
    if not m:
        return default
    if m in set(agy_models):
        return ENGINE_AGY
    if m in set(codex_models):
        return ENGINE_CODEX
    low = m.lower()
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
    return engine_for_model(model, agy_models=agy or (), codex_models=cdx or ())


def engine_label(engine: Optional[str]) -> str:
    return "GPT (codex)" if engine == ENGINE_CODEX else "Gemini (agy)"
