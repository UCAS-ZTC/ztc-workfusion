"""Engine selection: which headless coding-agent CLI runs a job turn.

- `agy`   : Gemini models through the unmodified Antigravity CLI (whitelist `config.ALLOWED_MODELS`).
- `codex` : OpenAI GPT models through the OpenAI Codex CLI signed in with a ChatGPT account
            (whitelist from env `ZTC_WF_CODEX_MODELS`, default `DEFAULT_CODEX_MODELS`).

A codex model id may carry a reasoning-effort suffix (`-minimal|-low|-medium|-high|-xhigh`), mirroring the
Gemini naming (`gemini-4-neon-high`): `gpt-x-high` runs `codex exec -m gpt-x -c model_reasoning_effort="high"`.
"""

from __future__ import annotations

import re
from typing import Any, Iterable, Optional

ENGINE_AGY = "agy"
ENGINE_CODEX = "codex"
ENGINES: tuple[str, ...] = (ENGINE_AGY, ENGINE_CODEX)

# ---------------------------------------------------------------------------------------------------------
# SUPERVISOR: fill in the real default codex model whitelist once the ChatGPT login is done and the real
# model ids are known (e.g. ("<gpt-id>-high", "<gpt-id>-xhigh")). Until then codex jobs need
# ZTC_WF_CODEX_MODELS (comma list); with an empty whitelist the codex engine is simply not offered.
# ---------------------------------------------------------------------------------------------------------
DEFAULT_CODEX_MODELS: tuple[str, ...] = ()

CODEX_EFFORTS: tuple[str, ...] = ("minimal", "low", "medium", "high", "xhigh")
DEFAULT_CODEX_MAX_CONCURRENT: int = 3
MAX_CODEX_CONCURRENT_CAP: int = 5

_MODEL_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,95}$")


def valid_model_id(model: Any) -> bool:
    return isinstance(model, str) and bool(_MODEL_ID_RE.match(model.strip()))


def parse_codex_models(raw: Optional[str], default: Iterable[str] = DEFAULT_CODEX_MODELS) -> tuple[str, ...]:
    """Comma list -> de-duplicated tuple of syntactically valid ids (invalid entries are dropped)."""
    if raw is None or not str(raw).strip():
        items = list(default)
    else:
        items = [p.strip() for p in str(raw).split(",")]
    out: list[str] = []
    for it in items:
        if it and valid_model_id(it) and it not in out:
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
