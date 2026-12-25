"""Brief templates for `wf_submit_task(brief_template=...)`.

Built-in templates live under `<repo>/templates/briefs/<name>.md` (`experiment`, `readout`,
`code_change`, `survey`). A workspace may override any built-in name or add custom templates at
`<workspace>/.workfusion/briefs/<name>.md` (same name wins).

The coordinator's `task_spec` is inserted verbatim into the single literal `{{TASK}}` slot without
`str.format()` or `re.sub()` interpolation, so braces, backslashes, and `$var` are never altered
and coordinator text can never be silently dropped.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from .config import PACKAGE_ROOT

BUILTIN_BRIEFS_DIR: Path = PACKAGE_ROOT / "templates" / "briefs"
BUILTIN_TEMPLATE_NAMES: tuple[str, ...] = ("code_change", "engineering", "experiment", "readout", "survey")
TASK_SLOT: str = "{{TASK}}"
MAX_TEMPLATE_BYTES: int = 65_536

_TEMPLATE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")


@dataclass(frozen=True)
class ResolvedBriefTemplate:
    name: str
    path: Path
    is_override: bool
    expanded: str


def workspace_briefs_dir(workspace_dir: Path) -> Path:
    return Path(workspace_dir) / ".workfusion" / "briefs"


def list_available_templates(
    workspace_dir: Optional[Path] = None,
    *,
    builtin_dir: Optional[Path] = None,
) -> dict[str, tuple[Path, bool]]:
    """Return `{name: (path, is_override)}` sorted by name; workspace overrides win on collision."""
    bdir = Path(builtin_dir) if builtin_dir is not None else BUILTIN_BRIEFS_DIR
    found: dict[str, tuple[Path, bool]] = {}
    if bdir.is_dir():
        for p in sorted(bdir.glob("*.md"), key=lambda x: x.stem):
            if p.is_file() and _TEMPLATE_NAME_RE.match(p.stem):
                found[p.stem] = (p, False)
    if workspace_dir is not None:
        wdir = workspace_briefs_dir(workspace_dir)
        if wdir.is_dir():
            for p in sorted(wdir.glob("*.md"), key=lambda x: x.stem):
                if p.is_file() and _TEMPLATE_NAME_RE.match(p.stem):
                    found[p.stem] = (p, True)
    return dict(sorted(found.items(), key=lambda kv: kv[0]))


def expand_brief_template(
    name: str,
    task_spec: str,
    *,
    workspace_dir: Optional[Path] = None,
    builtin_dir: Optional[Path] = None,
) -> ResolvedBriefTemplate:
    """Load `name` (workspace override wins over built-in) and insert `task_spec` verbatim at `{{TASK}}`.

    Raises `ValueError` on invalid/unknown name, unreadable/oversized file, or missing/duplicate `{{TASK}}` slot.
    """
    if isinstance(name, bool) or not isinstance(name, str):
        raise ValueError(f"brief_template must be a string name or null, got {name!r}.")
    clean_name = name.strip()
    available = list_available_templates(workspace_dir, builtin_dir=builtin_dir)
    avail_str = ", ".join(available) if available else "(none)"
    if not clean_name or not _TEMPLATE_NAME_RE.match(clean_name) or clean_name not in available:
        raise ValueError(
            f"Unknown brief_template {name!r}. Available templates: {avail_str}."
        )
    path, is_override = available[clean_name]
    try:
        raw_bytes = path.read_bytes()
    except OSError as exc:
        raise ValueError(f"Could not read brief_template '{clean_name}' ({path}): {exc}") from exc
    if len(raw_bytes) > MAX_TEMPLATE_BYTES:
        raise ValueError(
            f"brief_template '{clean_name}' ({path}) exceeds {MAX_TEMPLATE_BYTES} bytes ({len(raw_bytes)})."
        )
    try:
        tmpl = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError(f"brief_template '{clean_name}' ({path}) is not valid UTF-8: {exc}") from exc

    tmpl = tmpl.replace("\r\n", "\n").replace("\r", "\n")
    slot_count = tmpl.count(TASK_SLOT)
    if slot_count == 0:
        raise ValueError(
            f"brief_template '{clean_name}' ({path}) is missing the required '{TASK_SLOT}' placeholder "
            "(refusing to drop task_spec)."
        )
    if slot_count > 1:
        raise ValueError(
            f"brief_template '{clean_name}' ({path}) has {slot_count} '{TASK_SLOT}' placeholders "
            "(expected exactly 1)."
        )
    before, after = tmpl.split(TASK_SLOT, 1)
    # Trim only outer leading/trailing blank lines on the template itself; NEVER alter `task_spec`.
    expanded = before.lstrip("\n") + task_spec + after.rstrip("\n")
    return ResolvedBriefTemplate(
        name=clean_name,
        path=path,
        is_override=is_override,
        expanded=expanded,
    )
