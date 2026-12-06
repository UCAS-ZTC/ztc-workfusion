"""Workspace notes inbox: durable project facts suggested by worker turns.

Workers may return an optional `notes_suggestions` array in their structured report:
  [{"topic": "...", "text": "...", "evidence": "..."}]  (max 10, each text <= 400 chars).

After each turn, the runner appends deduplicated suggestions atomically under a lock file to
`<workspace>/.workfusion/notes_inbox.md`. The runner NEVER edits `GEMINI.md` automatically; only an
explicit coordinator/user `ztc-wf notes --accept` or `wf_notes(action="accept")` appends bullets
under `## Learned facts` in the chosen target file (default `<workspace>/GEMINI.md`) and removes
them from the inbox.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
import unicodedata
from pathlib import Path
from typing import Any, Iterable, Optional

from .fsutil import FileLock, atomic_write_json, atomic_write_text, read_json

MAX_NOTES_PER_TURN: int = 10
MAX_NOTE_TEXT_CHARS: int = 400
MAX_NOTE_TOPIC_CHARS: int = 60
MAX_NOTE_EVIDENCE_CHARS: int = 300
MAX_TOMBSTONES: int = 5000
LEARNED_FACTS_HEADING: str = "## Learned facts"

_CTRL_RE = re.compile(r"[\x00-\x1f\x7f]")
_META_PREFIX = "<!-- wf-note: "
_META_SUFFIX = " -->"
_FALLBACK_BULLET_RE = re.compile(
    r"^\s*-\s+(?:`?\[([0-9a-fA-F]{6,20}(?:-\d+)?)\]`?\s+)?(?:\*\*(.+?)\*\*:\s*)?(.+?)\s*$"
)
_FENCE_RE = re.compile(r"^ {0,3}(```+|~~~+)")
_HEADING_L12_RE = re.compile(r"^ {0,3}#{1,2}(?!#)\s+")
_LEARNED_HEADING_RE = re.compile(r"^ {0,3}##\s+Learned\s+facts(?:\s+#+)?\s*$", re.IGNORECASE)
_INBOX_HEADER = (
    "# Notes Inbox\n\n"
    "<!-- Managed by ztc-workfusion. Use `ztc-wf notes` or `wf_notes` to list, accept, or reject entries. -->\n"
)


def inbox_path(workspace_dir: Path) -> Path:
    return Path(workspace_dir) / ".workfusion" / "notes_inbox.md"


def inbox_lock_path(workspace_dir: Path) -> Path:
    return Path(workspace_dir) / ".workfusion" / "notes_inbox.lock"


def inbox_seen_path(workspace_dir: Path) -> Path:
    """Tombstone store of SHA-1 hashes of accepted/rejected normalized note texts."""
    return Path(workspace_dir) / ".workfusion" / "notes_inbox_seen.json"


def _note_hash(norm_text: str) -> str:
    return hashlib.sha1(norm_text.encode("utf-8")).hexdigest()


def _split_lf(text: str) -> list[str]:
    """Split strictly on '\\n' (never on lone '\\r', '\\x0c', '\\u2028', '\\u2029'), dropping one final empty slot."""
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    return lines


def _read_seen_hashes(workspace_dir: Path) -> tuple[list[str], list[str]]:
    raw = read_json(inbox_seen_path(workspace_dir), default=None)
    if not isinstance(raw, dict):
        return [], []
    acc = [str(x) for x in (raw.get("accepted") or []) if isinstance(x, str) and x.strip()]
    rej = [str(x) for x in (raw.get("rejected") or []) if isinstance(x, str) and x.strip()]
    return acc[-MAX_TOMBSTONES:], rej[-MAX_TOMBSTONES:]


def _record_seen_hashes(workspace_dir: Path, kind: str, norm_texts: Iterable[str]) -> None:
    acc, rej = _read_seen_hashes(workspace_dir)
    target_list = acc if kind == "accepted" else rej
    existing = set(target_list)
    changed = False
    for nt in norm_texts:
        if not nt:
            continue
        h = _note_hash(nt)
        if h not in existing:
            existing.add(h)
            target_list.append(h)
            changed = True
    if not changed:
        return
    if len(target_list) > MAX_TOMBSTONES:
        del target_list[:-MAX_TOMBSTONES]
    atomic_write_json(inbox_seen_path(workspace_dir), {"version": 1, "accepted": acc, "rejected": rej})


def _clean_line(raw: Any, limit: int) -> str:
    if raw is None or isinstance(raw, (bool, dict, list)):
        return ""
    s = _CTRL_RE.sub(" ", str(raw))
    s = " ".join(s.split())
    if limit <= 0 or len(s) <= limit:
        return s
    if limit == 1:
        return s[:1]
    return s[: limit - 1].rstrip() + "…"


def normalize_note_text(text: str) -> str:
    """Canonical key for deduplicating suggestion texts."""
    s = unicodedata.normalize("NFKC", str(text or ""))
    s = _CTRL_RE.sub(" ", s)
    s = " ".join(s.split()).casefold()
    return s.rstrip(".;:")


def _make_note_id(norm_text: str, existing_ids: set[str]) -> str:
    digest = hashlib.sha1(norm_text.encode("utf-8")).hexdigest()
    for length in (8, 10, 12, 16, 20):
        cand = digest[:length]
        if cand not in existing_ids:
            return cand
    i = 1
    while f"{digest[:8]}-{i}" in existing_ids:
        i += 1
    return f"{digest[:8]}-{i}"


def _encode_meta(entry: dict[str, str]) -> str:
    # Escape < and > so `-->` inside user/model strings can never break HTML comment framing.
    raw = json.dumps(entry, ensure_ascii=False, separators=(",", ":"))
    safe = raw.replace("<", "\\u003c").replace(">", "\\u003e")
    return f"{_META_PREFIX}{safe}{_META_SUFFIX}"


def _escape_display_html_comment(text: str) -> str:
    return text.replace("<!--", "&lt;!--").replace("-->", "--&gt;")


def _format_inbox_bullet(entry: dict[str, str]) -> str:
    nid = entry["id"]
    topic = _escape_display_html_comment(entry["topic"])
    text = _escape_display_html_comment(entry["text"])
    ev = _escape_display_html_comment(entry.get("evidence") or "")
    jid = entry.get("job_id") or ""
    date_s = entry.get("date") or ""
    meta_bits: list[str] = []
    if ev:
        meta_bits.append(f"evidence: {ev}")
    if jid:
        meta_bits.append(f"job: `{jid}`")
    if date_s:
        meta_bits.append(f"date: {date_s}")
    tail = f" _({' | '.join(meta_bits)})_" if meta_bits else ""
    return f"- `[{nid}]` **{topic}**: {text}{tail}"


def _format_target_bullet(entry: dict[str, str]) -> str:
    topic = entry["topic"]
    text = entry["text"]
    ev = entry.get("evidence") or ""
    jid = entry.get("job_id") or ""
    date_s = entry.get("date") or ""
    bits: list[str] = []
    if ev:
        bits.append(f"evidence: {ev}")
    src_bits = [b for b in (f"`{jid}`" if jid else "", date_s) if b]
    if src_bits:
        bits.append(", ".join(src_bits))
    tail = f" ({'; '.join(bits)})" if bits else ""
    return f"- **{topic}**: {text}{tail}"


def _extract_bullet_norm_text(line: str) -> Optional[str]:
    """Extract normalized body text from a `## Learned facts` bullet line for duplicate guarding."""
    s = line.strip()
    if not s.startswith("- "):
        return None
    body = s[2:].strip()
    m = re.match(r"^\*\*(.+?)\*\*:\s*(.+)$", body)
    if m:
        body = m.group(2).strip()
    # Strip trailing source metadata added by `_format_target_bullet` (handles `)` inside evidence).
    body = re.sub(
        r"\s+\((?:evidence:\s+.*;\s*)?`wf_\d{8}_\d{6}_[0-9a-f]{6}`(?:,\s*\d{4}-\d{2}-\d{2})?\)\s*$",
        "",
        body,
    )
    body = re.sub(r"\s+\(evidence:\s+.*\)\s*$", "", body)
    norm = normalize_note_text(body)
    return norm or None


def sanitize_suggestions(raw: Any) -> list[dict[str, str]]:
    """Validate and normalize up to `MAX_NOTES_PER_TURN` suggestion dicts from a report."""
    if not isinstance(raw, list):
        return []
    out: list[dict[str, str]] = []
    seen: set[str] = set()
    for item in raw:
        if len(out) >= MAX_NOTES_PER_TURN:
            break
        if not isinstance(item, dict):
            continue
        text = _clean_line(item.get("text"), MAX_NOTE_TEXT_CHARS)
        if not text:
            continue
        norm = normalize_note_text(text)
        if not norm or norm in seen:
            continue
        seen.add(norm)
        topic = _clean_line(item.get("topic"), MAX_NOTE_TOPIC_CHARS) or "general"
        evidence = _clean_line(item.get("evidence"), MAX_NOTE_EVIDENCE_CHARS)
        out.append({"topic": topic, "text": text, "evidence": evidence})
    return out


def _read_text_with_bom_retry(path: Path, *, strict: bool = False) -> tuple[Optional[str], bool]:
    """Read UTF-8 text returning `(text_or_none, had_utf8_bom)`, preserving raw line endings (`newline=''`)."""
    last_exc: Optional[BaseException] = None
    for _ in range(20):
        try:
            raw = path.read_bytes()
            had_bom = raw.startswith(b"\xef\xbb\xbf")
            if had_bom:
                raw = raw[3:]
            return raw.decode("utf-8"), had_bom
        except FileNotFoundError:
            return None, False
        except PermissionError as exc:
            last_exc = exc
            time.sleep(0.05)
        except (OSError, UnicodeDecodeError) as exc:
            if strict:
                raise
            return None, False
    if strict and last_exc is not None:
        raise last_exc
    return None, False


def _read_text_retry(path: Path, *, strict: bool = False) -> Optional[str]:
    """Read UTF-8 text (tolerating BOM), retrying transient Windows sharing violations."""
    text, _ = _read_text_with_bom_retry(path, strict=strict)
    return text


def parse_inbox_markdown(content: str) -> list[dict[str, str]]:
    """Parse managed (and fallback plain bullet) entries from `notes_inbox.md`."""
    entries: list[dict[str, str]] = []
    used_ids: set[str] = set()
    lines = _split_lf(content.replace("\r\n", "\n"))
    i = 0
    while i < len(lines):
        stripped = lines[i].strip()
        if stripped.startswith(_META_PREFIX) and stripped.endswith(_META_SUFFIX):
            payload = stripped[len(_META_PREFIX): -len(_META_SUFFIX)].strip()
            try:
                obj = json.loads(payload)
            except ValueError:
                obj = None
            if isinstance(obj, dict):
                text = _clean_line(obj.get("text"), MAX_NOTE_TEXT_CHARS)
                if text:
                    norm = normalize_note_text(text)
                    raw_id = str(obj.get("id") or "").strip().lower()
                    nid = raw_id if (raw_id and re.fullmatch(r"[0-9a-f]{6,20}(?:-\d+)?", raw_id) and raw_id not in used_ids) else _make_note_id(norm, used_ids)
                    used_ids.add(nid)
                    entries.append({
                        "id": nid,
                        "topic": _clean_line(obj.get("topic"), MAX_NOTE_TOPIC_CHARS) or "general",
                        "text": text,
                        "evidence": _clean_line(obj.get("evidence"), MAX_NOTE_EVIDENCE_CHARS),
                        "job_id": _clean_line(obj.get("job_id"), 64),
                        "date": _clean_line(obj.get("date"), 32),
                    })
                    # Skip the paired display bullet line immediately following the metadata comment.
                    if i + 1 < len(lines) and lines[i + 1].lstrip().startswith("- "):
                        i += 2
                        continue
            i += 1
            continue
        m = _FALLBACK_BULLET_RE.match(lines[i])
        if m:
            raw_id = (m.group(1) or "").strip().lower()
            topic = _clean_line(m.group(2), MAX_NOTE_TOPIC_CHARS) or "general"
            text = _clean_line(m.group(3), MAX_NOTE_TEXT_CHARS)
            if text:
                norm = normalize_note_text(text)
                nid = raw_id if (raw_id and raw_id not in used_ids) else _make_note_id(norm, used_ids)
                used_ids.add(nid)
                entries.append({
                    "id": nid,
                    "topic": topic,
                    "text": text,
                    "evidence": "",
                    "job_id": "",
                    "date": "",
                })
        i += 1
    return entries


def render_inbox_markdown(entries: list[dict[str, str]]) -> str:
    if not entries:
        return _INBOX_HEADER + "\n_(no pending notes)_\n"
    blocks = [_INBOX_HEADER.rstrip("\n"), ""]
    for entry in entries:
        clean_entry = {
            "id": str(entry["id"]),
            "topic": str(entry.get("topic") or "general"),
            "text": str(entry["text"]),
            "evidence": str(entry.get("evidence") or ""),
            "job_id": str(entry.get("job_id") or ""),
            "date": str(entry.get("date") or ""),
        }
        blocks.append(_encode_meta(clean_entry))
        blocks.append(_format_inbox_bullet(clean_entry))
    return "\n".join(blocks) + "\n"


def list_inbox_notes(workspace_dir: Path) -> list[dict[str, str]]:
    """Read pending suggestions from `<workspace>/.workfusion/notes_inbox.md` (no lock needed with atomic replace)."""
    content = _read_text_retry(inbox_path(workspace_dir))
    if not content:
        return []
    return parse_inbox_markdown(content)


def count_inbox_notes(workspace_dirs: Iterable[Path]) -> int:
    """Count total pending inbox notes across unique workspace directories. Never raises."""
    seen_ws: set[str] = set()
    total = 0
    for ws in workspace_dirs:
        try:
            key = os.path.normcase(str(Path(ws).resolve()))
        except OSError:
            key = os.path.normcase(str(ws))
        if key in seen_ws:
            continue
        seen_ws.add(key)
        try:
            p = inbox_path(Path(ws))
            if p.is_file():
                total += len(list_inbox_notes(Path(ws)))
        except OSError:
            continue
    return total


def _find_learned_facts_section(lines: list[str]) -> tuple[Optional[int], int]:
    """Locate `(heading_idx, section_end)` for `## Learned facts`, skipping fences and HTML comments."""
    in_fence = False
    fence_char = ""
    fence_len = 0
    in_html_comment = False
    heading_idx: Optional[int] = None
    section_end = len(lines)

    for idx, ln in enumerate(lines):
        if in_html_comment:
            if "-->" in ln:
                in_html_comment = False
            continue
        fm = _FENCE_RE.match(ln)
        if fm:
            marker = fm.group(1)
            if not in_fence:
                in_fence = True
                fence_char = marker[0]
                fence_len = len(marker)
            elif marker[0] == fence_char and len(marker) >= fence_len and ln.strip() == marker:
                in_fence = False
                fence_char = ""
                fence_len = 0
            continue
        if in_fence:
            continue
        stripped = ln.lstrip()
        if stripped.startswith("<!--"):
            if "-->" not in stripped[4:]:
                in_html_comment = True
            continue
        if heading_idx is None:
            if _LEARNED_HEADING_RE.match(ln):
                heading_idx = idx
        elif _HEADING_L12_RE.match(ln):
            section_end = idx
            break
    return heading_idx, section_end


def _learned_facts_norms_in_file(path: Path) -> set[str]:
    """Return normalized bullet texts currently under `## Learned facts` in `path` (empty if absent/unreadable)."""
    txt = _read_text_retry(path, strict=False)
    if not txt:
        return set()
    lines = _split_lf(txt.replace("\r\n", "\n"))
    h_idx, s_end = _find_learned_facts_section(lines)
    if h_idx is None:
        return set()
    norms: set[str] = set()
    for ln in lines[h_idx + 1: s_end]:
        bn = _extract_bullet_norm_text(ln)
        if bn:
            norms.add(bn)
    return norms


def append_notes_suggestions(
    workspace_dir: Path,
    suggestions: Any,
    *,
    job_id: str,
    date_utc: Optional[str] = None,
    lock_timeout: float = 15.0,
) -> list[dict[str, str]]:
    """Atomically append deduplicated `notes_suggestions` to `<workspace>/.workfusion/notes_inbox.md`.

    Skips suggestions already in the inbox, previously accepted/rejected (recorded in
    `notes_inbox_seen.json`), or already present under `## Learned facts` in `<workspace>/GEMINI.md`.
    Returns the list of newly added entries (empty if none or all duplicates).
    """
    cleaned = sanitize_suggestions(suggestions)
    if not cleaned:
        return []
    date_str = (date_utc or time.strftime("%Y-%m-%d", time.gmtime())).strip()
    jid_str = _clean_line(job_id, 64)
    ws = Path(workspace_dir)
    path = inbox_path(ws)
    lock = FileLock(inbox_lock_path(ws))
    if not lock.acquire(timeout=lock_timeout):
        raise TimeoutError(f"Could not acquire notes inbox lock {lock.path}")
    try:
        existing_content = _read_text_retry(path, strict=True) or ""
        entries = parse_inbox_markdown(existing_content) if existing_content else []
        existing_norms = {normalize_note_text(e["text"]) for e in entries}
        existing_norms |= _learned_facts_norms_in_file(ws / "GEMINI.md")
        acc_h, rej_h = _read_seen_hashes(ws)
        seen_hashes = set(acc_h) | set(rej_h)
        used_ids = {e["id"] for e in entries}
        added: list[dict[str, str]] = []
        for item in cleaned:
            norm = normalize_note_text(item["text"])
            if norm in existing_norms or _note_hash(norm) in seen_hashes:
                continue
            existing_norms.add(norm)
            nid = _make_note_id(norm, used_ids)
            used_ids.add(nid)
            rec = {
                "id": nid,
                "topic": item["topic"],
                "text": item["text"],
                "evidence": item["evidence"],
                "job_id": jid_str,
                "date": date_str,
            }
            entries.append(rec)
            added.append(rec)
        if added:
            atomic_write_text(path, render_inbox_markdown(entries))
        return added
    finally:
        lock.release()


def insert_bullets_under_learned_facts(
    existing_text: Optional[str], entries: list[dict[str, str]]
) -> tuple[str, int]:
    """Return `(updated_markdown, added_count)` inserting bullets under `## Learned facts`.

    Creates the `## Learned facts` heading when absent, ignores headings inside fenced code blocks,
    and skips bullets whose normalized text is already present inside that section.
    """
    if not entries:
        return existing_text or "", 0
    if existing_text is None or not existing_text.strip():
        lines = [LEARNED_FACTS_HEADING, ""]
        seen_norms: set[str] = set()
        added = 0
        for e in entries:
            norm = normalize_note_text(e["text"])
            if norm in seen_norms:
                continue
            seen_norms.add(norm)
            lines.append(_format_target_bullet(e))
            added += 1
        return "\n".join(lines) + "\n", added

    lines = _split_lf(existing_text)
    heading_idx, section_end = _find_learned_facts_section(lines)

    if heading_idx is None:
        # Append a new section at EOF with clean blank-line separation.
        base = list(lines)
        while base and not base[-1].strip():
            base.pop()
        new_bullets: list[str] = []
        seen_norms = set()
        for e in entries:
            norm = normalize_note_text(e["text"])
            if norm in seen_norms:
                continue
            seen_norms.add(norm)
            new_bullets.append(_format_target_bullet(e))
        out_lines = base + ["", LEARNED_FACTS_HEADING, ""] + new_bullets
        return "\n".join(out_lines) + "\n", len(new_bullets)

    # Deduplicate against bullets already present under `## Learned facts`.
    sec_norms: set[str] = set()
    for ln in lines[heading_idx + 1: section_end]:
        bn = _extract_bullet_norm_text(ln)
        if bn:
            sec_norms.add(bn)
    new_bullets = []
    for e in entries:
        norm = normalize_note_text(e["text"])
        if norm in sec_norms:
            continue
        sec_norms.add(norm)
        new_bullets.append(_format_target_bullet(e))
    if not new_bullets:
        suffix = "\n" if not existing_text.endswith("\n") else ""
        return existing_text + suffix, 0

    # Insert right after the last non-blank line inside the section.
    last_nonblank = heading_idx
    for idx in range(heading_idx + 1, section_end):
        if lines[idx].strip():
            last_nonblank = idx
    before = lines[: last_nonblank + 1]
    after = lines[last_nonblank + 1:]
    if last_nonblank == heading_idx:
        # Section currently empty: put a blank line after heading before first bullet if followed by nothing/blank.
        while after and not after[0].strip():
            after.pop(0)
        mid = [""] + new_bullets
        if after:
            mid.append("")
        out_lines = before + mid + after
    else:
        out_lines = before + new_bullets + after
    return "\n".join(out_lines) + "\n", len(new_bullets)


def _normalize_id_list(ids: Iterable[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for raw in ids:
        if raw is None or isinstance(raw, bool):
            continue
        s = str(raw).strip().lower()
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    return out


def accept_inbox_notes(
    workspace_dir: Path,
    ids: Iterable[str],
    *,
    target_file: Optional[Path] = None,
    locks_dir: Optional[Path] = None,
    lock_timeout: float = 15.0,
) -> dict[str, Any]:
    """Append accepted notes as bullets under `## Learned facts` in `target_file` and remove from inbox.

    Writes the target file atomically BEFORE removing entries from `notes_inbox.md` so a failed write
    to the target never loses inbox items.
    """
    req_ids = _normalize_id_list(ids)
    if not req_ids:
        raise ValueError("At least one note id is required for accept.")
    ws = Path(workspace_dir).resolve()
    if target_file is None:
        target = (ws / "GEMINI.md").resolve()
    else:
        tf = Path(target_file).expanduser()
        target = (ws / tf).resolve() if not tf.is_absolute() else tf.resolve()
    if target.exists() and target.is_dir():
        raise ValueError(f"Target path is a directory, not a file: '{target}'")

    path = inbox_path(ws)
    in_lock = FileLock(inbox_lock_path(ws))
    if not in_lock.acquire(timeout=lock_timeout):
        raise TimeoutError(f"Could not acquire notes inbox lock {in_lock.path}")
    target_lock: Optional[FileLock] = None
    try:
        if locks_dir is not None:
            thash = hashlib.sha1(os.path.normcase(str(target)).encode("utf-8")).hexdigest()[:12]
            target_lock = FileLock(Path(locks_dir) / f"notes_target_{thash}.lock")
            if not target_lock.acquire(timeout=lock_timeout):
                raise TimeoutError(f"Could not acquire target file lock {target_lock.path}")
        existing_content = _read_text_retry(path, strict=True) or ""
        entries = parse_inbox_markdown(existing_content) if existing_content else []
        by_id = {e["id"].lower(): e for e in entries}
        accepted: list[dict[str, str]] = []
        not_found: list[str] = []
        for rid in req_ids:
            hit = by_id.get(rid)
            if hit is not None:
                accepted.append(hit)
            else:
                not_found.append(rid)
        written_count = 0
        if accepted:
            try:
                existing_target, had_bom = _read_text_with_bom_retry(target, strict=True)
            except UnicodeDecodeError as exc:
                raise ValueError(f"Target file '{target}' is not valid UTF-8: {exc}") from exc
            newline = "\r\n" if (existing_target is not None and "\r\n" in existing_target) else "\n"
            normalized_existing = existing_target.replace("\r\n", "\n") if existing_target is not None else None
            updated_md, written_count = insert_bullets_under_learned_facts(normalized_existing, accepted)
            if existing_target is None or written_count > 0:
                atomic_write_text(
                    target, updated_md, newline=newline,
                    encoding="utf-8-sig" if had_bom else "utf-8",
                )
            _record_seen_hashes(ws, "accepted", (normalize_note_text(e["text"]) for e in accepted))
            acc_set = {e["id"].lower() for e in accepted}
            remaining = [e for e in entries if e["id"].lower() not in acc_set]
            atomic_write_text(path, render_inbox_markdown(remaining))
        else:
            remaining = entries
        return {
            "action": "accept",
            "workspace_dir": str(ws),
            "inbox_file": str(path),
            "target": str(target),
            "accepted": accepted,
            "accepted_ids": [e["id"] for e in accepted],
            "written_to_target": written_count,
            "skipped_duplicates_in_target": len(accepted) - written_count,
            "not_found": not_found,
            "remaining": len(remaining),
        }
    finally:
        if target_lock is not None:
            target_lock.release()
        in_lock.release()


def reject_inbox_notes(
    workspace_dir: Path,
    ids: Iterable[str],
    *,
    lock_timeout: float = 15.0,
) -> dict[str, Any]:
    """Remove rejected/cleared note IDs from `<workspace>/.workfusion/notes_inbox.md` atomically."""
    req_ids = _normalize_id_list(ids)
    if not req_ids:
        raise ValueError("At least one note id is required for reject.")
    ws = Path(workspace_dir).resolve()
    path = inbox_path(ws)
    lock = FileLock(inbox_lock_path(ws))
    if not lock.acquire(timeout=lock_timeout):
        raise TimeoutError(f"Could not acquire notes inbox lock {lock.path}")
    try:
        existing_content = _read_text_retry(path, strict=True) or ""
        entries = parse_inbox_markdown(existing_content) if existing_content else []
        by_id = {e["id"].lower(): e for e in entries}
        rejected: list[dict[str, str]] = []
        not_found: list[str] = []
        for rid in req_ids:
            hit = by_id.get(rid)
            if hit is not None:
                rejected.append(hit)
            else:
                not_found.append(rid)
        if rejected:
            _record_seen_hashes(ws, "rejected", (normalize_note_text(e["text"]) for e in rejected))
            rej_set = {e["id"].lower() for e in rejected}
            remaining = [e for e in entries if e["id"].lower() not in rej_set]
            atomic_write_text(path, render_inbox_markdown(remaining))
        else:
            remaining = entries
        return {
            "action": "reject",
            "workspace_dir": str(ws),
            "inbox_file": str(path),
            "rejected": rejected,
            "rejected_ids": [e["id"] for e in rejected],
            "not_found": not_found,
            "remaining": len(remaining),
        }
    finally:
        lock.release()


def format_notes_list(entries: list[dict[str, str]], path: Path) -> str:
    if not entries:
        return f"Notes inbox ({path}): 0 pending.\n"
    lines = [f"Notes inbox ({path}): {len(entries)} pending:"]
    for e in entries:
        ev = f" | evidence: {e['evidence']}" if e.get("evidence") else ""
        src_bits = [b for b in (e.get("job_id") or "", e.get("date") or "") if b]
        src = f" ({', '.join(src_bits)})" if src_bits else ""
        lines.append(f"  [{e['id']}] {e['topic']}: {e['text']}{ev}{src}")
    return "\n".join(lines) + "\n"
