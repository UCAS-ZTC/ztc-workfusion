"""Stage C tests: notes inbox, brief templates, workstream files, priority slot, park_resume_model."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from ztc_workfusion.brief_templates import (
    BUILTIN_BRIEFS_DIR,
    BUILTIN_TEMPLATE_NAMES,
    TASK_SLOT,
    expand_brief_template,
    list_available_templates,
)
from ztc_workfusion.config import (
    DEFAULT_RESERVED_SLOTS,
    MAX_RESERVED_SLOTS,
    WorkfusionConfig,
    allowed_slot_indices,
    effective_reserved_slots,
    normalize_priority,
)
from ztc_workfusion.fsutil import FileLock, atomic_write_json
from ztc_workfusion.job_manager import JobManager
from ztc_workfusion.jobstore import JobFiles, read_status, session_slug
from ztc_workfusion.notes_inbox import (
    MAX_NOTE_TEXT_CHARS,
    MAX_NOTES_PER_TURN,
    accept_inbox_notes,
    append_notes_suggestions,
    inbox_path,
    insert_bullets_under_learned_facts,
    list_inbox_notes,
    reject_inbox_notes,
)
from ztc_workfusion.runner import _acquire_slot_lock, StatusWriter
from ztc_workfusion.server import build_instructions, create_server
from ztc_workfusion.workstreams import (
    format_workstreams_overview,
    read_workstream_detail,
    rebuild_all_workstreams,
    update_workstream,
    workstream_files,
)

from test_park import _make_config as _park_config
from test_park import _patch_spawn_with_fake_probe, _wait_until, _write_probe
from test_workfusion import REPO_ROOT, _config, _wait


def _cli_env() -> dict[str, str]:
    return {**os.environ, "PYTHONPATH": str(REPO_ROOT / "src"), "ZTC_WF_LOCAL_ENV": "off", "PYTHONUTF8": "1"}


# ======================================================================================
# 1. Notes inbox
# ======================================================================================

def test_schema_includes_optional_notes_suggestions() -> None:
    schema = json.loads((REPO_ROOT / "schemas" / "cv_report_schema.json").read_text(encoding="utf-8"))
    assert schema["required"] == ["outcome", "summary"]
    ns = schema["properties"]["notes_suggestions"]
    assert ns["type"] == "array"
    item_props = ns["items"]["properties"]
    assert {"topic", "text", "evidence"} <= set(item_props)
    assert set(ns["items"]["required"]) == {"topic", "text", "evidence"}


def test_notes_dedup_caps_and_comment_escaping(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    long_text = "A" * 500
    batch = [
        {"topic": "env", "text": "Use  /opt/venv/bin/python3 for training.", "evidence": "scripts/run.sh:4"},
        {"topic": "env", "text": "use /opt/venv/bin/python3 for training", "evidence": "dup with case/punct"},
        {"topic": "quirk", "text": "Marker --> must not break HTML <!-- comments -->", "evidence": "cmd `x --> y`"},
        {"topic": "long", "text": long_text, "evidence": "ev"},
        {"topic": "empty", "text": "   ", "evidence": "ignored"},
        "not-a-dict",
    ]
    # Add extra distinct items so total exceeds MAX_NOTES_PER_TURN (10).
    for i in range(15):
        batch.append({"topic": f"t{i}", "text": f"Distinct reusable fact number {i}", "evidence": f"f{i}.py"})

    added = append_notes_suggestions(ws, batch, job_id="wf_20261206_100000_aaa111", date_utc="2026-12-06")
    assert len(added) == MAX_NOTES_PER_TURN
    listed = list_inbox_notes(ws)
    assert len(listed) == MAX_NOTES_PER_TURN
    assert any("--> must not break HTML <!-- comments -->" in e["text"] for e in listed)
    assert all(len(e["text"]) <= MAX_NOTE_TEXT_CHARS for e in listed)
    assert all(e["job_id"] == "wf_20261206_100000_aaa111" and e["date"] == "2026-12-06" for e in listed)

    # Re-appending normalized duplicate adds nothing.
    again = append_notes_suggestions(
        ws,
        [{"topic": "other", "text": "  USE /opt/venv/bin/python3   for training; ", "evidence": "x"}],
        job_id="wf_20261206_100100_bbb222",
        date_utc="2026-12-06",
    )
    assert again == []
    assert len(list_inbox_notes(ws)) == MAX_NOTES_PER_TURN


def test_notes_concurrent_multiprocess_append(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    script = tmp_path / "append_worker.py"
    script.write_text(
        "import sys; from pathlib import Path\n"
        "from ztc_workfusion.notes_inbox import append_notes_suggestions\n"
        "ws = Path(sys.argv[1]); wid = int(sys.argv[2])\n"
        "items = [\n"
        "  {'topic': 'shared', 'text': 'Shared fact across all runners', 'evidence': 'shared.md'},\n"
        "  {'topic': 'w', 'text': f'Unique fact from worker {wid} item A', 'evidence': f'w{wid}a'},\n"
        "  {'topic': 'w', 'text': f'Unique fact from worker {wid} item B', 'evidence': f'w{wid}b'},\n"
        "]\n"
        "append_notes_suggestions(ws, items, job_id=f'wf_20261206_1000{wid:02d}_abc{wid:03d}', date_utc='2026-12-06')\n",
        encoding="utf-8",
    )
    env = _cli_env()
    n_workers = 6
    procs = [
        subprocess.Popen([sys.executable, str(script), str(ws), str(i)], env=env)
        for i in range(n_workers)
    ]
    for p in procs:
        assert p.wait(timeout=30) == 0

    notes = list_inbox_notes(ws)
    # 1 shared (deduplicated) + 2 unique per worker
    assert len(notes) == 1 + 2 * n_workers
    texts = {n["text"] for n in notes}
    assert "Shared fact across all runners" in texts
    for i in range(n_workers):
        assert f"Unique fact from worker {i} item A" in texts
        assert f"Unique fact from worker {i} item B" in texts


def test_notes_accept_reject_into_temp_gemini_md_and_fences(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    added = append_notes_suggestions(
        ws,
        [
            {"topic": "paths", "text": "Dataset cache lives at /data/cache_v2", "evidence": "train.py:12"},
            {"topic": "gq", "text": "Set NCCL_P2P_DISABLE=1 for multi-GPU jobs", "evidence": "run.sh:3"},
            {"topic": "junk", "text": "Ephemeral observation to reject", "evidence": "tmp"},
        ],
        job_id="wf_20261206_101000_abc123",
        date_utc="2026-12-06",
    )
    id_paths, id_gq, id_junk = [e["id"] for e in added]

    # Target with fenced example heading + real ## Learned facts + following section (CRLF).
    target = tmp_path / "TEMP_GEMINI.md"
    initial = (
        "# Project Rules\r\n\r\n"
        "```markdown\r\n"
        "## Learned facts\r\n"
        "- example inside code fence\r\n"
        "```\r\n\r\n"
        "## Learned facts\r\n\r\n"
        "- **env**: Existing bullet\r\n\r\n"
        "## Next section\r\n"
        "Keep me intact.\r\n"
    )
    target.write_bytes(initial.encode("utf-8"))

    # Accepting to a directory refuses and does NOT remove inbox items.
    with pytest.raises(ValueError, match="directory"):
        accept_inbox_notes(ws, [id_paths], target_file=tmp_path)
    assert len(list_inbox_notes(ws)) == 3

    res = accept_inbox_notes(ws, [id_paths, "deadbeef"], target_file=target, locks_dir=tmp_path / "locks")
    assert res["accepted_ids"] == [id_paths]
    assert res["not_found"] == ["deadbeef"]
    assert res["written_to_target"] == 1
    assert res["remaining"] == 2
    assert not (ws / "GEMINI.md").exists()  # only explicit target edited

    raw_bytes = target.read_bytes()
    assert b"\r\n" in raw_bytes  # preserved CRLF
    txt = raw_bytes.decode("utf-8").replace("\r\n", "\n")
    # Bullet placed inside the REAL section, BEFORE ## Next section, NOT inside code fence.
    fence_end = txt.index("```\n\n## Learned facts")
    bullet_pos = txt.index("Dataset cache lives at /data/cache_v2")
    next_pos = txt.index("## Next section")
    assert fence_end < bullet_pos < next_pos
    assert "Keep me intact." in txt

    # Re-appending an already-accepted note is blocked by notes_inbox_seen.json tombstones.
    re_added = append_notes_suggestions(
        ws, [{"topic": "paths", "text": "Dataset cache lives at /data/cache_v2", "evidence": "train.py:12"}],
        job_id="wf_20261206_101500_def456", date_utc="2026-12-06",
    )
    assert re_added == []

    # Simulate crash between writing target and removing from inbox: direct re-insert deduplicates cleanly.
    dup_md, dup_n = insert_bullets_under_learned_facts(
        target.read_text(encoding="utf-8").replace("\r\n", "\n"),
        [{"topic": "paths", "text": "Dataset cache lives at /data/cache_v2", "evidence": "train.py:12",
          "job_id": "wf_20261206_101500_def456", "date": "2026-12-06"}],
    )
    assert dup_n == 0
    assert dup_md.count("Dataset cache lives at /data/cache_v2") == 1

    # Target without ## Learned facts heading creates one at EOF.
    fresh = tmp_path / "FRESH_GEMINI.md"
    fresh.write_text("# Fresh\n\nSome text.\n", encoding="utf-8")
    res2 = accept_inbox_notes(ws, [id_gq], target_file=fresh)
    assert res2["written_to_target"] == 1
    ftxt = fresh.read_text(encoding="utf-8")
    assert "## Learned facts\n\n- **gq**: Set NCCL_P2P_DISABLE=1" in ftxt

    # Reject removes remaining item AND tombstones it so later turns do not resurrect it.
    rej = reject_inbox_notes(ws, [id_junk])
    assert rej["rejected_ids"] == [id_junk] and rej["remaining"] == 0
    assert list_inbox_notes(ws) == []
    assert append_notes_suggestions(
        ws, [{"topic": "junk", "text": "Ephemeral observation to reject", "evidence": "repeat"}],
        job_id="wf_20261206_102000_fedcba", date_utc="2026-12-06",
    ) == []

    # Suggestions already present under ## Learned facts in <ws>/GEMINI.md are also skipped.
    (ws / "GEMINI.md").write_text("# Rules\n\n## Learned Facts ##\n\n- **env**: Pre-existing workspace fact\n", encoding="utf-8")
    assert append_notes_suggestions(
        ws, [{"topic": "env", "text": "Pre-existing workspace fact.", "evidence": "ev"}],
        job_id="wf_20261206_102100_111222", date_utc="2026-12-06",
    ) == []

    # Preserve UTF-8 BOM, Unicode line separators (\u2028) / form feed (\x0c), and ignore HTML comments + indented code.
    bom_target = tmp_path / "BOM_GEMINI.md"
    bom_body = (
        "# Rules\n"
        "keep\u2028same\x0cline\n"
        "<!--\n## Learned facts\n-->\n"
        "    ## Learned facts\n\n"
        "## Learned Facts ##\n\n"
        "- **a*b**: Old note (evidence: fn(x))\n"
    )
    bom_target.write_bytes(b"\xef\xbb\xbf" + bom_body.encode("utf-8"))
    new_b = append_notes_suggestions(
        ws, [{"topic": "t", "text": "BOM-safe note", "evidence": "fn(y)"}],
        job_id="wf_20261206_102200_333444", date_utc="2026-12-06",
    )
    accept_inbox_notes(ws, [new_b[0]["id"]], target_file=bom_target)
    bom_raw = bom_target.read_bytes()
    assert bom_raw.startswith(b"\xef\xbb\xbf")
    bom_out = bom_raw[3:].decode("utf-8")
    assert "keep\u2028same\x0cline\n" in bom_out
    assert bom_out.index("## Learned Facts ##") < bom_out.index("BOM-safe note")

    # Brand new nonexistent target file also works via insert_bullets_under_learned_facts.
    created, n = insert_bullets_under_learned_facts(None, [{"topic": "t", "text": "New fact", "evidence": "e", "job_id": "wf_x", "date": "2026-12-06"}])
    assert n == 1 and created.startswith("## Learned facts\n\n- **t**: New fact")


@pytest.mark.asyncio
async def test_notes_runner_end_to_end_cli_mcp_and_digest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _config(tmp_path)
    ws = Path(cfg.default_workspace)  # type: ignore[arg-type]
    mcp, mgr = create_server(cfg)

    monkeypatch.setenv("FAKE_AGY_MODE", "clean_success")
    monkeypatch.setenv(
        "FAKE_AGY_NOTES_JSON",
        json.dumps([
            {"topic": "scripts", "text": "Use scripts/eval_fast.py for quick checks", "evidence": "scripts/eval_fast.py"},
            {"topic": "env", "text": "Export PYTHONUTF8=1 on Windows shells", "evidence": "cli.py:1"},
        ]),
    )
    sub = await mgr.submit_task("Survey", "Inspect scripts", read_only=True, fuse_review="off")
    prompt_md = (Path(sub["job_dir"]) / "prompt.md").read_text(encoding="utf-8")
    assert "notes_suggestions" in prompt_md
    res = await _wait(mgr, sub["job_id"])
    assert res["status"] == "SUCCESS"
    # Runner writes notes_inbox.md (never triggers readonly_file_write, never edits GEMINI.md).
    assert not any("file written outside" in f for f in res["verification"]["flags"])
    assert not (ws / "GEMINI.md").exists()
    assert inbox_path(ws).is_file()

    # Digest shows "2 new notes in inbox" even after marking finished job seen.
    d1 = mgr.digest(scope="all", mark_seen=True)
    assert "2 new notes in inbox" in d1
    d2 = mgr.digest(scope="all", include_running=False, mark_seen=False)
    assert "2 new notes in inbox" in d2

    # MCP tool wf_notes list / accept / reject.
    tools = {t.name: t for t in await mcp.list_tools()}
    assert "wf_notes" in tools
    assert {"action", "ids", "workspace_dir", "target"} <= set(tools["wf_notes"].input_schema["properties"])
    ok_l, listed = mgr.notes_action("list")
    assert ok_l and listed["count"] == 2
    id1, id2 = listed["notes"][0]["id"], listed["notes"][1]["id"]

    # CLI list, --to without --accept -> exit 2, --accept --to temp file, --clear-ids.
    env = _cli_env()
    r_list = subprocess.run(
        [sys.executable, "-m", "ztc_workfusion.cli", "notes", "--workspace", str(ws), "--state-dir", str(cfg.state_dir)],
        capture_output=True, text=True, env=env, cwd=str(REPO_ROOT),
    )
    assert r_list.returncode == 0 and id1 in r_list.stdout and id2 in r_list.stdout

    r_bad = subprocess.run(
        [sys.executable, "-m", "ztc_workfusion.cli", "notes", "--workspace", str(ws), "--to", str(tmp_path / "x.md")],
        capture_output=True, text=True, env=env, cwd=str(REPO_ROOT),
    )
    assert r_bad.returncode == 2

    out_gemini = tmp_path / "accepted_GEMINI.md"
    r_acc = subprocess.run(
        [sys.executable, "-m", "ztc_workfusion.cli", "notes", "--workspace", str(ws),
         "--accept", id1, "--to", str(out_gemini), "--state-dir", str(cfg.state_dir)],
        capture_output=True, text=True, env=env, cwd=str(REPO_ROOT),
    )
    assert r_acc.returncode == 0
    assert "## Learned facts" in out_gemini.read_text(encoding="utf-8")
    assert "1 new notes in inbox" in mgr.digest(scope="all", include_running=False, mark_seen=False)

    r_clr = subprocess.run(
        [sys.executable, "-m", "ztc_workfusion.cli", "notes", "--workspace", str(ws),
         "--clear-ids", id2, "--state-dir", str(cfg.state_dir)],
        capture_output=True, text=True, env=env, cwd=str(REPO_ROOT),
    )
    assert r_clr.returncode == 0
    assert "new notes in inbox" not in mgr.digest(scope="all", include_running=False, mark_seen=False)


# ======================================================================================
# 2. Brief templates
# ======================================================================================

def test_builtin_brief_templates_exist_and_bounded() -> None:
    avail = list_available_templates()
    assert set(BUILTIN_TEMPLATE_NAMES) <= set(avail)
    for name in BUILTIN_TEMPLATE_NAMES:
        p = BUILTIN_BRIEFS_DIR / f"{name}.md"
        raw = p.read_bytes()
        assert len(raw) <= 2500, f"{name}.md is {len(raw)} bytes (must be <= 2.5 KB)"
        text = raw.decode("utf-8")
        assert text.count(TASK_SLOT) == 1
        assert "source_file" in text and "notes_suggestions" in text
        assert "park" in text.lower()
        assert "What not to touch" in text


def test_brief_template_verbatim_override_and_errors(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    tricky_spec = (
        "  Preserve indentation\n"
        "Format braces: {GPU} {0} {'a': 1}\n"
        "Regex escapes: \\1 \\g<0> D:\\new\\test\\1\n"
        "Shell vars: $HOME ${FOO} $(cmd)\n"
        "Literal token inside task: {{TASK}}\n"
    )
    res = expand_brief_template("readout", tricky_spec, workspace_dir=ws)
    assert res.name == "readout" and res.is_override is False
    assert tricky_spec in res.expanded
    assert "Pre-registered criteria only" in res.expanded

    # Workspace override wins over built-in with same name.
    ovr_dir = ws / ".workfusion" / "briefs"
    ovr_dir.mkdir(parents=True)
    (ovr_dir / "readout.md").write_text("CUSTOM READOUT HEADER\n{{TASK}}\nCUSTOM FOOTER\n", encoding="utf-8")
    (ovr_dir / "custom_one.md").write_text("CUSTOM ONLY\n{{TASK}}\n", encoding="utf-8")
    res_ovr = expand_brief_template("readout", tricky_spec, workspace_dir=ws)
    assert res_ovr.is_override is True
    assert res_ovr.expanded == f"CUSTOM READOUT HEADER\n{tricky_spec}\nCUSTOM FOOTER"
    assert tricky_spec in expand_brief_template("custom_one", tricky_spec, workspace_dir=ws).expanded

    # Missing {{TASK}} placeholder is rejected (cannot drop coordinator's text).
    (ovr_dir / "broken_missing.md").write_text("No placeholder here!\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing the required"):
        expand_brief_template("broken_missing", "important task", workspace_dir=ws)

    # Duplicate {{TASK}} placeholder is rejected.
    (ovr_dir / "broken_dup.md").write_text("{{TASK}}\nand\n{{TASK}}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="expected exactly 1"):
        expand_brief_template("broken_dup", "important task", workspace_dir=ws)

    # Unknown name and path traversal list available templates clearly.
    for bad in ("nonexistent", "../secret", "a/b", "", "   "):
        with pytest.raises(ValueError, match="Available templates:.*experiment.*readout"):
            expand_brief_template(bad, "x", workspace_dir=ws)


@pytest.mark.asyncio
async def test_submit_records_brief_template_in_spec_status_list(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_AGY_MODE", "clean_success")
    mgr = JobManager(_config(tmp_path))
    raw_sub = await mgr.submit_task("Raw", "Just do X", fuse_review="off")
    assert "brief_template" not in raw_sub
    raw_prompt = (Path(raw_sub["job_dir"]) / "prompt.md").read_text(encoding="utf-8")
    assert "Brief template:" not in raw_prompt and raw_prompt.endswith("## Task\n\nJust do X\n")

    t_spec = "Compare val/ap50 against >= 0.80 using {GPU} and D:\\dir\\1."
    sub = await mgr.submit_task("Readout job", t_spec, brief_template="readout", read_only=True, fuse_review="off")
    assert sub["brief_template"] == "readout"
    prompt = (Path(sub["job_dir"]) / "prompt.md").read_text(encoding="utf-8")
    assert "- Brief template: `readout`" in prompt
    assert "Hard rules above override any conflicting guidance in this brief template" in prompt
    assert t_spec in prompt
    spec = json.loads((Path(sub["job_dir"]) / "spec.json").read_text(encoding="utf-8"))
    assert spec["brief_template"] == "readout"

    with pytest.raises(ValueError, match="Unknown brief_template"):
        await mgr.submit_task("Bad", "Body", brief_template="nope")

    r_raw = await _wait(mgr, raw_sub["job_id"])
    r_tmpl = await _wait(mgr, sub["job_id"])
    assert "brief_template" not in r_raw
    assert r_tmpl["brief_template"] == "readout"
    rows = {r["job_id"]: r for r in mgr.list_jobs(limit=10)["jobs"]}
    assert rows[sub["job_id"]]["brief_template"] == "readout"
    assert "brief_template" not in rows[raw_sub["job_id"]]


# ======================================================================================
# 3. Workstream files
# ======================================================================================

@pytest.mark.asyncio
async def test_workstream_files_lifecycle_success_failure_keyless_and_rebuild(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _config(tmp_path)
    ws = Path(cfg.default_workspace)  # type: ignore[arg-type]
    mgr = JobManager(cfg)

    # Keyless job is skipped (no workstream file written) and explicitly writes session_key=None in index.
    monkeypatch.setenv("FAKE_AGY_MODE", "clean_success")
    kless = await mgr.submit_task("Keyless", "No session", fuse_review="off")
    await _wait(mgr, kless["job_id"])
    assert not cfg.workstreams_dir.exists() or not list(cfg.workstreams_dir.glob("*"))
    kless_idx = mgr.store.read_entry(kless["job_id"])
    assert kless_idx is not None and "session_key" in kless_idx and kless_idx["session_key"] is None

    # Turn 1: report_failed on session 'ws-alpha'.
    monkeypatch.setenv("FAKE_AGY_MODE", "report_failed")
    t1 = await mgr.submit_task(
        "Turn 1 fail", "Try patch", session_key="ws-alpha",
        write_scope=[str(ws / "src")], fuse_review="off",
    )
    r1 = await _wait(mgr, t1["job_id"])
    assert r1["status"] == "SUCCESS" and r1["report"]["outcome"] == "failed"

    md_p, json_p = workstream_files(cfg.state_dir, "ws-alpha")
    assert md_p.is_file() and json_p.is_file()
    d1 = json.loads(json_p.read_text(encoding="utf-8"))
    assert d1["session_key"] == "ws-alpha"
    assert d1["current_state"] == "idle"
    assert d1["turn_count"] == 1
    assert d1["turns"][0]["outcome"] == "failed"
    assert d1["write_scope"] == [(ws / "src").resolve().as_posix()]

    # Manual resolve updates [resolved] in workstream markdown.
    ok_res, _ = mgr.resolve_job(t1["job_id"], note="investigated")
    assert ok_res
    assert "[resolved]" in md_p.read_text(encoding="utf-8")

    # Turn 2: clean success on same session.
    monkeypatch.setenv("FAKE_AGY_MODE", "clean_success")
    t2 = await mgr.submit_task("Turn 2 ok", "Verify", session_key="ws-alpha", fuse_review="off")
    await _wait(mgr, t2["job_id"])
    d2 = json.loads(json_p.read_text(encoding="utf-8"))
    assert d2["turn_count"] == 2
    assert [t["job_id"] for t in d2["turns"]] == [t1["job_id"], t2["job_id"]]
    assert d2["current_state"] == "idle"
    assert all(len(t["summary"]) <= 160 for t in d2["turns"])

    # Seed a legacy v0.9.0 job (no session_key in index entry) with all Stage B2 re-check marks + issues.
    leg_id = "wf_20261206_090000_b2cafe"
    leg_dir = ws / ".workfusion" / "jobs" / leg_id
    leg_dir.mkdir(parents=True)
    now = time.time()
    atomic_write_json(leg_dir / "spec.json", {
        "job_id": leg_id, "task_title": "B2 readout", "session_key": "ws-beta",
        "workspace_dir": str(ws), "created_at": now - 120, "created_ns": int((now - 120) * 1e9),
    })
    atomic_write_json(leg_dir / "status.json", {
        "job_id": leg_id, "status": "SUCCESS", "title": "B2 readout", "session_key": "ws-beta",
        "created_at": now - 120, "started_at": now - 120, "finished_at": now - 60,
    })
    atomic_write_json(leg_dir / "full_result.json", {
        "job_id": leg_id, "status": "SUCCESS",
        "report": {
            "outcome": "partial",
            "summary": "S" * 250,
            "numbers": [
                {"name": "ok_m", "value": "0.91", "source": "a.json"},
                {"name": "bad_m", "value": "0.50", "source": "a.json"},
                {"name": "unr_m", "value": "0.40", "source": "b.json"},
                {"name": "raw_m", "value": "12", "source": "cmd"},
                {"name": "pct_m", "value": "85", "source": "a.json"},
            ],
            "open_issues": ["Need longer eval run"],
            "needs_decision": ["Approve arm B?"],
        },
        "verification": {
            "ok": False,
            "flags": ["number source mismatch bad_m"],
            "flag_details": [{"code": "number_source_mismatch", "severity": "blocking", "text": "mismatch"}],
            "flags_blocking": 1,
            "flags_info": 0,
            "numbers_on_source": [
                {"index": 0, "name": "ok_m", "status": "verified_on_source"},
                {"index": 1, "name": "bad_m", "status": "mismatch"},
                {"index": 2, "name": "unr_m", "status": "unreadable"},
                {"index": 3, "name": "raw_m", "status": "not_checked"},
                {"index": 4, "name": "pct_m", "status": "scale_mismatch"},
            ],
        },
    })
    # Deliberately omit session_key in index to simulate v0.9.0 history.
    mgr.store.register(leg_id, leg_dir, "B2 readout")

    # Add a stale orphaned workstream file to verify --rebuild prunes it.
    stale_md, stale_json = workstream_files(cfg.state_dir, "ws-gone")
    atomic_write_json(stale_json, {"version": 1, "session_key": "ws-gone", "slug": stale_json.stem})
    stale_md.write_text("# stale\n", encoding="utf-8")

    # Delete existing workstreams and rebuild via CLI.
    md_p.unlink()
    json_p.unlink()
    env = _cli_env()
    rb = subprocess.run(
        [sys.executable, "-m", "ztc_workfusion.cli", "workstreams", "--rebuild", "--state-dir", str(cfg.state_dir)],
        capture_output=True, text=True, env=env, cwd=str(REPO_ROOT),
    )
    assert rb.returncode == 0
    rb_data = json.loads(rb.stdout)
    assert sorted(rb_data["keys"]) == ["ws-alpha", "ws-beta"]
    assert rb_data["pruned"] == 1
    assert not stale_json.exists() and not stale_md.exists()

    beta_md, beta_json = workstream_files(cfg.state_dir, "ws-beta")
    beta_txt = beta_md.read_text(encoding="utf-8")
    assert "bad_m=0.50✗" in beta_txt
    assert "ok_m=0.91✓" in beta_txt
    assert "unr_m=0.40?" in beta_txt
    assert "raw_m=12–" in beta_txt
    assert "pct_m=85~scale" in beta_txt
    assert "blocking=1" in beta_txt
    assert "Need longer eval run" in beta_txt
    assert "Approve arm B?" in beta_txt
    beta_obj = json.loads(beta_json.read_text(encoding="utf-8"))
    assert len(beta_obj["turns"][0]["summary"]) <= 160

    # Overview and bounded detail (CLI + MCP).
    ov = format_workstreams_overview(cfg.state_dir, since_days=7, max_bytes=4000)
    assert "ws-alpha" in ov and "ws-beta" in ov
    found, detail, _ = read_workstream_detail(cfg.state_dir, "ws-beta", max_bytes=350)
    assert found and len(detail.encode("utf-8")) <= 350

    r_miss = subprocess.run(
        [sys.executable, "-m", "ztc_workfusion.cli", "workstreams", "no-such-key", "--state-dir", str(cfg.state_dir)],
        capture_output=True, text=True, env=env, cwd=str(REPO_ROOT),
    )
    assert r_miss.returncode == 2

    # Concurrent update stress across threads stays valid JSON/MD.
    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = [
            pool.submit(
                update_workstream,
                state_dir=cfg.state_dir,
                locks_dir=cfg.locks_dir,
                jobs_index_dir=cfg.jobs_index_dir,
                session_key="ws-alpha",
            )
            for _ in range(12)
        ]
        for f in futs:
            out = f.result()
            assert out is not None and out["turn_count"] == 2
    assert json.loads(json_p.read_text(encoding="utf-8"))["turn_count"] == 2


@pytest.mark.asyncio
async def test_workstream_file_tracks_park_and_resume_and_bounded_newest_turns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    probe_file = tmp_path / "probe.json"
    _write_probe(probe_file, {"gq": {"job_1": {"state": "running", "done": False}}})
    spawned: list[subprocess.Popen[Any]] = []
    _patch_spawn_with_fake_probe(monkeypatch, tmp_path, probe_file, spawned=spawned)
    cfg = _park_config(tmp_path, max_concurrent_jobs=2, stall_seconds=30.0, unattended_seconds=0)
    mgr = JobManager(cfg)
    try:
        monkeypatch.setenv("FAKE_AGY_MODE", "park_sequence")
        monkeypatch.setenv("FAKE_AGY_PARK_TIMES", "1")
        sub = await mgr.submit_task("Park WS", "Run remote", session_key="ws-park-track")
        jid = sub["job_id"]
        md_p, json_p = workstream_files(cfg.state_dir, "ws-park-track")
        await _wait_until(
            lambda: json_p.is_file() and json.loads(json_p.read_text(encoding="utf-8")).get("current_state") == "parked",
            timeout=15.0,
        )
        parked_ws = json.loads(json_p.read_text(encoding="utf-8"))
        assert "waiting on" in parked_ws["current_state_detail"]
        assert "job_1" in parked_ws["current_state_detail"]
        assert "parked" in md_p.read_text(encoding="utf-8")

        _write_probe(probe_file, {"gq": {"job_1": {"state": "done", "done": True, "exit_code": 0}}})
        res = await mgr.poll_task(jid, wait_seconds=15)
        assert res["status"] == "SUCCESS"
        done_ws = json.loads(json_p.read_text(encoding="utf-8"))
        assert done_ws["current_state"] == "idle"
        assert done_ws["turns"][-1]["status"] == "SUCCESS"
    finally:
        for p in spawned:
            if p.poll() is None:
                p.kill()

    # Verify many turns trim OLDEST turns first when bounded.
    ws_dir = Path(cfg.default_workspace)  # type: ignore[arg-type]
    base_t = time.time() - 500
    for i in range(15):
        jid_i = f"wf_20261206_0100{i:02d}_ab00{i:02d}"
        jdir_i = ws_dir / ".workfusion" / "jobs" / jid_i
        jdir_i.mkdir(parents=True)
        atomic_write_json(jdir_i / "status.json", {
            "job_id": jid_i, "status": "SUCCESS", "title": f"Turn {i}", "session_key": "ws-many",
            "created_at": base_t + i * 10, "started_at": base_t + i * 10, "finished_at": base_t + i * 10 + 5,
        })
        atomic_write_json(jdir_i / "full_result.json", {
            "job_id": jid_i, "status": "SUCCESS",
            "report": {"outcome": "success", "summary": f"Turn marker #{i:02d} " + "x" * 90},
        })
        mgr.store.register(jid_i, jdir_i, f"Turn {i}", session_key="ws-many")
    rebuild_all_workstreams(state_dir=cfg.state_dir, locks_dir=cfg.locks_dir, jobs_index_dir=cfg.jobs_index_dir)
    ok, bounded, _ = read_workstream_detail(cfg.state_dir, "ws-many", max_bytes=900)
    assert ok and len(bounded.encode("utf-8")) <= 900
    assert "omitted" in bounded
    assert "Turn marker #14" in bounded  # newest turn retained
    assert "Turn marker #00" not in bounded  # oldest turn dropped first


# ======================================================================================
# 4. Priority slot reservation (additive 4+1)
# ======================================================================================

def test_priority_config_and_slot_index_matrix(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ZTC_WF_MAX_CONCURRENT", raising=False)
    monkeypatch.delenv("ZTC_WF_RESERVED_SLOTS", raising=False)
    cfg = WorkfusionConfig.from_env()
    assert cfg.max_concurrent_jobs == 4
    assert MAX_RESERVED_SLOTS == 1
    assert cfg.reserved_slots == DEFAULT_RESERVED_SLOTS == 1

    # Default additive 4+1: normal=[0,1,2,3], high=[4,0,1,2,3] (extra reserved slot probed first)
    assert allowed_slot_indices(4, 1, "normal") == [0, 1, 2, 3]
    assert allowed_slot_indices(4, 1, "high") == [4, 0, 1, 2, 3]
    assert allowed_slot_indices(4, 1, None) == [0, 1, 2, 3]  # missing priority -> normal

    # reserved=0 disables the extra slot (exact 4-slot behaviour)
    assert allowed_slot_indices(4, 0, "normal") == [0, 1, 2, 3]
    assert allowed_slot_indices(4, 0, "high") == [0, 1, 2, 3]

    # Clamp no longer depends on cap: cap=1 with reserved=1 yields 1 normal + 1 extra high slot
    monkeypatch.setenv("ZTC_WF_MAX_CONCURRENT", "1")
    monkeypatch.setenv("ZTC_WF_RESERVED_SLOTS", "1")
    cfg_c1 = WorkfusionConfig.from_env()
    assert cfg_c1.max_concurrent_jobs == 1 and cfg_c1.reserved_slots == 1
    assert allowed_slot_indices(1, 1, "normal") == [0]
    assert allowed_slot_indices(1, 1, "high") == [1, 0]

    # Env clamp: 2 -> 1, -1 -> 0, 0 -> 0
    monkeypatch.setenv("ZTC_WF_MAX_CONCURRENT", "4")
    monkeypatch.setenv("ZTC_WF_RESERVED_SLOTS", "2")
    assert WorkfusionConfig.from_env().reserved_slots == 1
    monkeypatch.setenv("ZTC_WF_RESERVED_SLOTS", "-1")
    assert WorkfusionConfig.from_env().reserved_slots == 0
    monkeypatch.setenv("ZTC_WF_RESERVED_SLOTS", "0")
    assert WorkfusionConfig.from_env().reserved_slots == 0

    # effective_reserved_slots clamps independently of cap to 0..MAX_RESERVED_SLOTS
    assert effective_reserved_slots(2) == 1
    assert effective_reserved_slots(99) == 1
    assert effective_reserved_slots(1) == 1
    assert effective_reserved_slots(0) == 0
    assert effective_reserved_slots(-1) == 0
    assert effective_reserved_slots(None) == 0
    assert effective_reserved_slots(True) == 0
    assert effective_reserved_slots("bad") == 0
    assert effective_reserved_slots(float("inf")) == 0
    assert allowed_slot_indices(4, 2, "high") == [4, 0, 1, 2, 3]
    assert allowed_slot_indices(4, -1, "high") == [0, 1, 2, 3]

    # Dataclass clamp to 0..MAX_RESERVED_SLOTS and invalid-type rejection
    assert _config(tmp_path, max_concurrent_jobs=4, reserved_slots=2).reserved_slots == 1
    assert _config(tmp_path, max_concurrent_jobs=4, reserved_slots=99).reserved_slots == 1
    assert _config(tmp_path, max_concurrent_jobs=4, reserved_slots=-1).reserved_slots == 0
    with pytest.raises(ValueError, match="reserved_slots"):
        _config(tmp_path, reserved_slots=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="reserved_slots"):
        _config(tmp_path, reserved_slots=float("inf"))  # type: ignore[arg-type]

    # Server instructions reflect additive 4+1 (and reserved=0) without "< cap"
    instr_on = build_instructions(_config(tmp_path, max_concurrent_jobs=4, reserved_slots=1))
    assert "at most 4 normal Gemini jobs plus 1 extra slot reserved for priority='high'" in instr_on
    assert "total 5" in instr_on and "< cap" not in instr_on
    instr_off = build_instructions(_config(tmp_path, max_concurrent_jobs=4, reserved_slots=0))
    assert "at most 4 normal Gemini jobs" in instr_off and "disabled" in instr_off and "< cap" not in instr_off

    # Validation
    assert normalize_priority(None) == "normal"
    assert normalize_priority("HIGH") == "high"
    for bad in ("urgent", "low", True, 1):
        with pytest.raises(ValueError, match="priority"):
            normalize_priority(bad)


@pytest.mark.asyncio
async def test_priority_4_normal_plus_1_high_starts_5th_normal_and_2nd_high_wait_and_reserved_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _config(tmp_path, max_concurrent_jobs=4, reserved_slots=1)
    mgr = JobManager(cfg)
    locks_dir = cfg.locks_dir
    locks_dir.mkdir(parents=True, exist_ok=True)
    gate = tmp_path / "hi1.gate"

    # Verify tool docstring reflects additive 4+1 and drops "< cap" wording.
    mcp, _ = create_server(cfg)
    tools = {t.name: t for t in await mcp.list_tools()}
    sub_desc = tools["wf_submit_task"].description or ""
    assert "< cap" not in sub_desc and "cap + reserved <= 5" in sub_desc

    # Hold slots 0, 1, 2, 3 (simulating 4 running normal jobs).
    held = [FileLock(locks_dir / f"slot_{i}.lock") for i in range(4)]
    for lk in held:
        assert lk.try_acquire()
    try:
        monkeypatch.setenv("FAKE_AGY_MODE", "clean_success")
        monkeypatch.setenv("FAKE_AGY_DELAY", "0.05")

        # 5th normal job MUST wait even though extra slot_4 is free.
        n5 = await mgr.submit_task("5th normal", "Wait for slot", priority="normal", fuse_review="off")
        assert n5["priority"] == "normal"
        await _wait_until(
            lambda: "waiting_for" in mgr.snapshot(n5["job_id"])[1],
            timeout=10.0,
        )
        term_n5, snap_n5 = mgr.snapshot(n5["job_id"])
        assert term_n5 is False and snap_n5["status"] == "QUEUED"
        assert snap_n5["priority"] == "normal"
        assert "4/5 eligible; 4 normal + 1 extra reserved for high" in (snap_n5.get("waiting_for") or "")

        # 1st high-priority job starts IMMEDIATELY on extra slot_4 while slots 0..3 remain held.
        monkeypatch.setenv("FAKE_AGY_MODE", "stall_then_recover")
        monkeypatch.setenv("FAKE_AGY_GATE_FILE", str(gate))
        hi1 = await mgr.submit_task("Urgent readout 1", "Run now on slot_4", priority="high", fuse_review="off")
        assert hi1["priority"] == "high"
        await _wait_until(
            lambda: mgr.snapshot(hi1["job_id"])[1].get("status") == "RUNNING",
            timeout=10.0,
        )
        # Confirm slot_4.lock is actively held by hi1.
        probe_slot4 = FileLock(locks_dir / "slot_4.lock")
        assert probe_slot4.try_acquire() is False

        # With 4 normal (0..3) + 1 high (slot_4) running, a 2nd high job MUST wait.
        monkeypatch.setenv("FAKE_AGY_MODE", "clean_success")
        monkeypatch.delenv("FAKE_AGY_GATE_FILE", raising=False)
        hi2 = await mgr.submit_task("Urgent readout 2", "Wait for slot", priority="high", fuse_review="off")
        await _wait_until(
            lambda: "waiting_for" in mgr.snapshot(hi2["job_id"])[1],
            timeout=10.0,
        )
        term_hi2, snap_hi2 = mgr.snapshot(hi2["job_id"])
        assert term_hi2 is False and snap_hi2["status"] == "QUEUED"
        assert "5/5 eligible; 4 normal + 1 extra reserved for high" in (snap_hi2.get("waiting_for") or "")

        # Release hi1 -> hi1 completes and hi2 acquires slot_4 and finishes while 0..3 stay held.
        gate.write_text("go", encoding="utf-8")
        res_hi1 = await mgr.poll_task(hi1["job_id"], wait_seconds=15)
        res_hi2 = await mgr.poll_task(hi2["job_id"], wait_seconds=15)
        assert res_hi1["status"] == "SUCCESS" and res_hi1["priority"] == "high"
        assert res_hi2["status"] == "SUCCESS" and res_hi2["priority"] == "high"

        # 5th normal is STILL queued (cannot use slot_4)!
        assert mgr.snapshot(n5["job_id"])[1]["status"] == "QUEUED"

        # Verify priority displayed in list, digest, and additive health_check fields.
        rows = {r["job_id"]: r for r in mgr.list_jobs(limit=10)["jobs"]}
        assert rows[hi1["job_id"]]["priority"] == "high"
        assert rows[hi2["job_id"]]["priority"] == "high"
        assert rows[n5["job_id"]]["priority"] == "normal"
        dig = mgr.digest(scope="all", include_running=True, mark_seen=False)
        assert "priority=high" in dig and "priority=normal" in dig
        hc = await mgr.health_check()
        assert hc["max_concurrent_jobs"] == 4
        assert hc["normal_slots"] == 4
        assert hc["reserved_slots"] == 1
        assert hc["total_slots"] == 5

        # Release one normal slot -> 5th normal finishes immediately.
        held[0].release()
        res_n5 = await mgr.poll_task(n5["job_id"], wait_seconds=15)
        assert res_n5["status"] == "SUCCESS" and res_n5["priority"] == "normal"
    finally:
        if not gate.exists():
            gate.write_text("go", encoding="utf-8")
        for lk in held:
            lk.release()

    # With reserved_slots=0, behaviour matches exact 4-slot cap (no slot_4 even for high).
    r0_dir = tmp_path / "r0"
    r0_dir.mkdir()
    cfg0 = _config(r0_dir, max_concurrent_jobs=4, reserved_slots=0)
    mgr0 = JobManager(cfg0)
    hc0 = await mgr0.health_check()
    assert hc0["max_concurrent_jobs"] == 4
    assert hc0["normal_slots"] == 4
    assert hc0["reserved_slots"] == 0
    assert hc0["total_slots"] == 4
    cfg0.locks_dir.mkdir(parents=True, exist_ok=True)
    held0 = [FileLock(cfg0.locks_dir / f"slot_{i}.lock") for i in range(3)]
    for lk in held0:
        assert lk.try_acquire()
    try:
        j4 = await mgr0.submit_task("Normal with r=0", "Runs on slot 3", fuse_review="off")
        r4 = await mgr0.poll_task(j4["job_id"], wait_seconds=15)
        assert r4["status"] == "SUCCESS"

        # Now hold slot_3 as well (all 4 slots busy): both normal and high jobs wait and never touch slot_4.
        lk3 = FileLock(cfg0.locks_dir / "slot_3.lock")
        assert lk3.try_acquire()
        held0.append(lk3)
        n5_r0 = await mgr0.submit_task("Normal 5 with r=0", "Must wait", priority="normal", fuse_review="off")
        hi_r0 = await mgr0.submit_task("High with r=0", "Must wait", priority="high", fuse_review="off")
        await _wait_until(
            lambda: (
                "waiting_for" in mgr0.snapshot(n5_r0["job_id"])[1]
                and "waiting_for" in mgr0.snapshot(hi_r0["job_id"])[1]
            ),
            timeout=10.0,
        )
        for jsub in (n5_r0, hi_r0):
            term_j, snap_j = mgr0.snapshot(jsub["job_id"])
            assert term_j is False and snap_j["status"] == "QUEUED"
            assert snap_j.get("waiting_for") == "a free slot (max 4 concurrent agy jobs)"
        assert not (cfg0.locks_dir / "slot_4.lock").exists()
        lk3.release()
        res_n5_r0 = await mgr0.poll_task(n5_r0["job_id"], wait_seconds=15)
        res_hr0 = await mgr0.poll_task(hi_r0["job_id"], wait_seconds=15)
        assert res_n5_r0["status"] == "SUCCESS" and res_hr0["status"] == "SUCCESS"
    finally:
        for lk in held0:
            lk.release()


def test_acquire_slot_lock_legacy_specs_and_high_prefers_reserved(tmp_path: Path) -> None:
    locks_dir = tmp_path / "locks"
    locks_dir.mkdir()
    jdir = tmp_path / "job"
    jdir.mkdir()
    files = JobFiles(jdir)
    base_st = {"job_id": "wf_20261206_110000_000001", "status": "QUEUED"}
    atomic_write_json(files.status, base_st)
    sw = StatusWriter(files, base_st)

    # High job with all 5 slots free picks extra reserved slot_4 first (leaving 0..3 for normal jobs).
    spec_hi = {
        "job_id": "wf_20261206_110000_000001",
        "priority": "high",
        "runtime": {"locks_dir": str(locks_dir), "state_dir": str(tmp_path), "max_concurrent_jobs": 4, "reserved_slots": 1},
    }
    sl, canc, ext, _ = _acquire_slot_lock(spec_hi, files, sw)
    assert sl is not None and not canc and not ext
    assert sl.path.name == "slot_4.lock"

    # When slot_4 is occupied, a second high job falls back to normal slot_0.
    sl_fb, canc_fb, ext_fb, _ = _acquire_slot_lock(spec_hi, files, sw)
    assert sl_fb is not None and not canc_fb and not ext_fb
    assert sl_fb.path.name == "slot_0.lock"
    sl_fb.release()
    sl.release()

    # Hold slots 0, 1, 2 (3 normal slots): both legacy spec and additive spec without priority use slot_3.
    held = [FileLock(locks_dir / f"slot_{i}.lock") for i in range(3)]
    for lk in held:
        assert lk.try_acquire()
    try:
        spec_legacy_norm = {
            "job_id": "wf_20261206_110000_000001",
            "runtime": {"locks_dir": str(locks_dir), "state_dir": str(tmp_path), "max_concurrent_jobs": 4},
        }
        sl2, _, _, _ = _acquire_slot_lock(spec_legacy_norm, files, sw)
        assert sl2 is not None and sl2.path.name == "slot_3.lock"
        sl2.release()

        spec_noprio = {
            "job_id": "wf_20261206_110000_000001",
            "runtime": {"locks_dir": str(locks_dir), "state_dir": str(tmp_path), "max_concurrent_jobs": 4, "reserved_slots": 1},
        }
        sl_np, _, _, _ = _acquire_slot_lock(spec_noprio, files, sw)
        assert sl_np is not None and sl_np.path.name == "slot_3.lock"
        sl_np.release()

        # Hold slot_3 as well (all 4 normal slots held; slot_4 is free).
        lk3 = FileLock(locks_dir / "slot_3.lock")
        assert lk3.try_acquire()
        held.append(lk3)

        # High job WITH reserved_slots=1 acquires slot_4 immediately.
        sl_hi4, _, _, _ = _acquire_slot_lock(spec_hi, files, sw)
        assert sl_hi4 is not None and sl_hi4.path.name == "slot_4.lock"
        sl_hi4.release()

        # Legacy spec WITHOUT reserved_slots (= 4 normal slots): even priority='high' CANNOT use slot_4.
        def _assert_waits_without_slot4(spec: dict[str, Any], expected_wait_substr: str) -> None:
            (locks_dir / "slot_4.lock").unlink(missing_ok=True)
            files.cancel.unlink(missing_ok=True)
            sw.update(force=True, waiting_for=None)
            done = threading.Event()
            seen: dict[str, str] = {}

            def _canceller() -> None:
                deadline = time.monotonic() + 5.0
                while not done.is_set() and time.monotonic() < deadline:
                    wf = (read_status(files) or {}).get("waiting_for")
                    if wf:
                        seen["waiting_for"] = str(wf)
                        files.cancel.write_text("stop", encoding="utf-8")
                        return
                    done.wait(0.02)
                if not done.is_set():
                    files.cancel.write_text("timeout", encoding="utf-8")

            t = threading.Thread(target=_canceller, daemon=True)
            t.start()
            try:
                got_sl, got_canc, _, _ = _acquire_slot_lock(spec, files, sw)
            finally:
                done.set()
                t.join(timeout=5.0)
                files.cancel.unlink(missing_ok=True)
            if got_sl is not None:
                name = got_sl.path.name
                got_sl.release()
                raise AssertionError(f"Expected spec to wait on slots 0..3, but acquired {name}")
            assert got_canc is True
            assert expected_wait_substr in seen.get("waiting_for", "")
            assert not (locks_dir / "slot_4.lock").exists()

        spec_legacy_hi = {
            "job_id": "wf_20261206_110000_000001",
            "priority": "high",
            "runtime": {"locks_dir": str(locks_dir), "state_dir": str(tmp_path), "max_concurrent_jobs": 4},
        }
        _assert_waits_without_slot4(spec_legacy_hi, "max 4 concurrent agy jobs")

        # Legacy spec with reserved_slots=0 and priority='high' also cannot use slot_4.
        spec_r0_hi = {
            "job_id": "wf_20261206_110000_000001",
            "priority": "high",
            "runtime": {"locks_dir": str(locks_dir), "state_dir": str(tmp_path), "max_concurrent_jobs": 4, "reserved_slots": 0},
        }
        _assert_waits_without_slot4(spec_r0_hi, "max 4 concurrent agy jobs")

        # Spec without `priority` WITH `reserved_slots=1` behaves as normal (waits on 0..3, cancels cleanly).
        _assert_waits_without_slot4(spec_noprio, "4/5 eligible; 4 normal + 1 extra reserved for high")
    finally:
        for lk in held:
            lk.release()


@pytest.mark.asyncio
async def test_parked_jobs_reacquire_slot_using_original_priority(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    probe_hi = tmp_path / "probe_hi.json"
    _write_probe(probe_hi, {"gq": {"job_1": {"state": "running", "done": False}}})
    spawned: list[subprocess.Popen[Any]] = []
    _patch_spawn_with_fake_probe(monkeypatch, tmp_path, probe_hi, spawned=spawned)
    cfg = _park_config(tmp_path, max_concurrent_jobs=4, reserved_slots=1, stall_seconds=30.0, unattended_seconds=0)
    mgr = JobManager(cfg)
    held: list[FileLock] = []
    try:
        monkeypatch.setenv("FAKE_AGY_MODE", "park_sequence")
        monkeypatch.setenv("FAKE_AGY_PARK_TIMES", "1")
        sub_hi = await mgr.submit_task("Parked high", "Wait", session_key="p-hi", priority="high")
        sub_no = await mgr.submit_task("Parked normal", "Wait", session_key="p-no", priority="normal")
        await _wait_until(
            lambda: (
                mgr.snapshot(sub_hi["job_id"])[1].get("status") == "PARKED"
                and mgr.snapshot(sub_no["job_id"])[1].get("status") == "PARKED"
            ),
            timeout=15.0,
        )
        # Occupy all 4 normal slots (0, 1, 2, 3); leave extra slot_4 free for high priority.
        for i in range(4):
            lk = FileLock(cfg.locks_dir / f"slot_{i}.lock")
            assert lk.try_acquire()
            held.append(lk)
        (cfg.locks_dir / "slot_4.lock").unlink(missing_ok=True)

        # Wake BOTH parked jobs simultaneously.
        _write_probe(probe_hi, {"gq": {"job_1": {"state": "done", "done": True, "exit_code": 0}}})

        # High parked job re-acquires extra slot_4 and finishes immediately!
        res_hi = await mgr.poll_task(sub_hi["job_id"], wait_seconds=15)
        assert res_hi["status"] == "SUCCESS" and res_hi["park_resumes"] == 1
        assert (cfg.locks_dir / "slot_4.lock").exists()

        # Normal parked job waits for a normal slot (does NOT steal slot_4).
        await _wait_until(
            lambda: "to resume from park" in (mgr.snapshot(sub_no["job_id"])[1].get("waiting_for") or ""),
            timeout=10.0,
        )
        term_no, snap_no = mgr.snapshot(sub_no["job_id"])
        assert term_no is False
        assert "4/5 eligible; 4 normal + 1 extra reserved for high" in (snap_no.get("waiting_for") or "")

        # Free one normal slot -> normal parked job finishes cleanly.
        held[0].release()
        res_no = await mgr.poll_task(sub_no["job_id"], wait_seconds=15)
        assert res_no["status"] == "SUCCESS" and res_no["park_resumes"] == 1
    finally:
        for lk in held:
            lk.release()
        for p in spawned:
            if p.poll() is None:
                p.kill()


# ======================================================================================
# 5. Park-resume model switching & fallback detection
# ======================================================================================

@pytest.mark.asyncio
async def test_park_resume_model_validation_and_switch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    probe_file = tmp_path / "probe.json"
    call_log = tmp_path / "calls.jsonl"
    _write_probe(probe_file, {"gq": {"job_1": {"state": "done", "done": True, "exit_code": 0}}})
    spawned: list[subprocess.Popen[Any]] = []
    _patch_spawn_with_fake_probe(monkeypatch, tmp_path, probe_file, spawned=spawned)
    cfg = _park_config(tmp_path, max_concurrent_jobs=2, stall_seconds=30.0, unattended_seconds=0)
    mgr = JobManager(cfg)

    for bad in ("gpt-9", "", "   ", True):
        with pytest.raises(ValueError, match="strictly allows only"):
            await mgr.submit_task("Bad", "Body", park_resume_model=bad)  # type: ignore[arg-type]

    try:
        monkeypatch.setenv("FAKE_AGY_MODE", "park_sequence")
        monkeypatch.setenv("FAKE_AGY_PARK_TIMES", "1")
        monkeypatch.setenv("FAKE_AGY_CALL_LOG", str(call_log))
        sub = await mgr.submit_task(
            "Switch model on resume", "Train then cheap readout",
            model="gemini-4-neon-xhigh",
            park_resume_model="gemini-4-neon-high",
            session_key="ws-prm",
        )
        assert sub["park_resume_model"] == "gemini-4-neon-high"
        res = await mgr.poll_task(sub["job_id"], wait_seconds=15)
        assert res["status"] == "SUCCESS"
        assert res["model"] == "gemini-4-neon-xhigh"
        assert res["park_resume_model"] == "gemini-4-neon-high"
        assert res["park_resume_models"] == [{
            "park_resume": 1,
            "park_count": 1,
            "requested_model": "gemini-4-neon-high",
            "actual_model": "gemini-4-neon-high",
            "verified": True,
            "switched": True,
        }]
        st_final = read_status(JobFiles(Path(sub["job_dir"])))
        assert st_final.get("current_model") is None
        calls = [json.loads(ln) for ln in call_log.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(calls) == 2
        assert calls[0]["model"] == "gemini-4-neon-xhigh"
        assert calls[1]["model"] == "gemini-4-neon-high"
        assert calls[0]["conv"] == calls[1]["conv_in"]

        # Listed row carries park_resume_model
        rows = {r["job_id"]: r for r in mgr.list_jobs(limit=5)["jobs"]}
        assert rows[sub["job_id"]]["park_resume_model"] == "gemini-4-neon-high"
    finally:
        for p in spawned:
            if p.poll() is None:
                p.kill()


@pytest.mark.asyncio
async def test_park_resume_model_fallback_on_rejection_and_silent_keep(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Case A: agy exits with model-switch rejection error -> retries once with original model & disables switch.
    dir_a = tmp_path / "a"
    dir_a.mkdir()
    probe_a = tmp_path / "probe_a.json"
    calls_a = tmp_path / "calls_a.jsonl"
    _write_probe(probe_a, {"gq": {"job_1": {"state": "done", "done": True, "exit_code": 0}}})
    spawned_a: list[subprocess.Popen[Any]] = []
    _patch_spawn_with_fake_probe(monkeypatch, dir_a, probe_a, spawned=spawned_a)
    cfg_a = _park_config(dir_a, max_concurrent_jobs=2, stall_seconds=30.0, unattended_seconds=0)
    mgr_a = JobManager(cfg_a)
    try:
        monkeypatch.setenv("FAKE_AGY_MODE", "park_sequence")
        monkeypatch.setenv("FAKE_AGY_PARK_TIMES", "2")
        monkeypatch.setenv("FAKE_AGY_CALL_LOG", str(calls_a))
        monkeypatch.setenv("FAKE_AGY_REJECT_MODEL_SWITCH", "1")
        monkeypatch.setenv("FAKE_AGY_ORIG_MODEL", "gemini-4-neon-xhigh")
        sub = await mgr_a.submit_task(
            "Fallback reject", "Multi park",
            model="gemini-4-neon-xhigh", park_resume_model="gemini-4-neon-high",
        )
        res = await mgr_a.poll_task(sub["job_id"], wait_seconds=20)
        assert res["status"] == "SUCCESS" and res["park_resumes"] == 2
        prms = res["park_resume_models"]
        assert len(prms) == 2
        assert prms[0]["requested_model"] == "gemini-4-neon-high"
        assert prms[0]["actual_model"] == "gemini-4-neon-xhigh"
        assert prms[0]["switched"] is False and prms[0]["fallback"] is True
        assert "cannot switch model" in prms[0]["fallback_reason"].lower()
        # Park resume #2 directly used original model without retrying a rejected switch!
        assert prms[1]["actual_model"] == "gemini-4-neon-xhigh"
        assert prms[1]["fallback"] is True
        c_rows = [json.loads(ln) for ln in calls_a.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert [c["model"] for c in c_rows] == ["gemini-4-neon-xhigh", "gemini-4-neon-xhigh", "gemini-4-neon-xhigh"]
    finally:
        monkeypatch.delenv("FAKE_AGY_REJECT_MODEL_SWITCH", raising=False)
        monkeypatch.delenv("FAKE_AGY_ORIG_MODEL", raising=False)
        for p in spawned_a:
            if p.poll() is None:
                p.kill()

    # Case B: agy silently ignores --model and emits original model in `init.model`.
    dir_b = tmp_path / "b"
    dir_b.mkdir()
    probe_b = tmp_path / "probe_b.json"
    calls_b = tmp_path / "calls_b.jsonl"
    _write_probe(probe_b, {"gq": {"job_1": {"state": "done", "done": True, "exit_code": 0}}})
    spawned_b: list[subprocess.Popen[Any]] = []
    _patch_spawn_with_fake_probe(monkeypatch, dir_b, probe_b, spawned=spawned_b)
    cfg_b = _park_config(dir_b, max_concurrent_jobs=2, stall_seconds=30.0, unattended_seconds=0)
    mgr_b = JobManager(cfg_b)
    try:
        monkeypatch.setenv("FAKE_AGY_MODE", "park_sequence")
        monkeypatch.setenv("FAKE_AGY_PARK_TIMES", "2")
        monkeypatch.setenv("FAKE_AGY_CALL_LOG", str(calls_b))
        monkeypatch.setenv("FAKE_AGY_FORCE_INIT_MODEL", "gemini-4-neon-xhigh")
        sub_b = await mgr_b.submit_task(
            "Silent keep", "Multi park",
            model="gemini-4-neon-xhigh", park_resume_model="gemini-4-neon-high",
        )
        res_b = await mgr_b.poll_task(sub_b["job_id"], wait_seconds=20)
        assert res_b["status"] == "SUCCESS" and res_b["park_resumes"] == 2
        prms_b = res_b["park_resume_models"]
        assert prms_b[0]["requested_model"] == "gemini-4-neon-high"
        assert prms_b[0]["actual_model"] == "gemini-4-neon-xhigh"
        assert prms_b[0]["switched"] is False and prms_b[0]["fallback"] is True
        # Second resume skipped attempting the ignored switch.
        c_rows_b = [json.loads(ln) for ln in calls_b.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert [c["model"] for c in c_rows_b] == ["gemini-4-neon-xhigh", "gemini-4-neon-high", "gemini-4-neon-xhigh"]
    finally:
        monkeypatch.delenv("FAKE_AGY_FORCE_INIT_MODEL", raising=False)
        for p in spawned_b:
            if p.poll() is None:
                p.kill()


@pytest.mark.asyncio
async def test_mcp_tool_schemas_expose_stage_c_parameters(tmp_path: Path) -> None:
    mcp, _ = create_server(_config(tmp_path))
    tools = {t.name: t for t in await mcp.list_tools()}
    assert {"wf_notes", "wf_workstreams"} <= set(tools)
    sub_props = tools["wf_submit_task"].input_schema["properties"]
    assert {"brief_template", "priority", "park_resume_model"} <= set(sub_props)
    ws_props = tools["wf_workstreams"].input_schema["properties"]
    assert {"key", "since_days", "max_bytes"} <= set(ws_props)


@pytest.mark.asyncio
async def test_notes_parked_turn_appended_and_deduped_and_default_resume_model_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    probe_file = tmp_path / "probe.json"
    _write_probe(probe_file, {"gq": {"job_1": {"state": "running", "done": False}}})
    spawned: list[subprocess.Popen[Any]] = []
    _patch_spawn_with_fake_probe(monkeypatch, tmp_path, probe_file, spawned=spawned)
    cfg = _park_config(tmp_path, max_concurrent_jobs=2, stall_seconds=30.0, unattended_seconds=0)
    ws = Path(cfg.default_workspace)  # type: ignore[arg-type]
    mgr = JobManager(cfg)
    try:
        monkeypatch.setenv("FAKE_AGY_MODE", "park_sequence")
        monkeypatch.setenv("FAKE_AGY_PARK_TIMES", "1")
        monkeypatch.setenv(
            "FAKE_AGY_NOTES_JSON",
            json.dumps([{"topic": "gq", "text": "Queue logs land under /opt/gq/logs/<id>.log", "evidence": "gq"}]),
        )
        sub = await mgr.submit_task("Park notes + default model", "Run", model="gemini-4-neon-high", session_key="ws-pn")
        await _wait_until(lambda: mgr.snapshot(sub["job_id"])[1].get("status") == "PARKED", timeout=15.0)
        # Note already appended after parked turn 1.
        await _wait_until(lambda: len(list_inbox_notes(ws)) == 1, timeout=5.0)
        _write_probe(probe_file, {"gq": {"job_1": {"state": "done", "done": True, "exit_code": 0}}})
        res = await mgr.poll_task(sub["job_id"], wait_seconds=15)
        assert res["status"] == "SUCCESS"
        # Repeated suggestion on resumed turn 2 deduplicated cleanly.
        assert len(list_inbox_notes(ws)) == 1
        assert "park_resume_model" not in res
        assert res["park_resume_models"] == [{
            "park_resume": 1,
            "park_count": 1,
            "requested_model": "gemini-4-neon-high",
            "actual_model": "gemini-4-neon-high",
            "verified": True,
            "switched": False,
        }]
    finally:
        for p in spawned:
            if p.poll() is None:
                p.kill()


def test_workstreams_since_days_filter_and_multiprocess_update(tmp_path: Path) -> None:
    cfg = _config(tmp_path)
    ws = Path(cfg.default_workspace)  # type: ignore[arg-type]
    mgr = JobManager(cfg)
    now = time.time()
    for jid, skey, age_days in (
        ("wf_20261101_000000_01d001", "ws-old", 30.0),
        ("wf_20261206_000000_aef001", "ws-new", 0.1),
    ):
        jd = ws / ".workfusion" / "jobs" / jid
        jd.mkdir(parents=True)
        ts = now - age_days * 86400.0
        atomic_write_json(jd / "status.json", {
            "job_id": jid, "status": "SUCCESS", "title": skey, "session_key": skey,
            "created_at": ts, "started_at": ts, "finished_at": ts + 30.0,
        })
        atomic_write_json(jd / "full_result.json", {
            "job_id": jid, "status": "SUCCESS", "report": {"outcome": "success", "summary": f"done {skey}"},
        })
        mgr.store.register(jid, jd, skey, session_key=skey)
    rebuild_all_workstreams(state_dir=cfg.state_dir, locks_dir=cfg.locks_dir, jobs_index_dir=cfg.jobs_index_dir)

    ov7 = format_workstreams_overview(cfg.state_dir, since_days=7, now_epoch=now)
    assert "ws-new" in ov7 and "ws-old" not in ov7
    ov_all = format_workstreams_overview(cfg.state_dir, since_days=0, now_epoch=now)
    assert "ws-new" in ov_all and "ws-old" in ov_all
    with pytest.raises(ValueError, match="since_days"):
        format_workstreams_overview(cfg.state_dir, since_days=-1)

    # CLI --since-days with --json matches filtered list
    env = _cli_env()
    r_json = subprocess.run(
        [sys.executable, "-m", "ztc_workfusion.cli", "workstreams", "--since-days", "7", "--json",
         "--state-dir", str(cfg.state_dir)],
        capture_output=True, text=True, env=env, cwd=str(REPO_ROOT),
    )
    assert r_json.returncode == 0
    assert [x["session_key"] for x in json.loads(r_json.stdout)] == ["ws-new"]

    # Multiprocess concurrent workstream rewrite stays intact and valid
    script = tmp_path / "ws_worker.py"
    script.write_text(
        "import sys; from pathlib import Path\n"
        "from ztc_workfusion.workstreams import update_workstream\n"
        "sd = Path(sys.argv[1])\n"
        "for _ in range(4):\n"
        "  update_workstream(state_dir=sd, locks_dir=sd/'locks', jobs_index_dir=sd/'jobs', session_key='ws-new')\n",
        encoding="utf-8",
    )
    procs = [subprocess.Popen([sys.executable, str(script), str(cfg.state_dir)], env=env) for _ in range(4)]
    for p in procs:
        assert p.wait(timeout=30) == 0
    md_p, json_p = workstream_files(cfg.state_dir, "ws-new")
    assert json.loads(json_p.read_text(encoding="utf-8"))["turn_count"] == 1
    assert "# Workstream: ws-new" in md_p.read_text(encoding="utf-8")

    # Corrupt index entry with non-string job_dir must not abort rebuild_all_workstreams.
    atomic_write_json(cfg.jobs_index_dir / "wf_20261206_000001_bad999.json", {"job_id": "wf_20261206_000001_bad999", "job_dir": 12345})
    rb = rebuild_all_workstreams(state_dir=cfg.state_dir, locks_dir=cfg.locks_dir, jobs_index_dir=cfg.jobs_index_dir)
    assert sorted(rb["keys"]) == ["ws-new", "ws-old"]
    assert rb["skipped_keys"] == []


@pytest.mark.asyncio
async def test_park_resume_model_fallback_on_non_regex_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Any non-auth/non-quota zero-tool failure on a switched resume model falls back once to original model."""
    probe_f = tmp_path / "probe.json"
    _write_probe(probe_f, {"gq": {"job_1": {"state": "done", "done": True, "exit_code": 0}}})
    spawned: list[subprocess.Popen[Any]] = []
    _patch_spawn_with_fake_probe(monkeypatch, tmp_path, probe_f, spawned=spawned)
    cfg = _park_config(tmp_path, max_concurrent_jobs=2, stall_seconds=30.0, unattended_seconds=0)
    mgr = JobManager(cfg)
    try:
        monkeypatch.setenv("FAKE_AGY_MODE", "park_sequence")
        monkeypatch.setenv("FAKE_AGY_PARK_TIMES", "1")
        monkeypatch.setenv("FAKE_AGY_REJECT_MODEL_SWITCH", "1")
        monkeypatch.setenv("FAKE_AGY_ORIG_MODEL", "gemini-4-neon-xhigh")
        monkeypatch.setenv("FAKE_AGY_REJECT_MODEL_MSG", "ERR_4091: localized refusal without standard phrase")
        sub = await mgr.submit_task(
            "Generic refusal fallback", "Wait then readout",
            model="gemini-4-neon-xhigh", park_resume_model="gemini-4-neon-high",
        )
        res = await mgr.poll_task(sub["job_id"], wait_seconds=15)
        assert res["status"] == "SUCCESS"
        prm = res["park_resume_models"][0]
        assert prm["actual_model"] == "gemini-4-neon-xhigh"
        assert prm["verified"] is True and prm["switched"] is False and prm["fallback"] is True
        assert "ERR_4091" in prm["fallback_reason"]
    finally:
        monkeypatch.delenv("FAKE_AGY_REJECT_MODEL_SWITCH", raising=False)
        monkeypatch.delenv("FAKE_AGY_ORIG_MODEL", raising=False)
        monkeypatch.delenv("FAKE_AGY_REJECT_MODEL_MSG", raising=False)
        for p in spawned:
            if p.poll() is None:
                p.kill()


