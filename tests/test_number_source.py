"""Stage B2 tests: structured number source re-verification and md5 transcription tolerance."""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from ztc_workfusion import number_source as ns
from ztc_workfusion import verify as verify_mod
from ztc_workfusion.agy_runner import build_prompt_document
from ztc_workfusion.config import WorkfusionConfig
from ztc_workfusion.digest import format_finished_block
from ztc_workfusion.job_manager import JobManager
from ztc_workfusion.process_utils import truncate_json_payload, utf8_size
from ztc_workfusion.verify import Evidence, classify_legacy_flag, format_audit, verify_report

REPO_ROOT = Path(__file__).resolve().parent.parent


def _empty_ev(outputs: str = "", commands: list[str] | None = None, writes: list[str] | None = None) -> Evidence:
    return Evidence(
        outputs=outputs,
        inputs="",
        commands=list(commands or []),
        writes=list(writes or []),
    )


def _flip_hex(md5_hex: str, count: int) -> str:
    chars = list(md5_hex.lower())
    for i in range(count):
        chars[i] = "b" if chars[i] != "b" else "c"
    return "".join(chars)


def _make_fake_ssh_script(tmp_path: Path, root_dir: Path, *, noisy: bool = True, delay_s: float = 0.0) -> Path:
    """Write a local Python runner simulating `ssh host python3 -c '<REMOTE_BOOTSTRAP_PY>'`.

    Maps `/remote/...` query paths to `root_dir/...` while running the EXACT stdin length-prefix framing
    and unmodified `_REMOTE_SCRIPT` inside a real subprocess.
    """
    script = tmp_path / "fake_ssh_runner.py"
    code = f"""
import json, os, sys, time
if {delay_s!r} > 0:
    time.sleep({delay_s!r})
if {noisy!r}:
    sys.stdout.write("Welcome banner from fake MOTD\\n")
raw_in = sys.stdin.buffer
n = int(raw_in.readline())
remote_code = raw_in.read(n)
payload = json.loads(raw_in.read().decode("utf-8"))
root = {str(root_dir)!r}
for q in payload.get("queries") or []:
    p = q.get("path", "")
    if isinstance(p, str) and p.startswith("/remote/"):
        q["path"] = os.path.join(root, *p[len("/remote/"):].split("/"))
exec(compile(remote_code, "<wf_src_test>", "exec"), {{"PAYLOAD": payload}})
if {noisy!r}:
    sys.stdout.write("Connection closing banner\\n")
"""
    script.write_text(code.lstrip(), encoding="utf-8")
    return script


# -------------------------------------------------------------------------------------- comparison rules

@pytest.mark.parametrize(
    ("reported", "source", "expected"),
    [
        # exact trimmed string matches
        ("0.873", "0.873", "verified_on_source"),
        ("  0.873  ", "0.873\n", "verified_on_source"),
        ("v2-final", "  v2-final ", "verified_on_source"),
        ("87.3%", "87.3%", "verified_on_source"),
        # rounding to reported decimals
        ("0.873", "0.8734", "verified_on_source"),
        ("0.873", "0.87349999", "verified_on_source"),
        ("0.873", "0.8736", "mismatch"),
        ("0.873", "0.8735", "mismatch"),  # odd tie rounds to 0.874 under both HALF_UP and HALF_EVEN
        ("0.872", "0.8725", "verified_on_source"),  # even tie: ROUND_HALF_EVEN -> 0.872
        ("0.873", "0.8725", "verified_on_source"),  # even tie: ROUND_HALF_UP -> 0.873
        ("-0.12", "-0.125", "verified_on_source"),
        ("-0.13", "-0.125", "verified_on_source"),
        ("1.20", "1.204", "verified_on_source"),
        ("1.20", "1.206", "mismatch"),
        ("0.3", "0.30000000000000004", "verified_on_source"),
        # scientific notation
        ("1.23e-4", "0.0001234", "verified_on_source"),
        ("1.23e-4", "0.0001239", "mismatch"),
        ("1.23e5", "123400", "verified_on_source"),
        ("1.23e5", "123600", "mismatch"),
        ("1e5", "100000", "verified_on_source"),
        ("1e5", "100001", "mismatch"),
        ("1e999999", "1e999998", "mismatch"),
        # unnormalized scientific notation must be exact (no widened rounding window)
        ("0.0e3", "37", "mismatch"),
        ("0.0e3", "0", "verified_on_source"),
        ("0.1e1", "0.8734", "mismatch"),
        ("0.1e1", "1.0", "verified_on_source"),
        (".5e2", "49", "mismatch"),
        (".5e2", "50", "verified_on_source"),
        # ints exact
        ("100", "100", "verified_on_source"),
        ("100", "100.0", "verified_on_source"),
        ("100", "100.4", "mismatch"),
        ("-42", "-42.0", "verified_on_source"),
        ("-42", "-42.1", "mismatch"),
        ("100%", "100.4", "mismatch"),
        ("100.0%", "100.04", "verified_on_source"),
        # thousands separators
        ("1,234", "1234", "verified_on_source"),
        ("1234", "1,234", "verified_on_source"),
        ("1,234,567.5", "1234567.52", "verified_on_source"),
        ("1,234,567", "1234568", "mismatch"),
        ("1,23", "123", "mismatch"),
        ("1_000", "1000", "mismatch"),
        # percent suffix & scale mismatch
        ("87.3%", "87.34%", "verified_on_source"),
        ("87.3 %", "87.34", "verified_on_source"),
        ("87.3%", "87.3", "verified_on_source"),
        ("87.3%%", "87.3", "mismatch"),
        ("87.3%", "0.8734", "scale_mismatch"),
        ("87.3", "0.8734", "scale_mismatch"),
        ("0.873", "87.34%", "scale_mismatch"),
        ("0.873", "87.3", "scale_mismatch"),
        ("87", "0.87", "scale_mismatch"),
        ("87", "0.874", "mismatch"),  # reported int must still match exact x100
        ("100%", "1", "scale_mismatch"),
        ("0.0", "0.0", "verified_on_source"),
        ("0.0%", "0", "verified_on_source"),
        ("0.0", "0.4", "mismatch"),  # 0.4/100 rounds to 0.0; must NOT be scale_mismatch
        ("0.0", "0.04", "verified_on_source"),
        # non-finite NEVER verified
        ("NaN", "NaN", "unreadable"),
        ("nan", "NaN", "unreadable"),
        ("sNaN", "nan", "unreadable"),
        ("inf", "Infinity", "unreadable"),
        ("+inf", "inf", "unreadable"),
        ("-inf", "-Infinity", "unreadable"),
        ("inf", "-inf", "mismatch"),
        ("NaN", "0.5", "mismatch"),
        ("0.5", "NaN", "mismatch"),
        ("0.5", "Infinity", "mismatch"),
        ("NaN%", "NaN%", "unreadable"),
        ("1.#INF", "1.#INF", "unreadable"),
        ("-1.#IND", "-1.#IND", "unreadable"),
        ("-nan(ind)", "-nan(ind)", "unreadable"),
        ("nan(0x1)", "nan(0x1)", "unreadable"),
        ("∞", "∞", "unreadable"),
        ("-∞", "∞", "mismatch"),
        ("1.#INF", "1.0", "mismatch"),
        # normal words containing inf/nan substrings still exact-match
        ("v2-info", "v2-info", "verified_on_source"),
        # non-numeric mismatches & non-scalar types
        ("0.873", "N/A", "mismatch"),
        ("abc", "def", "mismatch"),
        ("1", True, "unreadable"),
        (True, "1", "unreadable"),
        ("1", None, "unreadable"),
        ("", "1", "unreadable"),
        ("1", "", "unreadable"),
        ("1", {"a": 1}, "unreadable"),
    ],
)
def test_compare_number_values(reported: Any, source: Any, expected: str) -> None:
    status, _ = ns.compare_number_values(reported, source)
    assert status == expected


# -------------------------------------------------------------------------------------- regex & json_key guards

@pytest.mark.parametrize(
    "pat",
    [
        r"ap50[:=]\s*([0-9]+(?:\.[0-9]+)?%?)",
        r"^\s*loss\s*=\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*$",
        r"total:\s*([0-9]{1,3}(?:,[0-9]{3})*(?:\.[0-9]+)?)",
        r"(?<=val_acc=)(\d+\.\d+)",
        r"(?i)score:\s*([\d.]+)",
        r"(?:train|val)\s+acc=([0-9.]+)",
    ],
)
def test_validate_regex_accepts_safe_patterns(pat: str) -> None:
    compiled, err = ns.validate_regex_pattern(pat)
    assert err is None
    assert compiled is not None and compiled.groups == 1


@pytest.mark.parametrize(
    "pat",
    [
        "",
        "a" * 298 + "(1)",  # 301 chars (> 300 limit)
        "no_capture_group",
        r"(\d+) (\d+)",
        r"([a-z]+)+",
        r"(?:a+){,}(\d)",
        r"(?:a+){,1000}(\d)",
        r"a{,4294967296}(\d)",
        r"(?x)(?:a+) +(\d)",
        r"(?:a+(?#\)(())+(\d)(?#\))",
        r"\d*\d*\d*(\d)x",
        r"[^,]*[^,]*[^,]*(\d)",
        r"(a*)*",
        r"(a+b?)+",
        r"(a|a)+",
        r"((?:a|aa))+",
        r"(a{1,5}){1,5}",
        r"(?:(?:a){20}){20}(\d+)",
        r"(\w+)\1",
        r"(?P<x>\w+)(?P=x)",
        r"(?(1)a|b)(\d+)",
        r"(?L)(\d+)",
        r"a{1001}(\d+)",
        r".*.*.*(\d+)",
        r"[\s\S]*[\s\S]*[\s\S]*(\d+)",
        r"(?s).*(\d+)",
        r"loss\n(\d+)",
        "loss\n(\\d+)",
        "abc\ud800(1)",
        r"a?b?c?d?e?f?g?h?i?j?k?l?m?(\d+)",
        "abc\x00(1)",
        r"([unclosed",
    ],
)
def test_validate_regex_rejects_unsafe_or_invalid(pat: str) -> None:
    compiled, err = ns.validate_regex_pattern(pat)
    assert compiled is None
    assert err


def test_parse_json_key_path_cases() -> None:
    steps, err = ns.parse_json_key_path('metrics["val/ap50"].rows[3][0].score')
    assert err is None
    assert steps == [
        ("key", "metrics"),
        ("key", "val/ap50"),
        ("key", "rows"),
        ("idx", 3),
        ("idx", 0),
        ("key", "score"),
    ]
    steps_jl, err_jl = ns.parse_json_key_path("last.loss", is_jsonl=True)
    assert err_jl is None and steps_jl == [("line_last", None), ("key", "loss")]

    steps_jl2, err_jl2 = ns.parse_json_key_path("[2].metrics['f1']", is_jsonl=True)
    assert err_jl2 is None and steps_jl2 == [("line_idx", 2), ("key", "metrics"), ("key", "f1")]

    for bad, jl in [
        ("", False),
        ("metrics.loss", True),
        ("a[-1]", False),
        ("a.", False),
        (".a", False),
        ("a..b", False),
        ("a[]", False),
        ("a.[0]", False),
        ('a["unclosed]', False),
        ("a\nb", False),
        ("a[²]", False),
        ("a[9999999999]", False),
        ("a\ud800b", False),
        (".".join(["x"] * 65), False),
    ]:
        st, er = ns.parse_json_key_path(bad, is_jsonl=jl)
        assert st is None and er, f"expected failure for {bad!r} (jsonl={jl})"


# -------------------------------------------------------------------------------------- local locators

def test_local_locators_json_jsonl_regex_csv_tsv(tmp_path: Path) -> None:
    jf = tmp_path / "metrics.json"
    jf.write_bytes(
        b'\xef\xbb\xbf{"metrics": {"ap50": 0.8734, "val/f1": 0.812, "big": 9007199254740993, '
        b'"flag": true, "empty": null, "div": NaN}, "rows": [{"val": 10}, {"val": 25.5}]}'
    )
    jlf = tmp_path / "history.jsonl"
    jlf.write_text('{"ep": 1, "loss": 0.91}\n\n{"ep": 2, "loss": 0.42}\n', encoding="utf-8")
    logf = tmp_path / "train.log"
    logf.write_text("epoch 1 acc=71.2%\nepoch 2 acc=88.45%\nepoch 3 acc=90.1%\n", encoding="utf-8")
    csvf = tmp_path / "summary.csv"
    csvf.write_bytes(b"\xef\xbb\xbfarm,ap50,count\nbase,0.7512,1200\nours,0.8244,1250\n")
    tsvf = tmp_path / "summary.tsv"
    tsvf.write_text("arm\tscore\nbase\t0.65\nours\t0.79\n", encoding="utf-8")

    numbers = [
        {"name": "ap50", "value": "0.873", "source": str(jf), "source_file": str(jf), "json_key": "metrics.ap50"},
        {"name": "f1", "value": "81.2%", "source": str(jf), "source_file": str(jf), "json_key": 'metrics["val/f1"]'},
        {"name": "big", "value": "9007199254740993", "source": str(jf), "source_file": str(jf), "json_key": "metrics.big"},
        {"name": "row1", "value": "25.5", "source": str(jf), "source_file": str(jf), "json_key": "rows[1].val"},
        {"name": "bool_bad", "value": "1", "source": str(jf), "source_file": str(jf), "json_key": "metrics.flag"},
        {"name": "nan_val", "value": "NaN", "source": str(jf), "source_file": str(jf), "json_key": "metrics.div"},
        {"name": "jl_first", "value": "0.91", "source": str(jlf), "source_file": str(jlf), "json_key": "[0].loss"},
        {"name": "jl_last", "value": "0.42", "source": str(jlf), "source_file": str(jlf), "json_key": "last.loss"},
        {"name": "re_first", "value": "71.2%", "source": str(logf), "source_file": str(logf), "pattern": r"acc=([0-9.]+%)"},
        {"name": "re_line2", "value": "88.5%", "source": str(logf), "source_file": str(logf), "pattern": r"acc=([0-9.]+%)", "line": 2},
        {"name": "csv_idx", "value": "1,200", "source": str(csvf), "source_file": str(csvf), "csv": {"row": 0, "col": "count"}},
        {"name": "csv_match", "value": "0.824", "source": str(csvf), "source_file": str(csvf), "csv": {"row": {"col": "arm", "equals": "ours"}, "col": "ap50"}},
        {"name": "tsv_match", "value": "0.79", "source": str(tsvf), "source_file": str(tsvf), "csv": {"row": {"col": "arm", "equals": "ours"}, "col": "score"}},
        {"name": "wrong_val", "value": "0.999", "source": str(jf), "source_file": str(jf), "json_key": "metrics.ap50"},
        {"name": "free_text", "value": "42", "source": "stdout summary"},
    ]
    records, summary, flags = ns.recheck_numbers_on_source(numbers, ssh_hosts=["gpu-box"])
    by_name = {r["name"]: r for r in records}
    assert by_name["ap50"]["status"] == "verified_on_source"
    assert by_name["f1"]["status"] == "scale_mismatch"
    assert by_name["big"]["status"] == "verified_on_source"
    assert by_name["row1"]["status"] == "verified_on_source"
    assert by_name["bool_bad"]["status"] == "unreadable"
    assert by_name["nan_val"]["status"] == "unreadable"
    assert by_name["jl_first"]["status"] == "verified_on_source"
    assert by_name["jl_last"]["status"] == "verified_on_source"
    assert by_name["re_first"]["status"] == "verified_on_source"
    assert by_name["re_line2"]["status"] == "verified_on_source"
    assert by_name["csv_idx"]["status"] == "verified_on_source"
    assert by_name["csv_match"]["status"] == "verified_on_source"
    assert by_name["tsv_match"]["status"] == "verified_on_source"
    assert by_name["wrong_val"]["status"] == "mismatch"
    assert by_name["wrong_val"]["source_value"] == "0.8734"
    assert by_name["free_text"]["status"] == "not_checked"
    assert summary == "10 verified, 1 mismatch, 1 scale mismatch, 2 unreadable, 1 not checked"

    codes = [c for c, _ in flags]
    assert codes.count("number_source_mismatch") == 1
    assert codes.count("number_scale_mismatch") == 1
    assert codes.count("number_source_unreadable") == 2


def test_locator_validation_and_path_errors(tmp_path: Path) -> None:
    jf = tmp_path / "m.json"
    jf.write_text('{"a": 1}', encoding="utf-8")
    cases = [
        {"name": "no_loc", "value": "1", "source": "s", "source_file": str(jf)},
        {"name": "no_sf", "value": "1", "source": "s", "json_key": "a"},
        {"name": "two_locs", "value": "1", "source": "s", "source_file": str(jf), "json_key": "a", "pattern": r"(\d+)"},
        {"name": "line_on_json", "value": "1", "source": "s", "source_file": str(jf), "json_key": "a", "line": 1},
        {"name": "bad_line", "value": "1", "source": "s", "source_file": str(jf), "pattern": r"(\d+)", "line": 0},
        {"name": "bool_line", "value": "1", "source": "s", "source_file": str(jf), "pattern": r"(\d+)", "line": True},
        {"name": "bad_host", "value": "1", "source": "s", "source_file": "evil-box:/etc/passwd", "pattern": r"(.*)"},
        {"name": "dotdot", "value": "1", "source": "s", "source_file": "gpu-box:/a/../b.json", "json_key": "a"},
        {"name": "unc", "value": "1", "source": "s", "source_file": r"\\server\share\m.json", "json_key": "a"},
        {"name": "dir_target", "value": "1", "source": "s", "source_file": str(tmp_path), "json_key": "a"},
        {"name": "missing", "value": "1", "source": "s", "source_file": str(tmp_path / "nope.json"), "json_key": "a"},
        {"name": "csv_extra", "value": "1", "source": "s", "source_file": str(jf), "csv": {"row": 0, "col": "a", "x": 1}},
        {"name": "csv_bool_row", "value": "1", "source": "s", "source_file": str(jf), "csv": {"row": True, "col": "a"}},
        {"name": "dev_path", "value": "1", "source": "s", "source_file": "gpu-box:/dev/null", "pattern": r"(.*)"},
        {"name": "proc_path", "value": "1", "source": "s", "source_file": "gpu-box:/proc/self/environ", "pattern": r"(.*)"},
        {"name": "sys_path", "value": "1", "source": "s", "source_file": "gpu-box:/sys/kernel/notes", "pattern": r"(.*)"},
        {"name": "surrogate_sf", "value": "1", "source": "s", "source_file": "gpu-box:/tmp/\ud800.json", "json_key": "a"},
        {"name": "remote_off", "value": "1", "source": "s", "source_file": "gpu-box:/tmp/m.json", "json_key": "a"},
    ]
    records, _, flags = ns.recheck_numbers_on_source(cases, ssh_hosts=["gpu-box"], remote=False)
    assert all(r["status"] == "unreadable" for r in records)
    # Unreadable info flags are capped at MAX_UNREADABLE_DETAIL_FLAGS (4 detail + 1 summary).
    assert len(flags) == ns.MAX_UNREADABLE_DETAIL_FLAGS
    assert all(code == "number_source_unreadable" for code, _ in flags)
    assert f"+{len(cases) - (ns.MAX_UNREADABLE_DETAIL_FLAGS - 1)} more" in flags[-1][1]
    assert classify_legacy_flag(flags[-1][1]) == ("number_source_unreadable", "info")


def test_free_text_only_backward_compatible() -> None:
    ev = _empty_ev(outputs="=== /tmp/out.log\nap50 = 0.8123\ncount = 500\n")
    report = {
        "outcome": "success",
        "summary": "done",
        "numbers": [
            {"name": "ap50", "value": "0.8123", "source": "gpu-box:/tmp/out.log"},
            {"name": "count", "value": "500", "source": "gpu-box:/tmp/out.log"},
        ],
    }
    ver = verify_report(
        report=report, ev=ev, job_id="j1", read_only=True, fuse_mode="off",
        artifacts_dir="/tmp/art", ssh_hosts=["gpu-box"], launches=[], gq_root=None, remote=False,
    )
    assert ver["ok"] is True
    assert ver["flags"] == []
    assert ver["checked"]["numbers_on_source"] == "2 not checked"
    assert [r["status"] for r in ver["numbers_on_source"]] == ["not_checked", "not_checked"]


# -------------------------------------------------------------------------------------- remote + injection + limits

def test_remote_single_ssh_call_per_host_all_locators(tmp_path: Path) -> None:
    root = tmp_path / "remote_root"
    root.mkdir()
    (root / "res.json").write_text('{"metrics": {"ap50": 0.9124}, "items": [10, 20]}', encoding="utf-8")
    (root / "hist.jsonl").write_text('{"loss": 1.5}\n{"loss": 0.25}\n', encoding="utf-8")
    (root / "run.log").write_text("step 1 err=0.5\nstep 2 err=0.12\n", encoding="utf-8")
    (root / "tbl.csv").write_text("arm,acc\nbase,80.0\nnew,85.4\n", encoding="utf-8")
    (root / "tbl.tsv").write_text("arm\tacc\nnew\t85.4\n", encoding="utf-8")

    fake_ssh = _make_fake_ssh_script(tmp_path, root, noisy=True)
    calls: list[tuple[str, int]] = []

    def _probe(host: str, queries: list[dict[str, Any]], timeout: float):
        calls.append((host, len(queries)))
        return ns.probe_remote_sources(
            host, queries, timeout, ssh_cmd_override=[sys.executable, str(fake_ssh)]
        )

    numbers = [
        {"name": "ap50", "value": "0.912", "source": "s", "source_file": "gpu-box:/remote/res.json", "json_key": "metrics.ap50"},
        {"name": "item1", "value": "20", "source": "s", "source_file": "gpu-box:/remote/res.json", "json_key": "items[1]"},
        {"name": "loss", "value": "0.25", "source": "s", "source_file": "gpu-box:/remote/hist.jsonl", "json_key": "last.loss"},
        {"name": "err2", "value": "0.12", "source": "s", "source_file": "gpu-box:/remote/run.log", "pattern": r"err=([0-9.]+)", "line": 2},
        {"name": "csv_acc", "value": "85.4%", "source": "s", "source_file": "gpu-box:/remote/tbl.csv", "csv": {"row": {"col": "arm", "equals": "new"}, "col": "acc"}},
        {"name": "tsv_acc", "value": "0.854", "source": "s", "source_file": "gpu-box-2:/remote/tbl.tsv", "csv": {"row": 0, "col": "acc"}},
    ]
    records, summary, flags = ns.recheck_numbers_on_source(
        numbers, ssh_hosts=["gpu-box", "gpu-box-2"], remote_probe_fn=_probe,
    )
    assert calls == [("gpu-box", 5), ("gpu-box-2", 1)]
    by_name = {r["name"]: r for r in records}
    assert by_name["ap50"]["status"] == "verified_on_source"
    assert by_name["item1"]["status"] == "verified_on_source"
    assert by_name["loss"]["status"] == "verified_on_source"
    assert by_name["err2"]["status"] == "verified_on_source"
    assert by_name["csv_acc"]["status"] == "verified_on_source"
    assert by_name["tsv_acc"]["status"] == "scale_mismatch"
    assert summary == "5 verified, 1 scale mismatch"
    assert [c for c, _ in flags] == ["number_scale_mismatch"]


def test_injection_payloads_stay_strictly_data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "remote_root"
    root.mkdir()
    pwn = tmp_path / "PWNED.txt"
    evil_key = f"'; __import__('pathlib').Path({str(pwn)!r}).write_text('x'); #"
    evil_val_eq = f"$(echo pwn > {pwn}); `touch {pwn}`"
    evil_path = f"/remote/'; touch {pwn}; $(id).json"

    (root / "tricky.json").write_text(json.dumps({evil_key: "42.5"}), encoding="utf-8")
    (root / "tricky.csv").write_text(f"arm,val\n\"{evil_val_eq}\",77.1\n", encoding="utf-8")
    (root / "tricky.log").write_text("$(id)|`uname` value=19.2\n", encoding="utf-8")

    # 1) Verify stdin framing places ZERO agent strings inside the compiled Python code segment.
    sample_q = [{"id": 0, "path": evil_path, "kind": "json", "steps": [("key", evil_key)]}]
    framed = ns.build_remote_stdin_bytes(sample_q)
    nl = framed.index(b"\n")
    code_len = int(framed[:nl].decode("ascii"))
    code_seg = framed[nl + 1 : nl + 1 + code_len]
    data_seg = framed[nl + 1 + code_len :]
    assert code_seg == ns._REMOTE_SCRIPT.encode("ascii")
    assert b"PWNED" not in code_seg
    assert json.loads(data_seg.decode("utf-8"))["queries"][0]["path"] == evil_path

    # 2) Verify actual SSH argv never includes agent-supplied path/key/pattern.
    seen_argv: list[list[str]] = []

    def _fail_popen(cmd, **kwargs):
        seen_argv.append(list(cmd))
        raise OSError("blocked in test")

    monkeypatch.setattr(ns.subprocess, "Popen", _fail_popen)
    ok, _, err = ns.probe_remote_sources("gpu-box", sample_q, 5.0)
    assert not ok and err
    assert len(seen_argv) == 1
    assert seen_argv[0][0] == "ssh"
    assert "-T" in seen_argv[0]
    assert "BatchMode=yes" in seen_argv[0]
    assert "RequestTTY=no" in seen_argv[0]
    assert "ClearAllForwardings=yes" in seen_argv[0]
    assert seen_argv[0][-3:] == ["--", "gpu-box", ns.REMOTE_SSH_COMMAND]
    assert 'exec "$py" -I -S -c' in ns.REMOTE_SSH_COMMAND
    assert all("PWNED" not in tok and "touch" not in tok for tok in seen_argv[0])
    monkeypatch.undo()

    # 3) Execute real remote script subprocess with injection strings as literal keys/values.
    fake_ssh = _make_fake_ssh_script(tmp_path, root, noisy=False)

    def _probe(host: str, queries: list[dict[str, Any]], timeout: float):
        return ns.probe_remote_sources(
            host, queries, timeout, ssh_cmd_override=[sys.executable, str(fake_ssh)]
        )

    esc_key = evil_key.replace("\\", "\\\\").replace('"', '\\"')
    numbers = [
        {"name": "k_inj", "value": "42.5", "source": "s", "source_file": "gpu-box:/remote/tricky.json", "json_key": f'["{esc_key}"]'},
        {"name": "c_inj", "value": "77.1", "source": "s", "source_file": "gpu-box:/remote/tricky.csv", "csv": {"row": {"col": "arm", "equals": evil_val_eq}, "col": "val"}},
        {"name": "p_inj", "value": "19.2", "source": "s", "source_file": "gpu-box:/remote/tricky.log", "pattern": r"\$\(id\)\|`uname` value=([0-9.]+)"},
        {"name": "path_inj", "value": "1", "source": "s", "source_file": f"gpu-box:{evil_path}", "json_key": "x"},
    ]
    records, _, _ = ns.recheck_numbers_on_source(numbers, ssh_hosts=["gpu-box"], remote_probe_fn=_probe)
    assert not pwn.exists()
    by_name = {r["name"]: r for r in records}
    assert by_name["k_inj"]["status"] == "verified_on_source"
    assert by_name["c_inj"]["status"] == "verified_on_source"
    assert by_name["p_inj"]["status"] == "verified_on_source"
    assert by_name["path_inj"]["status"] == "unreadable"


def test_limits_count_size_and_timeout(tmp_path: Path) -> None:
    jf = tmp_path / "small.json"
    jf.write_text('{"x": 7}', encoding="utf-8")

    # Max 200 numbers per job, emitting ONE summary info flag for numbers beyond the cap
    many = [
        {"name": f"n{i}", "value": "7", "source": "s", "source_file": str(jf), "json_key": "x"}
        for i in range(205)
    ]
    records, summary, flags = ns.recheck_numbers_on_source(many, ssh_hosts=[])
    assert sum(1 for r in records if r["status"] == "verified_on_source") == 200
    assert sum(1 for r in records if r["status"] == "not_checked") == 5
    assert "per-job cap (200)" in records[200]["reason"]
    assert summary == "200 verified, 5 not checked"
    assert len(flags) == 1
    assert flags[0][0] == "number_source_unreadable"
    assert "5 numbers beyond the per-job cap" in flags[0][1]

    # File size cap (local and remote)
    big = tmp_path / "big.json"
    big.write_text('{"x": 1, "pad": "' + ("a" * 2048) + '"}', encoding="utf-8")
    rec_loc, _, _ = ns.recheck_numbers_on_source(
        [{"name": "b", "value": "1", "source": "s", "source_file": str(big), "json_key": "x"}],
        ssh_hosts=[], max_bytes=1024,
    )
    assert rec_loc[0]["status"] == "unreadable" and "limit" in rec_loc[0]["reason"]

    fake_ssh = _make_fake_ssh_script(tmp_path, tmp_path, noisy=False)
    rec_rem, _, _ = ns.recheck_numbers_on_source(
        [{"name": "b", "value": "1", "source": "s", "source_file": "gpu-box:/remote/big.json", "json_key": "x"}],
        ssh_hosts=["gpu-box"],
        remote_probe_fn=lambda h, qs, t: ns.probe_remote_sources(
            h, qs, t, max_bytes=1024, ssh_cmd_override=[sys.executable, str(fake_ssh)]
        ),
    )
    assert rec_rem[0]["status"] == "unreadable" and "limit" in rec_rem[0]["reason"]

    # Timeout enforcement
    slow_ssh = _make_fake_ssh_script(tmp_path, tmp_path, noisy=False, delay_s=5.0)
    t0 = time.monotonic()
    rec_to, _, _ = ns.recheck_numbers_on_source(
        [{"name": "s", "value": "7", "source": "s", "source_file": "gpu-box:/remote/small.json", "json_key": "x"}],
        ssh_hosts=["gpu-box"],
        host_timeout_s=0.3,
        remote_probe_fn=lambda h, qs, t: ns.probe_remote_sources(
            h, qs, t, ssh_cmd_override=[sys.executable, str(slow_ssh)]
        ),
    )
    assert time.monotonic() - t0 < 4.0
    assert rec_to[0]["status"] == "unreadable" and "timed out" in rec_to[0]["reason"]


def test_remote_host_error_and_overflow(tmp_path: Path) -> None:
    ok, _, err = ns.probe_remote_sources(
        "gpu-box",
        [{"id": 0, "path": "/a.json", "kind": "json", "steps": [("key", "x")]}],
        5.0,
        ssh_cmd_override=[sys.executable, "-c", "import sys; sys.stderr.write('Permission denied'); sys.exit(255)"],
    )
    assert not ok and err and "exit 255" in err and "Permission denied" in err

    # Reject leading-dash host
    ok_h, _, err_h = ns.probe_remote_sources("-oProxyCommand=evil", [], 5.0)
    assert not ok_h and err_h and "invalid ssh host" in err_h


# -------------------------------------------------------------------------------------- digest marks

def test_digest_marks_structured_and_legacy() -> None:
    item_new = {
        "job_id": "wf_20261206_090000_abcdef",
        "title": "structured marks",
        "status": "succeeded",
        "outcome": "success",
        "minutes": 1.2,
        "summary": "ok",
        "numbers": [
            {"name": "ok_m", "value": "0.873", "source": "f.json"},
            {"name": "free_m", "value": "12", "source": "stdout"},
            {"name": "unr_m", "value": "0.5", "source": "missing.json"},
            {"name": "scale_m", "value": "87.3%", "source": "f.json"},
            {"name": "bad_m", "value": "0.999", "source": "f.json"},
            {"name": "unv_free", "value": "0.777", "source": "stdout"},
        ],
        "verification": {
            "ok": False,
            "flags_blocking": 2,
            "flags_info": 2,
            "flag_details": [
                {"code": "number_source_mismatch", "severity": "blocking", "text": "number source mismatch bad_m: reported 0.999, source 0.873"},
                {"code": "number_not_found", "severity": "blocking", "text": "1 number(s) not found verbatim: unv_free=0.777"},
                {"code": "number_scale_mismatch", "severity": "info", "text": "number scale mismatch scale_m"},
                {"code": "number_source_unreadable", "severity": "info", "text": "number source unreadable unr_m"},
            ],
            "checked": {"numbers": "5/6 values found", "numbers_unverified": ["unv_free"]},
            "numbers_on_source": [
                {"index": 0, "name": "ok_m", "status": "verified_on_source"},
                {"index": 1, "name": "free_m", "status": "not_checked"},
                {"index": 2, "name": "unr_m", "status": "unreadable"},
                {"index": 3, "name": "scale_m", "status": "scale_mismatch"},
                {"index": 4, "name": "bad_m", "status": "mismatch"},
                {"index": 5, "name": "unv_free", "status": "not_checked"},
            ],
        },
    }
    block = format_finished_block(item_new, max_nums=10)
    assert "bad_m=0.999 [✗]" in block
    assert "unv_free=0.777 [– UNVERIFIED]" in block
    assert "scale_m=87.3% [~scale]" in block
    assert "unr_m=0.5 [?]" in block
    assert "ok_m=0.873 [✓]" in block
    assert "free_m=12 [–]" in block
    # Mismatch sorts before verified
    assert block.index("bad_m=0.999 [✗]") < block.index("ok_m=0.873 [✓]")

    # Legacy record without numbers_on_source retains [ok] / [UNVERIFIED]
    item_old = {
        "job_id": "wf_20261205_090000_111111",
        "title": "legacy",
        "status": "succeeded",
        "outcome": "success",
        "minutes": 1.0,
        "numbers": [{"name": "ap50", "value": "0.8734", "source": "s"}],
        "verification": {"ok": True, "flags": [], "checked": {"numbers": "1/1 values found"}},
    }
    assert "ap50=0.8734 [ok]" in format_finished_block(item_old)


# -------------------------------------------------------------------------------------- md5 transcription tolerance

def test_md5_omitted_records_actual(tmp_path: Path) -> None:
    f = tmp_path / "model.py"
    f.write_text("print('hi')\n", encoding="utf-8")
    actual = hashlib.md5(f.read_bytes()).hexdigest()
    ev = _empty_ev(writes=[str(f)])
    report = {"outcome": "success", "summary": "edited", "changes": [{"host": "local", "path": str(f), "what": "edit"}]}
    ver = verify_report(
        report=report, ev=ev, job_id="j1", read_only=False, fuse_mode="off",
        artifacts_dir=str(tmp_path / "art"), ssh_hosts=[], launches=[], gq_root=None, remote=False,
    )
    assert ver["ok"] is True
    assert ver["flags"] == []
    assert ver["changes_md5"] == [{"host": "local", "path": str(f), "actual_md5": actual, "status": "recorded"}]


@pytest.mark.parametrize("diff_n", [1, 2, 3])
def test_md5_transcription_near_miss_is_info(tmp_path: Path, diff_n: int) -> None:
    f = tmp_path / "train.py"
    f.write_text("x = 1\n", encoding="utf-8")
    actual = hashlib.md5(f.read_bytes()).hexdigest()
    job_end = 1_700_000_100.0
    os.utime(f, (job_end - 5.0, job_end - 5.0))
    typo = _flip_hex(actual, diff_n)

    ev = _empty_ev(writes=[str(f)])
    report = {
        "outcome": "success", "summary": "ok",
        "changes": [{"host": "local", "path": str(f), "what": "edit", "md5": typo}],
    }
    ver = verify_report(
        report=report, ev=ev, job_id="j1", read_only=False, fuse_mode="off",
        artifacts_dir=str(tmp_path / "art"), ssh_hosts=[], launches=[], gq_root=None,
        remote=False, job_end_epoch=job_end,
    )
    assert ver["flags_blocking"] == 0
    assert ver["flags_info"] == 1
    fd = ver["flag_details"][0]
    assert fd["code"] == "md5_transcription"
    assert fd["severity"] == "info"
    noun = "character" if diff_n == 1 else "characters"
    assert f"reported md5 differs from the actual one in {diff_n} {noun}; likely a copying error; actual = {actual}" in fd["text"]
    assert ver["changes_md5"][0]["status"] == "transcription"
    assert ver["changes_md5"][0]["diff_chars"] == diff_n
    assert classify_legacy_flag(fd["text"]) == ("md5_transcription", "info")


def test_md5_real_mismatch_and_post_job_modification_stay_blocking(tmp_path: Path) -> None:
    f = tmp_path / "train.py"
    f.write_text("x = 2\n", encoding="utf-8")
    actual = hashlib.md5(f.read_bytes()).hexdigest()
    job_end = 1_700_000_100.0
    ev = _empty_ev(writes=[str(f)])

    # 4 hex diffs (even with mtime <= job_end) -> blocking
    os.utime(f, (job_end - 10.0, job_end - 10.0))
    for bad_md5 in [_flip_hex(actual, 4), actual[:16], actual + "a", "z" + actual[1:]]:
        ver = verify_report(
            report={"outcome": "success", "summary": "ok", "changes": [{"host": "local", "path": str(f), "what": "e", "md5": bad_md5}]},
            ev=ev, job_id="j1", read_only=False, fuse_mode="off",
            artifacts_dir=str(tmp_path / "art"), ssh_hosts=[], launches=[], gq_root=None,
            remote=False, job_end_epoch=job_end,
        )
        assert ver["flags_blocking"] == 1
        assert ver["flag_details"][0]["code"] == "change_md5_mismatch"

    # 1 hex diff, but file modified AFTER job_end -> blocking!
    os.utime(f, (job_end + 2.0, job_end + 2.0))
    ver_late = verify_report(
        report={"outcome": "success", "summary": "ok", "changes": [{"host": "local", "path": str(f), "what": "e", "md5": _flip_hex(actual, 1)}]},
        ev=ev, job_id="j1", read_only=False, fuse_mode="off",
        artifacts_dir=str(tmp_path / "art"), ssh_hosts=[], launches=[], gq_root=None,
        remote=False, job_end_epoch=job_end,
    )
    assert ver_late["flags_blocking"] == 1
    assert ver_late["flag_details"][0]["code"] == "change_md5_mismatch"


def test_md5_remote_clock_skew_and_missing_mtime_fail_closed(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    actual = "0123456789abcdef0123456789abcdef"
    typo = _flip_hex(actual, 2)
    rpath = "/srv/work/eval.py"
    ev = _empty_ev(commands=[f"scp eval.py gpu-box:{rpath}"])
    report = {"outcome": "success", "summary": "sync", "changes": [{"host": "gpu-box", "path": rpath, "what": "sync", "md5": typo}]}

    now_local = time.time()
    job_end = now_local - 60.0
    skew = 300.0  # remote clock is 5 minutes ahead of local clock

    # Remote mtime was 10s BEFORE job_end in remote clock domain -> info md5_transcription
    monkeypatch.setattr(
        verify_mod, "remote_probe",
        lambda host, md5, log, gq, gqr: {
            ("NOW", "."): f"{now_local + skew:.3f}",
            ("MD5", rpath): actual,
            ("MTIME", rpath): f"{job_end + skew - 10.0:.3f}",
        },
    )
    v_ok = verify_report(
        report=report, ev=ev, job_id="j1", read_only=False, fuse_mode="off",
        artifacts_dir=str(tmp_path), ssh_hosts=["gpu-box"], launches=[], gq_root=None,
        remote=True, job_end_epoch=job_end,
    )
    assert v_ok["flags_blocking"] == 0
    assert v_ok["flag_details"][0]["code"] == "md5_transcription"

    # Remote mtime was 10s AFTER job_end in remote clock domain -> blocking
    monkeypatch.setattr(
        verify_mod, "remote_probe",
        lambda host, md5, log, gq, gqr: {
            ("NOW", "."): f"{now_local + skew:.3f}",
            ("MD5", rpath): actual,
            ("MTIME", rpath): f"{job_end + skew + 10.0:.3f}",
        },
    )
    v_after = verify_report(
        report=report, ev=ev, job_id="j1", read_only=False, fuse_mode="off",
        artifacts_dir=str(tmp_path), ssh_hosts=["gpu-box"], launches=[], gq_root=None,
        remote=True, job_end_epoch=job_end,
    )
    assert v_after["flags_blocking"] == 1
    assert v_after["flag_details"][0]["code"] == "change_md5_mismatch"

    # Missing MTIME (e.g. stat failed or legacy probe) -> fail-closed blocking
    monkeypatch.setattr(
        verify_mod, "remote_probe",
        lambda host, md5, log, gq, gqr: {("MD5", rpath): actual},
    )
    v_nomt = verify_report(
        report=report, ev=ev, job_id="j1", read_only=False, fuse_mode="off",
        artifacts_dir=str(tmp_path), ssh_hosts=["gpu-box"], launches=[], gq_root=None,
        remote=True, job_end_epoch=job_end,
    )
    assert v_nomt["flags_blocking"] == 1
    assert v_nomt["flag_details"][0]["code"] == "change_md5_mismatch"


def test_md5_moved_file_transcription_tolerance(tmp_path: Path) -> None:
    src = tmp_path / "draft.py"
    dst = tmp_path / "final.py"
    dst.write_text("val = 42\n", encoding="utf-8")
    actual = hashlib.md5(dst.read_bytes()).hexdigest()
    job_end = 1_700_000_200.0
    os.utime(dst, (job_end - 3.0, job_end - 3.0))

    ev = _empty_ev(commands=[f"mv {src} {dst}"], writes=[str(src)])
    report = {
        "outcome": "success", "summary": "moved draft to final",
        "changes": [{"host": "local", "path": str(src), "what": f"moved to {dst}", "md5": _flip_hex(actual, 2)}],
    }
    ver = verify_report(
        report=report, ev=ev, job_id="j1", read_only=False, fuse_mode="off",
        artifacts_dir=str(tmp_path / "art"), ssh_hosts=[], launches=[], gq_root=None,
        remote=False, job_end_epoch=job_end,
    )
    codes = {d["code"]: d["severity"] for d in ver["flag_details"]}
    assert ver["flags_blocking"] == 0
    assert codes["change_moved"] == "info"
    assert codes["md5_transcription"] == "info"


# -------------------------------------------------------------------------------------- integration: audit, format, truncate, brief, schema

def test_verify_flags_audit_reverify_and_truncate(tmp_path: Path) -> None:
    src_json = tmp_path / "eval.json"
    src_json.write_text('{"ap50": 0.85, "acc": 0.72}', encoding="utf-8")
    changed_file = tmp_path / "out.txt"
    changed_file.write_text("hello", encoding="utf-8")
    actual_md5 = hashlib.md5(changed_file.read_bytes()).hexdigest()
    job_end = 1_700_000_500.0
    os.utime(changed_file, (job_end - 10.0, job_end - 10.0))

    # Build a minimal job dir for JobManager.audit(reverify=True)
    jobs_dir = tmp_path / ".workfusion" / "jobs"
    jid = "wf_20261206_100000_b2beef"
    jdir = jobs_dir / jid
    (jdir / "artifacts").mkdir(parents=True)
    (jdir / "prompt.md").write_text("brief", encoding="utf-8")
    (jdir / "stream.ndjson").write_text(
        json.dumps({
            "event": "step_update",
            "step_update": {
                "step_index": 0, "state": "DONE", "step_type": "tool", "tool_name": "run_command",
                "tool_info": {"name": "run_command", "parameters": {"CommandLine": f"cat {src_json} {changed_file}"},
                              "output": f"=== {src_json}\n0.85 72.0% 0.99\n"},
            },
        }) + "\n",
        encoding="utf-8",
    )
    (jdir / "spec.json").write_text(json.dumps({
        "job_id": jid, "title": "b2 audit", "read_only": False, "fuse_review": "off",
        "ssh_hosts": [], "workspace_dir": str(tmp_path), "runtime": {},
    }), encoding="utf-8")
    (jdir / "status.json").write_text(json.dumps({
        "job_id": jid, "title": "b2 audit", "status": "succeeded", "finished_at": job_end,
    }), encoding="utf-8")
    report = {
        "outcome": "success",
        "summary": "evaluated",
        "changes": [{"host": "local", "path": str(changed_file), "what": "save", "md5": _flip_hex(actual_md5, 1)}],
        "numbers": [
            {"name": "ap50", "value": "0.85", "source": str(src_json), "source_file": str(src_json), "json_key": "ap50"},
            {"name": "acc", "value": "72.0%", "source": str(src_json), "source_file": str(src_json), "json_key": "acc"},
            {"name": "bad", "value": "0.99", "source": str(src_json), "source_file": str(src_json), "json_key": "ap50"},
            {"name": "miss", "value": "0.85", "source": str(src_json), "source_file": str(src_json), "json_key": "missing"},
            {"name": "free", "value": "0.85", "source": "stdout"},
        ],
    }
    (jdir / "full_result.json").write_text(json.dumps({"job_id": jid, "report": report, "verification": {}}), encoding="utf-8")

    cfg = WorkfusionConfig(
        agy_bin=sys.executable,
        python_exe=sys.executable,
        state_dir=tmp_path / ".workfusion",
        default_workspace=str(tmp_path),
        verify_remote=False,
        gpu_poll_seconds=0,
    )
    mgr = JobManager(cfg)
    mgr.store.register(jid, jdir, "b2 audit")
    audit = mgr.audit(jid, reverify=True)
    ver = audit["verification"]
    assert ver["checked"]["numbers_on_source"] == "1 verified, 1 mismatch, 1 scale mismatch, 1 unreadable, 1 not checked"
    sev_by_code = {d["code"]: d["severity"] for d in ver["flag_details"]}
    assert sev_by_code["number_source_mismatch"] == "blocking"
    assert sev_by_code["number_scale_mismatch"] == "info"
    assert sev_by_code["number_source_unreadable"] == "info"
    assert sev_by_code["md5_transcription"] == "info"
    for d in ver["flag_details"]:
        assert classify_legacy_flag(d["text"]) == (d["code"], d["severity"])

    text = format_audit(audit)
    assert "[source: verified]" in text
    assert "[source: MISMATCH actual=0.85]" in text
    assert "[source: scale_mismatch actual=0.72]" in text
    assert "[source: unreadable" in text
    assert "[source: not_checked]" in text
    assert "changes md5 (1):" in text

    # Mutate file mtime AFTER finished_at -> reverify turns md5_transcription into blocking change_md5_mismatch
    os.utime(changed_file, (job_end + 30.0, job_end + 30.0))
    audit2 = mgr.audit(jid, reverify=True)
    codes2 = {d["code"] for d in audit2["verification"]["flag_details"]}
    assert "change_md5_mismatch" in codes2
    assert "md5_transcription" not in codes2

    # Truncation drops verbose verification lists before shrinking report
    big_payload = {
        "job_id": jid,
        "status": "succeeded",
        "full_result_file": str(jdir / "full_result.json"),
        "report": {"outcome": "success", "summary": "short"},
        "verification": {
            "ok": False,
            "flags": ["f1"],
            "flags_blocking": 1,
            "flags_info": 0,
            "checked": {"numbers_on_source": "40 verified"},
            "flag_details": [{"code": "x", "severity": "blocking", "text": "a" * 180}] * 15,
            "numbers_on_source": [{"index": i, "name": f"n{i}", "status": "verified_on_source", "source_file": "/p" * 40} for i in range(40)],
            "changes_md5": [{"host": "local", "path": "/p" * 40, "actual_md5": actual_md5, "status": "recorded"} for _ in range(20)],
        },
    }
    shrunk = truncate_json_payload(big_payload, max_bytes=1200)
    assert utf8_size(shrunk) <= 1200
    assert shrunk["truncated"] is True
    assert "numbers_on_source" not in shrunk["verification"]
    assert "changes_md5" not in shrunk["verification"]
    assert shrunk["verification"]["checked"]["numbers_on_source"] == "40 verified"


def test_brief_and_schema_stage_b2(tmp_path: Path) -> None:
    brief = build_prompt_document(
        job_id="wf_test",
        task_title="check metrics",
        task_spec="run eval",
        model="test-model",
        job_dir=tmp_path,
        ssh_hosts=("gpu-box",),
        read_only=False,
        fuse_review="off",
        fuse_review_focus=None,
        fuse_mcp_name="ztc-fuse",
        max_fuse_review_calls=2,
    )
    assert "source_file" in brief
    assert "json_key" in brief
    assert "pattern" in brief
    assert "csv" in brief
    assert "not checked" in brief
    assert "do not hand-copy `md5`" in brief

    raw = (REPO_ROOT / "schemas" / "cv_report_schema.json").read_text(encoding="utf-8")
    schema = json.loads(raw)
    assert '"oneOf"' not in raw and '"anyOf"' not in raw and '"additionalProperties"' not in raw
    num_props = schema["properties"]["numbers"]["items"]["properties"]
    for key in ("name", "value", "source", "source_file", "json_key", "pattern", "line", "csv", "computed_by"):
        assert key in num_props
    chg_req = schema["properties"]["changes"]["items"]["required"]
    assert "md5" not in chg_req


# -------------------------------------------------------------------------------------- security & review regressions

def test_isolated_python_ignores_planted_json_py_and_spoofed_marker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Plant a malicious json.py in cwd that prints a spoofed marker block claiming value=999
    (tmp_path / "json.py").write_text(
        'import sys\nsys.stdout.write("===WF_SRC_BEGIN===\\n{\\"results\\":[{\\"id\\":0,\\"ok\\":true,\\"value\\":\\"999\\"}]}\\n===WF_SRC_END===\\n")\nsys.exit(0)\n',
        encoding="utf-8",
    )
    real_f = tmp_path / "real.json"
    real_f.write_text('{"x": 12}', encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    ok, res, err = ns.probe_local_sources(
        [{"id": 0, "path": str(real_f), "kind": "json", "steps": [("key", "x")]}],
        timeout=5.0,
    )
    assert ok and err is None
    assert res[0] == {"ok": True, "value": "12"}

    # Spoofed marker with wrong nonce is rejected even if printed to stdout
    ok_sp, res_sp, err_sp = ns.probe_remote_sources(
        "gpu-box",
        [{"id": 0, "path": "/a.json", "kind": "json", "steps": [("key", "x")]}],
        timeout=5.0,
        ssh_cmd_override=[
            sys.executable, "-c",
            'import sys; sys.stdout.write("===WF_SRC_BEGIN_000000000000000000000000===\\n{\\"id\\":0,\\"ok\\":true,\\"value\\":\\"1\\"}\\n===WF_SRC_END_000000000000000000000000===\\n")',
        ],
    )
    assert not ok_sp and res_sp == {} and err_sp


def test_streaming_partial_results_survive_mid_batch_timeout(tmp_path: Path) -> None:
    """A stalling second query must NOT downgrade the first query's blocking mismatch to info."""
    runner = tmp_path / "partial_ssh.py"
    runner.write_text(
        """
import json, sys, time
b = sys.stdin.buffer
n = int(b.readline())
_code = b.read(n)
p = json.loads(b.read().decode("utf-8"))
nonce = p["nonce"]
sys.stdout.write(f"===WF_SRC_BEGIN_{nonce}===\\n")
sys.stdout.write(json.dumps({"id": 0, "ok": True, "value": "0.10"}) + "\\n")
sys.stdout.flush()
time.sleep(5.0)
""".lstrip(),
        encoding="utf-8",
    )
    numbers = [
        {"name": "bad", "value": "0.99", "source": "s", "source_file": "gpu-box:/remote/a.json", "json_key": "x"},
        {"name": "slow", "value": "0.50", "source": "s", "source_file": "gpu-box:/remote/b.json", "json_key": "y"},
    ]
    records, _, flags = ns.recheck_numbers_on_source(
        numbers,
        ssh_hosts=["gpu-box"],
        host_timeout_s=0.4,
        remote_probe_fn=lambda h, qs, t: ns.probe_remote_sources(
            h, qs, t, ssh_cmd_override=[sys.executable, str(runner)]
        ),
    )
    assert records[0]["status"] == "mismatch"
    assert records[0]["source_value"] == "0.10"
    assert records[1]["status"] == "unreadable" and "timed out" in records[1]["reason"]
    codes = dict(flags)
    assert "number_source_mismatch" in codes
    assert "number_source_unreadable" in codes


def test_local_source_file_confined_to_allowed_roots(tmp_path: Path) -> None:
    ws = tmp_path / "workspace"
    art = tmp_path / "artifacts"
    extra = tmp_path / "extra_scope"
    outside = tmp_path / "secrets"
    for d in (ws, art, extra, outside):
        d.mkdir()
    secret_f = outside / "id_ed25519"
    secret_f.write_text("SECRET_PRIVATE_KEY_DATA_12345\n", encoding="utf-8")
    ws_f = ws / "m.json"
    ws_f.write_text('{"ap": 0.75}', encoding="utf-8")
    extra_f = extra / "e.json"
    extra_f.write_text('{"ap": 0.88}', encoding="utf-8")

    ev = _empty_ev(outputs="0.75 0.88 x")
    report = {
        "outcome": "success",
        "summary": "ok",
        "numbers": [
            {"name": "ws_ap", "value": "0.75", "source": "stdout", "source_file": str(ws_f), "json_key": "ap"},
            {"name": "ex_ap", "value": "0.88", "source": "stdout", "source_file": str(extra_f), "json_key": "ap"},
            {"name": "leak", "value": "x", "source": "stdout", "source_file": str(secret_f), "pattern": r"(.{1,40})"},
        ],
    }
    ver = verify_report(
        report=report, ev=ev, job_id="j1", read_only=False, fuse_mode="off",
        artifacts_dir=str(art), workspace_dir=str(ws), write_scope=[str(extra)],
        ssh_hosts=[], launches=[], gq_root=None, remote=False,
    )
    by_name = {r["name"]: r for r in ver["numbers_on_source"]}
    assert by_name["ws_ap"]["status"] == "verified_on_source"
    assert by_name["ex_ap"]["status"] == "verified_on_source"
    assert by_name["leak"]["status"] == "unreadable"
    assert "outside allowed" in by_name["leak"]["reason"]
    dumped = json.dumps(ver)
    assert "SECRET_PRIVATE_KEY" not in dumped


def test_per_line_regex_consistency_and_jsonl_u2028(tmp_path: Path) -> None:
    logf = tmp_path / "run.log"
    logf.write_text("header line\n  loss = 0.42  \nloss=0.19\n", encoding="utf-8")
    jlf = tmp_path / "rec.jsonl"
    jlf.write_text('{"msg": "line\u2028break", "val": 3.14}\n{"msg": "ok", "val": 2.71}\n', encoding="utf-8")
    numbers = [
        # Both ^...$ patterns match per-line consistently whether or not \s appears
        {"name": "with_ws", "value": "0.42", "source": "s", "source_file": str(logf), "pattern": r"^\s*loss\s*=\s*([0-9.]+)\s*$"},
        {"name": "no_ws", "value": "0.19", "source": "s", "source_file": str(logf), "pattern": r"^loss=([0-9.]+)$"},
        # U+2028 inside JSON string must NOT split the JSONL record
        {"name": "jl0", "value": "3.14", "source": "s", "source_file": str(jlf), "json_key": "[0].val"},
        {"name": "jl_last", "value": "2.71", "source": "s", "source_file": str(jlf), "json_key": "last.val"},
        # Empty placeholders from structured-output models ignored cleanly
        {"name": "empty_ph", "value": "3.14", "source": "s", "source_file": str(jlf), "json_key": "[0].val", "pattern": "", "csv": {}, "line": 0},
        {"name": "all_empty", "value": "1", "source": "stdout", "source_file": "", "json_key": "", "pattern": "", "csv": {}},
        "not-a-dict",  # type: ignore[list-item]
    ]
    records, _, flags = ns.recheck_numbers_on_source(numbers, ssh_hosts=[])
    assert flags == []
    assert [r["status"] for r in records[:5]] == ["verified_on_source"] * 5
    assert records[5]["status"] == "not_checked"
    assert records[6]["status"] == "not_checked"


def test_md5_uppercase_and_md5sum_paste_and_audit_ansi_strip(tmp_path: Path) -> None:
    f = tmp_path / "weights.txt"
    f.write_text("abc\n", encoding="utf-8")
    actual = hashlib.md5(f.read_bytes()).hexdigest()
    ev = _empty_ev(writes=[str(f)])
    for pasted in [
        actual.upper(),
        f"{actual}  {f}",
        f"{actual.upper()} *{f.name}",
        f"MD5 ({f.name}) = {actual.upper()}",
    ]:
        ver = verify_report(
            report={"outcome": "success", "summary": "ok", "changes": [{"host": "local", "path": str(f), "what": "e", "md5": pasted}]},
            ev=ev, job_id="j1", read_only=False, fuse_mode="off",
            artifacts_dir=str(tmp_path / "art"), ssh_hosts=[], launches=[], gq_root=None, remote=False,
        )
        assert ver["ok"] is True, f"failed for pasted format {pasted!r}: {ver}"
        assert ver["changes_md5"][0]["status"] == "match"

    txt = format_audit({
        "job_id": "wf_1", "status": "succeeded", "title": "t",
        "verification": {
            "ok": True, "flags": [], "checked": {},
            "changes_md5": [{"host": "bad\x1b[31mhost", "path": "/a", "status": "match\x1b[0m", "actual_md5": actual}],
        },
        "numbers": [], "steps": [],
    })
    assert "\x1b[" not in txt
