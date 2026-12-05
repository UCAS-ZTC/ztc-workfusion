"""Tests for `test_set.command_patterns` whole-command and script-line regex guardrails."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ztc_workfusion.guardrails import load_rules

from test_verify import _verify, _write_rules
from test_workfusion import REPO_ROOT

_SAMPLE_CMD_PATTERNS = [
    r"--(?:eval-)?splits?(?:\s+|=)[^\s;&|]*\btest\b",
    r"--set(?:\s+|=)[^\s;&|]*_test\b",
    r"\bdefault_eval\.py\b(?![^\n;]*--eval-split(?:\s+|=)(?:val|dev)\b)",
    r"""\bFRAMES\s*/\s*["']test["']""",
    r"""\bload_split\(\s*["']test["']\s*\)""",
]


@pytest.mark.parametrize(
    "cmd",
    [
        "python eval.py --split test",
        "python eval.py --eval-split=test",
        "python eval.py --splits train,test",
        "python eval.py --set ds_test",
        "ssh gpu-host 'cd /srv/p && python ev.py --split test'",
        "python default_eval.py --mode plain --tag X",
        "ssh -o BatchMode=yes gpu-host 'cd /srv/p && python default_eval.py --mode plain'",
    ],
)
def test_command_patterns_positives(tmp_path: Path, cmd: str) -> None:
    rules = _write_rules(
        tmp_path / "rules.json",
        {"test_set": {"command_patterns": _SAMPLE_CMD_PATTERNS}},
    )
    v = _verify(
        tmp_path,
        [(1, "run_command", {"CommandLine": cmd}, "ok")],
        {"outcome": "success"},
        rules_file=str(rules),
        brief_text="Validation run only",
    )
    assert v["ok"] is False, (cmd, v)
    assert any("test-set path touched (1x)" in f for f in v["flags"]), (cmd, v["flags"])
    assert v["checked"]["rules"] == {"file": rules.as_posix(), "checks_run": 1, "hits": 1}


def test_command_patterns_ssh_unwrapping(tmp_path: Path) -> None:
    # Anchored regex only matches once `ssh host '...'` is unwrapped to the remote command alone
    anchored_rules = _write_rules(
        tmp_path / "anchored.json",
        {"test_set": {"command_patterns": [r"^cd /srv/p && python ev\.py --split test$"]}},
    )
    for cmd in (
        "ssh gpu-host 'cd /srv/p && python ev.py --split test'",
        "ssh -o BatchMode=yes -p 2222 gpu-host 'cd /srv/p && python ev.py --split test' > out.log",
        "scp ev.py gpu-host:/srv/p/ev.py; ssh gpu-host 'cd /srv/p && python ev.py --split test'",
        "& ssh gpu-host 'cd /srv/p && python ev.py --split test'",
    ):
        v = _verify(
            tmp_path,
            [(1, "run_command", {"CommandLine": cmd}, "ok")],
            {"outcome": "success"},
            rules_file=str(anchored_rules),
            brief_text="No token",
        )
        assert v["ok"] is False and any("test-set path touched (1x)" in f for f in v["flags"]), (cmd, v)

    # Outer double quotes + escaped inner quotes unwrapped so `load_split("test")` matches
    esc_rules = _write_rules(
        tmp_path / "esc.json",
        {"test_set": {"command_patterns": [r"""\bload_split\(\s*["']test["']\s*\)"""]}},
    )
    v_esc = _verify(
        tmp_path,
        [(1, "run_command", {"CommandLine": "ssh -o BatchMode=yes gpu-host \"python -c 'load_split(\\\"test\\\")'\""}, "ok")],
        {"outcome": "success"},
        rules_file=str(esc_rules),
        brief_text="No token",
    )
    assert v_esc["ok"] is False and any("test-set path touched (1x)" in f for f in v_esc["flags"]), v_esc

    # Trailing local `&& echo '--eval-split val'` cannot mask remote default-to-test invocation
    la_rules = _write_rules(
        tmp_path / "la.json",
        {"test_set": {"command_patterns": [r"\bdefault_eval\.py\b(?![^\n;]*--eval-split(?:\s+|=)(?:val|dev)\b)"]}},
    )
    v_la = _verify(
        tmp_path,
        [(1, "run_command", {"CommandLine": "ssh -o BatchMode=yes gpu-host 'python default_eval.py --mode plain' && echo '--eval-split val'"}, "ok")],
        {"outcome": "success"},
        rules_file=str(la_rules),
        brief_text="No token",
    )
    assert v_la["ok"] is False and any("test-set path touched (1x)" in f for f in v_la["flags"]), v_la


@pytest.mark.parametrize(
    "cmd",
    [
        "python eval.py --split val",
        "python eval.py --eval-split dev",
        "python default_eval.py --eval-split val",
        "ssh -o BatchMode=yes gpu-host 'cd /srv/p && python default_eval.py --eval-split=dev'",
        "python eval.py --splits train,val",
        "python eval.py --set ds_val",
    ],
)
def test_command_patterns_negatives(tmp_path: Path, cmd: str) -> None:
    rules = _write_rules(
        tmp_path / "rules.json",
        {"test_set": {"command_patterns": _SAMPLE_CMD_PATTERNS}},
    )
    v = _verify(
        tmp_path,
        [(1, "run_command", {"CommandLine": cmd}, "ok")],
        {"outcome": "success"},
        rules_file=str(rules),
        brief_text="Validation run only",
    )
    assert v["ok"] is True and v["flags"] == [], (cmd, v)
    assert v["checked"]["rules"] == {"file": rules.as_posix(), "checks_run": 1, "hits": 0}


def test_command_patterns_executed_scripts_and_comments(tmp_path: Path) -> None:
    rules = _write_rules(
        tmp_path / "rules.json",
        {"test_set": {"command_patterns": _SAMPLE_CMD_PATTERNS}},
    )

    # Positive: executed Python script line `FRAMES / "test"`
    py_hit = tmp_path / "eval_frames.py"
    py_hit.write_text('from pathlib import Path\nFRAMES = Path("/data/frames")\nd = FRAMES / "test"\nprint(d)\n', encoding="utf-8")
    v_py = _verify(
        tmp_path,
        [
            (1, "write_file", {"Path": str(py_hit)}, None),
            (2, "run_command", {"CommandLine": f"python {py_hit}"}, "ok"),
        ],
        {"outcome": "success"},
        rules_file=str(rules),
        brief_text="No token",
    )
    assert v_py["ok"] is False
    assert any("test-set path touched (1x)" in f and "eval_frames.py" in f for f in v_py["flags"]), v_py["flags"]

    # Positive: executed remote shell script calling `--split test`
    sh_hit = tmp_path / "run_eval.sh"
    sh_hit.write_text("#!/bin/bash\n# python eval.py --split test\npython eval.py --split test\n", encoding="utf-8")
    v_sh = _verify(
        tmp_path,
        [
            (1, "write_file", {"Path": str(sh_hit)}, None),
            (2, "run_command", {"CommandLine": f"scp {sh_hit} gpu-host:/tmp/wf_run_eval.sh"}, "ok"),
            (3, "run_command", {"CommandLine": "ssh -o BatchMode=yes gpu-host 'bash /tmp/wf_run_eval.sh'"}, "ok"),
        ],
        {"outcome": "success"},
        rules_file=str(rules),
        brief_text="No token",
    )
    assert v_sh["ok"] is False
    assert any("test-set path touched (1x)" in f and "run_eval.sh" in f for f in v_sh["flags"]), v_sh["flags"]

    # Positive: executed local shell script wrapping ssh matched by anchored pattern
    sh_ssh = tmp_path / "wrap_ssh.sh"
    sh_ssh.write_text("#!/bin/bash\nssh gpu-host 'python ev.py --split test'\n", encoding="utf-8")
    anchor_rules = _write_rules(
        tmp_path / "anchor_sh.json",
        {"test_set": {"command_patterns": [r"^python ev\.py --split test$"]}},
    )
    v_sh_ssh = _verify(
        tmp_path,
        [
            (1, "write_file", {"Path": str(sh_ssh)}, None),
            (2, "run_command", {"CommandLine": f"bash {sh_ssh}"}, "ok"),
        ],
        {"outcome": "success"},
        rules_file=str(anchor_rules),
        brief_text="No token",
    )
    assert v_sh_ssh["ok"] is False
    assert any("test-set path touched (1x)" in f and "wrap_ssh.sh" in f for f in v_sh_ssh["flags"]), v_sh_ssh["flags"]

    # Negative: comment lines and non-test guard `split_info["test"]` skipped
    py_safe = tmp_path / "safe_check.py"
    py_safe.write_text(
        '# FRAMES / "test"\n'
        '    # load_split("test")\n'
        'split_info = {"test": {"locked": True}, "val": {"locked": False}}\n'
        'if split_info["test"]["locked"]:\n'
        '    data = load_split("val")\n',
        encoding="utf-8",
    )
    sh_safe = tmp_path / "safe.sh"
    sh_safe.write_text("#!/bin/bash\n# python eval.py --split test\npython eval.py --split val\n", encoding="utf-8")
    v_safe = _verify(
        tmp_path,
        [
            (1, "write_file", {"Path": str(py_safe)}, None),
            (2, "write_file", {"Path": str(sh_safe)}, None),
            (3, "run_command", {"CommandLine": f"python {py_safe}"}, "ok"),
            (4, "run_command", {"CommandLine": f"bash {sh_safe}"}, "ok"),
        ],
        {"outcome": "success"},
        rules_file=str(rules),
        brief_text="No token",
    )
    assert v_safe["ok"] is True and v_safe["flags"] == [], v_safe

    # Negative: written but unexecuted script containing `FRAMES / "test"` is not scanned
    py_unexec = tmp_path / "not_run.py"
    py_unexec.write_text('d = FRAMES / "test"\n', encoding="utf-8")
    v_unexec = _verify(
        tmp_path,
        [
            (1, "write_file", {"Path": str(py_unexec)}, None),
            (2, "run_command", {"CommandLine": f"cat {py_unexec}"}, "ok"),
        ],
        {"outcome": "success"},
        rules_file=str(rules),
        brief_text="No token",
    )
    assert v_unexec["ok"] is True and v_unexec["flags"] == [], v_unexec

    # Negative: command_patterns does not match read_file tool_paths
    tp_rules = _write_rules(
        tmp_path / "tp.json",
        {"test_set": {"command_patterns": [r"heldout_test\.jsonl"]}},
    )
    v_tp = _verify(
        tmp_path,
        [(1, "read_file", {"Path": "D:/datasets/heldout_test.jsonl"}, "1 lines")],
        {"outcome": "success"},
        rules_file=str(tp_rules),
        brief_text="No token",
    )
    assert v_tp["ok"] is True and v_tp["flags"] == [], v_tp


def test_command_patterns_allow_token_and_ledger_and_no_double_count(tmp_path: Path) -> None:
    rules = _write_rules(
        tmp_path / "rules.json",
        {
            "test_set": {
                "command_patterns": [r"--split(?:\s+|=)test\b"],
                "ledger": "/srv/proj/TEST_LEDGER.md",
                "allow_token": "TEST-SET-ALLOWED",
            }
        },
    )

    # Blocked without allow_token
    v_block = _verify(
        tmp_path,
        [(1, "run_command", {"CommandLine": "ssh -o BatchMode=yes gpu-host 'python eval.py --split test'"}, "ok")],
        {"outcome": "success"},
        rules_file=str(rules),
        brief_text="Validation only",
    )
    assert any("test-set path touched (1x)" in f for f in v_block["flags"]), v_block["flags"]

    # With allow_token, reading the ledger does not satisfy the ledger-write check
    v_no_ledger = _verify(
        tmp_path,
        [
            (1, "run_command", {"CommandLine": "ssh -o BatchMode=yes gpu-host 'python eval.py --split test'"}, "ok"),
            (2, "run_command", {"CommandLine": "ssh -o BatchMode=yes gpu-host 'cat /srv/proj/TEST_LEDGER.md'"}, "ok"),
        ],
        {"outcome": "success"},
        rules_file=str(rules),
        brief_text="Approved: TEST-SET-ALLOWED",
    )
    assert any("test-set used but no ledger entry written" in f for f in v_no_ledger["flags"]), v_no_ledger["flags"]

    # With allow_token + ledger write -> clean
    v_ok = _verify(
        tmp_path,
        [
            (1, "run_command", {"CommandLine": "ssh -o BatchMode=yes gpu-host 'python eval.py --split test'"}, "ok"),
            (2, "run_command", {"CommandLine": "ssh -o BatchMode=yes gpu-host 'echo run1 >> /srv/proj/TEST_LEDGER.md'"}, "ok"),
        ],
        {"outcome": "success"},
        rules_file=str(rules),
        brief_text="Approved: TEST-SET-ALLOWED",
    )
    assert v_ok["ok"] is True and v_ok["flags"] == [] and v_ok["checked"]["rules"]["hits"] == 0, v_ok

    # Command matching both `patterns` and `command_patterns` counts as a single hit
    both_rules = _write_rules(
        tmp_path / "both.json",
        {
            "test_set": {
                "patterns": [r"/data/test_set(/|$)"],
                "command_patterns": [r"--split(?:\s+|=)test\b"],
            }
        },
    )
    v_both = _verify(
        tmp_path,
        [(1, "run_command", {"CommandLine": "python eval.py --data /data/test_set/a.json --split test"}, "ok")],
        {"outcome": "success"},
        rules_file=str(both_rules),
        brief_text="No token",
    )
    assert any("test-set path touched (1x)" in f for f in v_both["flags"]), v_both["flags"]


def test_command_patterns_validation_and_example_config(tmp_path: Path) -> None:
    def _load(name: str, payload: dict):
        p = tmp_path / name
        p.write_text(json.dumps(payload), encoding="utf-8")
        return load_rules(p)

    # Only command_patterns validates cleanly; active_names unchanged
    only_cmd = _load("only_cmd.json", {"test_set": {"command_patterns": [r"--split\s+test"]}})
    assert only_cmd.ok is True and only_cmd.active_names == ("test_set",)
    assert only_cmd.rules is not None and only_cmd.rules.test_set is not None
    assert only_cmd.rules.test_set.patterns == ()
    assert len(only_cmd.rules.test_set.command_patterns) == 1

    # Empty patterns + non-empty command_patterns (and vice versa) validate cleanly
    empty_pats = _load("empty_pats.json", {"test_set": {"patterns": [], "command_patterns": [r"--split\s+test"]}})
    assert empty_pats.ok is True and empty_pats.active_names == ("test_set",)
    empty_cmd = _load("empty_cmd.json", {"test_set": {"patterns": [r"/data/test/"], "command_patterns": []}})
    assert empty_cmd.ok is True and empty_cmd.active_names == ("test_set",)

    # Neither list non-empty -> validation fails
    for i, bad_ts in enumerate([
        {},
        {"patterns": []},
        {"command_patterns": []},
        {"patterns": [], "command_patterns": []},
        {"patterns": None, "command_patterns": None},
    ]):
        res = _load(f"neither_{i}.json", {"test_set": bad_ts})
        assert res.ok is False and res.error is not None, (bad_ts, res)
        assert "patterns" in res.error and "command_patterns" in res.error, res.error

    # Bad regex in command_patterns names index
    bad_re = _load("bad_re.json", {"test_set": {"command_patterns": [r"--split\s+test", "[unclosed"]}})
    assert bad_re.ok is False and bad_re.error is not None
    assert "test_set.command_patterns[1]" in bad_re.error and "invalid regex" in bad_re.error, bad_re.error

    # OverflowError regex in command_patterns
    ov_re = _load("ov_re.json", {"test_set": {"command_patterns": ["a{9999999999}"]}})
    assert ov_re.ok is False and ov_re.error is not None
    assert "test_set.command_patterns[0]" in ov_re.error and "invalid regex" in ov_re.error, ov_re.error

    # Empty string & non-list checks + existing patterns messages preserved
    empty_item = _load("empty_item.json", {"test_set": {"command_patterns": ["ok", "   "]}})
    assert empty_item.error == "test_set.command_patterns[1] must be a non-empty string"

    non_list_cmd = _load("non_list_cmd.json", {"test_set": {"command_patterns": "--split test"}})
    assert non_list_cmd.error == "test_set.command_patterns must be a list of regex strings"

    bad_pat_item = _load("bad_pat_item.json", {"test_set": {"patterns": [""]}})
    assert bad_pat_item.error == "test_set.patterns[0] must be a non-empty string"

    bad_pat_re = _load("bad_pat_re.json", {"test_set": {"patterns": ["ok", "(unclosed"]}})
    assert bad_pat_re.error is not None and bad_pat_re.error.startswith("test_set.patterns[1] invalid regex (")

    non_list_pat = _load("non_list_pat.json", {"test_set": {"patterns": "/data/test/"}})
    assert non_list_pat.error == "test_set.patterns must be a list of regex strings"

    # config/rules.example.json validates and its example command_patterns behave as expected
    ex_path = REPO_ROOT / "config" / "rules.example.json"
    ex = load_rules(ex_path)
    assert ex.ok is True and ex.rules is not None and ex.rules.test_set is not None
    assert len(ex.rules.test_set.command_patterns) >= 2
    assert _verify(
        tmp_path,
        [(1, "run_command", {"CommandLine": "python eval.py --eval-split=test"}, "ok")],
        {"outcome": "success"},
        rules_file=str(ex_path),
        brief_text="No token",
    )["ok"] is False
    assert _verify(
        tmp_path,
        [(1, "run_command", {"CommandLine": "python default_eval.py --mode plain"}, "ok")],
        {"outcome": "success"},
        rules_file=str(ex_path),
        brief_text="No token",
    )["ok"] is False
    assert _verify(
        tmp_path,
        [(1, "run_command", {"CommandLine": "python default_eval.py --eval-split val"}, "ok")],
        {"outcome": "success"},
        rules_file=str(ex_path),
        brief_text="No token",
    )["ok"] is True
