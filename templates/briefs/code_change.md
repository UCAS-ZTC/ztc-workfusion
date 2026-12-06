### Task specification

{{TASK}}

### Template guidance: `code_change`

#### Execution workflow
- **Tests first**: locate and run the relevant existing test suite (or write a focused reproduction test) before changing production code so baseline behavior is verified.
- **Minimal diff**: change only what the task requests; keep existing public interfaces, configs, and persisted record formats backward compatible unless the task says otherwise.
- **Independent review**: run a `ztc-fuse` review (`no-tools`, full diff pasted) after non-trivial logic changes and **before** launching any GPU job or long remote run on the changed code. Record findings, fixes, and rejected items (with reason) in `fuse_review`.

#### Acceptance checklist (record each in `checks` as `pass` / `fail` / `not_run`)
- [ ] Baseline check / reproduction observed before editing.
- [ ] Focused new or updated tests cover the change and edge cases.
- [ ] Full relevant test command passes after final edits (record exact pass/fail count).
- [ ] Diff reviewed for scope discipline, no stray/debug files, and no secrets or private names.
- [ ] Any remote code sync verified (shell scripts LF + `bash -n`; omit `changes[].md5` or paste verbatim from tool output).

#### What not to touch by default
- Files outside the declared `write_scope` or unrelated modules/refactors.
- Existing experiment outputs, datasets, checkpoints, git history/push/merge unless requested.
- Live scripts currently executed by active remote jobs (stage to `.new` then atomic `mv` if updating).

#### Reporting numbers (structured sources)
- Report exact test counts, metrics, or byte/timing numbers verbatim from tool outputs. For numbers read from saved files, include `source_file` plus **exactly one** locator (`json_key`, `pattern` + optional 1-based `line`, or `csv`).
- In `changes`, list every created/modified file; do not hand-copy `md5`.

#### When to park
- Pure local edits/unit tests never park. Only use `outcome: "parked"` if the task includes launching a remote verification/smoke job via SSH expected to run **> ~15 min** with follow-up readout required. Never park on local processes.

#### Project notes (`notes_suggestions`)
- Add optional `notes_suggestions` (`topic`, `text` ≤ 400 chars, `evidence`; max 10) for durable repo/build/test/env quirks discovered (e.g. non-obvious test command flags, fixture traps, tool limits) — not summaries of this diff.
