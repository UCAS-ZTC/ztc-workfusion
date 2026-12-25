### Task specification

{{TASK}}

### Template guidance: `engineering` (thorough software engineering)

#### Execution workflow (quality over speed)
- **Read first, edit second**: inspect all relevant modules, callers, interfaces, configs, and tests thoroughly before editing; fix root causes and invariants rather than surface patches.
- **Complete, clean design**: handle edge cases, error paths, typing, backward compatibility, and security boundaries cleanly. Keep diffs scoped and free of debug clutter.
- **Verify thoroughly without silent truncation**: run targeted new tests AND relevant regression suites to completion. Never pipe test or diagnostic commands through `| head` / `| tail` that hide counts or errors; check both exit status and complete outputs.
- **Independent review**: if `fuse_review` is `auto` or `required`, request review before risky or long remote runs; if `off`, provide clear diff and test evidence in `details` and `artifacts/` for independent coordinator audit.

#### Acceptance checklist (record each in `checks` as `pass` / `fail` / `not_run`)
- [ ] Existing code paths, contracts, and baseline tests inspected before edits.
- [ ] Implementation handles edge cases, errors, and backward compatibility.
- [ ] New/updated unit and integration tests cover changed behavior and failure modes.
- [ ] Full relevant test command passes with exact verbatim pass/fail/skip counts.
- [ ] Diff inspected for scope discipline, no stray files, and zero secrets.

#### What not to touch by default
- Files outside `write_scope`, unrelated refactors, git history/pushes, user configs, or credentials unless explicitly requested.

#### Reporting (`details`, `artifacts`, `numbers`)
- Put concise outcomes in `summary`, thorough design rationale and verification notes in optional `details`, and large diffs/logs in `<job_dir>/artifacts/` (listed in `artifacts`).
- Report exact counts verbatim; for values read from files, include `source_file` plus **one** locator (`json_key`, `pattern`, or `csv`). List every changed file in `changes` (omit `md5` or paste verbatim).

#### When to park
- Pure local engineering tasks never park. Only use `outcome: "parked"` for long remote SSH/Colab jobs (> ~15 min); never park on local processes.

#### Project notes (`notes_suggestions`)
- Add optional `notes_suggestions` (`topic`, `text` <= 400 chars, `evidence`; max 10) for durable repo/build/test/env facts useful to future engineers.
