### Task specification

{{TASK}}

### Template guidance: `readout`

#### Workflow
- **Read existing outputs only**: inspect completed logs, metrics, and queue records read-only. Do **not** start training, launch GPU jobs, edit code, or modify checkpoints/datasets.
- **Pre-registered criteria only**: compare observed values strictly against the criteria/thresholds named in the task above. Do **not** extrapolate, invent thresholds, choose research directions, or interpret beyond those criteria; place ambiguous items under `needs_decision`.

#### Acceptance checklist (record in `checks`: `pass` | `fail` | `not_run`)
- [ ] Target runs/outputs exist and completion status (`gq` state / exit code / epoch) is verified.
- [ ] Every key number extracted verbatim from its source file.
- [ ] Each pre-registered criterion evaluated mechanically (`pass` | `fail` | `not_run` with reason).
- [ ] No source files edited and no training/eval jobs launched.

#### What not to touch by default
- All repository files, scripts, configs, checkpoints, datasets, existing outputs, and remote queue jobs.
- Write temporary helper scripts or long tables only under the job's local `artifacts/` directory.
- Test-split files unless explicitly authorized above.

#### Reporting numbers (structured sources)
- **Every** number in the readout must include `source_file` (`<host>:/abs/path` or local absolute path, e.g. `gpu-box:/work/run/eval.json`) plus **one** locator: `json_key` (prefer fixed `[N]` over `last` for `.jsonl`), `pattern` (single-line regex, 1 capture group, optional 1-based `line`), or `csv` (`{"row": 0|{"col":"...","equals":"..."}, "col":"..."}`).
- Print `=== <full path>` before contents when printing multiple files in one command. Never round or fabricate missing entries.

#### When to park
- Normally do **not** park (never launch training). Only park (`gq_ids` or sentinel `path_exists`) if a referenced remote `gq` job is still running (> ~15 min) and the task explicitly asks you to wait; otherwise report its live state and finish cleanly.

#### Project notes (`notes_suggestions`)
- Add optional `notes_suggestions` (`topic`, `text` <= 400 chars, `evidence`; max 10) only for durable schema/path/script conventions — never experiment results or interpretations.
