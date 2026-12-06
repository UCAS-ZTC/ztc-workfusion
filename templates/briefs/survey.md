### Task specification

{{TASK}}

### Template guidance: `survey`

#### Execution workflow
- **Read-only inspection**: inspect directories, code, configs, logs, and queue status without modifying repository files, altering remote state, or launching jobs.
- **File paths for everything**: back every claim, symbol, script role, config key, and data location with its exact absolute path (or repo-relative path plus line range where helpful). Clearly separate verified facts from unknowns or unreadable files.
- **Long inventories**: write detailed tables/listings into a markdown file under the job's local `artifacts/` directory, list it in `artifacts`, and keep `summary` ≤ 300 chars.

#### Acceptance checklist (record each in `checks` as `pass` / `fail` / `not_run`)
- [ ] Every question/area listed in the task specification inspected directly from source files/commands.
- [ ] Every referenced script, config, and output directory cited with an exact path.
- [ ] Missing, inaccessible, or ambiguous items noted explicitly under `open_issues` or `needs_decision`.
- [ ] No files edited outside the job's `artifacts/` directory and no jobs/processes launched.

#### What not to touch by default
- All local and remote source files, configs, datasets, checkpoints, experiment outputs, and running jobs.
- Test-split data unless explicitly authorized in the task above.
- Do not pull bulk/binary files (checkpoints, images, archives) to the local machine.

#### Reporting numbers (structured sources)
- For exact counts, sizes, or config values pulled from files, provide `source_file` (`<host>:/abs/path` or local absolute path, e.g. `gpu-box:/work/proj/config.json`) plus **exactly one** locator (`json_key`, `pattern` + optional 1-based `line`, or `csv`).
- Print `=== <full path>` right before each file when displaying several files in one command.

#### When to park
- Surveys are read-only and complete in one pass — do **not** launch long remote jobs or park. If something is still running on a remote host, record its current state and finish.

#### Project notes (`notes_suggestions`) — encouraged
- Actively populate `notes_suggestions` (`topic`, `text` ≤ 400 chars, `evidence`; max 10) with durable, reusable project facts that will save future jobs from re-exploring (key paths, script entry points, Python envs, queue conventions, tool/data quirks). Exclude transient states, results, and opinions.
