### Task specification

{{TASK}}

### Template guidance: `experiment`

#### Workflow
- **Smoke first**: run new/modified training or eval code for a few steps via `gq` with a short `timeout_min`; verify shapes, finite falling loss, and output files before any full run.
- **GPU via `gq` only**: submit all GPU jobs through `gq` using `{GPU}` (never pick GPU indices manually). Verify startup (`gq ls` and `gq log <id> 20`), and report every `gq` id, state, and log path under `server_jobs`.
- **Review**: run `ztc-fuse` before GPU runs > ~1 GPU-hour on new/changed training, loss, metric, data, or eval code.

#### Acceptance checklist (record in `checks`: `pass` | `fail` | `not_run`)
- [ ] Code synced (`md5` omitted or pasted verbatim), shell scripts LF + `bash -n`.
- [ ] Smoke run succeeded with finite metrics and expected outputs.
- [ ] Full run(s) submitted to `gq` with unique id(s), measured `need_mib`, confirmed running/done.
- [ ] Every task-specific criterion above verified from real outputs.

#### What not to touch by default
- Existing outputs, checkpoints, datasets, and historical logs (always write to new paths).
- Test-split data/evals unless explicitly authorized above.
- Other workstreams' active jobs, and coordinator logs (e.g. `DECISIONS.md`) unless requested.

#### Reporting numbers (structured sources)
- For every key metric/count, set `source_file` (`<host>:/abs/path` or local absolute path, e.g. `gpu-box:/work/exp/metrics.json`) plus **one** locator: `json_key` (prefer fixed `[N]` over `last` for `.jsonl`), `pattern` (single-line regex, 1 capture group, optional 1-based `line`), or `csv` (`{"row": 0|{"col":"...","equals":"..."}, "col":"..."}`).
- Copy values verbatim without rounding; set `computed_by` for derived values.

#### When to park
- If the task expects post-run readout and a remote `gq` job takes **> ~15 min**, end with `outcome: "parked"` and `park.wait_for` (`gq_ids` or atomic `path_exists` sentinel) instead of waiting in foreground.
- If asked only to submit and confirm startup, end with `outcome: "success"`. Never park on local processes.

#### Project notes (`notes_suggestions`)
- Add optional `notes_suggestions` (`topic`, `text` <= 400 chars, `evidence`; max 10) only for durable, reusable project facts (paths, script roles, env/tool quirks) — not results or opinions.
