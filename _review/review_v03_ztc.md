# ztc-fuse review of v0.3 supervision layer (Opus 5.5 xhigh, read-only, 2026-12-05) - dispositions

The reviewer could not read the real streams (permission denied). The facts below were checked by the coordinator
on real eval jobs instead:
- `read_file` outputs only "N lines, M bytes".
- `write_file` / `edit_file` carry only `Path`.
- Full outputs are in `brain/<conv>/.system_generated/steps/<n>/output.txt`.
- MCP calls go through `call_mcp_tool` with `ServerName` / `ToolName`.

| # | Finding | Disposition |
|---|---|---|
| 1 | `computed_by` was too lenient, and it skipped the value check | Accepted. A path token (≥ 4 characters) or a probe of at least 12 characters must occur in the commands, and the value itself must also have been printed. |
| 2 | Outputs of write tools and of ztc-fuse calls counted as value evidence | Accepted. Those outputs, and the agent's own notes (`update_steps`), are excluded. |
| 3 | The agent's own notes satisfied the source check | Accepted. Sources are matched only against commands, path arguments, and scripts it wrote **and ran**. Its own written files are never read back as evidence. |
| 4 | Number matching | Accepted the cheap parts: the lookahead is now `(?![\d]\|\.\d)`; `-` is in the lookbehind; every token with 2 or more digits is tested, after a verbatim try. The inherent limits are documented in the module docstring, and `checked.typed_values` was added for the spot check. |
| 5 | `changes` | Accepted: the `host:path` form; case-insensitive host; `~/` becomes `"$HOME"/`; a "never touched" flag; a `not_checkable` count. |
| 6 | gq state | Accepted: actual `failed` is flagged unless the claim was failed; the earliest state word in the claim wins. |
| 7 | Fuse counting | Accepted: requires `ServerName == ztc-fuse` and `ToolName == delegate`; `required` needs a successful call; claims are compared with attempts. |
| 8 | A local `PermissionError` voided the whole verification; UNC paths | Accepted: the file is reported as "UNREADABLE", and UNC paths are not checkable. |
| 9 | Runner hang | Accepted: ssh now runs as Popen with communicate(timeout), then a tree kill, then a bounded drain. Each piece is capped at 2 MB, and status shows `waiting_for` during the check. |
| 10 | Read-only bypass | Accepted: commands are judged per `;`/`&&`/`\|` segment, and scripts it wrote and ran are scanned line by line. |
| 11 | False positives | Accepted: `[script]` launch detection is limited to write tools, and scripts it ran are scanned from disk; redirect targets must be path-like with no `{}()$`; `kill -0` is excluded; scope flags are aggregated per category; the outcome check comes first; a brief rule on multi-turn numbers and review counts was added. |
| 12 | Control characters in paths | Accepted: such paths are skipped as not checkable. |
| 13 | Truncation | Accepted: flags are cut to 150 bytes before falling back to `flag_count`; `audit(reverify)` now uses the same `fuse_mode` and `ssh_hosts` as the runner. |

Tests: 34 passed (`tests/test_verify.py` covers 1–4, 7, 10 and 11, script scanning, and step-output evidence).
