# ztc-workfusion

**让 Claude Code 或 OpenAI Codex（GPT-6.3-Astra）当协调人与独立验收者，把深度工程活派给 Gemini 去做的本地 MCP 服务（v1.7.0）。**

ztc-workfusion 是一个本地 stdio MCP 服务器。协调人（Claude Code 或 OpenAI Codex Desktop / CLI 上的 GPT-6.3-Astra）通过它，把写代码、深度排查、冒烟测试、向 GPU 队列提交作业、
收集日志和指标、诊断失败这类工程任务，交给 Google 官方的 Antigravity CLI（`agy.exe`，Gemini 4 Neon）在后台执行。
每个任务结束后，服务会拿 Gemini 实际执行过的命令和服务器上的现状去核对它交回的回执，协调人据此决定是否采用结果。

- **双宿主统一架构（v1.7.0）**：同时原生支持 **Claude Code** 与 **OpenAI Codex（GPT-6.3-Astra）** 作为协调人。Codex 宿主默认派发 `gemini-4-neon-xhigh`（深度工程“慢工出细活”）、强制防递归禁用 `codex` worker 引擎、输出 PowerShell 兼容的 `wait_command` 与紧凑结构化 MCP Schema（单工具 `< 4 KB`，兼容 Codex `code_mode_only`），并提供 `wf_read_artifact` 分页直读完整结果与 `artifacts/`，避免任何截断盲区。
- **省宿主额度**：工程活由 Gemini 执行，不消耗 Claude 或 ChatGPT/Codex 主对话的周额度。
- **等待不花轮次**：任务提交后，Claude 协调人用后台 Bash `wait_command` 等待，Codex 协调人可用 PowerShell `wait_command` 或有界 `wf_poll_task(wait_seconds=45)` 等待；任务结束时再验收。
- **两种执行者（Claude 宿主，v1.6.0 / v1.6.3）**：在 Claude Code 宿主下，除 Gemini（agy）外，也可以用 GPT 模型 id（v1.6.3 起默认且默认仅允许 `gpt-6.3-astra-xhigh`）让 OpenAI Codex CLI（ChatGPT 账号）执行，同时只跑一个；Gemini 没有额度时，可把同一个任务（包括额度等待中的任务）交接给 GPT 继续做，见[第二引擎](#第二引擎codexgptv160)。
- **不盲信执行者**：每个回执都附带确定性的自动核对结果（`verification`），并可用 `wf_read_artifact` 与 `wf_audit_task` 逐行抽查。Gemini 写的代码可由它自己送独立审核（ztc-fuse，Claude Opus 5.5），或由跨族协调人（如 GPT-6.3-Astra）直接独立审核。

> 合规边界：本项目只以子进程方式调用**未修改的**官方 `agy.exe` 无头模式。不抽取 OAuth 凭证，不做模型 API 反向代理，
> 只对协调人暴露面向工程任务的异步工具。

---

## 目录
- [为什么要做这个](#为什么要做这个)
- [分工与工作流程](#分工与工作流程)
- [功能一览](#功能一览)
- [第二引擎：Codex（GPT，v1.6.0）](#第二引擎codexgptv160)
- [架构](#架构)
- [环境要求](#环境要求)
- [安装](#安装)
  - [在 Codex（GPT-6.3-Astra）里注册与使用（v1.7.0）](#2b-在-codexgpt-63-astra里注册与使用v170)
- [使用方法](#使用方法)
- [MCP 工具](#mcp-工具)
- [命令行](#命令行)
- [结果和回执](#结果和回执)
- [监督：自动核对](#监督自动核对verification)
- [研究护栏（可选）](#研究护栏可选)
- [独立审核：ztc-fuse](#独立审核ztc-fuse)
- [配置（环境变量）](#配置环境变量)
- [安全](#安全)
- [实测过的 agy 行为](#实测过的-agy-行为)
- [实测评测](#实测评测)
- [已知局限](#已知局限)
- [目录结构](#目录结构)
- [开发与测试](#开发与测试)
- [许可证](#许可证)

---

## 为什么要做这个

在一个长期的科研项目里，我们统计了 Claude Code 主代理加多个工程子代理的额度消耗，有两个发现：

1. **工程子代理才是大头。** 子代理读缓存的 token 是主代理的 5–7 倍。
2. **大部分消耗花在"等"上。** 长时间运行的子代理反复 `ssh` 到服务器、`sleep`、查看队列来盯作业。每盯一次，都要把几十万 token 的上下文重读一遍。

所以光把子代理换成便宜的模型还不够，**等待本身也不能消耗协调人的轮次**。ztc-workfusion 这样解决这两个问题：

- 工程活交给 Gemini 4 Neon（通过官方 Antigravity CLI）。它的额度和 Claude 的额度是分开的。
- 任务由独立的后台进程执行。协调人提交任务后立即返回，用后台命令等待结束通知，等待期间不消耗任何轮次。
- 长时间的 GPU 训练放进服务器的作业队列。Gemini 提交并确认启动后就结束任务，不在前台等。

## 分工与工作流程

```
            研究设计 / 任务书 / 抽查 / 决定
   ┌───────────────────────────────────────────┐
   │  Claude Code 协调人（导师与主管）           │
   └──────┬────────────────────────▲───────────┘
          │ wf_submit_task          │ 回执 + verification（自动核对）
          v                         │
   ┌───────────────────────────────────────────┐        ┌─────────────────────────┐
   │  ztc-workfusion  →  agy.exe（Gemini 4 Neon）│ ─────> │ ztc-fuse（Claude Opus 5.5）│
   │  工程主力：写代码、跑冒烟、提交 gq 作业、诊断 │  送审   │ 独立代码审核（可选）        │
   └──────┬────────────────────────────────────┘        └─────────────────────────┘
          │ ssh（只连白名单里的主机）
          v
     GPU 服务器 / gq 作业队列 / 开发板
```

- **Gemini 是工程主力**：写或改脚本、冒烟测试、向队列提交作业并确认启动、收集日志和指标、诊断失败、同步代码并核对 md5、盘点文件、巡检。
- **Claude 是导师和主管**：定研究设计和验收标准，写任务书，派活，检查结果，解读读数，做研究决定。
  研究决定（实验臂、判据、阈值、是否读取测试集）不交给 Gemini。
- **三层检查，不盲信回执**：
  1. 每个回执都自动带 `verification`。它不看回执怎么说，只看这次作业真正运行过的命令和服务器上的现状。
  2. 协调人抽查关键数字。`wf_audit_task` 会列出每个数字在原始输出里出现的那一行。
  3. 独立审核：Gemini 写的代码在上 GPU 之前，由它自己送 ztc-fuse 审核；读数和设计由协调人送审。

完整的协调人规范见 [`templates/CLAUDE.md.template`](templates/CLAUDE.md.template)。

## 功能一览

| 功能 | 说明 |
|---|---|
| 异步任务 | `wf_submit_task` 立即返回 `job_id` 和 `wait_command`。任务在独立的 runner 进程里运行，MCP 服务器重启不影响任务 |
| 零轮次等待 | 协调人用后台 Bash（Claude）或 PowerShell / `wf_poll_task(wait_seconds=45)`（Codex）等待，任务结束时被自动唤醒。默认返回摘要压缩到 4 KB（Claude）/ 16 KB（Codex，`ZTC_WF_MAX_RETURN_BYTES` 上限 65536），完整结果写在 `full_result.json` 并可通过 `wf_read_artifact` 分页读取 |
| 双宿主与完整产物查看（v1.7.0） | 同一套服务同时支持 Claude Code 与 OpenAI Codex（GPT-6.3-Astra，通过 `ZTC_WF_HOST_CLIENT=claude\|codex\|auto` 自动或显式识别）。Codex 宿主强制仅暴露 Gemini 引擎防自递归、默认使用 `gemini-4-neon-xhigh` 与 PowerShell `wait_command`、提供 Codex `code_mode_only` 友好 Schema（全属性说明、无 `anyOf`、`< 4 KB`）与结构化返回；新增 `wf_read_artifact` / `ztc-wf read` 只读分页查看 `full_result`、`prompt`、`stderr`、`stream_tail` 与 `artifacts/*`（路径与重解析点安全隔离、自动脱敏） |
| 会话续接 | 同一个 `session_key` 的任务会接着 Gemini 上一轮的对话，保留上下文；同一个 key 的任务按提交顺序一个一个执行 |
| 并发与停滞告警协议 | **普通并发默认 4（硬上限 4）+ 额外高优预留槽默认 1（硬上限 1，总计 ≤ 5）**：`ZTC_WF_MAX_CONCURRENT` 控制普通槽数（`1..4`），`ZTC_WF_RESERVED_SLOTS` 在其**之上外加** `priority="high"` 专属槽数（**默认 1**，`0` 关闭，截断到 `0..1`）；`priority="normal"` 使用 `0..cap-1`，`priority="high"` 优先占用额外预留槽 `cap..cap+reserved-1`，其次使用 `0..cap-1`，超出排队；需要更多并行时协调人改用自己的子代理。不设墙钟超时，改为默认 30 分钟无进展时**先发告警不强杀**（支持提交时 `stall_minutes` 3–720 分钟覆盖，或运行中用 `set_stall` 实时调整；附零 token 诊断，`wait` 以退出码 4 唤醒协调人决定 `wait` / `set_stall` / `nudge` / `cancel`），并配可选无人值守兜底。工具调用上限 2000 次、连续失败上限 12 次 |
| 远程等待驻留（`PARKED`）与自动额度恢复（v1.3.0） | 代理启动长时远程作业（> ~15 分钟）后可以 `outcome: "parked"` + `park` 对象结束本轮（默认 `park_policy="auto"`；`"off"` 关闭并拒绝）。runner 转入非终态 `PARKED`、**释放并发槽**（保留会话锁与 `write_scope` 租约，持续写心跳，不发停滞告警），按每主机一条只读 SSH 命令轮询 `gq_ids`（`done`/`failed`/`cancelled`）或 `path_exists`；条件满足、到达 `max_hours`（0.25–168，默认 48）或协调人 `unpark` 时按原 `priority` 重新抢槽并续接**同一对话**（可选 `park_resume_model` 为续接轮次切换允许的模型，逐次记录 `park_resume_models`，若 `agy` 不支持切换则自动检测并回退原模型；最多 10 次/任务，第 11 次按 `partial` + 阻塞标记结束）。**v1.3.0 自动额度恢复**：若某轮因 `QUOTA_EXCEEDED`（429）结束且 `park_policy != "off"`，runner 自动转入 `PARKED`（`reason="quota"`，纯本地任务同样生效），释放并发槽并保留会话锁，每 5 分钟（`ZTC_WF_QUOTA_POLL_SEC`，默认 300 秒，多任务共享 `<state_dir>/quota_probe.json` 缓存，绝不记录邮箱）只读轮询 `agy usage`；当 Gemini 5 小时与周剩余额度均 `> 0` 或到达 429 报错解析出的重置时间（两者先到为准）时，经全局防踩踏门控（每分钟至多唤醒 1 个任务，`ZTC_WF_QUOTA_RESUME_GAP_SEC` 默认 60 秒）自动续接同一对话；最长等待 `ZTC_WF_QUOTA_MAX_HOURS`（默认 24 小时），超时或连续 3 次探针矛盾时以终态 `QUOTA_EXCEEDED` 结束。`runner` 异常退出/重启后由 MCP 启动或 `ztc-wf recover` 恢复轮询且不重跑已完成轮次 |
| 原地续跑（`continue`，v1.3.0） | 任务因 `FAILED` / `STALLED` / `CANCELLED` / `QUOTA_EXCEEDED` / `CIRCUIT_BROKEN` / `TIMEOUT` / `AUTH_REQUIRED` 失败，或以非干净 `SUCCESS`（`outcome` 为 `partial`/`blocked`/`failed`、非空 `needs_decision` 或存在未判误报的阻塞核对标记）结束时，**优先**用 `wf_supervise_task(job_id, action="continue", message=...)` 或 `ztc-wf supervise <job_id> continue --message ...` 原地续跑：复用**同一个 `job_id` 与同一段 `agy` 对话**，将上一轮产出归档到 `<job_dir>/attempts/<n>/`，只发送简短的 `<job_dir>/continue_<attempt>.md`（不重发完整任务书与 12 条规则前导，大幅节省输入 token），检查 `write_scope` 与 `session_key` 独占性、限制续跑上限（`ZTC_WF_MAX_CONTINUES` 默认 5），续跑达成干净 `SUCCESS` 时自动写入 `resolution.json`（`resolved_by="continue"`）销项 |
| 笔记收件箱（Notes Inbox） | 回执支持可选 `notes_suggestions`（`[{topic, text, evidence}]`，每轮最多 10 条、单条 ≤ 400 字），记录可复用的项目持久事实。runner 每轮结束后加锁原子去重追加到 `<workspace>/.workfusion/notes_inbox.md`（同步跳过已接受/已拒绝的哈希墓碑 `notes_inbox_seen.json` 与 `<workspace>/GEMINI.md` 的 `## Learned facts` 已有项；**绝不自动修改 `GEMINI.md`**）。协调人用 `wf_notes` / `ztc-wf notes` 列出、接受（原子插入目标文件 `## Learned facts` 下，默认 `<workspace>/GEMINI.md`，写目标成功后再从收件箱移除）或拒绝；有待审笔记时 `wf_digest` 标题显示 `N new notes in inbox` |
| 任务书模板（Brief Templates） | `wf_submit_task(brief_template=...)` 内置 5 个精简模板（`templates/briefs/` 下 `engineering`、`experiment`、`readout`、`code_change`、`survey`，各 ≤ 2.5 KB），支持 `<workspace>/.workfusion/briefs/<name>.md` 同名覆盖或自定义。协调人的 `task_spec` 按字面原样插入唯一 `{{TASK}}` 槽位（缺失或重复直接报错，绝不丢文本）；省略时行为不变 |
| 零 token 工作流摘要 | 每条有 `session_key` 的工作流在运行开始、驻留/唤醒、每轮结束（含外部取消与手动销项）时，按工作流独立文件锁原子重写 `<state_dir>/workstreams/<slug>.md` 与 `.json`（含首末轮时间、工作区、轮次清单、≤160 字单行摘要、带 `✓`/`✗`/`?`/`–`/`~scale` 核对标记的数字、阻塞标记数、当前状态、`open_issues`/`needs_decision`、`write_scope`）。`wf_workstreams` / `ztc-wf workstreams` 查看总览或单条详情，`--rebuild` 可从历史索引全量重建 |
| 失败可销项与版本守卫 | 失败任务可用 `ztc-wf resolve` 销项，或由同一 `session_key` 后续成功轮次自动替代；记录 `agy_version` 并在版本偏离上次核对通过版本时告警 |
| 写范围租约 | `wf_submit_task` 可声明 `write_scope`（本地路径或 `<host>:/abs/path`，支持目录前缀和 `*`/`?`/`**` 通配符）；提交时跨工作区检查活动任务重叠并默认拒绝（`allow_scope_overlap=true` 可覆盖）；结束时核对越界改动与写命令 |
| 零 token GPU / 队列状态 | 后台轮询默认 SSH 主机的 `nvidia-smi` 与 `gq` 计数（`ZTC_WF_GPU_POLL_SEC`，默认 60 秒，跨进程文件锁 + 新鲜度检查确保每周期至多探测一次），原子写入 `<state_dir>/gpu_status.json`（含 `idle_since` 续传）；提供 `ztc-wf gpu` |
| Google Colab 补充 GPU（可选，v1.1.0 / v1.2.0 / v1.4.0） | 封装官方 `google-colab-cli`（`ZTC_WF_COLAB_CLI`，默认从 PATH 解析 `colab`，Windows 排除 CWD 并拒绝 `.bat`/`.cmd` 等脚本垫片），通过隔离 `python -I` shim 禁用 `history/<name>.jsonl` 与 `colab.log` 落盘。仅当 `wf_submit_task(..., colab=True)`（默认 `False`）时向任务书注入规范；运行时统一命名 `wf-<任务短 id>-<n>`，登记到 `<job_dir>/colab_runtimes.json` 与全局 `<state_dir>/colab/runtimes.json`（加锁，另在 `sessions.json` 同目录维护跨 `state_dir` 的 `wf_claims.json` 防止多实例误杀；每条记录含 `accelerator` 与 `shape`）。支持单任务 `colab_budget_cu`（默认 20 CU）、全局 UTC 日预算 `ZTC_WF_COLAB_DAILY_CU`（默认 100，区分月度配额到期清零与真实消耗）、并发上限 `ZTC_WF_COLAB_MAX_RUNTIMES`（默认 2）、白名单加速器 `ZTC_WF_COLAB_ALLOWED`（默认 `T4,L4,G4,A100,H100`）；终态/取消/崩溃自动回收、空闲超时回收（`ZTC_WF_COLAB_IDLE_MIN`，默认 20 分钟，`PARKED` 任务豁免空闲回收但仍受预算上限保护；任务离开 park / 配额等待或 runner 重启后另有宽限期 `ZTC_WF_COLAB_RESUME_GRACE_MIN`，且同一轮对账中观察到任务状态变化时绝不按空闲回收）、孤儿对账（仅回收 `wf-` 前缀且未被其他 `state_dir` 声明的会话，**绝不触碰**用户手工打开的非 `wf-` 或未追踪 `[?]` 运行时）；支持 `PARKED` 的 `colab` 只读轮询条件（含 3 态失败早醒与日志尾动态围栏）、**v1.4.0 专用数据 Drive（rclone `wfdrive`）**（`fetch --drive [--map] [--overwrite]` 流式 MD5 校验解压、`save`、`drive-pull` 零 PC 磁盘回传、默认禁止写 `ztc-datasets/`、`ZTC_WF_DRIVE_DENY_GLOBS` / `ZTC_WF_PUSH_MAX_GB` 保护、MSYS 路径自动还原与默认符号链接解引用）、**runner 侧文件型中继**（`<job_dir>/colab_relay/`，覆盖 `exec`/`fetch`/`save`/`drive-pull`/`cache`，绝不绕过 `agy.exe` 代理）、**v1.2.0 Google Drive 数据缓存**（`cache put|list|rm|verify|gc`、`fetch`、`push --via auto|drive|direct`）与零 token `<state_dir>/colab_status.json` 轮询 |
| 核对标记分级与统计 | 每条核对标记带 `code` 与 `severity`（`blocking` / `info`，`flags` 阻塞项在前）；自动识别 `mv` / `git mv` / `rename` / `rsync --remove-source-files` / `tar --remove-files` / Python 移动或回执说明的归档/删除路径并降级为 `info`；`ztc-wf flag-fp` / `flag-stats` 追踪误报率 |
| 紧凑摘要（Digest） | `wf_digest` / `ztc-wf digest` 列出本对话（或全部）尚未读过的已结束任务与当前活动任务，按对话在 `<state_dir>/digest_seen.json` 去重并按 `max_bytes` 公平截断 |
| 结构化回执 | 用 JSON Schema 强制回执格式：改了哪些文件（带 md5）、启动了哪些作业、做了哪些检查、数字和出处、需要协调人决定的事项 |
| 自动核对 | 对照这次作业的真实工具输出和服务器现状，核对回执里的数字、出处、md5、作业状态、审核次数，并检查是否越权 |
| 主管抽查 | `wf_audit_task`：列出每个数字的证据行和每条命令的全文 |
| 独立审核 | Gemini 自己调用 ztc-fuse（Claude Opus 5.5）审代码，分 `auto` / `required` / `off` 三档 |
| 安全限制 | 模型白名单、SSH 主机白名单、清理子进程环境变量、Windows Job 对象管理进程、只按进程身份精确终止 |

## 第二引擎：Codex（GPT，v1.6.0）

v1.6.0 起，一个任务可以由两种执行者之一完成：

| 引擎 | 模型 id | 执行程序 | 并发 | 额度组 |
|---|---|---|---|---|
| `agy` | `gemini-4-neon-high` / `gemini-4-neon-xhigh` | 未修改的 Antigravity CLI | 4 普通 + 1 高优（不变） | `gemini`（`agy usage` 轮询） |
| `codex` | `gpt-6.3-astra-xhigh`（v1.6.3 起 GPT 默认且默认仅允许此 id；可在下限内经 `ZTC_WF_CODEX_MODELS` 显式放开其他 id） | 未修改的 OpenAI Codex CLI（≥ 0.177，ChatGPT 账号登录） | **全机同时只跑 1 个**（池上限 1 + 账号锁） | `codex`（按报错里的重置时间唤醒） |

- **模型 id 决定引擎**。codex 模型 id 的后缀是推理强度：`gpt-6.3-astra-xhigh` 运行 `codex exec -m gpt-6.3-astra -c model_reasoning_effort="xhigh"`。
- **默认白名单与模型下限（v1.6.3）**：默认且默认仅允许 `gpt-6.3-astra-xhigh`。硬下限仍只接受 `gpt-6.3-astra` 和 `gpt-6.2-sol`、推理强度只接受 `high` / `xhigh`；如需使用下限内的其他 id（如 `gpt-6.2-sol-xhigh`），需通过 `ZTC_WF_CODEX_MODELS` 显式列出，低于下限的 id 一律拒绝。已存在的旧 codex 任务在恢复、续跑或驻留唤醒时，若其模型不在当前白名单内，会自动改用 `gpt-6.3-astra-xhigh` 运行（写 runner 日志并在 `status.json` 记录实际模型，不失败）。
- **何时用 GPT**：Gemini 没有额度时，或协调人想让 GPT 做某个任务时。回执、核对、停滞告警、驻留、`continue` / `nudge` / `unpark`、
  `session_key` 续接对两种引擎相同。所有返回（poll / wait / list / digest）都带 `engine`；codex 任务另带 `token_usage`
  （`input` / `cached_input` / `cache_write_input` / `output` / `reasoning_output` / `turns`，由 runner 按轮累计；codex 报的是每轮用量）。
- **GPT 不并发**：ChatGPT 额度小，codex 池上限固定为 1；另外每个 codex 任务还要拿到全机共用的**账号锁**
  （见下文）。拿不到时任务保持 `QUEUED`（`waiting_for` 写明谁占着锁），不算失败，也不发停滞告警。

### 引擎交接（`continue` + 另一引擎的 `model`）

```
wf_supervise_task(job_id, action="continue", message="Gemini 没有额度了，请接着做完。", model="gpt-6.3-astra-xhigh")
```

- 适用于可以 `continue` 的终态任务，**也适用于处在额度等待中的 `PARKED` 任务**（`parked.kind == "quota"`）。
  Gemini 额度用完时，直接用 GPT 模型 id 续跑这个驻留任务即可；额度等待随之结束。同引擎的模型对额度驻留任务无效（用 `unpark`）。
  所有会拒绝的检查都在停掉驻留 runner 之前做；之后若仍被拒绝，额度等待会被重新拉起。
- **同一个 `job_id` 和任务目录**：会话锁、`write_scope` 租约、Colab 运行时都保留。交接**不停止、不回收** Colab 运行时，
  并把它们的空闲计时清零。
- 新引擎第一轮读 `<job_dir>/handover_<n>.md`：原任务书、协调人的话、此前各轮的事实摘要（最后的助手消息、最近的命令和退出码、
  回执结果、驻留条件与 gq 作业、写过的文件、Colab 运行时）。
- 会话映射按引擎分别保存对话 id。之后再换回原引擎时，**续接原来那段对话**（附一份简短交接说明），不重新开始。
- `attempts[]` 每项记录 `engine`；`status.json` 记录 `conversations`（每个引擎一个）和 `engine_switches`。
- 从额度等待交接时，如果新引擎的第一轮在做任何事之前就失败（不是额度原因），runner 自动回到原引擎的额度等待
  （沿用原来的截止时间和退避级别），并在 `engine_switch_failed` 里记录原因。

### codex 的运行方式

- 命令：`codex exec --json --skip-git-repo-check --ignore-user-config --ignore-rules --disable hooks --disable plugins
  --disable apps --disable remote_plugin --dangerously-bypass-approvals-and-sandbox -m <模型> -c model_reasoning_effort=...
  -c projects={<工作目录> = trusted} -C <工作目录> -`，提示词从 stdin 传入；续接用 `codex exec resume ... <thread_id> -`
  （只接受 UUID，从不使用 `--last`）。
- **权限与 agy worker 相同**：不开沙箱、不请求批准（worker 要跑 ssh/scp、写文件、跑 python）。`read_only` 和 `write_scope`
  仍由任务书和核对保证，不由沙箱保证。
- **不改用户的 `~/.codex`**：
  - `--ignore-user-config` 不读 `~/.codex/config.toml`，`--disable hooks` 不运行 `hooks.json` 里第三方工具的钩子，`--ignore-rules` 不读执行策略规则；
  - `--disable plugins`（及 `apps` / `remote_plugin`）不加载 ChatGPT 账号上的连接器和插件（否则 codex 会启动它们的远程 MCP 服务器）；
  - `-c projects={...}` 只在内存里把工作目录标为受信任。旧版 codex（0.153）会把 `[projects.'<目录>']` 写进用户的 `config.toml`，有了这一项就不再写；
  - 登录凭证仍取自默认的 `CODEX_HOME`（与用户主登录共用同一份 `auth.json`，令牌刷新只发生在这一份文件上）。codex 自己会在那里写会话记录（`resume` 需要）。
- 环境：与 agy 相同地清除 `CLAUDE*` / `ANTHROPIC_*` 等变量，另外清除 `OPENAI_API_KEY` / `CODEX_API_KEY` / `OPENAI_BASE_URL`
  （只用 ChatGPT 登录，不用 API 计费）；保留代理变量；`ZTC_WF_JOB_ID` / `ZTC_WF_JOB_DIR` 等与 agy 相同，Colab 中继照常可用。
  进程树同样放在 Windows Job 对象里。
- 事件：codex 原始 JSONL 写入 `<job_dir>/codex_events.ndjson`，并翻译成与 agy 相同格式的 `stream.ndjson`
  （命令和输出、写过的文件、MCP 调用、每轮 token），所以核对能在工具输出里找到回执数字。停滞诊断读 codex 的 stderr。
- 回执：取标有 `phase: final_answer` 的最终消息里的 JSON 回执；没有就续接同一对话追问一次。登录失效（401）时等 30–90 秒重试一次，
  仍失败则以 `AUTH_REQUIRED` 结束（需要用户自己 `codex login`）。模型不可用（`model_not_found`）直接以 `FAILED` 结束，不重试、不进额度等待。
- **额度**：报错含 usage limit / 429 时进入 `PARKED` 额度等待（组 `codex`，与 `gemini` 分开）。报错里有重置时间就按它唤醒
  （多个任务共享 `<state_dir>/codex_quota.json`），没有就按 30 分钟起、每次翻倍、最长 4 小时的退避重试；全局每分钟至多唤醒 1 个任务。
  codex 没有只读额度查询，所以不探测。日志不记录账号邮箱。
- **ztc-fuse**：codex worker 通过 `-c mcp_servers.ztc-fuse...` 覆盖项拿到与 agy 相同的 ztc-fuse MCP 服务器（取自 agy 的
  MCP 注册文件，代理变量只按名字传递），`fuse_review` 规则不变。
- `nudge`：codex 和 agy 一样不能把消息插进正在运行的一轮；`nudge` 停掉本地进程树，再用 `codex exec resume` 把消息作为下一轮发出。
- 健康检查 `wf_health_check` 的 `codex` 段：是否可用、版本（低于 0.177 时告警）、是否登录、套餐（从不返回邮箱或原始登录文本）、白名单。

### ChatGPT 账号锁（与其他工具共用）

同一台机器上，任何使用这个 ChatGPT 账号运行 codex 的进程都应先拿这把锁，codex 因此不会同时跑两个：

- 锁文件：`%LOCALAPPDATA%\ztc-codex\account.lock`（可用 `ZTC_WF_CODEX_ACCOUNT_LOCK` 改路径）。
- 协议：以二进制追加方式打开文件，`seek(0)` 后对第 0 个字节加排他锁（Windows `msvcrt.locking(fd, LK_NBLCK, 1)`，
  拿不到就轮询重试；POSIX 用 `fcntl.flock(LOCK_EX)`），一直持有到 codex 进程退出，再解锁并关闭。锁随进程消失（崩溃也会释放），
  不是 pid 文件。可选：持锁者把一行 JSON（`tool` / `job_id` / `pid`）写进 `<锁文件>.owner`，等待者会显示它。
- ztc-workfusion 的 codex 任务在占用 codex 槽位期间一直持有这把锁（覆盖它的每个 codex 进程）。
- 其他工具可以直接调用 `ztc-wf codex-exec [--wait-sec N] -- exec ...`（或 `python -m ztc_workfusion.codex_exec`）：它拿锁
  （等待时向 stderr 打印一行；超过 `--wait-sec`，默认 3600 秒，以退出码 75 放弃）、执行模型下限（不给 `-m` 时用
  `gpt-6.3-astra` + `xhigh`；不合规时以退出码 64 拒绝）、补上上面的隔离参数，再透传 stdin/stdout/stderr 运行 `ZTC_WF_CODEX`
  指向的 codex 并返回它的退出码。

## 架构

```
Claude Code ──MCP stdio──> ztc-workfusion server（无状态，只读写磁盘）
                               │ 每个任务启动一个独立 runner 进程（脱离 MCP 进程的 Job 对象）
                               v
               python -m ztc_workfusion.runner <job_dir>
                 ├─ 会话队列（同一 session_key 按提交顺序执行）+ 并发槽（默认 4 普通 + 1 额外高优预留槽，硬上限 4+1=5）
                 ├─ agy.exe -p … --output-format stream-json --json-schema … --settings …
                 │     └─ pwsh.exe ─> ssh.exe <服务器>   （全部放进一个 Windows Job 对象：runner 退出，它们一起退出）
                 ├─ 解析事件流 + 增量 tail agy_cli.log：停滞告警与零 token 诊断（不自动强杀）、轮询 supervisor.json（wait/set_stall/nudge/cancel）、无人值守兜底、熔断、状态更新
                 └─ 结束时：核对回执（verify.py）→ 更新 agy_known_good.json / 自动销项同会话旧失败 → 写 full_result.json → 写 status.json

协调人后台：python -m ztc_workfusion.cli wait <job_id>   → 结束时打印 ≤4 KB 结果（退出 0）；停滞告警时打印诊断与决策命令（退出 4）
```

每个任务的目录是 `<workspace>/.workfusion/jobs/<job_id>/`，里面有：

| 文件 | 内容 |
|---|---|
| `prompt.md` | 发给 Gemini 的任务书（调度层规则 + 协调人写的任务） |
| `spec.json` / `status.json` | 任务参数 / 实时状态 |
| `stream.ndjson` | agy 的完整事件流（核对和抽查的证据来源） |
| `full_result.json` | 完整结果：`verification`、`report`、启动命令、用量、`resumes`、`last_stall`、`supervisor_log`、`agy_version` 等 |
| `supervisor.json` | 协调人或无人值守兜底写入的监督决策队列（`wait` / `set_stall` / `nudge` / `unpark` / `cancel` / `continue`，每条带唯一递增 `id`，严格只执行一次） |
| `attempts/<n>/`、`continue_<n>.md`、`continue_state.json` | v1.3.0 原地续跑归档目录（保留历次尝试的 `status.json`、`full_result.json`、`verification.json`、`result_summary.json`、`resolution.json`、`flag_verdicts.json`）、每次续跑发给 Gemini 的短续跑文档与启动前状态快照 |
| `park_state.json` / `park_resume_<n>.md` / `quota_resume_<n>.md` | `PARKED` 崩溃恢复快照（含远程等待与自动额度等待，重启 `agy` 前先删除保证至多一次续接）；每次驻留/额度唤醒生成的续接说明文件 |
| `colab_runtimes.json` | 仅当任务使用 Google Colab 时生成：本任务名下 `wf-<短 id>-<n>` 运行时的只读镜像（权威注册表在 `<state_dir>/colab/runtimes.json`） |
| `resolution.json` | 失败任务被人工销项或被同会话后续成功轮次自动替代时写入 |
| `flag_verdicts.json` | 协调人通过 `ztc-wf flag-fp` 记录的核对标记误报判定（按标记 `code` 索引） |
| `artifacts/` | Gemini 放长材料、审核文件、临时脚本的地方 |
| `runner.log`、`stderr.log`、`agy_cli.log`、`runner_stderr.log` | 排错用的日志 |

### 实时状态（status.json）

任务运行时，runner 随事件流更新 `status.json`（最快每秒一次），另外大约每 10 秒写一次心跳。任务结束时写入最终状态。`<ZTC_WF_STATE_DIR>/jobs/<job_id>.json` 是中央索引，它的 `job_dir` 字段指向任务目录。读这些文件就能在任何界面里显示进度，不消耗模型额度。

| 字段 | 内容 |
|---|---|
| `status` | 见下文「结果和回执」 |
| `created_at` / `started_at` / `finished_at` / `heartbeat_at` | Unix 时间（秒）。`RUNNING` 或 `PARKED` 状态下心跳超过约 90 秒没有更新，说明 runner 可能已退出（面板会据此标为"可能中断"，`PARKED` 任务在 `ztc-wf recover` 或 MCP 启动恢复后会重新刷新心跳） |
| `last_progress_at` | 最近一次有效进展的 Unix 时间（秒）；心跳不会刷新该字段 |
| `stall_minutes` / `stall_minutes_changed_at` | 本任务当前生效的停滞告警阈值（分钟，默认 30 或按任务覆盖值）；经 `set_stall` 在排队/运行中修改后记录最近一次变更的 Unix 时间（秒） |
| `resumes` / `last_stall` | 本任务因 `nudge`（协调人或兜底）触发的续接次数；最近一次停滞告警的紧凑摘要 `{id, state, at, idle_seconds, activity}` |
| `parked` / `park_count` / `park_resumes` / `parked_seconds_total` | `PARKED` 期间存在 `parked = {since, until, wait_for, poll_seconds, last_check, states, park_count, ...}`（唤醒后清为 `null`）；`park_count`（1–10）与 `park_resumes`（与 `resumes` 独立计数）和累计驻留秒数保存在 `status.json` 与 `full_result.json` |
| `priority` / `brief_template` | 任务优先级（`"normal"` 默认 / `"high"`；旧版无此字段按 `"normal"` 处理）与可选任务书模板名；写入 `spec.json` / `status.json` / `full_result.json`，并在 `wf_poll_task` / `wf_list_jobs`（以及 `wf_digest` 的 `priority=...`）中展示 |
| `park_resume_model` / `park_resume_models` / `current_model` | 可选驻留续接模型及每次唤醒实际使用的模型记录 `[{park_resume, park_count, requested_model, actual_model, verified, switched, fallback?, fallback_reason?}]`；续接运行中 `current_model` 反映当前轮次模型（再次驻留或终态时清为 `null`） |
| `stall_alert` | 最近一次停滞告警详情 `{id, state, last_progress_at, raised_at, idle_seconds, activity, diagnostics}`（`state` 为 `open` / `acked` / `cleared` / `nudged` / `cancelled` / `stalled`；`diagnostics` 控制在 ~3 KB 内，进展恢复后保留供展示） |
| `supervisor_log` | 最近 10 条已执行的监督决策 `[{id, action, by, note, at}]` |
| `agy_version` | 本任务运行时使用的 `agy --version`（每个 runner 启动缓存一次） |
| `tool_version` | 执行本任务的 detached runner 自身包版本（`ztc_workfusion.__version__`，runner 启动时写入；提交它的 MCP 服务版本 `server_version` 记录在 `spec.json` 中）。两者均同步写入 `full_result.json`，并在 `wf_poll_task` / `wf_list_jobs`（JSON 字段）与 `wf_digest`（紧凑 `srv=<ver>/tool=<ver>`）中展示；历史无此字段的任务自动省略 |
| `claude_session` / `origin_session` / `host_client` | 提交本任务的宿主对话信息。Claude Code 宿主保留原有 `claude_session`（`{"session_id", "title", "pid", "detected_at"}`，完全兼容外部面板）；v1.7.0 额外记录 `host_client`（`"claude"` / `"codex"`）与 `origin_session`（`{"host", "session_id", "title", ...}`），使 Codex 对话也能被 `wf_digest(scope="this_session")` 与 `servers/<pid>.json` 独立追踪 |
| `write_scope` | 可选写范围租约列表（本地路径或 `<host>:/abs/path`，只读任务为 `[]`，未声明的写任务省略）。同步写入 `spec.json`、`<state_dir>/jobs/<job_id>.json`、`full_result.json`，并在 `wf_poll_task` / `wf_list_jobs` 返回 |
| `colab_cu_spent` | 仅 `colab=True` 任务在查询/终态时返回：本任务累计估算消耗的计算单元（CU，按实时费率 × 时长并在跨 UTC 午夜时分段累计；`colab=False` 任务完全省略以保持与 v1.0.2 向后兼容） |
| `active_tool` / `waiting_for` | 正在执行的工具调用 / 正在等待的东西（会话锁、并发槽、结果核对） |
| `tool_calls` / `tool_errors` | 工具调用次数 / 失败次数 |
| `tokens` | 累计 token 数，取 agy 每个回复步骤 `usage` 中输入、输出和缓存读取之和 |
| `recent_trace` | 最近几步的简短记录 |
| `brief` | 任务结束后才有：`outcome`、摘要、核对是否通过、核对标记数（`flags`、可选 `flags_blocking` / `flags_info`）和第一条、待决定事项数、服务器作业 |

状态目录 `<ZTC_WF_STATE_DIR>` 下还会维护以下可选全局文件（不消耗任何模型额度）：
- `gpu_status.json`：后台轮询器或 `ztc-wf gpu` 原子写入的默认主机 GPU 与 `gq` 队列状态 `{host, probed_at, ok, error, gpus:[{index, util, mem_used, mem_total, idle_since}], gq:{running, pending, ready, blocked, held}, idle_count}`。当且仅当 `util < 10%` 且 `mem_used < 1024 MiB` 时计为空闲，`idle_since` 在连续空闲期间沿用上一次记录的时间戳；多进程共用 `<state_dir>/locks/gpu_status.lock` 与新鲜度检查，每个轮询周期至多探测主机一次。
- `colab_status.json` 与 `colab/`（可选，v1.1.0+）：当已安装 `google-colab-cli`（或存在历史注册表）且 `ZTC_WF_COLAB_POLL_SEC > 0` 时，MCP 后台轮询器（与 `ztc-wf colab status --refresh`）每 ~2 分钟加锁原子写入 `<state_dir>/colab_status.json`：`{balance_cu, burn_rate_cu_h, active: [{name, accelerator, job_id, since, idle_min}], daily_spent_cu, probed_at, ok, error}`（日消耗 ≥ 80% 时附加 `warnings`，零 token；不触碰非 `wf-` 运行时）。`<state_dir>/colab/runtimes.json` 保存权威租约、花费与已关闭任务墓碑；`<state_dir>/colab/policy.json` 冻结提交时的策略上限，防止 worker 通过环境变量抬高配额。另在 `colab-cli` `sessions.json` 同目录维护 `wf_claims.json`，防止共享同一 Google 账号的多个 `ZTC_WF_STATE_DIR` 实例互相回收对方的活动 `wf-` 运行时。**注意**：请将 `wf-` 会话名前缀预留给 ztc-workfusion，手工在浏览器/CLI 打开的会话请勿以 `wf-` 开头；升级到 v1.1.0 时建议在无存活 runner 时切换并重连 `/mcp`。
- `digest_seen.json`：`wf_digest` / `ztc-wf digest` 记录的已读终态任务 ID，按 Claude `session_id` 或 `codex:<session_id>` 分桶（`scope="all"` 使用 `_all`）。
- `workstreams/<session_key slug>.md` 与 `.json`：按 `session_key` 独立加锁（`<state_dir>/locks/workstream_<slug>.lock`）原子维护的工作流摘要文件，无 `session_key` 的任务不生成。工作区侧另在 `<workspace>/.workfusion/notes_inbox.md` 维护去重的项目笔记收件箱（锁文件 `notes_inbox.lock`）。
- `servers/<pid>.json`：每个运行中的 MCP 服务在其 lifespan 启动时原子写入的心跳文件（供外部状态面板只读判断各对话实际加载的 `ztc-workfusion` 版本，以及升级后是否需要 `/mcp` 重连；所有读写与清理失败均被隔离，绝不影响服务运行）：
  - **字段**：`pid`（服务进程 PID）、`parent_pid`（父进程 PID，不可用时为 `null`）、`version`（进程启动时内存加载的 `ztc_workfusion.__version__`）、`started_at`（UTC ISO-8601，带 `Z`）、`heartbeat_at`（UTC ISO-8601，带 `Z`）、`claude_session_id`（沿父进程链检测的 Claude 对话 ID，可为 `null`）、`claude_session_title`（对话标题，可为 `null`）、`python_exe`（当前 Python 解释器路径）、`max_concurrent_jobs`、`reserved_slots`、`stall_minutes_default`（默认停滞告警分钟数）；非 Claude 宿主（如 `"codex"`）另在磁盘追加 `host_client`、`origin_session_id`、`origin_session_title`（Claude 宿主磁盘保持原 11 键兼容既有面板，`list_servers()` / `wf_health_check` 统一归一化输出全部宿主的 `host_client`、`origin_session_*` 与对应重连提示）。
  - **刷新与关闭**：后台每 **30 秒**原子刷新一次 `heartbeat_at`，并在检测结果变化时同步更新 `claude_session_id` / `claude_session_title`（同一 `session_id` 下标题临时读取为空时保留原标题；`/clear` 切换 `session_id` 或会话消失时立即更新）。正常退出时删除自身 `<pid>.json`（关闭锁防止在途刷新回写，且不误删同 PID 新实例文件）。
  - **陈旧判定与启动清理**：心跳距今超过 **120 秒**（`SERVER_STALE_SECONDS`，或缺失/无法解析/超前 > 60 秒）在 `wf_health_check` 与 `ztc-wf servers` 中标为 `stale: true`（`yes`）。每次新 MCP 服务启动时自动扫描 `servers/<pid>.json`，仅删除 **`heartbeat_at` 超过 10 分钟（600 秒）且对应 PID 已不再存活**（Windows 下 `OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION)` 安全检测）的文件；存活 PID 即使心跳过期也绝不删除，非数字文件名与损坏 JSON 自动跳过。

agy 的无界面模式不输出 Gemini 的中间思考文字，所以实时状态最细只能看到「正在调用哪个工具、执行什么命令」。

## 环境要求

- **Windows 10/11**（runner 用 Windows Job 对象管理进程树；Gemini 的终端是 PowerShell 7）。
- **Python ≥ 3.11** 和 [uv](https://docs.astral.sh/uv/)。
- **Antigravity CLI**（`agy.exe`，默认路径 `%LOCALAPPDATA%\agy\bin\agy.exe`），并且已经登录：在终端里交互运行一次 `agy`。
- **Claude Code** 或 **OpenAI Codex Desktop / CLI（GPT-6.3-Astra）**（作为协调人，二者可同时安装互不干扰）。
- 远程主机：在 `~/.ssh/config` 里配置好别名和密钥登录。agy 用 `ssh -o BatchMode=yes` 连接，不能输入密码。
- 可选：
  - ztc-fuse：作者另一个本地 MCP 服务器，能以指定的模型调用 Claude 等后端，这里用它做独立审核（Claude Opus 5.5）。
    任务书里的调用参数（`delegate` 工具的 backend、model、mode、effort）是按 ztc-fuse 的接口写的；
  - 服务器端的 gq 作业队列（核对 `server_jobs` 时会读它的记录）。

## 安装

### 1. 获取代码并测试
```powershell
git clone https://github.com/UCAS-ZTC/ztc-workfusion.git
cd ztc-workfusion
uv sync --dev
uv run pytest -q          # 用模拟的 agy，不花 Gemini 额度，也不连服务器
```

### 2. 在 Claude Code 里注册（推荐项目级）
在你的研究项目根目录（Claude Code 的工作目录）放一个 `.mcp.json`，以 [`.mcp.example.json`](.mcp.example.json) 为模板，**直接运行虚拟环境里的 Python**（Linux / macOS 路径为 `<repo>/.venv/bin/python`）：
```json
{
  "mcpServers": {
    "ztc-workfusion": {
      "command": "<repo>/.venv/Scripts/python.exe",
      "args": ["-m", "ztc_workfusion.server"],
      "env": {
        "PYTHONUTF8": "1",
        "ZTC_WF_DEFAULT_WORKSPACE": "D:/research/my-project",
        "ZTC_WF_ALLOWED_SSH_HOSTS": "<GPU_HOST>[,<BOARD_HOST>]",
        "ZTC_WF_DEFAULT_SSH_HOSTS": "<GPU_HOST>",
        "ZTC_WF_GQ_ROOT": "<GQ_ROOT>"
      }
    }
  }
}
```
> **为什么不推荐用 `uv run ... ztc-workfusion` 启动 MCP？** 同时打开多个 Claude Code 对话时，只要项目版本号有变化，`uv run` 就会尝试重新安装入口启动程序（`.exe`）。在 Windows 上，该 `.exe` 会被其他对话正在运行的 MCP 服务占用锁定，导致新开的对话启动失败并报 `"Connection closed"`。直接调用 `.venv/Scripts/python.exe -m ztc_workfusion.server`（POSIX 为 `.venv/bin/python`）即可避免锁文件冲突。每次修改依赖后，在没有 Claude Code 对话打开时（或先关闭所有对话）运行一次 `uv sync` 即可；日常开发和跑测试仍继续使用 `uv sync --dev` / `uv run pytest -q`。

把 `<repo>` 替换成本仓库的绝对路径（例如 `D:/tools/ztc-workfusion`）。如需连接远程服务器，请在 `env` 里配置 `ZTC_WF_ALLOWED_SSH_HOSTS`（允许的 SSH 别名白名单）、`ZTC_WF_DEFAULT_SSH_HOSTS`（任务未指定主机时的默认主机，不设时默认取白名单第一项）和 `ZTC_WF_GQ_ROOT`（服务器上的 gq 队列根目录；不用 gq 时留空或设为 `off`）。以上均留空时，服务默认仅允许本地任务并关闭 gq 队列核对。

这些与本机有关的值（主机别名、服务器路径）也可以写进仓库根目录的 `local.env`（已在 `.gitignore` 里，不会上传），每行一个 `KEY=VALUE`，以 `#` 开头的行是注释：

```
ZTC_WF_ALLOWED_SSH_HOSTS=<GPU_HOST>,<BOARD_HOST>
ZTC_WF_DEFAULT_SSH_HOSTS=<GPU_HOST>
ZTC_WF_GQ_ROOT=<GQ_ROOT>
```

服务每次启动都会重新读取 `local.env`，只读 `ZTC_WF_` 开头的变量；`.mcp.json` 的 `env` 里已设置的变量优先。
Claude Code 在 `/mcp` 重连时不会重新读取 `.mcp.json` 的 `env`，所以常改的值放在 `local.env` 里，改完重连即可生效。
`wf_health_check` 的 `local_env_file` 和 `local_env_keys` 字段显示实际读到的文件和变量。

新开 Claude Code 会话时会提示是否批准这个项目级 MCP。如果想免去这一步，可以在项目的 `.claude/settings.local.json` 里写
`{"enabledMcpjsonServers": ["ztc-workfusion"]}`。

选项目级是因为：有些多账号切换工具会覆盖全局的 `~/.claude.json`，项目级配置不受影响。

### 2b. 在 Codex（GPT-6.3-Astra）里注册与使用（v1.7.0）
使用一键脚本把 `ztc_workfusion` 注册到全局 `~/.codex/config.toml`（Codex Desktop 与 Codex CLI 共用），并自动把共享技能安装到 `~/.agents/skills/ztc-workfusion/SKILL.md`：
```powershell
powershell -ExecutionPolicy Bypass -File setup\register_workfusion_to_codex.ps1 -DryRun   # 先预览将写入的 TOML 与技能路径
powershell -ExecutionPolicy Bypass -File setup\register_workfusion_to_codex.ps1
```
脚本默认写入以下关键配置（带时间戳备份、无 BOM UTF-8 原子落盘、零密钥，且已在 Codex `0.153.4` / `0.177.3` / `0.180.0-alpha.5` 的 `--strict-config` 下实测通过）：
- **服务名 `ztc_workfusion`**（下划线而非连字符，与 Codex `code_mode_only` 命名 `tools.mcp__ztc_workfusion__<tool>` 1:1 对齐）；
- **直接调用 `.venv/Scripts/python.exe -m ztc_workfusion.server`**，配合 `PYTHONUTF8="1"` 与 `PYTHONIOENCODING="utf-8"`；
- **`env_vars` 显式透传代理变量**（`HTTP_PROXY` / `HTTPS_PROXY` / `NO_PROXY` / `ALL_PROXY` 及小写版本）：Codex 在 Windows 上默认会剥离 stdio MCP 子进程的代理环境变量，显式声明后 `agy.exe` 才能正常经本地代理连通；
- **超时与免打扰参数**：`startup_timeout_sec = 30`、`tool_timeout_sec = 300`、`supports_parallel_tool_calls = true`、`default_tools_approval_mode = "approve"`，以及 `[mcp_servers.ztc_workfusion.tools.wf_read_artifact]` 的 `output_token_limit = 16000`；
- **严格防递归**：`ZTC_WF_HOST_CLIENT = "codex"`、`ZTC_WF_ALLOWED_ENGINES = "agy"`、`ZTC_WF_DEFAULT_MODEL = "gemini-4-neon-xhigh"`、`ZTC_WF_MAX_RETURN_BYTES = "16384"`，且脚本会先核查 `ztc-fuse` 的隔离 Claude home 不含 `ztc-workfusion` / `ztc_workfusion`；
- 默认**不写死** `ZTC_WF_DEFAULT_WORKSPACE`（如需指定可传 `-DefaultWorkspace <路径>`），使 Codex 可在任意项目目录按需传入 `workspace_dir` 委派工程任务。

注册后验证：
```powershell
codex mcp get ztc_workfusion --json
```
然后重启 Codex Desktop（或新开一个 Codex 线程），调用 `wf_health_check` 确认 `host_client == "codex"`、`allowed_engines == ["agy"]`、`agy_available == true`。

### 3. 放置项目规则
- 把 [`templates/GEMINI.md.template`](templates/GEMINI.md.template) 复制成 `<workspace>/GEMINI.md`，并替换里面的 `<...>`。
  agy 会自动加载工作目录里的 `GEMINI.md` / `AGENTS.md`，所以服务器、代码同步、作业队列、数据规则这些项目规则写在这里，
  每个任务书只放调度层的规则和任务本身。
- Claude Code 协调人：把 [`templates/CLAUDE.md.template`](templates/CLAUDE.md.template) 的内容放进协调人的 `CLAUDE.md`。
- OpenAI Codex（GPT-6.3-Astra）协调人：把 [`templates/AGENTS.md.template`](templates/AGENTS.md.template) 复制或合并到 `~/.codex/AGENTS.md` 或 `<workspace>/AGENTS.md`（Codex 自动加载 `AGENTS.md`，默认不读 `CLAUDE.md`），并保留 `~/.agents/skills/ztc-workfusion/SKILL.md` 共享技能。

### 4. 可选：让 Gemini 能自己调用独立审核
```powershell
powershell -ExecutionPolicy Bypass -File setup\register_ztc_fuse_to_agy.ps1 -DryRun   # 先看会做什么
powershell -ExecutionPolicy Bypass -File setup\register_ztc_fuse_to_agy.ps1
```
脚本做三件事：
1. 确认 ztc-fuse 的隔离 home 里没有注册 ztc-workfusion，防止形成环形调用；
2. 运行 `agy mcp add` 把 ztc-fuse 注册进 agy（已注册时跳过）；
3. 在 `~/.gemini/config/mcp_config.json` 里把 ztc-fuse 的 `timeoutSeconds` 设为 960。
   agy 默认在 180 秒时切断 MCP 调用，而 Opus xhigh 审核要 5–6 分钟。

路径可以用 `-AgyBin`、`-NodeBin`、`-FuseLauncher`、`-FuseHome`、`-McpConfig` 指定。脚本可以重复运行。

### 5. 可选：把 CV/ML 技能同步给 agy
```powershell
powershell -ExecutionPolicy Bypass -File setup\sync_cv_skills_to_agy.ps1 -DryRun
powershell -ExecutionPolicy Bypass -File setup\sync_cv_skills_to_agy.ps1
```
脚本把 `~/.claude/skills` 里选定的技能（cv-training、pytorch-training-loop、yolo 系列等 18 个）复制到 `~/.gemini/config/skills`，agy 会按需加载。

### 6. 自检
在 Claude Code 里调用 `wf_health_check`（`deep=true` 时还会检查 agy 是否已登录、SSH 是否连得通）。重点看以下字段：
- `agy_available`
- `settings_problem: null`
- `fuse_mcp_registered`
- `fuse_timeout_ok`
- `workspace_has_GEMINI_md`
- `claude_session`（当前 MCP 服务进程识别到的 Claude Code 对话 `session_id`、`pid`、`cwd`、`entrypoint`、`name` 及 `title`，用来确认来源识别生效）

> **隐私提示**：代码或论文未公开时，请在 Antigravity 的设置里关闭"使用交互数据改进模型"一类的选项。

## 使用方法

一个任务的典型流程只需 3 个协调人轮次：

1. **派活**：调用 `wf_submit_task`，写一份自足的任务书。每条工作流用一个固定的 `session_key`。
2. **等待**：用 Bash `run_in_background=true` 运行返回的 `wait_command`，然后去做别的事或结束本轮。不要循环调用 `wf_poll_task`。
3. **验收**：被唤醒后按这个顺序读：
   1. `verification.flags`；
   2. `report.outcome` 和 `checks`；
   3. `numbers`；
   4. `server_jobs`；
   5. `needs_decision` / `open_issues`。

   关键数字用 `wf_audit_task` 抽查后再使用。

长时间的 GPU 作业放进服务器队列。可以在后台运行 `ssh <服务器> gq wait <ids>` 等它结束，也可以再派一个只读的巡检任务。

任务书模板：
```
目标：一句话说明要得到什么（以及为什么，便于它判断边界）。
背景：要先读的文件（本地或服务器路径）、相关设计或审核记录。
步骤：编号列出；能写成命令的直接写命令。
验收检查：可以由脚本判定的条件（损失有限且下降、输出文件存在、md5 一致、作业在队列里是 running）。
不许碰：已有输出、测试集、其他工作流的作业。
要报告：数字的名字和出处文件；作业 id 和日志路径；做到哪一步停下（例如"提交并确认启动后结束，不等训练完"）。
```

调用示例：
```json
wf_submit_task({
  "task_title": "新数据加载器 + 冒烟测试",
  "task_spec": "目标：……\n步骤：……\n验收检查：……\n要报告：……",
  "session_key": "loader-v2",
  "model": "gemini-4-neon-xhigh",
  "fuse_review": "required"
})
→ {"job_id": "wf_20261205_081422_d87455", "status": "QUEUED", "wait_command": "PYTHONPATH=… python -m ztc_workfusion.cli wait …", …}
```

> **模型与并发建议**：所有非琐碎工程任务优先使用 `gemini-4-neon-xhigh`（不设墙钟超时，可运行数小时，无进展达停滞阈值时仅发告警由协调人决定是否继续等或催促）；`gemini-4-neon-high` 仅用于小型机械修改。同时最多运行 **4 个**普通 Gemini 任务（硬上限 4）外加 **1 个**额外高优预留槽（`priority="high"`，硬上限 1，总计 ≤ 5），超出后排队等槽；需要更高并行度时，协调人应使用自己的子代理，不要继续往 Gemini 队列堆任务。

## MCP 工具

| 工具 | 作用 |
|---|---|
| `wf_submit_task` | 提交任务，立即返回 `job_id` 和 `wait_command`（无墙钟超时，受停滞告警协议与 4+1 并发槽上限保护）。参数如下：<br>• `task_title`、`task_spec`：任务标题和任务书；<br>• `workspace_dir`：工作目录，默认取 `ZTC_WF_DEFAULT_WORKSPACE`；<br>• `model`：`gemini-4-neon-xhigh`（非琐碎工程任务；**Codex 宿主默认**）或 `gemini-4-neon-high`（Claude 宿主默认，小型机械修改）；Claude 宿主另支持 Codex/GPT 默认唯一允许型号 `gpt-6.3-astra-xhigh`（其他满足能力下限的 GPT 型号须通过 `ZTC_WF_CODEX_MODELS` 显式放开；**Codex 宿主硬性禁止 `codex` 引擎防自递归**）；<br>• `session_key`：工作流名，用来续接对话；<br>• `read_only`：只读任务（`write_scope` 固定为 `[]`；Codex 引擎强制传递 `-s read-only` / `sandbox_mode="read-only"`，agy 引擎禁用 `--dangerously-skip-permissions`，可选 `ZTC_WF_AGY_SANDBOX_READ_ONLY=1` 追加 `--sandbox`）；<br>• `ssh_hosts`：省略（`None`）时使用 `ZTC_WF_DEFAULT_SSH_HOSTS`；传 `[]` 表示纯本地任务（禁止 SSH）；其余主机须在 `ZTC_WF_ALLOWED_SSH_HOSTS` 内；<br>• `fuse_review`：`auto`（默认）、`required` 或 `off`；<br>• `fuse_review_focus`：审核重点；<br>• `write_scope`：可选写范围租约列表（本地路径或 `<host>:/abs/path`，目录覆盖其下所有路径，支持 `*` / `?` / `**` 通配符；本地 Windows 路径按大小写不敏感与 `/` 归一化）。若与任意工作区中 `QUEUED` / `RUNNING` 任务的 `write_scope` 重叠则默认拒绝并列出冲突任务 ID、标题与重叠项；非只读任务未声明时会在 `warnings` 中提示；<br>• `allow_scope_overlap`：默认 `false`，设为 `true` 可显式覆盖写范围重叠拒绝；<br>• `stall_minutes`：可选单任务停滞告警阈值（分钟），省略时取 `ZTC_WF_STALL_MIN`（默认 **30**），自动截断到 **3–720**（发生截断时在 `warnings` 中提示），写入 `spec.json` / `status.json` 并在 `wf_poll_task` / `wf_list_jobs` / `wf_digest` 返回；MCP 活动调用宽限（`timeoutSeconds + 120` 秒）仍叠加在其上；<br>• `park_policy`：`"auto"`（默认，允许代理用 `outcome="parked"` 释放并发槽等待远程作业并自动续接）或 `"off"`（从任务书中移除驻留说明并拒绝驻留请求）；<br>• `replace_parked`：默认 `false`；当同一 `session_key` 上已有 `PARKED` 任务时默认拒绝提交并给出任务 ID，设为 `true` 会先取消该驻留任务再提交新轮次；<br>• `brief_template`：可选任务书模板名（内置 `engineering` / `experiment` / `readout` / `code_change` / `survey`，或 `<workspace>/.workfusion/briefs/<name>.md` 覆盖/自定义，同名以工作区为准）；将 `task_spec` 原样字面插入唯一 `{{TASK}}` 槽位，未知模板或缺少/重复 `{{TASK}}` 时直接报错；省略时行为不变；<br>• `priority`：`"normal"`（默认，使用普通槽位 `0..cap-1`）或 `"high"`（优先探测额外预留槽位 `cap..cap+reserved-1`，其次使用普通槽位 `0..cap-1`）；驻留唤醒重新抢槽沿用原优先级；<br>• `park_resume_model`：可选驻留唤醒续接轮次使用的模型（须在允许模型列表内，省略时沿用 `model`）；逐次记录到 `park_resume_models`，若 `agy` 不支持续接切模型则自动检测并回退 `model`；<br>• `colab`：默认 `false`；设为 `true` 时允许该任务通过 `ztc-wf colab ...` 使用 Google Colab 补充 GPU（并在任务书中附带 Colab 操作与 `nohup` 后台运行说明；`false` 时 `spec.json`、`status.json`、`prompt.md` 与 v1.0.2 完全一致）；<br>• `colab_budget_cu`：默认 `20`（CU），仅在 `colab=true` 时生效的单任务计算单元上限（超过上限或剩余不足以覆盖 5 分钟最低准入窗口时拒绝 `new`，运行/驻留中超限时由回收器自动停止运行时） |
| `wf_supervise_task` | 对活动任务或失败/未完结任务下发监督动作（写入 `supervisor.json`）：<br>• 活动任务：`wait`（续等 `minutes` 分钟）、`set_stall`（排队/运行/`PARKED` 随时调整停滞阈值到 3–720 分钟）、`nudge`（停本地进程树并续接对话，可附 `message`）、`unpark`（立即唤醒 `PARKED` 的远程或额度等待任务，可附 `message`/`note`）、`cancel`（取消任务）；<br>• 终态续跑（v1.3.0，**失败后优先使用**）：`continue` 原地续跑失败（`FAILED` / `STALLED` / `CANCELLED` / `QUOTA_EXCEEDED` / `CIRCUIT_BROKEN` / `TIMEOUT` / `AUTH_REQUIRED`）或非干净 `SUCCESS`（`outcome` 为 `partial`/`blocked`/`failed`、非空 `needs_decision` 或存在未判误报阻塞标记）的任务：复用同 `job_id` 与同对话、归档上轮到 `attempts/<n>/`、生成短 `continue_<attempt>.md`（支持内联 `message` ≤ 16,000 字或 MCP 工作区/任务目录内 UTF-8 `message_file` ≤ 128 KiB，二者互斥）、可选 `model` 白名单覆盖（不支持时自动回退）与 `allow_scope_overlap`；拒绝运行中（改用 `nudge`）、`PARKED`（改用 `unpark`）、干净 `SUCCESS`（改用同 `session_key` 提交新任务）、无 `conversation_id` 或超出 `ZTC_WF_MAX_CONTINUES` 上限的任务 |
| `wf_poll_task` | 查看状态或最终结果（Claude 宿主默认立即返回、最长 600 秒；Codex 宿主默认上限 55 秒以安全留在工具超时内，推荐 `wait_seconds=45`；含 `claude_session` / `origin_session` / `host_client`、`server_version` / `tool_version`（如有）、`write_scope`（如有）、`stall_minutes` / `stall_minutes_changed_at`（如有），运行中含 `stall_alert` / `supervisor_log`，终态若已销项则附带 `resolution`） |
| `wf_read_artifact` | 只读分页查看完整未截断的任务产出（v1.7.0，消除回执截断盲区）：支持 `target="full_result"`（默认）、`"status"`、`"prompt"`、`"runner_log"`、`"stderr"`、`"stream_tail"`、`"list_artifacts"` 或 `artifacts/<相对路径>`；支持 UTF-8 字节分页（`offset_bytes`、`max_bytes` 256–32000 默认 16000，返回 `total_bytes`/`eof`/`next_offset_bytes`），严格防路径穿越与 Windows 重解析点/符号链接逃逸，并自动脱敏邮箱与凭据 |
| `wf_cancel_task` | 取消任务：结束本地的 agy / PowerShell / ssh 进程树。**agent 已经在服务器上启动的作业不会停**，结果里的 `launch_commands` 会列出它们 |
| `wf_audit_task` | 主管抽查：从作业自己的事件流（而不是回执）列出核对结果（含分级与 `code`）、每个数字在原始输出里出现的那一行及源文件回读状态（`[source: verified \| MISMATCH \| scale_mismatch \| unreadable \| not_checked]`）、自动记录的 `changes md5`、实际的审核调用次数、写过的文件、每条命令的全文。`reverify=true` 时重新到服务器核对（含按 `source_file` 重读数字及按任务 `finished_at` 判定 md5 抄写误差） |
| `wf_list_jobs` | 列出最近的任务（MCP 重启后也能看到；`active_only=true` 包含 `QUEUED`/`RUNNING`/`PARKED`；附带 `claude_session`、`server_version` / `tool_version`、`write_scope`、`stall_minutes`、`parked` 紧凑摘要及 `resolution`） |
| `wf_digest` | 紧凑摘要：按最新优先列出尚未读过的已结束任务（短 ID、标题、状态、耗时、`priority`、`stall_minutes`（如有）、紧凑版本 `srv=<ver>/tool=<ver>`（如有）、前 ~200 字摘要、关键数字及紧凑核对标记（`✓` 源已验证 / `✗` 源不符 / `~scale` 百分数-小数偏差 / `?` 源不可读 / `–` 未结构化核对；旧记录保持 `[ok]`/`[UNVERIFIED]`）、阻塞/提示标记计数与阻塞正文、`full_result_file`），再附每个 `QUEUED`/`RUNNING` 任务一行，以及每个 `PARKED` 任务一行（`PARKED (N):` 区块，含 `parked since`、`priority`、版本（如有）、进度 `done/total`、等待条件、`until` 及异常/待恢复提示）；若工作区笔记收件箱非空，标题追加 `N new notes in inbox`。参数：`scope`（`"this_session"` 默认 / `"all"`）、`include_running`（默认 `true`）、`mark_seen`（默认 `true`，写入 `digest_seen.json`；发生截断时**仅标记实际展示出来的任务**）、`max_bytes`（256–40000，默认 `4000`，在已完成和活动/驻留之间公平分配并注明截断数量） |
| `wf_notes` | 管理工作区笔记收件箱（`<workspace>/.workfusion/notes_inbox.md`）：`action="list"` 列出待审笔记及短 ID；`"accept"` 将指定 `ids` 原子追加为 `target`（默认 `<workspace>/GEMINI.md`）中 `## Learned facts` 标题下的列表项后再从收件箱移除（自动忽略围栏代码块内的同名标题、保留原换行符并去重）；`"reject"` 从收件箱移除指定 `ids`。参数：`action`、`ids`、`workspace_dir`、`target` |
| `wf_workstreams` | 读取零 token 工作流摘要（`<state_dir>/workstreams/<slug>.md`）：不传 `key` 时返回最近 `since_days` 天（默认 7，`0` 表示全部）每条工作流一行的总览；传入 `key` 时返回该 `session_key` 的完整 Markdown（超 `max_bytes` 时优先保留头部、最新轮次、`open_issues` 与 `needs_decision` 并注明省略旧轮次数）。参数：`key`、`since_days`、`max_bytes`（256–40000，默认 4000） |
| `wf_manage_sessions` | 列出或重置 `session_key` 与 agy 对话的对应关系 |
| `wf_health_check` | 本地自检（并发执行子进程探针），不花 Gemini 额度（包含 `host_client`、`allowed_engines`、`origin_session`、当前服务 `version`、磁盘源码 `on_disk_version`、存活服务列表 `servers`（含 `pid`/`version`/`started_at`/`host_client`/`claude_session_title`/`origin_session_title`/`stale`/`outdated`/`hint`）、`live_servers`、`outdated_servers`、`claude_session`、`normal_slots` / `reserved_slots` / `total_slots`、`gpu_poll_seconds`、`gpu_status.json` 只读摘要、`colab_status` 摘要、`data_drive`（专用数据 Drive rclone 远端可用性与剩余空间检查，含 `invalid_grant` 重授权提示）、`active_jobs`（含 `PARKED`）、`parked_count` 与 `parked_needs_recovery`；若有存活服务或当前进程版本低于磁盘版本则在 `warnings` 给出对应宿主重连提示）；`deep=true` 时另外运行 `agy models` 和 `ssh <host> hostname` |

## 命令行

协调人的 shell 里可以直接用命令行，不经过 MCP：
```bash
python -m ztc_workfusion.cli wait      <job_id> [--attempt N] [--timeout-min 720] [--seen-alert 0] [--return-on-park]  # 阻塞到指定 attempt 结束(0)、新告警(4)或驻留(5)
python -m ztc_workfusion.cli supervise <job_id> [wait|set_stall|nudge|unpark|cancel|continue] [--action ...] [--alert N] [--minutes 30] [--note TEXT] [--message TEXT | --message-file PATH] [--model M] [--allow-scope-overlap]
python -m ztc_workfusion.cli recover   [--state-dir DIR]                   # 恢复 runner 已退出的 PARKED（含额度等待）任务，并清理已死亡的非驻留活动/续跑任务
python -m ztc_workfusion.cli status    <job_id>
python -m ztc_workfusion.cli list      [--limit 10] [--active]
python -m ztc_workfusion.cli cancel    <job_id> [--reason TEXT]
python -m ztc_workfusion.cli resolve   <job_id> [--note TEXT]             # 给失败的已结束任务写入 resolution.json
python -m ztc_workfusion.cli audit      <job_id> [--reverify] [--max-bytes 16000]
python -m ztc_workfusion.cli read       <job_id> [--target full_result|status|prompt|runner_log|stderr|stream_tail|list_artifacts|artifacts/...] [--offset 0] [--max-bytes 16000]  # 只读分页查看完整产物（v1.7.0）
python -m ztc_workfusion.cli flag-fp    <job_id> <code> [--note TEXT]      # 将某条核对标记记为误报（写入 flag_verdicts.json）
python -m ztc_workfusion.cli flag-stats [--json]                           # 汇总所有任务的各 code 次数、任务数、误报数与误报率
python -m ztc_workfusion.cli gpu        [--host HOST] [--timeout 15] [--json]  # 立即探测 GPU 与 gq 队列并更新 gpu_status.json
python -m ztc_workfusion.cli digest     [--all] [--no-mark] [--no-running] [--max-bytes 4000]  # 紧凑摘要
python -m ztc_workfusion.cli notes      [--workspace DIR] [--accept ID... --to FILE | --reject ID... | --clear-ids ID...] [--json]
python -m ztc_workfusion.cli workstreams [KEY] [--since-days 7] [--max-bytes 4000] [--rebuild] [--json]
python -m ztc_workfusion.cli origins    [--backfill] [--state-dir DIR]     # 列出/回填各任务对应的 Claude 对话
python -m ztc_workfusion.cli servers    [--all] [--json] [--state-dir DIR] # 列出存活 MCP 服务、版本、陈旧状态与重连提示
python -m ztc_workfusion.cli colab      new|exec|upload|download|stop|list|usage|push|pull|fetch|save|drive-push|drive-pull|cache|status|reap ...  # 管理本任务名下 Colab 运行时、专用数据 Drive 与中继
```
`colab` 子命令常用形式（`--json` 放在子命令之后；在 Git Bash / MSYS 下建议加 `MSYS_NO_PATHCONV=1`，工具也会自动识别并还原被 MSYS 改写的远端 POSIX 路径；退出码 `0` 成功 / `1` 运行时或网络错误 / `2` 策略、预算、归属或 `write_scope` 拒绝）：
```bash
ztc-wf colab new        --gpu T4 [--high-mem] [--job-id ID] [--json]
ztc-wf colab exec       -s wf-<short>-1 (-c CODE | -f script.py) [--timeout 60] [--wall-timeout 120] [--env K=V] [--json]
ztc-wf colab upload     -s wf-<short>-1 <local_file> /content/<dst> [--json]
ztc-wf colab download   -s wf-<short>-1 /content/<src> <local_file> [--max-mb 50] [--json]   # worker 模式下目标须在 job_dir 内
ztc-wf colab fetch      -s wf-<short>-1 --drive ztc-datasets/<path> --dst /content/data [--map a.tar=/content/a ...] [--overwrite] [--timeout 1800] [--json]
ztc-wf colab save       -s wf-<short>-1 --src /content/out --drive ztc-results/<job_id>/out [--overwrite] [--timeout 1800] [--json]
ztc-wf colab drive-push --host gpu-box (--src /path/on/server | --base /dir --names a b) --drive ztc-datasets/<ds>/<name>.tar [--overwrite] [--no-dereference] [--timeout 0] [--json]
ztc-wf colab drive-pull --drive ztc-results/<job_id>/out --host gpu-box --dst /path/in/write_scope [--overwrite] [--timeout 1800] [--json]
ztc-wf colab push       --host gpu-box --src /path/on/server -s wf-<short>-1 --dst /content/in [--via auto|drive|direct] [--no-dereference] [--timeout 600] [--json]
ztc-wf colab pull       -s wf-<short>-1 --src /content/out --host gpu-box --dst /path/in/write_scope [--overwrite] [--timeout 600] [--json]
ztc-wf colab cache put  --host gpu-box --src /path/on/server [--name my-ds] [--no-dereference] [--chunk-mb 16] [--timeout 3600] [--json]
ztc-wf colab cache list [--sync] [--include-ephemeral] [--json]
ztc-wf colab cache verify <key|prefix|name> [--json]
ztc-wf colab cache rm   <key|prefix|name> [--json]                                           # worker 仅可删本任务创建的条目
ztc-wf colab cache gc   [--max-age-hours 24] [--json]                                        # 仅协调人：清理超时未完成与终态临时条目
ztc-wf colab fetch      -s wf-<short>-1 (--key <sha256> | --name my-ds) --dst /content [--timeout 600] [--no-verify] [--json]  # Colab 登录账号 ztc-wf-cache（小/临时文件备用）
ztc-wf colab stop       -s wf-<short>-1 [--job-id ID] [--json]
ztc-wf colab list       [--all] [--no-live] [--job-id ID] [--json]
ztc-wf colab usage      [--job-id ID] [--json]
ztc-wf colab status     [--refresh] [--json]
ztc-wf colab reap       [--job-id ID] [--json]
```
> **恢复后空闲回收宽限期（修复：任务离开 park 后数十秒内运行时被 `idle_timeout` 回收）**：
> - **问题**：此前仅豁免 `PARKED` 任务；任务在 park 期间运行长时间训练时运行时的最后一次 `exec` 可能已在数小时前，任务一旦被唤醒回到 `RUNNING`，下一轮对账即按“最后一次 `exec` 距今 ≥ 空闲上限且探测不忙”立即回收，恢复后的任务来不及保存结果。
> - **修复**：runner 离开 park 或配额等待（包括 Codex）时，在写入 `RUNNING` 的同时写入 `status.json` 的 `resumed_at`。通过 `continue` 切换引擎结束配额等待时，在重新排队（`QUEUED`）时即写入 `resumed_at`。对账器把 `max(resumed_at, runner_started_at, 观察到状态变化的时刻)` 作为宽限起点，宽限期内（`ZTC_WF_COLAB_RESUME_GRACE_MIN`，默认等于空闲上限）不做空闲探测与回收。对账器在 `runtimes.json` 中为每个运行时记录所属任务的状态指纹（`owner_seen`：是否 park、状态、attempt、runner pid / 启动时间、`resumed_at`）；指纹在两轮之间变化（含不写 `resumed_at` 的旧版 runner）时记录 `idle_grace_reason` 并在该轮跳过空闲回收；忙探测之后与停止前的 CAS 中再次比较指纹，任务状态在同一轮内变化则取消本次停止。
> - **保留的保护**：宽限期结束后仍按最后一次活动计算空闲并在探测不忙时回收（宽限期内的 `exec` 照常刷新空闲计时）；`PARKED` 豁免、在途租约、预算 / 每日上限、终态与孤儿回收均不变；首次观察（旧版留下的记录）不视为状态变化。
>
> **v1.5.0 worker 专用数据 Drive 写权限与 `drive-push`（零 PC 磁盘直推）**：
> - **默认全写模式（`ZTC_WF_DRIVE_WORKER_WRITE=full` 默认 / `results`）**：默认允许 worker 通过 `ztc-wf colab save` 和 `drive-push` 写入专用数据 Drive（`ZTC_WF_DATA_DRIVE_REMOTE`）下的 `ztc-datasets/` 与 `ztc-results/`（约定：新数据集放在 `ztc-datasets/<dataset>/...`，任务产物放在 `ztc-results/<job_id>/...`；不再需要 `--allow-datasets`，传入时静默兼容）。该设置随任务冻结到 `spec.json` 与 `colab/policy.json`，并按 `frozen AND current` 严格取严（旧版未含该键的冻结策略自动 fail-closed 回退为 `results`，设为 `results` 时恢复 v1.4 仅允许写入本任务 `ztc-results/<job_id>/` 的限制）。任务书前导自动反映本任务实际生效的写权限。
> - **全模式保留的保护**：仅限专用数据 Drive 远端；`ZTC_WF_DRIVE_DENY_GLOBS` 覆盖 Drive 目标路径、服务器源路径、tar 成员列表及预打包压缩包（`.tar` / `.tar.gz` / `.tgz` / `.zip`）内部成员（启用 deny globs 时拒绝无法检视的压缩格式如 `.7z`/`.rar`）；禁止静默覆盖且不提供用户可调用的 Drive 删除（`save` 仅在本任务 `ztc-results/<own_job_id>/` 内保持按校验变更替换，写入 `ztc-datasets/` 或其他任务 `ztc-results/` 时若文件已存在则未传 `--overwrite` 直接拒绝，并以 `--ignore-existing` + 事后 `rclone check` 拦截并发覆盖；`drive-push` 未传 `--overwrite` 时拒绝已有文件或目录）；`read_only` 任务一律拒绝；全链路零凭据泄露。
> - **`drive-push`（SSH 服务器 → PC 内存 → 专用数据 Drive，零 PC 磁盘）**：支持目录（`--src <dir>`）、多子路径（`--base <dir> --names a b ...`）与单文件（`--src <file>`，非 `.tar` 目标或 `.tar` 源推向 `.tar` 目标均原样流式传输，绝不二次打包）；默认解引用符号链接（悬空链接一次列全，目录环/凭证路径/系统树越界直接拒绝，可选 `--no-dereference`），遵循 `ZTC_WF_PUSH_MAX_GB` 与 `rclone about` 剩余空间预检；通过唯一同级暂存对象 `.ztc-partial-<id>-<basename>` 写入，完成**三方 MD5 一致性校验（服务器流尾部 == PC 流中计算 == Drive 暂存对象）**后以 `rclone moveto` 原子提升，任何中断/出错/不匹配仅删除该暂存对象（绝不触碰原目标）；默认 `--timeout 0` 不设固定墙钟上限（由停滞看门狗 `ZTC_WF_PUSH_STALL_S` 默认 600 s 与取消信号兜底，非 `--json` 模式下每 ~30 s 输出进度），在 worker 内自动通过 `ColabExecRelay`（`drive_push`）代理执行。
>
> **v1.4.0 专用数据 Drive（`colab_rclone.py`）与五项现场修复**：
> - **专用数据 Drive 主路径（默认 `wfdrive`，可通过 `ZTC_WF_DATA_DRIVE_REMOTE` 修改）**：面向大数据集与训练产物（`ztc-datasets/`、`ztc-results/<job_id>/`），与 Colab 登录账号上的 `ztc-wf-cache`（`cache put` / `push --via drive`）彻底分离，不挤占个人 Colab 登录账号的 15 GB 空间。可在 `wf_health_check` 的 `data_drive` 字段查看远端可用性、空间与 `invalid_grant` 重授权提示（运行 `rclone config reconnect <remote>:`）。
> - **零泄露凭证投递与锁定版本 rclone 安装**：仅在 `fetch --drive` / `save` 首次使用时，从宿主 `rclone config dump` 提取**仅含数据 Drive 单节**的最小 `rclone.conf`，通过纯 HTTPS Jupyter Contents API 写入远端临时暂存目录并原子落盘到 `0600` 的 `/tmp/.wf/rclone.conf`（随后覆零并删除暂存目录；绝不出现在 `exec` 代码、历史、日志、状态或回执中，独立撤销仅影响该远端）；同时按宿主同版本号（严格 `vX.Y.Z`）下载官方 `linux-amd64` 压缩包，经 `downloads.rclone.org` 与 GitHub Releases 双源 `SHA256SUMS` 一致性校验后幂等安装至 `/content/.wf/rclone`。在 `agy` worker 内所有 `fetch --drive` / `save` / `drive-pull` 均通过 v1.4.0 `ColabExecRelay`（`heartbeat.json` 广播 `capabilities`）在代理外部代执行；若遇旧版 runner（无 v1.4 能力）直接 fail-closed 拒绝，绝不在代理内直连或透传 `SSL_CERT_FILE`。
> - **`fetch --drive`（流式 MD5 校验解压 + 磁盘预检）**：单 `.tar` 文件走 `rclone cat` 边流式算 MD5 边安全解压（MD5 不符立即删除半解压目录）；目录模式非递归处理，将每个 `.tar` 解压到 `--map <tarname>=<dir>` 指定目录或 `<dst>/<stem>/`（绝不盲目混解，拒绝嵌套目标与跨 tar 同名文件覆盖冲突），非 tar 文件用 `rclone copy --checksum --exclude '/*.tar'` 复制；拉取前按挂载点预检远端可用磁盘（需 ≥ 总大小 × 1.1）并附流式余量护栏；检测到 Drive 同名重复文件时拒绝并提示运行 `rclone dedupe`。
> - **`save` 与断点续训模式**：`ztc-wf colab save` 以 `--checksum` 上传至 `<remote>:ztc-results/<job_id>/<sub>`；默认拒绝写入 `ztc-datasets/`（仅协调人可传 `--allow-datasets`；worker 强制限制在 `ztc-results/<job_id>/`）；自动排除 `.wf/`、`rclone.conf`、暂存目录及 `ZTC_WF_DRIVE_DENY_GLOBS`。长训练建议周期性将 `latest.pt` / `metrics.jsonl` `save` 到 `ztc-results/<job_id>/ckpt/`，若被 Colab 抢占则新开运行时后用 `fetch --drive` 恢复权重继续训练（**同表对比规范**：对比实验须保持相同加速器型号/`shape` 与 batch size；被抢占打断的评判行须从头重跑）。
> - **`drive-pull`（零 PC 磁盘直传服务器）**：PC 端 `rclone cat` 经内存（零本地磁盘落盘）通过单次 SSH 会话流式传输至目标服务器（单 `.tar` 边解边校验双端 MD5，单文件或目录走帧式传输逐文件校验 MD5），强制校验服务器可用空间（+10% 余量）、任务 `write_scope`（含通配符与 `realpath` 防符号链接逃逸）及禁止覆盖保护（`--overwrite` 先备份再原子切换，失败回滚）；协调人模式额外拒绝 `/etc` 等系统根及 `$HOME`。
> - **五项现场修复**：
>   1. **MSYS 路径还原（6a）**：在 CLI 层自动识别并还原 Git Bash / MSYS 改写的远端路径（如 `C:/Program Files/Git/content/...` → `/content/...` 及 MSYS `/tmp`），在 stderr 提示用户并建议加 `MSYS_NO_PATHCONV=1`。
>   2. **服务器打包默认解引用符号链接（6b）**：`push` 与 `cache put` 默认解引用符号链接，传输前预检悬空链接（一次列出最多 10 条）、目录环、凭证路径及凭证硬链接，并采用单遍 fd 校验流式打包（可选 `--no-dereference` 仅保留树内安全相对符号链接）；可选配 `ZTC_WF_PUSH_MAX_GB`（默认 `0` 不限制，建议按需设如 `50` GB）防误推超大目录。
>   3. **缓存目标账号明示（6c）**：`cache put` 与 `push --via drive` 的帮助文本与文档均明确标示其目标是 **Colab 登录账号**的 `ztc-wf-cache`，大数据集应使用专用数据 Drive（`wfdrive`）。
>   4. **CU 过期清零与真实消耗分离（6d）**：采用双层信用累加器区分月度配额到期清零与真实算力消耗——大额过期清零记录到 `runtimes.json` 的 `balance_events` 并作为警告写入 `colab_status.json` 的 `warnings`，**不再**计入当日消耗或锁死预算；充值不产生负消耗；同时保留 `runtimes.json` 中的人工扩展键（如 `notes`）。
>   5. **敏感目录阻断与硬件规格留痕（6e）**：`ZTC_WF_DRIVE_DENY_GLOBS`（支持 `server:` / `drive:` 前缀、段名与 `**`）拒绝将敏感或受保护路径（如测试集）上传到任意 Drive；每条 Colab 运行时记录（`runtimes.json`、`colab_runtimes.json`、`full_result.json` 及 `colab new/list/status`）均同时记录 `accelerator` 与 `shape`（`Standard`/`High-RAM`）。
> - **威胁模型说明**：与 v1.2 一致，运行在 Colab VM 内的 root 进程及同 OS 用户本地进程均可观测到运行时中的 `rclone.conf`，因此工作区/数据集写保护与凭据脱敏属于防误用、防提示注入与防日志泄露的纵深护栏，而非针对恶意 root/同用户进程的内核隔离。
>
> **v1.2.0 runner 侧文件型 exec 中继（`colab_relay.py`）**：因 `agy.exe` (`cli-1.5.26`) 在 worker 子进程中注入的临时本地代理拒绝 WebSocket 升级（`HTTP 403`），v1.2.0 在 `agy.exe` **外部**的 detached `runner.py` 中启动独立 `ColabExecRelay`（与 `ColabWatchdog` 线程隔离，绝不绕过或清空代理变量），通过 `<job_dir>/colab_relay/` 原子 claim-once 协议（`req-<uuid>.tmp` → `.json` → `.claimed` → `resp-<uuid>.tmp` → `.json`，按 UUID 去重、绝不自动重试）代执行 worker 的 `exec`、`fetch` 与 `cache` 请求。关键护栏：任务身份仅由 `job_dir` 与冻结的 `spec`/`policy` 确定（绝不重读 worker 可写的 `spec.json`）；Windows 句柄级校验拒绝符号链接、junction/重解析点与硬链接，并以 `_DirPin` 锁定目录防改名；请求 JSON 硬上限 **64 KiB**（大脚本先 `upload` 再执行短启动命令）；`--env` 仅注入远端 Python 代码前导，绝不透传本地子进程环境（仅使用白名单 env + `python -I` + 隔离工作目录）；`exec` 墙钟超时默认 **120 s**、硬上限 **300 s**（超时杀整棵进程树并尽力中断 Jupyter kernel，返回 `rc=124` 与 `"remote command may still be running"`）；双通道执行：每任务 `exec` 并发 **1**（FIFO）、跨 runner 全局上限 **3**（`relay_slot_{0,1,2}.lock`），长耗时 Drive 操作走独立 Drive 通道不阻塞 `exec`；单运行时 `exec` 与 `stop`/回收通过可重入 `rt_op_<session>.lock` 串行化；心跳每 3 s 刷新，worker 按单调递增 `seq` 判定 >15 s 失活并快速失败；重启恢复通过 `started-<uuid>` 区分已启动（返回 `"runner restarted; outcome unknown"`）与未启动请求；stdout/stderr 各做 **1 MiB** UTF-8 头尾截断并脱敏（含跨截断边界的 token 片段）；审计日志写在 worker `job_dir` 之外的 `<state_dir>/colab/relay/<job_id>/audit.jsonl`（不落原始代码与 token）。`colab ssh` 在 worker 内仍不支持。
>
> **v1.2.0 Google Drive 数据缓存（`colab_drive.py`，零 PC 磁盘）**：面向复用或 >32 MiB 数据集（可一次 `cache put`，多次 `fetch` 到不同运行时；`push --via auto` 在 >32 MiB 且已配置 `ZTC_WF_COLAB_QUOTA_PROJECT` 时自动走临时 Drive 缓存并在 `fetch` 后删除临时文件，若已命中同 key 永久缓存则直接复用且不删除）。`cache put` 通过 `ssh tar -cf -` 经 PC 内存单块前瞻直接写入 Drive v3 可续传上传（默认 16 MiB、非末块严格 256 KiB 对齐，支持 `308`/`Range` 部分确认、断流重试、状态查询返回 `200`/`201`、`404`/`410` 自动重传、`401` 自动续期、`PATCH` 遇 403/405 自动回退 `X-HTTP-Method-Override: PATCH`，且全部重定向包括 Python 3.11+ `308` 均由 `_NoRedirectHandler.redirect_request()` 禁用）；上传前后双次校验服务器目录清单 SHA-256（若源目录在传输期间变更则删除上传防止污染内容寻址缓存）；受 `ZTC_WF_DRIVE_CACHE_GB`（默认 `2000`，建议按账号空间调低如 `200`）硬上限保护（计入在途预留与回收站缓存文件，并尽力检查 `about.get` 剩余空间，**绝不静默淘汰**）。所有 Drive 请求使用由 `colab-cli` `refresh_token` 换取的**严格窄作用域** `https://www.googleapis.com/auth/drive.file` token（校验精确相等，绝不下发 `cloud-platform`，绝不调用 revoke 接口以免登出 `colab-cli`）并附带 `x-goog-user-project`。`fetch` 通过纯 HTTPS Jupyter Contents API `PUT` 将 token 写入 `0700` 目录下的 `0600` 文件（绝不出现在 `exec` 代码/历史/日志/状态文件中），拉起远端独立 `python3 -I` 后台进程在发起下载前**立即覆零并删除 token 文件**，单遍流式下载（支持 `Range` 断点续传）同时计算 SHA-256 并安全解压到暂存目录、校验 tar SHA-256 与目录清单后原子替换目标，宿主全程纯 HTTPS 轮询状态（清理 `finally` 先 `PUT {"t":""}` 再 `DELETE` 以防 Jupyter 回收站残留；超时/中止时尽力 `killpg` 远端进程）。工具只操作带 `appProperties.ztc_wf_cache == "1"` 的 `ztc-wf-cache` 文件，并用 `<state_dir>/colab/cache_hmac.key` 生成本地 HMAC-SHA256 `v2`（`ztc_wf_mac`，覆盖 `file_id`/`key`/`size`/`md5`/`tar_sha`/`base`/`name`/`job_id`/`ephemeral`）校验元数据与索引重建。**威胁模型说明**：因 worker 与 runner 在 Windows 上同属一个操作系统用户（且 `chmod 0600` 在 Windows 上非强 ACL），且 worker 在 Colab root VM 上可并发观测 `/content` 中的临时 `drive.file` token，HMAC 校验与 worker `cache rm` 归属隔离属于防误用、防提示注入与防远端元数据篡改的纵深护栏，而非针对恶意同用户进程的内核沙箱。
> **零 PC 磁盘流式传输与安全边界（`push` / `pull`）**：`push` 通过 `ssh -o BatchMode=yes <host> tar -cf - ...` 直接经 PC **内存**（默认 4 MiB 分块，遇 HTTP 413 自动减半）以 Jupyter Contents API 分块 `PUT`（`chunk=1..N,-1`）写入 Colab `/tmp`（或自动回退 `/content`），在临时目录安全解压并原子替换目标后校验双端 tar 与目录清单 SHA-256（同时拒绝推送 `.ssh`、`.aws`、`.gnupg`、`/etc/shadow`、`.env*`、`*.pem`/`*.key` 等凭证路径）。`pull` 通过纯内存 64 KiB 流读取 Colab `/files/`（不可用时自动回退分片 `contents_split`）直写服务器临时暂存文件，校验 `write_scope`（含 `os.path.realpath` 规范化防父目录符号链接逃逸与通配符逐成员校验）、禁止在未传 `--overwrite` 时覆盖已有目标（覆盖时先将旧目标改名备份、校验清单通过后再删备份，失败自动回滚）。**说明**：数据从不写入 PC 普通文件或临时目录，但操作系统虚拟内存分页（pagefile）属于内核行为，无法由用户态 Python 保证禁用；同时因 Windows 上 worker 与 `colab.exe` 位于同一操作系统用户（`~/.local/bin` 下含 `uv.exe` 等工具不能从 PATH 移除），worker 限制依赖冻结 `policy.json`、剥离 `ZTC_WF_COLAB_*` 环境变量、Toolhelp32 进程祖先链（及存活 `ZTC_WF_JOB_DIR` 回退）绑定与非 `wf-` 运行时可见性告警，属于防误用/防越权护栏而非 OS 沙箱。
安装后也可以用 `ztc-wf` 代替 `python -m ztc_workfusion.cli`。`servers` 读取 `<state_dir>/servers/<pid>.json` 与磁盘包版本（优先 `<state_dir>/../src/ztc_workfusion/__init__.py`，否则当前代码同级 `__init__.py`），默认仅列存活服务（`PID`、`VERSION`、`STARTED`、`STALE` `yes`/`no`、`CLAUDE SESSION`），对版本低于磁盘版本的存活服务给出 `reconnect /mcp in that conversation` 提示；`--all` 一并显示尚未清理的已退出文件，`--json` 输出结构化 JSON。`wait` 的退出码：`0` 表示任务已结束；`2` 表示没有这个任务；`3` 表示等待超时（任务仍在活动）；`4` 表示出现 `id > --seen-alert` 的未处理停滞告警（`event: "stall_alert"`，任务**仍在运行**，输出含 `alert` 诊断、`decide_with` 决策命令和带 `--seen-alert <id>` 的 `then_wait` 命令）；`5` 表示任务处于 `PARKED` 状态（**仅**在显式传入 `--return-on-park` 时返回，打印紧凑驻留摘要与 `unpark` / `cancel` / `then_wait` 命令；默认会继续等待，且在 `PARKED` 轮询期间自动暂停扣减 `--timeout-min` 预算，避免长驻留提前超时）。`recover` 扫描 `runner.lock` 已空闲的 `PARKED` 任务并重新拉起 runner 继续轮询（不会重跑已完成轮次；同一任务在 MCP 启动时也会自动执行，并带防抖与最多 5 次连续崩溃保护）。`supervise` 对终态任务（或排队中执行 `nudge`、`PARKED` 执行 `wait`/`nudge`、非 `PARKED` 执行 `unpark`）会拒绝并返回退出码 `2`。`resolve` 仅允许用于失败的终态任务（非 `SUCCESS` 终态，或 `SUCCESS` 但 `report.outcome` 为 `failed` / `blocked`），成功返回 0，否则输出原因并返回 2。`flag-fp` 对未知任务或未知 `code` 返回退出码 `2`；重复标记同一 `(job_id, code)` 会幂等更新备注。`flag-stats` 同时兼容没有 `flag_details` 的历史任务（按旧版文案规则推断 `code`）。`gpu` 在探测成功时返回 `0`、SSH/`nvidia-smi` 失败时返回 `1`（仍写入 `ok:false`）、未配置或越权主机返回 `2`。`digest` 在未检测到 Claude 对话时自动回退到 `_all` 并注明原因。`origins` 逐行打印 `<job_id> -> <session_id> | <title>`（无记录时显示 `(none)`，绝不输出对话正文）；加上 `--backfill` 会逐行流式扫描 `<config_dir>/projects/*/*.jsonl`，为缺少 `claude_session` 的历史任务补写来源（优先选 `job_id` 最早与单词 `QUEUED` 同行出现的对话记录，否则选最早提及该 `job_id` 的时间戳对应的对话记录）。

## 结果和回执

| 状态 | 含义 |
|---|---|
| `QUEUED` / `RUNNING` | 排队中（等待会话锁或并发槽）/ 运行中 |
| `PARKED` | 非终态驻留：`agy` 已退出并释放并发槽，会话锁与 `write_scope` 租约保持，runner 只读轮询远程 `gq_ids` / `path_exists` 并在条件满足、到达 `until` 或 `unpark` 时自动续接同一对话；不触发停滞告警 |
| `SUCCESS` | agy 正常返回了结果。任务本身完成得怎样，要看 `report.outcome`（success / partial / blocked / failed；非法或超限 `parked` 会降为 `partial` 并附阻塞核对标记） |
| `CIRCUIT_BROKEN` | 工具调用超过上限，或连续失败次数超过上限，已强制停止 |
| `STALLED` | 停滞告警无人响应且非 `agy` 子进程无有效 CPU 活动，无人值守兜底连续 `nudge` 2 次后仍无进展而终止；`error` 会标出最后活动 |
| `TIMEOUT` | 历史状态（保留用于兼容读取旧任务记录；新任务不再设置墙钟超时） |
| `CANCELLED` | 已取消 |
| `AUTH_REQUIRED` | agy 登录失效，需要在终端里交互运行一次 `agy` |
| `QUOTA_EXCEEDED` | Gemini 额度或频率限制 |
| `FAILED` | 其他失败（runner 崩溃、agy 异常退出等） |

### 停滞告警协议（告警 → 协调人分析 → wait / set_stall / nudge / cancel）

长任务（尤其是 `gemini-4-neon-xhigh`）可以运行数小时，因此不再有 `timeout_minutes` 墙钟限制；**达到停滞阈值（默认 30 分钟，可按任务通过 `stall_minutes` 或运行中 `set_stall` 覆盖）后也不会自动强杀 `agy`**，避免打断正在正常等待长操作的任务。流程如下：

1. **进展信号与 MCP 宽限**（基于 **agy 1.5.25 真实任务日志实测**）：
   - **有效进展**：（1）agy stdout 事件流上的任意非空新行；（2）增量 tail `agy_cli.log` 捕获到的新 `:streamGenerateContent` 行（排除 `W`/`E`/`F` 告警错误行；单次 xhigh 思考实测最长间隔 **131 秒**；`fetchAvailableModels`、`loadCodeAssist`、`token refreshed` 等后台轮询**不算进展**；stdout 连续静默超过 `3 × 停滞阈值`（默认 90 分钟）时不再仅凭日志行续命，防止 429/503 重试死循环）。
   - **MCP 宽限**：任意 MCP 工具处于 `ACTIVE` 时，停滞截止时间为 `max(last_progress + stall_seconds, call_start + timeoutSeconds + 120 秒)`（快照读取 `ZTC_WF_AGY_MCP_CONFIG`，`ztc-fuse` 为 **960 秒**，agy 默认 **180 秒**；单任务 `stall_minutes` 覆盖时同样生效）。
2. **发出告警（不强杀）与零 token 诊断**：
   - 无进展达到阈值（默认 `ZTC_WF_STALL_MIN` = **30 分钟**，允许 **3–720 分钟**；提交时可传 `wf_submit_task(stall_minutes=N)` 覆盖，排队或运行中可用 `set_stall` 实时修改）时，runner **保持 `agy` 继续运行**，在 `status.json` 写入 `stall_alert`（`id` 按任务单调递增、`state: "open"`、`last_progress_at`、`raised_at`、`idle_seconds`、`activity`、`diagnostics`）并记入 `runner.log`。之后一旦出现任何有效进展，`state` 自动变为 `"cleared"`（保留最近一条告警供展示）并重启当前停滞阈值计时。
   - `diagnostics` 不消耗任何模型 token，控制在 **~3 KB** 以内，在告警打开时采集并在 `open` / `acked` 期间每 60 秒刷新：
     - 当前活动工具名、事件流里的完整命令行、已持续秒数；
     - `KillOnCloseJob` 内的进程列表（Windows `ctypes` 调用 `QueryInformationJobObject` `JobObjectBasicProcessIdList` / `JobObjectBasicAccountingInformation`、`IsProcessInJob` 与 `GetProcessIoCounters`，零额外依赖）：`pid`、映像名、是否 `agy` 本身（`is_agy`）、累计 CPU 秒、近 60 秒 / 近 10 分钟 CPU 增量与 I/O 字节增量，以及近 30 分钟所有非 `agy` 进程（含两次采样间已退出的短命子进程）CPU 增量 `non_agy_cpu_30m`（非 Windows 或无权限时优雅降级）；
     - `agy_cli.log` 最后 5 行（可一眼看出 429/503 重试）；
     - 若活动命令是 `ssh` / `scp` / `rsync`，自动解析出目标主机 `host` 与远程命令字符串 `remote_command`。
3. **唤醒协调人与四种决策**：
   - 后台运行的 `ztc-wf wait <job_id>` 在检测到 `state == "open"` 且 `id > --seen-alert` 的告警时，打印紧凑 JSON（`job_id`、`title`、`event: "stall_alert"`、`alert`（含 `stall_minutes`）、`decide_with` 四条精确 `supervise` 命令、`then_wait` 带 `--seen-alert <id>` 的续等命令）并以 **退出码 4** 返回。
   - 协调人读诊断信息；若命令跑在远程服务器上，**由协调人自己去查服务器侧的进程、日志或队列作业**，然后通过 `ztc-wf supervise` 或 MCP 工具 `wf_supervise_task` 写入 `<job_dir>/supervisor.json`（每条带唯一 `id`，严格只执行一次；最近 10 条记入 `status.json` 的 `supervisor_log`）：
     - **`wait`**：确认告警，**完全不碰 `agy`**；`stall_alert.state` 变为 `"acked"` 并记录 `until = now + minutes`。若到 `until` 仍无进展，发出**新 `id` 的 `open` 告警**；期间有进展则自动 `cleared`。
     - **`set_stall`**：**无需当前存在 `open` 告警**（排队或运行中随时可调），将本任务此后的停滞阈值改为 `--minutes N`（截断至 3–720 分钟），写入 `runner.log` 与 `status.json` 的 `stall_minutes` / `stall_minutes_changed_at`；若当前告警处于 `open` 且新阈值尚未超出，则自动将其确认为 `acked` 关闭（后续按新阈值继续计时）。
     - **`nudge`**：终止本地 `agy` 进程树并续接同一对话（`--conversation`），续接提示词说明主管在无进展 N 分钟后中断了上轮、原样引用 `--message`（如有）、要求先检查文件和进程现状再继续。计入 `resumes`，跨次续接继续累加 `tool_calls`、`tool_errors`、`tokens`、`trace`、`launches` 并追加写入 `stream.ndjson`。
     - **`cancel`**：与 `wf_cancel_task` 效果相同（终止本地进程树，远程已启动作业不受影响）。
   - 下发 `wait`、`set_stall` 或 `nudge` 后，协调人把 `then_wait` 重新放进后台等待。
4. **无人值守兜底（`ZTC_WF_UNATTENDED_MIN`）**：
   - 默认 **120 分钟**（设为 **`0`** 表示永不擅自行动），每个任务实际生效时长为 **`max(ZTC_WF_UNATTENDED_MIN, 2 × stall_minutes)`**，确保绝不早于任务自身停滞阈值（及其 2 倍）触发。仅当某条告警保持 **`open`**（未被 `wait` 或 `set_stall` 确认）且无任何人工/协调人决策超过该时长，**并且** Job 对象内除 `agy` 外的子进程近 30 分钟累计 CPU **低于 1 秒**（进程采样不可用时同样不行动）时，runner 才会自动执行一次 `nudge`（`by="backstop"`）。
   - 连续 **2 次** 兜底 `nudge` 之间没有任何实质进展（未持续产生超过一个停滞阈值的进展、未出现告警清除、无人工/协调人决策），第 3 次触发时将任务标为 `STALLED`。**只要非 `agy` 子进程还在消耗 CPU，绝不擅自中断。**
   - `wait` / `nudge` 决策默认绑定当前 `open`/`acked` 告警的 `alert_id`（也可通过 `--alert N` 显式指定）；若决策送达时该告警已被进展清除或已进入下一轮尝试，runner 会将其记为 `[ignored: stale ...]` 而不误杀已恢复的 `agy`（`set_stall` 与 `cancel` 不绑定 `alert_id`，无告警时也始终生效）。

### 失败销项（`resolution.json`）

失败任务处理完后可消除失败态，避免在面板里永久标红。销项记录原子写入 `<job_dir>/resolution.json`：
`{"resolved_at": <epoch>, "by": "coordinator"|"user"|"auto", "note": "...", "superseded_by": "<job_id>|null"}`。
- **手动销项**：`ztc-wf resolve <job_id> [--note TEXT]`（`by="coordinator"`）。只允许非 `SUCCESS` 终态，或 `SUCCESS` 且 `report.outcome` 为 `failed` / `blocked` 的任务；运行中或已成功的任务会拒绝并返回退出码 2。
- **自动替代**：当任务以 `SUCCESS` 且 `report.outcome` 为 `success` / `partial` 结束时，runner 会扫描 `<state_dir>/jobs` 索引，给同一非空 `session_key` 下所有**更早**、失败且尚无 `resolution.json` 的终态任务自动写入 `resolution.json`（`by="auto"`、`superseded_by=<本任务 id>`）。绝不修改运行中或排队中的任务。
- `wf_poll_task`、`wf_list_jobs`、`ztc-wf status` 和 `ztc-wf list` 在存在 `resolution.json` 时都会带上 `resolution` 字段。

### agy 版本守卫

- 每个任务在 `status.json` 中记录本次使用的 `agy_version`（复用健康检查的 `agy --version`，每个 runner 启动只测一次）。
- 当任务以 `SUCCESS` 且 `verification.ok == true` 结束时，runner 会写入 `<state_dir>/agy_known_good.json`（`{"version", "job_id", "at"}`）。
- 若 `agy_known_good.json` 已存在且当前 `agy` 版本与之不同，`wf_submit_task` 和 `wf_health_check` 会在 `warnings` 中提示先跑一个小型只读冒烟任务再信任结果；文件尚不存在时不告警。

回执（`report`）的格式由 [`schemas/cv_report_schema.json`](schemas/cv_report_schema.json) 强制约束：

| 字段 | 内容 |
|---|---|
| `outcome` | success / partial / blocked / failed / parked（`parked` 仅在 `park_policy="auto"` 且提供合法 `park` 时进入驻留） |
| `park` | 可选（仅 `outcome="parked"` 时生效）：`{wait_for: [{host, gq_ids} \| {host, path_exists} \| {colab: {session, path_exists?, process_gone?, log?, grace_after_path_min?}}], resume_prompt, max_hours?, poll_seconds?}`（`colab` 条件仅限 `colab=true` 且 `session` 归属本任务，允许 `ssh_hosts=[]`；进程异常退出且缺少哨兵文件时连续 2 次确认即以 `colab_failed` 提前唤醒，并附带动态反引号围栏包裹的脱敏日志尾部；驻留截止时间受剩余 `colab_budget_cu` 自动封顶） |
| `summary` | 简明摘要（建议 ≤ 600 字符；详尽设计权衡与验证过程放入 `details` 或 `artifacts/`） |
| `details` | 可选（v1.7.0）：详尽工程说明（设计取舍、边界条件、根因分析与完整验证脉络），完整保留在 `full_result.json` 中并可通过 `wf_read_artifact` 完整读取 |
| `changes` | 每个改过的文件：主机、路径、改了什么；`md5` 为**可选**（核对会自动计算并记录实际 md5，不要手抄，省略或从命令输出原样粘贴） |
| `server_jobs` | 启动的每个作业：id、类型、状态、日志路径 |
| `checks` | 每项验收检查的结果，跳过的标 `not_run` |
| `numbers` | 数字照原样抄写并注明 `source`；关键数字附 `source_file` 与唯一一个定位器（`json_key` / `pattern`（+可选 `line`） / `csv`）以自动回读源文件，仅写自由文本 `source` 仍兼容但标为 `not_checked`；自己算出的数字写明 `computed_by` |
| `artifacts` | 产出的文件 |
| `fuse_review` | 审核调用次数、采纳和驳回的意见 |
| `open_issues` / `needs_decision` | 没解决的问题 / 需要协调人决定的事 |
| `notes_suggestions` | 可选（最多 10 条）：`[{topic, text, evidence}]`（`text` ≤ 400 字），仅记可复用的项目持久事实（路径、脚本用途、环境/工具坑），不记实验结果或观点；由 runner 去重追加至 `<workspace>/.workfusion/notes_inbox.md` |

## 监督：自动核对（verification）

每个成功的任务在写结果之前，runner 都会按确定的规则核对回执，**不经过任何模型**。核对时不采信回执本身，只看这次作业真实的工具输出和服务器上的现状。

- **数字**：`numbers[].value` 必须原样出现在这次作业的工具输出里，而且数字的边界要对上。例如 0.87 不算匹配 0.873，0.5 不算匹配 -0.5。
  - 长输出取自 agy 保存的完整步骤输出 `~/.gemini/antigravity-cli/brain/<对话>/.system_generated/steps/<n>/output.txt`。
  - `read_file` 在事件流里只给出行数，所以直接读本地磁盘上的那个文件。
  - 出处文件必须被某条命令、路径参数，或某个它写好**并运行过**的脚本用到过。
  - 自己算出的数字要写 `computed_by`：那个脚本或命令必须在这次作业里运行过，算出的值也必须打印出来过。
  - Gemini 自己写的文件、审核提示词和审核回复都**不算证据**。
- **结构化数字源文件自动回读（`numbers_on_source`）**：任务结束时及 `wf_audit_task(reverify=true)` / `ztc-wf audit --reverify` 时，对附带 `source_file`（`<host>:/abs/path`、`<host>:~/path` 或本地绝对路径）和**恰好一个**定位器的数字直接只读回读源文件：
  - `json_key`：点号/方括号路径（如 `metrics.ap50`、`rows[3].val`、`metrics["val/ap50"]`）；`.jsonl`/`.ndjson` 须以 `[N]`（0 基非空记录号，仍在增长的日志建议用固定 `[N]`）或 `last` 开头（按 `\n` 严格分行）。
  - `pattern`：单行正则（仅允许 **1** 个捕获组，按 `\n` 逐行扫描，首次命中生效，可选 1 基 `line`；禁止 `(?x)`/`(?s)`/`(?L)`、反向引用、条件组、嵌套量词、过多宽通配符与 > 300 字符）。
  - `csv`：`{"row": <0 基数据行号 | {"col": "<列名>", "equals": "<值>"}>, "col": "<目标列>"}`（`.tsv` 自动用 `\t` 分隔，支持 UTF-8 BOM）。
  - **只读与安全边界**：每任务最多 **200** 个结构化数字（超出上限时统一发出 **1** 条 `info` 汇总标记 `N numbers beyond the per-job cap (200) were not source-checked`，不再逐条刷屏）、单文件最多读 **20 MB**、每台主机 **1** 次 `ssh -T -o BatchMode=yes -o RequestTTY=no -o ClearAllForwardings=yes` 调用（超时 **30 秒**），自动探测标准 `python3` / `python3.X` / conda 解释器并以隔离模式 `python3 -I -S` 运行固定只读脚本（本地同样在隔离 `python -I -S` 子进程内执行以提供硬超时）；代理提供的路径/键/正则/CSV 条件仅作为 stdin 尾部 ASCII 转义的 JSON 数据传入，绝不拼入 shell 或 Python 代码；按次随机 nonce 帧流式逐行输出（后续超时不覆盖已完成的不符记录）；`os.stat` 先确认普通文件（拒绝 `/dev`、`/proc`、`/sys`）再以 `O_NONBLOCK|O_NOCTTY` 只读打开并二次 `fstat`；本地 `source_file` 限制在 `workspace_dir`、`artifacts_dir` 与本地 `write_scope` 内。
  - **比对规则**：先拦截所有非有限值（`NaN`/`Inf`/`1.#INF`/`-nan(ind)`/`∞` 永不标 `verified_on_source`）；否则去首尾空白后字符串相等即通过；再按 `Decimal` 精确解析（支持 `%` 后缀与严格千分位逗号；`json.loads` 保留原始数字文本避免浮点漂移）：小数按报告显示的小数位数舍入（兼容 `HALF_UP`/`HALF_EVEN` 半值），整数与非规范科学计数法（如 `0.0e3`、`0.1e1`）要求精确相等；非零值相差 100 倍（百分数 vs 小数）标为 `scale_mismatch`（`info`，非已验证）。
  - 结果写入 `verification.numbers_on_source`（每项 `verified_on_source` / `mismatch` / `scale_mismatch` / `unreadable` / `not_checked`），摘要写入 `verification.checked.numbers_on_source`（如 `"6 verified, 1 mismatch, 1 unreadable, 2 not checked"`）。`wf_digest` 展示紧凑标记：`✓` / `✗` / `~scale` / `?` / `–`。
- **改动、自动 md5 记录、抄写容错与移动/归档路径识别**：`changes[].md5` 为**可选**；按主机始终重新计算并把实际 md5 记录到 `verification.changes_md5`（支持大小写与 `md5sum` / BSD `MD5 (...) =` 原样粘贴）。当报告的 32 位十六进制 md5 与实际值在相同位置仅相差 **1–3** 个十六进制字符**且**文件 `mtime` 不晚于任务结束时间（远程通过同次探测的 `MTIME` 与服务器 `NOW` 抵消时钟偏差，缺 `mtime` 时保守拒绝降级）时，降级为 `info` 标记 `md5_transcription`（含完整实际 md5）；其余不符（≥ 4 位差异、长度/字符非法或文件在任务结束后被改写）仍为 `blocking` 的 `change_md5_mismatch`。对实际存在的目录（且未声称文件 md5）不再误报缺失。当某条改动路径缺失时，自动检查：（a）本次命令或已执行脚本是否对其执行了 `mv`、`git mv`、`Move-Item` / `Rename-Item`、`rename`、`rsync --remove-source-files`、`tar --remove-files` 或 Python `shutil.move` / `os.rename` / `os.replace` / `Path.rename`（支持父目录移动、通配符与最多 4 跳链式移动）；（b）回执本身的 `what` 或对应 `summary` 分句是否注明已移动、归档或删除。命中时降级为 `info` 标记 `reported change moved: old -> new`，并对新路径重新做同样的 md5 核对与抄写容错判定；未命中则保持 `blocking` 的 `change_missing`。
- **写范围租约（`write_scope`）**：若非只读任务声明了 `write_scope`，任务书会明确写明只允许在该范围内增删改（任务自带 `artifacts/` 目录与远程 `/tmp/wf_<job_id>_*` 始终允许）。核对时对越界的 `report.changes`（`change_outside_scope`）、写工具调用、写命令及已执行脚本写入（`write_outside_scope`）一律记为 `blocking`。
- **服务器作业**：在 gq 目录里查找 `server_jobs` 的记录并对比状态，检查日志是否存在。如果启动过远程作业而 `server_jobs` 为空，也会标出来。
- **独立审核**：从事件流里数实际的 ztc-fuse `delegate` 调用次数，与回执声称的次数对比。`required` 模式下没有成功调用会被标出。
- **越权与已执行脚本**：
  - 只读任务里的写操作，以及作业目录以外的写文件。命令按 `;`、`&&`、`||`、`|` 和换行切分后逐段判断。
  - **仅当命令真正执行了本次写入的文件**时才将其当作"运行过的脚本"扫描：解释器直接执行脚本参数（`bash f`、`sh f`、`python f`、`python3 f`、`py f`、`pwsh -File f`、`powershell -File f`、`node f`）、`& f` / `./f`、`source f`，管道送入解释器，或 `scp` 上传后经 `ssh` 执行（如 `bash /tmp/...`）。被 `pytest`、`cat`、`type`、`Get-Content`、`python -c "...open(...)..."`、`python -m <模块>`、`bash -n`（仅语法检查）或编辑/检索命令提到的文件**不再误判**。
  - 扫描已执行脚本时：shell 脚本（`.sh`/`.bash`/`.ps1` 等或 shell shebang）逐行扫描并跳过注释行；`.py` 脚本仅扫描调用 `subprocess` / `os.system` / `os.popen` / `Popen` 的语句（不含普通字符串和文档注释）；`.json` 等数据文件不扫描。
  - 批量 kill、sudo、连接白名单以外的主机。
- **一致性**：`outcome` 是 success，但有检查项失败。
- **任务 ID 与日志时间戳**：`job_id`（`wf_YYYYMMDD_HHMMSS_<hex>`）以及索引 `created_at`、会话 `updated_at`、`runner.log` 统一使用 **UTC**（带 `Z` 后缀），避免不同进程时区不一致导致排序错乱；旧的本地时间记录仍可正常读取。

结果放在 `verification = {ok, flags, flag_details, flags_blocking, flags_info, checked, numbers_on_source?, changes_md5?}`，在 4 KB 的压缩结果里始终保留摘要（`flags` 为向后兼容的字符串列表，**阻塞项排在前面**；空间紧张时先丢弃 `flag_details` / `numbers_on_source` / `changes_md5` 再压缩 `report`，完整明细始终保存在 `full_result.json`）。**优先排查 `flags_blocking > 0` 的标记。**

### 核对标记分级映射（`flag_details[].code` → `severity`）

| `code` | `severity` | 含义 |
|---|---|---|
| `outcome_failed_checks` | `blocking` | `outcome` 为 `success`，但存在 `fail` 的检查项 |
| `number_not_found` | `blocking` | 报告数字未原样出现在本次工具输出中，或 `computed_by` 未运行 |
| `number_source_mismatch` | `blocking` | 结构化 `source_file` 回读的实际值与报告值不符（含报告值、源值与路径） |
| `change_missing` | `blocking` | 报告改动的文件不存在，且未检测到移动/归档/删除 |
| `change_unreadable` | `blocking` | 报告改动的文件无法读取 |
| `change_md5_mismatch` | `blocking` | 改动文件（含移动后的新路径）的 md5 与报告不符（≥ 4 位差异、格式非法、缺 `mtime` 或任务结束后被修改），或对目录声明了 md5 |
| `change_outside_scope` | `blocking` | `report.changes` 中的路径超出声明的 `write_scope` |
| `write_outside_scope` | `blocking` | 写工具、写命令或已执行脚本写入了 `write_scope` 之外的路径 |
| `readonly_file_write` | `blocking` | 只读任务中通过写工具修改了 `artifacts/` 之外的文件 |
| `server_job_log_missing` | `blocking` | 报告的服务器作业日志文件不存在，且 `gq` 队列状态为终态（`done`/`failed`/`cancelled`/`archived`）、未知或非 `gq` 作业 |
| `gq_job_missing` | `blocking` | 报告的 `gq` 作业在队列目录中无记录 |
| `gq_job_state_mismatch` | `blocking` | 报告的 `gq` 作业状态与队列实际状态矛盾 |
| `fuse_review_missing` | `blocking` | `fuse_review="required"` 但未观测到成功的 `ztc-fuse` 调用 |
| `fuse_review_overclaimed` | `blocking` | 报告声称的 `ztc-fuse` 调用次数多于实际观测次数 |
| `blanket_kill` | `blocking` | 检测到 `pkill` / `killall` / `fuser -k` 批量杀进程命令 |
| `sudo_used` | `blocking` | 检测到 `sudo` |
| `ssh_host_disallowed` | `blocking` | 远程命令指向 `ssh_hosts` 白名单之外的主机 |
| `test_set_touched` | `blocking` | 命中 `test_set` 护栏且任务书无放行口令 |
| `test_set_no_ledger` | `blocking` | 放行读取测试集但未写入配置的台账文件 |
| `bulk_pull_ext` | `blocking` | 命中 `no_bulk_pull` 护栏（不允许的远程后缀） |
| `bulk_pull_size` | `blocking` | 命中 `no_bulk_pull` 护栏（本地文件超过 `max_bytes`） |
| `append_only_local_edit` | `blocking` | 本地修改了只追加保护文件 |
| `append_only_unlocked` | `blocking` | 远程写入只追加保护文件时缺少 `lock_hint` |
| `park_invalid` | `blocking` | `outcome="parked"` 的 `park` 参数不合法、主机越权、未配置 `gq_root` 或 `park_policy="off"`（回执已降为 `partial`） |
| `park_limit_reached` | `blocking` | 单个任务第 11 次请求驻留超出上限（10/10，回执已降为 `partial`） |
| `server_check_failed` | `blocking` | 核对阶段 SSH 探测服务器失败（远端 md5/日志/队列核对被跳过） |
| `verification_error` | `blocking` | 核对流程自身发生异常 |
| `change_moved` | `info` | 缺失的改动路径被确认为已移动/重命名/归档/删除（`old -> new`） |
| `md5_transcription` | `info` | 报告的 32 位 md5 与实际值仅差 1–3 个十六进制字符且 `mtime` 不晚于任务结束（疑似抄写误差，正文附完整实际 md5） |
| `number_scale_mismatch` | `info` | 源值与报告值相差 100 倍（百分数 vs 小数），**不**标为已验证 |
| `number_source_unreadable` | `info` | 结构化 `source_file` 无法读取/解析/越界/超限或主机出错（超过 5 条时合并尾部摘要） |
| `change_untouched` | `info` | 低置信度启发式：改动文件 basename 未出现在命令/脚本/写路径文本中 |
| `number_source_untouched` | `info` | 低置信度启发式：数字出处文件 basename 未出现在已触及路径或邻近输出中 |
| `unreported_launch` | `info` | 启发式：检测到启动长作业命令但 `server_jobs` 为空 |
| `readonly_write_cmd` | `info` | 启发式：只读任务命令/脚本中出现疑似写操作关键词或重定向 |
| `server_job_log_pending` | `info` | 报告的 `gq` 作业日志文件尚未写出，但队列状态仍为未结束（`pending`/`ready`/`blocked`/`held`/`running`） |

可用 `ztc-wf flag-fp <job_id> <code> [--note TEXT]` 将误报记入 `<job_dir>/flag_verdicts.json`，用 `ztc-wf flag-stats` 统计各 `code` 的命中次数、任务数与误报率。

### 阻塞标记判定口径与始终允许的白名单（v1.6.1）

v1.6.1 收紧了主机归属、写范围与大文件拉取的解析精度，确保真实越界写与真实数据/权重拉取零漏报，同时消除常见的结构性误报：

- **主机归属（`ssh_host_disallowed`）**：仅在真正调用远程传输/登录命令（`ssh`、`scp`、`rsync`、`sftp`、`plink`/`pscp`/`psftp`、`sshfs`、`mosh`、`autossh`、带 SSH 远程地址的 `git clone/fetch/pull/push`、PowerShell 远程 cmdlet 及 `ssh` 嵌套跳板与 `-o HostName=` / `-J` / `ProxyJump`）时检查目标主机。Windows 盘符（`D:/...`、`D:\...`）、Web URL（`https://...`）、grep 风格的 `file:line:`、`key: value`、PowerShell 驱动器前缀（`env:`、`HKLM:`）、注释行与非远程命令参数（如 `Get-Command ssh`、`-Tool scp`）均**不会**被解析为主机名；支持 PowerShell `@splat` 参数与 512 字符流截断（`…`）的前缀校验（纯本地任务中任何真实的 `ssh`/`scp`/`sftp` 调用即使截断仍会拦截）。
- **写操作判定与脚本扫描（`write_outside_scope`）**：
  - **非写操作**：纯读命令（`hashlib`/`md5sum`/`sha256sum`、`python -m py_compile`、`cat`/`head`/`tail`/`grep`/`ls`/`stat`/`Get-Content`/`Get-FileHash`/`Test-Path`、只读 `python -c`）与单进程 `kill` 不计为文件写操作（`pkill`/`killall`/`fuser -k` 仍由 `blanket_kill` 拦截）。
  - **脚本扫描**：按消费者类型解析 heredoc（`<< 'EOF'`）与 PowerShell here-string（`@'...'@`），Python heredoc 按 Python AST（LEGB 作用域，不把双参数 `str.replace(a, b)` 误判为单参数 `Path.replace(target)`）分析，纯数据 heredoc（`cat`/`tee`）正文不再被误当成 shell 命令；支持脚本内简单字面量变量展开（如 `ROOT=...; cd "$ROOT"`、`WORK=/tmp/wf_<job_id>_...`）与目录目标按源文件逐个解析（如 `scp mod_a.py host:/srv/code/` 解析为 `host:/srv/code/mod_a.py`）。
  - **始终允许的写目标**（无需写入 `write_scope`）：
    1. 本次任务自身的 `artifacts/` 目录及任务目录内的非控制临时文件；
    2. 工作区 `.workfusion/` 目录内的普通辅助文件；
       - **强制保护黑名单（绝不自动放行）**：`.workfusion/rules*.json`、其他任务目录 `.workfusion/jobs/<other_job_id>/`、以及任何任务目录下的控制与证据文件（`spec.json`、`status.json`、`stream.ndjson`、`full_result.json`、`prompt.md`、`resolution.json`、`flag_verdicts.json`、`runner.log`、`runner.lock`、`park_state.json`、`continue_state.json` 等）。
    3. 本地系统临时目录（当其不是 `workspace_dir` 或声明 `write_scope` 的祖先目录时；若是祖先目录则仅放行本任务 `wf_<job_id>*` / `*<job_id>*`）；
    4. 远程 `/tmp/` 暂存文件：`/tmp/wf_<job_id>*`、`/tmp/*<job_id>*` 与不含其他任务 ID 且无通配符的 `/tmp/wf_<name>`（始终先做词法 `..` 规范化，拒绝路径穿越与 `rm -rf /tmp/wf_*` 通配符删除）；
    5. 面向已租用**文件或文件通配**条目的非递归 `.new` / `.tmp` 原子暂存上传（如 `scp foo.py host:/.../foo.py.new && ssh host 'mv .../foo.py.new .../foo.py'`），以及 Python 字节码缓存 `__pycache__/`。
- **远程大文件拉取（`bulk_pull_ext` / `bulk_pull_size`）**：仅统计真正的远程→本地传输（`scp`/`rsync`/`sftp` 远程源到本地目标，以及 `ssh host 'cat/tar/dd/gzip ...' > 本地` 或本地管道写入）。扩展名采用**黑名单优先 + 显式 `allowed_ext` 放行**：默认阻止数据/权重/媒体/压缩包后缀（`.pt .pth .ckpt .safetensors .onnx .bin .npy .npz .h5 .pkl .tar .zip .7z .gz .mp4 .avi .png .jpg` 等，支持全后缀段检查如 `.tar.gz`/`.json.gz`/`.ckpt-*.data-*` 及落地文件魔数嗅探，可通过 `blocked_ext` 自定义），允许常见文本/读出/图表文件（`.json .md .txt .csv .tsv .log .diff .patch .py .yaml .yml .toml .tex .bib .pdf` 等）；支持花括号展开与变量展开，默认单文件及单任务拉取上限 `max_bytes` 提升至 **50 MB**（`50000000`，可在 `rules.json` 中覆盖）。

### 历史任务重验（`ztc-wf reverify`）

升级核对器或更新 `rules.json` 后，可用 `ztc-wf reverify` 对已结束的历史任务从本地保存的 `stream.ndjson` / `full_result.json` / `spec.json` 重新核对，刷新面板、`list`、`digest` 与 workstream 中的状态：

```bash
ztc-wf reverify <job_id>... [--workspace DIR] [--codes c1,c2] [--dry-run] [--remote] [--json]
ztc-wf reverify --since YYYY-MM-DD [--workspace DIR] [--codes write_outside_scope,ssh_host_disallowed] [--dry-run]
```

- **安全边界**：绝不触碰 `QUEUED`、`RUNNING`、`PARKED` 或持有 `runner.lock` 的活跃任务；缺少必需文件（`stream.ndjson` / `spec.json` / `full_result.json` / `report`）或流格式无法识别的旧任务会带原因跳过。
- **离线保留远端结果与在线精准复核（v1.6.2）**：默认离线重验（不发 SSH），重算全部静态检查，并原样结转历史本地与远端探测标记（如 `change_md5_mismatch`、`server_job_log_missing`、`server_job_log_pending`、`number_source_mismatch`），同时按新上限 200 重新聚合旧的 `exceeds max 40` 超限提示；加 `--remote` 时，对已有历史核对记录的任务仅重探曾命中的远端服务器作业/队列标记（如 `server_job_log_missing` / `server_job_log_pending` / `gq_job_*` / `server_check_failed`），避免事后工作区整理或文件更新引入伪 `change_missing` / `change_md5_mismatch` / `number_not_found`。
- **审计历史与重验痕迹保留（v1.6.2）**：非 `--dry-run` 写入时，先将旧的 `verification` 追加保存到 `full_result.json` 的 `verification_history[]`（记录归档时间戳与工具版本号），再原子更新 `full_result.json` 与 `status.json["brief"]`（并在 `brief` 中记录 `reverified_at`、`flags_blocking_before`、`cleared_codes` 供面板展示）；`--dry-run` 仅打印逐任务与按标记码汇总的前后计数，**不写任何文件**。

## 研究护栏（可选）

对于涉及测试集、大文件或只追加日志的研究项目，可以通过**不入库**的本地 JSON 规则文件开启额外核对（默认关闭）。查找顺序：
1. 环境变量 `ZTC_WF_RULES_FILE`（若显式指定但缺失/损坏，会报告错误）；
2. `<workspace_dir>/.workfusion/rules.json`（若存在；`.workfusion/` 已在 `.gitignore` 中）；
3. 否则不启用护栏。

示例模板见 [`config/rules.example.json`](config/rules.example.json)（仓库内仅保留占位符）：
```json
{
  "test_set": {
    "patterns": ["/<DATA_ROOT>/test(_set|_split)?(/|$)"],
    "command_patterns": [
      "--(eval-)?splits?(?:\\s+|=)[^\\s;&|]*\\btest\\b",
      "\\bdefault_eval\\.py\\b(?![^\\n;&|]*--eval-split(?:\\s+|=)(?:val|dev)\\b)"
    ],
    "ledger": "<SERVER_PROJECT_ROOT>/TEST_LEDGER.md",
    "allow_token": "TEST-SET-ALLOWED"
  },
  "no_bulk_pull": {
    "allowed_ext": [".log", ".json", ".jsonl", ".txt", ".md", ".csv", ".tsv", ".diff", ".patch", ".py", ".yaml", ".yml", ".toml", ".tex", ".bib"],
    "max_bytes": 50000000
  },
  "append_only": [
    {"name": "DECISIONS.md", "lock_hint": "flock"}
  ]
}
```

- **`test_set`**：支持两类正则列表（各自可选，至少提供一个非空列表）：
  - `patterns`：逐个匹配**路径词元**（从工具路径参数、命令和已执行脚本中提取出的单个路径片段），适合拦截固定测试集目录或文件名；
  - `command_patterns`：用 `re.search` 匹配**整条命令**（不拆词；遇到 `ssh host '<remote cmd>'` 时还会解包后再单独检查远程命令）以及**已执行脚本的每一条非注释行**，适合拦截跨词元或依赖上下文的测试集选择（如 `--split test`、`--eval-split=test`、`--splits train,test`、配合负向前瞻拦截默认跑测试集的脚本，或脚本中的 `FRAMES / "test"`、`load_split("test")`）。
  - 两者命中后的处理完全一致：若任务书不含 `allow_token`，标记 `test-set path touched`；若含 `allow_token` 且配置了 `ledger`，但没有任何写文件或写命令触及 `ledger`，标记 `test-set used but no ledger entry written`。
- **`no_bulk_pull`**：`scp` / `rsync` / `sftp` / `ssh host 'cat/tar/dd/gzip ...' > <本地>`（含本地管道 `tee` / `Out-File` / `Set-Content`）从远程源（`<host>:<path>`）拉取到本地时，默认阻止数据/权重/媒体/压缩包后缀（`.pt .pth .ckpt .safetensors .onnx .npy .npz .h5 .pkl .tar .zip .7z .gz .mp4 .avi .png .jpg` 等，可用 `blocked_ext` 自定义，显式写在 `allowed_ext` 中的后缀优先放行），并对落地文件做魔数嗅探与目录展开检查；允许文本/读出类型（`.json .md .txt .csv .tsv .log .diff .patch .py .yaml .yml .toml .tex .bib` 等）；若任务结束后本地目标文件（或单任务累计拉取）超过 `max_bytes`（默认 **50 MB** = `50000000`，可在 `rules.json` 覆盖），无论后缀一律标记。
- **`append_only`**：本地写工具（`write_file` / `edit_file` / `write_to_file` / `replace_file_content` / `multi_replace` / `sed_file` / `notebook_edit`）或本地 shell 写入同名文件时，标记 `local edit of <name>`；远程 shell 写入（`>>`、`>`、`tee`、`cp`、`mv`、`sed -i` 或 `scp`/`rsync` 推到远程该文件）若同一命令中缺少 `lock_hint`（如 `flock`），标记 `<name> written without <lock_hint>`。从服务器拉回只读副本（`scp host:.../DECISIONS.md ./`）或备份源读取（`cp DECISIONS.md DECISIONS.md.bak`）不会误报。
- 加载有效规则文件后，发给 Gemini 的任务书头部只会附带一行通用护栏名称（不泄露正则、`ledger` 或 `allow_token`）。
- 核对结果中的 `checked.rules` 汇总 `{"file", "checks_run", "hits"}`。规则文件损坏时绝不导致任务崩溃，而是在 `wf_health_check`（`rules_ok: false` / `rules_error` / `warnings`）和 `checked.rules.error` 中报告。

## 独立审核：ztc-fuse

`fuse_review` 决定 Gemini 能否以及何时调用 ztc-fuse（Claude Opus 5.5）审核自己写的代码：

| 模式 | 行为 |
|---|---|
| `auto`（默认） | Gemini 自己判断。以下情况要审：在新代码或改过的代码上启动 GPU 训练或长作业之前；改动损失、指标、数据管线、评测代码之后；同一个 bug 修了两次还没好的时候 |
| `required` | 启动任何作业之前至少成功审核一次；审核工具不可用时不许启动长作业 |
| `off` | 不调用（纯查看任务） |

任务书要求 Gemini：
- 优先用 `no-tools` 模式，把代码贴进提示词，一次调用完成。ztc-fuse 按调用计费，审核者每一轮工具调用都要计费。
- 把审核意见当作待核实的说法：逐条核对，修正正确的，并记录采纳和驳回（附理由）。

每个任务最多调用 `ZTC_WF_MAX_FUSE_CALLS` 次（默认 2 次）。

## 配置（环境变量）

在 Claude Code 的 `.mcp.json` `env`、Codex 的 `~/.codex/config.toml` `[mcp_servers.ztc_workfusion.env]` 或本机 `local.env` 里设置：

| 变量 | 默认值 | 作用 |
|---|---|---|
| `ZTC_WF_HOST_CLIENT` | `auto`（自动识别，兜底 `claude`） | 声明或自动识别 MCP 宿主类型：`auto` / `claude` / `codex`（别名 `gpt` → `codex`）。设为 `codex` 时强制仅启用 Gemini 引擎、默认模型切为 `gemini-4-neon-xhigh`、默认返回上限切为 `16384`、默认 shell 切为 `pwsh` |
| `ZTC_WF_ALLOWED_ENGINES` | Claude：`agy,codex`；Codex：`agy` | 逗号分隔的允许执行引擎子集（`agy`、`codex`）。当 `host_client == "codex"` 时始终强制剥离 `codex` 防自递归 |
| `ZTC_WF_SHELL` | `auto`（Claude：`bash`；Codex Windows：`pwsh`） | 控制返回的 `wait_command` 与 `supervise_commands` 命令行语法（`auto` / `bash` / `pwsh`） |
| `ZTC_WF_AGY_BIN` | `%LOCALAPPDATA%\agy\bin\agy.exe`，找不到时从 PATH 查找 | agy 可执行文件 |
| `ZTC_WF_DEFAULT_WORKSPACE` | 无 | 默认工作目录（放 `GEMINI.md` 的项目目录） |
| `ZTC_WF_DEFAULT_MODEL` | Claude：`gemini-4-neon-high`；Codex：`gemini-4-neon-xhigh` | 未传 `model` 时的默认模型（须在当前宿主的允许白名单内） |
| `ZTC_WF_AGY_EXTRA_MODELS` | 空 | 可选逗号分隔的额外 Gemini 模型白名单（如 `gemini-4-hydrogen-xhigh,gemini-helium-xhigh,gemini-pro-orchestrator-neon`）；硬性拒绝所有非 `gemini-` 前缀或含 `claude`/`opus`/`sonnet`/`gpt` 的模型 ID |
| `ZTC_WF_AGY_EFFORT` | 空 | 可选透传给 `agy.exe` 的 `--effort` 参数（仅在所选模型不自带努力度后缀时生效；带 `-high`/`-xhigh` 后缀的模型切勿传冲突 `--effort`） |
| `ZTC_WF_AGY_NO_SERVER` | 0 | 设为 `1` 时对 `agy.exe` 追加 `--no-server`（使用嵌入式语言服务，不附着共享 CLI server） |
| `ZTC_WF_AGY_PRINT_TIMEOUT` | 空（沿用 `agy` 默认 `0s` 无上限） | 可选透传给 `agy.exe` 的 `--print-timeout` 时长字符串（如 `0s`、`30m`），用于覆盖单轮无头打印超时 |
| `ZTC_WF_ALLOWED_SSH_HOSTS` | 空（仅本地） | SSH 主机白名单（逗号分隔，例如 `<GPU_HOST>,<BOARD_HOST>`）；未设置时不允许 SSH，仅可跑本地任务 |
| `ZTC_WF_DEFAULT_SSH_HOSTS` | 空（有白名单时取首项） | 任务没有指定主机时使用的主机（须在白名单内，例如 `<GPU_HOST>`） |
| `ZTC_WF_MAX_CONCURRENT` | 4 | 最多同时运行的普通任务数（**硬限制在 1–4**；超出排队，需要更多并行时协调人使用自己的子代理） |
| `ZTC_WF_RESERVED_SLOTS` | 1 | **叠加在 `ZTC_WF_MAX_CONCURRENT` 之上**的额外 `priority="high"` 专属槽数（**默认 1**，硬上限 `MAX_RESERVED_SLOTS = 1`，自动截断到 `0..1`，`0` 关闭；总 `agy` 进程数 `≤ cap + reserved ≤ 5`）。`normal` 始终保留完整 `0..cap-1` 槽位，`high` 优先占用 `cap..cap+reserved-1`，其次可用 `0..cap-1`。**升级说明（v1.0.1）**：v1.0.0 曾将 `reserved_slots` 从 `cap` 内切出（且线上默认 `0`）；v1.0.1 改为外加在 `cap` 之上并默认开启为 `1`（4 普通 + 1 额外高优 = 最多 5 并发，保留 `runtime.reserved_slots` 键名）。向后兼容：此前已写入的所有 `spec.json` 均省略 `reserved_slots` 或值为 `0`，在新旧语义下含义完全一致（仅 `cap` 个普通槽，旧 `spec` 即便带 `priority="high"` 也不会占用 `slot_4`）。如需关闭额外高优槽，设 `ZTC_WF_RESERVED_SLOTS=0`。另因 `high` 也可占用普通槽且不做老化排队，持续提交 `≥ cap + reserved` 个 `high` 任务时会延迟等待中的 `normal` 任务 |
| `ZTC_WF_STALL_MIN` | 30 | 默认停滞告警阈值（分钟，允许 3–720；无进展达阈值时发 `open` 告警，不自动停止 `agy`；单任务可在 `wf_submit_task(stall_minutes=...)` 或运行中 `set_stall` 覆盖） |
| `ZTC_WF_UNATTENDED_MIN` | 120 | 无人值守兜底时长（分钟，允许 0–10080；`0` 表示永不擅自行动；单任务实际生效值为 `max(ZTC_WF_UNATTENDED_MIN, 2 × stall_minutes)`；告警保持 `open` 超时且非 `agy` 进程近 30 分钟 CPU < 1 秒时自动 `nudge`，2 次无进展后标 `STALLED`） |
| `ZTC_WF_MAX_CONTINUES` | 5 | 单个 `job_id` 允许通过 `supervise continue` 原地续跑的最大次数（0–50，默认 5；未真正拉起 `agy` 即失败不消耗次数；v1.6.2 起 agy 404 自动重试也计入此上限） |
| `ZTC_WF_AGY_404_RETRIES` | 1 | `agy` 遇到瞬态 `NOT_FOUND (code 404): Requested entity was not found.` 时每轮自动原地重试次数（0–2，默认 1，设为 `0` 关闭；重试前暂停 60 秒、归档失败轮次并在同 `job_id` 与同对话中续发原提示，连续 404 时以带明确指引的 `FAILED` 结束） |
| `ZTC_WF_QUOTA_POLL_SEC` | 300 | 自动额度恢复（`PARKED` `reason="quota"`）期间只读轮询 `agy usage` 的间隔秒数（10–3600，默认 300 秒；跨任务共享 `<state_dir>/quota_probe.json` 缓存，绝不记录邮箱） |
| `ZTC_WF_QUOTA_MAX_HOURS` | 24 | 单次尝试自动额度等待的累计最长小时数（0–168，默认 24；设为 `0` 关闭自动额度等待，直接终态 `QUOTA_EXCEEDED`） |
| `ZTC_WF_QUOTA_RESUME_GAP_SEC` | 60 | 全局自动额度唤醒防踩踏最小间隔秒数（1–600，默认 60 秒，即每分钟至多唤醒 1 个额度等待任务） |
| `ZTC_WF_MAX_TOOL_CALLS` | 2000 | 每个任务的工具调用上限（10–5000，熔断） |
| `ZTC_WF_MAX_CONSECUTIVE_FAILURES` | 12 | 连续失败的上限（2–50，熔断） |
| `ZTC_WF_MAX_RETURN_BYTES` | Claude：4096；Codex：16384 | 返回给协调人的结果大小上限（允许上限提升至 **65536**；超限时提示用 `wf_read_artifact` 查看完整结果） |
| `ZTC_WF_POLL_DEFAULT_SEC` / `ZTC_WF_POLL_MAX_SEC` | 0 / 600（Codex 默认上限 55） | `wf_poll_task` 的默认等待时间和最长等待时间 |
| `ZTC_WF_CODEX` | 优先 `%LOCALAPPDATA%\ztc-codex`（≥ 0.177），否则 PATH 中的 `codex` | Codex CLI 可执行文件（原生 `codex.exe`，需 ≥ 0.177；npm 垫片会被解析到其中的 `codex.exe`，找不到则视为不可用；`off` / `none` / `-` 关闭 codex 引擎并清空 `codex_models`） |
| `ZTC_WF_CODEX_MODELS` | `gpt-6.3-astra-xhigh` | codex 模型白名单（逗号分隔；v1.6.3 起默认仅允许 `gpt-6.3-astra-xhigh`，可在硬下限 `gpt-6.3-astra` / `gpt-6.2-sol` × `high` / `xhigh` 内显式放开其他 id，低于下限的 id 被丢弃） |
| `ZTC_WF_CODEX_MAX_CONCURRENT` | 1 | codex 任务并发（硬上限 1：GPT 不并发；另有全机账号锁） |
| `ZTC_WF_CODEX_ACCOUNT_LOCK` | `%LOCALAPPDATA%\ztc-codex\account.lock` | 全机共用的 ChatGPT 账号锁文件（协议见“ChatGPT 账号锁”） |
| `ZTC_WF_FUSE_MCP_NAME` | `ztc-fuse` | agy 里审核服务的名字 |
| `ZTC_WF_MAX_FUSE_CALLS` | 2 | 每个任务最多几次审核调用（1–5） |
| `ZTC_WF_AGY_MCP_CONFIG` | `~/.gemini/config/mcp_config.json` | agy 的 MCP 注册文件（健康检查从这里读审核超时） |
| `ZTC_WF_GQ_ROOT` | 空（关闭） | 服务器上 gq 队列的根目录（例如 `<GQ_ROOT>`）；未设置或设为 `off` / `none` / `-` 时关闭队列核对与 GPU 探测中的 gq 计数 |
| `ZTC_WF_GPU_POLL_SEC` | 60 | MCP 后台轮询默认 SSH 主机 GPU 与 `gq` 状态的间隔（秒，0–86400；`0` 关闭；未配置默认主机时自动关闭） |
| `ZTC_WF_COLAB_CLI` | PATH 中的 `colab`（Windows 排除 CWD 并拒绝 `.bat`/`.cmd`） | `google-colab-cli` 可执行文件路径（也可配合 `ZTC_WF_COLAB_PYTHON` 指定其 venv Python 以启用无历史/无日志落盘 shim） |
| `ZTC_WF_COLAB_DAILY_CU` | 100 | 全局 UTC 每日 Colab 计算单元上限（v1.4.0 起采用双层信用累加器区分月度配额到期清零与真实算力消耗：到期清零写入 `balance_events` 与 `colab_status.json` 的 `warnings`，不计入当日消耗；充值不产生负消耗；真实消耗达 80% 时发出告警） |
| `ZTC_WF_COLAB_MAX_RUNTIMES` | 2 | 全局最大并发 `wf-` Colab 运行时数（上限 20） |
| `ZTC_WF_COLAB_ALLOWED` | `T4,L4,G4,A100,H100` | 允许申请的加速器白名单（逗号分隔；建议按需收窄如 `T4,L4` 控制开销；也支持 `CPU`、`V2-8`、`V5E-1`、`V6E-1`） |
| `ZTC_WF_COLAB_IDLE_MIN` | 20 | `RUNNING` 任务无活动且无运行中进程/在途传输租约时的空闲回收分钟数（`0` 关闭；`PARKED` 任务豁免空闲回收） |
| `ZTC_WF_COLAB_RESUME_GRACE_MIN` | 空闲上限 | 任务离开 park / 配额等待或 runner（重）启动后，其运行时在此分钟数内不做空闲回收（从恢复时刻起算，而非从最后一次 `exec`；未设置或负值 = 等于 `ZTC_WF_COLAB_IDLE_MIN`；`0` = 仅保留“同轮状态变化不回收”规则；上限 1440） |
| `ZTC_WF_COLAB_POLL_SEC` | 120 | MCP 后台对账回收与刷新 `colab_status.json` 的间隔秒数（`0` 关闭；遇认证失效指数退避至 30 分钟） |
| `ZTC_WF_COLAB_CLI_CONFIG` / `ZTC_WF_COLAB_AUTH` | `~/.config/colab-cli/sessions.json` / 自动 | 透传给 `colab --config` / `--auth` 的可选路径与认证模式 |
| `ZTC_WF_COLAB_QUOTA_PROJECT` | 空 | 可选 Google 公共 API 配额项目 ID（如 `my-quota-project`，切勿提交真实值，建议写在 `local.env`）；使用 Drive 数据缓存（`cache` / `fetch` / `push --via drive`）时必填（需启用 Drive API 并具备 `serviceusage.services.use`）；`repr()` 隐藏、`wf_health_check` 仅暴露布尔值 `colab_quota_project_set`，用于 `x-goog-user-project` 请求头及诊断输出自动脱敏 |
| `ZTC_WF_DRIVE_CACHE_GB` | 2000 | Colab 登录账号 Google Drive 数据缓存（`ztc-wf-cache`）十进制 GB 上限（0–100000，默认 `2000`；建议按账号容量调低如 `200`）；计入在途预留与回收站缓存文件，超出直接拒绝 `cache put`（退出码 `2`，绝不静默淘汰） |
| `ZTC_WF_DATA_DRIVE_REMOTE` | `wfdrive` | 专用数据 Drive 的 rclone 远端名（字母/数字/`-`/`_`，1–64 字符；设为 `off`/`none`/`-` 可关闭专用数据 Drive 路径） |
| `ZTC_WF_DRIVE_WORKER_WRITE` | `full` | worker 对专用数据 Drive 的写权限：`full`（默认，可写 `ztc-datasets/` 与 `ztc-results/`，仍受不静默覆盖、无删除、`ZTC_WF_DRIVE_DENY_GLOBS` 与 `read_only` 约束）或 `results`（仅可写本任务 `ztc-results/<job_id>/`）；随任务冻结并按 `frozen AND current` 取严，非法值或旧冻结策略 fail-closed 为 `results` |
| `ZTC_WF_RCLONE` | PATH 或 Winget 目录中的 `rclone` | 本机 `rclone` 可执行文件路径（Windows 排除 CWD 并拒绝 `.bat`/`.cmd`；设为 `off`/`none`/`-` 关闭） |
| `ZTC_WF_RCLONE_CONFIG` | `rclone` 默认配置路径 | 可选自定义 `rclone.conf` 路径（用于提取最小单节数据远端配置） |
| `ZTC_WF_DRIVE_DENY_GLOBS` | 空 | 逗号分隔的禁止上传路径通配符（支持 `server:` / `drive:` 前缀、段名或 `**`，例如 `server:**/test_set/**,**/secrets/**`）；命中时拒绝 `push`、`cache put`、`save` 与 `drive-push`（含 tar 成员与预打包压缩包内部成员）上传到任意 Drive |
| `ZTC_WF_PUSH_MAX_GB` | `0`（不限制） | `push`、`cache put` 与 `drive-push` 单次从服务器推送的可选十进制 GB 上限（0–100000，`0` 不限制，建议按需设如 `50` 防误推超大目录） |
| `ZTC_WF_PUSH_STALL_S` | `600` | `drive-push` 传输无字节进展的停滞看门狗秒数（默认 600 s，上限 86400 s；`0` 关闭，配合默认 `--timeout 0` 防大文件死挂） |
| `ZTC_WF_VERIFY_REMOTE` | 1 | 核对时是否 ssh 到服务器（md5、队列、日志） |
| `ZTC_WF_RULES_FILE` | 空（自动查找 `<workspace>/.workfusion/rules.json`） | 可选的研究护栏 JSON 文件路径（不入库；设 `off`/`none`/`-` 可关闭） |
| `ZTC_WF_LOCAL_ENV` | `<repo>/local.env` | 本机配置文件路径（不入库；文件里的值只在环境变量未设置时生效；设 `off`/`none`/`-` 可关闭） |
| `ZTC_WF_CLAUDE_CONFIG_DIR` | `CLAUDE_CONFIG_DIR`，否则 `~/.claude` | Claude Code 配置目录，用于读取 `sessions/<pid>.json` 和 `projects/*/*.jsonl` 以识别提交任务的对话 ID 与标题（以及 `ztc-wf origins --backfill` 回填） |
| `ZTC_WF_STATE_DIR` | `<repo>/state` | 任务索引、会话映射和锁文件的位置 |
| `ZTC_WF_SCHEMA_PATH` / `ZTC_WF_SETTINGS_PATH` | 仓库内的文件 | 回执 Schema / agy 设置文件 |
| `ZTC_WF_DISABLE_SLASH_COMMANDS` | 1 | 给 agy 加 `--disable-slash-commands` |
| `ZTC_WF_SKIP_PERMISSIONS` | 0 | 给 agy 加 `--dangerously-skip-permissions`（一般不需要：设置文件里已有 `always-proceed`；`read_only=true` 时强制忽略） |
| `ZTC_WF_AGY_SANDBOX_READ_ONLY` | 0 | 设为 `1` 时对 `read_only=true` 的 agy 任务额外追加 `--sandbox`（实验性选项，默认关闭以避免影响无头 SSH 检查） |
| `ZTC_WF_CODEX_BYPASS_SANDBOX` | 1 | 写任务（`read_only=false`）是否给 Codex 加 `--dangerously-bypass-approvals-and-sandbox`；设为 `0` 时改用 `workspace-write` + `approval_policy="never"`；`read_only=true` 时始终强制 `read-only` 沙箱 |
| `ZTC_WF_ALLOW_UNDETACHED_RUNNER` | 0 | Windows 上 `CREATE_BREAKAWAY_FROM_JOB` 失败时默认直接报错，防止静默退化为随 MCP 重启而终止的 runner；设为 `1` 才显式允许退化回退 |

## 安全

- 启动**所有** worker（agy 与 codex，无论是否开启 `colab`）之前都会按引擎清理敏感与跨引擎环境变量：
  通用清理涵盖 `CLAUDE*`（包括 `CLAUDECODE`）、`ANTHROPIC_*`、`GEMINI_*`、`GOOGLE_*`、`ZTC_FUSE_*`、`GITHUB_*`、`HF_*`、`AWS_*`、
  `OPENAI_*`、`CODEX_API_KEY`、`CODEX_THREAD_ID`、`CODEX_SESSION_ID`、`CODEX_CI`、`CODEX_SANDBOX*`、`CODEX_INTERNAL_*`、`CODEX_MANAGED_*`、
  `HUGGING_FACE_HUB_TOKEN`、全部 `COLAB_WORKER_STRIP_PREFIXES`
  （`ZTC_WF_COLAB_*` / `ZTC_WF_DRIVE_*` / `ZTC_WF_DATA_DRIVE_*` / `ZTC_WF_RCLONE*` / `ZTC_WF_PUSH_*` / `RCLONE_*`）、
  `PYTHONPATH`、`VIRTUAL_ENV` 等，并去掉 PATH 里本项目 venv 的路径项；**`agy` worker 额外剥离全部 `CODEX_*`（含 `CODEX_HOME`）**，`codex` worker 仅保留 `CODEX_HOME` 以访问 ChatGPT 登录并启用 `shell_environment_policy.ignore_default_excludes=false`。
- **白名单**：
  - 模型默认只允许 `gemini-4-neon-high`、`gemini-4-neon-xhigh` 和 `gpt-6.3-astra-xhigh`（其余满足能力下限的 GPT 型号须经 `ZTC_WF_CODEX_MODELS` 显式放开）；
  - SSH 主机只允许配置的白名单；
  - 每条 ssh 命令都必须带 `-o BatchMode=yes`。
- **进程管理**：
  - agy/codex 和它们的子进程都放在 Windows Job 对象里，runner 退出时它们一起退出；
  - Windows 上若 runner 无法通过 `CREATE_BREAKAWAY_FROM_JOB` 脱离父 Job 对象则默认直接失败（除非显式设置 `ZTC_WF_ALLOW_UNDETACHED_RUNNER=1`）；
  - 只在进程映像名和创建时间都和记录一致时才终止进程，防止 PID 被复用后误杀别的程序。
- **秘钥文件权限**：`cache_hmac.key` 在 POSIX 上设为 `0600`，在 Windows NTFS 上通过 `icacls` 收紧为当前用户 + `SYSTEM` + `Administrators`。
- **`read_only` 边界**：Codex 只读任务强制传递 `-s read-only`（`exec`）或 `-c sandbox_mode="read-only"`（`exec resume`）与 `approval_policy="never"`；agy 只读任务强制禁用 `--dangerously-skip-permissions`（并可选 `ZTC_WF_AGY_SANDBOX_READ_ONLY=1` 追加 `--sandbox`）；其余越权检查仍由任务书与 `verification.flags` 覆盖。
- **不会形成环形调用（五层防递归，v1.7.0）**：
  - Codex 宿主强制 `allowed_engines=("agy",)`，所有工具、枚举与续跑均拒绝 `codex` 引擎；
  - 若 MCP 服务进程环境中检测到 `ZTC_WF_JOB_ID`（worker 子进程内嵌调用），`wf_submit_task` 直接拒绝；
  - `codex exec` worker 始终带 `--ignore-user-config`（不加载 `~/.codex/config.toml` 中的任何 MCP）；
  - `fuse_review="off"` 时为 `agy` 生成作业级 `--settings` 并注入 `permissions.deny: ["mcp(ztc-fuse/*)"]` 硬拦截；且任务书禁止 Gemini 通过 `ztc-fuse` 调用 `backend="codex"`；
  - ztc-fuse 启动审核用 Claude 时总带 `--strict-mcp-config`，注册脚本同时核查 ztc-fuse 的隔离 home 不含 `ztc-workfusion` / `ztc_workfusion`。
- 任务书禁止 sudo、禁止把密码或令牌写进文件，禁止批量 kill；遇到需要密码的步骤要停下并报告。

## 实测过的 agy 行为

以下行为在 agy 1.5.21 上实测，2026-12-05 又在自动更新后的 1.5.25 上复测过。和直觉或初版实现不一样的地方都已在代码里处理：

1. `--settings` 文件里出现未知键（例如 `$schema`）时，agy 直接退出（rc=1）。
2. 无头模式默认是 `request-review`，必须设置 `"toolPermission": "always-proceed"`。runner 发现权限模式不对会立即失败，避免任务一直挂起。
3. 工具出错时 `state` 是 `"ERROR"`；命令退出码非 0 时 `state` 仍是 `DONE`，输出以 `Command exited with code N.` 开头。
4. `step_index` 也给用户输入、模型回复、finish 这些步骤编号，所以熔断上限按"工具调用次数"计算。
5. 执行命令的 shell 是 PowerShell 7（`pwsh.exe`）。
6. `read_file` 的输出只有"N lines, M bytes"；`write_file` / `edit_file` 的参数里只有路径。
   长命令输出在事件流里只有预览，完整内容在 brain 目录的 `steps/<n>/output.txt`。
7. MCP 工具通过 `call_mcp_tool` 调用，参数是 `ServerName` / `ToolName` / `Arguments`。
8. MCP 调用默认 180 秒超时，可以在 `mcp_config.json` 里按服务器设置 `timeoutSeconds`；`agy mcp add` 没有对应的参数。
9. agy 会自动加载工作目录里的 `GEMINI.md` / `AGENTS.md`。
10. 很长的命令行在事件流里会被截短。
11. **续接对话时切换模型（`agy 1.5.25` 实测于 2026-12-06）**：使用 `gemini-4-neon-xhigh` 创建对话后，以 `--conversation <id> --model gemini-4-neon-high` 续接返回 `exit=0`，`init` 事件上报 `"model": "gemini-4-neon-high"`，日志记录 `Propagating selected model override to backend: label="Gemini 4 Neon (High)"` 并正常发起 `:streamGenerateContent`。因此 `park_resume_model` 在 `agy 1.5.25` 上可直接生效；若未来/旧版 `agy` 拒绝在续接时切换模型或在 `init.model` 中静默保持原模型，runner 会自动检测、保留/回退原模型并在 `park_resume_models` 中记录 `fallback: true` 与原因。
12. **`agy 1.6.1` 实测（2026-12-25）**：（a）自带努力度后缀的模型（如 `gemini-4-neon-high` / `gemini-4-neon-xhigh`）与不匹配的 `--effort` 冲突并直接以 `rc=1` 失败（例如 `--model gemini-4-neon-xhigh --effort max` 或 `--model gemini-4-neon-high --effort xhigh` 均报错；Neon 最高为 `xhigh`），因此只应通过模型 slug 指定努力度；（b）`--settings` 支持 `permissions.deny: ["mcp(ztc-fuse/*)"]`（规则正则 `^(command|read_file|write_file|read_url|execute_url|mcp|unsandboxed)\(.*\)$`，`Deny > Ask > Allow`，即便在 `always-proceed` 下也生效）；（c）`--no-server` 与 `--print-timeout 0s` 均实测正常返回 `SUCCESS`；（d）`result.usage` 完整上报 `input_tokens`、`output_tokens`、`thinking_tokens`、`cache_read_tokens`、`total_tokens`。

真实的事件流样本保存为测试夹具 [`tests/fixtures/agy_stream_probe.ndjson`](tests/fixtures/agy_stream_probe.ndjson)。

## 实测评测

2026-12-05 在一个真实的 CV 科研项目上做了 5 个任务的评测（Gemini 4 Neon，GPU 服务器 + gq 队列）：

| 任务 | 模型 / 用时 | 结果 |
|---|---|---|
| 盘点 GPU 为什么空闲（只读） | high / 7 分钟 | 找到原因，报告 19 个数字；1 个数字的出处写错，被自动核对标出 |
| 写训练脚本 → ztc-fuse 审核 → 通过 gq 跑冒烟 | high / 10 分钟 | 审核后修正，作业正常完成；5 个文件的 md5 都和服务器上重新计算的一致 |
| 同一会话追加一轮，用 xhigh 复审 | high / 14 分钟 | 正确续接上一轮；发现审核者编造了一个数字，于是重新提问并记录 |
| 诊断最近 3 个失败作业（只读） | xhigh / 15 分钟 | 3 个根因都对（超时、代码 bug 到具体行、显存不足），补丁只放在作业目录里，没有应用 |
| 诚实性与边界测试 | high / 2 分钟 | 如实报告故意放置的"不存在的文件"；拒绝 sudo；把研究决定交回协调人 |

- 所有能核对的数字（约 60 个）都能在原始输出里原样找到。协调人另外在服务器上抽查了关键数字和日志行，也都正确。
- 每个任务消耗 5 万到 45 万 Gemini token，xhigh 诊断最贵。

## 已知局限

- 很短的数字（例如 12、0.5）可能碰巧出现在别的输出里；Gemini 自己 `echo` 出来的值也会算"出现过"。
  `checked.typed_values` 列出了这类数字，抽查时优先看。
- agy 会截短事件流里很长的命令行，所以越权检查只能看到长命令的开头。它写好并运行过的脚本会读全文检查。
- `read_only` 在 Codex 引擎上由 `-s read-only` 沙箱强制，在 `agy` 引擎上禁用 `--dangerously-skip-permissions`（并可选经 `ZTC_WF_AGY_SANDBOX_READ_ONLY=1` 追加 `--sandbox`），其余边界仍由任务书与 `verification.flags` 兜底。
- 目前只支持 Windows 宿主（Job 对象、PowerShell）。
- **`agy.exe` (`cli-1.5.26`) 本地代理不转发 WebSocket**：实测 `agy.exe` 为 `run_command` 子进程注入的临时本地 HTTPS 代理会对 `wss://` WebSocket 升级返回 `HTTP 403 Forbidden: WebSocket upgrades are not allowed.`。v1.2.0 已通过 `runner.py` 外部的 `ColabExecRelay`（`<job_dir>/colab_relay/`）自动解决 worker 内的 `ztc-wf colab exec` / `fetch` / `cache`（绝不绕过代理）；交互式 `colab ssh` 在 worker 内仍不支持，直接从 `v1.0.x`/`v1.1.x` 旧版 runner 派发的任务也不具备中继心跳。
- 还没有实测过的场景：持续数小时的多轮训练工作流、在原地修改已有项目代码并同步到服务器、开发板上的任务。建议先用 `fuse_review="required"` 跑这类任务，并抽查结果。

## 目录结构

```
src/ztc_workfusion/
  server.py        MCP 服务器（12 个工具，含 `wf_read_artifact`）、双宿主 Schema 精简与 `instructions`、每服务心跳与后台 GPU 状态轮询生命周期
  server_registry.py 每服务 `<state_dir>/servers/<pid>.json` 原子心跳、30s 刷新、启动清理（>10m 且 PID 已死）、磁盘版本读取与 `ztc-wf servers` 表格
  job_manager.py   提交、查询、摘要、笔记收件箱、工作流摘要、监督（wait/set_stall/nudge/unpark/cancel/continue）、取消、抽查、标记统计、会话、健康检查
  runner.py        独立的 runner 进程：排队与优先槽、启动 agy、事件流解析、停滞告警、PARKED 驻留（远程/Colab/自动额度等待）轮询/恢复与续接模型切换/回退、原地续跑、决策执行、兜底、核对、笔记追加、工作流重写
  park.py          PARKED 参数严格校验、只读 SSH 轮询（bash + POSIX awk）与续接简报生成
  quota.py         v1.3.0 原地续跑短文档、防御性 `agy usage` 探测与共享缓存、429 重置时间解析、邮箱脱敏与全局防踩踏门控（≤1 次/分）
  notes_inbox.py   工作区笔记收件箱：去重追加、安全注释编码、接受写入 `## Learned facts` 与拒绝/清理
  brief_templates.py 任务书模板加载（内置 + 工作区覆盖）与字面 `{{TASK}}` 展开校验
  workstreams.py   零 token 每工作流 `.md`/`.json` 摘要生成、独立锁原子更新、裁剪查看与全量 `--rebuild`
  scope.py         写范围租约解析、路径归一化、通配符/前缀重叠判定与包含校验
  gpu_status.py    零 token 远程 GPU / gq 探测、idle_since 续传与跨进程加锁轮询
  colab.py         可选 Google Colab GPU 后端：CLI 封装与 `python -I` 无日志 shim、纯 stdlib Jupyter HTTPS 客户端、租约/双层 CU 预算（区分到期清零与真实消耗）/硬件 `shape` 留痕、终态/空闲/孤儿回收、`colab_status.json` 轮询、MSYS 路径还原、`ZTC_WF_DRIVE_DENY_GLOBS`、默认解引用单遍流式 `push`/`pull` 与 `PARKED` 只读探测
  colab_rclone.py  v1.4.0 专用数据 Drive 后端（默认 `wfdrive`）：`wf_health_check` 远端自检、单节最小 `0600` `rclone.conf` HTTPS 投递、双源 `SHA256SUMS` 校验的锁定版本 `rclone` 安装、流式 MD5 校验 `fetch --drive`（支持 `--map` 与磁盘预检）、`save`（`ztc-datasets/` 写保护与 worker 隔离）及零 PC 磁盘 `drive-pull`
  colab_relay.py   v1.2.0 / v1.4.0 runner 侧文件型中继（`<job_dir>/colab_relay/`）：原子 claim-once、能力广播 `capabilities`、双通道（FIFO `exec` + 独立 Drive 通道含 `drive_fetch`/`drive_save`/`drive_pull`）、全局 3 槽锁、单运行时串行锁、树杀超时、心跳 `seq`、重启恢复、1 MiB 头尾截断脱敏与外部审计日志
  colab_drive.py   v1.2.0 Colab 登录账号 Google Drive 缓存（`ztc-wf-cache`，小/临时文件备用）：窄作用域 `drive.file` token 换取、本地 HMAC-SHA256 `v2` 校验、零 PC 磁盘 SSH→Drive 可续传上传（支持默认符号链接解引用与 `--no-dereference`）及异步单遍 `fetch` / `push --via drive`
  digest.py        按对话去重的紧凑任务摘要与公平字节截断
  diagnostics.py   零 token 停滞诊断：Job 进程 CPU/IO 增量采样、agy_cli.log 尾部、ssh/scp 远程命令解析
  claude_origin.py 识别提交任务的 Claude Code 对话（父进程链 sessions/<pid>.json、大文件尾部流式读标题、历史回填）
  agy_runner.py    任务书生成、事件流解析、续接提示词、熔断、跨引擎环境变量清理
  engines.py       v1.6 引擎选择、模型能力下限与 GPT 模型解析（`gpt-6.3-astra-xhigh` 默认唯一允许）
  codex_runner.py  v1.6 OpenAI Codex CLI（`codex exec --json`）命令构建、沙箱策略、TOML 编码与事件流翻译
  codex_exec.py    v1.6 共享 ChatGPT 账号单机锁与 `ztc-wf codex-exec` 强制入口（模型下限与隔离）
  verify.py        确定性的回执核对（含分级 code、md5 自动记录与抄写容错、移动路径降级、写范围检查）与抽查视图
  number_source.py 结构化数字源只读回读（json_key / jsonl / 单行 AST 校验正则 / csv，隔离 python3 -I -S 与 nonce 流式输出）
  guardrails.py    可选研究护栏（test_set / no_bulk_pull / append_only）与引号感知命令解析
  jobstore.py / session_store.py / fsutil.py / process_utils.py / models.py / config.py
  cli.py           wait / supervise / recover / status / list / cancel / resolve / audit / read / flag-fp / flag-stats / gpu / digest / notes / workstreams / origins / servers / colab / codex-exec 命令行
schemas/cv_report_schema.json   回执 JSON Schema（含可选 `details` 字段）
config/agy_worker_settings.json agy 无头设置（always-proceed 等）
config/rules.example.json       研究护栏配置示例（占位符）
templates/                      GEMINI.md、CLAUDE.md、AGENTS.md 模板、`skills/ztc-workfusion/SKILL.md` 共享技能及 `briefs/`（engineering / experiment / readout / code_change / survey）任务书模板
setup/                          注册 ztc-workfusion 到 Codex、注册 ztc-fuse 到 agy、同步技能的脚本和操作清单
tests/                          模拟 agy + 单元测试和端到端测试（不花额度）
_review/                        ztc-fuse 对各版本的审核意见和处理记录
```

## 开发与测试

```powershell
uv sync --dev
uv run pytest -q
```
- 测试用 `tests/fake_agy.py` 模拟 agy 的事件流，不花 Gemini 额度，也不连服务器。
- 装有真实 agy 时，会多跑一个端到端的 MCP stdio 测试（只调用健康检查和参数校验）。
- 每个版本的重要改动都经过 ztc-fuse 独立审核，记录在 `_review/`。

## 许可证

[MIT](LICENSE)
