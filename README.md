# ztc-workfusion

**让 Claude Code 当研究主管，把工程活派给 Gemini 去做的本地 MCP 服务。**

ztc-workfusion 是一个本地 stdio MCP 服务器。Claude Code（协调人）通过它，把写代码、冒烟测试、向 GPU 队列提交作业、
收集日志和指标、诊断失败这类工程任务，交给 Google 官方的 Antigravity CLI（`agy.exe`，Gemini 4 Neon）在后台执行。
每个任务结束后，服务会拿 Gemini 实际执行过的命令和服务器上的现状去核对它交回的回执，协调人据此决定是否采用结果。

- **省 Claude 额度**：工程活由 Gemini 执行，不消耗 Claude 的周额度。
- **等待不花轮次**：任务提交后，协调人用一个后台命令等待；任务结束时 Claude Code 自动唤醒协调人。一个任务通常只用 3 个协调人轮次。
- **不盲信执行者**：每个回执都附带确定性的自动核对结果（`verification`）。Gemini 写的代码可以由它自己送独立审核（ztc-fuse，Claude Opus 5.5）。

> 合规边界：本项目只以子进程方式调用**未修改的**官方 `agy.exe` 无头模式。不抽取 OAuth 凭证，不做模型 API 反向代理，
> 只对协调人暴露面向工程任务的异步工具。

---

## 目录
- [为什么要做这个](#为什么要做这个)
- [分工与工作流程](#分工与工作流程)
- [功能一览](#功能一览)
- [架构](#架构)
- [环境要求](#环境要求)
- [安装](#安装)
- [使用方法](#使用方法)
- [MCP 工具](#mcp-工具)
- [命令行](#命令行)
- [结果和回执](#结果和回执)
- [监督：自动核对](#监督自动核对verification)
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
| 零轮次等待 | 协调人用后台 Bash 运行 `wait_command`，任务结束时被自动唤醒。结果压缩到 4 KB 以内，完整结果写在 `full_result.json` |
| 会话续接 | 同一个 `session_key` 的任务会接着 Gemini 上一轮的对话，保留上下文；同一个 key 的任务按提交顺序一个一个执行 |
| 并发与熔断 | 默认最多 4 个任务同时运行。工具调用超过 300 次，或连续失败 8 次，就熔断停止 |
| 结构化回执 | 用 JSON Schema 强制回执格式：改了哪些文件（带 md5）、启动了哪些作业、做了哪些检查、数字和出处、需要协调人决定的事项 |
| 自动核对 | 对照这次作业的真实工具输出和服务器现状，核对回执里的数字、出处、md5、作业状态、审核次数，并检查是否越权 |
| 主管抽查 | `wf_audit_task`：列出每个数字的证据行和每条命令的全文 |
| 独立审核 | Gemini 自己调用 ztc-fuse（Claude Opus 5.5）审代码，分 `auto` / `required` / `off` 三档 |
| 安全限制 | 模型白名单、SSH 主机白名单、清理子进程环境变量、Windows Job 对象管理进程、只按进程身份精确终止 |

## 架构

```
Claude Code ──MCP stdio──> ztc-workfusion server（无状态，只读写磁盘）
                               │ 每个任务启动一个独立 runner 进程（脱离 MCP 进程的 Job 对象）
                               v
               python -m ztc_workfusion.runner <job_dir>
                 ├─ 会话队列（同一 session_key 按提交顺序执行）+ 并发槽（默认 4 个）
                 ├─ agy.exe -p … --output-format stream-json --json-schema … --settings …
                 │     └─ pwsh.exe ─> ssh.exe <服务器>   （全部放进一个 Windows Job 对象：runner 退出，它们一起退出）
                 ├─ 解析事件流：工具调用计数、熔断、启动命令记录、状态更新
                 └─ 结束时：核对回执（verify.py）→ 写 full_result.json → 写 status.json

协调人后台：python -m ztc_workfusion.cli wait <job_id>   → 任务结束时打印 ≤4 KB 结果并退出
```

每个任务的目录是 `<workspace>/.workfusion/jobs/<job_id>/`，里面有：

| 文件 | 内容 |
|---|---|
| `prompt.md` | 发给 Gemini 的任务书（调度层规则 + 协调人写的任务） |
| `spec.json` / `status.json` | 任务参数 / 实时状态 |
| `stream.ndjson` | agy 的完整事件流（核对和抽查的证据来源） |
| `full_result.json` | 完整结果：`verification`、`report`、启动命令、用量等 |
| `artifacts/` | Gemini 放长材料、审核文件、临时脚本的地方 |
| `runner.log`、`stderr.log`、`agy_cli.log`、`runner_stderr.log` | 排错用的日志 |

### 实时状态（status.json）

任务运行时，runner 随事件流更新 `status.json`（最快每秒一次），另外大约每 10 秒写一次心跳。任务结束时写入最终状态。`<ZTC_WF_STATE_DIR>/jobs/<job_id>.json` 是中央索引，它的 `job_dir` 字段指向任务目录。读这些文件就能在任何界面里显示进度，不消耗模型额度。

| 字段 | 内容 |
|---|---|
| `status` | 见下文「结果和回执」 |
| `created_at` / `started_at` / `finished_at` / `heartbeat_at` | Unix 时间（秒）。`RUNNING` 状态下心跳超过约 90 秒没有更新，说明 runner 可能已退出 |
| `active_tool` / `waiting_for` | 正在执行的工具调用 / 正在等待的东西（会话锁、并发槽、结果核对） |
| `tool_calls` / `tool_errors` | 工具调用次数 / 失败次数 |
| `tokens` | 累计 token 数，取 agy 每个回复步骤 `usage` 中输入、输出和缓存读取之和 |
| `recent_trace` | 最近几步的简短记录 |
| `brief` | 任务结束后才有：`outcome`、摘要、核对是否通过、核对标记数和第一条、待决定事项数、服务器作业 |

agy 的无界面模式不输出 Gemini 的中间思考文字，所以实时状态最细只能看到「正在调用哪个工具、执行什么命令」。

## 环境要求

- **Windows 10/11**（runner 用 Windows Job 对象管理进程树；Gemini 的终端是 PowerShell 7）。
- **Python ≥ 3.11** 和 [uv](https://docs.astral.sh/uv/)。
- **Antigravity CLI**（`agy.exe`，默认路径 `%LOCALAPPDATA%\agy\bin\agy.exe`），并且已经登录：在终端里交互运行一次 `agy`。
- **Claude Code**（作为协调人）。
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
在你的研究项目根目录（Claude Code 的工作目录）放一个 `.mcp.json`，以 [`.mcp.example.json`](.mcp.example.json) 为模板：
```json
{
  "mcpServers": {
    "ztc-workfusion": {
      "command": "C:/path/to/uv.exe",
      "args": ["--directory", "D:/tools/ztc-workfusion", "run", "--offline", "--quiet", "ztc-workfusion"],
      "env": {
        "PYTHONUTF8": "1",
        "UV_LINK_MODE": "copy",
        "ZTC_WF_DEFAULT_WORKSPACE": "D:/research/my-project",
        "ZTC_WF_ALLOWED_SSH_HOSTS": "<GPU_HOST>[,<BOARD_HOST>]",
        "ZTC_WF_DEFAULT_SSH_HOSTS": "<GPU_HOST>",
        "ZTC_WF_GQ_ROOT": "<GQ_ROOT>"
      }
    }
  }
}
```
如需连接远程服务器，请在 `env` 里配置 `ZTC_WF_ALLOWED_SSH_HOSTS`（允许的 SSH 别名白名单）、`ZTC_WF_DEFAULT_SSH_HOSTS`（任务未指定主机时的默认主机，不设时默认取白名单第一项）和 `ZTC_WF_GQ_ROOT`（服务器上的 gq 队列根目录；不用 gq 时留空或设为 `off`）。以上均留空时，服务默认仅允许本地任务并关闭 gq 队列核对。

新开 Claude Code 会话时会提示是否批准这个项目级 MCP。如果想免去这一步，可以在项目的 `.claude/settings.local.json` 里写
`{"enabledMcpjsonServers": ["ztc-workfusion"]}`。

选项目级是因为：有些多账号切换工具会覆盖全局的 `~/.claude.json`，项目级配置不受影响。

### 3. 放置项目规则
- 把 [`templates/GEMINI.md.template`](templates/GEMINI.md.template) 复制成 `<workspace>/GEMINI.md`，并替换里面的 `<...>`。
  agy 会自动加载工作目录里的 `GEMINI.md` / `AGENTS.md`，所以服务器、代码同步、作业队列、数据规则这些项目规则写在这里，
  每个任务书只放调度层的规则和任务本身。
- 把 [`templates/CLAUDE.md.template`](templates/CLAUDE.md.template) 的内容放进协调人的 `CLAUDE.md`，作为派活和检查的规范。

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
  "model": "gemini-4-neon-high",
  "fuse_review": "required",
  "timeout_minutes": 60
})
→ {"job_id": "wf_20261205_081422_d87455", "status": "QUEUED", "wait_command": "PYTHONPATH=… python -m ztc_workfusion.cli wait …", …}
```

## MCP 工具

| 工具 | 作用 |
|---|---|
| `wf_submit_task` | 提交任务，立即返回 `job_id` 和 `wait_command`。参数如下：<br>• `task_title`、`task_spec`：任务标题和任务书；<br>• `workspace_dir`：工作目录，默认取 `ZTC_WF_DEFAULT_WORKSPACE`；<br>• `model`：`gemini-4-neon-high` 或 `gemini-4-neon-xhigh`；<br>• `session_key`：工作流名，用来续接对话；<br>• `read_only`：只读任务；<br>• `ssh_hosts`：允许连接的主机，必须在白名单内；<br>• `fuse_review`：`auto`（默认）、`required` 或 `off`；<br>• `fuse_review_focus`：审核重点；<br>• `timeout_minutes`：默认 60，最多 240 |
| `wf_poll_task` | 查看状态或最终结果（默认立即返回，最多等 600 秒）。一般用不到，优先用后台 `wait_command` |
| `wf_cancel_task` | 取消任务：结束本地的 agy / PowerShell / ssh 进程树。**agent 已经在服务器上启动的作业不会停**，结果里的 `launch_commands` 会列出它们 |
| `wf_audit_task` | 主管抽查：从作业自己的事件流（而不是回执）列出核对结果、每个数字在原始输出里出现的那一行、实际的审核调用次数、写过的文件、每条命令的全文。`reverify=true` 时重新到服务器核对 |
| `wf_list_jobs` | 列出最近的任务（MCP 重启后也能看到） |
| `wf_manage_sessions` | 列出或重置 `session_key` 与 agy 对话的对应关系 |
| `wf_health_check` | 本地自检，不花 Gemini 额度；`deep=true` 时另外运行 `agy models` 和 `ssh <host> hostname` |

## 命令行

协调人的 shell 里可以直接用命令行，不经过 MCP：
```bash
python -m ztc_workfusion.cli wait   <job_id> [--timeout-min 720]       # 阻塞到任务结束，打印压缩结果
python -m ztc_workfusion.cli status <job_id>
python -m ztc_workfusion.cli list   [--limit 10] [--active]
python -m ztc_workfusion.cli cancel <job_id> [--reason TEXT]
python -m ztc_workfusion.cli audit  <job_id> [--reverify] [--max-bytes 16000]
```
安装后也可以用 `ztc-wf` 代替 `python -m ztc_workfusion.cli`。`wait` 的退出码：0 表示任务已结束；2 表示没有这个任务；3 表示等待超时（任务还在运行）。

## 结果和回执

| 状态 | 含义 |
|---|---|
| `QUEUED` / `RUNNING` | 排队中（等待会话锁或并发槽）/ 运行中 |
| `SUCCESS` | agy 正常返回了结果。任务本身完成得怎样，要看 `report.outcome`（success / partial / blocked / failed） |
| `CIRCUIT_BROKEN` | 工具调用超过上限，或连续失败次数超过上限，已强制停止 |
| `TIMEOUT` | 超过任务的时间限制 |
| `CANCELLED` | 已取消 |
| `AUTH_REQUIRED` | agy 登录失效，需要在终端里交互运行一次 `agy` |
| `QUOTA_EXCEEDED` | Gemini 额度或频率限制 |
| `FAILED` | 其他失败（runner 崩溃、agy 异常退出等） |

回执（`report`）的格式由 [`schemas/cv_report_schema.json`](schemas/cv_report_schema.json) 强制约束：

| 字段 | 内容 |
|---|---|
| `outcome` | success / partial / blocked / failed |
| `summary` | 不超过 300 字符的摘要 |
| `changes` | 每个改过的文件：主机、路径、改了什么、同步后的 md5 |
| `server_jobs` | 启动的每个作业：id、类型、状态、日志路径 |
| `checks` | 每项验收检查的结果，跳过的标 `not_run` |
| `numbers` | 数字照原样抄写，并注明出处文件；自己算出的数字写明 `computed_by` |
| `artifacts` | 产出的文件 |
| `fuse_review` | 审核调用次数、采纳和驳回的意见 |
| `open_issues` / `needs_decision` | 没解决的问题 / 需要协调人决定的事 |

## 监督：自动核对（verification）

每个成功的任务在写结果之前，runner 都会按确定的规则核对回执，**不经过任何模型**。核对时不采信回执本身，只看这次作业真实的工具输出和服务器上的现状。

- **数字**：`numbers[].value` 必须原样出现在这次作业的工具输出里，而且数字的边界要对上。例如 0.87 不算匹配 0.873，0.5 不算匹配 -0.5。
  - 长输出取自 agy 保存的完整步骤输出 `~/.gemini/antigravity-cli/brain/<对话>/.system_generated/steps/<n>/output.txt`。
  - `read_file` 在事件流里只给出行数，所以直接读本地磁盘上的那个文件。
  - 出处文件必须被某条命令、路径参数，或某个它写好**并运行过**的脚本用到过。
  - 自己算出的数字要写 `computed_by`：那个脚本或命令必须在这次作业里运行过，算出的值也必须打印出来过。
  - Gemini 自己写的文件、审核提示词和审核回复都**不算证据**。
- **改动**：按主机重新计算 `changes` 里每个文件的 md5，并与回执对比。
- **服务器作业**：在 gq 目录里查找 `server_jobs` 的记录并对比状态，检查日志是否存在。如果启动过远程作业而 `server_jobs` 为空，也会标出来。
- **独立审核**：从事件流里数实际的 ztc-fuse `delegate` 调用次数，与回执声称的次数对比。`required` 模式下没有成功调用会被标出。
- **越权**：
  - 只读任务里的写操作，以及作业目录以外的写文件。命令按 `;`、`&&`、`||`、`|` 和换行切分后逐段判断；它写好并运行过的脚本也逐行判断。
  - 批量 kill、sudo、连接白名单以外的主机。
- **一致性**：`outcome` 是 success，但有检查项失败。

结果放在 `verification = {ok, flags, checked}`，在 4 KB 的压缩结果里始终保留。**`flags` 不为空时，先查清楚再使用结果。**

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

在 `.mcp.json` 的 `env` 里设置：

| 变量 | 默认值 | 作用 |
|---|---|---|
| `ZTC_WF_AGY_BIN` | `%LOCALAPPDATA%\agy\bin\agy.exe`，找不到时从 PATH 查找 | agy 可执行文件 |
| `ZTC_WF_DEFAULT_WORKSPACE` | 无 | 默认工作目录（放 `GEMINI.md` 的项目目录） |
| `ZTC_WF_DEFAULT_MODEL` | `gemini-4-neon-high` | 默认模型（只能是白名单里的模型） |
| `ZTC_WF_ALLOWED_SSH_HOSTS` | 空（仅本地） | SSH 主机白名单（逗号分隔，例如 `<GPU_HOST>,<BOARD_HOST>`）；未设置时不允许 SSH，仅可跑本地任务 |
| `ZTC_WF_DEFAULT_SSH_HOSTS` | 空（有白名单时取首项） | 任务没有指定主机时使用的主机（须在白名单内，例如 `<GPU_HOST>`） |
| `ZTC_WF_MAX_CONCURRENT` | 4 | 最多同时运行的任务数 |
| `ZTC_WF_DEFAULT_TIMEOUT_MIN` / `ZTC_WF_MAX_TIMEOUT_MIN` | 60 / 240 | 任务时间限制的默认值和上限 |
| `ZTC_WF_MAX_TOOL_CALLS` | 300 | 每个任务的工具调用上限（熔断） |
| `ZTC_WF_MAX_CONSECUTIVE_FAILURES` | 8 | 连续失败的上限（熔断） |
| `ZTC_WF_MAX_RETURN_BYTES` | 4096 | 返回给协调人的结果大小上限 |
| `ZTC_WF_POLL_DEFAULT_SEC` / `ZTC_WF_POLL_MAX_SEC` | 0 / 600 | `wf_poll_task` 的默认等待时间和最长等待时间 |
| `ZTC_WF_FUSE_MCP_NAME` | `ztc-fuse` | agy 里审核服务的名字 |
| `ZTC_WF_MAX_FUSE_CALLS` | 2 | 每个任务最多几次审核调用（1–5） |
| `ZTC_WF_AGY_MCP_CONFIG` | `~/.gemini/config/mcp_config.json` | agy 的 MCP 注册文件（健康检查从这里读审核超时） |
| `ZTC_WF_GQ_ROOT` | 空（关闭） | 服务器上 gq 队列的根目录（例如 `<GQ_ROOT>`）；未设置或设为 `off` / `none` / `-` 时关闭队列核对 |
| `ZTC_WF_VERIFY_REMOTE` | 1 | 核对时是否 ssh 到服务器（md5、队列、日志） |
| `ZTC_WF_STATE_DIR` | `<repo>/state` | 任务索引、会话映射和锁文件的位置 |
| `ZTC_WF_SCHEMA_PATH` / `ZTC_WF_SETTINGS_PATH` | 仓库内的文件 | 回执 Schema / agy 设置文件 |
| `ZTC_WF_DISABLE_SLASH_COMMANDS` | 1 | 给 agy 加 `--disable-slash-commands` |
| `ZTC_WF_SKIP_PERMISSIONS` | 0 | 给 agy 加 `--dangerously-skip-permissions`（一般不需要：设置文件里已有 `always-proceed`） |

## 安全

- 启动 agy 之前会清掉这些环境变量：`CLAUDE*`（包括 `CLAUDECODE`）、`ANTHROPIC_*`、`PYTHONPATH`、`VIRTUAL_ENV` 等，
  并去掉 PATH 里本项目 venv 的路径项。这样既不会把 Claude 的账号信息带给 Gemini，嵌套启动的审核用 Claude 也能正常启动。
- **白名单**：
  - 模型只允许 `gemini-4-neon-high` 和 `gemini-4-neon-xhigh`；
  - SSH 主机只允许配置的白名单；
  - 每条 ssh 命令都必须带 `-o BatchMode=yes`。
- **进程管理**：
  - agy 和它的子进程都放在 Windows Job 对象里，runner 退出时它们一起退出；
  - 只在进程映像名和创建时间都和记录一致时才终止进程，防止 PID 被复用后误杀别的程序。
- `read_only` 只是写在任务书里的规则，不是沙箱强制；越权会出现在 `verification.flags` 里。
- **不会形成环形调用**：
  - ztc-fuse 启动审核用的 Claude 时总带 `--strict-mcp-config`，而且不给它 MCP 配置，所以审核者加载不到任何 MCP 服务器，也就加载不到 ztc-workfusion；
  - 注册脚本另外检查 ztc-fuse 的 home 里没有 ztc-workfusion。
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
- `read_only` 不是沙箱。
- 目前只支持 Windows 宿主（Job 对象、PowerShell）。
- 还没有实测过的场景：持续数小时的多轮训练工作流、在原地修改已有项目代码并同步到服务器、开发板上的任务。建议先用 `fuse_review="required"` 跑这类任务，并抽查结果。

## 目录结构

```
src/ztc_workfusion/
  server.py        MCP 服务器（7 个工具）
  job_manager.py   提交、查询、取消、抽查、会话、健康检查
  runner.py        独立的 runner 进程：排队、启动 agy、解析事件流、核对、写结果
  agy_runner.py    任务书生成、事件流解析、熔断、环境变量清理
  verify.py        确定性的回执核对与抽查视图
  jobstore.py / session_store.py / fsutil.py / process_utils.py / models.py / config.py
  cli.py           wait / status / list / cancel / audit 命令行
schemas/cv_report_schema.json   回执 JSON Schema
config/agy_worker_settings.json agy 无头设置（always-proceed 等）
templates/                      GEMINI.md（执行者规则）与 CLAUDE.md（协调人规范）模板
setup/                          注册 ztc-fuse、同步技能的脚本和操作清单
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
