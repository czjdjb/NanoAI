# nano-agent

一个白盒 Agent Infra 学习项目。核心是可跟踪的“模型请求 → 受控工具 → 观察 → 外部验收”循环，包含持久化恢复、上下文治理、只读子窗口、渐进式 Skill 和官方 MCP stdio。使用标准库及 openai / pydantic / mcp / pytest，不依赖大型 Agent 框架。

从 `LEARNING.md` 开始学习；`DESIGN.md` 记录实际参考的提交、文件与取舍；`VALIDATION.md` 记录实测。2026-12-02 用户已解除原 1000–1400 行限制，优先核心功能与可读性。

## 先运行一个完整任务

项目使用 `D:\nano-agent\.venv`。PowerShell：

```powershell
Set-Location D:\nano-agent
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:TEMP = 'D:\nano-agent\work\tmp'
$env:TMP = $env:TEMP
$env:PIP_CACHE_DIR = 'D:\nano-agent\work\pip-cache'
New-Item -ItemType Directory -Force $env:TEMP | Out-Null
& .\.venv\Scripts\python.exe main.py --demo repair --trace
```

这会在 `.nano_agent/demos/repair-<id>/` 创建新的独立工作区，实际读取与修改文件，故意提交一次错误实现，经过 Stop 校验失败后修复，再通过行为检查。不会覆盖原项目文件，也不调用远程模型。

stdout 是最终 JSON；stderr 是实时事件。JSON 给出 `session`、`workspace`、`checks`、`metrics` 和 `summary`。所有 Demo 检查通过才返回退出码 0。

四个可重复 Demo：

```powershell
& .\.venv\Scripts\python.exe main.py --demo repair --trace
& .\.venv\Scripts\python.exe main.py --demo context --trace
& .\.venv\Scripts\python.exe main.py --demo resume --trace
& .\.venv\Scripts\python.exe main.py --demo subagent --trace
```

- `repair`：文件操作、Pre/Post/Stop、行为验收和返工。
- `context`：长结果实际 Spill 落盘、按行回读、预算触发 Compact、完整任务与固定前缀检查。
- `resume`：构造“副作用已发生但结果未提交”的中断检查点，恢复后先检查文件，不重放写入。
- `subagent`：独立只读子窗口，来源摘要进入父会话，原始文件内容不进入父日志，子调用成本计入指标。

Mock 行为来自明示脚本，Token 是估算、TTFT 是本机重放耗时、缓存为 N/A，不能据此声称真实模型能力或推理加速。普通 `--mock '任务'` 保留最小连通性示例；学习完整流程请用 `--demo`。

## 只读回放与查看模型输入

将下面路径换成上一步 JSON 的 `session`：

```powershell
$sessionLog = 'D:\nano-agent\.nano_agent\demos\repair-实际ID\.nano_agent\sessions\实际ID\session.jsonl'
& .\.venv\Scripts\python.exe main.py --replay $sessionLog
& .\.venv\Scripts\python.exe main.py --replay $sessionLog --step 4
```

`--step` 是该日志第 N 次已记录的模型请求，从 1 开始；跨任务时也累计编号。它重建该轮 `messages` 和 `tools`，并校验前缀/工具 hash。`repair` 的第 4 次请求能看到 Stop 的失败原因。动态前缀的 nonce 也可重建。回放不创建 Agent、不运行工具、不修补损坏尾行、不改日志。

默认实时追踪只显示工具名、状态、耗时、上下文大小和指标，不打印原始参数或文件全文。`--step` 是明确查看完整消息的入口。旧日志没有 `model_request` 记录时可看事件时间线，无法凭空还原当时未记录的请求。

## 安装与验证

Python >=3.11；本轮用 Python 3.13.9 实测。初次安装或重建环境时：

```powershell
Set-Location D:\nano-agent
New-Item -ItemType Directory -Force work\tmp | Out-Null
$env:TEMP = 'D:\nano-agent\work\tmp'
$env:TMP = $env:TEMP
$env:PIP_CACHE_DIR = 'D:\nano-agent\work\pip-cache'
$env:PYTHONDONTWRITEBYTECODE = '1'
& D:\anaconda\python.exe -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -e '.[test]'
& .\.venv\Scripts\python.exe -m pytest -v
& .\.venv\Scripts\python.exe evals/run_eval.py --mock
```

MCP 固定 `mcp<2`。未配置时不导入 SDK 或启动服务器。测试中的真实 SDK stdio 与本地 SSE 仅访问本机，不产生模型费用。受限执行环境可能禁止 Windows 本地套接字；应与代码错误分开诊断。

## 核心模块

- `main.py`：CLI、模式与生命周期清理。
- `loop.py`：主循环、工具边界、预算、外部验收、退出状态。
- `models.py`：Mock / OpenAI 兼容流式适配器、Usage、TTFT、结束原因。
- `protocol.py`：小型 ModelResponse / ToolResult 契约。
- `session.py`：追加事件、任务状态、消息投影、恢复。
- `trace.py`：实时观察、只读回放、请求重建。
- `tools.py` / `hooks.py`：文件工具、受限命令、执行前后检查和 Stop。
- `spill.py` / `compaction.py`：结果外存与历史折叠。
- `skills.py` / `subagent.py` / `mcp_bridge.py`：按需知识、子窗口与外部工具协议。
- `demo.py`：脚本化、可判定的完整运行场景。

## 恢复与预算

```powershell
& .\.venv\Scripts\python.exe main.py --mock --workspace D:\nano-agent --trace '你好'
& .\.venv\Scripts\python.exe main.py --mock --workspace D:\nano-agent --resume $sessionLog
```

恢复时 `--workspace` 必须是日志的原工作区；Demo 日志对应 Demo 的 `workspace`，不是项目根目录。已结束会话不提供新 prompt 时返回原结果；提供新 prompt 会开始下一任务。

日志仍为 v1 事件信封，旧行永不改写。新 `turn_start` 原子投影用户输入，`tool_result` 原子投影工具消息，`hook_block` 原子投影返工消息。新读取器兼容旧日志的双写布局，补齐未完成的旧输入/结果/Stop反馈；副作用未知时只回填 ERROR，不自动重放。新日志不保证能被旧版程序正确读取。单日志只支持一个写入者。

重要参数：

- `--max-turns 24`：每个任务的模型请求准入上限；恢复后保留已用次数。
- `--max-tool-calls 64`：父代理工具调用上限；超出剩余额度的整批调用不执行。子代理有独立至多 24 次的只读额度，父级 spawn 计一次，子 Token 仍聚合计费。
- `--max-seconds 120`：本次调用的协作式时限，在检查点阻止继续工作；不抢占正在阻塞的模型、Hook 或 MCP 调用，恢复后的停机时间不计入本次时限。
- `--max-stop-retries 2`：最多两次返工；第三次阻止结束后失败，恢复不能绕过。
- `--max-output-tokens 2048`：真实模型每次请求的输出上限。
- `--context-limit 24000`：保守预算，输入按序列化 UTF-8 字节计，另预留输出 Token 和 512 余量，不是模型真实 tokenizer 计数。
- `--no-stop / --no-subagents / --no-spill / --no-compact / --no-skills`：功能消融；关闭 Stop 仍保留路径和命令检查。`--no-skills` 同时关闭索引扫描与加载工具。

`success` 表示正常模型结束并经所配置 Stop 放行。`incomplete` 表示 length、过滤、缺失结束帧、空回答或硬输出截断；残缺工具不会执行。`context_limit / tool_limit / turn_limit / stop_limit / time_limit / cancelled / error` 分别解释对应边界。旧测试曾允许硬截断答案标 success，本轮已修正该期望。

## 上下文与固定前缀

Spill 超过 4000 字符时落到 `.nano_agent/spill/`，上下文只保留预览和回读路径。`read_file` 使用 1 基闭区间；巨大单行可用 `start=end`、`offset` 和 `max_chars` 分页。

Compact 完整保留已接收任务和最近 Stop 原因，仅折叠参考历史和完整工具事务。原任务本身放不下时返回明确的 context_limit，不能靠截掉末尾要求继续。旧日志保留完整审计记录。硬输入上限仍会生成明显的 TRUNCATED 提示，需缩小输入。

固定 system 顺序为身份和权威边界 → AGENTS.md → Skill 简介索引，工具 schema 独立以固定排序的 `tools` 字段发送，避免完整 schema 重复占用 system。新会话前缀与旧版不同；恢复沿用日志中的旧前缀。`--dynamic-prefix` 每轮在 system 最前添加 nonce，仅供缓存实验。

## Hook 与工具边界

`hooks.json` 配置 PreToolUse / PostToolUse / Stop 的 argv 列表，不经过 shell 解释。stdin 是 JSON，stdout 为 `{decision, reason, result?}`，decision 为 allow/deny/block。非法响应、超时或非零的 allow 拒绝放行；非零的 block 保留原因。Post 预览不能覆盖待 Spill 的完整原文。

默认 `hooks/verify.py` 的 Stop 检查 Python 语法；任务行为验收需要专属验证器，repair Demo 和 eval graders 是例子。工具结果具有明确 success/error/denied、耗时和可用退出码，日志中的权威结果就是模型收到的观察。

路径 resolve 限制在工作区，保护内部状态和校验器，拒绝 Windows ADS、尾随点/空格别名。`run_shell` 仍只允许 pwd、echo、python --version、git status --short、git diff；Git 不向上发现工作区外仓库。没有开放任意测试脚本或解释器 -c，需要检查时配置可信 Hook。

这是工具层约束；外部 Hook/MCP 和检查脚本执行的项目代码仍是宿主代码，没有 OS 沙盒。符号链接竞态、并发写同一日志等边界没有伪装成已解决。

## MCP stdio

示例 `mcp.json`：

```json
[{"name":"demo","command":"D:/nano-agent/.venv/Scripts/python.exe","args":["D:/nano-agent/tests/mcp_server.py"]}]
```

```powershell
& .\.venv\Scripts\python.exe main.py --mock --mcp-config mcp.json '检查注册过程'
& .\.venv\Scripts\python.exe -m pytest -v tests/test_core.py -k mcp_real_stdio
```

第一条只演示注册；普通 Mock 不会自行选择 MCP 工具。第二条实际启动 SDK stdio 服务器并调用 echo，再卸载清理。真实模型可选择 `mcp_<server>_<tool>`。SDK 的会话和退出栈由同一后台 async task 持有，保留完整 inputSchema；服务器报告 isError 时产生明确工具失败。

## 评测与真实模型

```powershell
# 原八组、五任务、共40次 attempt
& .\.venv\Scripts\python.exe evals/run_eval.py --mock
# 只跑一个任务的基线，重复2次，固定随机种子
& .\.venv\Scripts\python.exe evals/run_eval.py --mock --baseline --task 01-fix-bug --repeats 2 --shuffle --seed 7
```

报告包括 Pass@1、Token、平均 TTFT、平均 Agent 耗时和服务端缓存比例。Agent 耗时包括模型、工具和 Stop；JSON 另记最终 grader 耗时。Stop 返工仍在同一次 attempt 中；重复实验统计所有独立 attempt，不挑最好结果。`--shuffle` 打乱组与任务顺序，不能代替独立冷/热缓存控制。缺失 Usage 记 N/A。

DeepSeek 接入示例，先跑单任务再扩大实验；以下真实调用会产生 API 费用，本轮未执行：

```powershell
$env:DEEPSEEK_API_KEY = '<在本机设置密钥，不写进代码>'
Remove-Item Env:OPENAI_API_KEY -ErrorAction SilentlyContinue
& .\.venv\Scripts\python.exe evals/run_eval.py --base-url https://api.deepseek.com --model deepseek-chat --baseline --task 01-fix-bug --output evals/deepseek-baseline.md
```

本地 vLLM/SGLang 服务需预先在 GPU 环境启动，配置对应模型的工具解析并确认端口可达；本项目只承担 OpenAI 兼容客户端，未在此轮启动推理服务：

```powershell
$env:OPENAI_API_KEY = 'local'
& .\.venv\Scripts\python.exe main.py --base-url http://localhost:8000/v1 --model nano-coder --trace '检查工作区中的任务'
& .\.venv\Scripts\python.exe evals/run_eval.py --base-url http://localhost:8000/v1 --model nano-coder --baseline --task 01-fix-bug --output evals/local-baseline.md
```

缓存统计只读提供方 Usage，不能从 TTFT 倒推命中率。API Key 不加入前缀或事件。多个密钥同时存在时 OPENAI_API_KEY 优先。服务端启动参数随版本/模型变化，需按实际安装版本确认。

## 修改前备份与来源

修改前源文件备份：`work/backups/nano-agent-before-20261202-1920.zip`，不含用户运行数据或环境。实际五仓库路径、提交及借鉴文件见 DESIGN.md 本轮章节，完整下载清单在 `D:\nano-agent-refs\download-manifest-20261202.json`。旧 VALIDATION 的首次记录保留为历史；本轮验证见其最新章节。
