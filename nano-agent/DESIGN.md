# nano-agent 历史设计记录

当前实施依据为 ARCHITECTURE_PLAN.md 和 ARCHITECTURE.md；下面保留历次方案及其当时的验证边界。

## 目标与硬约束
Python >=3.11；只直接依赖 openai、pydantic、mcp、pytest 与标准库。
核心行数口径为 main.py + nano_agent/*.py 的物理行。2026-12-02 用户取消 1000–1400 行限制；以核心能力、可读性与可验证性为准，测试、评测、文档独立计数。
所有源码、参考仓库、venv、缓存、临时文件和运行记录保存在 D 盘。
这是可读的教学 Infra，不提供任意宿主机代码的操作系统级隔离。

## 源码证据与调研边界
2026-12-02 逐仓库使用 git clone --depth 1。成功清单、提交 SHA、失败码见
D:/nano-agent-refs/download-manifest.json，原始 stderr 见同目录 _logs/。
mini-swe-agent 成功，SHA 04d809ceab9df28f9adaed044884180159172930。
其余 nanocode、learn-claude-code、NanoHarness、ASSERT-KTH/nano-agent 返回连接重置；
deepseek-harness 返回连接失败。后二者不能冒充已读依据；所有失败仓库都由独立只读调研员核实。
deepseek-harness 唯一尝试的命令为带 --depth 1 --filter=blob:none --sparse 的克隆，
克隆失败，故尚未执行 sparse-checkout，未取得任何 packages 或架构文档。
下载器累计 Git 对象阈值 32 MiB，逐仓库超时 150s；实际对象 799235 bytes，
含工作树、日志、下载脚本的参考目录 2407848 bytes；这是磁盘体积，不冒充网络流量计量。
主对话不阅读参考源码，仅接收各仓库 200–300 字摘要或失败事实。
后续编码禁止回读参考源码；未读机制根据用户规格独立设计。

## 模块对照与接口
| 文件 | 职责 | 来源边界/关键接口 |
|---|---|---|
| kernel.py | 插件、具名工具、可卸载中间件、确定性 schema | dsh/NanoHarness 未读；独立实现 Kernel.register/use/unload/execute |
| session.py | append-only JSONL、投影、恢复、孤立调用补齐 | Session.emit/add/compact；额外 session_start/message 事件 |
| spill.py | 长工具结果落盘、有限预览 | dsh spill 未读；Spill.process(text) -> str |
| compaction.py | 确定性历史摘要、完整工具事务边界 | dsh compaction 未读；compact(session,budget) -> bool |
| loop.py | 顺序模型→工具→校验循环、适配器与指标 | mini-swe-agent 摘要见文末；Agent.run(prompt=None) |
| tools.py | 按行读取、精确替换、写入、glob、grep、安全命令 | nanocode 未读；Tools.call(name,args)，所有路径 resolve + relative_to |
| skills.py | 常驻规则、只加载索引、按需正文 | learn-claude-code 未读；Skills.index/load/static_prefix |
| hooks.py | 硬性前置边界、后置处理、外部 Stop 校验 | 独立 Hooks.pre/post/stop；关闭 Stop 不关闭安全边界 |
| subagent.py | 空历史只读子窗口、仅返回摘要 | learn/dsh 未读；独立 Session(memory-only)，只挂 read/glob/grep |
| mcp_bridge.py | 官方 SDK stdio 生命周期/列工具/调用 | MCP SDK v1.x 官方 stdio_client.py；固定 mcp<2 |
| main.py | CLI、模块开关、恢复、退出码 | argparse；错误 JSON 输出 stderr，失败退出非零 |

## 数据流与事件契约
固定前缀 → 用户输入 → turn_start → 模型流式调用 → assistant message →
逐个 tool_call → PreToolUse → 工具 → PostToolUse → Spill → tool_result/message →
按需 compact → 下轮模型；无工具调用时 Stop allow 才 turn_end(success)。
Stop block → hook_block + user reason 消息 → 模型返工；总 block 次数上限后失败退出。
turn_start/tool_call/tool_result/spill/hook_deny/hook_block/compact/turn_end 全部落盘。
每行形如 {"v":1,"seq":1,"type":"tool_result","data":{...}}，UTF-8、flush+fsync。
message 事件投影聊天消息；compact 事件只改变后续投影，不修改旧日志。
session_start 固化根路径、原始静态前缀和 tools schema。恢复核验工作区与 schema；
不自动重复执行中断时已发出的有副作用工具，而补齐带明确说明的 tool 消息，请模型核查。
末行半截 JSON 不删除：补换行后保留原始碎片并追加 recovery 事件；中段损坏报清晰错误。
resume 不额外注入重复用户消息；同一日志由一个 Agent 独占，不支持多进程并发写。

## Hook 协议与安全边界
hooks.json 三键 PreToolUse / PostToolUse / Stop，值为 argv 列表的列表。
脚本 stdin 接收 JSON {event,workspace,tool,args,result,answer}，stdout 返回 JSON：
{"decision":"allow|deny|block","reason":"...","result":"可选后处理文本"}。
脚本 shell=False、cwd=workspace、超时、输出上限；非法 JSON/超时/非零退出均 fail closed。
模型看不到脚本 stdout 的无限原文；Post 先处理再 spill；Pre 拒绝也产生可读工具反馈。
模型工具始终禁止工作区外路径、符号链接越界、内部 .nano_agent、hooks 配置/脚本写入。
run_shell 是严格命令白名单而非黑名单：仅 echo/pwd、python --version、有限 git status/diff；
拒绝 shell 元字符、删除命令、任意解释器 -c/脚本、git 配置/外部 diff，禁用 shell=True。
外部 Hook 与配置的 MCP 服务器是用户信任的代码，不受上述工具级约束；不可把它描述为容器沙盒。

## Context 三道防线
1. Spill：工具返回 >4000 chars 保存到 .nano_agent/spill/<uuid>.txt；上下文仅首尾各400字、
总长度、相对路径与 read_file(path,start,end) 提示。读文件流式按行，工具输出最多读取1 MiB。
2. Compact：以序列化 UTF-8 bytes 作为保守 token 上界（不伪称真实 tokenizer）。
预算超阈值折叠旧完整工具事务与旧试错；保留最新用户任务和最近事务，摘要限长；
若仍超限，继续缩减保留内容。静态 system 消息和 tools schema 永不改写。
3. 子窗口：Subagent 从 messages=[] 开始，独立内存会话，只读 read_file/glob/grep，
最多8轮；正文不进入父 session.jsonl，只返回 <=1200 chars 摘要与子调用聚合指标。
单条用户输入、模型返回、tool args 均受硬限制；超限截断或返回 ERROR 提示，不直接崩溃。
发送前再做上下文硬预算检查；静态前缀本身超预算时清晰报错，不能偷偷压缩前缀。

## 静态前缀与观测
固定顺序 SYSTEM → AGENTS.md → 按工具名排序的 canonical JSON schema → 按路径排序的 Skill 索引。
Skill 只扫描 YAML frontmatter 的 name+description；不读正文，load_skill 触发才读全文。
不含时间戳、session id、工作区绝对路径。生成后冻结；恢复沿用日志中的前缀。
--dynamic-prefix 在每次请求 system 内容最前方添加随机 nonce，仅用于缓存消融，日志保留原前缀。
流式适配器分别计算首个有效内容/tool-call delta 的 TTFT；usage 读取 prompt/completion tokens，
DeepSeek prompt_cache_hit_tokens 或 prompt_tokens_details.cached_tokens。字段缺失记 null/N/A，不能写0假装测到。
Mock 是确定性教学脚本：token 是估算，cache_hit 为 N/A，TTFT 是本机脚本耗时；
绝不人为 sleep 或预填缓存收益。子调用 token/TTFT 计入聚合指标，子记录不落父日志。
OpenAI/DeepSeek/vLLM/SGLang 同走 chat.completions streaming。MCP 同一后台 asyncio 线程持有
AsyncExitStack，使 stdio 上下文在同一 task 中创建和关闭，工具在前缀冻结前完成注册。

## 自动评测
5个独立任务：修复加法 Bug、多文件重命名重构、JSON输出、CSV汇总、长文本检索。
每任务 fixture/、prompt.txt、grade.py、mock.json；grade.py 在隔离复制的任务目录自动判分。
Mock 故意先给一个不完整解，再由实际 Stop block 驱动修复；子代理只影响检索窗口。
全2×2×2因子实验（Stop、Subagent、静/动态前缀），每任务仅1次 attempt，Stop返工算同一次。
报告 Pass@1、input+output token总数、TTFT平均值、服务端 cache_hit/prompt 比例；
Mock 与真实模式共用同一任务和主循环，不注入预期分数，不伪造模型能力或缓存性能。
小样本只演示机制，不声称统计显著；真实服务端缓存可能有跨组污染，建议交错运行并独立冷/热测。

## 实施计划（writing-plans）
- [x] 写行为测试并实际运行失败，证明核心接口尚未实现。
- [x] Session/Kernel/Tools：事件投影、路径边界、工具注册与中间件卸载；运行相应测试。
- [x] Spill/Compact/Skills/Hooks：长结果回读、固定前缀、渐进索引、外部校验协议；运行相应测试。
- [x] Loop/Subagent/MCP/CLI：Stop返工、上限、中断恢复、stdio真实子进程；运行相应测试。
- [x] 5个任务、全因子评测、README和最终独立只读审查。
- [x] 实际 pytest -v 与 python evals/run_eval.py --mock；原始输出写 work/，如实交付。

## 设计取舍记录
选同步微内核+边界 asyncio 桥接，避免全项目异步增加阅读成本。
不复制未读取仓库的实现；不强加重型事件总线、向量数据库或框架。
源码是按需求独立编写，参考清单仅列确实读取的文件，避免版权归因混淆。

## 只读 Subagent 调研摘要
### mini-swe-agent（已读）
入口合并配置后组装代理、模型、环境。代理初始化系统与任务消息，逐步执行“模型查询→动作执行→观察追加”，通过异常承载可恢复格式错误、提交及预算退出；每轮最终保存完整轨迹。模型负责供应商适配、工具解析和观察格式化，动作以命令及调用标识传给环境，返回输出、退出码和异常信息；调用标识串联工具结果。消息额外字段保留成本、原始响应和时间戳，发给接口前剔除。历史只追加，系统前缀稳定，缓存标记置于末条；但所读核心未做令牌预检、输出截断或历史压缩，上下文超限直接终止。环境单次启动子进程，工作目录和超时由配置决定。
实际阅读：AGENTS.md、pyproject.toml、src/minisweagent/{__init__.py,__main__.py,exceptions.py,run/mini.py,agents/default.py,agents/interactive.py,models/__init__.py,models/litellm_model.py,models/utils/actions_toolcall.py,models/utils/cache_control.py,environments/local.py}。
借鉴顺序循环、调用标识与观察反馈契约；不引入其 LiteLLM 依赖，也不照搬无限增长历史。
### nanocode / learn-claude-code（未读）
独立只读 Subagent 分别核实目录不存在；实际仅读取各自 _logs/*.log，错误为 Recv failure: Connection was reset。不存在可如实提炼的源码架构，故不生成虚构摘要。

## 官方接口核实
- MCP v1 官方标准 stdio 示例：https://github.com/modelcontextprotocol/python-sdk/blob/v1.x/examples/snippets/clients/stdio_client.py
- MCP v1 维护线及 <2 约束：https://github.com/modelcontextprotocol/python-sdk/blob/v1.x/README.md
- OpenAI streaming SDK：https://github.com/openai/openai-python
- DeepSeek cache usage：https://api-docs.deepseek.com/guides/kv_cache/
- vLLM serve：https://docs.vllm.ai/en/latest/cli/serve/
- SGLang OpenAI接口：https://docs.sglang.io/docs/basic_usage/send_request
这些是接口文档核实，不计作失败仓库的源码阅读。
### NanoHarness / ASSERT-KTH/nano-agent / deepseek-harness（未读）
各自独立只读 Subagent 均已核实失败日志，未读取任何源码。前两者 Recv failure: Connection was reset，deepseek-harness 为 Failed to connect to github.com:443 after 21067 ms: Could not connect to server。实际只读取 _logs/NanoHarness.log、_logs/nano-agent.log、_logs/deepseek-harness.log。至此六仓库只读调研已完成；成功仓库返回摘要，失败仓库如实保留缺口。

## 边界细化（实现依据补充）
Post Hook 接收超长结果时显式 result_truncated=true；在此情况下仅允许运行检查，不能用截断预览覆盖待Spill原文。
Compact 摘要优先保留最近 turn_start 的任务和当前任务内最近 hook_block 的原因，再加入可丢弃的历史线索。
Kernel.install(name, setup) 明确插件安装/失败回滚；setup注册 owner=name 的工具与中间件并返回清理函数。
Config 在构造时拒绝非正轮数/输入限制、负重试数及小于2048的context预算。

日志恢复按原始bytes分行，逐行解码，记录已保留的残缺字节行；末行UTF-8不完整也走同一recovery流程。
read_file保持按行接口，并增加offset（start行内字符偏移）、max_chars（单行读取预算<=65536），允许回读Spill中的超长单行中段。截断标记带精确下一次调用参数。
MCP保留整个inputSchema（含$defs/$ref等），Kernel.register可显式传parameters，不能重建为丢字段的子集。

Windows路径组件禁止NTFS ADS冒号与尾随点/空格别名，避免校验器文件保护被另一条路径拼写绕过。
Hook入口文件按实际argv中存在的文件识别，并保护python -m的本地模块入口；Hook非零退出仍保留JSON block reason，但非零的allow必须转换为拒绝。
session_start本身残缺也先分隔保留碎片再创建新事件。MCP启动超时取消owner任务并等待清理，不仅设置正常关闭事件。
自定义--hooks源文件也加入写保护。tools schema在发送时递归排序JSON键，防止外部MCP属性字典顺序变化破坏线上的静态前缀。

## 2026-12-02 19:20 核心优化设计（本轮实现依据）

本节是后续实现的唯一依据；前面的下载失败和首次交付记录保留为历史，不代表当前参考仓库状态。五个缺失仓库已实际下载，均为 depth=1；deepseek-harness 另启用 blob:none 和指定 sparse-checkout。下载清单为 `D:/nano-agent-refs/download-manifest-20261202.json`，五仓库 `git fsck --connectivity-only --no-dangling` 均退出 0。Git 对象合计 8,410,173 字节，不能将此数字冒充实际网络传输量。当前没有 mini-swe-agent 工作树，本轮不冒充重新读过；沿用此前已记录摘要。

### 本轮实际参考与取舍

- **1rgs/nanocode，b009d3dbedf14795a5c10804a5455386563f4b5b**：阅读 `nanocode.py` 的文件工具、schema 构造及模型→tool_use→tool_result 主循环。借鉴短而直接的调度和可见工具反馈；不复制其任意 shell=True、无工作区限制及整文件读取方式。
- **shareAI-lab/learn-claude-code，448c75bb596917ad196cc1fb7558f459c5c50fdd**：先查最终整合版 `s15_integrated_harness/code.py` 函数目录，定点阅读 prompt sections、summarize_history/compact_history/reactive_compact、agent_loop 的 max_tokens 和 Stop 分支；另核对 `agents/s_full.py` 函数位置，没有重复通读所有递进版本。借鉴“完整当前请求”和“非授权参考状态”分离、完整工具事务和截断显式处理；不移植团队、cron、worktree 和外部记忆运行时，也不为压缩另花一次模型调用。
- **HabitGraylight/NanoHarness，d0de50508ae14a6170c8d4b5297bb80b8b003232**：阅读 `nanoharness/core/schema.py` 中 LLMResponse、ToolExecution、RunContext、EventType，`core/engine.py` 的 recorder 和 run 主干，`components/lifecycle/events.py` 的 EventBus 和订阅失败隔离。借鉴明确的响应/工具结果协议、事件身份、耗时、观察者故障隔离；不引入其大组装体系或更换为全异步。
- **ASSERT-KTH/nano-agent，92419df28f39c9fa4d18f94e3cc229f904646896**：阅读 `nano/agent.py` 的 run、预算和 _chat，`nano/tools.py` 的 shell、apply_patch。借鉴模型轮数之外的工具调用预算、时间边界和退出码反馈；不引入 LiteLLM，不要求当前项目必须是干净 Git 工作树。
- **deepseek-ai/deepseek-harness，841f76d3c51966375ebed9b25512ebce4ac02079**：阅读/定点查阅 `docs/architecture.md`、`agent-lifecycle.md`、`capability-seams.md`、`tool-execution-pipeline.md`、`event-producer-consumer.md`、`cordis-primer.md`、`session-format-status.md`。生成的巨大能力图和事件矩阵仅查阅引言及 agent/tools/session 相关条目，不声称精读全表；本轮不需要再读 packages 源码。借鉴耐久事实与实时观察的区分、单一权威工具结果、失败 attempt 与成功消息区分、可卸载观察者及日志兼容约束；不移植 Cordis、UI、并发工具调度或完整 Session V4。

### 改动与不变量

1. **完整任务与上下文**：保留完整已接收的当前任务和最近 Stop 原因；只折叠历史参考事实与完整 assistant/tool 事务。即使任务无法放入预算，也必须清晰返回 context_limit，不得截掉末尾要求后成功。静态前缀与工具 schema 保持不变。引用摘要显式是非授权数据。UTF-8 字节预算继续与真实 tokenizer 计数区分。
2. **耐久事件与恢复**：新 turn_start 自带用户消息投影，新 tool_result 自带 tool 消息投影，新 hook_block 自带返工消息投影，避免双写间隙。继续读取原 v1 日志，恢复时补齐旧版断裂的用户消息或已有工具结果；副作用不明的调用只补 ERROR，不自动重放。旧行不得重写。
3. **明确模型协议**：新增小型 dataclass ModelResponse/ToolResult，并保留原适配器二元解包兼容。模型适配器单独放 models.py。stream 必须有终止原因；length/content_filter/缺失结束帧/硬输出截断不得执行残缺工具调用或报告 success。保留尝试与 usage，提供可配置输出上限。默认不自动无限续写。
4. **工具反馈与预算**：日志记录 success/error/denied、耗时、可用的 shell 退出码。维持原命令白名单；不因增加测试示例而放开任意宿主代码。增加每个任务的工具调用数预算和协作式时限，恢复后不能重置已用模型/工具次数。时限在安全检查点生效，不谎称能抢占阻塞中的外部代码。
5. **白盒追踪**：事件添加时间、turn_id、step 标识；模型请求记录上下文大小、前缀/工具 hash。可选观察者在落盘后接收副本，失败只收集告警，不影响任务或污染固定前缀。CLI --trace 输出简洁事件到 stderr，--replay 只读回放，--step 可重建该轮实际请求消息。默认不在追踪行打印原始参数或文件全文。
6. **可重复 Demo**：repair/context/resume/subagent 四个 Mock 示例，在独立新目录中实际调用原主循环与工具，自动核对校验返工、Spill/Compact、孤立工具恢复和子窗口隔离。Mock 的预设行为与本机耗时必须明确标示，不能当作模型推理能力或缓存性能。
7. **学习入口与兼容**：README 提供可直接运行的 Demo/追踪命令，新增中文学习路线解释每个节点的输入、操作、输出和边界。取消为了行数压缩写法的要求，保持显式函数与轻依赖。--no-skills 真正关闭索引加载；去掉 system 中与 tools 参数重复的完整 schema，新会话采用新前缀，旧会话沿用原日志前缀。

### 验证计划

先保存源码/文档/测试快照。新增回归用例覆盖任务末尾保留、放不下时拒绝、旧版 turn_start 中断恢复、已有 tool_result 恢复不重放、模型 length/流缺尾帧/截断工具不执行、恢复后的预算、失败追踪观察者、只读回放与请求重建、四个 Demo。完整运行原 47 项测试、本地真实 MCP/SSE 测试、Mock 八组消融、新增 Demo 和项目 Stop 校验器；更新实测记录，不进行付费 API 调用或冒充真实缓存实验。


## WSL 路径修复（2026-12-02）

旧日志不改写：workspace_relocated追加事件只改变有效工作区绑定并记录旧路径别名。模型消息和固定前缀原样保留；Tools和Pre Hook在原边界检查前应用明确别名，仍检查越界与受保护写入。只读回放不重写历史。完成会话即使末尾有迁移事件也返回保存结果，不重新运行。迁移原日志单独备份，实际运行会话迁移89份；详细结果见work/pathfix-summary.json。


## Extras 附加模块（2026-12-02）

extras.py 负责项目内规则和命名模板；无新增依赖，不扩展工具权限或Schema。显式规则排序后仅在新会话前缀中冻结，名称/路径/内容hash记录在session_start；模板只替换{{task}}，展开结果与资源信息共同写入turn_start，避免恢复时读取新版资源。默认无资源IO和前缀变化。支持独立列表命令，详见EXTRAS.md。


## nano-vllm 适配（2026-12-10）

新增 Agent 侧 JSONL 子进程后端，隔离 Python 3.14/3.12。只调用现有聊天模板、LLM.generate 与 SamplingParams；不改 nano-vllm。严格校验完整工具批次和 EOS；保留原工具执行与持久化边界。非流式 TTFT/cache 标为 null，token 数来自 tokenizer；每请求先检查真实模型长度，关闭时回收所属进程。默认后端保持 OpenAI 兼容接口。


## 2026-12-10 nano-agent 组件重构（当前补充依据）

只重构 nano-agent，nano-vllm 仅只读比较，不启动 GPU 验证，实验四训练优先。Agent 负责编排；ToolExecutor 统一执行工具；Tools 的同名方法统一注册分派；ContextPolicy 用 FullHistory、CompactHistory、RecentHistory 实现同一接口。默认保留原压缩方法；新策略省去历史预览，不声称更优。Session 保存并冻结上下文策略，原日志兼容；Subagent 继承所选策略。

消除 Tools.call/execute 的分支重复、恢复时输入与 Stop 消息的重复补齐，以及同步子进程每请求一回复场景中的常驻生产队列。SSE 测试共用服务器 fixture，原有断言保留。详见 ARCHITECTURE.md。

代码规模按 AST/tokenize 排除注释、说明性字符串与空行；完整运行实现含所有可选组件、后端、Demo 与 Hook，测试评测单列。参照 nano-vllm 主包/入口及自有扩展 1945 行，运行代码上限为 2334 行。保留原有测试，不为行数删除有效验证。


## 2026-12-10 先规划后的 Harness 重构

实施前先形成 ARCHITECTURE_PLAN.md，保存完整旧版。按计划收敛主循环、请求装配、响应校验、预算与模型工厂，退役一次性迁移 CLI，但保留迁移 helper 与旧会话兼容。

新增 LocalBudget/SharedBudget 策略切换、耐久子用量、批次预留、根截止时间与取消；共享计数在副作用前落盘，恢复不重获额度。时间仍是协作式检查；不声称能抢占阻塞代码或已实现精确的跨崩溃累计时间。

复查修正了恢复时读取已冻结 AGENTS、任务尾部被截断、Pre Hook/Stop 后超时，以及凭据跨服务回退和错误回显问题。旧“截断超长任务后继续运行”用例按明确拒绝的新契约修改，原来的超长模型输出检查保留。其他旧断言保留。

运行实现含所有后端、Demo、组件、Hook，排除注释/docstring/空行，控制在2334有效行内；测试评测单列。仅更新 nano-agent，不改 nano-vllm，不启动 GPU 推理；真实验证使用正式 CLI 的 DeepSeek 工厂，Key 不落盘。
