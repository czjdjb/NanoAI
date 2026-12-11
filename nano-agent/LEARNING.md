# nano-agent 学习入口

这个项目要让你看清一件事：模型每次只提出下一步，程序负责执行、记录结果、提供下一轮上下文，并在结束前检查任务是否真的达到验收条件。

先跟踪一个具体任务，再分别研究各节点。需要比较实现、查设计取舍或看扩展计划时，打开 [工程手册](ARCHITECTURE.md)。

## 从修复加法函数开始

5060-wsl 的 Bash（使用 Conda 环境）：

```bash
conda activate nano-agent
cd /home/chn/nano-wsl
export PYTHONDONTWRITEBYTECODE=1
python main.py --demo repair --trace
```

Demo 在独立目录运行真实工具，模型行为由明示脚本预设，没有远程推理。这里故意安排一次错误修复，用来观察外部验证如何改变后续流程。

六次模型请求分别是：读文件、写入一个错误修改、声称完成、收到 Stop 失败原因后修复、再读文件、给出结束回答。最后只有校验通过才成功。

stdout 的 JSON 给出实际工作区和 session.jsonl 路径。把路径填入下面命令：

```bash
sessionLog='替换为刚才JSON中的完整session路径'
python main.py --replay "$sessionLog"
python main.py --replay "$sessionLog" --step 4
```

第 4 个请求中的 messages 包含 Stop 的失败原因。你能直接看到，返工来自新观察进入上下文，而不是程序暗中修好了代码。回放和检查请求都不执行工具，也不改原日志。

## 节点一：初始化与能力声明

读 `main.py` 的 `main()`，再读 `nano_agent/loop.py` 的 `Agent.__init__()`。模型接入与预算策略见 [运行循环](docs/runtime.md)。

输入是工作区、用户参数、模型适配器和可选配置。初始化注册工具，扫描 Skill 简介，连接配置的 MCP 服务器，生成固定前缀，再打开 Session。

输出是可调用的工具集合、固定 system 消息和当前消息历史。关键技术是工具 Schema、能力注册、配置与资源生命周期。

Schema 只是名称、说明和参数格式。模型看到 Schema 后可以提出调用；模型进程并没有因此获得文件系统访问权，实际函数在宿主 Python 中执行。

## 节点二：接收任务与持久化

读 `nano_agent/session.py` 的 `start_turn()`、`emit()`、`project_message()`。日志、观察器与恢复的关系见 [会话与回放](docs/session.md)。

当前用户请求通过一个 turn_start 事件完整保存，该事件本身就能投影出用户消息。写入会 flush 和 fsync；如果中途只写了一半，恢复器保留原始字节、标记残缺记录，然后继续追加。

这里需要区分三种东西：

- 事件日志是已经发生的耐久事实。
- messages 是准备发送给模型的当前视图。
- TaskState 是从事件重建的任务状态，包括完整请求和已用预算。

消息压缩可以改变视图，不需要删除旧日志。进程重启后也不依赖原 Python 对象还在内存中。

## 节点三：准备上下文

从 `Agent._query()` 进入 `nano_agent/compaction.py` 的 `request()`。三种历史策略的比较方式见 [上下文策略](docs/context.md)。

输入是固定前缀、当前任务、旧消息和工具 Schema。程序检查保守预算，必要时折叠旧历史，然后复制出本轮 wire messages。

完整当前任务和最近 Stop 原因是必须保留的内容。旧工具观察可以变成明确标记为非授权数据的参考摘要。任务本身放不下时返回 context_limit，不允许截掉后面的要求继续运行。

输入预算以序列化 UTF-8 字节保守计量，另预留输出；它和模型 tokenizer 的真实 Token 数不同。

固定前缀与固定排序工具有利于服务端复用相同前缀的计算。实际是否命中仍取决于服务端，需读取 Usage；本地 Mock 不具备这个缓存。

## 节点四：模型适配器

读 `nano_agent/models.py` 和 `nano_agent/protocol.py`。对照 [流式事件](docs/runtime.md)，看正文片段怎样一边组装，一边通过观察器发给终端。

输入是 messages 与 tools。适配器处理供应商 I/O，把流式文本、工具名和 JSON 参数片段拼接为 ModelResponse。

输出除了回答和工具请求，还包含 finish_reason、Usage、TTFT 和总请求耗时。

TTFT 是 Time To First Token，这里测的是首个有效内容或工具增量到达的时间。它不等于整个任务的耗时，工具执行和返工也会花时间。

正常文本结束、正常工具调用、输出长度截断、过滤、流缺少终止帧必须区分。一个看起来能解析的工具参数也可能来自被截断的响应；终止状态不完整时，这个项目不会执行其中的工具。

## 节点五：工具管线

从 `Agent.run()` 调用 `self.executor(call, step)` 的位置进入 `nano_agent/tools.py` 的 `ToolExecutor.__call__()`，再读 `kernel.py` 和 `hooks.py`。边界与扩展见 [工具执行](docs/execution.md)。

模型提出工具名和参数后，程序先验证 JSON、路径与命令，再运行 Pre Hook。允许后由 Kernel 找到函数并执行，然后运行 Post Hook，最后整理结果。

模型下一轮收到的是一个具有 tool_call_id 的 tool 消息。这个 ID 把观察与原调用对应起来。

ToolResult 区分 success、error 和 denied，保留可用退出码。命令失败不应该只表现为一段看似正常的文本。

当前命令执行器保持严格白名单。读取、搜索和精确修改使用独立文件工具。工作区限制属于工具层策略，不是容器或 OS 沙盒。

## 节点六：Spill 与按需读取

运行 context Demo，再读 spill.py 和 tools.py 的 read_file。

```bash
python main.py --demo context --trace
```

长工具输出先保存到磁盘，上下文只放首尾预览和路径。模型可用 read_file 按行取回需要的信息；巨大单行还可以按字符偏移分页。

Spill 主要解决一条观察太大，Compact 主要解决多轮历史累积。两者都在减少未来模型请求携带的信息，但它们保留信息的位置和方式不同。

## 节点七：外部验收与返工

读 `Agent.run()` 的无工具调用分支，以及 repair 工作区中的 `check.py`。项目默认 Stop 和任务级验收的区别见 [Stop 验收](docs/execution.md)。

模型不给出工具调用时，程序才准备结束。Stop 验证器接收最终回答和工作区信息，可以 allow，也可以 block 并提供具体原因。

block 会通过一个耐久事件直接投影成用户反馈，再进入下一轮模型输入。重试次数受到上限限制，恢复会话也保留已用次数。

默认项目 Stop 只检查 Python 语法。repair Demo 和五个 eval 任务使用行为验证器，因此能检查加法结果或任务产物。一个验证器能证明什么，取决于它实际检查了什么。

## 节点八：中断与副作用

运行 resume Demo，再读 Session.recover_pending。

```bash
python main.py --demo resume --trace
```

危险的中断位置是：文件已经修改，但工具结果还没写入日志。重启后仅凭“没有工具结果”无法判断操作是否发生过。

这里采用保守恢复：已有结果可以补投影；副作用未知则补一条 ERROR 观察，要求检查文件，不能自动重复写入。它没有承诺通用的 exactly-once 执行。

新事件减少了任务、观察和 Stop 反馈的双写空隙，但无法让文件系统、网络服务和 JSONL 日志天然处于同一个原子事务。

## 节点九：子代理、Skill 和 MCP

运行 subagent Demo，然后读 `nano_agent/subagent.py` 和 `nano_agent/handoff.py`，比较 [摘要和证据交接](docs/context.md) 的返回值。

```bash
python main.py --demo subagent --trace
```

子代理拥有独立消息历史，只能读取与搜索，最后返回短摘要和聚合指标。它与父代理共享宿主环境和模型传输客户端，没有并行调度或进程级隔离。

Skill 在启动时只提供名称与简介，正文由 load_skill 工具按需取回。它解决知识装载，不是新增执行权限。

MCP 是 Model Context Protocol，提供外部工具的发现和调用协议。mcp_bridge.py 负责 SDK stdio 会话、列出工具、执行请求和清理子进程。先看 test_mcp_real_stdio_and_plugin_unload 的真实本地通信，再研究异步任务持有退出栈的原因。

## 建议阅读顺序

先读 main.py、loop.py、models.py，把一次请求和一次工具调用看完整。然后读 session.py、trace.py，理解事件如何重建下一轮输入。

接着读 hooks.py、spill.py、compaction.py，理解校验反馈和上下文取舍。最后读 skills.py、subagent.py、mcp_bridge.py，研究知识加载、子窗口和跨进程协议。

## Infra 拓展：为什么逐渐需要这些设计

最小工具 Agent 可以仅保存一组 messages，不断调用模型和工具。随着任务变长，工具输出、重复历史和外部失败开始增加成本，单纯追加消息会遇到上下文容量和恢复问题。

因此，事件日志承担耐久记录，messages 成为可替换视图；Spill 把大观察移到外存；Compact 在有限预算中选择信息；独立子窗口把探索过程与主任务隔开。这些设计共同解决信息生命周期，而不是只减少代码行数。

当模型侧推理变快，工具启动、外部校验和网络耗时可能成为更明显的开销，所以需要同时观察 TTFT、完整请求时延和 Agent 总耗时。只有确认瓶颈之后，再考虑并行读取、后台任务或更复杂的调度，才能判断新增复杂度是否有价值。
