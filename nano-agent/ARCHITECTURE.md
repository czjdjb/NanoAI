# nano-agent：小型可替换组件架构

本轮只重构 nano-agent。nano-vllm 仅作为已有推理后端及规模对照，不改其源码，不启动 GPU 推理验证；实验四训练优先。

## 一次任务的流程

CLI 组装配置、模型和 Agent。Agent 恢复 Session 后，交给所选 ContextPolicy 准备消息，再调用模型。完整响应通过结束原因与批次校验后，工具调用统一交给 ToolExecutor；工具结果持久化后返回下一轮模型。没有工具调用时由 Stop 决定结束或返工。

- Agent：调度顺序、预算检查、模型响应与 Stop 循环。
- ContextPolicy：同一个 prepare(session, budget) 接口，不同类负责不同的上下文保留策略。
- Model：MockModel、OpenAIModel、NanoVLLMModel 共用 complete(messages, tools) → ModelResponse 和 fork()。
- ToolExecutor：唯一的工具调用流水线，负责参数解析、Pre Hook、Kernel、Post Hook、Spill 和权威 tool_result。
- Tools：一个受保护的分派入口，工具名称映射到同名方法；call() 的旧字符串接口复用 execute()，不再维护另一套分支。
- Session：追加事实并投影消息、计数与任务状态。旧格式输入/Stop 消息的恢复复用同一投影函数。

没有增加图框架、插件依赖或第二套主循环。Kernel、MCP、Skill、Extras、工作区保护、会话回放及已有模型后端继续保留。

## 切换同一功能的不同实现

现在先把上下文管理做成可直接体验的组件：

- FullHistory / full：保留全部消息，超过预算直接拒绝。原 --no-compact 行为。
- CompactHistory / compact-v1：原来的默认方法。保留完整当前任务、最近 Stop 原因、完整近期工具事务和有限历史预览。
- RecentHistory / recent-v2：复用同一个压缩流程，但不保留旧历史预览。上下文通常更短，也可能失去先前证据；不能假定比 v1 更好。

在 5060-wsl 上运行：

```bash
cd /home/chn/nano-wsl
.venv/bin/python main.py --demo context --context-policy compact-v1 --trace
.venv/bin/python main.py --demo context --context-policy recent-v2 --trace
```

两个 Demo 都是明确标注的 Mock，用真实工具、Spill、压缩和会话记录展示机制，不代表模型能力。每次在新的任务目录运行，互不覆盖。

普通任务也可以选择：

```bash
.venv/bin/python main.py --mock --context-policy full "测试完整历史策略"
.venv/bin/python main.py --mock --context-policy compact-v1 "测试原压缩策略"
.venv/bin/python main.py --mock --context-policy recent-v2 "测试近期事务策略"
```

程序内选择：

```python
config = Config(context_policy="recent-v2")
agent = Agent(workspace, model, config=config)
```

新增策略时继承或实现 prepare(session, budget)，给出稳定的 name，在 CONTEXT_POLICIES 注册。主循环不添加对应的 if/else。

## 版本与恢复

新会话 session_start.components.context 记录策略。恢复时没有指定策略就读取已存选择；显式要求换策略会拒绝，应该另开会话。

没有组件字段的历史日志仍按旧规则读取，默认 compact-v1。原来的 compact(session, budget) 函数接口继续可用，保留旧实现体验。重构前完整源码、测试、评测与文档另存为 work/refactor-baseline-20261210.tar.gz。

这里尚未实现通用 profile 配置、每个功能的历史版本仓库或新的实时文字展示；本轮先把实际存在的替换点做清楚。

## 规模口径

有效运行代码使用 AST/tokenize 统计：排除注释、docstring 和空行，包含入口、全部 nano_agent 模块及项目 Hook。测试与评测单列保留，不删有效断言来压缩运行实现。

nano-vllm 的主包/入口为 1294 行、自有 nanovllm_ext 为 651 行，合计 1945 行；同样计入自有组件后，1.2 倍上限为 2334 行。

本次压缩以消除重复职责为主，新增可替换类会抵消部分行数收益；不声称净行数大幅下降。精确前后数字和分文件清单见 work/refactor-size-20261210.json。物理行数仍另外报告，不删除说明或把多条语句挤到一行。

## 验证

CPU 回归覆盖原有 117 项行为，并增加上下文类切换、冻结恢复和两种压缩 Demo 的验证。nano-vllm 适配测试使用显式假引擎，真实 GPU 推理本轮未运行。

真实模型验证使用项目分配的 DeepSeek Key，仅在交互输入与调用内存中使用，未写入项目或配置。测试使用合成文件，不发送用户项目源码。验证输出中不含 Key。
