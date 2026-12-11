# nano-agent Harness 架构与演进

本轮先制定 ARCHITECTURE_PLAN.md，再实施和复查。只修改 nano-agent，不修改 nano-vllm，不启动 GPU 推理；实验四训练优先。

## 六个边界

1. main.py 是 CLI 组装入口。make_model 负责模型类型、地址、thinking 和关闭资源。Key 只读进程环境，不保存。
2. Agent 负责开始或恢复任务，循环请求模型、执行完整工具批次、执行 Stop；不再手写各类预算和响应格式判断。
3. Context 准备消息、执行上下文策略、检查硬预算并记录可回放的请求。不变的工具 schema 大小和 hash 在创建时计算一次。
4. ModelResponse.checked 是所有模型共用的响应边界：结束状态、文本和工具批次完整有效才执行，禁止执行部分输出。
5. Budget 管理模型/工具次数、批次额度、Stop 次数、协作式时间和取消。LocalBudget 与 SharedBudget 使用相同接口。
6. ToolExecutor 是唯一工具流水线，Session 是唯一耐久事实来源。Skill、Extras、MCP 和只读 Subagent 从这些边界接入。

## 去掉和合并的内容

- 主循环中散落的轮数、工具数、Stop、时间判断，收敛到 Budget。
- _validate_calls 和大段响应格式分支，收敛到 ModelResponse.checked。
- 每轮请求装配和重复的 schema 计算，收敛到 Context。
- 恢复时无效的 AGENTS/规则前缀重建已取消；新会话才调用前缀构建函数。
- 完成使命的 Windows→WSL 迁移 CLI 已退役。relocate_log、旧日志路径绑定和保护仍保留，原命令在旧版归档中。
- README 中“nano-vllm 未接通”和“已有后端”相互冲突的入口说明合并成当前状态。

文件保护、可信 Hook、完整工具事务、Spill 原文、MCP 生命周期和旧日志读取继续保留。

## 可替换的上下文

- full / FullHistory：保留全部消息，放不下就拒绝，兼容 --no-compact。
- compact-v1 / CompactHistory：原默认方法，保留任务、最近校验、完整近期工具事务和有限历史预览。
- recent-v2 / RecentHistory：共享同一流程，但不保留旧历史预览。更省上下文，也可能失去有用证据，不保证更优。

```bash
conda activate nano-agent
cd /home/chn/nano-wsl
python main.py --demo context --context-policy compact-v1 --trace
python main.py --demo context --context-policy recent-v2 --trace
```

## 可替换的预算

- local-v1 / LocalBudget：默认保留原来的父子分别计数、分别计时。通用保护修正共用当前版本，不等于整个工程回滚。
- shared-v2 / SharedBudget：父子共享根任务总额度、截止时间和取消。子调用启动前只向父日志追加用量计数，不追加子窗口原文。

整批工具的未执行部分预留额度，子任务不能抢占父任务后续操作所需的额度。退出时释放未用预留。子调用计数已落盘后，崩溃恢复不能重新获得已用额度。

```bash
conda activate nano-agent
python main.py --demo budget --budget-policy local-v1 --trace
python main.py --demo budget --budget-policy shared-v2 --trace
```

同一个 Mock 父子任务、同样的两次模型调用上限：local-v1 的父子实际调用合计为 3；shared-v2 为 2，父任务继续请求时得到 turn_limit。actual_model_calls 展示实际总数，task_status 是真实任务状态，最外层 status=success 只表示 Demo 预期检查通过。

普通任务可选择 --budget-policy shared-v2，程序内使用 Config(budget_policy="shared-v2")。时间限制是协作式检查，不能抢占已阻塞的代码。最大时间按一次根调用计算；恢复保留调用次数，不声称实现了跨崩溃的精确累计时长。

## 当前任务流程

完整接收任务 → Budget.before_model → Context.request → 模型返回 → checked 校验 → Budget.before_tools → 工具流水线 → 持久 tool_result → 下一轮。没有工具调用时运行 Stop，allow 才结束，block 则把原因交回模型。

Pre Hook 返回后、Stop 校验后都有检查点；工具结果先保存，再停止后续工作。超长输入明确拒绝，不截掉任务尾部后继续。

## 恢复与版本

新会话记录 components.context、components.budget。恢复不指定策略就沿用记录，显式切换会拒绝，应该另开会话。没有预算字段的历史日志按 local-v1 读取，不能悄悄切入 shared-v2。

完成会话只读返回保存结果；被冻结的前缀不会因当前 AGENTS 被改动而重读。原 compact 函数接口和迁移路径兼容继续保留。

实施前完整版本：work/before-harness-redesign-20261210.tar.gz。需要原始整版行为时使用归档；平时通过组件类选择策略，不复制整个 Agent。

## 模型与验证边界

DeepSeek 默认 deepseek-flash、官方地址和 disabled thinking，显式 --thinking enabled 时保留服务端 reasoning_content 用于多轮工具交互。不能把片段当作完整工具调用。已有流式接收，本轮没有新增实时逐字展示。

适配器按服务地址读取对应凭据，DeepSeek Key 不回退发送给其他服务。提供方错误若回显当前 Key，先脱敏再进入日志。

nano-vllm 继续使用已有独立进程后端，不修改源码。本轮只用显式假引擎验证其协议和生命周期，没有重跑 GPU 推理。

原有断言继续保留；唯一有意改变的旧行为是“输入超长先截断再跑”，改为明确拒绝，并另行保留模型超长输出的 incomplete 检查。真实 DeepSeek 验证直接运行正式 CLI/工厂，不修改 SDK 方法。

## 规模口径

有效运行代码排除注释、docstring、空行，包含全部后端、Demo、附加组件和项目 Hook；测试评测单列，完整总量另报。参照 nano-vllm 主实现及自有扩展 1945 行，运行上限 2334 行。精确前后清单见验收报告，不把移动代码或少写说明当成缩减。
