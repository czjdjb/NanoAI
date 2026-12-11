# Agent 循环、模型与预算

[返回工程手册](../ARCHITECTURE.md) · [从 Demo 读源码](../LEARNING.md)

## 模型怎样带动 Agent 走完一轮？

**状态** 已实现

**问题** 模型每次返回一段回答或一批工具请求，宿主程序需要把这些返回接成一个可验收的任务。

**简单方案** `main.py` 组装模型和配置，`nano_agent/loop.py` 的 `Agent.run()` 负责循环。先由 Budget 检查额度，再由 Context 生成模型请求。适配器返回 `ModelResponse`，完整性由 `checked()` 检查。工具批次经额度检查后交给 `ToolExecutor`，结果进入会话并用于下一轮。普通文本响应走 [Stop 验收](execution.md)。

**切换与验证** 运行 `python main.py --demo repair --trace`，顺着模型请求、工具结果、Stop 拦截和返工读一遍。不同模型通过同一个 `complete(messages, tools)` 入口接入。Mock 适合复现固定分支，真实服务与本地子进程的使用方式见 [运行说明](../README.md) 和 [nano-vllm 适配](../NANOVLLM.md)。

**扩展方向** 给新后端补一组协议样例，覆盖正常结束、完整工具批次、截断与异常。把各服务的返回差异留在适配器里，工具继续只接收校验通过的批次。

## 父子 Agent 怎样分配调用额度？

**状态** 已实现

**问题** 父代理开一个子任务后，两边的模型请求和工具可能合计超出整次任务预期的成本。

**简单方案** `nano_agent/control.py` 提供统一接口。默认 `local-v1` 用 `LocalBudget` 分别计数和计时。可选 `shared-v2` 用 `SharedBudget` 共享根任务额度、截止时间与取消状态，并为父代理已接收但尚未执行的工具批次预留额度。时间检查在运行检查点执行。

**切换与验证** 新建两次会话，从仓库根目录分别运行：

```bash
python main.py --demo budget --budget-policy local-v1 --trace
python main.py --demo budget --budget-policy shared-v2 --trace
```

同一个 Mock 场景的父子模型调用总数分别是 3 和 2，后者的任务状态为 `turn_limit`。外层 `success` 表示 Demo 断言通过。恢复时继续使用原策略，已记账的子调用仍计入额度。

**扩展方向** 如果现有调用次数和时间无法解释成本，先在固定任务里记录每个模型及子任务的 token 用量，再考虑把成本上限加到预算接口。新口径需要明确已有会话的兼容行为。

## 怎样在最终结果之前看到模型正文？

**状态** 已实现，默认关闭。

**问题** `OpenAIModel` 会拼接文本和工具参数，再把完整结果交给 Agent。只开 `--trace` 时能看阶段事件，正文要等最终结果。

**简单方案** 启用 `--stream-events` 后，`Agent._query()` 调用 OpenAI 兼容适配器的 `complete_stream()`，为本次请求传入正文回调。`Session.notify()` 把 `model_delta` 事件送给观察器。终端在 stderr 显示带 `[draft step=…]` 的临时正文，stdout 仍是通过 Stop 后的最终结果 JSON。草稿事件不进入会话日志，回调只转发主循环的正文。工具参数先拼成完整响应并通过原校验，再执行。

**切换与验证** 在已配置凭据的 WSL 环境运行 `python main.py --stream-events --trace '用一句话解释 Agent 的 Stop Hook'`。Python 调用方可用 `Config(stream_events=True)` 并传入 `observer`。Mock 和 nano-vllm 仍用完整响应。测试里的本地流服务在观察器收到首段正文后才发结束帧，同时检查 stdout JSON、临时片段未落盘、截断工具未执行。DeepSeek 合成任务实测也收到了草稿。

**扩展方向** 如果测到瓶颈集中在长时间的只读工具，再让一个只读工具分批上报进度。先保持下一轮模型消费完整且已提交的观察，测清延迟收益后再考虑并行调度和取消。
