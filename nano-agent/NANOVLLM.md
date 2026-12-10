# nano-agent 接入 nano-vllm

适配代码全部位于 nano-agent。nano-vllm 使用原来的源码、模型权重和 Python 环境，不安装到 Agent 的 Python 环境，也不增加 HTTP 服务或 API key。

## 运行方式（5060-wsl）

```bash
cd /home/chn/nano-wsl
.venv/bin/python main.py \
  --backend nano-vllm \
  --nano-vllm-repo /home/chn/nano-vllm \
  --nano-vllm-python /home/chn/env_control/envs/nano-vllm/bin/python \
  --model /home/chn/huggingface/Qwen3-0.6B \
  --max-output-tokens 512 \
  --no-subagents \
  --trace \
  'Read README.md and summarize this project briefly.'
```

`--workspace` 指定 Agent 可以读写的任务目录；nano-vllm 源码路径与任务工作区是两件事。上面的路径通过命令参数传入，适配器不写死机器路径。原有 OpenAI 兼容后端和 `--mock` 保持默认行为。

## 数据流

1. Agent 主进程使用 Python 3.14，继续负责工具、Hooks、Session、Extras 和上下文策略。
2. 首次模型调用时启动 Python 3.12 子进程，只加载一次 nano-vllm 与模型。
3. 标准输入输出传递带请求 ID 的 JSONL；推理诊断输出单独收集。
4. 子进程用模型自带聊天模板转换 messages/tools，关闭 Qwen3 thinking，调用原始 `LLM.generate()`。
5. 根据实际 token IDs 判断 EOS 或长度截断，将完整 Qwen `<tool_call>` JSON 转成 Agent 的标准工具调用。
6. Agent 按原有边界执行工具，将结果交回同一推理进程。结束、异常或超时后关闭本任务创建的子进程。

## 当前边界

- 针对现有 Qwen3 模型的聊天模板与工具调用格式；不是所有模型通用的解析器。
- 单 GPU、单序列、eager 模式，默认最大长度 4096、显存预算 0.35、温度 0.1。可通过 `--nano-vllm-max-model-len`、`--nano-vllm-memory`、`--nano-vllm-temperature` 调整。
- nano-vllm 禁止温度为零，适配器提前检查。默认单次启动/请求等待 120 秒，可通过 `--nano-vllm-timeout` 调整。
- 主循环保留原来的 UTF-8 字节预算；子进程发送推理前再用真实聊天模板/tokenizer 检查 prompt + output reserve，不截掉任务内容。较长任务需调整预算或拆分。
- 生成暂不流式：TTFT 为 null。输入、输出 token 数来自实际 token IDs；缓存命中率没有对外指标，记 null，不伪造。
- 缺少 EOS、残缺或重复键 JSON、未知工具、部分有效部分损坏的调用批次都不会执行工具。
- `fork()` 共用无聊天历史的串行推理通道，以支持现有同步只读 Subagent；尚无推理并发调度。
- 不自动重试推理错误；超时或引擎异常后关闭实例，避免遗留序列污染后续任务。
- 这不是操作系统级工具沙盒，原有工作区和 Hook 保护继续生效。

验证证据保存在 `work/nanovllm-integration-20261210/`。适配前后会比较 nano-vllm 仓库的非缓存文件内容 hash，确认用户原有源码和笔记未被修改。
