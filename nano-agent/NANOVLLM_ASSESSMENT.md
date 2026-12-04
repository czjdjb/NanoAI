# nano-vllm 接入评估

日期：2026-12-02。此次仅做轻量评估，没有修改 nano-vllm 代码、升级GPU依赖或部署长期服务。

## 已实测的内容

- nano-vllm：/home/chn/nano-vllm。
- 其独立解释器：/home/chn/env_control/envs/nano-vllm/bin/python，Python 3.12.16。
- 模型：/home/chn/huggingface/Qwen3-0.6B。
- RTX 5060，CUDA可用。单序列、enforce_eager、35%显存预算，90秒总上限。
- 基础生成：OK.<|im_end|>，3个输出Token。
- 工具调用原文：<tool_call>{"name":"read_file","arguments":{"path":"notes.txt"}}</tool_call><|im_end|>，21个输出Token。
- 初始化和两次生成共约17.76秒；这不是TTFT、吞吐或缓存收益基准。

## 当前连接边界

nano-vllm 的 LLM.generate() 返回 text/token_ids；nano-agent 的 OpenAIModel 需要HTTP流、结构化tool_calls、明确结束原因和Usage。现有nano-vllm目录没有此类HTTP服务器，观察到的8080端口对/v1/models返回302，不能据此当作可用OpenAI模型端点。

两者当前环境还分别为Python3.12与3.14，不能直接把nano-vllm装进Agent现有环境。本地生成成功说明推理环境可用，但尚未完成Agent工具循环的端到端接入。

后续如需要，可以使用独立进程/HTTP桥接，补充聊天模板、Qwen工具调用解析、EOS/长度截断判定与指标映射。本次按用户“不要太纠结”的要求止步评估，未强行实现桥接，未把原始工具文本当作已接通的Agent执行。

原始证据：work/nanovllm-probe/probe.log 和 result.json。未调用付费模型、未启动常驻进程、未修改全局代理或系统Python。
