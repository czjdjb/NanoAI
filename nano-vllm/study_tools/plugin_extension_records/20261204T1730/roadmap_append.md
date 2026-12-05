

## 第七轮：可选外置扩展（2026-12-04 新增）

本节为追加内容；上方原文与原有批注原样保留。原 `nanovllm/`、`example.py`、`bench.py`、`pyproject.toml` 均未修改。可以继续按原路线读基础版本，之后再读这里；原有 `Sequence`、`Config`、`SamplingParams` 仍然适用。

新增的入口是 `/home/chn/nano-vllm/example_plugins.py`，完整说明是 `/home/chn/nano-vllm/nanovllm_ext/README.md`。扩展通过新类显式组装，不修改原模块的全局引用，也不会因为导入插件就自动改变原 `LLM`。

### 新文件与原代码的关系

- `/home/chn/nano-vllm/nanovllm_ext/__init__.py`：扩展包导出入口，对应原包的导出作用。
- `/home/chn/nano-vllm/nanovllm_ext/config.py`：只保存新增开关、Prefill 片段、微批大小和在途批次数；原 `config.py` 不需要增加这些字段。
- `/home/chn/nano-vllm/nanovllm_ext/state.py`：在原 `Sequence` 外保存请求句柄、在途状态、不可变批次计划和缓冲区生命周期；避免更改原 `sequence.py` 的批注与数据结构。
- `/home/chn/nano-vllm/nanovllm_ext/engine.py`：对应原 `llm_engine.py` 的入口/循环职责，新增请求队列、动态加入、后台驱动、批次提交与收取、取消和安全退出。
- `/home/chn/nano-vllm/nanovllm_ext/scheduler.py`：对应原调度器，单批可以选 Prefill、Decode、Verify；记录哪些请求正在 GPU 上执行，保证同一请求不被重复提交。
- `/home/chn/nano-vllm/nanovllm_ext/cache.py`：继承原 `BlockManager`，保留原引用计数和前缀复用机制，增加入场前的最大 KV 容量预留与确认后的 hash 提交。
- `/home/chn/nano-vllm/nanovllm_ext/speculative.py`：确定性 prompt lookup 草稿及接受/拒绝采样。没有新增草稿模型，不需要下载权重；没有候选时正常 Decode。
- `/home/chn/nano-vllm/nanovllm_ext/runner.py`：继承原 `ModelRunner`，复用原 Qwen3、Attention、权重和 KV 分配；新增 CPU 输入准备、CUDA Stream 提交、Event 收取和多位置输出投影。
- `/home/chn/nano-vllm/example_plugins.py`：独立示例，原 `example.py` 继续保留。
- `/home/chn/nano-vllm/study_tools/test_plugins_cpu.py`：不加载模型的预算、采样、KV 回退、EOS、复用、取消和异常检查。
- `/home/chn/nano-vllm/study_tools/validate_plugins.py`：真实模型数值对照、四项功能的组合、后台请求、GPU profiler 和资源回收检查。
- `/home/chn/nano-vllm/study_tools/plugin_extension_records/20261204T1730/`：本次原文件备份、哈希、验证报告、profiler trace 和诊断记录，不属于推理主流程。

### 推荐阅读顺序

先看新示例如何创建 `PluginConfig` 和扩展 `LLM`；接着读 `state.py` 中的 `RequestState`、`WorkItem`、`BatchPlan`；再沿 `engine.py` 的 `submit()`、`step()`、`_retire()` 追踪一次请求。之后读新调度器的 `schedule()` 与 `complete()`，理解“已提交到 GPU”和“CPU 已确认结果”的区别。

再读 `runner.py` 的 `prepare()`、`submit()`、`collect()`，对照原 `prepare_prefill()`。混合批次中，Decode 是查询长度为 1 的请求，Prefill 是查询长度为一段输入的请求；它们使用各自的长度、位置与 KV 映射，共同经过模型前向。扩展输出头显式选择需要采样的位置，投机验证可以一次读取多个位置，不修改原输出头。

最后读 `speculative.py` 和 `cache.py`：候选被拒绝后只提交接受前缀的有效 KV 长度，未接受数据不进入前缀哈希；预留空间留到请求结束再归还。当前通过预留最大输出容量避免中途缺块，代价是并发显存利用更保守。

### 开关、运行与支持边界

在 5060-wsl 中执行：

```bash
cd /home/chn/nano-vllm
/home/chn/env_control/envs/nano-vllm/bin/python example_plugins.py
```

`--speculative-tokens 0` 关闭投机；`--no-mixed-batching` 关闭混合批处理；`--no-async-scheduling` 将在途批次限制为 1。API 使用 `from nanovllm_ext import LLM, PluginConfig`，采样参数仍可使用原 `from nanovllm import SamplingParams`。

此版只实现单卡 Eager，未接入混合 CUDA Graph、TP 或额外草稿模型。异步重叠发生在独立请求的微批之间：GPU 执行上一微批时，CPU 为下一微批调度和准备输入；同一请求仍等待上轮结果。GPU Event 完成后才能读取结果或回收在途请求的 KV。它与在函数外加 `async` 的作用不同。

验证命令：

```bash
/home/chn/env_control/envs/nano-vllm/bin/python -B -m unittest discover -s study_tools -p test_plugins_cpu.py -v
/home/chn/env_control/envs/nano-vllm/bin/python -B -m study_tools.validate_plugins
```

性能结论需要单独测量。示例统计功能是否发生，profiler 检查实际重叠，不把这些计数直接等同于吞吐提升。数值验证以未修改的原缓存路径作为基准，并另行记录 BF16 完整重算差异，未承诺不同模式的随机文本逐字相同。
