# nano-vllm 阅读路线

源码目录：`/home/chn/nano-vllm`  
当前 Conda 环境：`/home/chn/env_control/envs/nano-vllm`

`example.py` 已经跑通，接下来以 `llm_engine.py` 为主线，分六轮阅读。这份路线基于当前本地代码核对。

## 第一轮：入口和配置

目的：弄清楚输入参数怎样传进引擎，以及每种配置管理什么。

快速阅读：

- [example.py](/home/chn/nano-vllm/example.py)：用户调用入口。
- [__init__.py](/home/chn/nano-vllm/nanovllm/__init__.py)：确认 `from nanovllm import LLM` 的导出关系。
- [llm.py](/home/chn/nano-vllm/nanovllm/llm.py)：`LLM` 继承 `LLMEngine`，主要实现位于父类。
- [config.py](/home/chn/nano-vllm/nanovllm/config.py)：引擎配置，例如模型路径、调度 token 预算、KV 块大小、显存利用率。
- [sampling_params.py](/home/chn/nano-vllm/nanovllm/sampling_params.py)：每条请求的生成配置，例如温度、输出长度、是否忽略 EOS。

先区分：**引擎配置管理执行资源，采样配置管理请求怎样生成和结束。**

## 第二轮：请求主循环

目的：建立整个引擎如何推进请求的运行脉络。这是当前最优先的一轮。

按顺序阅读：

1. [llm_engine.py](/home/chn/nano-vllm/nanovllm/engine/llm_engine.py)：先读 `generate()`、`add_request()`、`step()`。
2. [sequence.py](/home/chn/nano-vllm/nanovllm/engine/sequence.py)：一条请求保存哪些 token、计数和状态。
3. [scheduler.py](/home/chn/nano-vllm/nanovllm/engine/scheduler.py)：请求怎样进入等待队列，被选中执行，再更新或结束。

这一轮跟踪的主线：

**输入变成请求 → 调度出一个 batch → 执行模型 → 更新请求 → 继续下一步。**

### generate()

主要做三件事：

- 把输入逐条交给 `add_request()`。
- 在循环中不断调用 `step()`，直到请求全部结束。
- 把最终生成的 token ID 解码成文字。

先抓住“添加请求”和“循环执行”，进度条、吞吐量统计可以稍后再看。

### add_request() 与 Sequence

`add_request()` 将字符串编码成 token ID，创建 `Sequence`，再加入调度器。

先关注这些字段：

- `seq_id`：请求编号。
- `token_ids`：输入及已生成的 token。
- `num_prompt_tokens`：原始输入长度。
- `num_cached_tokens`：已经完成 KV 计算并缓存的 token 数。
- `num_scheduled_tokens`：这一步安排计算多少个 token。
- `status`：等待、运行或结束。

**Sequence 是引擎用来记录一条请求进展的对象。**

### step()

它依次执行：

1. `scheduler.schedule()`：选出本次执行的请求，并确定是否为 prefill。
2. `model_runner.call("run", ...)`：执行模型计算。
3. `scheduler.postprocess()`：更新请求、追加生成 token，并判断是否结束。

`call("run", ...)` 会动态找到 `ModelRunner.run()`。

`scheduler.py` 第一遍先看普通 prefill、decode 路径，分块 prefill 和抢占分支可以第二遍再展开。

可以在 `step()` 中打断点，跟踪一条 `seq_id`，观察 `is_prefill`、`num_tokens`、`num_cached_tokens` 的变化。

例如，没有提前遇到 EOS、没有缓存复用或分块时，一条请求输出上限为 3：完整 prefill 产生第一个输出 token，后续两次 decode 产生第二、第三个，然后请求结束。

## 第三轮：GPU 执行入口

目的：理解请求怎样被整理成模型和 GPU 需要的输入。

阅读：

- [model_runner.py](/home/chn/nano-vllm/nanovllm/engine/model_runner.py)：从 `run()` 开始，再看 `prepare_prefill()`、`prepare_decode()`、`run_model()`、`prepare_sample()`。
- [context.py](/home/chn/nano-vllm/nanovllm/utils/context.py)：记录本次计算所需的参数，例如是否为 prefill、序列长度、slot mapping、block table。

**这里的 Context 是一次计算的运行参数，不是聊天历史。**

重点观察 prefill 和 decode 的输入 token 数、位置、KV 映射信息有什么不同。

之后再回头读 `ModelRunner.__init__()`，看模型加载、预热和 KV 空间分配。第一遍采用单卡、eager 模式来理解正常执行路径。

## 第四轮：KV 管理

目的：把逻辑上的缓存块与 GPU 上的实际存储对应起来。

重点对照：

- [block_manager.py](/home/chn/nano-vllm/nanovllm/engine/block_manager.py)：块编号、空闲块、引用计数、前缀复用、分配与释放。
- `ModelRunner.allocate_kv_cache()`：真正创建 GPU 上的 KV 张量。
- [attention.py](/home/chn/nano-vllm/nanovllm/layers/attention.py)：按照映射写入 KV，并调用注意力计算。

**BlockManager 管理块的使用关系，ModelRunner 分配实际显存，Attention 使用这些数据。**

把这三个部分连起来，再回看调度器怎样处理空间不足和请求结束。

这一轮再展开 `block_table`、`slot_mapping`、块引用计数和前缀哈希之间的关系。

## 第五轮：模型和算子

目的：把推理引擎连接到 Transformer 的实际计算。

先看 [qwen3.py](/home/chn/nano-vllm/nanovllm/models/qwen3.py)，沿模型的 `forward()` 逐层跳转：

`Qwen3ForCausalLM` → `Qwen3Model` → `Qwen3DecoderLayer` → Attention、MLP。

遇到具体操作，再进入对应文件：

- [embed_head.py](/home/chn/nano-vllm/nanovllm/layers/embed_head.py)：token embedding 和词表输出投影。
- [linear.py](/home/chn/nano-vllm/nanovllm/layers/linear.py)：各种线性投影，以及并行层的组织。
- [rotary_embedding.py](/home/chn/nano-vllm/nanovllm/layers/rotary_embedding.py)：RoPE。
- [layernorm.py](/home/chn/nano-vllm/nanovllm/layers/layernorm.py)：RMSNorm。
- [activation.py](/home/chn/nano-vllm/nanovllm/layers/activation.py)：SiLU 与逐元素乘法。
- [sampler.py](/home/chn/nano-vllm/nanovllm/layers/sampler.py)：从 logits 采样出下一个 token。
- [loader.py](/home/chn/nano-vllm/nanovllm/utils/loader.py)：把模型文件中的权重加载到这些层。

`attention.py` 包含 KV 写入逻辑，但注意力计算调用了外部 FlashAttention，完整的 FlashAttention CUDA 实现不在这个文件中。

## 第六轮：性能与优化

目的：将执行流程、计算规模和性能现象联系起来。

在主流程清楚后，再展开 `capture_cudagraph()`、多卡通信等分支。

测试入口：

- [bench.py](/home/chn/nano-vllm/bench.py)：当前代码统计“总输出 token 数 ÷ 总生成时间”，尚未单独统计 TTFT。
- [nano_lab.py](/home/chn/nano-vllm/study_tools/nano_lab.py)：参数化测试入口，可调整 batch、输入长度、输出长度等条件。

先把单卡路径看清楚，再读张量并行、进程通信等分支。调度决定每次执行的计算规模和 KV 访存规模，再把这些条件与 GEMM、访存和 kernel 优化联系起来。

## 目录中其他文件的作用

- `__pycache__`：自动生成的 Python 字节码缓存，读源码时忽略。
- `environment_repair_report`、`environment_backups`、`nano_torch_pins.txt`：环境维护资料，不属于推理主流程。
- [pyproject.toml](/home/chn/nano-vllm/pyproject.toml)：项目打包和依赖声明。
- [README.md](/home/chn/nano-vllm/README.md)：项目功能和使用说明。
- `assets`：图片等资源。
- `LICENSE`：许可证。

## 当前阅读起点

先集中打开 `llm_engine.py`、`sequence.py`、`scheduler.py`，沿着一条请求跟踪 `generate()` 到 `step()` 的循环。这一轮先建立请求如何被驱动的整体认识，再逐层深入后续模块。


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
