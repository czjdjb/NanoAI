# nano-vllm 可选外置扩展

本扩展于 2026-12-04 添加。原 `nanovllm/`、`example.py`、`bench.py`、`pyproject.toml` 不做修改，原有学习批注逐字节保留。原阅读路线只在末尾追加扩展章节。切回原入口即可运行原行为；没有全局 monkey patch，也没有安装新依赖。

## 当前实现的四项能力

1. **Continuous Batching**：`submit()` 立即返回请求句柄；驱动每轮接收新请求，完成者退出，后续请求可以在旧请求完成前加入。`start()` 提供后台驱动，多个生产者只操作线程安全命令队列。
2. **投机解码**：使用确定性的 prompt lookup，在已有 token 历史中寻找匹配后缀的已知后续片段，作为候选。没有额外草稿模型、权重下载或训练。目标模型一次前向验证多个位置；按目标概率接受候选，首次拒绝时从去除该候选的剩余概率中采样；全接受时额外采样一个 bonus token。没有匹配时退化为正常单 token 解码。
3. **Prefill + Decode 混合批处理**：同一个 `BatchPlan` 可以包含多 token 的 Prefill 片段与一个 token 的 Decode，或者包含多 token 的投机验证。一起经过模型主体和变长、分页 KV Attention，并非先执行一批 Prefill 再执行一批 Decode。
4. **CPU/GPU 流水线**：CPU 在前一批 GPU 工作尚未完成时，为另一组独立请求调度和准备下一微批。提交与收取分离，每批都有独立 pinned CPU/GPU 缓冲区和完成 Event；收取时才读取 CPU 结果。请求至多有一批在途，GPU 完成前不释放其 KV。模型操作顺序提交到同一 CUDA Stream。

投机算法的范围：若目标分布为 p，确定性候选 c 的草稿分布 q(c)=1，因此接受概率是 p(c)；拒绝后从其他 token 的 p 权重中重采样。这两条路径合成的分布仍为 p，成立于目标概率和浮点数值语义内。不同批次形状、Attention 路径与随机数消费次序可能产生数值或随机文本差异，不承诺与关闭投机时逐 token 文本一致。

`proposer=` 可注入只依赖已提交历史的确定性候选函数，签名为 `(history: tuple[int, ...], limit: int) -> tuple[int, ...]`。目前不支持随机草稿模型，因为那需要额外的 q 概率以及通用接受/残差计算。

## 文件与阅读顺序

项目根目录为 `/home/chn/nano-vllm`。先读完原主流程，再按下面顺序阅读新增文件：

1. `example_plugins.py`：独立运行入口；先提交一个请求，执行一轮后再加入其他请求。
2. `nanovllm_ext/config.py`：扩展开关、微批大小、Prefill 片段和在途批次数。
3. `nanovllm_ext/state.py`：请求句柄、增量输出、不可变批次计划，以及每批独立缓冲区/事件。
4. `nanovllm_ext/engine.py`：新请求队列、`step()`、后台驱动、提交/收取、取消和退出；原引擎不被替换或修改。
5. `nanovllm_ext/scheduler.py`：统一安排 Prefill、Decode 和 Verify，每条请求至多一个在途批次；有两类请求且预算允许时为 Prefill 保留位置。
6. `nanovllm_ext/cache.py`：继承原 `BlockManager`，入场时保守预留整个请求的最大 KV 容量，沿用引用计数及前缀缓存。只登记已经确认的完整块哈希。
7. `nanovllm_ext/speculative.py`：候选检索、指数竞争采样、确定性草稿的接受/拒绝与 bonus。
8. `nanovllm_ext/runner.py`：复用原模型、Attention、权重和 KV 分配，增加纯 CPU 输入准备、异步提交、Event 收取。显式选择验证位置并使用原 LM head 权重，绕过只读最后位置的输出限制。
9. `nanovllm_ext/__init__.py`：仅导出扩展入口、插件配置和原 `SamplingParams`，不安装补丁。
10. `study_tools/test_plugins_cpu.py`：采样分布、预算、跨块拒绝、EOS、前缀复用、在途取消和计划异常的检查。
11. `study_tools/validate_plugins.py`：真实模型 logits 对照、八种组合、GPU profiler 重叠、后台生产者和回收验证。

原 `Sequence` 无需新增字段；`RequestState` 在外部记录在途与取消状态。原 `Config` 与 `SamplingParams` 原样复用，插件选项单独传入。

## 在 5060-wsl 中运行

在项目根目录使用已有环境，无需 pip 安装：

```bash
cd /home/chn/nano-vllm
/home/chn/env_control/envs/nano-vllm/bin/python example_plugins.py
```

关闭投机，只比较调度功能：

```bash
/home/chn/env_control/envs/nano-vllm/bin/python example_plugins.py --speculative-tokens 0
```

关闭异步或混合批处理：

```bash
/home/chn/env_control/envs/nano-vllm/bin/python example_plugins.py --no-async-scheduling
/home/chn/env_control/envs/nano-vllm/bin/python example_plugins.py --no-mixed-batching
```

参数化运行示例：

```bash
/home/chn/env_control/envs/nano-vllm/bin/python example_plugins.py --speculative-tokens 3 --prefill-chunk-size 64 --micro-batch-size 2 --max-tokens 64 --memory-fraction 0.60 --seed 0
```

API 示例：

```python
from nanovllm import SamplingParams
from nanovllm_ext import LLM, PluginConfig

options = PluginConfig(
    mixed_batching=True,
    async_scheduling=True,
    speculative_tokens=3,
    micro_batch_size=2,
)
with LLM('/home/chn/huggingface/Qwen3-0.6B', plugins=options) as llm:
    # 原 generate 的输入/结果习惯仍然可用。
    results = llm.generate(['Hello'], SamplingParams(max_tokens=16))

    # 后台驱动持续接收请求；也可以不 start()，自己循环调用 step()。
    llm.start()
    first = llm.submit('Explain KV cache.', SamplingParams(max_tokens=32))
    second = llm.submit('What is prefill?', SamplingParams(max_tokens=32))
    print(first.result().text)
    print(second.result().text)
```

`handle.iter_updates()` 在后台驱动运行时可迭代增量输出；`llm.cancel(handle)` 请求取消。在途取消会等待对应 GPU Event 完成后回收 KV；`close()` 同样等待已提交工作并取消未完成请求。当前没有单独的 HTTP 服务。

## 验证与记录

```bash
cd /home/chn/nano-vllm
/home/chn/env_control/envs/nano-vllm/bin/python -B -m unittest discover -s study_tools -p test_plugins_cpu.py -v
/home/chn/env_control/envs/nano-vllm/bin/python -B -m study_tools.validate_plugins
```

真实验证记录保存在 `study_tools/plugin_extension_records/20261204T1730/`：原文件备份与 before/after 哈希、CPU 检查日志、`gpu_validation.json`、`cpu_gpu_overlap_trace.json`、独立示例日志和实现报告。GPU 测试中的固定候选用于保证接受/拒绝相关分支覆盖；独立示例使用默认 prompt lookup。

logits 验证把插件与**未修改的原缓存输入准备、模型和输出头路径**作独立对照；另行记录与完整上下文重算的差异。重复 token 压力输入下，BF16 分块缓存与完整重算在原实现中也会出现数值差异，因此不会把两者误报成逐元素相等。测试多种形状可能触发原 RMSNorm 的 Torch compile 重编译上限警告；本扩展没有修改全局编译配置。

## 明确的支持边界与权衡

- 只支持一个进程中的一份引擎、单 GPU、`enforce_eager=True`；显式传入不支持的 TP/CUDA Graph 设置会报错。原 `example.py` 和 `bench.py` 的路径保留。
- 混合批次统一使用变长 Attention，尚未实现单 token Decode 专用内核与混合 CUDA Graph 的联合优化。
- CPU/GPU 重叠针对独立微批；同一请求下一轮仍依赖上一轮结果，没有宣称消除自回归依赖，也没有让多个线程同时执行模型。
- 入场时为最大输出预留空间，避免异步在途请求因缺块而被抢占。这比按需分配更保守，可能降低并发；等待请求按队列入场，当前不做 KV 换出或抢占重算。
- 投机拒绝后回退有效 KV 长度，被拒绝位置不登记前缀哈希；物理预留空间保留至请求结束，随后安全归还。下一轮覆盖无效位置，不需要清零整块 KV。
- prompt lookup 的接受率取决于文本重复性；候选质量差时额外验证可能更慢。是否加速、延迟与吞吐如何变化，仍需针对真实负载做性能测试；功能计数与 profiler 重叠不是速度提升结论。
- 新模块随源码放置，未安装为全局包；请在项目根目录运行新增示例或用 `-m study_tools.validate_plugins` 执行验证。

