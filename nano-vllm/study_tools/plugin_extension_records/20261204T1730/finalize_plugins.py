from pathlib import Path
import hashlib
import json
import re
from datetime import datetime
from zoneinfo import ZoneInfo

root = Path('/home/chn/nano-vllm')
record = root / 'study_tools/plugin_extension_records/20261204T1730'
before = json.loads((record / 'before.json').read_text())
after = {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in before}
route_name = next(name for name in before if name.startswith('nano-vllm') and name.endswith('.md'))
unchanged = [name for name in before if name != route_name and before[name] == after[name]]
changed = [name for name in before if name != route_name and before[name] != after[name]]
if changed:
    raise SystemExit('Original files changed unexpectedly: ' + repr(changed))
original = (record / 'original' / route_name).read_bytes()
current = (root / route_name).read_bytes()
addition = (record / 'roadmap_append.md').read_bytes()
assert current.startswith(original + addition), 'Reading roadmap original text or append mismatch'
validation = json.loads((record / 'gpu_validation.json').read_text())
assert validation['status'] == 'PASS'
for name, digest in validation['source_sha256'].items():
    assert hashlib.sha256((root / name).read_bytes()).hexdigest() == digest, 'Tested source changed: ' + name
cpu_log = (record / 'cpu_validation.log').read_text()
assert re.search(r'Ran 9 tests', cpu_log) and cpu_log.rstrip().endswith('OK')
demo = (record / 'example_plugins.log').read_text()
demo_stats = json.loads(demo[demo.rfind('\n{') + 1:])
assert demo_stats['requests_submitted'] == 3 and demo_stats['batches_submitted'] == demo_stats['batches_completed']
assert demo_stats.get('accepted_tokens', 0) > 0 and demo_stats.get('mixed_batches', 0) > 0
preservation = {
    'status': 'PASS', 'unchanged_original_files': unchanged,
    'unchanged_count': len(unchanged), 'reading_roadmap_original_bytes': len(original),
    'reading_roadmap_original_prefix_unchanged': True,
    'reading_roadmap_append_bytes': len(addition),
    'reading_roadmap_other_suffix_bytes': len(current) - len(original) - len(addition),
    'tested_extension_source_hashes_match': True,
}
(record / 'after.json').write_text(json.dumps(after, ensure_ascii=False, indent=2), encoding='utf-8')
(record / 'annotation_preservation.json').write_text(json.dumps(preservation, ensure_ascii=False, indent=2), encoding='utf-8')
(record / 'example_stats.json').write_text(json.dumps(demo_stats, ensure_ascii=False, indent=2), encoding='utf-8')
checks = validation['checks']
parity = checks['cached_and_verified_logits']
overlap = checks['actual_cpu_gpu_overlap']
stamp = datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y-%m-%d %H:%M:%S')
files = [
    ('nanovllm_ext/__init__.py', '导出插件 LLM、PluginConfig 和原 SamplingParams'),
    ('nanovllm_ext/config.py', '扩展开关、Prefill 片段、微批大小、在途批次数'),
    ('nanovllm_ext/state.py', '请求句柄、增量输出、旁路请求状态、不可变计划与每批缓冲区'),
    ('nanovllm_ext/engine.py', '动态请求队列、后台驱动、提交/收取、取消和安全退出'),
    ('nanovllm_ext/scheduler.py', 'Prefill、Decode、Verify 的统一调度与状态提交'),
    ('nanovllm_ext/cache.py', '继承原 KV 管理器，预留容量、确认后 hash 提交与回收'),
    ('nanovllm_ext/speculative.py', '确定性 prompt lookup、接受/拒绝、残差采样和 bonus'),
    ('nanovllm_ext/runner.py', '复用原模型/算子，新增 CPU 准备、CUDA Stream、Event 与多位置输出'),
    ('nanovllm_ext/README.md', '完整 API、使用方法、阅读顺序、算法与边界说明'),
    ('example_plugins.py', '独立示例，不更改原 example.py'),
    ('study_tools/test_plugins_cpu.py', '9 项 CPU 正确性检查'),
    ('study_tools/validate_plugins.py', '真实 GPU 数值/组合/生命周期/profiler 验证'),
]
file_lines = '\n'.join(f'- `{root / name}`：{description}。' for name, description in files)
text = f'''# nano-vllm 外置扩展改动说明

完成核对时间：{stamp}（北京时间）。目标：`5060-wsl:/home/chn/nano-vllm`。

## 原有批注与代码保留

- `nanovllm/` 全部原 Python 文件、原 `example.py`、`bench.py`、`pyproject.toml`，共 {len(unchanged)} 个跟踪文件，SHA-256 与开始前完全一致。
- `nano-vllm阅读路线.md` 只在末尾追加“第七轮：可选外置扩展”。原来的 {len(original)} 字节全部原样保留，包含全部原文、批注、空行、标点与原链接。
- 新实现没有全局 monkey patch；原入口继续使用原行为。新增代码没有安装新包、下载模型、修改 VS Code/网络/环境管理配置，也没有留下运行中的后台服务。
- 开始前备份在 `{record / 'original'}`；核对结果在同目录的 `before.json`、`after.json`、`annotation_preservation.json`。

## 连续批处理

新增线程安全 `submit()`/`cancel()` 命令队列、请求句柄、增量输出、手动 `step()` 与后台 `start()`。后续请求能在已有请求完成前加入；多个生产者不直接并发修改 Scheduler。原 `generate()` 的输入/结果使用习惯也保留在扩展入口中。

## 投机解码

本次实现的是**确定性 prompt lookup 候选 + 目标模型多位置验证**，无需额外草稿模型。包括按目标概率接受、首次拒绝后的残差采样、全部接受后的 bonus、EOS/长度终止、KV 有效长度回退和前缀 hash 保护。没有候选时正常 Decode。不是额外小模型版/EAGLE/Medusa。

默认真实示例运行中，提出 {demo_stats['proposed_tokens']} 个候选，接受 {demo_stats['accepted_tokens']} 个，发生 {demo_stats['verification_batches']} 个含验证的批次。这只是功能证据，不是加速比。

## Prefill + Decode 混合批处理

同一个计划内组合 Prefill 片段、单 token Decode 或多 token Verify，一起经过模型主体及变长分页 Attention。保留 Prefill 席位与 token 预算，避免简单地先跑两批冒充混合。原 Attention/CUDA kernel 没有修改。

## CPU/GPU 异步调度

GPU 执行上一微批时，CPU 为独立请求的下一微批调度和准备输入。每批独立缓冲区与 Event，提交阶段不立即 `.tolist()`，Event 完成后才收取结果和回收 KV。模型按序提交到一条 CUDA Stream，同一请求至多一批在途，仍保留自回归依赖。

真实 profiler 记录了 {overlap['gpu_kernels']} 个 GPU kernel 事件；{overlap['cpu_prepare_ranges']} 个 CPU 调度/准备区间中，{overlap['overlapping_cpu_ranges']} 个与实际 GPU kernel 时间区间重叠。最大同时在途批次数为 {overlap['stats']['max_inflight_batches']}。这些数据证明发生重叠，不代表端到端一定更快。

## 新增文件

{file_lines}

此外，`{record}` 存放原文件备份、哈希、CPU/GPU 验证日志、实现报告、示例统计和 profiler trace；早期诊断日志保留在此目录，不属于运行主流程。

唯一修改的原文件：`{root / route_name}`，采用追加方式补充新文件用途、新旧关系、推荐阅读顺序、功能开关、运行路径和支持边界。

## 实际验证

- CPU：9 项检查全部通过，覆盖真实采样函数的统计分布、全接受/拒绝/bonus、预算、混合计划、跨块拒绝、EOS、共享前缀、在途取消和异常计划原子性。
- GPU：混合开/关 × 异步开/关 × 投机 0/3，共 8 种组合全部通过。动态到达、多生产者、非法输入恢复、KV/引用计数/请求状态回收均通过。
- GPU：接受全部候选、拒绝、bonus 分支通过；测试使用确定性人工候选保证分支覆盖，默认示例另外使用 prompt lookup。
- 数值：{parity['compared_logit_rows']} 行 Prefill/Decode/Verify logits 对照未修改的原缓存输入准备、模型及输出头，最大绝对差 {parity['vs_original_cached_max_absolute_error']}。
- 对照完整上下文重算时，重复 token 压力输入下最大 logit 绝对差 {parity['full_context_recompute_max_absolute_difference']}，最大概率 L1 差 {parity['full_context_recompute_max_probability_l1']:.6f}；未修改的原缓存路径也有相同偏差。本报告没有将 BF16 完整重算与分块缓存宣称为逐元素相等，也不承诺不同模式随机文本逐字相同。
- 实际 profiler 重叠检查通过；在途取消后安全归还、提交中途异常后的 close、构造失败时默认 dtype/device/Sequence 状态及进程组恢复、关闭后重建引擎均通过。
- 原代码内部 RMSNorm 的 `torch.compile` 在多形状回归中出现重编译上限警告，之后回退执行；未修改编译器全局配置，功能检查通过。
- 最终被测新增源文件 SHA-256 已写入 `gpu_validation.json`，收尾时逐项核对与当前文件完全一致。
- 独立示例：3 条真实中文请求全部完成，共 {demo_stats['batches_completed']} 个批次，其中 {demo_stats['mixed_batches']} 个混合批次。

## 当前边界

- 当前是单卡 Eager 扩展；传入 TP 或 `enforce_eager=False` 会明确报错。原版 CUDA Graph/TP 路径原样保留。
- 混合批次统一走变长 Attention，尚未联合优化 Decode 专用路径与混合 CUDA Graph。
- KV 在入场时按最大输出保守预留，拒绝时回退有效长度，物理预留保留到结束；当前没有换出或抢占重算，因此可能降低并发显存利用率。
- prompt lookup 的候选质量取决于重复性，差候选可能使推理更慢；未做正式吞吐/延迟基准，不报告速度提升。
- 没有新增 HTTP 服务；支持 Python 队列式提交、后台驱动及增量输出。请在项目根目录运行新增入口；扩展未安装为全局包。

## 启动命令（在 5060-wsl 的 Bash 中）

```bash
cd /home/chn/nano-vllm
/home/chn/env_control/envs/nano-vllm/bin/python example_plugins.py --max-tokens 64
```

关闭某项能力：`--speculative-tokens 0`、`--no-mixed-batching`、`--no-async-scheduling`。

复跑验证：

```bash
cd /home/chn/nano-vllm
/home/chn/env_control/envs/nano-vllm/bin/python -B -m unittest discover -s study_tools -p test_plugins_cpu.py -v
/home/chn/env_control/envs/nano-vllm/bin/python -B -m study_tools.validate_plugins
```
'''
(record / 'REPORT.md').write_text(text, encoding='utf-8')
print(json.dumps({'annotation_preservation': preservation, 'gpu_status': validation['status'],
                  'example_stats': demo_stats, 'report': str(record / 'REPORT.md')}, ensure_ascii=False, indent=2))
