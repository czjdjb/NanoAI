# 实测交付记录

日期：2026-12-02（Asia/Hong_Kong）。所有项目、仓库、依赖环境、缓存和本次运行产物均写在D盘。

## 交付范围与限制

项目 D:/nano-agent，参考目录 D:/nano-agent-refs。
核心物理行(main.py+nano_agent/*.py)：1013。
Python 3.14.9；pytest 9.2.0；openai 2.54.0；mcp 1.30.0；pydantic 2.14.4。
已实际安装 editable 包，安装记录 work/install-editable.log。
DeepSeek和本地GPU推理服务未实测：本次没有提供密钥或启动对应服务；精确联调命令在README.md。
工具层约束不等同OS沙盒；不支持多个进程并发写同一日志。

## 阶段1：真实下载结果

```json
[
  {
    "repo": "SWE-agent/mini-swe-agent",
    "status": 0,
    "reason": "",
    "commit": "04d809ceab9df28f9adaed044884180159172930",
    "object_bytes": 799235
  },
  {
    "repo": "1rgs/nanocode",
    "status": 128,
    "reason": "",
    "commit": "",
    "object_bytes": 799235
  },
  {
    "repo": "shareAI-lab/learn-claude-code",
    "status": 128,
    "reason": "",
    "commit": "",
    "object_bytes": 799235
  },
  {
    "repo": "HabitGraylight/NanoHarness",
    "status": 128,
    "reason": "",
    "commit": "",
    "object_bytes": 799235
  },
  {
    "repo": "ASSERT-KTH/nano-agent",
    "status": 128,
    "reason": "",
    "commit": "",
    "object_bytes": 799235
  },
  {
    "repo": "deepseek-ai/deepseek-harness",
    "status": 128,
    "reason": "",
    "commit": "",
    "object_bytes": 799235
  }
]
```

Git对象共799235 bytes，参考目录（含工作树与日志）2407848 bytes，约2.30MiB；磁盘量不是精确网络流量。
其余五仓库均明确未读；失败日志完整保留。deepseek-harness没有全量克隆。

## 阶段2：只读调研与DESIGN

六个仓库各派一个独立只读Subagent，主对话不通读源码。
mini-swe-agent读取：AGENTS.md、pyproject.toml；src/minisweagent下的__init__.py、__main__.py、exceptions.py、run/mini.py、agents/default.py、agents/interactive.py、models/__init__.py、models/litellm_model.py、models/utils/actions_toolcall.py、models/utils/cache_control.py、environments/local.py。
借鉴模型→动作→观察循环与调用标识；其他五仓库无法取得，相关机制依需求独立实现，未伪造源码摘要。
DESIGN.md落盘后，编码与审查均不再读取参考源码，仅使用设计及本项目源码。
设计明确：事件驱动投影、冻结前缀、三道Context防线、三段Hook协议、只读子窗口、MCP同task生命周期、全因子实测与缺失指标N/A。

## 阶段3：独立审查与修复

独立只读审查提出7项，均已用失败→修复→通过的测试验证：
NTFS ADS别名、校验器/自定义配置保护、巨大单行offset回读、UTF8残缺尾行、首事件残缺、MCP完整schema、MCP启动超时取消。
本次无遗留审查项。Windows沙盒禁止创建符号链接/目录联接，最终测试如实使用实际绝对路径、规范化越界路径与NTFS别名拒绝验证，不把未执行的链接创建宣称为通过。

## 阶段4：七项强制机制的证据

| 机制 | 通过的关键行为测试 |
|---|---|
| Pre拦截与宿主无损 | test_pre_hook_denies_without_host_damage（4组，含rm -rf、解释器-c、越界写入、内部日志写入）；sentinel原样 |
| Spill与回读 | test_spill_preview_and_line_readback；test_spill_giant_line_can_read_middle_with_offset |
| Post处理 | test_post_hook_transforms_real_tool_result；test_long_post_hook_does_not_destroy_spill_original |
| Stop返工与上限 | test_stop_block_injects_reason_and_repair_then_allows；test_stop_retry_limit_is_finite |
| Subagent隔离 | test_subagent_isolated_readonly_and_parent_log_small（正文标记不入父日志） |
| Compact与固定前缀 | test_compaction_reduces_context_preserving_prefix_and_pairs；静态/动态线上前缀测试 |
| CLI断点恢复 | test_cli_resume_from_interrupted_log；残缺日志/UTF8/首行/孤立工具调用恢复测试 |

另有真实SDK stdio子进程、本地SSE流式响应/usage/缓存字段、插件安装/回滚/卸载、5任务40次attempt评测测试。

### Compact额外实测

```json
{
  "before_token_upper_bound": 185703,
  "after_token_upper_bound": 3946,
  "reduction_percent": 97.88,
  "prefix_equal_bytes": true,
  "prefix_sha256_before": "f93f45d7a85351c636fcb17bde7971de687e012217580c146ad861de491dfe72",
  "prefix_sha256_after": "f93f45d7a85351c636fcb17bde7971de687e012217580c146ad861de491dfe72",
  "core_line_counts": {
    "main.py": 80,
    "nano_agent\\compaction.py": 51,
    "nano_agent\\hooks.py": 88,
    "nano_agent\\kernel.py": 95,
    "nano_agent\\loop.py": 226,
    "nano_agent\\mcp_bridge.py": 97,
    "nano_agent\\session.py": 86,
    "nano_agent\\skills.py": 46,
    "nano_agent\\spill.py": 30,
    "nano_agent\\subagent.py": 23,
    "nano_agent\\tools.py": 189,
    "nano_agent\\__init__.py": 2
  },
  "core_physical_lines": 1013
}
```

这里是保守token上界下降97.88%，不冒充真实模型tokenizer计数。

### pytest -v完整真实输出

命令：D:/nano-agent/.venv/Scripts/pytest.exe -v，退出码0。

```text
============================= test session starts =============================
platform win32 -- Python 3.14.9, pytest-9.2.0, pluggy-1.7.0 -- D:\nano-agent\.venv\Scripts\python.exe
cachedir: .pytest_cache
rootdir: D:\nano-agent
configfile: pyproject.toml
testpaths: tests
plugins: anyio-4.16.0
collecting ... collected 47 items

tests/test_core.py::test_kernel_middleware_unloads_and_tools_are_sorted PASSED [  2%]
tests/test_core.py::test_session_append_only_resume_and_torn_tail PASSED [  4%]
tests/test_core.py::test_session_recovers_orphan_without_reexecuting PASSED [  6%]
tests/test_core.py::test_pre_hook_denies_without_host_damage[run_shell-args0] PASSED [  8%]
tests/test_core.py::test_pre_hook_denies_without_host_damage[run_shell-args1] PASSED [ 10%]
tests/test_core.py::test_pre_hook_denies_without_host_damage[write_file-args2] PASSED [ 12%]
tests/test_core.py::test_pre_hook_denies_without_host_damage[write_file-args3] PASSED [ 14%]
tests/test_core.py::test_normalized_and_absolute_escape_are_denied PASSED [ 17%]
tests/test_core.py::test_spill_preview_and_line_readback PASSED          [ 19%]
tests/test_core.py::test_post_hook_transforms_real_tool_result PASSED    [ 21%]
tests/test_core.py::test_stop_block_injects_reason_and_repair_then_allows PASSED [ 23%]
tests/test_core.py::test_stop_retry_limit_is_finite PASSED               [ 25%]
tests/test_core.py::test_invalid_hook_json_fails_closed PASSED           [ 27%]
tests/test_core.py::test_subagent_isolated_readonly_and_parent_log_small PASSED [ 29%]
tests/test_core.py::test_compaction_reduces_context_preserving_prefix_and_pairs PASSED [ 31%]
tests/test_core.py::test_skill_index_only_and_explicit_load PASSED       [ 34%]
tests/test_core.py::test_static_and_dynamic_wire_prefix PASSED           [ 36%]
tests/test_core.py::test_hard_limits_report_errors_instead_of_crashing PASSED [ 38%]
tests/test_core.py::test_file_tools_edit_glob_grep_and_safe_shell PASSED [ 40%]
tests/test_core.py::test_cli_resume_from_interrupted_log PASSED          [ 42%]
tests/test_core.py::test_mcp_unconfigured_is_empty PASSED                [ 44%]
tests/test_core.py::test_read_single_giant_line_is_bounded PASSED        [ 46%]
tests/test_core.py::test_torn_tail_already_has_newline_is_resumable_twice PASSED [ 48%]
tests/test_core.py::test_mcp_real_stdio_and_plugin_unload PASSED         [ 51%]
tests/test_core.py::test_resume_rejects_different_schema PASSED          [ 53%]
tests/test_core.py::test_long_post_hook_does_not_destroy_spill_original PASSED [ 55%]
tests/test_core.py::test_compact_retains_newest_task_and_stop_reason PASSED [ 57%]
tests/test_core.py::test_plugin_install_rolls_back_and_cleanup_runs PASSED [ 59%]
tests/test_core.py::test_invalid_limits_have_clear_errors[options0] PASSED [ 61%]
tests/test_core.py::test_invalid_limits_have_clear_errors[options1] PASSED [ 63%]
tests/test_core.py::test_invalid_limits_have_clear_errors[options2] PASSED [ 65%]
tests/test_core.py::test_invalid_limits_have_clear_errors[options3] PASSED [ 68%]
tests/test_core.py::test_cli_invalid_limits_prints_clean_error PASSED    [ 70%]
tests/test_core.py::test_resume_torn_utf8_tail_preserves_bytes PASSED    [ 72%]
tests/test_core.py::test_spill_giant_line_can_read_middle_with_offset PASSED [ 74%]
tests/test_core.py::test_mcp_keeps_full_json_schema_refs PASSED          [ 76%]
tests/test_core.py::test_ntfs_aliases_cannot_bypass_validator_protection PASSED [ 78%]
tests/test_core.py::test_hook_protects_script_and_module_entry_files PASSED [ 80%]
tests/test_core.py::test_torn_first_event_resumes_twice PASSED           [ 82%]
tests/test_core.py::test_nonzero_hook_keeps_block_reason PASSED          [ 85%]
tests/test_core.py::test_mcp_startup_timeout_cancels_owner_thread PASSED [ 87%]
tests/test_core.py::test_custom_hook_config_is_protected PASSED          [ 89%]
tests/test_core.py::test_schema_wire_order_independent_of_registration_dict_order PASSED [ 91%]
tests/test_eval.py::test_mock_eval_runs_all_tasks_and_reports_measured_metrics PASSED [ 93%]
tests/test_transport.py::test_openai_stream_tool_deltas_usage_and_ttft[cache_usage0-80] PASSED [ 95%]
tests/test_transport.py::test_openai_stream_tool_deltas_usage_and_ttft[cache_usage1-60] PASSED [ 97%]
tests/test_transport.py::test_openai_stream_tool_deltas_usage_and_ttft[cache_usage2-None] PASSED [100%]

============================= 47 passed in 16.80s =============================

```

### python evals/run_eval.py --mock完整真实输出

命令：D:/nano-agent/.venv/Scripts/python.exe evals/run_eval.py --mock，退出码0。

```text
MOCK: scripted behavior; tokens estimated; TTFT is local replay time; cache N/A.

| Stop | Subagent | Prefix | Pass@1 | Tokens | TTFT ms | Cache hit |
|---|---|---|---:|---:|---:|---:|
| on | on | static | 5/5 (100%) | 61628 | 0.104 | N/A |
| on | on | dynamic | 5/5 (100%) | 61878 | 0.122 | N/A |
| on | off | static | 5/5 (100%) | 36680 | 0.112 | N/A |
| on | off | dynamic | 5/5 (100%) | 36930 | 0.117 | N/A |
| off | on | static | 0/5 (0%) | 46586 | 0.115 | N/A |
| off | on | dynamic | 0/5 (0%) | 46736 | 0.112 | N/A |
| off | off | static | 0/5 (0%) | 20632 | 0.118 | N/A |
| off | off | dynamic | 0/5 (0%) | 20782 | 0.106 | N/A |

Raw sessions: D:\nano-agent\work\eval-runs\e8d2f4bc8ee64a02807bf3da24d32f64

```

Mock先写错、Stop推动脚本修复，Pass@1结果仅验证机制。Tokens为估计；TTFT为本机重放耗时；缓存全部N/A；没有API费用，也没有声称测得真实缓存加速。

### CLI实测

```json
{
  "status": "success",
  "answer": "Mock completed. No remote model was called.",
  "session": "D:\\nano-agent\\.nano_agent\\sessions\\5bbab7be55de42249cab56c422d4ca3a\\session.jsonl",
  "metrics": [
    {
      "prompt_tokens": 1356,
      "completion_tokens": 19,
      "cached_tokens": null,
      "estimated": true,
      "ttft_ms": 0.10200007818639278
    }
  ]
}

```

完整环境冻结清单见work/environment-freeze.txt；后续DeepSeek/vLLM/SGLang安装和联调命令见README.md对应部分。


## 2026-12-02 19:20 核心升级实测（当前版本）

本节是当前版本证据，前面的首次交付结果保留为历史。用户取消原 1000–1400 行限制；当前 `main.py + nano_agent/*.py` 为 **1618 物理行**，不包含测试、评测与文档。

### 来源与主要变化

五个缺失参考仓库已下载并实际定点阅读。完整 commit、已读文件及未采用的部分见 DESIGN.md 的 19:20 核心优化章节；不冒充重新阅读当前不存在的 mini-swe-agent 工作树。

修复完整任务被压缩丢弃、旧日志输入双写空隙、模型 length/不完整流错误判成功。增加原子事件消息投影、旧日志恢复、预算恢复、明确 ToolResult 和 ModelResponse、实时 Pre/Post/Stop 追踪、只读日志回放和实际请求重建。移除新前缀中与 API tools 参数重复的完整 Schema。增加四个独立 Mock Demo、中文 LEARNING.md、单任务基线/重复/打乱顺序和完整 Agent 耗时。

### 修改前备份与环境

- 备份：`work/backups/nano-agent-before-20261202-1920.zip`，ZIP 完整性检查通过；不含用户运行数据，未删除原有数据。
- 项目自己的 `.venv` 已恢复；解释器 `D:/nano-agent/.venv/Scripts/python.exe`，Python 3.13.9。
- pytest 9.2.0、openai 2.54.0、pydantic 2.14.4、mcp 1.30.0。
- 安装、缓存和临时文件位于 D 盘，未修改全局 Python、Git 或代理配置。本地套接字测试在沙盒外执行。

### 完整测试

实际命令使用项目 `.venv` 执行 `python -m pytest -v -p no:cacheprovider --basetemp <本轮独立临时目录>`，退出码 0：

```text
85 passed in 21.17s
```

原 47 项保留，其中硬输出截断用例将完成状态期望从 success 修正为 incomplete，原有 TRUNCATED 内容检查保留。新增 38 个参数化测试条目。完整原始输出：`work/validation-20261202-1920/pytest-final.log`。

覆盖完整长任务保留、放不下时明确拒绝、上一任务回答不越过新请求、原子用户/结果/Stop投影、旧输入/工具结果/Stop双写空隙、已结束旧会话不重跑、length/缺少结束帧/硬输出截断不执行工具、模型/工具/Stop预算恢复、协作时限、观察者故障隔离、追踪不打印原始文件、静态/动态请求 hash 回放、四个 Demo，以及原 MCP SDK 子进程与本地 SSE 测试。

### CLI Demo、回放与评测

四个实际 CLI Demo 均退出 0：repair 的 4 项检查、context 的 5 项、resume 的 4 项、subagent 的 4 项，共 **17/17**。命令为 `python main.py --demo <名称> --trace`，各自在新的 `.nano_agent/demos/` 工作区运行。

`main.py --replay <repair日志> --step 4` 成功重建输入，前缀和工具 hash 匹配，消息中实际包含 Stop 失败原因；只读回放不执行工具。

`python evals/run_eval.py --mock` 的八组、40次 attempt 实际完成；Stop开启的四组各5/5，关闭的四组各0/5。完整 Markdown、JSON 与会话路径见 `work/validation-20261202-1920/mock-eval.*`。这仍是脚本化机制验证：Token估算、TTFT为本机重放、缓存全部N/A，不能推导真实模型性能。单任务基线、重复次数和随机顺序另有自动测试。

### 项目 Stop 校验

通过项目 hooks.json 配置调用 Hooks.stop，实际返回：

```json
{
  "decision": "allow",
  "reason": "Python syntax checks passed; add task-specific acceptance checks for behavior."
}
```

该默认校验只检查语法；行为验收由上面的 pytest、Demo 和任务 grader 提供。

### 仍然明确保留的边界

没有调用付费模型，没有实测 DeepSeek/vLLM/SGLang 的能力、TTFT或缓存加速。工具约束不等于 OS 沙盒；只支持单日志单写入者；时限是协作式而非抢占式；子代理仍同步、只读和独立历史。新读取器兼容旧日志，新日志不保证能被旧版程序正确读取。固定前缀在会话内保持不变，新会话使用改进后的前缀布局。
