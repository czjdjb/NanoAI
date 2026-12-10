# nano-wsl：WSL 运行入口

工作区：`/home/chn/nano-wsl`。Python 包名仍为 nano_agent。

```bash
cd ~/nano-wsl
source .venv/bin/activate
python main.py --demo repair --trace
python main.py --demo context --trace
python main.py --demo resume --trace
python main.py --demo subagent --trace
```

## 测试与学习

```bash
python -m pytest -v
python evals/run_eval.py --mock
```

学习路线见 LEARNING.md，架构与接口见 DESIGN.md。Windows 原使用说明保存在 README_WINDOWS.md；当前机器请使用本页 Bash 命令。

## Windows 会话路径已修复

实际运行与评测目录的89个旧会话已追加 workspace_relocated 事件；44个已有Linux会话无需修改，pytest历史夹具保留为历史。原日志字节和system前缀均未改写，备份与迁移清单见 work/workspace-relocation.json。

恢复时使用该日志迁移后的实际工作区；Demo、评测工作区通常不是项目根目录：

```bash
python main.py --mock --workspace '/迁移后的原工作区' --resume '/实际路径/session.jsonl'
```

已结束会话返回保存结果，不重复调用模型；未完成会话可以继续。原运行的工具开关和可信Hook/MCP配置仍需保持匹配。旧工具参数中的 Windows 绝对路径可通过日志中明确记录的别名映射到对应 Linux 工作区，越界、内部状态和校验器写保护仍然有效。

只读回放仍保留当时真实的历史内容，出现旧Windows路径不表示运行路径仍错误：

```bash
python main.py --replay '/实际路径/session.jsonl'
python main.py --replay '/实际路径/session.jsonl' --step 4
```

当前虚拟环境为 .venv，完整 Windows 环境副本保存在 .venv-windows。源码和会话在WSL上完成修复；Windows原目录未改动。

## nano-vllm 评估

已有 nano-vllm 的离线推理和Qwen3工具调用文本生成已实测成功，详情见 NANOVLLM_ASSESSMENT.md。
当前 nano-agent 的真实模型适配器使用 OpenAI 兼容HTTP接口；nano-vllm目前只有 Python generate()，没有对应HTTP服务，不能直接填写一个base-url接入。本次未新增服务或协议桥接。

验证结果：93项测试通过，旧会话原始字节/前缀/路径别名检查通过，并实际通过CLI恢复一个旧会话。证据见 work/pathfix-summary.json、work/pathfix-pytest.log。


## Extras 附加模块

现已支持显式附加规则和提示词模板，使用说明见 EXTRAS.md。

```bash
python main.py --list-extras
python main.py --mock --rule python --template review --trace "检查 nano_agent/session.py"
```


## 本地 nano-vllm 后端

可用 `--backend nano-vllm` 经独立推理进程连接现有 nano-vllm，无需修改其源码或安装新依赖。使用参数与限制见 NANOVLLM.md；真实验证结果以该文档和 work/nanovllm-integration-20261210/ 为准。


## 可替换组件

当前上下文策略可用 `--context-policy compact-v1|recent-v2|full` 选择。主循环、工具流水线和规模口径见 ARCHITECTURE.md；原有压缩方法保留为默认 compact-v1。
