# nano-agent：可阅读、可替换、可验证的 Harness

主项目：5060-wsl 的 /home/chn/nano-wsl，Python 包 nano_agent。先看 ARCHITECTURE_PLAN.md、ARCHITECTURE.md；历史设计记录在 DESIGN.md。

## Conda 环境

当前运行环境为 nano-agent，位置 /home/chn/env_control/envs/nano-agent，Python 3.14.10。依赖装在该 Conda 环境，源码仍在 /home/chn/nano-wsl，以 editable 方式安装；修改源码立即生效。

WSL 的 ~/.bashrc 已配置 Conda 初始化；新开终端后直接执行：

```bash
conda activate nano-agent
cd /home/chn/nano-wsl
```

下文命令均在该环境中执行。不激活时也可直接用 /home/chn/env_control/envs/nano-agent/bin/python。退出环境用 conda deactivate。nano-vllm 子进程继续使用自己的 nano-vllm 环境。

在新机器上重建（先进入项目目录，再创建）：

```bash
conda env create -f environment.yml
conda activate nano-agent
```

## 不用模型或显卡，先体验流程

```bash
cd /home/chn/nano-wsl
python main.py --demo repair --trace
python main.py --demo context --context-policy compact-v1 --trace
python main.py --demo context --context-policy recent-v2 --trace
python main.py --demo budget --budget-policy local-v1 --trace
python main.py --demo budget --budget-policy shared-v2 --trace
python main.py --demo resume --trace
python main.py --demo subagent --trace
```

Demo 使用 Mock 决策、真实工具和日志，不代表模型能力或性能。每次创建独立任务目录。预算 Demo 的 task_status 保留真正任务状态，外层 status 表示预期检查是否通过。

## 真实 DeepSeek

Key 由临时进程环境提供，不写入项目。Bash 中可隐藏输入：

```bash
read -rsp 'DeepSeek API Key: ' DEEPSEEK_API_KEY; echo
export DEEPSEEK_API_KEY
python main.py --model deepseek-flash --budget-policy shared-v2 --trace '读取 README.md 并简要说明运行流程'
unset DEEPSEEK_API_KEY
```

模型工厂自动选择官方地址和 disabled thinking。--thinking enabled 可启用服务端思考，需给足输出额度。其他 OpenAI 兼容服务提供 --base-url、--model，凭据使用 OPENAI_API_KEY，不回退发送项目的 DeepSeek Key。

## 其他能力

- nano-vllm 已通过独立进程接入，参数与边界见 NANOVLLM.md；不需要 DeepSeek Key，训练优先时不要启动该 GPU 后端。
- Skill 按需加载；Extras 的规则与模板见 EXTRAS.md，列表命令为 python main.py --list-extras。
- 只读 Subagent、MCP 共用相同协议、工具流水线和会话。
- Windows 会话迁移已完成，路径别名与保护继续生效；一次性迁移 CLI 退役，旧实现有归档。

## 恢复、回放与验证

```bash
python main.py --mock --workspace '/实际任务目录' --resume '/实际路径/session.jsonl'
python main.py --replay '/实际路径/session.jsonl' --step 1
PYTHONDONTWRITEBYTECODE=1 nice -n 10 python -m pytest -q
python evals/run_eval.py --mock
```

恢复沿用日志中的上下文和预算策略，切换策略另开会话；完成会话不重跑。可信 Hook/MCP 和工具开关仍需匹配。学习路线见 LEARNING.md。Windows 原目录没有跟随本轮修改。
