# Extras 附加资源

独立模块：nano_agent/extras.py。只使用标准库，支持显式规则与命名提示词模板，不执行脚本、不负责跨工具同步，也不是工作流引擎。

```bash
cd ~/nano-wsl
source .venv/bin/activate
python main.py --list-extras
python main.py --mock --rule python --template review --trace '检查 nano_agent/session.py'
python main.py --mock --template explain '解释 nano_agent/loop.py 的主循环'
```

上面的 Mock 命令验证资源加载和主循环连通性，模型响应仍是预设文本，不代表执行了真实代码审查。真实模型需要另外配置现有的 --base-url/--model。

## 资源与范围

所有资源相对于 --workspace 指定工作区的 extras/ 目录定位。extras/manifest.json 使用 version=1、resources 数组；每项包含 kind、name、path、description。kind 只允许 rule/prompt；path 相对于 extras/，只允许工作区内部 Markdown 文件。

规则示例在 extras/rules/python.md，模板示例在 extras/prompts/review.md 和 explain.md。规则只有通过 --rule 选择才加载，多个规则按名称固定排序；它们补充 AGENTS.md，不能改变工具权限。子代理继续使用其独立初始化规则，不自动继承父代理的附加规则。

模板只支持字面占位符 {{task}}，替换为显式用户任务，不执行 Python 表达式或读取环境变量。--template 不能用于没有任务文本的恢复，也不适用于 --demo/--replay。

不选择资源时，不扫描清单、不读取正文、不改变原前缀。清单上限64KB、最多128项；单资源与合并规则上限32KB，模板展开上限64KB，并继续受 Agent 的输入/上下文预算限制。拒绝路径穿越、指向外部的符号链接、重复条目和未知占位符。

## 日志与恢复

规则全文在新会话固定前缀中冻结，其名称、相对路径、源文件 SHA-256 记录在 session_start.resources。模板展开后的完整任务与资源信息原子记录在 turn_start 中。

恢复时沿用日志中的前缀和已展开任务，不重新读取后来修改的资源文件。恢复已有会话时请省略 --rule；改变规则需要创建新会话。恢复后提供新任务与 --template，则为新任务明确选择当前模板。

可用既有 --replay/--step 查看真实消息和前缀，不需要新增模型工具或改变已有工具 Schema。

## 本轮验证

9项Extras针对性测试、4项相关回归测试通过；实际CLI列表和带规则/模板的Mock示例成功，项目Stop校验allow。本轮未重复运行完整测试或调用真实模型。证据在work/extras-tests.log、work/extras-validation.json和work/extras-example.*。
