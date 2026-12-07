# llm_mcp_experiments — 真实 LLM-MCP 技能库使用验证实验

本目录只包含实验编排、评价与报告生成逻辑；不修改技能库算法、SkillExecutor 或 MCP 核心接口。
实验报告输出到 `RSL_EXPERIMENT_REPORT_ROOT`（默认：项目根上两级目录下的 `lib-Report`）。

## 模块

| 文件 | 作用 |
|---|---|
| `config.py` | 全部路径/LLM 配置可从环境变量读取；子进程环境白名单 |
| `mcp_bridge.py` | 官方 `mcp.ClientSession` + stdio 连接现有 MCP Server |
| `llm_agent.py` | 真实 LLM 工具调用循环（记录 messages / tool_calls / usage） |
| `skill_client.py` | 供生成代码使用的同步 MCP Wrapper；每次调用写 `RSL_CALL_LOG` |
| `code_runner.py` | 隔离子进程执行生成代码（白名单环境 + 超时 + 调用日志收集） |
| `tasks.py` | 任务集、固定数据、独立数值校验、代码复用分析 |
| `verifier.py` | 只用 numpy 的独立复算（不复用技能库实现） |
| `recorder.py` | 每次运行保存完整 JSON（原始记录） |
| `run_experiments.py` | 实验编排（A/B、5 个实验、repeats） |
| `evaluate.py` | 基于原始记录只读重算评价（evaluation_version=2） |
| `generate_report.py` | 生成 lib-Report 报告 |
| `test_evaluation.py` | 评价器针对性测试（18 例） |
| `test_environment.py` | 环境隔离与调用追踪测试 |

## 配置

复制 `config.example.env` 并按需设置：

| 变量 | 默认 | 说明 |
|---|---|---|
| `DEEPSEEK_API_KEY` | — | LLM API Key（优先） |
| `RSL_EXPERIMENT_CREDENTIALS_FILE` | `~/.dsh/.credentials.yaml` | 独立凭据文件 |
| `RSL_EXPERIMENT_PROJECT_ROOT` | 本目录上级 | 技能库项目根 |
| `RSL_EXPERIMENT_REPORT_ROOT` | 项目根上两级/lib-Report | 报告目录 |
| `RSL_EXPERIMENT_PYTHON` | `sys.executable` | 启动 MCP Server 的解释器 |
| `RSL_EXPERIMENT_YAML_SHIM` | 内置 `_yaml_shim` | 真实 PyYAML 缺失时注入 |
| `RSL_EXPERIMENT_BASE_URL` | `https://api.deepseek.com` | LLM 服务 |
| `RSL_EXPERIMENT_MODEL` | `deepseek-flash` | 模型 |
| `RSL_EXPERIMENT_CODE_TIMEOUT` | `180` | 生成代码超时秒数 |
| `RSL_EXPERIMENT_REPEATS` | `3` | 每任务重复次数 |

依赖：`pip install -r llm_mcp_experiments/requirements.txt`。
若宿主无法安装 PyYAML，实验会自动把内置 `_yaml_shim` 注入 MCP Server 的 `PYTHONPATH`；
技能库源码不变。

## 调用追踪（两层，分别记录）

| 层 | 字段 | 内容 |
|---|---|---|
| LLM 对话层 | 实验记录 JSON 的 `tool_calls` | LLM 发起的 `search_skills` / `get_skill_metadata` / `execute_skill` 等 MCP 调用 |
| 生成代码层 | 实验记录 JSON 的 `code_mcp_calls`；既有记录的合并视图 `results/code_mcp_calls.json` | 生成代码内 `SkillClient.execute_skill` 的真实调用 |

代码层每次调用记录：

```json
{
  "layer": "generated_code_mcp",
  "call_id": "call_ab12cd34ef56",
  "context_id": "<context_id>",
  "skill_id": "common.math.normalize_vector",
  "inputs": {"vector": [3.0, 4.0, 0.0]},
  "outputs": {"unit_vector": [0.6, 0.8, 0.0], "norm": 5.0},
  "status": "success",
  "run_id": "<run_id>",
  "error": "",
  "execution_time_ms": 12.3,
  "execution_time_s": 0.0123
}
```

`call_layers` 摘要字段同时写入实验记录：

```json
{
  "llm_tool_calls": 7,
  "llm_execute_skill_calls": 3,
  "generated_code_mcp_calls": 2,
  "llm_layer": "tool_calls",
  "code_layer": "code_mcp_calls"
}
```

## 执行环境与隔离边界

- 生成代码在独立临时目录、新 Python 子进程中执行，保留超时（默认 180s）。
- 子进程环境变量为**白名单**：仅 PATH/SYSTEMROOT/TEMP 等系统必需项与编码变量；
  不继承 API Key、凭据路径、HOME/USERPROFILE/APPDATA。
- A 组：不注入项目路径、SkillClient 路径、任何 `RSL_*` 配置。
- B 组：只注入 SkillClient 必需配置（实验目录在 `PYTHONPATH`、`RSL_PROJECT_ROOT`、
  `RSL_PYTHON`、`RSL_CALL_LOG`、可选 `RSL_YAML_SHIM`）；项目根不进入生成代码 `sys.path`，
  生成代码无法直接 import 技能库实现，只能经 MCP 调用。
- **隔离等级为 best-effort 进程级**：没有操作系统级沙箱（无容器/虚拟机/权限降级），
  生成代码仍可能访问文件系统。本系统不声称是安全沙箱。

## 复现命令

```powershell
cd <project_root>
python -m llm_mcp_experiments.run_experiments --all --repeats 3
python -m llm_mcp_experiments.evaluate            # 重算评价 + 重放代码调用日志
python -m llm_mcp_experiments.generate_report
```

## 测试

```powershell
python -m unittest llm_mcp_experiments.test_environment -v
python -m unittest llm_mcp_experiments.test_evaluation -v
```
