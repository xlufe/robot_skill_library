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
| `test_tool_tracing.py` | 代码层 MCP 工具追踪测试：9 个工具均记录、失败/异常记录、六项调用验证、Context 生命周期、分层统计与源码版本 |
| `test_task_agent.py` | 任务级 Agent 离线测试（21 项）：技能白名单过滤、检索→Metadata→执行顺序、恢复上限、TaskRecord、Trace、Context 隔离、Mock provenance |
| `task_policy.py` | 任务级分级白名单与 MCP 调用守卫（`PolicyBridge`） |
| `task_agent.py` | `TaskAgent` / `TaskRecord`：任务状态、失败原因、恢复次数、run_id、provenance |
| `task_scenarios.py` | 空间计算、抓取放置、规划、不可达、缺失物体、抓取失败、双臂不支持场景 |
| `run_task_scenarios.py` | 真实 LLM 场景运行器，保存完整任务记录 |
| `live_task_check.py` | 真实 LLM API 验收测试（需 `RSL_LIVE_LLM=1`，不进入默认离线套件） |
| `v13/recovery.py` | v1.3 恢复状态机：诊断/Trace/决策不计数，只有 retry/replan 消耗预算 |
| `v13/provenance.py` | v1.3 关键动作 provenance 校验（来源/环境/run_id/context_id） |
| `v13/audit.py` | v1.3 MCP 工具调用审计（LLM vs 内部调用、完整字段、脱敏） |
| `v13/experiments.py` | v1.3 E01–E09 实验矩阵、重复次数与独立预期结果 |
| `v13/oracle`（在 `verifier.py`） | 独立 Task Oracle：最终状态由证据与 numpy 复算决定 |
| `v13/metrics.py` | v1.3 统一指标（连接/发现/调用/正确性/恢复/隔离/成本等） |
| `v13/naming.py` | `v1.3_YYYYMMDD_E##_name_run##` 命名、run 编号与结果路径 |
| `v13/known_defects.py` | 已知技能缺陷登记与独立 MCP 复现 |
| `v13/runner.py` | v1.3 实验执行编排（`--plan` 不执行；真实执行需人工显式触发） |
| `v13/schema/v1.3_experiment.schema.json` | v1.3 实验记录 JSON Schema |

## 任务级 Agent（第七阶段 A）

`TaskAgent` 把 LLM 从 Common 数学技能实验扩展到任务级发现与编排：

```powershell
python -m llm_mcp_experiments.run_task_scenarios --scenario all
python -m llm_mcp_experiments.run_task_scenarios --scenario pick_place --max-turns 25
```

- 只通过现有 MCP 9 个工具操作技能库，不生成/执行任意 Python 代码。
- 默认只开放 51 个纯计算 L1/L2 技能；状态读取、机器人动作、夹爪原语与 L3 工作流
  分别需要显式开关，且只允许人工审查过的白名单。
- `PolicyBridge` 在 MCP 层强制：先检索 → 读 Metadata → 再执行；未授权技能、
  offline 机器人动作、超过恢复预算的调用都会被结构化拒绝。
- 任务记录包含 `task_id/task_description/selected_skills/skill_metadata/
  execution_plan/execution_steps/step_results/failure_reason/recovery_attempts/
  final_status/provenance/run_ids/context_ids`。
- Mock 场景必须显式启动 `python -m robot_skill_mcp --mode mock`；记录标记
  `source=mock`、`execution_mode=mock`、`validation_environment=mock_scene`。
  offline 模式不会自动回退 Mock。

真实 LLM 验收测试：

```powershell
$env:RSL_LIVE_LLM = "1"
$env:DEEPSEEK_API_KEY = "..."
python -m unittest llm_mcp_experiments.live_task_check -v
```

详细架构、七个场景结果、Trace/provenance 与 MuJoCo 差距见
[`docs/LLM任务级集成报告.md`](../docs/LLM任务级集成报告.md)。

## v1.3 独立实验体系（代码已建；正式实验未执行）

```powershell
# 只打印 E01–E09 矩阵与预期结果，不执行、不创建文件
python -m llm_mcp_experiments.v13.runner --plan

# 真实执行（人工显式触发；未设置 RSL_LIVE_LLM=1 会拒绝）
$env:RSL_LIVE_LLM = "1"
python -m llm_mcp_experiments.v13.runner --execute E01
```

- 最终状态由 `verifier.evaluate_oracle` 决定；LLM 声明只记录为
  `agent_declared_status`；
- 每个实验独立 MCP Server 子进程/Context/结果目录；命名与 Schema 见
  `examples/experiments/v1.3/README.md`；
- 确定性测试：`test_v13_recovery/oracle/provenance/audit/naming_schema/
  mcp_integration/runner_deterministic`，均不依赖真实 LLM；
- `perception.estimate_object_dimensions` 已知缺陷登记在
  `v13/known_defects.py`，未修复、不静默绕过。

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
python -m unittest llm_mcp_experiments.test_tool_tracing -v
python -m unittest llm_mcp_experiments.test_task_agent -v
```

`test_tool_tracing.py` 不连接真实 LLM 或 MCP Server，用注入的 `_invoke_tool`
验证 `SkillClient` 在 `_call_tool()` 层记录全部 9 个 MCP 工具（不只
`execute_skill`），并检查 `code_runner` 收集、`evaluate` 的六项调用验证、
Context 生命周期、分层统计与源码版本。真实 LLM 调用仍需 API Key 与网络，
不属于可重复的离线单元测试。

本目录是**独立实验模块**，不属于核心技能库的 Agent 层；技能库本身不集成自主
LLM Agent，所有实验结论只描述该实验的 Mock/MCP 调用，不代表真实机器人验证。
