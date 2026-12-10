# LLM-MCP v1.3 最终验收报告

- **验收身份**：独立验收智能体
- **验收日期**：2026-12-10
- **验收对象**：智能体 A 完成 R-01 与 Token 预算整改后的工作区
- **最终结论**：**v1.3 未通过正式验收**。R-01 未完全解决；E07 run03 失败；Token 预算为估算值且预检提前终止；manifest 相关测试仍停留在“32 次全部通过”的旧断言。
- **是否允许进入 MuJoCo 仿真阶段**：**否**。

> 本报告不修改任何历史运行记录、旧 Oracle 结果或实验代码；E07 run03 为本次唯一新增正式运行。

## 1. 基线记录

| 项 | 值 |
|---|---|
| 基线 ZIP | `../robot_skill_library.zip`（相对项目根目录） |
| ZIP SHA-256 | `93e603c4fb83497bee106494d6c5def5d77b9071ed03b1c9f6f1ebe284355245` |
| Git commit | `6910d0ea75a39f8c70de68b58ddfad5ee3d192aa` |
| 工作区状态 | dirty（智能体 A 的未提交整改与验收新增文件） |
| Python | 3.12.0 |
| numpy | 2.2.4 |
| openai | 2.26.0 |
| mcp | 1.26.0 |
| PyYAML | 6.0.4 |
| jsonschema | 4.26.0 |
| LLM Provider / Model | DeepSeek / `deepseek-flash`（api.deepseek.com，temperature 0.3，thinking disabled） |
| MCP Server | Robot Skill Library 1.26.0，protocol 2025-11-25，9 个工具 |
| 执行方式 | 真实 LLM API + 官方 MCP stdio + 显式 Mock 后端 + 独立 Context + 独立 Oracle |

## 2. R-01 根因与检查结果

### 2.1 已修复部分

- `Provenance.computation()` 返回：
  `execution_source=computation`、`execution_mode=computation`、`validation_environment=offline`。
- 传入 `observation_source="mock"` 时，观测来源与适配器来源被正确保留，不被改写成 Mock 执行。
- `validate_provenance()` 对 `computation + offline` 通过；对
  `computation + computation`、`simulation + offline`、`hardware + offline` 均拒绝。
- 真实动作步骤仍强制要求 `run_id/context_id` 与合法来源/环境组合。
- `tests/unit/test_core.py`、`test_v13_provenance.py` 全部通过。

### 2.2 未解决部分：`get_scene_state` 仍产生错误环境枚举

根因不在 `Provenance.computation()`，而在 `SkillContext.provenance()`：

```text
runtime/executor/context.py:81
source, environment, mode = "computation", "computation", "computation"
```

计算类技能仍通过直接构造 `Provenance(...)` 得到
`validation_environment="computation"`，而不是 `"offline"`。

实际复现：

```text
perception.get_scene_state
execution_source=computation
observation_source=mock
validation_environment=computation   ← 非法枚举
```

E07 run03 的 `provenance_problems`：

```text
step[0] perception.get_scene_state:
validation_environment='computation' does not match execution_source='computation'
```

Oracle 因此判定 `provenance_valid=false`，`final_status=failed`。

### 2.3 `validate_record` 与 `oracle_e07` 一致性

- 对 **TaskRecord 表示**（`record["agent"]`，含 `execution_steps`）：
  `validate_record()` 与 `oracle_e07()` 的 `provenance_valid` 均报同一条
  `get_scene_state` 环境不匹配，判定一致（均为失败）。
- 对 **序列化顶层结果**（payload 顶层只有 `executions`，没有 `execution_steps`）：
  `validate_record(payload)` 返回空列表；`oracle_e07(payload)` 仍报错。
  顶层 envelope 不是 TaskRecord，二者不能直接等价。这是记录表示层的残余不一致，
  应在后续统一为同一输入形状；本轮未修改代码。

### 2.4 历史 E07 run02 只读回归

- 文件：`llm_mcp_experiments/_runs/v1.3/E07_pure_planning_mock_state/v1.3_20261210_E07_pure_planning_mock_state_run02.json`
- SHA-256（验收前后一致）：
  `eabaea2b86c09b52ad3df06f6e2b57d2ac8e1a78dfb564901595d97c5db22280`
- 原始 `oracle_status` 仍为 `passed`，未修改。
- 原始问题保留：该记录中 `get_scene_state` 的
  `validation_environment` 仍为 `computation`；新校验器会将其标为问题。
- 未覆盖、未移动、未改写历史 JSON。

## 3. D-02 总 Token 预算核验

### 3.1 机制

`LlmAgent` 在**请求前**执行：

1. `estimate_prompt_tokens()` 估算 tool schema、对话历史、tool_result；
2. `build_request_token_budget()` 预留：
   - 估算 Prompt Token；
   - 安全余量 `max(256, 5% × budget)`（E07 实际 10000）；
   - 最小 Completion 128；
3. 剩余不足以安全请求时 **不发请求**，记录
   `token_budget_preflight_insufficient`；
4. 可请求时 `max_tokens = min(MAX_TOKENS, available_completion)`；
5. 实际返回后若累计 Token 达/超预算，在工具调用前终止；
6. 预算通过参数传递，不写全局环境变量；不同 Context/并发运行互不污染。

### 3.2 E07 run03 实际预算

| 项 | 值 |
|---|---|
| token_budget | 200000（未提高） |
| 实际累计 | 182864（prompt 180465 + completion 2399） |
| 最后一次估算 Prompt | 24528 |
| tool schema 估算 | 1378 |
| conversation history 估算 | 3341 |
| tool_result 估算 | 19809 |
| safety margin | 10000 |
| available completion | 0 |
| request_max_tokens | 0 |
| stop_reason | `token_budget_preflight_insufficient` |
| 是否超预算 | 否（overrun=0） |
| 是否执行 Mock 动作 | 否（预检在动作前终止） |

**重要披露**：当前没有 Provider 原生 tokenizer，
`token_estimation.reliable_tokenizer=false`，
`estimation_mode="estimated_preflight"`。因此这是**估算预算**，不是绝对硬上限；
报告不宣称其为精确硬保证。

## 4. 旧版 32 次实验记录

验收前磁盘状态：32 条 v1.3 结果 JSON。

| 实验 | run 数 | 说明 |
|---|---:|---|
| E01 | 6 | 首轮 3 + 复验 3 |
| E02 | 6 | 首轮 3 + 复验 3 |
| E03 | 2 | 首轮，未重复 |
| E04 | 2 | 首轮 + 复验 |
| E05 | 2 | 首轮 + 复验 |
| E06 | 6 | 首轮 3 + 复验 3 |
| E07 | 2 | run01 + run02 |
| E08 | 2 | 首轮 + 复验 |
| E09 | 4 | 首轮 2 + 复验 2 |
| **合计** | **32** | 全部保留，未覆盖 |

## 5. 新增 E07 run03

只执行 E07 run03，未重复 E01–E06、E08、E09。

目录：`llm_mcp_experiments/_runs/v1.3/E07_pure_planning_mock_state/`

生成文件：

- `v1.3_20261210_E07_pure_planning_mock_state_run03.json`
- `.jsonl`
- `.log`
- `_env.json`
- `_oracle.json`

运行结果：

| 检查 | 结果 |
|---|---|
| planning_success | true |
| mock_execution_success | **false** |
| no_hardware_simulation | true |
| provenance_valid | **false** |
| plan_execution_separated | **false** |
| evidence_merge | true |
| time_budget | true（22.973 s / 300 s） |
| token_budget | true（182864 / 200000） |
| turns_budget | true（15 / 30） |
| **oracle_status / final_status** | **failed** |

失败原因：

1. `get_scene_state` 的 `validation_environment=computation`，R-01 未完全解决；
2. token 预检在 Mock 动作前停止，未产生 `execution.*` Mock 动作，
   因此 `plan_execution_separated=false`。

未覆盖 run01/run02；run02 原始文件与 Oracle 状态保留。

## 6. 全量测试结果

执行了任务要求的 10 个模块。

### 6.1 E07 run03 之前

| 项 | 值 |
|---|---|
| 发现/执行 | 132 |
| 通过 | 132 |
| 失败 | 0 |
| 错误 | 0 |
| 跳过 | 0 |
| 退出码 | 0 |

日志：`llm_mcp_experiments/_runs/v1.3/test_reports/v1.3_20261210_final_acceptance_tests.log`

### 6.2 E07 run03 与 manifest 更新之后

| 项 | 值 |
|---|---|
| 发现/执行 | 132 |
| 通过 | 129 |
| 失败 | 3 |
| 错误 | 0 |
| 跳过 | 0 |
| 退出码 | 1 |

失败项均来自 `test_v13_manifest.py`：

- `test_runs_index_matches_disk`：断言 32，实际 33；
- `test_registered_counts_match_plan`：E07 期望 2，实际 3；
- `test_acceptance_status_fields`：期望 `accepted_with_reservations`，
  实际为 `rejected`（因 run03 失败）。

这些测试仍编码旧的“32 次全部通过”档案状态；本轮按任务要求新增第 33 次失败记录，
未修改测试以掩盖差异。**因此“全部关键测试通过”条件未满足。**

日志：`llm_mcp_experiments/_runs/v1.3/test_reports/v1.3_20261210_final_acceptance_after_run03.log`

## 7. Provenance 完整性

- E07 run03 共 9 个执行步骤，全部为 computation；其中
  `perception.get_scene_state` 的 `validation_environment=computation` 非法。
- 没有 `execution.*` / `workflow.*` Mock 动作，因此没有可用的 Mock 动作 provenance。
- 无 hardware / simulation 声明。
- `environment.execution_mode=mock`、`validation_environment=mock_scene`、
  `no_mujoco=true`、`no_real_hardware=true`。
- 历史 E07 run02 的同类问题保留，未被改写。

## 8. 实际 Token 消耗

| 项 | 值 |
|---|---:|
| Prompt Token | 180465 |
| Completion Token | 2399 |
| Total Token | 182864 |
| 预算 | 200000 |
| 超预算 | 0 |
| 轮数 | 15 |
| 耗时 | 22.973 s |
| 停止原因 | `token_budget_preflight_insufficient` |

注意：实际 Total 小于预算，但“剩余预算 − 估算下一次 Prompt − 安全余量”已不足以
安全请求，因此提前终止。这是预算语义的结果，不是超出硬上限。

## 9. 当前仍存在的限制

1. **R-01 未完全解决**：`SkillContext.provenance()` 仍直接构造
   `validation_environment="computation"`；`get_scene_state` 在 Mock 上下文中仍产生
   非法环境枚举。
2. **记录表示层不一致**：`validate_record()` 对顶层 payload 不读取 `executions`，
   只读取 `execution_steps`；与 `oracle_e07` 在同一输入上可能不一致。
3. **Token 预算为估算**：无 Provider 原生 tokenizer，无法宣称绝对硬上限。
4. **E07 run03 未完成 Mock 动作**：预检提前停止，规划与执行分离检查失败。
5. **manifest 测试未同步**：3 项测试仍期待旧的 32 次/全部通过状态。
6. **无 MuJoCo / 真实硬件验证**：本版本仍只有 offline / Mock。

## 10. 是否允许进入 MuJoCo 仿真阶段

**不允许。**

理由：

- R-01 的 `get_scene_state` 环境枚举问题仍未解决；
- E07 run03 未通过（Oracle failed）；
- 关键测试未全部通过（manifest 3 项失败）；
- Token 预算只能估算，且预检导致 E07 无法完成 Mock 动作。

需要先修复 `runtime/executor/context.py` 的计算 provenance 环境（或统一改用
`Provenance.computation()`），统一 `validate_record` 的输入形状，
并让 E07 在预算内完成规划 + Mock 动作；之后重新执行 E07 run04 及关键测试，
再申请 v1.3 正式验收。

## 11. 本轮生成/修改文件

**新增**

- `llm_mcp_experiments/_runs/v1.3/E07_pure_planning_mock_state/v1.3_20261210_E07_pure_planning_mock_state_run03.{json,jsonl,log}`
- `..._run03_env.json`
- `..._run03_oracle.json`
- `llm_mcp_experiments/_runs/v1.3/test_reports/v1.3_20261210_final_acceptance_tests.{log,json}`
- `..._final_acceptance_after_run03.{log,json}`
- `docs/LLM_MCP_v1.3最终验收报告.md`

**修改**

- `examples/README.md`
- `examples/experiments/README.md`
- `examples/experiments/manifest.json`
- `examples/experiments/manifest.schema.json`
- `examples/experiments/v1.3/README.md`

未修改历史实验 JSON、旧 Oracle 结果、实验代码或机器人技能算法；未执行 Git commit。
