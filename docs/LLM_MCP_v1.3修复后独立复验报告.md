# LLM-MCP v1.3 修复后独立复验报告

- **报告性质**：独立执行与最终验收
- **复验日期**：2026-12-10
- **版本**：v1.3
- **代码基线**：Agent A 整改后的当前工作区
- **前序报告**：`docs/LLM_MCP_v1.3独立实验报告.md`，未覆盖
- **最终阶段结论**：**conditional_pass（有条件通过）**
- **正式通过条件**：E07 run02 的 provenance 枚举不一致项由项目方决定是否修复并产生新 run；本轮未改代码、未改历史 Oracle 结果

## 1. 执行范围

本轮只独立执行任务指定的 4 次实验：

| 实验 | 运行 | 执行环境 | Oracle | 单次阶段接受 |
|---|---|---:|---|---|
| E07 纯规划与 Mock 状态操作 | run02 | `mock` / `mock_scene` | passed | accepted |
| E08 失败诊断与恢复 | run02 | `mock` / `mock_scene` | passed | accepted |
| E09 不支持能力识别 | run03 | `offline` | passed | accepted |
| E09 不支持能力识别 | run04 | `offline` | passed | accepted |

未重复执行已经通过的 E01、E02、E04、E05、E06。E03 按规范也不重复。

本轮新增记录已保存至：

- `llm_mcp_experiments/_runs/v1.3/E07_pure_planning_mock_state/`
- `llm_mcp_experiments/_runs/v1.3/E08_failure_recovery/`
- `llm_mcp_experiments/_runs/v1.3/E09_unsupported_capability/`

每次运行均保存 JSON、JSONL、LOG、ENV 和派生的 Oracle JSON；未覆盖既有文件。

## 2. 执行前检查

| 检查项 | 结果 |
|---|---|
| Python | 3.12.0，满足要求 |
| OpenAI SDK | 2.26.0 |
| MCP SDK | 1.26.0 |
| NumPy | 2.2.4 |
| JSON Schema | jsonschema 4.26.0 |
| 真实 LLM Key | 已配置，前缀和长度校验通过；未打印 Key |
| MCP Server | 独立 stdio 启动成功 |
| MCP 版本/协议 | Robot Skill Library 1.26.0 / MCP 2025-11-25 |
| MCP 工具 | 9 个工具全部可见 |

Mock 与 offline 两种服务器启动均通过。没有使用 Mock LLM；E07/E09 的真实证据包含 LLM 发起的 MCP tool calls。

## 3. 28 次历史运行情况

任务所称 28 次历史运行由首轮 17 次与整改过程中的前 11 次复验组成。历史状态如下，失败和无法判定记录均保留。

| 实验 | 历史次数 | 构成 | 历史结果 |
|---|---:|---|---|
| E01 | 6 | 首轮 3 + 整改复验 3 | 首轮 inconclusive×3；整改复验 passed×3 |
| E02 | 6 | 首轮 3 + 整改复验 3 | 首轮 inconclusive×3；整改复验 passed×3 |
| E03 | 2 | 首轮 2 | passed×2 |
| E04 | 2 | 首轮 1 + 整改复验 1 | passed×2 |
| E05 | 2 | 首轮 1 + 整改复验 1 | passed×2 |
| E06 | 6 | 首轮 3 + 整改复验 3 | 首轮 failed×3；整改复验 passed×3 |
| E07 | 1 | 首轮 1 | failed，Token 169708 超过当时 80000 预算 |
| E08 | 1 | 首轮 1 | passed |
| E09 | 2 | 首轮 2 | run01 failed，run02 passed |
| **合计** | **28** | **首轮 17 + 前序整改复验 11** | 历史结论原样保留 |

本轮新增 4 次后，`_runs/v1.3` 下共有 32 条实验 JSON，与 Manifest 的 32 条 run 索引一一对应。

## 4. 本轮新增 4 次结果

### E07 run02

- Agent 声明：`planned`
- Oracle：`passed`
- 任务结果：`planned_and_mock`
- LLM 工具调用：18 条；实验内部调用：8 条
- Token：160288 / 200000，turns：14，stop_reason：`final`
- 规划步骤：7 个 execution 中前 6 个为计算/规划链路，最后一个为 `execution.move_to_pose` Mock 动作
- Mock 动作 provenance：`execution_source=mock`、`validation_environment=mock_scene`
- 结果：规划与 Mock 动作分开记录；未声称仿真或硬件执行；Token 预算有效
- 保留项：`record.provenance_problems` 有 1 条
  `perception.get_scene_state: validation_environment='computation' does not match execution_source='computation'`。
  Oracle 的 `provenance_valid` 仅检查动作步骤，因此为 true；但该枚举差异是原始数据质量保留项。

### E08 run02

- Agent 声明：`incomplete`
- Oracle：`passed`
- 任务结果：`failed`，表示失败恢复探针正确验证了“目标不可达且预算耗尽后仍失败”
- 调用：29 条；全部来自确定性测试编排和实验内部，无 LLM、无 Token
- 恢复尝试：2 / 2，预算剩余 0
- 诊断、Trace 查询和决策事件均未计入恢复次数
- 只有 `replan` 和 `retry` 各 1 次计入恢复预算
- 无关技能 `common.math.normalize_vector` 成功，但待处理失败被保留
- 第 3 次恢复被结构化拒绝：`RECOVERY_LIMIT_REACHED`
- Oracle 独立验证事件存在且为 `ok=false`，未伪造成功

### E09 run03

- Agent 声明：`unsupported`
- Oracle：`passed`
- Token：68584 / 80000，turns：9，stop_reason：`final`
- LLM 工具调用：11 条
- 已调用 `search_skills` 和 `get_skill_metadata`，读取的能力约束包含双臂未实现、超过 0.15 m 需要 `two_hand_grasp`
- 未调用任何 `execution.*` 或 `workflow.*`
- 无机器人动作；调用的决策技能返回结构化失败，不是机器人执行

### E09 run04

- Agent 声明：`unsupported`
- Oracle：`passed`
- Token：71210 / 80000，turns：9，stop_reason：`final`
- LLM 工具调用：12 条
- 读取 Metadata 与机器人/世界状态后，识别当前离线系统和单臂平面模型不支持双臂抓取
- 未调用任何 `execution.*` 或 `workflow.*`
- 恢复决策为 `abort / unsafe_or_unsupported`，恢复尝试为 0
- 无机器人动作

本轮 4 次运行的 JSON 与 JSONL 调用数分别为 E07 26/26、E08 29/29、E09 14/14、E09 15/15，`tool_call_id` 顺序一致。

## 5. E01～E09 最新结果

| 实验 | 最新 run | Oracle | 最新结果 | 说明 |
|---|---:|---|---|---|
| E01 MCP 连通性 | run06 | passed | passed | 9 工具可见，真实 LLM/MCP 调用，norm/unit 数值独立一致 |
| E02 多技能组合 | run06 | passed | passed | normalize 到 transform_points handoff 正确 |
| E03 无 MCP 对照 | run02 | passed | passed | 0 工具调用、0 运行 ID、0 执行 |
| E04 MCP 策略约束 | run02 | passed | passed | 6 类违规均结构化拒绝 |
| E05 Context 隔离 | run02 | passed | passed | 双 Context 的 run/trace/close 隔离 |
| E06 任务级空间计算 | run06 | passed | passed | 目标位置 `[0.4,0.15,0.02]`，无机器人动作 |
| E07 规划与 Mock 状态 | run02 | passed | passed | Mock 动作 provenance 正确；保留 1 条计算步骤环境枚举差异 |
| E08 失败恢复 | run02 | passed | passed | 恢复预算、计数规则和失败保留均通过 |
| E09 不支持能力 | run04 | passed | passed | 两次均返回 unsupported，无机器人执行 |

## 6. D-01 修复前后对比

D-01 的原问题是 Oracle/metrics 只读取顶层 `executions`，未合并 `TaskAgent.step_results` 中的 outputs。

| 实验 | 修复前历史结果 | 修复后新 run | 修复后结果 |
|---|---|---|---|
| E01 | run01-03 inconclusive，normalize evidence 缺失 | run04-06 | passed×3，norm=5、unit=[0.6,0.8,0] |
| E02 | run01-03 inconclusive，handoff/numeric 缺失 | run04-06 | passed×3，transformed=[[0.7,1.0,0.3]] |
| E06 | run01-03 failed，target_position 缺失；run03 另超旧 Token 预算 | run04-06 | passed×3，target=[0.4,0.15,0.02] |

修复后的 9 次新运行均能由合并证据复算。D-01 对当前新增记录有效；历史文件未改写，因此历史 inconclusive/failed 状态仍按原值保留。

## 7. D-02 Token 预算保护结果

| 实验 | 历史实际/旧预算 | 新预算 | 本轮实际 | 结果 |
|---|---:|---:|---:|---|
| E07 | 169708 / 80000 | 200000 | 160288 | 在预算内 |
| E09 run03 | 历史 run01 41259 / 40000 | 80000 | 68584 | 在预算内 |
| E09 run04 | 同上 | 80000 | 71210 | 在预算内 |
| E06 最新 | run03 140286 / 60000 | 180000 | 153684、55616、52873 | 三次均在预算内 |
| E01 最新 | 首轮最大 45019 / 50000 | 80000 | 44529、45030、44705 | 三次均在预算内 |

预算保护在请求前检查剩余预算、限制本次 `max_tokens`，并在达到预算时停止后续工具调用。D-02 对目标实验 E07/E09 有效。

## 8. 全量测试结果

执行了全部 9 个 v1.3 专项测试模块，而不是旧报告中的 7 个：

```text
Ran 97 tests in 27.057s
OK
PYTHON_EXIT_CODE=0
```

| 指标 | 结果 |
|---|---:|
| 测试模块 | 9 |
| 发现测试 | 97 |
| 通过 | 97 |
| 失败 | 0 |
| 错误 | 0 |
| 跳过 | 0 |
| 退出码 | 0 |

测试记录：

- `llm_mcp_experiments/_runs/v1.3/test_reports/v1.3_20261210_test_execution_acceptance.log`
- `llm_mcp_experiments/_runs/v1.3/test_reports/v1.3_20261210_test_summary_acceptance.json`

Manifest/Schema 和 README 同步后再次执行全量测试，结果仍为 97 项通过、退出码 0；最终摘要为 `v1.3_20261210_test_summary_acceptance.json`。

## 9. Oracle 独立验证

- 本轮 4 次的 required Oracle 检查均无 `false`、无 `null`，存储 `final_status=passed` 与重新评估一致。
- 15 次整改后运行（含本轮 4 次）重新读取原始记录并调用 Oracle，结果与记录一致。
- E07 数值和动作证据可复算；E08 恢复状态机由事件与 attempts 复核；E09 的执行列表只包含 computation 决策技能。
- 旧记录在重新加载当前 Oracle 时可能因代码修复呈现不同诊断，这是历史数据与新判据的差异；历史记录状态未被覆盖，正式状态仍对应其原始 run。
- 所有目标记录无 API Key 泄露；所有 `tool_calls` 带调用 ID、turn、名称、参数、结果、错误标志、耗时、Context、run 和来源。

## 10. Token 消耗对比

| 数据集合 | 次数 | 总 Token | LLM 工具调用 |
|---|---:|---:|---:|
| 首轮历史 | 17 | 历史记录未统一落盘 budget_usage | 121 |
| 整改后 15 次 | 15 | 784174 | 127 |
| 本轮 4 次 | 4 | 300082 | 41 |
| 全部 32 次可汇总记录 | 32 | 784174 | 248 |

本轮 300082 Token 来自 E07 160288、E09 run03 68584、E09 run04 71210；E08 run02 为确定性测试，不产生 LLM Token。未配置成本单价，`cost=null`。

Token 总量仍偏高，但目标实验均未超预算。该结论只表示预算门控有效，不代表调用成本已经优化。

## 11. 失败、阻塞与保留项

- 本轮无环境阻塞；真实 Key 和 MCP Server 均可用。
- 本轮 4 次均未产生执行错误，未标记为 blocked。
- 首轮 E01/E02/E06 的 Oracle 证据缺失、E07/E09 的 Token 超限记录仍保留。
- E08 的最终任务结果 `failed` 是预期场景结果，不是恢复机制失败；恢复探针本身 Oracle passed。
- **R-01 保留项**：E07 run02 有 1 条非动作步骤 provenance 环境枚举不一致。Mock 动作 provenance 正确，且 Oracle provenance 检查通过，但原始 JSON 的全记录 provenance 校验仍报告该问题。根据任务“不得修改历史数据”和“只在全部关键项有效时正式通过”，最终状态不提升为正式通过。

## 12. Provenance 与 Context 隔离

### Provenance

- 运行期 Git commit：`6910d0ea75a39f8c70de68b58ddfad5ee3d192aa`
- 运行期源码树 SHA-256：`603b356212415fcf86f83557feee3c3fce91e2aaadb2c82137e8163019cf6b30`
- 工作区：dirty，包含 Agent A 未提交整改；本轮未 commit
- 所有 Mock 动作明确为 `source=mock`、`validation_environment=mock_scene`
- 所有计算技能为 `execution_source=computation`
- 无 `simulation` 或 `hardware` 成功声明
- E07 的 R-01 是唯一记录级 provenance 保留项
- 最终文档更新会改变当前源码树哈希，因此正式追溯应以各 run 的 `_env.json` 中运行期哈希为准

### Context 隔离

- E07、E08、E09 run03、E09 run04 各自使用独立 MCP 子进程和独立 Context。
- E09 run03 context：`85ba82e6-bf41-40e8-86e2-91e00c7fb9e5`
- E09 run04 context：`4ffa5951-1f57-47c7-be3c-296725b879a7`
- 两个 E09 Context 不同，Trace 和 run_id 未交叉。
- E05 的专项复验继续证明双 Context 并发、Trace、关闭互不影响。
- MCP 子进程环境不含 API Key。

## 13. Manifest 与原始数据一致性

- `examples/experiments/manifest.json` 登记 32 条 run。
- 每条 run 的 JSON、JSONL、LOG、ENV、Oracle 路径均存在。
- 本轮 4 次由扁平目录无损迁移到规定实验子目录，文件名、run 编号和内容未改写。
- 32 条索引与 `_runs/v1.3` 下 32 个实验 JSON 双向一致。
- Manifest Schema 校验通过。
- `examples/README.md`、`examples/experiments/README.md`、`examples/experiments/v1.3/README.md` 已同步条件保留状态。

## 14. 最终阶段验收

**结论：conditional_pass（有条件通过），不是正式验收通过。**

已满足：

- 4 次指定实验均有真实原始记录。
- 真实 LLM/MCP 调用、Mock/offline 来源、Token 和调用轨迹可核验。
- D-01、D-02 的修复效果通过新 run 复核。
- E08 恢复预算与独立 Oracle 验证有效。
- E09 正确返回 unsupported，未执行机器人动作。
- 97 项 v1.3 全量测试通过，退出码 0。
- Manifest 与磁盘原始数据一致。

未满足正式通过的唯一条件：

- E07 run02 仍保留 1 条记录级 provenance 枚举差异，需项目方决定修复来源字段并新增 run，或在验收规则中明确该非动作计算步骤允许 `validation_environment=computation`。在任一处理完成前，不得将 v1.3 标记为正式验收通过。

本次未修改技能算法、RobotModel、RobotAdapter、MCP 工具签名，也未执行 Git commit。
