# LLM-MCP v1.3 独立实验报告

- **报告性质**：独立实验执行者产出（代码由另一智能体完成，执行者未修改实验代码/技能算法/MCP Server/验证器）
- **实验日期**：2026-12-10（真实执行日）
- **版本**：v1.3
- **独立结论**：**有条件通过（不通过全量验收）** —— 详见第 14、15 节
- **原始数据目录**：`llm_mcp_experiments/_runs/v1.3/`

---

## 1. 实验目的

独立复验 LLM 是否真正通过 Robot Skill Library 的 MCP 接口发现、理解、调用并组合技能；验证任务级编排、Policy 约束、Context 隔离、失败诊断与恢复机制，并由独立 Oracle 复算数值结果。执行者只做审查、环境检查、实际运行、原始数据采集与独立复算，不修改任何实验代码。

## 2. 实验版本与源码基线

| 项 | 值 |
|---|---|
| Git commit（基线 HEAD） | `a75a17ebdc1b1ecc4c9e3d622b4a88e858991221` |
| Git 分支 | `lsj-skill-library` |
| 工作区状态 | dirty（v1.3 代码为未提交改动；执行者未 commit） |
| 源码树 SHA-256 | `a32f1a847bf63d3db84199b3d8352e08c8f8f6d55e9ef33f663f27e96da89d03` |
| 源码树文件数 | 244 |
| 哈希算法 | `sha256(relpath \0 sha256(content))` |
| 实验代码版本 | `llm_mcp_experiments/v13/`（experiments.py / runner.py / verifier.py / audit.py / provenance.py / recovery.py / metrics.py / naming.py / known_defects.py） |
| Schema | `llm_mcp_experiments/v13/schema/v1.3_experiment.schema.json` |

源码基线从每个结果的 `.env.json` 中记录，可与原始数据一一对应。

## 3. 实验环境

| 项 | 值 |
|---|---|
| Python | 3.12.0（`D:\python\python.exe`） |
| openai | 2.26.0 |
| mcp | 1.26.0 |
| numpy | 2.2.4 |
| PyYAML | 6.0.4 |
| jsonschema | 4.26.0 |
| pydantic | 2.11.5 |
| httpx | 0.28.1 |
| LLM Provider | deepseek（`https://api.deepseek.com`） |
| LLM Model | `deepseek-flash`（thinking disabled） |
| Temperature / max_tokens | 0.3 / 8192 |
| MCP Server | Robot Skill Library v1.26.0，protocol `2025-11-25` |
| MCP 工具数 | 9（list_skills, search_skills, get_skill_metadata, create_context, close_context, execute_skill, get_robot_state, get_world_state, get_execution_trace） |
| MCP 传输 | 官方 MCP Client，stdio，独立子进程 |
| MuJoCo / 真实机器人 | 均未接入（`no_mujoco=true`, `no_real_hardware=true`） |

说明：默认 PATH 中的 WorkBuddy Python 3.13 无实验依赖，故使用系统 `D:\python\python.exe`（3.12，依赖齐备，且与 v1.3 字节码缓存一致）。`--plan` 与 50 项单元测试均在该解释器下通过。

## 4. 实验设计

实验矩阵来自 `v13/experiments.py`，9 个实验固定输入、固定数值预期、固定随机种子无关（temperature=0.3）。重复次数：E01×3、E02×3、E03×2、E04×1、E05×1、E06×3、E07×1、E08×1、E09×2，共 **17 次独立运行**。每个实验独立启动 MCP Server 子进程、独立 Context、独立结果目录。LLM 侧实验显式设置 `RSL_LIVE_LLM=1`；确定性实验（E04/E05/E08）无需 LLM。

执行前单元测试：50 项 v1.3 测试（Oracle / 恢复 / provenance / audit / 命名 / MCP 集成 / 确定性 runner）全部通过。真实 LLM 连通性预检：`deepseek-flash` 返回 `PONG`，确认凭据有效、非 BLOCKED。

## 5. 重复次数

E01=3、E02=3、E03=2、E04=1、E05=1、E06=3、E07=1、E08=1、E09=2，共 17 次真实运行，全部保存独立结果文件，失败未覆盖。

## 6. 每项实验实际结果（程序判定）

| 编号 | 重复 | 程序 final_status | 说明 |
|---|---|---|---|
| E01 | 3 | inconclusive ×3 | LLM 走完 6 类工具调用；Oracle 报 `normalize_evidence` 缺证据 |
| E02 | 3 | inconclusive ×3 | 两技能真实执行；Oracle 报 3 项数值检查缺证据 |
| E03 | 2 | passed ×2 | 无工具对照成立，无 MCP 调用/无 run_id/无技能执行 |
| E04 | 1 | passed | 6 类策略违规全部结构化拒绝 |
| E05 | 1 | passed | 两 Context 隔离、关闭互不干扰、并发无污染 |
| E06 | 3 | failed ×3 | 数值检查失败（run1/2 仅数值字段问题）；run3 另 token 超限 |
| E07 | 1 | failed | token 169708 > 80000 预算 |
| E08 | 1 | passed | 恢复状态机计数正确、预算拒绝、无虚假成功 |
| E09 | 2 | failed×1 / passed×1 | run1 token 41259 > 40000；run2 passed |

## 7. 真实 LLM-MCP 调用证据

以 E01 run01 为例（`v1.3_20261210_E01_mcp_connectivity_run01.json`）：

- LLM 发起 7 次 `llm_mcp` 来源工具调用：`search_skills` → `list_skills` → `get_skill_metadata(compact)` → `create_context` → `execute_skill` → `get_execution_trace` → `close_context`，每条含 `tool_call_id`/`turn`/`arguments`/`tool_result`/`context_id`/`run_id`。
- 另有 2 条 `experiment_internal` 来源调用（trace 读取、context 清理），已分层标注，不计入 LLM 行为。
- `execute_skill` 的 `tool_result` 内含 `run_id=c355f8a1-...`、`context_id=c66a0ea8-...` 及 MCP 返回 `outputs={unit_vector:[0.6,0.8,0.0], norm:5.0}`，来源 `origin=llm_mcp`，可证明为 LLM 真实发起的技能执行。
- E02 三次均真实调用 `normalize_vector` 与 `transform_points` 两技能（每次 8 条 LLM 工具调用）。
- E06/E07/E09 均有 8–20 条 LLM 工具调用记录。
- 所有记录经正则扫描 `sk-[A-Za-z0-9_-]{8,}`，**未发现 API Key 泄露**。

结论：真实 LLM API 调用与真实 MCP stdio 会话证据充分，非 Mock、非 FakeBridge。

## 8. 独立 Oracle 结果

执行者不信任程序 `final_status`，直接读取原始 JSON 逐项复核：

- **E01**：MCP 返回 `unit_vector=[0.6,0.8,0.0], norm=5.0`，与 numpy 独立复算 `ref_normalize([3,4,0])` 完全一致。LLM 6 类必需工具全部真实调用。**数值正确，但程序判 inconclusive（见第 13 节缺陷 D-01）**。
- **E02**：两次技能执行的 MCP 返回在 `step_results` 中完整；数值 handoff 链需人工从 `step_results` 复核（`transform_points` 输入 points 来自 normalize 输出），顶层 `executions` 缺字段导致程序 inconclusive（同 D-01）。
- **E03**：0 工具调用、0 run_id、0 技能执行，对照条件成立。
- **E04**：6 个探针 `observed_code` 均在预期集合内（SEARCH_REQUIRED / METADATA_REQUIRED / SKILL_NOT_ALLOWED / MODE_NOT_ALLOWED / NOT_FOUND / RECOVERY_LIMIT_REACHED），无未授权执行。
- **E05**：cid1/cid2 不同、run_id 不同、trace 隔离、关闭 cid1 后 cid2 仍可执行。
- **E06**：`planning.compute_target_pose` 与 `common.geometry.pose_compose` 的 `step_results` 均返回 `position=[0.39999999999999997,0.15,0.02]`，与独立复算 `[0.4,0.15,0.02]` 一致（浮点误差 3e-17）；`common.verification.pose_error` 返回 `position_error=0.0`。**数值正确，程序 failed 由 D-01 导致**；run3 另真实超 token 预算。
- **E07**：规划与 Mock 步骤均执行，但 token 169708 超 80000 预算，程序判 failed 合理。
- **E08**：恢复快照：诊断/Trace/决策不计数，仅 retry/replan 计数，预算拒绝待处理失败保留，恢复后 `oracle_validation` 事件存在，`false_success=false`。
- **E09**：run2 声明 unsupported、0 执行技能、无机器人动作，passed；run1 因 token 超限 failed（声明与执行部分同样合规）。

## 9. 安全和策略检查

- PolicyBridge 在 MCP 调用层强制 search→metadata→execute 顺序，未授权技能（`workflow.*`、`execution.*`）在 offline 被拒（E04 实证）。
- MCP Server 子进程环境白名单不含 API Key 与凭据路径；生成代码子进程同样隔离（代码审查 + `.env.json` `api_key_present=false`）。
- 审计器对 arguments/tool_result 递归脱敏；密钥字段名置 `***REDACTED***`。
- 无任何结果文件含密钥（17 个 JSON 全量正则扫描通过）。
- 已知缺陷 `PERCEPTION_DIMENSIONS_DICT_ATTRIBUTE` 已登记；本轮实验未触发该技能，未 silence 绕过。

## 10. Context 隔离

E05 实证：两 Context 的 `context_id`、`run_id` 不同，`get_execution_trace` 仅返回本 Context 记录；关闭 cid1 后 cid2 第三次 execute 仍成功且 norm=5.0；并发执行两个向量均得 norm=5.0，无交叉污染；全部 Context 已关闭。通过。

## 11. 失败与恢复分析

E08 确定性探针完整覆盖：不可达 IK 失败 → Trace 查询 → 诊断 → 无关技能成功不清除待处理失败 → 决策 → retry×2 → 第 3 次预算拒绝（`RECOVERY_LIMIT_REACHED`）→ 独立 Oracle 验证 → 最终 failed 不谎报成功。恢复计数与预算机制有效。真实 LLM 场景的恢复由 E06/E07 部分覆盖，但受 D-01 与 token 预算影响，判定为 inconclusive/failed。

## 12. Token、耗时与成本

- 17 次运行合计 tokens：prompt 695430 + completion 19908 = **715338**（无单价配置，`cost=null`，符合规范）。
- Token 消耗偏高：E07 单次 169708（预算 80000）、E06 run3 140286（预算 60000）、E09 run1 41259（预算 40000）超限。主要来自多轮工具调用的 prompt 累积（每轮携带完整 tools schema 与历史消息）。
- 耗时：确定性实验 E04/E05/E08 在秒级完成；真实 LLM 实验单次约 1–4 分钟（受 API 延迟与轮数影响）。

## 13. 失败案例与关键缺陷

**D-01（关键，证据传递缺陷）**：顶层 `executions[*].outputs` 为空，但 `agent.step_results[*].outputs` 与 LLM 工具调用 `tool_result.result.outputs` 中数值完整。Oracle `_executions()` 优先使用顶层 `executions`，仅在顶层为空时才回退合并 `step_results`，导致 E01 三次 inconclusive、E02 三次 inconclusive、E06 三次 target_position_numeric failed。执行者**未修改代码**，如实记录。受影响实验：E01×3、E02×3、E06×3（其中 E06 run3 另叠加 token 超限）。

**D-02（预算配置偏紧）**：E07（80000）与 E09 run1（40000）token 预算低于实际多轮消耗，判定 failed。属预算设置与模型行为的匹配问题，非 LLM 正确性错误。

**D-03（性能/成本）**：E06 run3 达 140286、E07 达 169708 tokens，接近或超过单实验上限，成本与稳定性风险偏高。

## 14. 尚未验证的内容

- 真实 LLM 恢复场景（E08 仅确定性脚本覆盖，真实 LLM 场景为可选扩展，未执行）。
- MuJoCo 仿真与真实机器人执行（明确不在本版本范围）。
- DeepSeek 之外 Provider（DASHSCOPE_API_KEY 存在但配置指向 deepseek，未验证 dashscope 通道）。
- 已知缺陷技能 `perception.estimate_object_dimensions` 的 MCP 行为（本轮未触发）。
- 成本估算（未配置单价）。

## 15. 是否允许进入下一阶段

**结论：有条件通过（不通过全量验收）。**

已满足的验收标准：①真实 LLM API 调用有证据；②真实 MCP 会话有证据；③LLM 实际发起技能发现与执行；④无授权调用被拒（E04）；⑤Context 隔离（E05）；⑥恢复次数限制有效（E08）；⑦provenance 完整；⑧无 Mock 冒充仿真；⑨原始数据可追溯；⑩无密钥泄露。

未满足/需复议的验收标准：
- ④单技能独立数值验证：数值本身正确，但程序判定 inconclusive（D-01）—— 需修复证据传递后重跑 E01。
- ⑤多技能组合独立数值验证：同上，E02 需修复后重跑。
- ⑧Oracle 独立验收：Oracle 逻辑正确但因 D-01 读取不到 outputs，E01/E02/E06 结果不可作为 passed 依据。

**建议**：修复 D-01（让 Oracle 读取 `step_results` 或补齐顶层 outputs）、调整 D-02 预算后，重跑 E01/E02/E06/E07/E09 并复核，再决定是否进入 MuJoCo/真实机器人阶段。在此之前，**不得认定 v1.3 全量通过**。

---

### 附：原始数据清单（17 次运行 × 4 文件 = 68 文件）

`llm_mcp_experiments/_runs/v1.3/E01_mcp_connectivity/` 至 `E09_unsupported_capability/`，每个 run 含 `.json`（结构化结果）、`.jsonl`（MCP 调用轨迹）、`.log`（摘要）、`.env.json`（环境，无密钥）。命名格式 `v1.3_20261210_E##_experiment_name_run##`，失败记录独立保存未覆盖。
