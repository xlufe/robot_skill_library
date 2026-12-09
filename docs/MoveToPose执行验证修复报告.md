# MoveToPoseSkill 执行结果验证修复报告

> 范围：`skills/execution/skills.py` 的 `MoveToPoseSkill`、时间戳/关节顺序契约文档与专项测试。
> 未改 FK/IK/Jacobian、RobotModel 结构、其他执行技能、Planning/Feedback、MCP 工具签名与二维运动学；
> 未增加 RobotAdapter 必需方法或改变现有接口签名。

## 1. 四轮修复概览

| 轮次 | 问题 | 状态 |
|---|---|---|
| 第一轮 | `joint_positions` 路径用 `position_error_m` 默认 0，命令成功被当成到达目标 | 已修复 |
| 第二轮 | 旧 RobotState 可能冒充执行后状态 | 已修复 |
| 第二轮 | base/world 被无条件视为重合 | 已修复（仅 planar 保留） |
| 第二轮 | 极小姿态误差 `arccos` 精度不足 | 已修复（相对四元数 + atan2） |
| 第二轮 | 不支持姿态控制的模型接受非恒等目标姿态 | 已修复（执行前拒绝） |
| 第三轮 | “时间戳相同 + 关节值不同”被误判为新鲜，旧缓存 q2 可冒充实际 q1 | 已修复（严格时间戳） |
| 第四轮 | 只校验维度/有限性，未校验关节名称与顺序，错误顺序可能送入 FK | 已修复（名称校验 + 重排） |

## 2. 修改文件清单

| 文件 | 变更 |
|---|---|
| `skills/execution/skills.py` | `MoveToPoseSkill`：关节名称/顺序契约、严格新鲜度、FK 回代、位置/姿态误差、坐标系规则、非恒等目标拒绝 |
| `runtime/adapters/mock/mock_robot_adapter.py` | 时间戳语义修正（样本更新时刻）；文档明确返回 names = 模型 names、values 同序 |
| `core/types.py` | `JointVector` 文档明确 timestamp 为采集/更新时刻 |
| `runtime/interfaces/robot_adapter.py` | 文档明确时间戳与关节名称/顺序契约；未改签名 |
| `tests/integration/test_move_to_pose_verification.py` | 47 项专项测试（确定性模型与时间戳，无真实 sleep） |
| `docs/MoveToPose执行验证修复报告.md` | 本报告 |
| `docs/测试报告.md` | 由 `python tests/run_tests.py` 重新生成 |
| `skills/execution/motion/README.md` | 同步严格新鲜度与关节顺序规则 |

## 3. 关节名称与顺序处理规则

### 3.1 名称非空（严格校验）

对执行前后读取的 `JointVector`：

1. values 维度必须等于 `RobotModel.dof` 且全部有限；
2. names 必须是序列，名称非空字符串；
3. names 数量必须等于 dof；
4. 不允许重复名称；
5. `RobotModel.joint_names` 必须非空；
6. names 集合必须与模型集合完全一致，记录 unknown / missing；
7. 顺序一致 → 直接使用；集合一致但顺序不同 → 按
   `index = [provided.index(name) for name in model.joint_names]` 重排 values 后再 FK。

任一项失败 → 该数据源被拒绝（`result_verification`），并记录 `rejected_reason` 与明细。

### 3.2 名称空（兼容契约）

- Adapter 返回空 names 时，按 RobotAdapter 文档契约：values 必须已按
  `RobotModel.joint_names` 顺序排列，允许按位置使用。
- `RobotModel.joint_names` 为空且无法建立映射 → 保守拒绝（`model_joint_names_missing`）。

### 3.3 回退与最终失败

- `RobotState` 名称不合约 → 继续检查 `get_joint_positions()`。
- 第二个数据源必须同时满足严格时间戳与名称契约才允许使用。
- 两个来源均不合格 → `stage=result_verification` 失败；不返回 SUCCESS / `verified=true`。
- 不得将未重排的错误顺序关节值直接送入 FK。

## 4. 测试覆盖（47 项）

第四轮新增：

1. 名称与模型顺序一致 → 正常通过（`joint_order_remapped=false`）；
2. 名称顺序相反 → 正确重排后通过；同时断言 `actual_joint_positions` 与 FK 最终位置；
3. 错误顺序 + 构造“错误目标位姿” → 重排后暴露真实误差，禁止虚假 SUCCESS；
4. 未知关节名 → 拒绝并记录 unknown；
5. 缺失关节名 → 拒绝并记录 missing；
6. 重复关节名 → 拒绝并记录 duplicates；
7. 名称数量与 dof 不一致 → 拒绝；
8. RobotState 名称错误、`get_joint_positions` 正确 → 回退成功；
9. 两个来源名称均错误 → 拒绝；
10. names 为空 → 按模型顺序契约通过；
11. 模型无 joint_names → 保守拒绝。

前几轮覆盖（缺失 `position_error_m`、适配器谎报成功、IK 成功但状态未更新、严格新鲜度、坐标系、姿态精度与能力、Metadata 一致性）保留并通过。

## 5. 实际测试执行结果

| 套件 | 通过 | 失败 | 错误 | 跳过 |
|---|---:|---:|---:|---:|
| MoveToPose 专项 | 47 | 0 | 0 | 0 |
| 原有 Execution / Mock / Executor / Round3 / 跨域 / Common 契约 | 143 | 0 | 0 | 0 |
| Metadata + 二维/三维运动学回归 | 153 | 0 | 0 | 0 |
| 全量 `python tests/run_tests.py` | **737** | **0** | **0** | **0** |

关键反例：Adapter 返回反向关节名称与对应数值；技能重排为模型顺序后 FK，构造的“错误目标”不再通过（`VERIFICATION_FAILED`）。未重排直接送 FK 仅存在于反面假设，代码路径已消除。

## 6. 接口兼容性

- 未改 MCP 工具签名、`skill_id`、RobotAdapter 方法/参数、RobotModel 结构。
- 新增输出 `joint_order_remapped`（bool）；其余输出与上一轮一致。
- 兼容规则：
  - names 为空 → 按文档契约按模型顺序使用；
  - 模型无 names → 保守拒绝（此前可能按维度直接使用）。
- 行为收紧（预期）：名称重复/未知/缺失/数量不符或错误顺序无法建立映射 → `FAILED`，不再可能通过维度相同绕过。

## 7. 尚未解决的问题

- 任意坐标系转换仍依赖外部 TF；serial_chain 只接受同系。
- 真实驱动若 names 为空但返回顺序与模型不一致，上层无法独立发现；依赖 Adapter 契约与驱动正确性。
- 真实设备回读时序、噪声与容差标定尚未验证。
- 建议后续评估单调递增 `sample_sequence` 与显式关节映射接口（本轮未扩展接口）。
