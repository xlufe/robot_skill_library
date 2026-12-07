# 三维运动学 MCP 与 Metadata 验证报告

> 范围：四个新增技能的注册、发现、检索、Metadata、执行、编解码与错误语义。
> 本轮实际执行：`tests/integration/test_kinematics_3d_contract.py`（5 个方法，全部 PASS），并通过官方 MCP Client 的 stdio 协议调用真实 Server。

## 1. 注册与发现

| 检查项 | 结果 |
|---|---|
| `examples._setup.ALL_CLASSES` 注册数 | 50（46 + 4） |
| `list_skills(domain="common")` 包含四个新 skill_id | PASS |
| `search_skills("forward_kinematics_3d")` 命中 FK 3D | PASS |
| `get_skill_metadata(mode="compact")` | PASS |
| `get_skill_metadata(mode="full")` | PASS |
| MCP stdio `tools/list` 仍为 9 个工具 | 既有协议测试通过 |

## 2. Metadata 完整性

| 技能 | 输入键 | 输出键 | 结果 |
|---|---:|---:|---|
| `forward_kinematics_3d` | 2 | 3 | PASS |
| `inverse_kinematics_3d` | 17 | 31 | PASS |
| `compute_jacobian_6d` | 6 | 15 | PASS |
| `check_reachability_3d` | 13 | 25 | PASS |
| `check_joint_limits`（扩展） | 3 | 2 | PASS |

- 每个输出键均有非空 `output_semantics`。
- 参数 `type_name`、默认值、单位、范围、语义均由技能自身 `SkillParameter` 声明。
- 运行时输出键集合与 `metadata.outputs` 完全一致（测试 18）。
- 内部阈值、15 次重试上限、`rank_tol_z`/`sigma_thr` 未进入 Metadata 或 MCP 参数。

## 3. 执行验证

通过 `SkillService` 与真实 MCP stdio 两种路径执行：

| 路径 | 用例 | 结果 |
|---|---|---|
| SkillService | `forward_kinematics_3d` + serial_chain 模型 | PASS，输出 frame=base |
| SkillService | 错误 `joint_positions` 长度 | PASS，结构化 `VALIDATION_ERROR` |
| MCP stdio | `create_context` → `execute_skill` FK 3D → `close_context` | PASS |
| MCP stdio | `list_skills` / `get_skill_metadata` | PASS |

## 4. 编解码

- `RobotModel`/`JointModel` 已登记 codec；serial_chain 编码包含 `$type: JointModel`。
- `decode(encode(model))` 保持 dof、joint 顺序、限位、frame、end_effector_offset。
- V5 旧 planar payload 缺少 `joints/base_frame/end_effector_frame/end_effector_offset` 时按默认值补齐。
- serial_chain 缺 joints、未知字段、错 shape、错 dof 均返回 `VALIDATION_ERROR`。
- codec 对合法字段 `diagnostic_configuration` 不再误脱敏；工具签名与错误码结构未变。

## 5. 结论

四个新增技能已完成 MCP 注册、发现、检索、Metadata、执行与编解码验证；`check_joint_limits` 扩展保持原契约。
