# ComputeTargetPoseSkill 三维局部坐标变换修复报告

> 范围：仅 `skills/planning/skills.py` 中 `ComputeTargetPoseSkill` 及其 Metadata 与专项测试。
> 未修改 Placement/Grasp 规划、FK/IK/Jacobian、RobotModel、MoveToPose、MCP 工具签名与二维运动学。

## 1. 修改文件清单

| 文件 | 变更 |
|---|---|
| `skills/planning/skills.py` | `ComputeTargetPoseSkill.execute` 将 `offset_m` 经 `R_obj = quat_to_rotmat(object_pose.orientation)` 变换后再叠加；补充有限性检查；Metadata 明确局部偏移/世界 +Z/坐标系规则 |
| `tests/integration/test_compute_target_pose.py` | 新增 15 项确定性专项测试 |
| `docs/ComputeTargetPose局部坐标修复报告.md` | 本报告 |
| `docs/测试报告.md` | 由 `python tests/run_tests.py` 重新生成 |
| `skills/planning/grasp_planning/README.md` | 说明 offset_m 为物体局部偏移 |

## 2. 坐标变换公式

```text
R_obj        = quat_to_rotmat(object_pose.orientation)   # 3×3
offset_frame = R_obj @ offset_m                          # 物体局部 → frame_id 坐标
p_target     = object_pose.position + offset_frame + [0, 0, approach_height_m]
```

- `offset_m`：物体**局部坐标系**下的偏移（m），不得直接当作世界偏移。
- `approach_height_m`：沿 `object_pose.frame_id` 的 **+Z** 增加的高度（m）。
- `target_pose.orientation = object_pose.orientation`；`frame_id` 保持一致。
- 四元数使用现有 `Pose` 与 `quat_to_rotmat`，未重复实现旋转算法。

确定性反例：物体位置 `[1,2,0]`、绕 Z 轴 90°、局部偏移 `[1,0,0]`、approach 0
→ 正确输出 `[1,3,0]`，不是 `[2,2,0]`。

## 3. 输入与坐标系约束

- `object_pose` 必须有效。
- `offset_m` 必须为有限三维向量；`approach_height_m` 为有限非负数（参数契约范围 [0,1]）。
- 计算结果必须是有限三维位置，否则拒绝。
- `frame_id` 缺省沿用 `object_pose.frame_id`；不一致时拒绝；不查询 TF、不混合不同坐标系。
- 输出 `Pose` 有效，姿态与 frame 均保持与 `object_pose` 一致。

## 4. Metadata 一致性

- 保持 `skill_id = planning.compute_target_pose` 与公开输入/输出字段名不变。
- `parameter_specs` 明确 `offset_m` 为物体局部坐标偏移、`approach_height_m` 沿 frame +Z。
- `output_semantics` 明确 `target_pose` 公式与 `offset_m` 为原样回显的局部偏移。
- `math_formula`、`units`、`unsupported_conditions`、`success_criteria`、`scope`
  已同步；`scope` 明确只做几何变换，不检查可达性/碰撞、不查询 TF。
- 测试校验运行时输出键与 Metadata 声明完全一致。

## 5. 新增测试（15 项）

1. 单位旋转保持原有计算；
2. 绕 Z 90°，局部 X → 世界 Y（反例断言不得为 `[2,2,0]`）；
3. 绕 Z 180°，偏移方向反转；
4. 绕 X 90°，局部 Y→Z、Z→-Y；
5. 绕 Y 90°，局部 X→-Z、Z→X；
6. 局部偏移与 approach 分量分别正确；
7. approach 始终沿 frame +Z（四种姿态参数化）；
8. 零偏移返回物体位置；
9. 非有限 offset 拒绝；
10. 负 approach 拒绝；
11. frame 不一致拒绝；
12. 输出姿态保持；
13. 输出 frame 保持；
14. `offset_m` 输出为局部偏移而非世界偏移；
15. 运行时输出与 Metadata 一致。

全部为确定性数学输入，不依赖仿真/真实环境。

## 6. 实际测试结果

| 套件 | 通过 | 失败 | 错误 | 跳过 |
|---|---:|---:|---:|---:|
| ComputeTargetPose 专项 | 15 | 0 | 0 | 0 |
| Planning / Domain / MoveToPose 回归 | 119 | 0 | 0 | 0 |
| Common 数学几何 + 契约 + MCP Metadata | 132 | 0 | 0 | 0 |
| 全量 `python tests/run_tests.py` | **752** | **0** | **0** | **0** |

## 7. 尚未解决的问题

- 本技能只做几何变换，不检查可达性、碰撞或关节限位。
- 不提供 TF 查询；跨坐标系输入仍被拒绝。
- 输出姿态直接沿用物体姿态，不处理局部接近方向（approach 固定为 frame +Z）。
- 真实任务中的局部系定义（工具系/物体几何系）需由调用方与上游感知约定一致。
