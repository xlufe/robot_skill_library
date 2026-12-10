# workflows/cube_lift — Cube Lift

状态：**已实现**（Mock 状态 + 平面运动学执行）。抓取并抬升方块的第一批复合技能之一。

步骤：`detect_object` → `estimate_object_pose` → `select_grasp_strategy` →
`compute_grasp_pose` → `solve_constrained_ik(grasp)` → `plan_trajectory` →
`execute_trajectory` → `grasp` → `verify_grasp` → `compute_lift_pose` →
`solve_constrained_ik(lift)` → `plan_trajectory` → `execute_trajectory` → `verify_lift`。

- 若模型未声明 `vertical_motion` 能力，工作流明确返回
  `capability_unsupported: vertical_motion`，不伪造抬升成功。
- 所有步骤记录在 `outputs["steps"]`；执行结果 `source=mock`。
- 未实现：真实 Z 升降、力控抓取、MuJoCo/硬件验证。
