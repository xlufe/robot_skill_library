# planning/motion_planning — 运动规划

范围：运动学求解、可达性分析、关节限位检查、奇异性分析、碰撞检测与避障、双臂协调、全身运动规划。

已实现：
- `planning.solve_constrained_ik`（position-only DLS，含关节限位、位置容差与超时）
- `planning.check_collision`（ObjectState 有向包围盒两两 SAT + 可选末端球体检查）
- 可达性与限位复用 L1：`common.kinematics.check_reachability` / `check_joint_limits`

未实现：机器人连杆网格/三角面片自碰撞、真实避障约束、双臂协调与全身规划。
`planning.plan_trajectory` 仍不接入碰撞约束。
