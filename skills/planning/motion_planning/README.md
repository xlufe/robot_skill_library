# planning/motion_planning — 运动规划

范围：运动学求解、可达性分析、关节限位检查、奇异性分析、碰撞检测与避障、双臂协调、全身运动规划。

已实现：`planning.solve_constrained_ik`（position-only DLS，含关节限位、位置容差与超时）。
可达性与限位复用 L1：`common.kinematics.check_reachability` / `check_joint_limits`。

未实现：`check_collision`（无碰撞检测器，显式请求 collision_free 会失败），双臂协调与全身规划。
