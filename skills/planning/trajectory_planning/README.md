# planning/trajectory_planning — 轨迹规划

范围：关节空间轨迹规划、笛卡尔空间轨迹规划、轨迹优化与平滑、轨迹时间参数化。

已实现：
- `planning.plan_trajectory` — 关节空间五次多项式时间参数化，真实速度/加速度约束检查
- `planning.plan_cartesian_trajectory` — 笛卡尔位置五阶平滑 + 四元数球面插值

笛卡尔轨迹约束边界：
- 不求解 IK，因此无法验证关节限位、`max_velocity`、`max_acceleration`；提供这些约束时
  明确抛出 `ConfigurationError`，不静默忽略、不写 `verified`。
- `collision_free=True` 明确标记为不支持。
- `constraint_report` 对未提供的关节约束写 `not_requested`；位置/姿态容差与超时写
  `not_applicable`。

未实现：`optimize_trajectory` 轨迹优化器与带碰撞约束的重新规划。
