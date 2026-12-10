# planning — 规划技能

职责：把决策结果转为满足运动学、动力学、环境及安全约束的可执行方案。
负责组织算法、生成约束、筛选候选结果和处理规划失败，不重复实现 FK/IK/Jacobian 等基础算法（复用 common/）。

> 状态：已实现（复用 common 数值算法；仅有物体级包围盒碰撞检查，无机器人连杆碰撞与动力学约束）。

## 速度约束

- `serial_chain` 以 `JointModel.max_velocity` 为权威来源；全部关节定义时派生
  `RobotModel.max_velocity`，部分定义时模型级数组为 `None`，逐关节值不丢失。
- `RobotModel.velocity_limits(requested=None)` 返回 `(速度数组, 有效掩码)`；
  未约束关节为 `NaN` 且掩码为 `False`，不伪造 `0` 或 `Inf`。
- `PlanningConstraints.for_model()` 逐关节合并：请求只收紧模型限制；模型未定义
  而请求覆盖的关节采用请求值；两者都没有时保持未约束。
- `PlanTrajectory` 只对掩码内关节计算 1.875·|Δq|/T 的时间参数化与峰值校验；
  存在有效速度约束时报告 `velocity=verified`，否则 `not_requested`。

## 笛卡尔轨迹约束

`PlanCartesianTrajectory` 不求解 IK，无法把笛卡尔路径映射为关节速度/加速度/限位。
因此：

- 提供 `joint_lower`/`joint_upper`、`max_velocity`、`max_acceleration` 时**明确拒绝**
  （`ConfigurationError`），不静默忽略，也不返回 `verified`；
- `collision_free=True` 继续明确标记为不支持；
- `constraint_report` 对未提供的关节空间约束写 `not_requested`，对位置/姿态容差与
  超时写 `not_applicable`（它们不约束笛卡尔几何插值）。

## 碰撞检查

`planning.check_collision` 使用 ObjectState 有向包围盒近似，检查物体两两碰撞并可检查
末端球体；不检查机器人连杆网格或真实避障约束。
