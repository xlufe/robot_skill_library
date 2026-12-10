# core — 统一数据类型与异常

状态：**已实现**。全局共享的数据契约，所有能力域共用，避免各模块自定义类型导致
技能无法组合。

## 实际文件

| 文件 | 内容 |
|---|---|
| `types.py` | `Pose`、`JointVector`、`Trajectory`、`PlanningConstraints`、`RobotModel`、`JointModel`、`JointType`、`quat_*` 工具、`COORDINATE_CONVENTIONS` |
| `states.py` | `WorldState`、`ObjectState`、`RobotState`、`RobotCapabilities`、`GripperState`、`PointCloud` |
| `skill.py` | `SkillMetadata`、`SkillParameter`、`BaseSkill`、`SkillCategory`、`SkillLevel`、实现类型与验证状态枚举 |
| `skill_result.py` | `SkillResult`、`ExecutionStatus`、`VerificationInfo`、`Provenance` |
| `exceptions.py` | 统一异常体系与 7 类 `error_code` 映射 |

## 数据约定

- 右手系，世界系 Z 向上；长度 m、角度 rad；四元数 `(x, y, z, w)` scalar-last。
- `Pose` 表示 `T_target_source`；`frame_id` 为目标坐标系名称。
- `RobotModel` 支持 `planar_revolute` 与 `serial_chain` 两种运动学类型；
  `serial_chain` 以 `JointModel` 元组为关节参数权威来源，其余关节数组是派生只读视图。
- `PlanningConstraints.for_model()` 逐关节合并速度约束，未约束关节保持未约束，
  不伪造 0 或 Inf。
- `SkillResult.source ∈ {mock, simulation, hardware}`，Mock 结果不得标记为硬件验证。

> 状态：已实现，并由 `tests/unit/test_core*.py`、`test_velocity_limits.py` 覆盖。
> 未实现：TF 动态坐标树、URDF 导入、双臂/移动底盘通用模型。
