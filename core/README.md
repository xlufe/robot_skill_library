# core — 统一数据类型与异常

全局共享的数据契约，所有能力域共用，避免各模块自定义类型导致技能无法组合。

## 计划内容
- `types.py`：`Pose`、`JointVector`、`Trajectory`、`PlanningConstraints`
- `states.py`：`WorldState`、`ObjectState`、`RobotState`、`PointCloud`
- `skill_result.py`：`SkillResult(success, data, failure_reason, metrics)` 统一执行结果
- `exceptions.py`：统一异常体系（执行错误、前置条件违反、验证失败等）

## 数据约定
须明确坐标系、长度单位、角度单位、四元数顺序与时间戳格式。

> 状态：骨架，待实现
