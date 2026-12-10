# decision/strategy_selection — 策略选择

范围：目标物体选择、操作策略选择、双臂及多机器人任务分配、异常处理决策。

已实现：
- `decision.select_target_object` — 语义标签或确定性默认选择
- `decision.select_grasp_strategy` — 按物体最大尺寸只返回当前单臂可执行的
  `top_grasp` / `side_grasp`；最大边 > 0.15 m 需要 `two_hand_grasp` 时明确
  返回 `ConfigurationError`，不返回下游无法执行的策略，也不改名伪装为单臂
- `decision.decide_recovery_action` — 按错误关键词与重试预算输出 retry/replan/abort

未实现：`select_operating_arm`（当前模型为单臂）、多机器人任务分配。
