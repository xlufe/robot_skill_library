# decision/strategy_selection — 策略选择

范围：目标物体选择、操作策略选择、双臂及多机器人任务分配、异常处理决策。

已实现：
- `decision.select_target_object` — 语义标签或确定性默认选择
- `decision.select_grasp_strategy` — 按物体最大尺寸选择 top/side/two_hand
- `decision.decide_recovery_action` — 按错误关键词与重试预算输出 retry/replan/abort

未实现：`select_operating_arm`（当前模型为单臂）、多机器人任务分配。
