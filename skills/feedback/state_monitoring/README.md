# feedback/state_monitoring — 状态监控

范围：执行状态监控、碰撞事件检测、物体滑落检测、执行超时检测。

已实现：`feedback.detect_object_slippage` — 比较夹爪持有物体的期望位姿与当前位姿。

未实现：`detect_collision_event`（无碰撞检测/事件流）、独立执行超时监控。
