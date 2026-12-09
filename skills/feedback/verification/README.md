# feedback/verification — 结果验证

范围：执行前后场景差异分析、抓取/放置/堆叠/插入结果验证、末端位姿与轨迹跟踪误差分析、接触力验证、任务完成度评估。

已实现：
- `feedback.verify_grasp` / `verify_placement` / `verify_stack` / `verify_lift`
- `feedback.verify_target_pose` — 位置 + 四元数短弧姿态误差
- `feedback.compare_scene_changes` — 前后 WorldState 差分（新增/移除/移动）
- `feedback.evaluate_task_success` — 多项检查按必需项聚合

未实现：`verify_insertion`（无插入装配模型/传感器）、接触力验证。
