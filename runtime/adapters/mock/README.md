# runtime/adapters/mock — Mock 机器人适配器

状态：**已实现**。`MockRobotAdapter` 提供与真实 `RobotAdapter` 一致的调用语义，
用于无硬件时的开发、示例与集成测试：

- 关节位置/速度读写，`JointVector.names` 可配置；
- `move_to_joints` / `move_to_pose` / `execute_trajectory`，含平面 IK 回退；
- 夹爪开合、抓取附着、物体位置更新与释放落位；
- 急停、结果 `source` 标记、状态快照。

所有结果 `source=mock`，属于 Mock/内存验证，不代表物理仿真或真实硬件验证。
已知限制：状态快照存在可变引用问题（本轮只记录、不调整实现）；对 `serial_chain`
笛卡尔轨迹仍使用平面 IK 回退，不能当作该组合的端到端验证。
