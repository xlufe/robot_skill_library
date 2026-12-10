# tests/integration — 集成测试

状态：**已实现**。面向技能组合与接口契约：依赖解析、参数传递、执行日志、
技能检索与注册、MCP 编解码与元数据、执行层安全验证。

覆盖范围：

- `test_domain_skills.py` / `test_domain_skills_extended.py` — 五大能力域 40 个技能；
- `test_workflows.py`、`test_pick_place_grasp_order.py` — 三个 L3 基线与调用顺序；
- `test_completed_skills.py` — 点云聚类、接触判定、包围盒碰撞、碰撞事件、插入验证；
- `test_execution_safety.py` — MoveToJoints 回读、ExecuteTrajectory 前后校验、
  抓取策略/坐标系、笛卡尔约束拒绝；
- `test_move_to_pose_verification.py` — 名称重排、时间戳新鲜度、FK 回代；
- `test_velocity_constraints.py` — 速度约束合并与轨迹校验；
- `test_common_contract.py` / `test_kinematics_3d_contract.py` — L1 Metadata 契约；
- `test_mcp_*.py` — MCP 协议、编解码、检索、并发与元数据；
- `test_round3_p0/p1/p2.py`、`test_compute_target_pose.py`、`test_source_and_context.py`
  — 历史整改回归。

集成测试仍使用 Mock 适配器与内存世界状态，`source=mock`；**不是**物理仿真或
真实硬件验证。
