# execution/motion — 运动执行

范围：关节运动、末端执行器运动、轨迹执行、移动机器人控制。

已实现：
- `execution.move_to_pose` — 笛卡尔位姿运动；可携带规划关节解避免重复 IK；
  执行后读取实际关节状态并做 FK 回代：关节样本时间戳必须严格大于执行前基线
  （相等即拒绝，旧缓存不会被接受）；关节名称须与 RobotModel.joint_names 集合一致，
  顺序不同会按模型顺序重排，名称重复/未知/缺失/数量不符会被拒绝；
  再独立验证位置/姿态误差后才报告成功；serial_chain 不套用 planar 的 base/world 重合约定
- `execution.move_to_joints` — 关节空间运动
- `execution.execute_trajectory` — 执行关节/笛卡尔轨迹

未实现：移动机器人底盘控制。
