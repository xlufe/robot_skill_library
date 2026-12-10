# runtime/interfaces — 统一接口契约

状态：**已实现**。定义 `RobotAdapter` 抽象接口供技能层依赖，屏蔽厂商 SDK 差异。
抽象方法：`get_joint_positions` / `get_joint_velocities` / `get_end_effector_pose` /
`move_to_joints` / `move_to_pose` / `execute_trajectory` / `open_gripper` /
`close_gripper` / `get_robot_state` / `emergency_stop`，以及 `source` 与
`robot_model` 属性。

统一数据约定（坐标系、单位、四元数顺序、时间戳）由 `core` 定义。接口不包含
真实控制器实现；`Controller` 等更细粒度接口尚未定义。
