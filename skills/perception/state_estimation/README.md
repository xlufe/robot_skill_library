# perception/state_estimation — 本体与力觉状态

范围：机器人自身状态感知、力觉与触觉感知、多传感器融合。

已实现：
- `perception.estimate_robot_state` — 通过 RobotAdapter 读取关节、末端位姿与夹爪状态
- `perception.detect_contact` — 对调用方提供的六维力/力矩读数做阈值判定（纯计算，不采集传感器）

未实现：真实力觉/触觉传感器采集、多传感器融合。
