# perception — 感知技能

职责：获取、理解和估计机器人及环境的当前状态。
输出使用统一结构化类型：WorldState / ObjectState / RobotState / Pose / np.ndarray 点云。

包含 vision、localization、scene_understanding、state_estimation 四个子域。

> 状态：已实现（Mock 观察 + 纯几何计算）。真实相机检测/分割尚未接入；检测数据 source=mock。
