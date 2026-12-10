# planning/grasp_planning — 抓取与放置规划

范围：几何目标计算、目标位姿生成、抓取位姿生成与筛选、接触规划。

已实现：
- `planning.compute_grasp_pose` — 按策略生成抓取位姿；要求有效 Pose、frame_id 仅
  base/world、Z≈0、姿态仅绕 z；side_grasp 的局部偏移按物体 yaw 旋转；
  输出保留输入坐标系，不把 world/camera 改标为 base；`two_hand_grasp` 明确拒绝
- `planning.compute_target_pose` — 物体局部偏移经姿态旋转变换后叠加接近高度（沿 frame +Z）
- `planning.compute_placement_pose` — 桌面放置或按目标方块顶面堆叠的放置中心位姿
- `planning.compute_lift_pose` — 抬升位姿（要求 vertical_motion 能力）

未实现：接触规划与真实抓取质量评估。
