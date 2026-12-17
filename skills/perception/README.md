# perception — 感知技能

职责：获取、理解和估计机器人及环境的当前状态。
输出使用统一结构化类型：WorldState / ObjectState / RobotState / Pose / np.ndarray 点云。

包含 vision、localization、scene_understanding、state_estimation 四个子域。

> 状态：已实现（Mock 观察 + 纯几何计算）。真实相机检测/分割尚未接入；检测数据 source=mock。

## 通用几何技能

7 个新增 L2 均为纯函数。perception.estimate_object_pose 沿用已有 detected_objects 快照。perception.estimate_object_geometry_from_points 只接收外部已分离的点云，输出观测几何与姿态歧义。

- perception.project_points 输入 points、frame_id、camera_intrinsics 和 camera_pose。点的 frame_id 必须等于 camera_pose.frame_id。
- perception.unproject_pixels 输入 pixels、depth_m、camera_intrinsics 和 camera_pose。深度为一维光轴深度数组，单位 m。
- 两者采用无畸变内参 fx、fy、cx、cy。成对给出 width 和 height 时才裁剪至半开图像边界。输出有效行、原长 valid_mask 和原始 indices。空输入合法。Python 侧过滤非有限行，MCP 在解码时拒绝含 NaN 或 Inf 的数组。
- perception.voxel_downsample、pass_through_filter、remove_outliers、segment_plane 以及上述点云几何估计均要求 points、frame_id，参数与结果见[点云说明](../../common/pointcloud/README.md)。通过 MCP 时先读 get_skill_metadata 返回的 examples 示例。过滤结果可能为空，拟合和三维包围盒应同时检查 valid 和 failure_reason。
- perception.estimate_object_geometry_from_points 可选 measurement_resolution_m（米）用于按传感器/测量分辨率判断最小可分辨厚度；不提供时不假定真实噪声水平。输出保留原字段并增加数值秩、有效秩、相对厚度、退化类型、geometry_reliable 与厚度可观测性诊断。
- perception.segment_plane 允许部分重复点，在唯一点集上采样、评分和重拟合，最终内外索引始终对应原始输入行；全部重合、独立点不足、共线或不足三点仍返回 valid=false，具体细分原因见 failure_detail。
