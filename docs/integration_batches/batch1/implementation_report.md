# 第一批实施报告

本批目标是从明确的模型结构和观测数据得到可复核的运动学与几何结果。代码进入当前工程，旧库只用于源码对照与隔离数值复验。基线为 wait 分支 fe2fa26。

## 可调用能力

|入口|输入|结果与限制|
|---|---|---|
|runtime.robot_models.load_urdf / load_mjcf|本地文件、显式 base_link 和 end_effector_link|RobotModel 串联链。不会开放 MCP 文件访问或连接适配器。|
|perception.project_points|points、frame_id、camera_intrinsics、camera_pose|像素、光轴深度、有效掩码、原始行号|
|perception.unproject_pixels|pixels、depth_m、camera_intrinsics、camera_pose|目标系三维点、有效掩码、原始行号和 frame_id|
|perception.voxel_downsample|points、frame_id、voxel_size_m|体素质心、整数键、每格计数和点到体素映射|
|perception.pass_through_filter|points、frame_id、axis、minimum_m、maximum_m|闭区间保留点、掩码和索引|
|perception.remove_outliers|points、frame_id，选填 k、std_ratio、backend|每点平均距离、保留阈值和原始行映射|
|perception.segment_plane|points、frame_id、distance_threshold_m，选填 iterations、seed|单位法向、平面方程、分区与 RMS 残差，或 valid=false 和失败原因|
|perception.estimate_object_geometry_from_points|points、frame_id，选填 ambiguity_ratio|观测质心、协方差、主轴、特征值、观测包围盒、有效性和歧义|

七项公开计算均为感知 L2。数值函数放在 common/geometry 与 common/pointcloud，避免把同一个算法同时注册成 L1 与 L2。纯计算不读机器人状态。现有 BaseSkill 负责参数、校验、SkillResult 和执行来源，SkillService 仍提供原来的九个工具。[迁移清单](migration_manifest.md)和[算法来源](../../skill_sources/README.md)分别记录选择与依据。

## 从 XML 到串联链

按命名连杆建树并检查整个文件的节点唯一性、父子关系与循环。沿末端回溯到显式基座后反转路径。每个活动关节的零位为前序固定段和关节自身零位的有序乘积。MJCF 的非零关节中心 a 产生 T_body · Trans(a) · Motion(q) · Trans(−a)，末项并入下个关节或工具偏移。URDF 的固定轴 RPY 使用 Rz Ry Rx。MJCF 四元数从 wxyz 转 xyzw。模型只声明数值运动学，不声明硬件执行能力。

在旧版对照中，等价 URDF 的正解与独立矩阵一致。旧 MJCF 未写 compiler.angle 时按弧度解释 90，导致与独立矩阵不一致。本批按 [MJCF 的角度约定](https://mujoco.readthedocs.io/en/stable/XMLreference.html#compiler) 将缺省角度视为度并转弧度。未安装 MuJoCo 也能读取子集。缺少位置限位无法满足现有 JointModel 时拒绝，缺速度按关节记录 None。细节见[模型说明](../../../runtime/robot_models/README.md)。

## 观测几何与错误语义

1. T_target_camera 是相机坐标到目标坐标的真实刚体变换。投影时取逆，计算 u=fx·X/Z+cx 和 v=fy·Y/Z+cy。反投影先求 ((u−cx)Z/fx, (v−cy)Z/fy, Z)，再乘正向变换。抽取 Common 已有 transform_points 的数值主体以及原传感器几何中的 pinhole_xyz。单点、深度图和批量入口复用公式。原两个技能的签名和结果未改。
2. 体素键取 floor(p/s)，每个键输出质心。直通区间含上下边界。统计滤波比较 k 近邻均距和 μ+λσ，分块控制空间。默认 NumPy 后端的时间仍是 O(N²)。可选 SciPy 仅在调用者指定时导入。
3. RANSAC 使用局部随机数发生器。先按内点数、再按误差比较，最佳共识集经 SVD 重拟合后再按 |n·p+d|≤阈值划分。法向符号只用于重复性，不能说明物理朝向。
4. 取去中心坐标 X 的总体协方差 XᵀX/N，按特征值降序构造右手基 R。包围盒中心为观测均值加 R·(min+max)/2，尺寸为 max−min。主轴符号无法由二阶矩唯一确定。秩不足时 valid=false，相邻特征值接近时提示连续旋转歧义。观测质心、观测盒中心和真实中心是不同概念。本批没有生成真实六维物体位姿，也没有输出抓取方向。
5. 参数非法时用现有 ValidationError。可明确判定无平面或观测秩不足时返回 valid=false 和 failure_reason。调用成功只说明计算结束，调用方要检查几何结果。原 estimate_object_pose 继续按 ID 查询观测快照。

## 验证入口

见[测试报告](test_report.md)、[兼容性核对](compatibility_report.md)与[边界清单](remaining_issues.md)。当前结果只覆盖第一批，不含抓取候选、路径搜索、控制律或独立 Sandbox。
