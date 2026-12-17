# 第一批迁移清单

基于 wait 分支 fe2fa26。读取《旧64与当前71技能逐项映射审计表.xlsx》四张表，以旧库注册装饰器和当前库运行注册表核对。两侧 ID 集合与表内逐行一致，当前层级也一致。旧表的 13 项已有、22 项部分、16 项缺失、13 项不建议迁移是迁移前分类。本批只处理下表，其他行保持现状。

|旧工程 roboskills/ 下的入口|本批处理|当前工程位置|
|---|---|---|
|core/urdf.py load_urdf、core/model.py、core/math3d.py|重写解析，明确基座及末端，固定变换折叠，不猜连续关节限位|runtime/robot_models/urdf_parser.py、parser_types.py|
|core/mjcf.py load_mjcf|重写子集解析，校验角度、四元数及锚点|runtime/robot_models/mjcf_parser.py|
|perception/camera.py project_points_raw、project_points|新增批量投影与索引|common/geometry/camera.py → perception.project_points|
|同文件 unproject_pixels|补批量反投影，保留原单点接口|同模块 → perception.unproject_pixels|
|同文件 depth_to_pointcloud|保留原图像反投影及采样约定，复用已有计算|skills/perception/skills.py 中 depth_to_point_cloud、pixel_to_world_point|
|同文件 voxel_downsample、pass_through_filter|新增确定性体素映射与闭区间索引|common/pointcloud/processing.py → perception 同名技能|
|同文件 remove_outliers、segment_plane|新增有界内存近邻和带种子平面拟合|同模块 → perception 同名技能|
|同文件 estimate_object_pose|原 ID 保持缓存查询，另建可见点云几何估计|common/pointcloud/processing.py → perception.estimate_object_geometry_from_points|

七个 L2 的包装位于 skills/perception/geometry.py。模型导入只开放本地 Python 函数。旧工程的框架、后端与数据结构不迁移。原 skills/README.md 的 40 个 L2 与注册表不符，原因是 generate_task_sequence 实际归 L3。
