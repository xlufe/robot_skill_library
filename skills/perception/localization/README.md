# perception/localization — 定位与位姿估计

范围：物体三维定位、6D 位姿估计、物体尺寸及几何属性估计、像素到世界坐标映射。

已实现：
- `perception.estimate_object_pose` — 读取上下文检测快照中的物体位姿
- `perception.estimate_object_dimensions` — 尺寸、最大/最小边长与包围盒体积
- `perception.pixel_to_world_point` — 无畸变针孔模型像素 + 深度反投影

未实现：真实 6D 位姿估计与视觉测量（当前全部基于 Mock 观察）。
