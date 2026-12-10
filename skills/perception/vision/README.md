# perception/vision — 视觉感知

范围：目标检测与识别、语义分割与实例分割、深度估计、点云生成与处理。

已实现：
- `perception.detect_object` — Mock 场景物体检测（输出 ObjectState 快照，source=mock）
- `perception.depth_to_point_cloud` — 针孔模型深度图转点云，支持像素步长、相机位姿变换、无效深度剔除
- `perception.segment_object` — 对调用方提供的 (N,3) 点云做欧氏聚类，输出簇、标签与噪声点

未实现：真实 RGB/深度相机采集（需外部视觉后端）。
