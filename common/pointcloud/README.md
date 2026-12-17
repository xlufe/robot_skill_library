# 点云计算

processing.py 仅处理同一 frame_id 下的有限 N×3 米制坐标。结果索引从 0 开始。调用方负责分割物体、提供标定和采样时间。对外使用 skills/perception/geometry.py 中的 L2 技能。

|函数|计算和边界|
|---|---|
|voxel_downsample|floor(p/s) 对负坐标同样生效。按体素键字典序输出质心、计数、原始点到体素的映射。|
|pass_through_filter|按 x、y 或 z 轴闭区间保留点与原始索引，允许空集。|
|remove_outliers|k 个近邻按索引排除自身，比较平均距离与全局均值加标准差倍数。默认 k=8，倍数 1，要求 1 ≤ k < N。NumPy 分块精确计算，时间 O(N²)，临时空间 O(BN)，块宽 B ≤ 128 且大点云自动缩小。显式 backend="scipy" 可选 scipy.spatial.cKDTree，需另装 SciPy；查询按块限制内存，同样按行索引排除自身，重复点和等距邻居与 NumPy 后端保持同一距离定义。SciPy 缺失时显式 ValidationError，不回退。|
|segment_plane|默认 128 轮、seed=0。允许部分重复点：先建唯一点集，在唯一点集上等权采样、共识评分和 SVD 重拟合，避免重复次数放大共识；最终残差掩码作用于全部原始点并映射回原始内/外索引，保证完整互补。返回单位法向和偏置、原始索引、原始内点 RMS、唯一/重复点数、跳过的退化采样次数与 failure_detail。全部点重合或独立点不足仍返回 failure_reason=duplicate_points（failure_detail 区分），唯一独立点共线返回 collinear_points；不足 3 点返回 insufficient_points。模型没有桌面语义。|
|estimate_object_geometry_from_points|总体协方差的 PCA 轴构成右手矩阵，返回观测质心与可见包围盒中心。保留 rank 数值矩阵秩字段，另输出 numerical_rank（SVD 浮点容差）、effective_rank（受独立点仿射秩上限约束）、independent_point_count、relative_thickness=s3/s1、rms_thickness_m、relative_thickness_floor=sqrt(max(N,3)·eps)、degeneracy_type（none/coincident/collinear/coplanar）、geometry_reliable、thickness_observability 等诊断。只有 effective_rank=3 且厚度高于双精度数值底噪（若提供 measurement_resolution_m 还需高于该分辨率）才 valid=true。未提供测量分辨率时不假设传感器噪声，不使用固定米制阈值；薄板在真实厚度可分辨时保持有效。相邻特征值相对差不超过 ambiguity_ratio 时提示连续歧义；即使满秩仍有主轴正负不确定性，不能据此生成真实 6D 位姿。|

几何结果不补全遮挡表面，也不提供真实中心、物体身份或唯一抓取方向。
