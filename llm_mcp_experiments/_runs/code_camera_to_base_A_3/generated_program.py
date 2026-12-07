import json
import math

# 相机坐标系下的点集
points_cam = [[1, 0, 0], [0, 1, 0]]

# 齐次变换矩阵 T_base_camera (4x4)
T_base_camera = [
    [0, -1, 0, 0.1],
    [1,  0, 0, 0.2],
    [0,  0, 1, 0.3],
    [0,  0, 0, 1.0],
]

def mat_vec_mul(M, v):
    """4x4 矩阵乘以 4 维列向量"""
    return [sum(M[i][j] * v[j] for j in range(4)) for i in range(4)]

transformed = []
normalized = []
norms = []

for p in points_cam:
    # 转为齐次坐标
    p_h = [p[0], p[1], p[2], 1.0]
    # 变换到基坐标系
    q_h = mat_vec_mul(T_base_camera, p_h)
    # 取前三维
    q = [q_h[0], q_h[1], q_h[2]]
    transformed.append(q)

    # 归一化
    norm = math.sqrt(q[0]**2 + q[1]**2 + q[2]**2)
    norms.append(norm)
    if norm == 0:
        normalized.append([0.0, 0.0, 0.0])
    else:
        normalized.append([q[0] / norm, q[1] / norm, q[2] / norm])

result = {
    "transformed": transformed,
    "normalized": normalized,
    "norms": norms,
}

print(json.dumps(result))