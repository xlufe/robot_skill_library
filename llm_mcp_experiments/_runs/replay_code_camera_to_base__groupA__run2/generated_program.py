import json
import math

# 相机坐标系下的点集
points_cam = [[1, 0, 0], [0, 1, 0]]

# 从相机坐标系到机器人基坐标系的齐次变换矩阵
T_base_camera = [
    [0, -1, 0, 0.1],
    [1,  0, 0, 0.2],
    [0,  0, 1, 0.3],
    [0,  0, 0, 1.0],
]

def transform_point(T, p):
    """将 3D 点 p 用 4x4 齐次变换矩阵 T 变换。"""
    x, y, z = p
    # 齐次坐标
    ph = [x, y, z, 1.0]
    out = []
    for i in range(3):
        s = sum(T[i][j] * ph[j] for j in range(4))
        out.append(s)
    return out

def normalize(v):
    """返回 (单位向量, 范数)。"""
    n = math.sqrt(sum(c * c for c in v))
    if n == 0:
        return [0.0, 0.0, 0.0], 0.0
    return [c / n for c in v], n

transformed = []
normalized = []
norms = []

for p in points_cam:
    tp = transform_point(T_base_camera, p)
    transformed.append(tp)
    nv, n = normalize(tp)
    normalized.append(nv)
    norms.append(n)

result = {
    "transformed": transformed,
    "normalized": normalized,
    "norms": norms,
}

print(json.dumps(result))