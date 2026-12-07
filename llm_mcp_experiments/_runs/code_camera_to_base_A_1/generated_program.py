import json
import math

# 相机坐标系下的点集（齐次坐标补 1）
points_cam = [[1, 0, 0], [0, 1, 0]]

# T_base_camera: 4x4 齐次变换矩阵
T_base_camera = [
    [0, -1, 0, 0.1],
    [1,  0, 0, 0.2],
    [0,  0, 1, 0.3],
    [0,  0, 0, 1.0],
]

def mat_vec_mul(M, v):
    return [sum(M[i][j] * v[j] for j in range(len(v))) for i in range(len(M))]

transformed = []
normalized = []
norms = []

for p in points_cam:
    p_h = [p[0], p[1], p[2], 1.0]
    q_h = mat_vec_mul(T_base_camera, p_h)
    q = q_h[:3]  # 取前三维
    transformed.append(q)

    norm = math.sqrt(sum(x * x for x in q))
    norms.append(norm)
    if norm == 0:
        normalized.append([0.0, 0.0, 0.0])
    else:
        normalized.append([x / norm for x in q])

result = {
    "transformed": transformed,
    "normalized": normalized,
    "norms": norms,
}

print(json.dumps(result))