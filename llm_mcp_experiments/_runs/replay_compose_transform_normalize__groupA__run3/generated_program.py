import json
import math

# 齐次变换矩阵 T
T = [
    [0, -1, 0, 1],
    [1,  0, 0, 2],
    [0,  0, 1, 3],
    [0,  0, 0, 1],
]

# 点 p 的齐次坐标
p_h = [1.0, 0.0, 0.0, 1.0]

# 矩阵乘法 T @ p_h
result_h = [sum(T[i][j] * p_h[j] for j in range(4)) for i in range(4)]

# 取前三维作为变换结果向量
v = result_h[:3]

# 归一化
norm = math.sqrt(sum(x * x for x in v))
unit = [x / norm for x in v]

print(json.dumps({"final_unit": unit}))