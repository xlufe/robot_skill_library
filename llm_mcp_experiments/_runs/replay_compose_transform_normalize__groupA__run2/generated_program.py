import json
import math

# 齐次变换矩阵 T
T = [
    [0, -1, 0, 1],
    [1,  0, 0, 2],
    [0,  0, 1, 3],
    [0,  0, 0, 1],
]

# 点 p = [1, 0, 0]，齐次坐标
p = [1.0, 0.0, 0.0, 1.0]

# 矩阵乘向量
q = [sum(T[i][j] * p[j] for j in range(4)) for i in range(4)]

# 取前三维
v = q[:3]

# 归一化
norm = math.sqrt(sum(x * x for x in v))
unit = [x / norm for x in v]

# 输出恰好一个 JSON 对象
print(json.dumps({"final_unit": unit}))