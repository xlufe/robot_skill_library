import math
import json

# 给定旋转矩阵 R = 绕 z 轴旋转 0.7 rad
theta = 0.7
c, s = math.cos(theta), math.sin(theta)
R = [
    [c, -s, 0.0],
    [s,  c, 0.0],
    [0.0, 0.0, 1.0],
]

# 旋转矩阵 -> 四元数 (w, x, y, z)
def matrix_to_quaternion(m):
    m00, m01, m02 = m[0]
    m10, m11, m12 = m[1]
    m20, m21, m22 = m[2]
    trace = m00 + m11 + m22
    if trace > 0:
        S = math.sqrt(trace + 1.0) * 2.0
        w = 0.25 * S
        x = (m21 - m12) / S
        y = (m02 - m20) / S
        z = (m10 - m01) / S
    elif m00 > m11 and m00 > m22:
        S = math.sqrt(1.0 + m00 - m11 - m22) * 2.0
        w = (m21 - m12) / S
        x = 0.25 * S
        y = (m01 + m10) / S
        z = (m02 + m20) / S
    elif m11 > m22:
        S = math.sqrt(1.0 + m11 - m00 - m22) * 2.0
        w = (m02 - m20) / S
        x = (m01 + m10) / S
        y = 0.25 * S
        z = (m12 + m21) / S
    else:
        S = math.sqrt(1.0 + m22 - m00 - m11) * 2.0
        w = (m10 - m01) / S
        x = (m02 + m20) / S
        y = (m12 + m21) / S
        z = 0.25 * S
    return [w, x, y, z]

# 四元数 -> 旋转矩阵
def quaternion_to_matrix(q):
    w, x, y, z = q
    n = math.sqrt(w*w + x*x + y*y + z*z)
    w, x, y, z = w/n, x/n, y/n, z/n
    return [
        [1 - 2*(y*y + z*z), 2*(x*y - z*w),     2*(x*z + y*w)],
        [2*(x*y + z*w),     1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w),     2*(y*z + x*w),     1 - 2*(x*x + y*y)],
    ]

q = matrix_to_quaternion(R)
R2 = quaternion_to_matrix(q)

max_abs_error = 0.0
for i in range(3):
    for j in range(3):
        max_abs_error = max(max_abs_error, abs(R2[i][j] - R[i][j]))

assert max_abs_error <= 1e-6, max_abs_error

print(json.dumps({"matrix": R2, "max_abs_error": max_abs_error}))