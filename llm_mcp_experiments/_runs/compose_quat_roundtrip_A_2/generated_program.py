import math
import json

# 给定旋转矩阵 R = [[cos0.7, -sin0.7, 0],
#                    [sin0.7,  cos0.7, 0],
#                    [0,       0,      1]]
theta = 0.7
c = math.cos(theta)
s = math.sin(theta)

R = [
    [c, -s, 0.0],
    [s,  c, 0.0],
    [0.0, 0.0, 1.0],
]

# ---------- 旋转矩阵 -> 四元数 (w, x, y, z) ----------
def matrix_to_quaternion(R):
    m00, m01, m02 = R[0]
    m10, m11, m12 = R[1]
    m20, m21, m22 = R[2]

    trace = m00 + m11 + m22

    if trace > 0.0:
        S = math.sqrt(trace + 1.0) * 2.0  # S = 4w
        w = 0.25 * S
        x = (m21 - m12) / S
        y = (m02 - m20) / S
        z = (m10 - m01) / S
    elif m00 > m11 and m00 > m22:
        S = math.sqrt(1.0 + m00 - m11 - m22) * 2.0  # S = 4x
        w = (m21 - m12) / S
        x = 0.25 * S
        y = (m01 + m10) / S
        z = (m02 + m20) / S
    elif m11 > m22:
        S = math.sqrt(1.0 + m11 - m00 - m22) * 2.0  # S = 4y
        w = (m02 - m20) / S
        x = (m01 + m10) / S
        y = 0.25 * S
        z = (m12 + m21) / S
    else:
        S = math.sqrt(1.0 + m22 - m00 - m11) * 2.0  # S = 4z
        w = (m10 - m01) / S
        x = (m02 + m20) / S
        y = (m12 + m21) / S
        z = 0.25 * S

    # 归一化，避免数值误差
    norm = math.sqrt(w*w + x*x + y*y + z*z)
    return (w / norm, x / norm, y / norm, z / norm)


# ---------- 四元数 (w, x, y, z) -> 旋转矩阵 ----------
def quaternion_to_matrix(q):
    w, x, y, z = q
    # 先归一化
    norm = math.sqrt(w*w + x*x + y*y + z*z)
    w, x, y, z = w / norm, x / norm, y / norm, z / norm

    xx = x * x
    yy = y * y
    zz = z * z
    xy = x * y
    xz = x * z
    yz = y * z
    wx = w * x
    wy = w * y
    wz = w * z

    return [
        [1.0 - 2.0*(yy + zz), 2.0*(xy - wz),       2.0*(xz + wy)],
        [2.0*(xy + wz),       1.0 - 2.0*(xx + zz), 2.0*(yz - wx)],
        [2.0*(xz - wy),       2.0*(yz + wx),       1.0 - 2.0*(xx + yy)],
    ]


# ---------- 执行往返转换 ----------
q = matrix_to_quaternion(R)
R_roundtrip = quaternion_to_matrix(q)

# ---------- 计算最大绝对误差 ----------
max_abs_error = 0.0
for i in range(3):
    for j in range(3):
        err = abs(R_roundtrip[i][j] - R[i][j])
        if err > max_abs_error:
            max_abs_error = err

# 验证误差 <= 1e-6
assert max_abs_error <= 1e-6, f"误差过大: {max_abs_error}"

# ---------- 输出恰好一个 JSON 对象 ----------
result = {
    "matrix": R_roundtrip,
    "max_abs_error": max_abs_error,
}
print(json.dumps(result))