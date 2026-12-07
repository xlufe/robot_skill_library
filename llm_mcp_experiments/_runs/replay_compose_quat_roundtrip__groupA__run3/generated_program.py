import math
import json

def mat_to_quat(R):
    # R is 3x3 row-major list of lists
    m00, m01, m02 = R[0]
    m10, m11, m12 = R[1]
    m20, m21, m22 = R[2]
    trace = m00 + m11 + m22
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0  # s = 4*w
        w = 0.25 * s
        x = (m21 - m12) / s
        y = (m02 - m20) / s
        z = (m10 - m01) / s
    elif m00 > m11 and m00 > m22:
        s = math.sqrt(1.0 + m00 - m11 - m22) * 2.0  # s = 4*x
        w = (m21 - m12) / s
        x = 0.25 * s
        y = (m01 + m10) / s
        z = (m02 + m20) / s
    elif m11 > m22:
        s = math.sqrt(1.0 + m11 - m00 - m22) * 2.0  # s = 4*y
        w = (m02 - m20) / s
        x = (m01 + m10) / s
        y = 0.25 * s
        z = (m12 + m21) / s
    else:
        s = math.sqrt(1.0 + m22 - m00 - m11) * 2.0  # s = 4*z
        w = (m10 - m01) / s
        x = (m02 + m20) / s
        y = (m12 + m21) / s
        z = 0.25 * s
    # normalize
    n = math.sqrt(w*w + x*x + y*y + z*z)
    return [w/n, x/n, y/n, z/n]

def quat_to_mat(q):
    w, x, y, z = q
    # normalize just in case
    n = math.sqrt(w*w + x*x + y*y + z*z)
    w, x, y, z = w/n, x/n, y/n, z/n
    xx, yy, zz = x*x, y*y, z*z
    xy, xz, yz = x*y, x*z, y*z
    wx, wy, wz = w*x, w*y, w*z
    return [
        [1 - 2*(yy + zz), 2*(xy - wz),     2*(xz + wy)],
        [2*(xy + wz),     1 - 2*(xx + zz), 2*(yz - wx)],
        [2*(xz - wy),     2*(yz + wx),     1 - 2*(xx + yy)],
    ]

c = math.cos(0.7)
s = math.sin(0.7)
R = [
    [c, -s, 0.0],
    [s,  c, 0.0],
    [0.0, 0.0, 1.0],
]

q = mat_to_quat(R)
R2 = quat_to_mat(q)

max_abs_error = 0.0
for i in range(3):
    for j in range(3):
        max_abs_error = max(max_abs_error, abs(R2[i][j] - R[i][j]))

assert max_abs_error <= 1e-6, max_abs_error

print(json.dumps({"matrix": R2, "max_abs_error": max_abs_error}))