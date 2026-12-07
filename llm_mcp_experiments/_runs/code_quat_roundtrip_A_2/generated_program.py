import json
import math

def quat_to_matrix(q):
    # q = [x, y, z, w]
    x, y, z, w = q
    n = math.sqrt(x*x + y*y + z*z + w*w)
    x, y, z, w = x/n, y/n, z/n, w/n

    xx, yy, zz = x*x, y*y, z*z
    xy, xz, yz = x*y, x*z, y*z
    wx, wy, wz = w*x, w*y, w*z

    return [
        [1 - 2*(yy + zz), 2*(xy - wz),     2*(xz + wy)],
        [2*(xy + wz),     1 - 2*(xx + zz), 2*(yz - wx)],
        [2*(xz - wy),     2*(yz + wx),     1 - 2*(xx + yy)],
    ]

def matrix_to_quat(m):
    # returns [x, y, z, w]
    m00, m01, m02 = m[0]
    m10, m11, m12 = m[1]
    m20, m21, m22 = m[2]
    trace = m00 + m11 + m22

    if trace > 0:
        s = math.sqrt(trace + 1.0) * 2.0  # s = 4w
        w = 0.25 * s
        x = (m21 - m12) / s
        y = (m02 - m20) / s
        z = (m10 - m01) / s
    elif m00 > m11 and m00 > m22:
        s = math.sqrt(1.0 + m00 - m11 - m22) * 2.0  # s = 4x
        w = (m21 - m12) / s
        x = 0.25 * s
        y = (m01 + m10) / s
        z = (m02 + m20) / s
    elif m11 > m22:
        s = math.sqrt(1.0 + m11 - m00 - m22) * 2.0  # s = 4y
        w = (m02 - m20) / s
        x = (m01 + m10) / s
        y = 0.25 * s
        z = (m12 + m21) / s
    else:
        s = math.sqrt(1.0 + m22 - m00 - m11) * 2.0  # s = 4z
        w = (m10 - m01) / s
        x = (m02 + m20) / s
        y = (m12 + m21) / s
        z = 0.25 * s

    # normalize
    n = math.sqrt(x*x + y*y + z*z + w*w)
    return [x/n, y/n, z/n, w/n]

def main():
    s = math.sin(math.pi / 4.0)
    c = math.cos(math.pi / 4.0)
    q = [0.0, 0.0, s, c]

    R = quat_to_matrix(q)
    q2 = matrix_to_quat(R)
    R2 = quat_to_matrix(q2)

    max_err = 0.0
    for i in range(3):
        for j in range(3):
            max_err = max(max_err, abs(R[i][j] - R2[i][j]))

    # canonical sign: make w >= 0 for comparison
    if q2[3] < 0:
        q2 = [-v for v in q2]

    out = {
        "matrix": R,
        "quaternion_roundtrip": q2,
        "matrix_max_abs_error": max_err,
    }
    print(json.dumps(out))

if __name__ == "__main__":
    main()