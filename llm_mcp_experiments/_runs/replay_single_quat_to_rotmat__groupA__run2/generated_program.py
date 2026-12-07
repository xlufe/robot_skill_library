import json
import math


def quat_to_rotmat(quaternion):
    """
    四元数 [x, y, z, w] 转 3x3 旋转矩阵。
    - 非单位四元数自动归一化
    - 零四元数视为非法输入
    返回 (accepted: bool, result: list 或 reason: str)
    """
    if not isinstance(quaternion, (list, tuple)) or len(quaternion) != 4:
        return False, "quaternion must be a list/tuple of 4 numbers"

    try:
        x, y, z, w = [float(v) for v in quaternion]
    except (TypeError, ValueError):
        return False, "quaternion contains non-numeric values"

    if not all(math.isfinite(v) for v in (x, y, z, w)):
        return False, "quaternion contains non-finite values"

    norm_sq = x * x + y * y + z * z + w * w
    if norm_sq == 0.0:
        return False, "zero quaternion cannot be normalized"

    # 自动归一化（对单位四元数无影响）
    inv_norm = 1.0 / math.sqrt(norm_sq)
    x *= inv_norm
    y *= inv_norm
    z *= inv_norm
    w *= inv_norm

    # 标准四元数转旋转矩阵公式
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z

    rotmat = [
        [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz),       2.0 * (xz + wy)],
        [2.0 * (xy + wz),       1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
        [2.0 * (xz - wy),       2.0 * (yz + wx),       1.0 - 2.0 * (xx + yy)],
    ]

    # 清理浮点噪声，保证恒等情形精确输出整数形式
    cleaned = []
    for row in rotmat:
        cleaned_row = []
        for v in row:
            if abs(v) < 1e-12:
                v = 0.0
            elif abs(v - 1.0) < 1e-12:
                v = 1.0
            elif abs(v + 1.0) < 1e-12:
                v = -1.0
            cleaned_row.append(v)
        cleaned.append(cleaned_row)

    return True, cleaned


def process(quaternion):
    accepted, result = quat_to_rotmat(quaternion)
    if accepted:
        return result
    return {"accepted": False, "reason": result}


def main():
    normal_q = [0, 0, 0, 1]      # 恒等四元数
    boundary_q = [0, 0, 0, 2]    # 非单位，应自动归一化
    invalid_q = [0, 0, 0, 0]     # 零四元数

    output = {
        "normal": process(normal_q),
        "boundary": process(boundary_q),
        "invalid": process(invalid_q),
    }

    print(json.dumps(output, ensure_ascii=False))


if __name__ == "__main__":
    main()