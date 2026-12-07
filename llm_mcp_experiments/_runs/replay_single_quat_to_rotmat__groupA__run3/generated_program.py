import json
import math


def quat_to_rotmat(quaternion):
    """
    将四元数 [w, x, y, z] 转换为 3x3 旋转矩阵。
    非单位四元数会自动归一化；零四元数抛出 ValueError。
    返回嵌套列表形式的 3x3 矩阵。
    """
    if not isinstance(quaternion, (list, tuple)) or len(quaternion) != 4:
        raise ValueError("quaternion must be a sequence of 4 numbers")

    try:
        w, x, y, z = (float(v) for v in quaternion)
    except (TypeError, ValueError):
        raise ValueError("quaternion components must be numeric")

    # 检查有限性
    for v in (w, x, y, z):
        if not math.isfinite(v):
            raise ValueError("quaternion components must be finite")

    norm_sq = w * w + x * x + y * y + z * z
    if norm_sq == 0.0:
        raise ValueError("zero quaternion cannot be normalized")

    # 自动归一化（对单位四元数无影响）
    inv_norm = 1.0 / math.sqrt(norm_sq)
    w *= inv_norm
    x *= inv_norm
    y *= inv_norm
    z *= inv_norm

    # 标准四元数 -> 旋转矩阵公式
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z

    r00 = 1.0 - 2.0 * (yy + zz)
    r01 = 2.0 * (xy - wz)
    r02 = 2.0 * (xz + wy)

    r10 = 2.0 * (xy + wz)
    r11 = 1.0 - 2.0 * (xx + zz)
    r12 = 2.0 * (yz - wx)

    r20 = 2.0 * (xz - wy)
    r21 = 2.0 * (yz + wx)
    r22 = 1.0 - 2.0 * (xx + yy)

    # 清理浮点噪声（如 -0.0 和 1e-17 之类）
    def clean(v):
        if abs(v) < 1e-12:
            return 0.0
        if abs(v - 1.0) < 1e-12:
            return 1.0
        if abs(v + 1.0) < 1e-12:
            return -1.0
        return v

    return [
        [clean(r00), clean(r01), clean(r02)],
        [clean(r10), clean(r11), clean(r12)],
        [clean(r20), clean(r21), clean(r22)],
    ]


def process(quaternion):
    """返回 (是否接受, 矩阵或错误原因)。"""
    try:
        mat = quat_to_rotmat(quaternion)
        return True, mat
    except ValueError as e:
        return False, str(e)


def main():
    cases = {
        "normal": [0, 0, 0, 1],    # 恒等四元数
        "boundary": [0, 0, 0, 2],  # 非单位，应自动归一化
        "invalid": [0, 0, 0, 0],   # 零四元数
    }

    result = {}
    for name, quat in cases.items():
        ok, payload = process(quat)
        if ok:
            result[name] = payload
        else:
            result[name] = {"accepted": False, "reason": payload}

    # 输出恰好一个 JSON 对象
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()