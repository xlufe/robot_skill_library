import json
import math


def quat_to_rotmat(quaternion):
    """
    将四元数 [x, y, z, w] 转换为 3x3 旋转矩阵。
    - 非单位四元数自动归一化
    - 零四元数（范数为 0）视为非法，抛出 ValueError
    返回：3x3 嵌套列表（行优先）
    """
    if not isinstance(quaternion, (list, tuple)) or len(quaternion) != 4:
        raise ValueError("quaternion must be a sequence of 4 numbers")

    x, y, z, w = (float(v) for v in quaternion)

    # 检查数值有效性
    for v in (x, y, z, w):
        if not math.isfinite(v):
            raise ValueError("quaternion contains non-finite values")

    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if norm == 0.0:
        raise ValueError("zero quaternion is invalid: cannot normalize")

    # 自动归一化
    x, y, z, w = x / norm, y / norm, z / norm, w / norm

    # 标准四元数转旋转矩阵公式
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

    # 清理浮点误差（例如 -0.0 或 1.0000000000000002）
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
    """返回 (是否接受, 结果或原因)"""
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
        accepted, value = process(quat)
        if accepted:
            result[name] = value
        else:
            result[name] = {"accepted": False, "reason": value}

    # 输出恰好一个 JSON 对象
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()