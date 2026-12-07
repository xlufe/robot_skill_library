#!/usr/bin/env python3
"""exp5_codegen / code_quat_roundtrip

四元数 -> 旋转矩阵 -> 四元数 往返精度验证。
两个几何算法均复用技能库（common.geometry.quat_to_rotmat / common.geometry.rotmat_to_quat），
误差与范数统计为本地计算。
"""
import json
import math

from skill_client import SkillClient

QUAT_TO_ROTMAT = "common.geometry.quat_to_rotmat"
ROTMAT_TO_QUAT = "common.geometry.rotmat_to_quat"


def _outputs(result, skill_id):
    """从技能返回结构中取出 outputs，并校验调用状态。"""
    if result.get("error"):
        raise RuntimeError(f"{skill_id} transport error: {result['error']}")
    inner = result["result"]
    if inner.get("status") != "success":
        raise RuntimeError(
            f"{skill_id} failed: status={inner.get('status')} "
            f"error={inner.get('error')} type={inner.get('error_type')}"
        )
    return inner["outputs"]


def main():
    # 目标四元数 (x, y, z, w)，绕 z 轴旋转 pi/2
    q_in = [0.0, 0.0, math.sin(math.pi / 4.0), math.cos(math.pi / 4.0)]

    with SkillClient() as client:
        context_id = client.create_context()["context_id"]
        try:
            # 1) 四元数 -> 旋转矩阵（技能库）
            out1 = _outputs(
                client.execute_skill(
                    skill_id=QUAT_TO_ROTMAT,
                    inputs={"quaternion": q_in},
                    context_id=context_id,
                ),
                QUAT_TO_ROTMAT,
            )
            matrix = [[float(v) for v in row] for row in out1["matrix"]]

            # 2) 旋转矩阵 -> 四元数（技能库，canonical=True 保证 w>=0 便于比对）
            out2 = _outputs(
                client.execute_skill(
                    skill_id=ROTMAT_TO_QUAT,
                    inputs={"matrix": matrix, "canonical": True},
                    context_id=context_id,
                ),
                ROTMAT_TO_QUAT,
            )
            q_rt = [float(v) for v in out2["quaternion"]]
        finally:
            client.close_context(context_id)

    # 3) 精度验证（本地计算）
    # 3a) 矩阵误差：把回转四元数再转成矩阵，与第一次得到的矩阵比较
    #     这里用解析式重建，仅用于误差度量，不替代技能调用
    x, y, z, w = q_rt
    n = math.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / n, y / n, z / n, w / n
    r_rebuilt = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]
    matrix_max_abs_error = max(
        abs(r_rebuilt[i][j] - matrix[i][j]) for i in range(3) for j in range(3)
    )

    # 3b) 四元数范数
    quaternion_norm = math.sqrt(sum(v * v for v in q_rt))

    # 3c) 符号一致性检查（q 与 -q 等价），仅用于诊断输出
    sign_flip = sum(a * b for a, b in zip(q_in, q_rt)) < 0

    print(
        json.dumps(
            {
                "matrix": matrix,
                "quaternion_roundtrip": q_rt,
                "matrix_max_abs_error": matrix_max_abs_error,
                "quaternion_norm": quaternion_norm,
                "quaternion_sign_flipped": sign_flip,
            }
        )
    )


if __name__ == "__main__":
    main()