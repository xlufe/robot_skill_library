#!/usr/bin/env python3
"""exp5_codegen / code_quat_roundtrip

四元数 -> 旋转矩阵 -> 四元数 回环精度验证。
两个几何转换均通过 SkillClient 调用技能库（common.geometry.*），
误差/范数指标为本地计算（技能库未提供该能力）。
"""

import json
import math

from skill_client import SkillClient

QUAT_TO_ROTMAT = "common.geometry.quat_to_rotmat"
ROTMAT_TO_QUAT = "common.geometry.rotmat_to_quat"


def main():
    # 目标四元数 (x, y, z, w) = [0, 0, sin(pi/4), cos(pi/4)]
    q_in = [0.0, 0.0, math.sin(math.pi / 4.0), math.cos(math.pi / 4.0)]

    with SkillClient() as client:
        context_id = client.create_context()["context_id"]
        try:
            # 1) 四元数 -> 旋转矩阵（技能库）
            r1 = client.execute_skill(
                skill_id=QUAT_TO_ROTMAT,
                inputs={"quaternion": q_in},
                context_id=context_id,
            )
            res1 = r1["result"]
            if res1["status"] != "success":
                raise RuntimeError(f"{QUAT_TO_ROTMAT} failed: {res1.get('error')}")
            matrix = res1["outputs"]["matrix"]

            # 2) 旋转矩阵 -> 四元数（技能库，canonical=True 保证 w>=0 的规范符号）
            r2 = client.execute_skill(
                skill_id=ROTMAT_TO_QUAT,
                inputs={"matrix": matrix, "canonical": True},
                context_id=context_id,
            )
            res2 = r2["result"]
            if res2["status"] != "success":
                raise RuntimeError(f"{ROTMAT_TO_QUAT} failed: {res2.get('error')}")
            q_out = res2["outputs"]["quaternion"]
        finally:
            client.close_context(context_id)

    # 3) 精度验证（本地计算）
    # 矩阵误差：把回环四元数再转成矩阵，与第一次得到的矩阵比较。
    # 这里用技能库再做一次转换，避免本地重复实现四元数->矩阵公式。
    with SkillClient() as client:
        context_id = client.create_context()["context_id"]
        try:
            r3 = client.execute_skill(
                skill_id=QUAT_TO_ROTMAT,
                inputs={"quaternion": q_out},
                context_id=context_id,
            )
            res3 = r3["result"]
            if res3["status"] != "success":
                raise RuntimeError(f"{QUAT_TO_ROTMAT} failed: {res3.get('error')}")
            matrix_rt = res3["outputs"]["matrix"]
        finally:
            client.close_context(context_id)

    matrix_max_abs_error = max(
        abs(float(matrix[i][j]) - float(matrix_rt[i][j]))
        for i in range(3)
        for j in range(3)
    )
    quaternion_norm = math.sqrt(sum(float(v) * float(v) for v in q_out))

    output = {
        "matrix": [[float(v) for v in row] for row in matrix],
        "quaternion_roundtrip": [float(v) for v in q_out],
        "matrix_max_abs_error": matrix_max_abs_error,
        "quaternion_norm": quaternion_norm,
    }
    print(json.dumps(output))


if __name__ == "__main__":
    main()