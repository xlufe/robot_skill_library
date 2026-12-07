import json
import math
import numpy as np

from skill_client import SkillClient

QUAT_TO_ROTMAT = "common.geometry.quat_to_rotmat"
ROTMAT_TO_QUAT = "common.geometry.rotmat_to_quat"


def main():
    # 目标四元数 (x, y, z, w)：绕 z 轴旋转 pi/2
    q_in = [0.0, 0.0, math.sin(math.pi / 4), math.cos(math.pi / 4)]

    with SkillClient() as client:
        context_id = client.create_context()["context_id"]
        try:
            # 1) 四元数 -> 旋转矩阵（复用技能库）
            r1 = client.execute_skill(
                skill_id=QUAT_TO_ROTMAT,
                inputs={"quaternion": q_in},
                context_id=context_id,
            )
            if r1["result"]["status"] != "success":
                raise RuntimeError(f"quat_to_rotmat failed: {r1['result'].get('error')}")
            matrix = np.asarray(r1["result"]["outputs"]["matrix"], dtype=float)

            # 2) 旋转矩阵 -> 四元数（复用技能库，canonical 保证 w>=0 便于比较）
            r2 = client.execute_skill(
                skill_id=ROTMAT_TO_QUAT,
                inputs={"matrix": matrix.tolist(), "canonical": True},
                context_id=context_id,
            )
            if r2["result"]["status"] != "success":
                raise RuntimeError(f"rotmat_to_quat failed: {r2['result'].get('error')}")
            q_rt = np.asarray(r2["result"]["outputs"]["quaternion"], dtype=float)
        finally:
            client.close_context(context_id)

    # 3) 精度验证（自行编写的后处理）
    # 矩阵误差：把回环四元数再转成矩阵，与第一次得到的矩阵逐元素比较
    # 用技能库再转一次，避免本地重复实现算法
    with SkillClient() as client:
        context_id = client.create_context()["context_id"]
        try:
            r3 = client.execute_skill(
                skill_id=QUAT_TO_ROTMAT,
                inputs={"quaternion": q_rt.tolist()},
                context_id=context_id,
            )
            if r3["result"]["status"] != "success":
                raise RuntimeError(f"quat_to_rotmat(roundtrip) failed: {r3['result'].get('error')}")
            matrix_rt = np.asarray(r3["result"]["outputs"]["matrix"], dtype=float)
        finally:
            client.close_context(context_id)

    matrix_max_abs_error = float(np.max(np.abs(matrix_rt - matrix)))
    quat_norm = float(np.linalg.norm(q_rt))

    # 四元数符号等价性说明：q 与 -q 表示同一旋转
    q_in_arr = np.asarray(q_in, dtype=float)
    q_in_arr = q_in_arr / np.linalg.norm(q_in_arr)
    sign_flip = float(min(np.max(np.abs(q_rt - q_in_arr)),
                         np.max(np.abs(q_rt + q_in_arr))))

    out = {
        "matrix": [[float(v) for v in row] for row in matrix],
        "quaternion_roundtrip": [float(v) for v in q_rt],
        "matrix_max_abs_error": matrix_max_abs_error,
        # 附加诊断信息
        "quaternion_norm": quat_norm,
        "quaternion_max_abs_error": sign_flip,
        "matrix_orthogonality_error": float(np.max(np.abs(matrix.T @ matrix - np.eye(3)))),
        "matrix_det": float(np.linalg.det(matrix)),
    }
    print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()