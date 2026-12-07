#!/usr/bin/env python3
"""exp5_codegen / code_camera_to_base

把相机坐标系下的点集变换到机器人基坐标系，并对每个变换后的三维向量归一化。
变换与归一化均复用技能库：
  - common.math.transform_points  (T_base_camera, (N,3) 点集)
  - common.math.normalize_vector  (逐向量归一化，技能不支持批量)
"""

import json

from skill_client import SkillClient

# 相机系下的点集 (N,3)，单位 m
POINTS_CAM = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]

# T_base_camera：source=camera, target=base（4x4 齐次，SE(3)）
T_BASE_CAMERA = [
    [0.0, -1.0, 0.0, 0.1],
    [1.0, 0.0, 0.0, 0.2],
    [0.0, 0.0, 1.0, 0.3],
    [0.0, 0.0, 0.0, 1.0],
]


def _outputs(result, skill_id):
    """从技能返回结构中取出 outputs，失败则抛错（不静默兜底）。"""
    payload = result["result"]
    if payload.get("status") != "success":
        raise RuntimeError(
            f"{skill_id} failed: status={payload.get('status')} "
            f"error={payload.get('error')} ({payload.get('error_type')})"
        )
    return payload["outputs"]


def main():
    with SkillClient() as client:
        context_id = client.create_context()["context_id"]
        try:
            # 1) 点集从 camera 系变换到 base 系
            transform_out = _outputs(
                client.execute_skill(
                    skill_id="common.math.transform_points",
                    inputs={"transform": T_BASE_CAMERA, "points": POINTS_CAM},
                    context_id=context_id,
                ),
                "common.math.transform_points",
            )
            transformed = [[float(c) for c in row] for row in transform_out["transformed"]]

            # 2) 逐向量归一化（技能契约：不做批量，点集须逐行调用）
            normalized, norms = [], []
            for vec in transformed:
                norm_out = _outputs(
                    client.execute_skill(
                        skill_id="common.math.normalize_vector",
                        inputs={"vector": vec},
                        context_id=context_id,
                    ),
                    "common.math.normalize_vector",
                )
                normalized.append([float(c) for c in norm_out["unit_vector"]])
                norms.append(float(norm_out["norm"]))
        finally:
            client.close_context(context_id)

    print(json.dumps(
        {"transformed": transformed, "normalized": normalized, "norms": norms}
    ))


if __name__ == "__main__":
    main()