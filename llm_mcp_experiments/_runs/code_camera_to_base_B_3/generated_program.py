"""把相机系点集变换到机器人基坐标系，并逐向量归一化。

复用技能库：
  - common.math.transform_points   (T_target_source 刚体变换, (N,3) -> (N,3))
  - common.math.normalize_vector   (逐向量归一化, 返回 unit_vector 与 norm)
"""
import json

from skill_client import SkillClient

POINTS_CAM = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]

# T_base_camera: 把 camera 系中的点变换到 base 系（即 T_target_source）
T_BASE_CAMERA = [
    [0.0, -1.0, 0.0, 0.1],
    [1.0, 0.0, 0.0, 0.2],
    [0.0, 0.0, 1.0, 0.3],
    [0.0, 0.0, 0.0, 1.0],
]


def main():
    with SkillClient() as client:
        context_id = client.create_context()["context_id"]
        try:
            # 1) 点集变换：camera -> base
            res = client.execute_skill(
                skill_id="common.math.transform_points",
                inputs={"transform": T_BASE_CAMERA, "points": POINTS_CAM},
                context_id=context_id,
            )
            out = res["result"]
            if out["status"] != "success":
                raise RuntimeError(f"transform_points 失败: {out.get('error')}")
            transformed = out["outputs"]["transformed"]

            # 2) 逐向量归一化（契约要求逐行调用，不支持批量）
            normalized, norms = [], []
            for vec in transformed:
                res_n = client.execute_skill(
                    skill_id="common.math.normalize_vector",
                    inputs={"vector": list(vec)},
                    context_id=context_id,
                )
                out_n = res_n["result"]
                if out_n["status"] != "success":
                    raise RuntimeError(f"normalize_vector 失败: {out_n.get('error')}")
                normalized.append(out_n["outputs"]["unit_vector"])
                norms.append(out_n["outputs"]["norm"])
        finally:
            client.close_context(context_id)

    print(json.dumps({
        "transformed": [[float(x) for x in p] for p in transformed],
        "normalized": [[float(x) for x in v] for v in normalized],
        "norms": [float(n) for n in norms],
    }))


if __name__ == "__main__":
    main()