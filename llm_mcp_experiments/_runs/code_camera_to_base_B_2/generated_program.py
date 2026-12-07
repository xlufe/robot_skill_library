import json
from skill_client import SkillClient

T_BASE_CAMERA = [
    [0.0, -1.0, 0.0, 0.1],
    [1.0, 0.0, 0.0, 0.2],
    [0.0, 0.0, 1.0, 0.3],
    [0.0, 0.0, 0.0, 1.0],
]
POINTS_CAM = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]


def main():
    with SkillClient() as client:
        context_id = client.create_context()["context_id"]
        try:
            # 1) 点集从 camera 系变换到 base 系（技能库提供，不重复实现）
            res = client.execute_skill(
                skill_id="common.math.transform_points",
                inputs={"transform": T_BASE_CAMERA, "points": POINTS_CAM},
                context_id=context_id,
            )
            if res["result"]["status"] != "success":
                raise RuntimeError(f"transform_points failed: {res['result']['error']}")
            transformed = res["result"]["outputs"]["transformed"]

            # 2) 逐向量归一化（技能契约：不做批量归一化，逐行调用）
            normalized, norms = [], []
            for vec in transformed:
                r = client.execute_skill(
                    skill_id="common.math.normalize_vector",
                    inputs={"vector": [float(c) for c in vec]},
                    context_id=context_id,
                )
                if r["result"]["status"] != "success":
                    raise RuntimeError(f"normalize_vector failed: {r['result']['error']}")
                out = r["result"]["outputs"]
                normalized.append([float(c) for c in out["unit_vector"]])
                norms.append(float(out["norm"]))
        finally:
            client.close_context(context_id)

    print(json.dumps({
        "transformed": [[float(c) for c in p] for p in transformed],
        "normalized": normalized,
        "norms": norms,
    }))


if __name__ == "__main__":
    main()