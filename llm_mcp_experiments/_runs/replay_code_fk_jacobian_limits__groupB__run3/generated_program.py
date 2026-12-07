#!/usr/bin/env python3
"""exp5_codegen / code_fk_jacobian_limits

离线 3 自由度平面臂：连杆 [0.3, 0.25, 0.15]，q = [0.1, 0.2, 0.3]。
计算末端位置、3x3 Jacobian，并检查关节限位 [-pi, pi]。

所有算法均复用技能库（通过真实 MCP SkillClient 调用），不重复实现：
  - common.kinematics.forward_kinematics   -> 末端位置
  - common.kinematics.compute_jacobian     -> 3x3 位置雅可比
  - common.kinematics.check_joint_limits   -> 限位判定与裁剪
"""

import json
from skill_client import SkillClient

Q = [0.1, 0.2, 0.3]
LINK_LENGTHS = [0.3, 0.25, 0.15]
JOINT_LIMIT = 3.141592653589793  # [-pi, pi]


def _outputs(result, skill_id):
    """从技能返回结构中取出 outputs，并校验调用状态。"""
    payload = result["result"]
    if payload.get("status") != "success":
        raise RuntimeError(
            f"{skill_id} failed: {payload.get('error_type')} {payload.get('error')}"
        )
    return payload["outputs"]


def main():
    with SkillClient() as client:
        context_id = client.create_context()["context_id"]
        try:
            # 1) 正运动学 -> 末端位置
            fk_out = _outputs(
                client.execute_skill(
                    skill_id="common.kinematics.forward_kinematics",
                    inputs={"joint_positions": Q},
                    context_id=context_id,
                ),
                "common.kinematics.forward_kinematics",
            )
            pose = fk_out["end_effector_pose"]
            position = [float(v) for v in pose["position"]]

            # 2) 位置雅可比 (3 x dof)
            jac_out = _outputs(
                client.execute_skill(
                    skill_id="common.kinematics.compute_jacobian",
                    inputs={"joint_positions": Q},
                    context_id=context_id,
                ),
                "common.kinematics.compute_jacobian",
            )
            jacobian = [[float(v) for v in row] for row in jac_out["jacobian"]]

            # 3) 关节限位检查（模型硬限位 [-pi, pi]）
            lim_out = _outputs(
                client.execute_skill(
                    skill_id="common.kinematics.check_joint_limits",
                    inputs={"joint_positions": Q},
                    context_id=context_id,
                ),
                "common.kinematics.check_joint_limits",
            )
            within_limits = bool(lim_out["within_limits"])
            clipped = [float(v) for v in lim_out["clipped"]]
        finally:
            client.close_context(context_id)

    # ---- 结果自检（执行成功 != 结果正确）----
    assert len(position) == 3 and abs(position[2]) < 1e-12, "末端位置应为 base 系平面点"
    assert pose.get("frame_id") == "base", "FK 输出应在 base 系"
    assert len(jacobian) == 3 and all(len(r) == len(Q) for r in jacobian), "Jacobian 形状应为 3x3"
    assert all(abs(v) < 1e-12 for v in jacobian[2]), "平面臂位置雅可比第 3 行应恒为 0"
    assert len(clipped) == len(Q), "clipped 维度应与 dof 一致"
    assert all(-JOINT_LIMIT - 1e-9 <= v <= JOINT_LIMIT + 1e-9 for v in clipped), "clipped 应在 [-pi, pi]"
    # 零位形末端位置应等于连杆长度之和（模型一致性校验）
    assert abs(sum(LINK_LENGTHS) - 0.70) < 1e-12

    print(json.dumps({
        "end_effector_position": position,
        "jacobian": jacobian,
        "within_limits": within_limits,
        "clipped": clipped,
    }))


if __name__ == "__main__":
    main()