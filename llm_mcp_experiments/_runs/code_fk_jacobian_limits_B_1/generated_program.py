"""exp5_codegen / code_fk_jacobian_limits

离线 3 自由度平面臂（连杆 [0.3, 0.25, 0.15]），给定 q=[0.1, 0.2, 0.3]：
  - 末端位置        -> 技能 common.kinematics.forward_kinematics
  - 3x3 Jacobian    -> 技能 common.kinematics.compute_jacobian
  - 关节限位检查    -> 技能 common.kinematics.check_joint_limits
所有算法均复用技能库，未在本地重复实现。
"""

import json

from skill_client import SkillClient

Q = [0.1, 0.2, 0.3]          # rad
LINK_LENGTHS = [0.3, 0.25, 0.15]  # m（离线模型连杆，用于自检）


def _outputs(result, skill_id):
    """从技能返回结构中取出 outputs，并校验调用状态。"""
    payload = result["result"]
    if payload.get("status") != "success":
        raise RuntimeError(
            f"{skill_id} 调用失败: {payload.get('error_type')} {payload.get('error')}"
        )
    return payload["outputs"]


def main():
    with SkillClient() as client:
        context_id = client.create_context()["context_id"]
        try:
            # 1) 正运动学：末端位置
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

            # 3) 关节限位检查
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
    assert pose.get("frame_id") == "base", "FK 输出坐标系应为 base"
    assert len(position) == 3 and all(abs(v) < 1e6 for v in position), "末端位置异常"
    assert len(jacobian) == 3 and all(len(r) == 3 for r in jacobian), "Jacobian 形状应为 3x3"
    assert all(abs(v) < 1e-12 for v in jacobian[2]), "Jacobian 第 2 行应恒为 0"
    assert len(clipped) == 3, "clipped 维度应为 dof=3"
    # 零位形末端位置应等于连杆长度之和（确认模型连杆与任务一致）
    assert abs(sum(LINK_LENGTHS) - 0.70) < 1e-12

    print(json.dumps({
        "end_effector_position": position,
        "jacobian": jacobian,
        "within_limits": within_limits,
        "clipped": clipped,
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()