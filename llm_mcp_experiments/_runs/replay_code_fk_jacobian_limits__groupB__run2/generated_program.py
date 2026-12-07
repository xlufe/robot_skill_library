import json
from skill_client import SkillClient

Q = [0.1, 0.2, 0.3]

with SkillClient() as client:
    ctx = client.create_context()["context_id"]
    try:
        fk = client.execute_skill(
            skill_id="common.kinematics.forward_kinematics",
            inputs={"joint_positions": Q},
            context_id=ctx,
        )["result"]
        jac = client.execute_skill(
            skill_id="common.kinematics.compute_jacobian",
            inputs={"joint_positions": Q},
            context_id=ctx,
        )["result"]
        lim = client.execute_skill(
            skill_id="common.kinematics.check_joint_limits",
            inputs={"joint_positions": Q},
            context_id=ctx,
        )["result"]

        for name, r in (("fk", fk), ("jacobian", jac), ("limits", lim)):
            if r.get("status") != "success":
                raise RuntimeError(f"{name} failed: {r.get('error')}")

        position = list(fk["outputs"]["end_effector_pose"]["position"])
        jacobian = [list(row) for row in jac["outputs"]["jacobian"]]
        within_limits = bool(lim["outputs"]["within_limits"])
        clipped = [float(v) for v in lim["outputs"]["clipped"]]
    finally:
        client.close_context(ctx)

print(json.dumps({
    "end_effector_position": position,
    "jacobian": jacobian,
    "within_limits": within_limits,
    "clipped": clipped,
}))