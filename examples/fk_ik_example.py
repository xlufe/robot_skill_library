"""示例 3：FK / IK 基础算法。

运行：python3 examples/fk_ik_example.py
"""
import numpy as np

from core import Pose, RobotModel
from common.kinematics import forward_kinematics, inverse_kinematics, compute_jacobian


def main():
    model = RobotModel.create_planar_arm(link_lengths=(0.3, 0.25, 0.15))
    print(f"机器人模型: {model.name}, 自由度={model.dof}, 连杆长度={model.link_lengths}")

    q = np.array([0.2, -0.3, 0.5])
    fk = forward_kinematics(q, model)
    print(f"\nFK: q={q} -> 末端={fk.position.round(4)}")

    target = Pose([0.5, 0.2, 0.0])
    result = inverse_kinematics(target, model)
    print(f"\nIK (position-only): 目标={target.position} -> 状态={result.status}, 误差={result.error_m:.6f}m")
    print(f"   解 q={result.joint_positions.round(4)}")

    fk_check = forward_kinematics(result.joint_positions, model)
    print(f"   FK 回代={fk_check.position.round(4)}, 回代误差={fk_check.distance_to(target):.6f}m")

    J = compute_jacobian(q, model)
    print(f"\nJacobian shape={J.shape}")


if __name__ == "__main__":
    main()
