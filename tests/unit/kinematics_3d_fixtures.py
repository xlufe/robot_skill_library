"""V9.2 三维运动学测试夹具与独立数值 oracle。

机器人参数只允许出现在本文件与测试文件中，不进入通用算法。
"""
from __future__ import annotations

import math

import numpy as np

from core import JointModel, JointType, Pose, RobotModel, quat_to_rotmat


def joint(name, axis, origin, *, kind="revolute", lower=-math.pi, upper=math.pi,
          home=0.0, quat=(0, 0, 0, 1), max_velocity=1.0):
    return JointModel(name, kind, axis, origin, quat, lower, upper, home, max_velocity)


def spatial_3dof() -> RobotModel:
    """三自由度空间链：z/y/x 三个不平行轴。"""
    joints = [
        joint("j1", [0, 0, 1], [0, 0, 0]),
        joint("j2", [0, 1, 0], [0.15, 0, 0.20]),
        joint("j3", [1, 0, 0], [0.20, 0.05, 0.10]),
    ]
    return RobotModel.create_serial_chain("spatial_3dof", joints)


def spatial_6dof() -> RobotModel:
    """完整六维位姿链。"""
    axes = [[0, 0, 1], [0, 1, 0], [1, 0, 0], [0, 0, 1], [0, 1, 0], [1, 0, 0]]
    origins = [
        [0, 0, 0.14], [0.12, 0, 0.10], [0.10, 0.04, 0.08],
        [0.08, 0.02, 0.06], [0.06, 0.01, 0.05], [0.05, 0.01, 0.04],
    ]
    joints = [joint(f"j{i+1}", axes[i], origins[i]) for i in range(6)]
    return RobotModel.create_serial_chain("spatial_6dof", joints)


def redundant_7dof() -> RobotModel:
    """7 自由度冗余链（全部绕 base z 轴，便于多解）。"""
    origins = [[0, 0, 0]] + [[0.15, 0, 0] for _ in range(6)]
    joints = [joint(f"j{i+1}", [0, 0, 1], origins[i]) for i in range(7)]
    return RobotModel.create_serial_chain("redundant_7dof", joints)


def mixed_rp() -> RobotModel:
    """R-P-R-P-R-P 混合关节链。"""
    joints = [
        joint("j1", [0, 0, 1], [0, 0, 0]),
        joint("j2", [0, 0, 1], [0.15, 0, 0], kind="prismatic", lower=0.0, upper=0.25, home=0.10),
        joint("j3", [0, 1, 0], [0, 0, 0.10]),
        joint("j4", [1, 0, 0], [0.10, 0, 0], kind="prismatic", lower=0.0, upper=0.20, home=0.05),
        joint("j5", [0, 1, 0], [0.08, 0.02, 0]),
        joint("j6", [0, 0, 1], [0.06, 0.01, 0], kind="prismatic", lower=0.0, upper=0.15, home=0.02),
    ]
    return RobotModel.create_serial_chain("mixed_rp", joints)


def m3() -> RobotModel:
    """V9.2 §13 的共同 M3 模型（B=1 m）。"""
    joints = [
        joint("j1", [0, 0, 1], [0, 0, 0]),
        joint("j2", [0, 0, 1], [0.5, 0, 0]),
        joint("j3", [0, 0, 1], [0.5, 0, 0]),
    ]
    return RobotModel.create_serial_chain("M3", joints)


def fk_oracle(q, model: RobotModel):
    """独立实现的 FK oracle（不调用 core_3d）。"""
    F = np.eye(4)
    origins = []
    axes = []
    for joint_model, value in zip(model.joints, np.asarray(q, dtype=float)):
        T_origin = np.eye(4)
        T_origin[:3, :3] = quat_to_rotmat(joint_model.origin_quaternion)
        T_origin[:3, 3] = joint_model.origin_position
        A = F @ T_origin
        origins.append(A[:3, 3].copy())
        axis = A[:3, :3] @ joint_model.axis
        axes.append(axis / np.linalg.norm(axis))
        M = np.eye(4)
        if joint_model.joint_type == JointType.REVOLUTE:
            K = np.array([[0, -axis[2], axis[1]],
                          [axis[2], 0, -axis[0]],
                          [-axis[1], axis[0], 0]])  # axis placeholder, replaced below
            a = joint_model.axis
            K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
            M[:3, :3] = np.eye(3) + np.sin(value) * K + (1 - np.cos(value)) * (K @ K)
        else:
            M[:3, 3] = joint_model.axis * value
        F = A @ M
    T_ee = F @ model.end_effector_offset
    pose = Pose(T_ee[:3, 3], _matrix_to_quat(T_ee[:3, :3]), model.base_frame)
    return pose, np.asarray(origins), np.asarray(axes)


def _matrix_to_quat(R):
    """独立实现的旋转矩阵→四元数（trace 分支）。"""
    tr = np.trace(R)
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([x, y, z, w], dtype=float)
    return q / np.linalg.norm(q)


def numeric_jacobian(q, model, eps=1e-6):
    """独立中心差分 Jacobian（6×N）。"""
    q = np.asarray(q, dtype=float)
    J = np.zeros((6, model.dof))
    p0, _, _ = fk_oracle(q, model)
    R0 = quat_to_rotmat(p0.orientation)
    for i in range(model.dof):
        dq = np.zeros(model.dof)
        dq[i] = eps
        p_plus, _, _ = fk_oracle(q + dq, model)
        p_minus, _, _ = fk_oracle(q - dq, model)
        J[:3, i] = (p_plus.position - p_minus.position) / (2 * eps)
        dR = (quat_to_rotmat(p_plus.orientation) - quat_to_rotmat(p_minus.orientation)) / (2 * eps)
        W = dR @ R0.T
        J[3:, i] = [W[2, 1], W[0, 2], W[1, 0]]
    return J


class FakeClock:
    def __init__(self, value=0.0):
        self.value = float(value)

    def __call__(self):
        return self.value

    def advance(self, seconds):
        self.value += float(seconds)
