"""Batch 1.1 MJCF 解析与 MuJoCo 引擎独立对照。

该测试仅在隔离环境安装可选 MuJoCo 时执行；Library 本身不依赖 MuJoCo。
对照双方使用同一 MJCF 文件、同一关节配置（按关节名映射 qpos）以及同一末端
body 参考点（body 坐标系原点与旋转矩阵）；基座相对位姿由 MuJoCo 世界位姿
T_world_base^-1 @ T_world_ee 得到，与 Library FK(base -> ee) 在同一坐标系比较。
"""
import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np

from common.kinematics.core_3d import compute_jacobian_6d, forward_kinematics_3d
from runtime.robot_models import load_mjcf

try:
    if importlib.util.find_spec("mujoco") is None:
        raise ImportError
    import mujoco
    HAS_MUJOCO = True
except Exception:  # pragma: no cover - optional dependency path
    mujoco = None
    HAS_MUJOCO = False

INERTIAL = '<inertial pos="0 0 0" mass="1" diaginertia="0.02 0.02 0.02"/>'

DEGREE_MODEL = f"""<mujoco model="degree_mjcf">
<worldbody>
 <body name="base" pos="0.3 -0.2 0.5" quat="0.9 0.1 -0.2 0.3">{INERTIAL}
  <body name="arm" pos="0.2 0.15 -0.1" euler="20 30 40">{INERTIAL}
   <joint name="hinge" type="hinge" pos="0.03 -0.04 0.05" axis="1 2 2" range="-95 110"/>
   <body name="slider" pos="0.25 -0.1 0.18" quat="0.8 0.2 0.3 0.1">{INERTIAL}
    <joint name="slide" type="slide" pos="-0.02 0.03 0.04" axis="0 -1 1" range="-0.2 0.3"/>
    <body name="wrist" pos="-0.05 0.12 0.09" euler="10 -15 25">{INERTIAL}
     <body name="tool" pos="0.06 0.02 -0.04" quat="0.7 0.2 -0.3 0.4">{INERTIAL}</body>
    </body>
   </body>
  </body>
 </body>
</worldbody>
</mujoco>"""

RADIAN_MODEL = f"""<mujoco model="radian_mjcf">
<compiler angle="radian" eulerseq="xyz"/>
<worldbody>
 <body name="base" pos="0.1 0.2 -0.3" axisangle="0.2 0.4 0.8 0.7">{INERTIAL}
  <body name="arm" pos="0.3 -0.1 0.15" euler="0.35 -0.5 0.25">{INERTIAL}
   <joint name="hinge" type="hinge" pos="0.04 -0.03 0.02" axis="1 2 2" range="-1.6 1.9"/>
   <body name="slider" pos="0.22 -0.12 0.16" quat="0.8 0.2 0.3 0.1">{INERTIAL}
    <joint name="slide" type="slide" pos="-0.02 0.03 0.04" axis="0 -1 1" range="-0.2 0.3"/>
    <body name="tool" pos="0.08 0.11 -0.05" axisangle="1 2 3 0.6">{INERTIAL}</body>
   </body>
  </body>
 </body>
</worldbody>
</mujoco>"""

EXPLICIT_DEGREE_MODEL = f"""<mujoco model="explicit_degree_mjcf">
<compiler angle="degree" eulerseq="zyx"/>
<worldbody>
 <body name="base" pos="-0.2 0.4 0.1" euler="15 -25 35">{INERTIAL}
  <body name="arm" pos="0.1 0.2 0.3" euler="25 40 -15">{INERTIAL}
   <joint name="hinge" type="hinge" pos="0.02 -0.05 0.03" axis="2 -1 2" range="-100 80"/>
   <body name="slider" pos="0.3 -0.2 0.1" quat="0.85 0.1 0.25 -0.2">{INERTIAL}
    <joint name="slide" type="slide" pos="-0.03 0.04 0.02" axis="1 -1 2" range="-0.15 0.25"/>
    <body name="tool" pos="0.05 0.08 0.12" quat="0.75 -0.2 0.1 0.4">{INERTIAL}</body>
   </body>
  </body>
 </body>
</worldbody>
</mujoco>"""

CONFIGS = [[0., 0.], [0.5, 0.1], [-1.1, -0.08], [1.2, 0.22], [-0.7, 0.15]]


def mat_to_quat_xyzw(R):
    """独立矩阵→xyzw 四元数（Shepperd 分支），用于 q/-q 不敏感的旋转误差。"""
    m = np.asarray(R, dtype=float)
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0:
        s = np.sqrt(tr + 1.) * 2
        w = .25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1. + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        w = (m[2, 1] - m[1, 2]) / s
        x = .25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1. + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = .25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = np.sqrt(1. + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = .25 * s
    q = np.array([x, y, z, w])
    return q / np.linalg.norm(q)


def quat_error(q_a, q_b):
    a = np.asarray(q_a, dtype=float)
    b = np.asarray(q_b, dtype=float)
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    return float(2. * np.arccos(np.clip(abs(float(a @ b)), -1., 1.)))


def matrix_angle(Ra, Rb):
    D = Ra.T @ Rb
    cos_theta = np.clip((np.trace(D) - 1.) / 2., -1., 1.)
    vee = np.array([D[2, 1] - D[1, 2], D[0, 2] - D[2, 0], D[1, 0] - D[0, 1]]) / 2.
    return float(np.arctan2(np.linalg.norm(vee), cos_theta))


def mu_pose(data, body_id):
    T = np.eye(4)
    T[:3, :3] = data.xmat[body_id].reshape(3, 3)
    T[:3, 3] = data.xpos[body_id]
    return T


def library_central_difference(q, model, step=1e-6):
    T = forward_kinematics_3d(q, model).end_effector_pose.to_transform_matrix()
    J = np.zeros((6, model.dof))
    for i in range(model.dof):
        dq = np.zeros(model.dof)
        dq[i] = step
        Tp = forward_kinematics_3d(q + dq, model).end_effector_pose.to_transform_matrix()
        Tm = forward_kinematics_3d(q - dq, model).end_effector_pose.to_transform_matrix()
        dT = (Tp - Tm) / (2 * step)
        skew = dT[:3, :3] @ T[:3, :3].T
        J[:3, i] = dT[:3, 3]
        J[3:, i] = [skew[2, 1], skew[0, 2], skew[1, 0]]
    return J


@unittest.skipUnless(HAS_MUJOCO, "mujoco optional engine not installed in this environment")
class MjcfMuJoCoOracleTests(unittest.TestCase):
    def _compare_model(self, xml, base_link, tip_link, configs=CONFIGS):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "model.xml"
            path.write_text(xml, encoding="utf-8")
            model = load_mjcf(path, base_link=base_link, end_effector_link=tip_link)
            mj_model = mujoco.MjModel.from_xml_path(str(path))
            data = mujoco.MjData(mj_model)
            base_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, base_link)
            if base_id < 0:
                # world 在 MuJoCo 中用世界坐标系表示，不一定是 body id。
                base_id = None
                T_world_base = np.eye(4)
            else:
                data.qpos[:] = 0
                mujoco.mj_forward(mj_model, data)
                T_world_base = mu_pose(data, base_id)
            tip_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, tip_link)
            self.assertGreaterEqual(tip_id, 0)
            # 同一关节顺序：按 Library 关节名映射到 MuJoCo qpos 地址。
            addresses = []
            for name in model.joint_names:
                jid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, name)
                self.assertGreaterEqual(jid, 0)
                addresses.append((jid, mj_model.jnt_qposadr[jid]))
            # 核对角度单位转换后的限位与 MuJoCo 内部弧度/米限位一致。
            for j, (jid, _) in enumerate(addresses):
                jrange = np.asarray(mj_model.jnt_range[jid], dtype=float)
                np.testing.assert_allclose(model.joint_lower[j], jrange[0], atol=1e-12)
                np.testing.assert_allclose(model.joint_upper[j], jrange[1], atol=1e-12)
            pos_errors, rot_errors, jac_fd_errors, jac_mj_errors = [], [], [], []
            for q in configs:
                qv = np.asarray(q, dtype=float)
                data.qpos[:] = 0
                data.qvel[:] = 0
                for value, (_, adr) in zip(qv, addresses):
                    data.qpos[adr] = value
                mujoco.mj_forward(mj_model, data)
                T_base_ee_ref = np.linalg.inv(T_world_base) @ mu_pose(data, tip_id)
                pose = forward_kinematics_3d(qv, model).end_effector_pose
                T_base_ee_lib = pose.to_transform_matrix()
                pos_err = float(np.linalg.norm(T_base_ee_lib[:3, 3] - T_base_ee_ref[:3, 3]))
                rot_err_matrix = matrix_angle(T_base_ee_ref[:3, :3], T_base_ee_lib[:3, :3])
                q_ref = mat_to_quat_xyzw(T_base_ee_ref[:3, :3])
                rot_err_quat = quat_error(pose.orientation, q_ref)
                rot_err = max(rot_err_matrix, rot_err_quat)
                pos_errors.append(pos_err)
                rot_errors.append(rot_err)
                self.assertLess(pos_err, 1e-12, f"{base_link}->{tip_link} q={q}")
                self.assertLess(rot_err, 1e-12, f"{base_link}->{tip_link} q={q}")
                if base_link != "world" and base_id is not None:
                    # Library J 在 base 系；MuJoCo jacp/jacr 在世界系，旋转到 base 系。
                    jacp = np.zeros((3, mj_model.nv))
                    jacr = np.zeros((3, mj_model.nv))
                    mujoco.mj_jacBody(mj_model, data, jacp, jacr, tip_id)
                    R_base_world = T_world_base[:3, :3].T
                    J_mj = np.zeros((6, model.dof))
                    for col, (jid, _) in enumerate(addresses):
                        dof = mj_model.jnt_dofadr[jid]
                        J_mj[:3, col] = R_base_world @ jacp[:, dof]
                        J_mj[3:, col] = R_base_world @ jacr[:, dof]
                    J_lib = compute_jacobian_6d(qv, model)["jacobian"]
                    jac_mj_errors.append(float(np.max(np.abs(J_lib - J_mj))))
                    jac_fd_errors.append(float(
                        np.max(np.abs(J_lib - library_central_difference(qv, model)))))
            return {
                "max_position_error": max(pos_errors),
                "mean_position_error": float(np.mean(pos_errors)),
                "max_rotation_error": max(rot_errors),
                "max_jacobian_fd_error": max(jac_fd_errors) if jac_fd_errors else None,
                "max_jacobian_mujoco_error": max(jac_mj_errors) if jac_mj_errors else None,
            }

    def test_degree_default_nested_hinge_slide_and_nonunit_base(self):
        stats = self._compare_model(DEGREE_MODEL, "base", "tool")
        self.assertLess(max(stats["max_jacobian_fd_error"],
                            stats["max_jacobian_mujoco_error"]), 1e-7)

    def test_world_base_reference_includes_base_transform(self):
        stats = self._compare_model(DEGREE_MODEL, "world", "tool")
        self.assertIsNone(stats["max_jacobian_fd_error"])

    def test_radian_compiler_axisangle_and_quat(self):
        stats = self._compare_model(RADIAN_MODEL, "base", "tool")
        self.assertLess(max(stats["max_jacobian_fd_error"],
                            stats["max_jacobian_mujoco_error"]), 1e-7)

    def test_explicit_degree_and_zyx_eulerseq(self):
        stats = self._compare_model(EXPLICIT_DEGREE_MODEL, "base", "tool")
        self.assertLess(max(stats["max_jacobian_fd_error"],
                            stats["max_jacobian_mujoco_error"]), 1e-7)

    def test_quaternion_sign_equivalence(self):
        q = mat_to_quat_xyzw(np.diag([1., -1., -1.]))
        self.assertAlmostEqual(quat_error(q, -q), 0., places=12)
        self.assertAlmostEqual(quat_error(q, q), 0., places=12)


if __name__ == "__main__":
    unittest.main()