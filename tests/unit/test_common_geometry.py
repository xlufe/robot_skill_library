"""Common 几何技能测试：SO(3) 契约、四元数分支、SE(3) 分解、坐标变换方向语义。

覆盖审计整改点：

- 旋转矩阵必须属于 SO(3)（正交 + det=+1）：非正交/镜像/NaN/Inf/形状错误全部拒绝；
- ``rotmat_to_quat`` 的四个 Shepperd 分支（trace>0、R00、R11、R22 主导）逐一回代；
- ``canonical=True`` 的规范符号（w>=0，对应 SciPy ``as_quat(canonical=True)``），
  ``canonical=False`` 只保证与 R 等价，不保证 w 符号；
- 四元数自动归一化必须显式生效（非单位输入不报错且得到正确旋转矩阵）；
- ``decompose_transform`` 只在最后一行 ``[0,0,0,1]`` 且旋转块在 SO(3) 时才接受，
  拒绝行为与 ``Pose.from_transform_matrix`` 一致；
- ``coordinate_transform`` 的方向由数值验证（source → target，不是反向），
  ``pose.inverse()`` 可精确往返还原；``frame_id`` / ``target_frame`` 交叉校验。
"""
import unittest

import numpy as np

from core import Pose, ValidationError, quat_to_rotmat
from runtime import SkillContext, SkillExecutor, SkillRegistry
from common.geometry import (
    CoordinateTransformSkill,
    DecomposeTransformSkill,
    QuaternionToRotationMatrixSkill,
    RotationMatrixToQuaternionSkill,
)


def rot_x(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def rot_y(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def rot_z(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def quat_from_axis_angle(axis, angle):
    """由轴角构造 xyzw 单位四元数（测试辅助）。"""
    axis = np.asarray(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    half = 0.5 * angle
    return np.concatenate([axis * np.sin(half), [np.cos(half)]])


class GeometryTestBase(unittest.TestCase):
    """注册 4 个几何技能，提供 run / assert_validation_error 辅助。"""

    SKILL_IDS = (
        "common.geometry.rotmat_to_quat",
        "common.geometry.quat_to_rotmat",
        "common.geometry.decompose_transform",
        "common.geometry.coordinate_transform",
    )

    def setUp(self):
        self.registry = SkillRegistry()
        for skill_class in (RotationMatrixToQuaternionSkill, QuaternionToRotationMatrixSkill,
                            DecomposeTransformSkill, CoordinateTransformSkill):
            self.registry.register(skill_class())
        self.executor = SkillExecutor(self.registry, SkillContext())

    def run_skill(self, skill_id, inputs):
        result = self.executor.execute(skill_id, inputs)
        self.assertTrue(result.success, f"{skill_id} 执行失败: {result.error}")
        return result

    def assert_validation_error(self, skill_id, inputs, message=""):
        result = self.executor.execute(skill_id, inputs)
        self.assertFalse(result.success, f"{skill_id} 应拒绝非法输入但执行成功{message}")
        self.assertEqual(
            result.error_type, "ValidationError",
            f"{skill_id} 应抛 ValidationError，实际 {result.error_type}: {result.error}{message}",
        )
        return result


class TestRotationMatrixToQuaternion(GeometryTestBase):
    """common.geometry.rotmat_to_quat：SO(3) 校验 + 四分支 + 规范符号。"""

    SKILL = "common.geometry.rotmat_to_quat"

    def test_identity_matrix(self):
        result = self.run_skill(self.SKILL, {"matrix": np.eye(3)})
        np.testing.assert_allclose(result.outputs["quaternion"], [0.0, 0.0, 0.0, 1.0], atol=1e-12)
        self.assertTrue(result.verification.checks["shape"])
        self.assertTrue(result.verification.checks["finite"])
        self.assertTrue(result.verification.checks["unit_norm"])

    def test_trace_positive_branch_roundtrip(self):
        """tr(R) > 0 的一般旋转分支，q 回代必须还原 R。"""
        rotation = rot_z(0.7)
        quaternion = self.run_skill(self.SKILL, {"matrix": rotation}).outputs["quaternion"]
        self.assertEqual(quaternion.shape, (4,))
        self.assertAlmostEqual(float(np.linalg.norm(quaternion)), 1.0, places=9)
        np.testing.assert_allclose(quat_to_rotmat(quaternion), rotation, atol=1e-6)

    def test_r22_leading_branch_z_180(self):
        """绕 z 180°：tr=-1 且 R22 最大，走 R22 主导分支（z 分量为最大分量）。"""
        rotation = rot_z(np.pi)
        quaternion = self.run_skill(self.SKILL, {"matrix": rotation}).outputs["quaternion"]
        np.testing.assert_allclose(quat_to_rotmat(quaternion), rotation, atol=1e-6)
        self.assertAlmostEqual(abs(float(quaternion[2])), 1.0, places=6)

    def test_r00_leading_branch_x_180(self):
        """绕 x 180°：R00 最大，走 R00 主导分支（x 分量为最大分量）。"""
        rotation = rot_x(np.pi)
        quaternion = self.run_skill(self.SKILL, {"matrix": rotation}).outputs["quaternion"]
        np.testing.assert_allclose(quat_to_rotmat(quaternion), rotation, atol=1e-6)
        self.assertAlmostEqual(abs(float(quaternion[0])), 1.0, places=6)

    def test_r11_leading_branch_y_180(self):
        """绕 y 180°：R11 最大，走 R11 主导分支（y 分量为最大分量）。"""
        rotation = rot_y(np.pi)
        quaternion = self.run_skill(self.SKILL, {"matrix": rotation}).outputs["quaternion"]
        np.testing.assert_allclose(quat_to_rotmat(quaternion), rotation, atol=1e-6)
        self.assertAlmostEqual(abs(float(quaternion[1])), 1.0, places=6)

    def test_canonical_true_gives_nonnegative_w(self):
        """200° 绕 z 的原始分支 w<0；canonical=True 取 -q 使 w>0。"""
        rotation = rot_z(np.deg2rad(200.0))
        raw = self.run_skill(self.SKILL, {"matrix": rotation}).outputs["quaternion"]
        canonical = self.run_skill(
            self.SKILL, {"matrix": rotation, "canonical": True}).outputs["quaternion"]
        self.assertLess(float(raw[3]), 0.0, "该旋转的 canonical=False 分支应得到 w<0")
        self.assertGreater(float(canonical[3]), 0.0, "canonical=True 必须保证 w>=0")
        np.testing.assert_allclose(canonical, -raw, atol=1e-12)
        # 符号翻转不改变旋转：两者回代都必须等于 R
        np.testing.assert_allclose(quat_to_rotmat(raw), rotation, atol=1e-6)
        np.testing.assert_allclose(quat_to_rotmat(canonical), rotation, atol=1e-6)

    def test_canonical_true_180_rotation(self):
        """180° 旋转 w≈0，canonical=True 时 w>=0 且回代正确。"""
        rotation = rot_z(np.pi)
        quaternion = self.run_skill(
            self.SKILL, {"matrix": rotation, "canonical": True}).outputs["quaternion"]
        self.assertGreaterEqual(float(quaternion[3]), 0.0)
        np.testing.assert_allclose(quat_to_rotmat(quaternion), rotation, atol=1e-6)

    def test_rejects_non_orthogonal_matrix(self):
        self.assert_validation_error(self.SKILL, {"matrix": np.diag([1.0, 2.0, 1.0])})

    def test_rejects_reflection_matrix(self):
        """det=-1 的镜像矩阵不是 SO(3)。"""
        self.assert_validation_error(self.SKILL, {"matrix": np.diag([1.0, 1.0, -1.0])})

    def test_rejects_wrong_shape(self):
        for bad in (np.eye(4), np.eye(2), np.zeros(9)):
            with self.subTest(shape=bad.shape):
                self.assert_validation_error(self.SKILL, {"matrix": bad})

    def test_rejects_non_finite_matrix(self):
        for bad_value in (np.nan, np.inf):
            matrix = np.eye(3)
            matrix[0, 0] = bad_value
            with self.subTest(value=bad_value):
                self.assert_validation_error(self.SKILL, {"matrix": matrix})


class TestQuaternionToRotationMatrix(GeometryTestBase):
    """common.geometry.quat_to_rotmat：自动归一化 + SO(3) 输出。"""

    SKILL = "common.geometry.quat_to_rotmat"

    def test_identity_quaternion(self):
        result = self.run_skill(self.SKILL, {"quaternion": np.array([0.0, 0.0, 0.0, 1.0])})
        np.testing.assert_allclose(result.outputs["matrix"], np.eye(3), atol=1e-12)
        self.assertTrue(result.verification.checks["orthogonal"])
        self.assertTrue(result.verification.checks["det_positive"])

    def test_non_unit_quaternion_is_normalized(self):
        """审计点：[0,0,0,2] 必须被自动归一化为单位阵，而不是报错。"""
        result = self.run_skill(self.SKILL, {"quaternion": np.array([0.0, 0.0, 0.0, 2.0])})
        np.testing.assert_allclose(result.outputs["matrix"], np.eye(3), atol=1e-12)
        self.assertTrue(result.verification.checks["orthogonal"])
        self.assertTrue(result.verification.checks["det_positive"])

    def test_negative_scalar_quaternion_same_rotation(self):
        """q 与 -q 表示同一旋转。"""
        quaternion = quat_from_axis_angle([0.0, 0.0, 1.0], 0.6)
        positive = self.run_skill(self.SKILL, {"quaternion": quaternion}).outputs["matrix"]
        negative = self.run_skill(self.SKILL, {"quaternion": -quaternion}).outputs["matrix"]
        np.testing.assert_allclose(positive, negative, atol=1e-12)

    def test_rotation_z_90_known_matrix(self):
        quaternion = quat_from_axis_angle([0.0, 0.0, 1.0], np.pi / 2)
        matrix = self.run_skill(self.SKILL, {"quaternion": quaternion}).outputs["matrix"]
        np.testing.assert_allclose(matrix, rot_z(np.pi / 2), atol=1e-9)

    def test_output_is_so3(self):
        quaternion = np.array([0.3, -0.2, 0.5, 0.7])
        quaternion = quaternion / np.linalg.norm(quaternion)
        result = self.run_skill(self.SKILL, {"quaternion": quaternion})
        matrix = result.outputs["matrix"]
        self.assertEqual(matrix.shape, (3, 3))
        np.testing.assert_allclose(matrix.T @ matrix, np.eye(3), atol=1e-9)
        self.assertAlmostEqual(float(np.linalg.det(matrix)), 1.0, places=9)
        self.assertTrue(result.verification.checks["orthogonal"])
        self.assertTrue(result.verification.checks["det_positive"])

    def test_rejects_zero_quaternion(self):
        self.assert_validation_error(self.SKILL, {"quaternion": np.zeros(4)})

    def test_rejects_wrong_shape(self):
        for bad in (np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, 0.0, 1.0, 0.0])):
            with self.subTest(shape=bad.shape):
                self.assert_validation_error(self.SKILL, {"quaternion": bad})

    def test_rejects_non_finite_quaternion(self):
        for bad_value in (np.nan, np.inf):
            quaternion = np.array([0.0, 0.0, 0.0, 1.0])
            quaternion[1] = bad_value
            with self.subTest(value=bad_value):
                self.assert_validation_error(self.SKILL, {"quaternion": quaternion})


class TestDecomposeTransform(GeometryTestBase):
    """common.geometry.decompose_transform：SE(3) 校验 + 分解可重构。"""

    SKILL = "common.geometry.decompose_transform"

    def test_decompose_and_reconstruct(self):
        pose = Pose([1.0, -2.0, 0.5], quat_from_axis_angle([0.3, 0.2, 1.0], 0.9))
        transform = pose.to_transform_matrix()
        result = self.run_skill(self.SKILL, {"transform": transform})
        position = result.outputs["position"]
        quaternion = result.outputs["quaternion"]
        self.assertEqual(position.shape, (3,))
        self.assertEqual(quaternion.shape, (4,))
        np.testing.assert_allclose(position, [1.0, -2.0, 0.5], atol=1e-12)
        self.assertAlmostEqual(float(np.linalg.norm(quaternion)), 1.0, places=9)
        reconstructed = Pose(position, quaternion).to_transform_matrix()
        np.testing.assert_allclose(reconstructed, transform, atol=1e-6)
        for check in ("position_shape", "position_finite",
                      "quaternion_shape", "quaternion_finite", "quaternion_unit_norm"):
            self.assertTrue(result.verification.checks[check], f"verify 检查项 {check} 未通过")

    def test_rejects_non_homogeneous_last_row(self):
        """最后一行非 [0,0,0,1] 的矩阵必须拒绝，与 Pose.from_transform_matrix 行为一致。"""
        transform = np.eye(4)
        transform[3, :] = [0.1, 0.0, 0.0, 1.0]
        self.assert_validation_error(self.SKILL, {"transform": transform})
        with self.assertRaises(ValidationError):
            Pose.from_transform_matrix(transform)

    def test_rejects_nan_position(self):
        transform = np.eye(4)
        transform[0, 3] = np.nan
        self.assert_validation_error(self.SKILL, {"transform": transform})

    def test_rejects_non_orthogonal_rotation_block(self):
        transform = np.eye(4)
        transform[0, 0] = 2.0
        self.assert_validation_error(self.SKILL, {"transform": transform})

    def test_rejects_reflection_rotation_block(self):
        """旋转块正交但 det=-1（镜像）同样不是 SE(3)。"""
        transform = np.eye(4)
        transform[2, 2] = -1.0
        self.assert_validation_error(self.SKILL, {"transform": transform})

    def test_rejects_wrong_shape(self):
        for bad in (np.eye(3), np.zeros(16), np.zeros((4, 4, 1))):
            with self.subTest(shape=bad.shape):
                self.assert_validation_error(self.SKILL, {"transform": bad})


class TestCoordinateTransform(GeometryTestBase):
    """common.geometry.coordinate_transform：source→target 方向语义 + frame 契约。"""

    SKILL = "common.geometry.coordinate_transform"

    def test_pure_translation(self):
        pose = Pose([1.0, 2.0, 3.0], frame_id="world")
        result = self.run_skill(self.SKILL, {"point": np.array([0.1, 0.2, 0.3]), "pose": pose})
        np.testing.assert_allclose(
            result.outputs["transformed_point"], [1.1, 2.2, 3.3], atol=1e-12)
        self.assertTrue(result.verification.checks["shape"])
        self.assertTrue(result.verification.checks["finite"])

    def test_rotation_z_90_direction_is_source_to_target(self):
        """R_target_source 左乘：[1,0,0] → [0,1,0]；反向输入映射到 [-1,0,0]。"""
        pose = Pose([0.0, 0.0, 0.0], quat_from_axis_angle([0.0, 0.0, 1.0], np.pi / 2),
                    frame_id="world")
        forward = self.run_skill(
            self.SKILL, {"point": np.array([1.0, 0.0, 0.0]), "pose": pose})
        np.testing.assert_allclose(forward.outputs["transformed_point"], [0.0, 1.0, 0.0], atol=1e-9)
        backward_input = self.run_skill(
            self.SKILL, {"point": np.array([0.0, 1.0, 0.0]), "pose": pose})
        np.testing.assert_allclose(
            backward_input.outputs["transformed_point"], [-1.0, 0.0, 0.0], atol=1e-9)

    def test_rotation_plus_translation(self):
        pose = Pose([1.0, 2.0, 3.0], quat_from_axis_angle([0.0, 0.0, 1.0], np.pi / 2),
                    frame_id="world")
        result = self.run_skill(self.SKILL, {"point": np.array([1.0, 0.0, 0.0]), "pose": pose})
        np.testing.assert_allclose(result.outputs["transformed_point"], [1.0, 3.0, 3.0], atol=1e-9)

    def test_inverse_roundtrip(self):
        """反向变换必须显式用 pose.inverse()：往返误差 <= 1e-9。"""
        pose = Pose([1.0, -2.0, 0.5], quat_from_axis_angle([0.3, -0.2, 0.9], 1.1),
                    frame_id="world")
        point = np.array([0.5, -0.2, 0.1])
        forward = self.run_skill(self.SKILL, {"point": point, "pose": pose})
        restored = self.run_skill(
            self.SKILL, {"point": forward.outputs["transformed_point"], "pose": pose.inverse()})
        np.testing.assert_allclose(restored.outputs["transformed_point"], point, atol=1e-9)

    def test_matching_target_frame_accepted(self):
        pose = Pose([1.0, 0.0, 0.0], frame_id="world")
        result = self.run_skill(self.SKILL, {
            "point": np.array([0.0, 0.0, 0.0]), "pose": pose, "target_frame": "world",
        })
        np.testing.assert_allclose(result.outputs["transformed_point"], [1.0, 0.0, 0.0], atol=1e-12)

    def test_rejects_matrix_instead_of_pose(self):
        result = self.assert_validation_error(self.SKILL, {
            "point": np.zeros(3), "pose": np.eye(4),
        })
        self.assertIn("Pose", result.error)

    def test_rejects_point_dim_2(self):
        self.assert_validation_error(self.SKILL, {
            "point": np.array([1.0, 2.0]), "pose": Pose([0.0, 0.0, 0.0]),
        })

    def test_rejects_nan_point(self):
        self.assert_validation_error(self.SKILL, {
            "point": np.array([np.nan, 0.0, 0.0]), "pose": Pose([0.0, 0.0, 0.0]),
        })

    def test_rejects_target_frame_mismatch(self):
        """target_frame 与 pose.frame_id 不一致说明调用方传错方向/坐标系。"""
        pose = Pose([0.0, 0.0, 0.0], frame_id="world")
        self.assert_validation_error(self.SKILL, {
            "point": np.zeros(3), "pose": pose, "target_frame": "base_link",
        })

    def test_rejects_empty_frame_id(self):
        for bad_frame in ("", "   "):
            pose = Pose([0.0, 0.0, 0.0], frame_id=bad_frame)
            with self.subTest(frame_id=repr(bad_frame)):
                self.assert_validation_error(self.SKILL, {"point": np.zeros(3), "pose": pose})

    def test_rejects_empty_target_frame(self):
        pose = Pose([0.0, 0.0, 0.0], frame_id="world")
        self.assert_validation_error(self.SKILL, {
            "point": np.zeros(3), "pose": pose, "target_frame": "",
        })


class TestGeometryMetadataContract(unittest.TestCase):
    """审计整改点：元数据 units/output_semantics/scope 等契约字段不得为空。"""

    SKILL_CLASSES = (
        RotationMatrixToQuaternionSkill, QuaternionToRotationMatrixSkill,
        DecomposeTransformSkill, CoordinateTransformSkill,
    )

    def test_skill_ids_unchanged(self):
        expected = {
            "common.geometry.rotmat_to_quat", "common.geometry.quat_to_rotmat",
            "common.geometry.decompose_transform", "common.geometry.coordinate_transform",
        }
        actual = {skill_class().metadata.skill_id for skill_class in self.SKILL_CLASSES}
        self.assertEqual(actual, expected)

    def test_contract_fields_not_empty(self):
        for skill_class in self.SKILL_CLASSES:
            metadata = skill_class().metadata
            with self.subTest(skill_id=metadata.skill_id):
                self.assertTrue(metadata.description)
                self.assertTrue(metadata.units, "units 不得为空")
                self.assertTrue(metadata.output_semantics, "output_semantics 不得为空")
                self.assertTrue(metadata.scope, "scope 不得为空")
                self.assertTrue(metadata.frame_requirement, "frame_requirement 不得为空")
                self.assertTrue(metadata.unsupported_conditions, "unsupported_conditions 不得为空")
                self.assertTrue(metadata.success_criteria, "success_criteria 不得为空")
                self.assertTrue(set(metadata.outputs).issubset(set(metadata.units)),
                                "每个输出字段都必须声明单位")
                self.assertEqual(set(metadata.output_semantics), set(metadata.outputs),
                                 "output_semantics 必须覆盖全部输出字段")

    def test_optional_parameter_specs_declared(self):
        rotmat_to_quat = RotationMatrixToQuaternionSkill().metadata
        self.assertIn("canonical", {spec.name for spec in rotmat_to_quat.parameter_specs})
        coordinate_transform = CoordinateTransformSkill().metadata
        self.assertIn("target_frame", {spec.name for spec in coordinate_transform.parameter_specs})


if __name__ == "__main__":
    unittest.main()
