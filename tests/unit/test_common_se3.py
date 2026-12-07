"""SE(3) 组合/求逆/转换技能测试（L1，纯计算，不依赖机器人适配器）。

覆盖：
- Pose Composition / Pose Inverse / Transform Composition / Transform Inverse /
  Pose↔Transform Conversion 的正确性（与矩阵乘法、恒等往返对照）；
- 链式组合顺序语义（transforms[0] 先作用于点）；
- 边界（单位变换、单元素链）与异常（非 SE(3)、空链、超长链、空 frame、类型错误）；
- 输出契约（Pose/矩阵形状）与 metadata 字段。
"""
from __future__ import annotations

import unittest

import numpy as np

from core import Pose, ValidationError
from common.geometry import (
    PoseComposeSkill, PoseInverseSkill, TransformComposeSkill, TransformInverseSkill,
    PoseToTransformSkill, TransformToPoseSkill,
)
from runtime import SkillContext, SkillExecutor, SkillRegistry


def rotz(angle: float) -> np.ndarray:
    return np.array([
        [np.cos(angle), -np.sin(angle), 0.0],
        [np.sin(angle), np.cos(angle), 0.0],
        [0.0, 0.0, 1.0],
    ])


def pose(position, angle=0.0, frame_id="base") -> Pose:
    return Pose(np.asarray(position, dtype=float),
                np.array([0.0, 0.0, np.sin(angle / 2.0), np.cos(angle / 2.0)]),
                frame_id=frame_id)


def transform(rotation=None, translation=(0.0, 0.0, 0.0)) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = np.eye(3) if rotation is None else rotation
    T[:3, 3] = np.asarray(translation, dtype=float)
    return T


class SE3TestBase(unittest.TestCase):
    def setUp(self):
        self.registry = SkillRegistry()
        for cls in (PoseComposeSkill, PoseInverseSkill, TransformComposeSkill,
                    TransformInverseSkill, PoseToTransformSkill, TransformToPoseSkill):
            self.registry.register(cls())
        self.executor = SkillExecutor(self.registry, SkillContext())

    def run_skill(self, skill_id, inputs):
        result = self.executor.execute(skill_id, inputs)
        self.assertTrue(result.success, f"{skill_id} 执行失败: {result.error}")
        return result.outputs

    def run_failure(self, skill_id, inputs):
        result = self.executor.execute(skill_id, inputs)
        self.assertFalse(result.success, f"{skill_id} 应拒绝非法输入: {inputs!r}")
        return result


class TestPoseCompose(SE3TestBase):
    SKILL = "common.geometry.pose_compose"

    def test_identity_composition_returns_first_pose(self):
        out = self.run_skill(self.SKILL, {
            "pose_a": pose([1.0, 2.0, 3.0]), "pose_b": pose([0.0, 0.0, 0.0]),
        })
        np.testing.assert_allclose(out["pose"].position, [1.0, 2.0, 3.0], atol=1e-12)

    def test_composition_equals_matrix_product(self):
        pose_a = pose([1.0, 0.0, 0.0], angle=np.pi / 2.0)
        pose_b = pose([2.0, 0.0, 0.0], angle=0.0)
        out = self.run_skill(self.SKILL, {"pose_a": pose_a, "pose_b": pose_b})
        expected = pose_a.to_transform_matrix() @ pose_b.to_transform_matrix()
        np.testing.assert_allclose(out["pose"].to_transform_matrix(), expected, atol=1e-12)
        # 绕 z 转 90° 后，b 的 x 位移映射到 a 的 y 方向
        np.testing.assert_allclose(out["pose"].position, [1.0, 2.0, 0.0], atol=1e-12)
        self.assertEqual(out["pose"].frame_id, "base")

    def test_quaternion_is_unit(self):
        out = self.run_skill(self.SKILL, {
            "pose_a": pose([0, 0, 0], angle=0.7),
            "pose_b": pose([0, 0, 0], angle=-0.2),
        })
        np.testing.assert_allclose(np.linalg.norm(out["pose"].orientation), 1.0, atol=1e-12)

    def test_accepts_non_empty_pose_b_frame(self):
        """正常路径：pose_a/pose_b 的 frame_id 均非空时组合成功，输出继承 pose_a frame。"""
        out = self.run_skill(self.SKILL, {
            "pose_a": pose([1.0, 0.0, 0.0], frame_id="base"),
            "pose_b": pose([0.0, 2.0, 0.0], frame_id="camera"),
        })
        np.testing.assert_allclose(out["pose"].position, [1.0, 2.0, 0.0], atol=1e-12)
        self.assertEqual(out["pose"].frame_id, "base")

    def test_rejects_non_pose(self):
        result = self.run_failure(self.SKILL, {"pose_a": [0, 0, 0], "pose_b": pose([0, 0, 0])})
        self.assertIn("ValidationError", result.error_type)

    def test_rejects_empty_pose_a_frame(self):
        result = self.run_failure(self.SKILL, {
            "pose_a": pose([0, 0, 0], frame_id=""),
            "pose_b": pose([0, 0, 0]),
        })
        self.assertIn("ValidationError", result.error_type)

    def test_rejects_empty_pose_b_frame(self):
        """异常路径：pose_b.frame_id 为空与 pose_a 一致地拒绝（避免方向/坐标系不明）。"""
        result = self.run_failure(self.SKILL, {
            "pose_a": pose([0, 0, 0], frame_id="base"),
            "pose_b": pose([0, 0, 0], frame_id=""),
        })
        self.assertIn("ValidationError", result.error_type)
        self.assertIn("pose_b", result.error)

    def test_rejects_whitespace_pose_b_frame(self):
        result = self.run_failure(self.SKILL, {
            "pose_a": pose([0, 0, 0], frame_id="base"),
            "pose_b": pose([0, 0, 0], frame_id="   "),
        })
        self.assertIn("ValidationError", result.error_type)
        self.assertIn("pose_b", result.error)


class TestPoseInverse(SE3TestBase):
    SKILL = "common.geometry.pose_inverse"

    def test_known_inverse(self):
        out = self.run_skill(self.SKILL, {"pose": pose([1.0, 2.0, 3.0])})
        np.testing.assert_allclose(out["pose"].position, [-1.0, -2.0, -3.0], atol=1e-12)

    def test_pose_compose_with_inverse_is_identity(self):
        original = pose([0.4, -0.2, 0.0], angle=1.1)
        inverse = self.run_skill(self.SKILL, {"pose": original})["pose"]
        composed = self.run_skill("common.geometry.pose_compose",
                                  {"pose_a": original, "pose_b": inverse})["pose"]
        np.testing.assert_allclose(composed.position, [0, 0, 0], atol=1e-12)
        np.testing.assert_allclose(np.abs(composed.orientation), [0, 0, 0, 1], atol=1e-12)

    def test_source_frame_parameter_sets_output_frame(self):
        out = self.run_skill(self.SKILL, {"pose": pose([0, 0, 0]), "source_frame": "camera"})
        self.assertEqual(out["pose"].frame_id, "camera")

    def test_rejects_empty_source_frame(self):
        result = self.run_failure(self.SKILL, {"pose": pose([0, 0, 0]), "source_frame": ""})
        self.assertIn("ValidationError", result.error_type)


class TestTransformCompose(SE3TestBase):
    SKILL = "common.geometry.transform_compose"

    def test_chain_applies_first_transform_first(self):
        translate_x = transform(translation=(1.0, 0.0, 0.0))
        rotate_z90 = transform(rotation=rotz(np.pi / 2.0))
        # 先平移再旋转：T = R90 · Tx，作用在原点得到 (0,1,0)
        out = self.run_skill(self.SKILL, {"transforms": np.stack([translate_x, rotate_z90])})
        np.testing.assert_allclose(out["transform"][:3, 3], [0.0, 1.0, 0.0], atol=1e-12)
        # 先旋转再平移：T = Tx · R90，作用在原点得到 (1,0,0)
        out2 = self.run_skill(self.SKILL, {"transforms": np.stack([rotate_z90, translate_x])})
        np.testing.assert_allclose(out2["transform"][:3, 3], [1.0, 0.0, 0.0], atol=1e-12)

    def test_chain_equals_manual_product(self):
        chain = np.stack([
            transform(rotation=rotz(0.3), translation=(0.1, 0.0, 0.0)),
            transform(rotation=rotz(-0.2), translation=(0.0, 0.2, 0.0)),
            transform(rotation=rotz(0.5), translation=(0.0, 0.0, 0.3)),
        ])
        out = self.run_skill(self.SKILL, {"transforms": chain})
        expected = chain[2] @ chain[1] @ chain[0]
        np.testing.assert_allclose(out["transform"], expected, atol=1e-12)

    def test_single_matrix_chain_is_identity_composition(self):
        single = transform(rotation=rotz(0.4), translation=(0.1, 0.2, 0.3))
        out = self.run_skill(self.SKILL, {"transforms": single})
        np.testing.assert_allclose(out["transform"], single, atol=1e-12)

    def test_empty_chain_rejected(self):
        result = self.run_failure(self.SKILL, {"transforms": np.zeros((0, 4, 4))})
        self.assertIn("ValidationError", result.error_type)

    def test_too_long_chain_reports_out_of_range(self):
        chain = np.tile(np.eye(4), (257, 1, 1))
        result = self.run_failure(self.SKILL, {"transforms": chain})
        self.assertEqual(result.error_type, "ValidationError")
        self.assertEqual(result.error_code, "OUT_OF_RANGE")

    def test_non_se3_matrix_rejected(self):
        bad = transform(rotation=np.diag([1.0, 2.0, 1.0]))
        result = self.run_failure(self.SKILL, {"transforms": np.stack([np.eye(4), bad])})
        self.assertIn("ValidationError", result.error_type)


class TestTransformInverse(SE3TestBase):
    SKILL = "common.geometry.transform_inverse"

    def test_known_inverse(self):
        T = transform(rotation=rotz(0.5), translation=(1.0, 2.0, 3.0))
        out = self.run_skill(self.SKILL, {"transform": T})
        np.testing.assert_allclose(out["inverse"] @ T, np.eye(4), atol=1e-12)
        np.testing.assert_allclose(T @ out["inverse"], np.eye(4), atol=1e-12)

    def test_identity_inverse(self):
        out = self.run_skill(self.SKILL, {"transform": np.eye(4)})
        np.testing.assert_allclose(out["inverse"], np.eye(4), atol=1e-15)

    def test_non_se3_rejected(self):
        bad = transform(rotation=np.diag([1.0, 1.0, -1.0]))
        result = self.run_failure(self.SKILL, {"transform": bad})
        self.assertIn("ValidationError", result.error_type)


class TestPoseTransformConversion(SE3TestBase):
    def test_pose_to_transform_roundtrip(self):
        original = pose([1.0, 2.0, 3.0], angle=0.9, frame_id="base")
        matrix = self.run_skill("common.geometry.pose_to_transform", {"pose": original})["transform"]
        self.assertEqual(matrix.shape, (4, 4))
        restored = self.run_skill("common.geometry.transform_to_pose",
                                  {"transform": matrix, "frame_id": "base"})["pose"]
        np.testing.assert_allclose(restored.position, original.position, atol=1e-12)
        np.testing.assert_allclose(restored.to_transform_matrix(),
                                   original.to_transform_matrix(), atol=1e-12)
        self.assertEqual(restored.frame_id, "base")

    def test_transform_to_pose_default_frame_is_empty(self):
        out = self.run_skill("common.geometry.transform_to_pose", {"transform": np.eye(4)})
        self.assertEqual(out["pose"].frame_id, "")

    def test_transform_to_pose_rejects_invalid_matrix(self):
        result = self.run_failure("common.geometry.transform_to_pose",
                                  {"transform": np.eye(3)})
        self.assertIn("ValidationError", result.error_type)


if __name__ == "__main__":
    unittest.main()
