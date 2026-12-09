"""ComputeTargetPoseSkill 局部坐标变换专项测试。

offset_m 定义在物体局部坐标系，必须经 R_obj = quat_to_rotmat(q_obj)
变换到 object_pose.frame_id 后再叠加；approach_height_m 始终沿该系 +Z。
所有输入为确定性数学构造，不依赖仿真环境。
"""
import unittest

import numpy as np

from core import Pose
from runtime import SkillContext, SkillExecutor, SkillRegistry
from skills.planning.skills import ComputeTargetPoseSkill


S45 = np.sin(np.pi / 4)
C45 = np.cos(np.pi / 4)


class ComputeTargetPoseTest(unittest.TestCase):
    def setUp(self):
        self.registry = SkillRegistry()
        self.registry.register(ComputeTargetPoseSkill())
        self.executor = SkillExecutor(self.registry, SkillContext())

    def run_skill(self, object_pose, offset=None, approach=None, frame=None):
        inputs = {"object_pose": object_pose}
        if offset is not None:
            inputs["offset_m"] = np.asarray(offset, dtype=float)
        if approach is not None:
            inputs["approach_height_m"] = approach
        if frame is not None:
            inputs["frame_id"] = frame
        return self.executor.execute("planning.compute_target_pose", inputs)

    def position(self, object_pose, offset=None, approach=None):
        result = self.run_skill(object_pose, offset, approach)
        self.assertTrue(result.success, result.error)
        return result.outputs["target_pose"]

    # ---- 旋转组合 ----

    def test_identity_rotation_keeps_original_addition(self):
        obj = Pose([0.3, 0.2, 0.0], [0.0, 0.0, 0.0, 1.0], frame_id="base")
        target = self.position(obj, [0.01, -0.02, 0.0], 0.05)
        np.testing.assert_allclose(target.position, [0.31, 0.18, 0.05])

    def test_rz90_local_x_becomes_world_y(self):
        """确定性反例：不得返回 [2,2,0]。"""
        obj = Pose([1.0, 2.0, 0.0], [0.0, 0.0, S45, C45], frame_id="base")
        target = self.position(obj, [1.0, 0.0, 0.0], 0.0)
        np.testing.assert_allclose(target.position, [1.0, 3.0, 0.0], atol=1e-12)
        self.assertFalse(np.allclose(target.position, [2.0, 2.0, 0.0]))

    def test_rz180_reverses_offset_direction(self):
        obj = Pose([1.0, 2.0, 0.0], [0.0, 0.0, 1.0, 0.0], frame_id="base")
        target = self.position(obj, [1.0, 0.0, 0.0])
        np.testing.assert_allclose(target.position, [0.0, 2.0, 0.0], atol=1e-12)

    def test_rx90_maps_local_y_to_z_and_z_to_minus_y(self):
        obj = Pose([1.0, 2.0, 3.0], [S45, 0.0, 0.0, C45], frame_id="base")
        np.testing.assert_allclose(
            self.position(obj, [0.0, 1.0, 0.0]).position, [1.0, 2.0, 4.0], atol=1e-12)
        np.testing.assert_allclose(
            self.position(obj, [0.0, 0.0, 1.0]).position, [1.0, 1.0, 3.0], atol=1e-12)

    def test_ry90_maps_local_x_to_minus_z_and_z_to_x(self):
        obj = Pose([1.0, 2.0, 3.0], [0.0, S45, 0.0, C45], frame_id="base")
        np.testing.assert_allclose(
            self.position(obj, [1.0, 0.0, 0.0]).position, [1.0, 2.0, 2.0], atol=1e-12)
        np.testing.assert_allclose(
            self.position(obj, [0.0, 0.0, 1.0]).position, [2.0, 2.0, 3.0], atol=1e-12)

    # ---- 局部偏移与 approach 分离 ----

    def test_local_offset_and_approach_are_composed_separately(self):
        obj = Pose([1.0, 2.0, 0.0], [0.0, 0.0, S45, C45], frame_id="base")
        target = self.position(obj, [1.0, 0.0, 0.0], 0.5)
        np.testing.assert_allclose(target.position, [1.0, 3.0, 0.5], atol=1e-12)

    def test_approach_is_always_along_frame_plus_z(self):
        for quat in ([0.0, 0.0, 0.0, 1.0], [S45, 0.0, 0.0, C45],
                     [0.0, S45, 0.0, C45], [0.0, 0.0, S45, C45]):
            with self.subTest(quaternion=quat):
                obj = Pose([0.0, 0.0, 0.0], quat, frame_id="base")
                target = self.position(obj, None, 0.7)
                np.testing.assert_allclose(target.position, [0.0, 0.0, 0.7], atol=1e-12)

    def test_zero_offset_returns_object_position(self):
        obj = Pose([4.0, 5.0, 6.0], [0.0, S45, 0.0, C45], frame_id="base")
        np.testing.assert_allclose(self.position(obj).position, [4.0, 5.0, 6.0], atol=1e-12)

    # ---- 输入与数值验证 ----

    def test_non_finite_offset_is_rejected(self):
        obj = Pose([0.0, 0.0, 0.0], frame_id="base")
        result = self.run_skill(obj, [np.inf, 0.0, 0.0])
        self.assertFalse(result.success)
        self.assertEqual(result.error_code, "VALIDATION_ERROR")

    def test_negative_approach_is_rejected(self):
        obj = Pose([0.0, 0.0, 0.0], frame_id="base")
        result = self.run_skill(obj, None, -0.1)
        self.assertFalse(result.success)
        self.assertEqual(result.error_code, "OUT_OF_RANGE")

    def test_frame_mismatch_is_rejected(self):
        obj = Pose([0.0, 0.0, 0.0], frame_id="base")
        result = self.run_skill(obj, [0.1, 0.0, 0.0], frame="camera")
        self.assertFalse(result.success)
        self.assertEqual(result.error_code, "VALIDATION_ERROR")

    # ---- 姿态 / 坐标系 / 输出契约 ----

    def test_output_orientation_is_preserved(self):
        quat = np.array([0.0, 0.0, S45, C45])
        obj = Pose([1.0, 2.0, 0.0], quat, frame_id="base")
        target = self.position(obj, [0.2, 0.0, 0.0], 0.1)
        np.testing.assert_allclose(target.orientation, quat, atol=1e-12)
        self.assertTrue(target.valid)

    def test_output_frame_is_preserved(self):
        obj = Pose([1.0, 2.0, 0.0], [0.0, 0.0, 0.0, 1.0], frame_id="world")
        target = self.position(obj, [0.2, 0.0, 0.0])
        self.assertEqual(target.frame_id, "world")

    def test_offset_output_echoes_local_offset_not_world_offset(self):
        obj = Pose([1.0, 2.0, 0.0], [0.0, 0.0, S45, C45], frame_id="base")
        result = self.run_skill(obj, [1.0, 0.0, 0.0], 0.25)
        self.assertTrue(result.success, result.error)
        np.testing.assert_allclose(result.outputs["offset_m"], [1.0, 0.0, 0.0])
        self.assertAlmostEqual(result.outputs["approach_height_m"], 0.25)

    def test_outputs_match_declared_metadata(self):
        obj = Pose([0.0, 0.0, 0.0], frame_id="base")
        result = self.run_skill(obj)
        self.assertTrue(result.success, result.error)
        declared = set(self.registry.get("planning.compute_target_pose").metadata.outputs)
        self.assertEqual(set(result.outputs), declared)


if __name__ == "__main__":
    unittest.main()
