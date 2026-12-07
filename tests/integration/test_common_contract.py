"""Common L1 技能的 MCP 可读契约完整性测试。

审计整改目标：每个技能的 SkillMetadata 必须足以让 LLM 通过
``get_skill_metadata`` 的 ``agent_contract`` 正确理解并调用。本测试从
生产注册表出发，逐技能校验：
1. outputs 的每个字段都有非空 semantics；
2. units / scope / unsupported_conditions / success_criteria 非空；
3. geometry/kinematics 技能声明了 frame_requirement；
4. execute 实际返回的键与 metadata.outputs 一致（防止契约漂移）；
5. 5 个运动学技能的 ``robot_model`` 可选参数可实际传入。
"""
import unittest

import numpy as np

from core import Pose, RobotModel
from examples._setup import build_system
from robot_skill_mcp import catalog


COMMON_SKILL_IDS = (
    "common.math.normalize_vector",
    "common.math.transform_points",
    "common.math.interpolate_segment",
    "common.geometry.rotmat_to_quat",
    "common.geometry.quat_to_rotmat",
    "common.geometry.decompose_transform",
    "common.geometry.coordinate_transform",
    "common.geometry.pose_compose",
    "common.geometry.pose_inverse",
    "common.geometry.transform_compose",
    "common.geometry.transform_inverse",
    "common.geometry.pose_to_transform",
    "common.geometry.transform_to_pose",
    "common.kinematics.forward_kinematics",
    "common.kinematics.inverse_kinematics",
    "common.kinematics.compute_jacobian",
    "common.kinematics.check_joint_limits",
    "common.kinematics.check_reachability",
    "common.verification.rotation_matrix_validity",
    "common.verification.quaternion_validity",
    "common.verification.transform_inverse_consistency",
    "common.verification.pose_error",
    "common.verification.fk_ik_residual",
    "common.verification.jacobian_numerical_verification",
)

KINEMATICS_SKILL_IDS = tuple(s for s in COMMON_SKILL_IDS if ".kinematics." in s)

VALID_INPUTS = {
    "common.math.normalize_vector": {"vector": np.array([3.0, 4.0, 0.0])},
    "common.math.transform_points": {
        "transform": np.eye(4), "points": np.array([[1.0, 2.0, 3.0]])},
    "common.math.interpolate_segment": {
        "start": np.zeros(3), "end": np.ones(3), "steps": 3},
    "common.geometry.rotmat_to_quat": {"matrix": np.eye(3)},
    "common.geometry.quat_to_rotmat": {"quaternion": np.array([0.0, 0.0, 0.0, 1.0])},
    "common.geometry.decompose_transform": {"transform": np.eye(4)},
    "common.geometry.coordinate_transform": {
        "point": np.array([0.0, 0.0, 0.0]), "pose": Pose([1.0, 0.0, 0.0])},
    "common.geometry.pose_compose": {
        "pose_a": Pose([1.0, 0.0, 0.0]), "pose_b": Pose([0.0, 2.0, 0.0])},
    "common.geometry.pose_inverse": {"pose": Pose([1.0, 2.0, 3.0])},
    "common.geometry.transform_compose": {
        "transforms": np.stack([np.eye(4), np.eye(4)])},
    "common.geometry.transform_inverse": {"transform": np.eye(4)},
    "common.geometry.pose_to_transform": {"pose": Pose([1.0, 2.0, 3.0])},
    "common.geometry.transform_to_pose": {"transform": np.eye(4)},
    "common.kinematics.forward_kinematics": {"joint_positions": np.zeros(3)},
    "common.kinematics.inverse_kinematics": {"target_pose": Pose([0.5, 0.2, 0.0])},
    "common.kinematics.compute_jacobian": {"joint_positions": np.zeros(3)},
    "common.kinematics.check_joint_limits": {"joint_positions": np.zeros(3)},
    "common.kinematics.check_reachability": {"target_pose": Pose([0.4, 0.1, 0.0])},
    "common.verification.rotation_matrix_validity": {"matrix": np.eye(3)},
    "common.verification.quaternion_validity": {
        "quaternion": np.array([0.0, 0.0, 0.0, 1.0])},
    "common.verification.transform_inverse_consistency": {"transform": np.eye(4)},
    "common.verification.pose_error": {
        "pose_a": Pose([0.0, 0.0, 0.0]), "pose_b": Pose([0.0, 0.0, 0.0])},
    "common.verification.fk_ik_residual": {
        "joint_positions": np.zeros(3), "target_pose": Pose([0.7, 0.0, 0.0])},
    "common.verification.jacobian_numerical_verification": {
        "joint_positions": np.zeros(3)},
}


class TestCommonAgentContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.registry, cls.executor, cls.context, cls.adapter = build_system()
        cls.service = None  # 直接使用 catalog.describe，避免依赖 MCP 服务生命周期

    def contract(self, skill_id):
        return catalog.describe(self.registry, skill_id)["agent_contract"]

    def test_all_common_skills_expose_complete_contract(self):
        for skill_id in COMMON_SKILL_IDS:
            with self.subTest(skill=skill_id):
                contract = self.contract(skill_id)
                self.assertTrue(contract["what_it_does"].strip(), skill_id)
                self.assertTrue(contract["outputs"], skill_id)
                for name, output in contract["outputs"].items():
                    self.assertTrue(output["type_name"].strip(), f"{skill_id}.{name} type")
                    self.assertTrue(output["semantics"].strip(), f"{skill_id}.{name} semantics")
                self.assertTrue(contract["units"], f"{skill_id} units")
                self.assertTrue(contract["scope"].strip(), f"{skill_id} scope")
                self.assertTrue(contract["unsupported_conditions"], f"{skill_id} unsupported")
                self.assertTrue(contract["success_criteria"], f"{skill_id} success")
                if ".kinematics." in skill_id or ".geometry." in skill_id:
                    self.assertTrue(contract["frames"].strip(), f"{skill_id} frames")

    def test_full_metadata_has_formula_algorithm_exceptions_examples(self):
        """full 模式必须包含数学公式、算法说明、异常清单与调用示例（新契约字段）。"""
        for skill_id in COMMON_SKILL_IDS:
            with self.subTest(skill=skill_id):
                meta = self.registry.get(skill_id).metadata
                self.assertTrue(meta.math_formula.strip(), f"{skill_id} math_formula")
                self.assertTrue(meta.algorithm.strip(), f"{skill_id} algorithm")
                self.assertTrue(meta.exceptions, f"{skill_id} exceptions")
                self.assertTrue(meta.examples, f"{skill_id} examples")
                payload = catalog.describe(self.registry, skill_id)
                self.assertTrue(payload["math_formula"].strip(), skill_id)
                self.assertTrue(payload["examples"], skill_id)

    def test_declared_outputs_match_runtime_outputs(self):
        for skill_id in COMMON_SKILL_IDS:
            with self.subTest(skill=skill_id):
                result = self.executor.execute(skill_id, VALID_INPUTS[skill_id])
                self.assertTrue(result.success, f"{skill_id} 失败: {result.error}")
                declared = set(self.registry.get(skill_id).metadata.outputs)
                self.assertEqual(declared, set(result.outputs),
                                 f"{skill_id} 契约输出与运行时输出不一致")

    def test_kinematics_accept_explicit_robot_model(self):
        model = RobotModel.create_planar_arm(link_lengths=(0.3, 0.25, 0.15))
        for skill_id in KINEMATICS_SKILL_IDS:
            with self.subTest(skill=skill_id):
                inputs = dict(VALID_INPUTS[skill_id])
                inputs["robot_model"] = model
                result = self.executor.execute(skill_id, inputs)
                self.assertTrue(result.success, f"{skill_id} 显式模型失败: {result.error}")

    def test_parameter_spec_types_are_registered(self):
        """参数契约中声明的 type_name 必须能被 BaseSkill.validate 识别。"""
        from core.skill import BaseSkill
        for skill_id in COMMON_SKILL_IDS:
            meta = self.registry.get(skill_id).metadata
            for spec in meta.parameter_specs:
                with self.subTest(skill=skill_id, param=spec.name):
                    self.assertIn(spec.type_name, BaseSkill._parameter_types)


if __name__ == "__main__":
    unittest.main()
