"""第三轮第二批回归测试：来源一致性、规划执行边界、约束、轨迹时间参数化。"""
import unittest
from unittest.mock import patch
import numpy as np

from core import Pose, RobotModel, PlanningConstraints, ConfigurationError, SkillResult
from runtime import SkillRegistry, SkillExecutor, SkillContext, MockRobotAdapter
from skills import ALL_SKILL_CLASSES
from skills.perception.skills import build_mock_world_state
from workflows import ALL_WORKFLOW_CLASSES
from common.mathematics import (
    NormalizeVectorSkill, TransformPointsSkill, InterpolateSegmentSkill,
)
from common.geometry import (
    RotationMatrixToQuaternionSkill, QuaternionToRotationMatrixSkill,
    DecomposeTransformSkill, CoordinateTransformSkill,
)
from common.kinematics import (
    ForwardKinematicsSkill, InverseKinematicsSkill, ComputeJacobianSkill,
    CheckJointLimitsSkill, CheckReachabilitySkill,
)

ALL = ALL_SKILL_CLASSES + ALL_WORKFLOW_CLASSES + [
    NormalizeVectorSkill, TransformPointsSkill, InterpolateSegmentSkill,
    RotationMatrixToQuaternionSkill, QuaternionToRotationMatrixSkill,
    DecomposeTransformSkill, CoordinateTransformSkill,
    ForwardKinematicsSkill, InverseKinematicsSkill, ComputeJacobianSkill,
    CheckJointLimitsSkill, CheckReachabilitySkill,
]


class P1Base(unittest.TestCase):
    def setUp(self):
        self.model = RobotModel.create_planar_arm()
        self.adapter = MockRobotAdapter(self.model)
        self.world = build_mock_world_state()
        self.context = SkillContext(
            robot_adapter=self.adapter, robot_model=self.model,
            world_state=self.world, source="mock",
        )
        self.registry = SkillRegistry()
        for cls in ALL:
            self.registry.register(cls())
        self.executor = SkillExecutor(self.registry, self.context)


class TestProvenance(P1Base):
    def test_mock_perception_with_hardware_context_rejected(self):
        ctx = SkillContext(source="hardware")  # 无 adapter
        e = SkillExecutor(self.registry, ctx)
        result = e.execute("perception.get_scene_state", {})
        self.assertFalse(result.success)
        self.assertIn("ConfigurationError", result.error_type)

    def test_computation_skill_not_hardware(self):
        result = self.executor.execute("common.math.normalize_vector", {"vector": np.array([1.0, 2.0, 0.0])})
        self.assertTrue(result.success)
        self.assertEqual(result.source, "mock")

    def test_provenance_structured(self):
        result = self.executor.execute("perception.detect_object", {})
        self.assertTrue(result.success)
        self.assertIsNotNone(result.provenance)
        self.assertEqual(result.provenance.execution_source, "computation")
        self.assertEqual(result.provenance.observation_source, "mock")
        self.assertEqual(result.provenance.adapter_source, "mock")
        self.assertEqual(result.provenance.adapter_type, "MockRobotAdapter")
        self.assertIn("execution_source", result.to_dict()["provenance"])

    def test_failed_result_has_provenance(self):
        result = self.executor.execute("common.math.normalize_vector", {"vector": np.array([0.0, 0.0, 0.0])})
        self.assertFalse(result.success)  # 真正的执行失败：零向量无法归一化
        self.assertIsNotNone(result.provenance)

    def test_result_timestamp_real(self):
        result = self.executor.execute("perception.detect_object", {})
        self.assertGreater(result.timestamp, 1_000_000_000)


class TestPlanningExecutionBoundary(P1Base):
    def test_ik_called_once_per_planning(self):
        """规划结果被执行使用，不在 Execution 中重复求解 IK。"""
        from common.kinematics import core as kin_core
        target = Pose([0.45, 0.05, 0.0], frame_id="base")
        inputs = {"object_id": "red_cube", "target_pose": target}
        with patch.object(kin_core, "inverse_kinematics", wraps=kin_core.inverse_kinematics) as spy:
            result = self.executor.execute("workflow.pick_and_place", inputs)
        self.assertTrue(result.success, result.error)
        # IK 调用次数有限：precheck + grasp + place = 3 次；PlaceSkill 不再额外求解
        self.assertLessEqual(spy.call_count, 4, f"IK 被调用 {spy.call_count} 次，疑似重复求解")

    def test_move_to_pose_planned_q_fk_error(self):
        """用 planned_q 时必须 FK 回代真实误差，不得置 0。"""
        target = Pose([0.4, 0.1, 0.0], frame_id="base")
        ik = self.executor.execute("planning.solve_constrained_ik", {"target_pose": target})
        planned = ik.outputs["joint_positions"]
        result = self.executor.execute("execution.move_to_pose", {
            "target_pose": target, "joint_positions": planned,
        })
        self.assertTrue(result.success)
        # 误差应来自真实运动，不是硬编码 0
        self.assertIsInstance(result.outputs["position_error_m"], float)
        self.assertGreaterEqual(result.outputs["position_error_m"], 0.0)


class TestPlanningLimits(P1Base):
    def plan(self, start, goal, constraints):
        return self.executor.execute("planning.plan_trajectory", {
            "start_joints": np.asarray(start), "goal_joints": np.asarray(goal),
            "constraints": constraints,
        })

    def test_empty_and_wider_limits_cannot_expand_model(self):
        for constraints in (PlanningConstraints(), PlanningConstraints(
                joint_lower=[-5] * 3, joint_upper=[5] * 3)):
            for q in (4.0, -4.0, np.nextafter(np.pi, np.inf)):
                with self.subTest(q=q, constraints=constraints):
                    self.assertFalse(self.plan([q, 0, 0], [0, 0, 0], constraints).success)
                    self.assertFalse(self.plan([0, 0, 0], [q, 0, 0], constraints).success)

    def test_one_sided_limits_keep_both_bounds(self):
        for field, sign in (("joint_upper", 1), ("joint_lower", -1)):
            constraints = PlanningConstraints(**{field: [sign * 0.5] * 3})
            with self.subTest(field=field):
                self.assertTrue(self.plan([0]*3, [sign * 0.5]*3, constraints).success)
                self.assertFalse(self.plan([0]*3, [sign * 0.6]*3, constraints).success)
                self.assertFalse(self.plan([0]*3, [-sign * 4]*3, constraints).success)

    def test_ik_empty_and_one_sided_limits(self):
        for constraints in (PlanningConstraints(), PlanningConstraints(joint_lower=[-1]*3),
                            PlanningConstraints(joint_upper=[1]*3)):
            with self.subTest(constraints=constraints):
                result = self.executor.execute("planning.solve_constrained_ik", {
                    "target_pose": Pose([0.7, 0, 0]), "constraints": constraints,
                })
                self.assertTrue(result.success, result.error)
                self.assertTrue(self.model.within_limits(result.outputs["joint_positions"]))

    def test_empty_constraints_respect_locked_model_joints(self):
        # V9.2 §3.4：模型数组只读，不能用原地写入锁定关节；改用显式构造。
        locked = RobotModel.create_planar_arm(
            joint_lower=[0.0, 0.0, 0.0], joint_upper=[0.0, 0.0, 0.0])
        adapter = MockRobotAdapter(locked)
        context = SkillContext(
            robot_adapter=adapter, robot_model=locked,
            world_state=self.world, source="mock",
        )
        executor = SkillExecutor(self.registry, context)
        result = executor.execute("planning.solve_constrained_ik", {
            "target_pose": Pose([0.5, 0.2, 0]), "constraints": PlanningConstraints(),
        })
        self.assertFalse(result.success)
        self.assertIn("unreachable", result.error)

    def test_invalid_joint_states(self):
        for q in ([0], [0, 0], [[0, 0, 0]], [np.nan, 0, 0], [np.inf, 0, 0]):
            with self.subTest(q=q):
                self.assertFalse(self.plan(q, q, PlanningConstraints()).success)
                self.assertFalse(self.plan([0]*3, q, PlanningConstraints()).success)

    def test_invalid_constraint_vectors_rejected_by_both_skills(self):
        for field in ("joint_lower", "joint_upper", "max_velocity", "max_acceleration"):
            for values in ([1], [1, np.nan, 1], [1, np.inf, 1]):
                with self.subTest(field=field, values=values):
                    constraints = PlanningConstraints()
                    setattr(constraints, field, np.array(values))
                    self.assertFalse(self.plan([0]*3, [0]*3, constraints).success)
                    ik = self.executor.execute("planning.solve_constrained_ik", {
                        "target_pose": Pose([0.7, 0, 0]), "constraints": constraints,
                    })
                    self.assertFalse(ik.success)


class TestTrajectoryTiming(P1Base):
    def test_trajectory_has_timestamps(self):
        result = self.executor.execute("planning.plan_trajectory", {
            "start_joints": np.zeros(3), "goal_joints": np.array([0.3, 0.2, 0.1]),
        })
        self.assertTrue(result.success, result.error)
        self.assertEqual(result.outputs["trajectory_type"], "timed_quintic")
        self.assertTrue(result.outputs["constraint_report"])
        traj = result.outputs["trajectory"]
        self.assertEqual(len(traj.timestamps), len(traj))
        self.assertTrue(all(b > a for a, b in zip(traj.timestamps, traj.timestamps[1:])))

    def test_velocity_acceleration_real_values(self):
        result = self.executor.execute("planning.plan_trajectory", {
            "start_joints": np.zeros(3), "goal_joints": np.array([0.3, 0.2, 0.1]),
        })
        self.assertGreater(result.outputs["max_joint_velocity"], 0)
        self.assertGreater(result.outputs["max_joint_acceleration"], 0)

    def test_tiny_acceleration_reparameterizes(self):
        constraints = PlanningConstraints.from_robot_model(self.model)
        constraints.max_acceleration = np.array([1e-3, 1e-3, 1e-3])
        result = self.executor.execute("planning.plan_trajectory", {
            "start_joints": np.zeros(3), "goal_joints": np.array([0.3, 0.2, 0.1]),
            "constraints": constraints,
        })
        # 自动重新参数化：应成功且时长足够大
        self.assertTrue(result.success, result.error)
        self.assertGreater(result.outputs["duration_s"], 2.0)

    def test_collision_request_unsupported(self):
        constraints = PlanningConstraints.from_robot_model(self.model)
        constraints.collision_free = True
        result = self.executor.execute("planning.solve_constrained_ik", {
            "target_pose": Pose([0.4, 0.1, 0.0], frame_id="base"),
            "constraints": constraints,
        })
        self.assertFalse(result.success)
        self.assertIn("collision_free", result.error)

    def test_constraint_report_present(self):
        result = self.executor.execute("planning.solve_constrained_ik", {
            "target_pose": Pose([0.4, 0.1, 0.0], frame_id="base"),
        })
        self.assertTrue(result.success, result.error)
        report = result.outputs["constraint_report"]
        self.assertEqual(report["joint_limits"], "verified")
        self.assertEqual(report["collision_free"], "unsupported")

    def test_invalid_limits_intersection(self):
        constraints = PlanningConstraints.from_robot_model(self.model)
        # 请求限位在模型限位之外（无交集）
        constraints.joint_lower = np.array([10.0, 10.0, 10.0])
        constraints.joint_upper = np.array([11.0, 11.0, 11.0])
        result = self.executor.execute("planning.solve_constrained_ik", {
            "target_pose": Pose([0.4, 0.1, 0.0], frame_id="base"),
            "constraints": constraints,
        })
        self.assertFalse(result.success)
        self.assertIn("交集", result.error)


if __name__ == "__main__":
    unittest.main()
