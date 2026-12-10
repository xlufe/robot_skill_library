"""MoveToPoseSkill 执行后独立 FK 验证专项测试。

核心约定：
- 适配器报告“执行成功”不等于到达目标；
- 不使用适配器返回的 position_error_m 默认 0；
- 不使用命令关节值或旧状态冒充执行后的实际状态；
- 只有执行后读回“可证明新鲜”的实际关节、经 FK 回代并通过容差，才允许 SUCCESS。
"""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from core import (
    ExecutionStatus, JointModel, JointType, JointVector, Pose, RobotCapabilities,
    RobotModel, RobotState, SkillResult,
)
from common.kinematics import forward_kinematics, forward_kinematics_3d
from runtime import SkillContext, SkillExecutor, SkillRegistry, MockRobotAdapter
from skills import ALL_SKILL_CLASSES
from skills.execution.skills import MoveToPoseSkill
from skills.perception.skills import build_mock_world_state


def _success(skill_id, outputs=None):
    return SkillResult(skill_id=skill_id, status=ExecutionStatus.SUCCESS,
                       outputs=outputs or {}, source="mock")


class TimestampAdapter(MockRobotAdapter):
    """确定性时间戳适配器：默认每次成功运动后推进时钟。"""

    def __init__(self, model=None, *, advance=True, cache_state=False, cache_joints=False):
        super().__init__(model)
        self._advance = advance
        self._cache_state = cache_state
        self._cache_joints = cache_joints
        self._state_ts = 100.0
        self._joint_ts = 100.0
        self._cached_state = None
        self._cached_joints = None

    def _tick(self):
        if self._advance:
            self._state_ts += 1.0
            self._joint_ts += 1.0

    def move_to_joints(self, q, timeout_s=5.0):
        result = super().move_to_joints(q, timeout_s)
        if result.success:
            self._tick()
        return result

    def move_to_pose(self, target_pose, timeout_s=5.0):
        result = super().move_to_pose(target_pose, timeout_s)
        if result.success:
            self._tick()
        return result

    def get_joint_positions(self):
        if self._cache_joints:
            if self._cached_joints is None:
                self._cached_joints = JointVector(
                    self._q.copy(), self._model.joint_names, self._joint_ts)
            return self._cached_joints
        return JointVector(self._q.copy(), self._model.joint_names, self._joint_ts)

    def get_robot_state(self):
        if self._cache_state:
            if self._cached_state is None:
                self._cached_state = RobotState(
                    joint_positions=self.get_joint_positions(),
                    timestamp=self._state_ts, source="mock")
            return self._cached_state
        return RobotState(
            joint_positions=JointVector(
                self._q.copy(), self._model.joint_names, self._joint_ts),
            timestamp=self._state_ts, source="mock")


class StuckAdapter(TimestampAdapter):
    """报告运动成功，但从不更新关节状态（时钟仍前进）。"""

    def move_to_joints(self, q, timeout_s=5.0):
        self._tick()
        return _success("adapter.move_to_joints",
                        {"joint_positions": np.asarray(q, dtype=float)})

    def move_to_pose(self, target_pose, timeout_s=5.0):
        self._tick()
        # 同时伪造一个“零误差”，验证技能不会采信适配器自报误差。
        return _success("adapter.move_to_pose", {"position_error_m": 0.0})


class IkNoApplyAdapter(TimestampAdapter):
    """IK 求解成功并返回关节解，但未把解应用到机器人状态。"""

    def move_to_pose(self, target_pose, timeout_s=5.0):
        from common.kinematics import inverse_kinematics
        solution = inverse_kinematics(target_pose, self._model, seed_q=self._q,
                                      timeout_s=timeout_s)
        if not solution.success:
            return SkillResult.failure("adapter.move_to_pose",
                                       RuntimeError(solution.reason), source="mock")
        self._tick()
        return _success("adapter.move_to_pose", {
            "joint_positions": solution.joint_positions,
            "position_error_m": solution.error_m,
        })


class StripErrorAdapter(TimestampAdapter):
    """正常执行，但适配器不返回 position_error_m。"""

    def move_to_pose(self, target_pose, timeout_s=5.0):
        result = super().move_to_pose(target_pose, timeout_s)
        if result.success:
            result.outputs.pop("position_error_m", None)
        return result


class BlindAdapter(MockRobotAdapter):
    """运动可执行，但执行后无法读取任何实际关节状态。"""

    def get_robot_state(self):
        raise RuntimeError("robot state unavailable")

    def get_joint_positions(self):
        raise RuntimeError("joint readback unavailable")


class StateChangedSameTsAdapter(TimestampAdapter):
    """RobotState 时间戳等于基线但关节值不同；关节接口不可用。"""

    def __init__(self, model=None):
        super().__init__(model, advance=False)

    def get_joint_positions(self):
        raise RuntimeError("joints unavailable")


class LateStaleStateAdapter(TimestampAdapter):
    """基线读取返回当前状态；执行后 RobotState 返回旧缓存 q2（时间戳=基线），
    get_joint_positions 返回实际新样本 q1（时间戳严格更新）。"""

    def __init__(self, model=None, stale_q=None, timestamp=100.0):
        super().__init__(model, advance=True)
        self._stale_q = np.asarray(stale_q, dtype=float)
        self._stale_ts = float(timestamp)
        self._state_reads = 0

    def get_robot_state(self):
        self._state_reads += 1
        if self._state_reads == 1:  # 基线读取
            return super().get_robot_state()
        return RobotState(
            joint_positions=JointVector(
                self._stale_q.copy(), self._model.joint_names, self._stale_ts),
            timestamp=self._stale_ts, source="mock")


class NewContainerOldJointsAdapter(TimestampAdapter):
    """RobotState 容器时间戳更新，但内部 JointVector 时间戳等于基线。"""

    def __init__(self, model=None):
        super().__init__(model, advance=False)

    def get_robot_state(self):
        return RobotState(
            joint_positions=JointVector(
                self._q.copy(), self._model.joint_names, 100.0),
            timestamp=101.0, source="mock")

    def get_joint_positions(self):
        return JointVector(self._q.copy(), self._model.joint_names, 100.0)


class RegressTimestampAdapter(TimestampAdapter):
    """执行后返回早于基线的时间戳。"""

    def __init__(self, model=None):
        super().__init__(model, advance=False)
        self._regressed = False

    def move_to_joints(self, q, timeout_s=5.0):
        result = super().move_to_joints(q, timeout_s)
        self._regressed = True
        return result

    def _timestamp(self):
        return 99.0 if self._regressed else 100.0

    def get_robot_state(self):
        ts = self._timestamp()
        return RobotState(
            joint_positions=JointVector(self._q.copy(), self._model.joint_names, ts),
            timestamp=ts, source="mock")

    def get_joint_positions(self):
        return JointVector(self._q.copy(), self._model.joint_names, self._timestamp())


class ZeroTimestampAdapter(RegressTimestampAdapter):
    """执行后返回 0.0 时间戳。"""

    def _timestamp(self):
        return 0.0 if self._regressed else 100.0


class NonFiniteTimestampAdapter(TimestampAdapter):
    """执行后 get_joint_positions 返回 NaN 时间戳。"""

    def __init__(self, model=None):
        super().__init__(model, advance=False)
        self._regressed = False

    def move_to_joints(self, q, timeout_s=5.0):
        result = super().move_to_joints(q, timeout_s)
        self._regressed = True
        return result

    def get_robot_state(self):
        raise RuntimeError("no full state")

    def get_joint_positions(self):
        if self._regressed:
            return SimpleNamespace(values=self._q.copy(), valid=True,
                                   timestamp=float("nan"))
        return JointVector(self._q.copy(), self._model.joint_names, 100.0)


class JointsOnlyFreshAdapter(TimestampAdapter):
    """完整状态不可用，但关节接口返回严格更新的新样本。"""

    def get_robot_state(self):
        raise RuntimeError("no full state")


class PermutedNamesAdapter(TimestampAdapter):
    """返回与模型相反的关节名称和对应数值（names 与 values 同步反转）。"""

    def _vector(self):
        names = tuple(reversed(self._model.joint_names))
        return JointVector(self._q[::-1].copy(), names, self._joint_ts)

    def get_joint_positions(self):
        return self._vector()

    def get_robot_state(self):
        return RobotState(joint_positions=self._vector(),
                          timestamp=self._state_ts, source="mock")


class NameFaultAdapter(TimestampAdapter):
    """执行后为指定数据源返回故障关节名称；执行前名称正常。"""

    def __init__(self, model=None, *, state_names=None, joint_names=None):
        super().__init__(model, advance=True)
        self._state_names = state_names
        self._joint_names = joint_names
        self._after_move = False

    def move_to_joints(self, q, timeout_s=5.0):
        result = super().move_to_joints(q, timeout_s)
        self._after_move = True
        return result

    def _names_for(self, source, default):
        if self._after_move:
            override = self._state_names if source == "state" else self._joint_names
            if override is not None:
                return tuple(override)
        return default

    def get_robot_state(self):
        names = self._names_for("state", tuple(self._model.joint_names))
        joint = SimpleNamespace(values=self._q.copy(), names=names,
                                timestamp=self._joint_ts, valid=True)
        return RobotState(joint_positions=joint, timestamp=self._state_ts, source="mock")

    def get_joint_positions(self):
        names = self._names_for("joint", tuple(self._model.joint_names))
        return SimpleNamespace(values=self._q.copy(), names=names,
                               timestamp=self._joint_ts, valid=True)


class EmptyNamesAdapter(TimestampAdapter):
    """按 Adapter 契约返回空 names、values 按模型关节顺序排列。"""

    def get_joint_positions(self):
        return JointVector(self._q.copy(), (), self._joint_ts)

    def get_robot_state(self):
        return RobotState(
            joint_positions=JointVector(self._q.copy(), (), self._joint_ts),
            timestamp=self._state_ts, source="mock")


class MoveToPoseVerificationBase(unittest.TestCase):
    def setUp(self):
        self.model = RobotModel.create_planar_arm()
        self.registry = SkillRegistry()
        for cls in ALL_SKILL_CLASSES:
            self.registry.register(cls())

    def make_executor(self, adapter=None, model=None):
        model = model or self.model
        adapter = adapter or MockRobotAdapter(model)
        context = SkillContext(
            robot_adapter=adapter, robot_model=model,
            world_state=build_mock_world_state(), source="mock",
        )
        return SkillExecutor(self.registry, context), adapter

    def execute(self, adapter, inputs, model=None):
        executor, _ = self.make_executor(adapter=adapter, model=model)
        return executor.execute("execution.move_to_pose", inputs)

    @staticmethod
    def serial_chain_model(supports_orientation=True):
        """二维串联链（两旋转 z 关节），可选声明末端姿态控制能力。"""
        joints = (
            JointModel(
                name="j1", joint_type=JointType.REVOLUTE, axis=np.array([0.0, 0.0, 1.0]),
                origin_position=np.zeros(3), origin_quaternion=np.array([0.0, 0.0, 0.0, 1.0]),
                lower=-np.pi, upper=np.pi, home=0.0,
            ),
            JointModel(
                name="j2", joint_type=JointType.REVOLUTE, axis=np.array([0.0, 0.0, 1.0]),
                origin_position=np.array([0.3, 0.0, 0.0]),
                origin_quaternion=np.array([0.0, 0.0, 0.0, 1.0]),
                lower=-np.pi, upper=np.pi, home=0.0,
            ),
        )
        capabilities = RobotCapabilities(
            supports_orientation_control=supports_orientation) if supports_orientation else None
        return RobotModel.create_serial_chain(
            "orientation_test_arm", joints, capabilities=capabilities)


class TestMissingAdapterErrorOutput(MoveToPoseVerificationBase):
    def test_no_position_error_output_but_fk_verification_passes(self):
        adapter = StripErrorAdapter(self.model)
        target = Pose([0.4, 0.1, 0.0])
        result = self.execute(adapter, {"target_pose": target})
        self.assertTrue(result.success, result.error)
        self.assertNotIn("position_error_m", adapter.move_to_pose(target).outputs)
        self.assertGreaterEqual(result.outputs["position_error_m"], 0.0)
        self.assertLess(result.outputs["position_error_m"],
                        result.outputs["position_tolerance_m"])
        self.assertTrue(result.outputs["execution_confirmed"])
        self.assertTrue(result.outputs["verified"])
        self.assertEqual(result.outputs["verification_status"], "passed")

    def test_no_position_error_output_and_fk_verification_fails(self):
        adapter = StuckAdapter(self.model)
        q = np.zeros(self.model.dof)
        target = forward_kinematics(q, self.model)
        shifted = Pose(target.position + np.array([0.1, 0.0, 0.0]), frame_id="base")
        result = self.execute(adapter, {"target_pose": shifted, "joint_positions": q})
        self.assertFalse(result.success)
        self.assertEqual(result.status, ExecutionStatus.VERIFICATION_FAILED)
        self.assertFalse(result.outputs["verified"])
        self.assertEqual(result.outputs["failure_stage"], "result_verification")
        self.assertAlmostEqual(result.outputs["position_error_m"], 0.1, places=6)


class TestAdapterReportsSuccessButNotAtTarget(MoveToPoseVerificationBase):
    def test_success_with_position_error_above_tolerance(self):
        adapter = StuckAdapter(self.model)
        target = Pose([0.4, 0.1, 0.0])
        result = self.execute(adapter, {"target_pose": target})
        self.assertFalse(result.success)
        self.assertEqual(result.status, ExecutionStatus.VERIFICATION_FAILED)
        self.assertGreater(result.outputs["position_error_m"],
                           result.outputs["position_tolerance_m"])
        # 适配器自报 0.0，必须被实际 FK 误差覆盖。
        self.assertGreater(result.outputs["position_error_m"], 0.1)
        self.assertEqual(result.outputs["verification_status"], "failed")

    def test_ik_solved_but_state_not_updated(self):
        adapter = IkNoApplyAdapter(self.model)
        target = Pose([0.4, 0.1, 0.0], frame_id="base")
        result = self.execute(adapter, {"target_pose": target})
        self.assertFalse(result.success)
        self.assertEqual(result.status, ExecutionStatus.VERIFICATION_FAILED)
        self.assertEqual(result.outputs["source_of_motion"], "adapter_ik")
        self.assertGreater(result.outputs["position_error_m"], 0.1)


class TestStateFreshness(MoveToPoseVerificationBase):
    def test_stale_robot_state_but_fresh_joint_reads_are_used(self):
        model = self.model
        q = np.array([0.1, 0.2, 0.3])
        target = Pose(forward_kinematics(q, model).position.copy(), frame_id="base")
        adapter = TimestampAdapter(model, cache_state=True, cache_joints=False)
        result = self.execute(adapter, {"target_pose": target, "joint_positions": q})
        self.assertTrue(result.success, result.error)
        self.assertEqual(result.outputs["evidence_source"], "get_joint_positions")
        np.testing.assert_allclose(result.outputs["actual_joint_positions"], q)
        self.assertEqual(result.outputs["joint_state_timestamp"], 101.0)

    def test_stale_state_and_stale_joints_are_rejected(self):
        model = self.model
        q = np.array([0.1, 0.2, 0.3])
        # 目标故意等于执行前的旧状态位形：若忽略新鲜度会误报 SUCCESS。
        target = Pose(forward_kinematics(np.zeros(model.dof), model).position.copy(),
                      frame_id="base")
        adapter = TimestampAdapter(model, cache_state=True, cache_joints=True)
        result = self.execute(adapter, {"target_pose": target, "joint_positions": q})
        self.assertFalse(result.success)
        self.assertEqual(result.status, ExecutionStatus.FAILED)
        self.assertEqual(result.error_code, "VALIDATION_ERROR")
        self.assertEqual(result.error_details["stage"], "result_verification")
        self.assertIn("旧缓存", result.error)
        self.assertEqual(result.error_details["baseline_joint_timestamp"], 100.0)

    def test_old_state_cannot_produce_success(self):
        model = self.model
        q = np.array([0.2, -0.1, 0.0])
        target = Pose(forward_kinematics(np.zeros(model.dof), model).position.copy(),
                      frame_id="base")  # 与旧状态位置一致
        adapter = TimestampAdapter(model, cache_state=True, cache_joints=True)
        result = self.execute(adapter, {"target_pose": target, "joint_positions": q})
        self.assertFalse(result.success)  # 目标匹配旧位姿也不能通过
        self.assertNotEqual(result.status, ExecutionStatus.SUCCESS)

    def test_fresh_state_passes_fk_verification(self):
        model = self.model
        q = np.array([0.1, 0.2, 0.3])
        target = Pose(forward_kinematics(q, model).position.copy(), frame_id="base")
        adapter = TimestampAdapter(model)
        result = self.execute(adapter, {"target_pose": target, "joint_positions": q})
        self.assertTrue(result.success, result.error)
        self.assertEqual(result.outputs["evidence_source"], "robot_state")
        self.assertEqual(result.outputs["joint_state_timestamp"], 101.0)
        self.assertTrue(result.outputs["verified"])


class TestStrictStateFreshness(MoveToPoseVerificationBase):
    def _target_for(self, q):
        return Pose(forward_kinematics(q, self.model).position.copy(), frame_id="base")

    def test_state_timestamp_equal_values_different_is_rejected(self):
        """时间戳等于基线时，即使 RobotState 关节值变化也不能证明新鲜。"""
        q = np.array([0.1, 0.2, 0.3])
        adapter = StateChangedSameTsAdapter(self.model)
        result = self.execute(adapter, {
            "target_pose": self._target_for(q), "joint_positions": q,
        })
        self.assertFalse(result.success)
        self.assertEqual(result.status, ExecutionStatus.FAILED)
        self.assertEqual(result.error_details["stage"], "result_verification")
        self.assertIn("旧缓存", result.error)

    def test_stale_state_matching_target_cannot_produce_success(self):
        """旧缓存 q2 恰好匹配目标，实际已到 q1：不得返回 SUCCESS。"""
        stale_q = np.array([0.2, -0.1, 0.0])
        actual_q = np.array([0.1, 0.2, 0.3])
        target = self._target_for(stale_q)
        adapter = LateStaleStateAdapter(self.model, stale_q)
        result = self.execute(adapter, {
            "target_pose": target, "joint_positions": actual_q,
        })
        self.assertFalse(result.success)
        self.assertNotEqual(result.status, ExecutionStatus.SUCCESS)
        self.assertEqual(result.outputs["evidence_source"], "get_joint_positions")
        self.assertFalse(result.outputs["verified"])
        self.assertEqual(result.status, ExecutionStatus.VERIFICATION_FAILED)
        self.assertGreater(result.outputs["position_error_m"],
                           result.outputs["position_tolerance_m"])

    def test_container_timestamp_newer_but_joint_timestamp_old_is_rejected(self):
        q = np.array([0.1, 0.2, 0.3])
        adapter = NewContainerOldJointsAdapter(self.model)
        result = self.execute(adapter, {
            "target_pose": self._target_for(q), "joint_positions": q,
        })
        self.assertFalse(result.success)
        self.assertEqual(result.error_details["stage"], "result_verification")
        self.assertIn("旧缓存", result.error)

    def test_both_interfaces_equal_even_if_values_differ_are_rejected(self):
        q = np.array([0.1, 0.2, 0.3])
        adapter = TimestampAdapter(self.model, advance=False)
        result = self.execute(adapter, {
            "target_pose": self._target_for(q), "joint_positions": q,
        })
        self.assertFalse(result.success)
        self.assertEqual(result.status, ExecutionStatus.FAILED)
        self.assertEqual(result.error_details["stage"], "result_verification")

    def test_timestamp_older_than_baseline_is_rejected(self):
        q = np.array([0.1, 0.2, 0.3])
        adapter = RegressTimestampAdapter(self.model)
        result = self.execute(adapter, {
            "target_pose": self._target_for(q), "joint_positions": q,
        })
        self.assertFalse(result.success)
        self.assertEqual(result.error_details["stage"], "result_verification")
        self.assertEqual(result.error_details["baseline_joint_timestamp"], 100.0)

    def test_zero_timestamp_is_rejected(self):
        q = np.array([0.1, 0.2, 0.3])
        adapter = ZeroTimestampAdapter(self.model)
        result = self.execute(adapter, {
            "target_pose": self._target_for(q), "joint_positions": q,
        })
        self.assertFalse(result.success)
        self.assertEqual(result.error_details["stage"], "result_verification")

    def test_non_finite_timestamp_is_rejected(self):
        q = np.array([0.1, 0.2, 0.3])
        adapter = NonFiniteTimestampAdapter(self.model)
        result = self.execute(adapter, {
            "target_pose": self._target_for(q), "joint_positions": q,
        })
        self.assertFalse(result.success)
        self.assertEqual(result.error_details["stage"], "result_verification")
        self.assertIn("旧缓存", result.error)

    def test_joints_only_strictly_new_passes(self):
        q = np.array([0.1, 0.2, 0.3])
        adapter = JointsOnlyFreshAdapter(self.model)
        result = self.execute(adapter, {
            "target_pose": self._target_for(q), "joint_positions": q,
        })
        self.assertTrue(result.success, result.error)
        self.assertEqual(result.outputs["evidence_source"], "get_joint_positions")
        self.assertEqual(result.outputs["joint_state_timestamp"], 101.0)
        self.assertTrue(result.outputs["verified"])

    def test_freshness_failure_never_reports_verified(self):
        q = np.array([0.1, 0.2, 0.3])
        adapter = TimestampAdapter(self.model, advance=False)
        result = self.execute(adapter, {
            "target_pose": self._target_for(q), "joint_positions": q,
        })
        self.assertFalse(result.success)
        self.assertNotEqual(result.status, ExecutionStatus.SUCCESS)
        self.assertNotIn("verified", result.outputs)


class TestJointNameContract(MoveToPoseVerificationBase):
    Q = np.array([0.1, 0.2, 0.3])

    def target_for(self, q):
        return Pose(forward_kinematics(q, self.model).position.copy(), frame_id="base")

    def run_q(self, adapter, q=None, model=None):
        q = self.Q if q is None else np.asarray(q, dtype=float)
        return self.execute(adapter, {"target_pose": self.target_for(q),
                                      "joint_positions": q}, model=model)

    def test_names_in_model_order_pass(self):
        result = self.run_q(TimestampAdapter(self.model))
        self.assertTrue(result.success, result.error)
        self.assertFalse(result.outputs["joint_order_remapped"])
        np.testing.assert_allclose(result.outputs["actual_joint_positions"], self.Q)

    def test_reversed_names_are_remapped_before_fk(self):
        result = self.run_q(PermutedNamesAdapter(self.model))
        self.assertTrue(result.success, result.error)
        self.assertTrue(result.outputs["joint_order_remapped"])
        # 重排后的关节值必须是模型顺序，而不是 Adapter 的原始顺序。
        np.testing.assert_allclose(result.outputs["actual_joint_positions"], self.Q)
        expected = forward_kinematics(self.Q, self.model)
        np.testing.assert_allclose(result.outputs["actual_pose"].position,
                                   expected.position, atol=1e-12)
        self.assertLess(result.outputs["position_error_m"], 1e-9)

    def test_wrong_order_cannot_fake_success_with_crafted_target(self):
        naive = self.Q[::-1]
        crafted_target = Pose(forward_kinematics(naive, self.model).position.copy(),
                              frame_id="base")
        result = self.execute(PermutedNamesAdapter(self.model), {
            "target_pose": crafted_target, "joint_positions": self.Q,
        })
        self.assertFalse(result.success)
        self.assertEqual(result.status, ExecutionStatus.VERIFICATION_FAILED)
        self.assertTrue(result.outputs["joint_order_remapped"])
        np.testing.assert_allclose(result.outputs["actual_joint_positions"], self.Q)
        # 若未重排直接送 FK，naive 值会匹配目标；重排后必须暴露真实误差。
        self.assertGreater(result.outputs["position_error_m"],
                           result.outputs["position_tolerance_m"])

    def assert_name_rejected(self, adapter, expected_reason):
        result = self.run_q(adapter)
        self.assertFalse(result.success)
        self.assertEqual(result.status, ExecutionStatus.FAILED)
        self.assertEqual(result.error_details["stage"], "result_verification")
        observed = result.error_details["observed"]
        self.assertEqual(len(observed), 2)
        for record in observed:
            self.assertEqual(record["rejected_reason"], expected_reason)
        return result

    def test_unknown_joint_name_rejected(self):
        result = self.assert_name_rejected(
            NameFaultAdapter(self.model,
                             state_names=("joint_1", "joint_2", "ghost"),
                             joint_names=("joint_1", "joint_2", "ghost")),
            "name_set_mismatch")
        self.assertIn("ghost", result.error_details["observed"][0]["rejected_detail"]["unknown"])

    def test_missing_joint_name_rejected(self):
        result = self.assert_name_rejected(
            NameFaultAdapter(self.model,
                             state_names=("joint_1", "joint_2", "joint_4"),
                             joint_names=("joint_1", "joint_2", "joint_4")),
            "name_set_mismatch")
        self.assertIn("joint_3", result.error_details["observed"][0]["rejected_detail"]["missing"])

    def test_duplicate_joint_name_rejected(self):
        result = self.assert_name_rejected(
            NameFaultAdapter(self.model,
                             state_names=("joint_1", "joint_1", "joint_3"),
                             joint_names=("joint_1", "joint_1", "joint_3")),
            "duplicate_names")
        self.assertIn("joint_1", result.error_details["observed"][0]["rejected_detail"]["duplicates"])

    def test_name_count_mismatch_rejected(self):
        self.assert_name_rejected(
            NameFaultAdapter(self.model,
                             state_names=("joint_1", "joint_2"),
                             joint_names=("joint_1", "joint_2")),
            "name_count_mismatch")

    def test_invalid_state_names_fall_back_to_joint_interface(self):
        adapter = NameFaultAdapter(self.model,
                                   state_names=("joint_1", "joint_1", "joint_3"))
        result = self.run_q(adapter)
        self.assertTrue(result.success, result.error)
        self.assertEqual(result.outputs["evidence_source"], "get_joint_positions")
        self.assertFalse(result.outputs["joint_order_remapped"])
        np.testing.assert_allclose(result.outputs["actual_joint_positions"], self.Q)

    def test_both_sources_invalid_names_rejected(self):
        self.assert_name_rejected(
            NameFaultAdapter(self.model,
                             state_names=("ghost_a", "ghost_b", "ghost_c"),
                             joint_names=("ghost_a", "ghost_b", "ghost_c")),
            "name_set_mismatch")

    def test_empty_names_follow_model_order_contract(self):
        result = self.run_q(EmptyNamesAdapter(self.model))
        self.assertTrue(result.success, result.error)
        self.assertFalse(result.outputs["joint_order_remapped"])
        np.testing.assert_allclose(result.outputs["actual_joint_positions"], self.Q)
        self.assertLess(result.outputs["position_error_m"], 1e-9)

    def test_model_without_joint_names_is_rejected(self):
        model = RobotModel(
            name="unnamed_planar", dof=3, joint_names=(),
            joint_lower=np.full(3, -np.pi), joint_upper=np.full(3, np.pi),
            link_lengths=np.array([0.3, 0.25, 0.15]),
            home_configuration=np.zeros(3),
        )
        result = self.execute(EmptyNamesAdapter(model), {
            "target_pose": Pose([0.5, 0.1, 0.0], frame_id="base"),
            "joint_positions": np.zeros(3),
        }, model=model)
        self.assertFalse(result.success)
        self.assertEqual(result.error_details["stage"], "result_verification")
        reasons = {record.get("rejected_reason")
                   for record in result.error_details["observed"]}
        self.assertIn("model_joint_names_missing", reasons)


class TestOrientationVerification(MoveToPoseVerificationBase):
    def test_executed_joint_target_with_orientation_error_fails(self):
        model = self.serial_chain_model()
        q = np.zeros(model.dof)
        achieved = forward_kinematics_3d(q, model).end_effector_pose
        rotated = np.array([0.0, 0.0, np.sin(np.pi / 4), np.cos(np.pi / 4)])  # Rz(90°)
        target = Pose(achieved.position, rotated, frame_id="base")
        result = self.execute(TimestampAdapter(model),
                              {"target_pose": target, "joint_positions": q}, model=model)
        self.assertFalse(result.success)
        self.assertEqual(result.status, ExecutionStatus.VERIFICATION_FAILED)
        self.assertTrue(result.outputs["orientation_checked"])
        self.assertAlmostEqual(result.outputs["orientation_error_rad"], np.pi / 2, places=6)
        self.assertGreater(result.outputs["orientation_error_rad"],
                           result.outputs["orientation_tolerance_rad"])
        self.assertEqual(result.outputs["failure_stage"], "result_verification")

    def test_position_and_orientation_within_tolerance_succeeds(self):
        model = self.serial_chain_model()
        q = np.array([0.1, 0.2])
        target = forward_kinematics_3d(q, model).end_effector_pose
        target = Pose(target.position.copy(), target.orientation.copy(), frame_id="base")
        result = self.execute(TimestampAdapter(model),
                              {"target_pose": target, "joint_positions": q}, model=model)
        self.assertTrue(result.success, result.error)
        self.assertTrue(result.outputs["orientation_checked"])
        self.assertAlmostEqual(result.outputs["position_error_m"], 0.0, places=6)
        self.assertAlmostEqual(result.outputs["orientation_error_rad"], 0.0, places=6)
        self.assertTrue(result.outputs["verified"])

    def test_position_only_model_does_not_gate_orientation(self):
        """平面模型 FK 姿态为 Rz(Σq) 且不声明姿态控制：记录误差但不据此判失败。"""
        q = np.array([0.1, 0.2, 0.3])
        achieved = forward_kinematics(q, self.model)
        target = Pose(achieved.position.copy(), frame_id="base")
        result = self.execute(TimestampAdapter(self.model),
                              {"target_pose": target, "joint_positions": q})
        self.assertTrue(result.success, result.error)
        self.assertFalse(result.outputs["orientation_checked"])
        self.assertGreater(result.outputs["orientation_error_rad"],
                           result.outputs["orientation_tolerance_rad"])
        self.assertTrue(result.outputs["verified"])


class TestOrientationNumerics(MoveToPoseVerificationBase):
    IDENTITY = np.array([0.0, 0.0, 0.0, 1.0])

    @staticmethod
    def quat_about_z(angle):
        return np.array([0.0, 0.0, np.sin(angle / 2.0), np.cos(angle / 2.0)])

    def test_tiny_orientation_error_is_not_zero(self):
        angle = 1e-8
        error = MoveToPoseSkill._orientation_error_rad(self.quat_about_z(angle), self.IDENTITY)
        self.assertGreater(error, 0.0)
        self.assertAlmostEqual(error, angle, delta=1e-14)

    def test_near_pi_orientation_error(self):
        angle = np.pi - 1e-6
        error = MoveToPoseSkill._orientation_error_rad(self.quat_about_z(angle), self.IDENTITY)
        self.assertAlmostEqual(error, angle, delta=1e-12)

    def test_quaternion_sign_equivalence(self):
        angle = np.pi - 1e-4
        q = self.quat_about_z(angle)
        self.assertAlmostEqual(
            MoveToPoseSkill._orientation_error_rad(q, self.IDENTITY),
            MoveToPoseSkill._orientation_error_rad(-q, self.IDENTITY),
            delta=1e-12,
        )

    def test_tolerance_below_actual_orientation_error_rejects(self):
        model = self.serial_chain_model()
        q = np.zeros(model.dof)
        achieved = forward_kinematics_3d(q, model).end_effector_pose
        target = Pose(achieved.position, self.quat_about_z(1e-8), frame_id="base")
        result = self.execute(TimestampAdapter(model), {
            "target_pose": target, "joint_positions": q,
            "orientation_tolerance_rad": 1e-9,
        }, model=model)
        self.assertFalse(result.success)
        self.assertEqual(result.status, ExecutionStatus.VERIFICATION_FAILED)
        self.assertGreater(result.outputs["orientation_error_rad"], 0.0)
        self.assertGreater(result.outputs["orientation_error_rad"],
                           result.outputs["orientation_tolerance_rad"])


class TestFrameCompatibility(MoveToPoseVerificationBase):
    def test_planar_base_world_alias_is_preserved(self):
        target = Pose([0.4, 0.1, 0.0], frame_id="world")
        result = self.execute(TimestampAdapter(self.model), {"target_pose": target})
        self.assertTrue(result.success, result.error)
        self.assertEqual(result.outputs["actual_pose"].frame_id, self.model.base_frame)

    def test_serial_chain_base_world_mismatch_is_rejected(self):
        model = self.serial_chain_model()
        q = np.zeros(model.dof)
        achieved = forward_kinematics_3d(q, model).end_effector_pose
        target = Pose(achieved.position.copy(), achieved.orientation.copy(),
                      frame_id="world")
        result = self.execute(TimestampAdapter(model), {
            "target_pose": target, "joint_positions": q,
        }, model=model)
        self.assertFalse(result.success)
        self.assertEqual(result.error_details["stage"], "result_verification")
        self.assertEqual(result.error_details["target_frame"], "world")
        self.assertEqual(result.error_details["actual_frame"], model.base_frame)
        self.assertTrue(result.error_details["missing_transform"])


class TestUnsupportedOrientationTargets(MoveToPoseVerificationBase):
    def test_model_without_orientation_control_rejects_non_identity_target(self):
        rotated = np.array([0.0, 0.0, np.sin(np.pi / 4), np.cos(np.pi / 4)])
        target = Pose([0.4, 0.1, 0.0], rotated, frame_id="base")
        adapter = TimestampAdapter(self.model)
        result = self.execute(adapter, {"target_pose": target})
        self.assertFalse(result.success)
        self.assertEqual(result.status, ExecutionStatus.FAILED)
        self.assertEqual(result.error_details["stage"], "input_validation")
        self.assertIn("姿态", result.error)
        # 拒绝发生在运动前：关节仍为 home。
        np.testing.assert_allclose(
            adapter.get_joint_positions().values, self.model.home_configuration)

    def test_planar_identity_target_remains_supported(self):
        target = Pose([0.4, 0.1, 0.0], frame_id="base")
        result = self.execute(TimestampAdapter(self.model), {"target_pose": target})
        self.assertTrue(result.success, result.error)

    def test_serial_chain_without_orientation_control_rejects_non_identity(self):
        model = self.serial_chain_model(supports_orientation=False)
        q = np.zeros(model.dof)
        achieved = forward_kinematics_3d(q, model).end_effector_pose
        rotated = np.array([0.0, 0.0, np.sin(np.pi / 4), np.cos(np.pi / 4)])
        target = Pose(achieved.position, rotated, frame_id="base")
        result = self.execute(TimestampAdapter(model), {
            "target_pose": target, "joint_positions": q,
        }, model=model)
        self.assertFalse(result.success)
        self.assertEqual(result.error_details["stage"], "input_validation")


class TestMissingExecutionEvidence(MoveToPoseVerificationBase):
    def test_cannot_read_post_execution_joint_state(self):
        adapter = BlindAdapter(self.model)
        target = Pose([0.4, 0.1, 0.0])
        result = self.execute(adapter, {"target_pose": target})
        self.assertFalse(result.success)
        self.assertEqual(result.status, ExecutionStatus.FAILED)
        self.assertEqual(result.error_code, "VALIDATION_ERROR")
        self.assertEqual(result.error_details["stage"], "result_verification")
        self.assertIn("实际关节", result.error)

    def test_fk_failure_is_reported_not_success(self):
        adapter = TimestampAdapter(self.model)
        target = Pose([0.4, 0.1, 0.0])
        with patch("skills.execution.skills.forward_kinematics",
                   side_effect=RuntimeError("fk boom")):
            result = self.execute(adapter, {"target_pose": target})
        self.assertFalse(result.success)
        self.assertEqual(result.status, ExecutionStatus.FAILED)
        self.assertEqual(result.error_details["stage"], "result_verification")
        self.assertIn("FK", result.error)

    def test_frame_mismatch_is_not_success(self):
        adapter = TimestampAdapter(self.model)
        target = Pose([0.7, 0.0, 0.0], frame_id="camera")
        result = self.execute(adapter, {
            "target_pose": target, "joint_positions": np.zeros(self.model.dof),
        })
        self.assertFalse(result.success)
        self.assertEqual(result.error_details["stage"], "result_verification")
        self.assertEqual(result.error_details["target_frame"], "camera")
        self.assertEqual(result.error_details["actual_frame"], self.model.base_frame)


class TestDirectJointPathVerification(MoveToPoseVerificationBase):
    def test_direct_joint_positions_still_require_fk_verification(self):
        adapter = TimestampAdapter(self.model)
        q = np.zeros(self.model.dof)
        achieved = forward_kinematics(q, self.model)
        shifted = Pose(achieved.position + np.array([0.05, 0.0, 0.0]), frame_id="base")
        result = self.execute(adapter, {"target_pose": shifted, "joint_positions": q})
        self.assertFalse(result.success)
        self.assertEqual(result.status, ExecutionStatus.VERIFICATION_FAILED)
        np.testing.assert_allclose(result.outputs["actual_joint_positions"], q)
        np.testing.assert_allclose(result.outputs["actual_pose"].position, achieved.position)
        self.assertAlmostEqual(result.outputs["position_error_m"], 0.05, places=6)

    def test_motion_execution_failure_is_distinguished(self):
        class MotionFailingAdapter(TimestampAdapter):
            def move_to_joints(self, q, timeout_s=5.0):
                return SkillResult.failure(
                    "adapter.move_to_joints", RuntimeError("motion failed"), source="mock")

        adapter = MotionFailingAdapter(self.model)
        executar, _ = self.make_executor(adapter=adapter)
        # 关节解在限位内，确保能到达适配器；由适配器报告运动失败。
        result = executar.execute("execution.move_to_pose", {
            "target_pose": Pose([0.4, 0.1, 0.0]),
            "joint_positions": np.zeros(self.model.dof),
        })
        self.assertFalse(result.success)
        self.assertEqual(result.error_details["stage"], "motion_execution")


class TestMetadataConsistency(MoveToPoseVerificationBase):
    def test_runtime_outputs_match_declared_metadata(self):
        adapter = TimestampAdapter(self.model)
        target = Pose([0.4, 0.1, 0.0])
        result = self.execute(adapter, {"target_pose": target})
        self.assertTrue(result.success, result.error)
        declared = set(self.registry.get("execution.move_to_pose").metadata.outputs)
        self.assertEqual(set(result.outputs), declared)

    def test_verification_failure_keeps_declared_outputs(self):
        adapter = StuckAdapter(self.model)
        result = self.execute(adapter, {"target_pose": Pose([0.4, 0.1, 0.0])})
        self.assertFalse(result.success)
        declared = set(self.registry.get("execution.move_to_pose").metadata.outputs)
        self.assertEqual(set(result.outputs), declared)


if __name__ == "__main__":
    unittest.main()
