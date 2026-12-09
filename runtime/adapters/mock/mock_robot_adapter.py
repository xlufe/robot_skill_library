"""runtime.adapters.mock.mock_robot_adapter — 无硬件验证用的 Mock 适配器。

所有结果 source 恒为 "mock"，严禁标记为真实硬件验证。

本适配器维护明确的 Mock 场景状态：
- 物体初始位置与抓取/释放状态
- 夹爪与物体的附着关系
- 机械臂移动时被持有物体位置同步更新
- 释放时物体落到实际位置

这是状态模拟，不是物理仿真：不做碰撞、重力、动力学计算。
"""
from __future__ import annotations

import time
from typing import Any

import numpy as np

from common.kinematics import inverse_kinematics, forward_kinematics
from core.exceptions import RobotAdapterError
from core.skill_result import ExecutionStatus, SkillResult
from core.states import GripperState, RobotState, ObjectState
from core.types import JointVector, Pose, RobotModel, Trajectory

from runtime.interfaces import RobotAdapter

GRASP_DISTANCE_TOLERANCE = 0.05  # Mock 抓取允许末端与物体的最大距离（米）


class MockRobotAdapter(RobotAdapter):
    """内存态模拟机械臂 + Mock 场景物体状态管理。

    时间戳契约：``JointVector.timestamp`` 表示关节样本被采集/更新的时刻，
    不是读取请求的时刻。重复读取同一状态返回同一时间戳；只有关节状态真正
    更新（运动/reset）才推进该时间戳。夹爪等非关节状态只推进 RobotState
    容器时间戳，不推进关节样本时间戳。

    关节名称契约：返回的 ``JointVector.names`` 恒等于 ``RobotModel.joint_names``，
    values 按该顺序排列。
    """

    def __init__(self, robot_model: RobotModel | None = None) -> None:
        self._model = robot_model or RobotModel.create_planar_arm()
        self._q = self._model.home_configuration.copy()
        self._qd = np.zeros(self._model.dof)
        self._gripper = GripperState()
        self._stopped = False
        # 样本时间戳：表示关节/状态“被更新”的时刻，而不是每次读取的请求时间。
        # 读取旧状态必须返回同一时间戳，供上层判断数据新鲜度。
        self._joint_sample_ts = time.time()
        self._state_sample_ts = time.time()
        # 物体状态表：object_id -> ObjectState（深拷贝，避免外部篡改）
        self._objects: dict[str, ObjectState] = {}
        self._initial_objects: dict[str, ObjectState] = {}  # 初始场景快照，reset 用
        # 被持有物体相对末端的抓取偏移（米），用于移动时同步位置
        self._attached_tf: tuple[np.ndarray, np.ndarray] | None = None

    @property
    def source(self) -> str:
        return "mock"

    @property
    def robot_model(self) -> RobotModel:
        return self._model

    def _guard(self) -> None:
        if self._stopped:
            raise RobotAdapterError("机器人处于急停状态")

    @staticmethod
    def _next_sample_time(current: float) -> float:
        """保证样本时间戳严格递增，避免 Windows 粗时钟把两次更新压成同一值。"""
        now = time.time()
        return now if now > current else current + 1e-6

    def _mark_joint_sample(self) -> None:
        """关节状态发生更新：同时刷新关节样本与容器样本时间戳。"""
        self._joint_sample_ts = self._next_sample_time(self._joint_sample_ts)
        self._state_sample_ts = self._next_sample_time(self._state_sample_ts)

    def _mark_state_sample(self) -> None:
        """非关节状态（夹爪/急停等）发生更新：只刷新容器样本时间戳。"""
        self._state_sample_ts = self._next_sample_time(self._state_sample_ts)

    # ---------- 场景状态管理 ----------
    def set_objects(self, objects: dict[str, ObjectState]) -> None:
        """设置 Mock 场景物体并记录初始快照（场景初始化接口）。"""
        self._objects = dict(objects)
        self._initial_objects = {oid: self._clone_object(o) for oid, o in objects.items()}

    @staticmethod
    def _clone_object(obj: ObjectState) -> ObjectState:
        from core.types import Pose
        return ObjectState(
            obj.object_id,
            Pose(obj.pose.position.copy(), obj.pose.orientation.copy(),
                 obj.pose.frame_id, obj.pose.timestamp, obj.pose.valid),
            obj.dimensions.copy(), obj.semantic_label, obj.source,
            obj.confidence, obj.valid,
        )

    def add_object(self, obj: ObjectState) -> None:
        self._objects[obj.object_id] = obj

    def set_object_pose(self, object_id: str, pose: Pose) -> None:
        """场景初始化接口：显式设置物体位姿（仅用于测试/场景准备，非技能执行）。"""
        obj = self._objects.get(object_id)
        if obj is None:
            raise RobotAdapterError("物体不存在", object_id=object_id)
        if self._gripper.is_gripping and self._gripper.object_id == object_id:
            raise RobotAdapterError("物体被持有时不允许场景初始化设置位姿", object_id=object_id)
        obj.pose = Pose(pose.position.copy(), pose.orientation.copy(),
                        pose.frame_id, pose.timestamp, pose.valid)

    def get_object(self, object_id: str) -> ObjectState | None:
        return self._objects.get(object_id)

    def get_object_pose(self, object_id: str) -> Pose | None:
        obj = self._objects.get(object_id)
        return obj.pose if obj else None

    def list_objects(self) -> list[str]:
        return sorted(self._objects.keys())

    def _sync_attached_object(self) -> None:
        """机械臂移动后，用附着变换 T_world_object = T_world_ee @ T_ee_object 更新物体位姿。"""
        held = self._gripper.object_id
        if not held or self._attached_tf is None:
            return
        obj = self._objects.get(held)
        if obj is None:
            return
        from core.types import quat_multiply
        ee = self.get_end_effector_pose()
        # 位置：先旋转附着偏移，再叠加末端位置
        from core.types import quat_to_rotmat
        pos = ee.position + quat_to_rotmat(ee.orientation) @ self._attached_tf[0]
        # 姿态：末端四元数 ⊗ 附着相对四元数
        ori = quat_multiply(ee.orientation, self._attached_tf[1])
        obj.pose = Pose(
            pos, ori, frame_id=ee.frame_id,
            timestamp=time.time(), valid=True,
        )

    # ---------- 状态读取 ----------
    def get_joint_positions(self) -> JointVector:
        # 时间戳是样本更新时刻；重复读取同一状态返回同一时间戳。
        return JointVector(self._q.copy(), self._model.joint_names, self._joint_sample_ts)

    def get_joint_velocities(self) -> JointVector:
        return JointVector(self._qd.copy(), self._model.joint_names, self._state_sample_ts)

    def get_end_effector_pose(self) -> Pose:
        return forward_kinematics(self._q, self._model)

    def get_robot_state(self) -> RobotState:
        return RobotState(
            joint_positions=self.get_joint_positions(),
            joint_velocities=self.get_joint_velocities(),
            end_effector_pose=self.get_end_effector_pose(),
            gripper=self._gripper,
            timestamp=self._state_sample_ts,
            source=self.source,
        )

    # ---------- 运动 ----------
    def move_to_joints(self, q: Any, timeout_s: float = 5.0) -> SkillResult:
        start = time.perf_counter()
        try:
            self._guard()
            target = np.asarray(q, dtype=float)
            if target.shape != (self._model.dof,):
                raise RobotAdapterError("关节向量长度不匹配", expected=self._model.dof, actual=target.shape)
            if not self._model.within_limits(target):
                raise RobotAdapterError("目标关节超出限位")
            self._q = target.copy()
            self._qd = np.zeros(self._model.dof)
            self._sync_attached_object()
            self._mark_joint_sample()
            return SkillResult(
                skill_id="adapter.move_to_joints", status=ExecutionStatus.SUCCESS,
                outputs={"joint_positions": self._q.copy()},
                execution_time_ms=(time.perf_counter() - start) * 1000,
                source=self.source,
            )
        except Exception as exc:
            result = SkillResult.failure("adapter.move_to_joints", exc, source=self.source)
            result.execution_time_ms = (time.perf_counter() - start) * 1000
            return result

    def move_to_pose(self, target_pose: Pose, timeout_s: float = 5.0) -> SkillResult:
        start = time.perf_counter()
        try:
            self._guard()
            result = inverse_kinematics(target_pose, self._model, seed_q=self._q, timeout_s=timeout_s)
            if not result.success:
                raise RobotAdapterError(f"目标位姿不可达: {result.status} - {result.reason}")
            self._q = result.joint_positions
            self._qd = np.zeros(self._model.dof)
            self._sync_attached_object()
            self._mark_joint_sample()
            return SkillResult(
                skill_id="adapter.move_to_pose", status=ExecutionStatus.SUCCESS,
                outputs={"joint_positions": self._q.copy(), "position_error_m": result.error_m},
                execution_time_ms=(time.perf_counter() - start) * 1000,
                source=self.source,
            )
        except Exception as exc:
            res = SkillResult.failure("adapter.move_to_pose", exc, source=self.source)
            res.execution_time_ms = (time.perf_counter() - start) * 1000
            return res

    def execute_trajectory(self, trajectory: Trajectory) -> SkillResult:
        start = time.perf_counter()
        try:
            self._guard()
            for i, point in enumerate(trajectory.points):
                if trajectory.kind == "joint":
                    arr = np.asarray(point.values if hasattr(point, "values") else point, dtype=float)
                    res = self.move_to_joints(arr)
                elif trajectory.kind == "cartesian":
                    res = self.move_to_pose(point)
                else:
                    raise RobotAdapterError("未知轨迹类型")
                if not res.success:
                    raise RobotAdapterError("轨迹执行失败", step=i, detail=res.error)
            return SkillResult(
                skill_id="adapter.execute_trajectory", status=ExecutionStatus.SUCCESS,
                outputs={"steps": len(trajectory)},
                execution_time_ms=(time.perf_counter() - start) * 1000,
                source=self.source,
            )
        except Exception as exc:
            res = SkillResult.failure("adapter.execute_trajectory", exc, source=self.source)
            res.execution_time_ms = (time.perf_counter() - start) * 1000
            return res

    # ---------- 夹爪与物体附着 ----------
    def open_gripper(self) -> SkillResult:
        """张开夹爪：仅释放物体，物体位姿停留在当前运动结果处。

        释放位置由 T_world_object = T_world_ee @ T_ee_object 推导，
        不接受任何目标坐标参数，禁止物体瞬移。
        """
        start = time.perf_counter()
        try:
            self._guard()
            released = self._gripper.object_id if self._gripper.is_gripping else None
            # 释放前最后一次同步：物体位置 = 当前末端位姿 + 附着变换
            self._sync_attached_object()
            rp = self.get_object_pose(released) if released else None
            released_pose = Pose(rp.position.copy(), rp.orientation.copy(),
                                 rp.frame_id, rp.timestamp, rp.valid) if rp else None
            self._gripper = GripperState(open_amount=1.0, is_gripping=False, object_id=None)
            self._attached_tf = None
            self._mark_state_sample()
            return SkillResult(
                skill_id="adapter.open_gripper", status=ExecutionStatus.SUCCESS,
                outputs={"open_amount": 1.0, "released_object_id": released,
                         "released_pose": released_pose},
                execution_time_ms=(time.perf_counter() - start) * 1000, source=self.source,
            )
        except Exception as exc:
            return SkillResult.failure("adapter.open_gripper", exc, source=self.source)

    def close_gripper(self, object_id: str | None = None) -> SkillResult:
        """闭合夹爪：仅当物体存在且末端在抓取距离内才视为成功。"""
        start = time.perf_counter()
        try:
            self._guard()
            if self._gripper.is_gripping:
                raise RobotAdapterError("夹爪已持有其他物体", held=self._gripper.object_id)
            if not object_id:
                # 允许无目标闭合（空抓），不视为抓取成功
                self._gripper = GripperState(open_amount=0.0, is_gripping=False, object_id=None)
                self._mark_state_sample()
                return SkillResult(
                    skill_id="adapter.close_gripper", status=ExecutionStatus.SUCCESS,
                    outputs={"object_id": None, "is_gripping": False, "grasp": False},
                    execution_time_ms=(time.perf_counter() - start) * 1000, source=self.source,
                )
            obj = self._objects.get(object_id)
            if obj is None:
                raise RobotAdapterError("目标物体不存在", object_id=object_id)
            ee = self.get_end_effector_pose()
            distance = float(np.linalg.norm(ee.position - obj.pose.position))
            if distance > GRASP_DISTANCE_TOLERANCE:
                raise RobotAdapterError(
                    "末端未到达物体附近，抓取失败",
                    object_id=object_id, distance_m=distance,
                    tolerance_m=GRASP_DISTANCE_TOLERANCE,
                )
            # 记录闭环附着变换：T_ee_object = T_world_ee⁻¹ @ T_world_object
            from core.types import quat_conjugate, quat_multiply, quat_to_rotmat
            R_ee = quat_to_rotmat(ee.orientation)
            rel_pos = R_ee.T @ (obj.pose.position - ee.position)
            rel_ori = quat_multiply(quat_conjugate(ee.orientation), obj.pose.orientation)
            self._attached_tf = (rel_pos, rel_ori)
            self._gripper = GripperState(open_amount=0.0, is_gripping=True, object_id=object_id)
            self._mark_state_sample()
            return SkillResult(
                skill_id="adapter.close_gripper", status=ExecutionStatus.SUCCESS,
                outputs={"object_id": object_id, "is_gripping": True, "grasp": True,
                         "distance_m": distance},
                execution_time_ms=(time.perf_counter() - start) * 1000, source=self.source,
            )
        except Exception as exc:
            return SkillResult.failure("adapter.close_gripper", exc, source=self.source)

    def emergency_stop(self) -> SkillResult:
        self._stopped = True
        self._qd = np.zeros(self._model.dof)
        self._mark_state_sample()
        return SkillResult(skill_id="adapter.emergency_stop", status=ExecutionStatus.SUCCESS,
                           outputs={"stopped": True}, source=self.source)

    def reset(self) -> None:
        """恢复明确的初始场景状态：关节、夹爪、物体位置全部复位。"""
        self._stopped = False
        self._q = self._model.home_configuration.copy()
        self._qd = np.zeros(self._model.dof)
        self._gripper = GripperState()
        self._attached_tf = None
        self._objects = {oid: self._clone_object(o)
                         for oid, o in self._initial_objects.items()}
        self._mark_joint_sample()
