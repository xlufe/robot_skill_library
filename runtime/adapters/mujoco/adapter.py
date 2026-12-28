"""runtime.adapters.mujoco.adapter — MuJoCo 仿真机器人适配器。

实现统一 RobotAdapter 接口，所有结果来源固定为 ``simulation``：
- 机器人：按 RobotModel 生成的平面三/多连杆臂，位置执行器驱动，真实物理步进；
- 物体：带 free joint 的刚体方块，受重力与桌面接触约束；
- 抓取：MuJoCo weld 等式约束（简化抓取，不模拟接触摩擦/夹持力）；
- 相机：提供 overview / top / wrist 三个 MuJoCo 相机，支持离屏渲染与 PNG 截图；
- 边界：仅支持 planar_revolute 的 XY 平面运动，不支持垂直升降、力控与碰撞检测；
  相机画面尚未接入视觉感知技能。不能把本适配器的结果标记为真实硬件验证。
"""
from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import numpy as np

try:  # MuJoCo 为可选依赖，缺失时不影响核心库导入
    import mujoco
except Exception as exc:  # pragma: no cover - 取决于宿主环境
    mujoco = None  # type: ignore[assignment]
    _MUJOCO_IMPORT_ERROR: Exception | None = exc
else:
    _MUJOCO_IMPORT_ERROR = None

from core import (
    RobotModel, Pose, JointVector, RobotState, GripperState, ObjectState,
    WorldState, Trajectory, rotmat_to_quat,
)
from core.exceptions import RobotAdapterError, ConfigurationError
from core.skill_result import ExecutionStatus, SkillResult
from common.kinematics import forward_kinematics, inverse_kinematics
from runtime.interfaces import RobotAdapter

from .scene import (
    DEFAULT_SCENE_OBJECTS, DEFAULT_TIMESTEP, SceneObjectSpec, build_scene_xml,
)

GRASP_DISTANCE_TOLERANCE = 0.05  # 米，与 Mock 适配器一致
DEFAULT_MAX_JOINT_SPEED = 1.5    # rad/s，缺省模型速度上限
JOINT_MOTION_TOLERANCE = 1e-3    # rad，执行后验收阈值


def _quintic(u: float) -> float:
    u = min(1.0, max(0.0, float(u)))
    return 10.0 * u**3 - 15.0 * u**4 + 6.0 * u**5


class MuJoCoAdapter(RobotAdapter):
    """MuJoCo 平面机械臂 + 方块场景适配器。"""

    def __init__(
        self,
        robot_model: RobotModel | None = None,
        objects: Any = None,
        *,
        timestep: float = DEFAULT_TIMESTEP,
    ) -> None:
        if mujoco is None:
            raise RobotAdapterError(f"MuJoCo 不可用，无法创建仿真适配器: {_MUJOCO_IMPORT_ERROR}")
        self._model = robot_model or RobotModel.create_planar_arm()
        self._timestep = float(timestep)

        self._specs = self._resolve_specs(objects)
        xml = build_scene_xml(self._model, self._specs, timestep=self._timestep)
        try:
            self._mj_model = mujoco.MjModel.from_xml_string(xml)
        except Exception as exc:  # noqa: BLE001 - 转换为库统一异常
            raise ConfigurationError(
                "MuJoCo 场景编译失败", reason=str(exc),
            ) from exc
        self._data = mujoco.MjData(self._mj_model)

        self._joint_qpos: list[int] = []
        self._joint_dof: list[int] = []
        for name in self._model.joint_names:
            jid = mujoco.mj_name2id(self._mj_model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if jid < 0:
                raise ConfigurationError("MuJoCo 模型缺少关节", joint=name)
            self._joint_qpos.append(int(self._mj_model.jnt_qposadr[jid]))
            self._joint_dof.append(int(self._mj_model.jnt_dofadr[jid]))

        self._ee_site_id = mujoco.mj_name2id(
            self._mj_model, mujoco.mjtObj.mjOBJ_SITE, "ee")
        if self._ee_site_id < 0:
            raise ConfigurationError("MuJoCo 模型缺少末端 site 'ee'")
        self._last_link_id = mujoco.mj_name2id(
            self._mj_model, mujoco.mjtObj.mjOBJ_BODY, f"link{self._model.dof}")
        if self._last_link_id < 0:
            raise ConfigurationError("MuJoCo 模型缺少末连杆 body")

        self._object_body: dict[str, int] = {}
        self._object_geom: dict[str, int] = {}
        self._object_weld: dict[str, int] = {}
        self._object_free_qpos: dict[str, int] = {}
        self._object_free_dof: dict[str, int] = {}
        self._object_meta: dict[str, dict[str, Any]] = {}
        for spec in self._specs:
            oid = spec.object_id
            body_id = mujoco.mj_name2id(self._mj_model, mujoco.mjtObj.mjOBJ_BODY, oid)
            geom_id = mujoco.mj_name2id(
                self._mj_model, mujoco.mjtObj.mjOBJ_GEOM, f"{oid}_geom")
            weld_id = mujoco.mj_name2id(
                self._mj_model, mujoco.mjtObj.mjOBJ_EQUALITY, f"weld_{oid}")
            free_id = mujoco.mj_name2id(
                self._mj_model, mujoco.mjtObj.mjOBJ_JOINT, f"{oid}_free")
            if min(body_id, geom_id, weld_id, free_id) < 0:
                raise ConfigurationError("MuJoCo 物体资源缺失", object_id=oid)
            self._object_body[oid] = int(body_id)
            self._object_geom[oid] = int(geom_id)
            self._object_weld[oid] = int(weld_id)
            self._object_free_qpos[oid] = int(self._mj_model.jnt_qposadr[free_id])
            self._object_free_dof[oid] = int(self._mj_model.jnt_dofadr[free_id])
            self._object_meta[oid] = {
                "dimensions": np.asarray(spec.dimensions, dtype=float).copy(),
                "semantic_label": spec.semantic_label,
            }
        self._active_ids = sorted(self._object_meta)
        self._initial_poses = {
            spec.object_id: Pose(
                np.asarray(spec.position, dtype=float).copy(),
                np.array([0.0, 0.0, 0.0, 1.0]), frame_id="base",
            )
            for spec in self._specs
        }
        self._write_initial_scene()

        self._stopped = False
        self._gripper = GripperState()
        self._attached_object_id: str | None = None
        self._joint_sample_ts = time.time()
        self._state_sample_ts = time.time()
        self._renderer = None
        self._renderer_size: tuple[int, int] | None = None

    # ---------- 构造辅助 ----------
    @staticmethod
    def _resolve_specs(objects: Any) -> tuple[SceneObjectSpec, ...]:
        if objects is None:
            return DEFAULT_SCENE_OBJECTS
        if isinstance(objects, dict):
            specs = []
            for oid, obj in objects.items():
                if isinstance(obj, ObjectState):
                    specs.append(SceneObjectSpec(
                        object_id=oid,
                        position=tuple(float(v) for v in obj.pose.position),
                        dimensions=tuple(float(v) for v in obj.dimensions),
                        semantic_label=obj.semantic_label,
                    ))
                elif isinstance(obj, SceneObjectSpec):
                    specs.append(obj)
                else:
                    raise ConfigurationError(
                        "MuJoCo 初始化物体必须为 ObjectState 或 SceneObjectSpec",
                        object_id=oid, actual_type=type(obj).__name__)
            return tuple(specs) if specs else DEFAULT_SCENE_OBJECTS
        raise ConfigurationError("objects 参数必须为 dict 或 None")

    def _write_initial_scene(self) -> None:
        for oid in self._active_ids:
            self._write_object_pose(oid, self._initial_poses[oid])
        mujoco.mj_forward(self._mj_model, self._data)

    # ---------- 基础属性 ----------
    @property
    def source(self) -> str:
        return "simulation"

    @property
    def robot_model(self) -> RobotModel:
        return self._model

    @property
    def timestep(self) -> float:
        return self._timestep

    @property
    def sim_time(self) -> float:
        return float(self._data.time)

    @property
    def mj_model(self):
        """底层 MuJoCo MjModel（只读调试用途）。"""
        return self._mj_model

    @property
    def mj_data(self):
        """底层 MuJoCo MjData（只读调试用途）。"""
        return self._data

    def _guard(self) -> None:
        if self._stopped:
            raise RobotAdapterError("机器人处于急停状态")

    @staticmethod
    def _next_sample_time(current: float) -> float:
        now = time.time()
        return now if now > current else current + 1e-6

    def _mark_joint_sample(self) -> None:
        self._joint_sample_ts = self._next_sample_time(self._joint_sample_ts)
        self._state_sample_ts = self._next_sample_time(self._state_sample_ts)

    def _mark_state_sample(self) -> None:
        self._state_sample_ts = self._next_sample_time(self._state_sample_ts)

    # ---------- 关节读取与物理步进 ----------
    def _current_q(self) -> np.ndarray:
        return np.array([self._data.qpos[a] for a in self._joint_qpos], dtype=float)

    def _current_qd(self) -> np.ndarray:
        return np.array([self._data.qvel[a] for a in self._joint_dof], dtype=float)

    @staticmethod
    def _quintic(u: float) -> float:
        return _quintic(u)

    def _simulate_joint_motion(
        self, start: np.ndarray, goal: np.ndarray, duration_s: float,
    ) -> tuple[np.ndarray, float]:
        """在仿真时间内用五次多项式插值到目标关节，并保持直到稳定。"""
        steps = max(1, int(math.ceil(max(duration_s, self._timestep) / self._timestep)))
        for i in range(1, steps + 1):
            s = _quintic(i / steps)
            self._data.ctrl[:] = start + (goal - start) * s
            mujoco.mj_step(self._mj_model, self._data)
        self._data.ctrl[:] = goal
        settle_steps = max(20, int(round(1.0 / self._timestep)))
        err = float("inf")
        for _ in range(settle_steps):
            mujoco.mj_step(self._mj_model, self._data)
            actual = self._current_q()
            err = float(np.max(np.abs(actual - goal)))
            vel = float(np.max(np.abs(self._current_qd())))
            if err <= 2e-4 and vel <= 5e-4:
                break
        return self._current_q(), err

    def _motion_duration(self, start: np.ndarray, goal: np.ndarray,
                         timeout_s: float | None = None) -> float:
        velocity = self._model.max_velocity
        if velocity is None or len(velocity) != self._model.dof:
            max_speed = DEFAULT_MAX_JOINT_SPEED
        else:
            max_speed = max(float(np.min(velocity)), 1e-6)
        delta = float(np.max(np.abs(goal - start))) if len(goal) else 0.0
        duration = max(0.15, delta / max_speed)
        if timeout_s is not None:
            if not np.isfinite(timeout_s) or timeout_s <= 0:
                raise RobotAdapterError("timeout_s 必须为正有限值")
            duration = min(duration, float(timeout_s))
        return duration

    # ---------- 物体状态 ----------
    @staticmethod
    def _pose_xyzw_to_wxyz(orientation: np.ndarray) -> np.ndarray:
        q = np.asarray(orientation, dtype=float)
        return np.array([q[3], q[0], q[1], q[2]], dtype=float)

    @staticmethod
    def _quat_wxyz_to_xyzw(q: np.ndarray) -> np.ndarray:
        arr = np.asarray(q, dtype=float)
        return np.array([arr[1], arr[2], arr[3], arr[0]], dtype=float)

    def _write_object_pose(self, oid: str, pose: Pose) -> None:
        adr = self._object_free_qpos[oid]
        self._data.qpos[adr:adr + 3] = np.asarray(pose.position, dtype=float)
        self._data.qpos[adr + 3:adr + 7] = self._pose_xyzw_to_wxyz(
            pose.orientation / np.linalg.norm(pose.orientation))
        dof = self._object_free_dof[oid]
        self._data.qvel[dof:dof + 6] = 0.0

    def _read_object_pose(self, oid: str) -> Pose:
        body = self._object_body[oid]
        position = np.array(self._data.xpos[body], dtype=float)
        orientation = self._quat_wxyz_to_xyzw(self._data.xquat[body])
        return Pose(position, orientation, frame_id="base",
                    timestamp=time.time(), valid=True)

    def set_objects(self, objects: dict[str, ObjectState]) -> None:
        """同步外部世界状态到仿真初始场景（仅支持已在场景中的物体）。"""
        if not isinstance(objects, dict) or not objects:
            raise RobotAdapterError("set_objects 需要非空物体字典")
        if self._gripper.is_gripping:
            raise RobotAdapterError("夹持物体时不允许重新设置场景物体")
        unknown = sorted(set(objects) - set(self._object_meta))
        if unknown:
            raise RobotAdapterError("MuJoCo 场景不支持物体", object_ids=unknown)
        active_ids = sorted(objects)
        for oid, obj in objects.items():
            if not isinstance(obj, ObjectState):
                raise RobotAdapterError("set_objects 值必须为 ObjectState", object_id=oid)
            dims = np.asarray(obj.dimensions, dtype=float)
            self._object_meta[oid] = {
                "dimensions": dims.copy(),
                "semantic_label": obj.semantic_label,
            }
            geom = self._object_geom[oid]
            self._mj_model.geom_size[geom] = dims / 2.0
            pose = Pose(obj.pose.position.copy(), obj.pose.orientation.copy(),
                        frame_id="base", timestamp=obj.pose.timestamp, valid=True)
            self._initial_poses[oid] = pose
            self._write_object_pose(oid, pose)
        self._active_ids = active_ids
        for oid in self._active_ids:
            self._data.eq_active[self._object_weld[oid]] = 0
        self._attached_object_id = None
        mujoco.mj_forward(self._mj_model, self._data)

    def set_object_pose(self, object_id: str, pose: Pose) -> None:
        """场景初始化接口：显式设置物体当前位姿（非技能执行）。"""
        if object_id not in self._object_meta:
            raise RobotAdapterError("物体不存在", object_id=object_id)
        if self._gripper.is_gripping and self._gripper.object_id == object_id:
            raise RobotAdapterError("物体被持有时不允许设置位姿", object_id=object_id)
        if not isinstance(pose, Pose) or not pose.valid:
            raise RobotAdapterError("pose 必须为有效 Pose")
        self._write_object_pose(object_id, pose)
        mujoco.mj_forward(self._mj_model, self._data)
        self._mark_state_sample()

    def get_object(self, object_id: str) -> ObjectState | None:
        if object_id not in self._active_ids:
            return None
        meta = self._object_meta[object_id]
        return ObjectState(
            object_id=object_id,
            pose=self._read_object_pose(object_id),
            dimensions=meta["dimensions"].copy(),
            semantic_label=meta["semantic_label"],
            source="simulation",
        )

    def get_object_pose(self, object_id: str) -> Pose | None:
        if object_id not in self._active_ids:
            return None
        return self._read_object_pose(object_id)

    def list_objects(self) -> list[str]:
        return list(self._active_ids)

    def build_world_state(self) -> WorldState:
        objects = {oid: self.get_object(oid) for oid in self._active_ids}
        return WorldState(
            robot_state=self.get_robot_state(),
            objects=objects,
            timestamp=time.time(),
            source="simulation",
        )

    # ---------- 状态读取 ----------
    def get_joint_positions(self) -> JointVector:
        return JointVector(self._current_q(), tuple(self._model.joint_names),
                           self._joint_sample_ts)

    def get_joint_velocities(self) -> JointVector:
        return JointVector(self._current_qd(), tuple(self._model.joint_names),
                           self._state_sample_ts)

    def get_end_effector_pose(self) -> Pose:
        position = np.array(self._data.site_xpos[self._ee_site_id], dtype=float)
        rotation = np.array(
            self._data.site_xmat[self._ee_site_id], dtype=float).reshape(3, 3)
        orientation = rotmat_to_quat(rotation)
        return Pose(position, orientation, frame_id="base",
                    timestamp=self._state_sample_ts, valid=True)

    def get_robot_state(self) -> RobotState:
        return RobotState(
            joint_positions=self.get_joint_positions(),
            joint_velocities=self.get_joint_velocities(),
            end_effector_pose=self.get_end_effector_pose(),
            gripper=GripperState(open_amount=self._gripper.open_amount,
                                 is_gripping=self._gripper.is_gripping,
                                 object_id=self._gripper.object_id),
            timestamp=self._state_sample_ts,
            source="simulation",
        )

    # ---------- 运动 ----------
    def move_to_joints(self, q: Any, timeout_s: float = 5.0) -> SkillResult:
        start = time.perf_counter()
        try:
            self._guard()
            target = np.asarray(q, dtype=float)
            if target.shape != (self._model.dof,):
                raise RobotAdapterError(
                    "关节向量长度不匹配", expected=self._model.dof, actual=target.shape)
            if not np.all(np.isfinite(target)):
                raise RobotAdapterError("目标关节必须为有限值")
            if not self._model.within_limits(target):
                raise RobotAdapterError("目标关节超出限位")
            current = self._current_q()
            duration = self._motion_duration(current, target, timeout_s)
            actual, error = self._simulate_joint_motion(current, target, duration)
            if not np.all(np.isfinite(actual)) or error > JOINT_MOTION_TOLERANCE:
                raise RobotAdapterError(
                    "仿真运动未到达目标关节", max_joint_error=error,
                    tolerance=JOINT_MOTION_TOLERANCE)
            self._mark_joint_sample()
            return SkillResult(
                skill_id="adapter.move_to_joints", status=ExecutionStatus.SUCCESS,
                outputs={"joint_positions": actual.copy(),
                         "position_error": float(error)},
                execution_time_ms=(time.perf_counter() - start) * 1000,
                source=self.source,
            )
        except Exception as exc:  # noqa: BLE001
            result = SkillResult.failure("adapter.move_to_joints", exc, source=self.source)
            result.execution_time_ms = (time.perf_counter() - start) * 1000
            return result

    def move_to_pose(self, target_pose: Pose, timeout_s: float = 5.0) -> SkillResult:
        start = time.perf_counter()
        try:
            self._guard()
            solution = inverse_kinematics(
                target_pose, self._model, seed_q=self._current_q(), timeout_s=timeout_s)
            if not solution.success:
                raise RobotAdapterError(
                    f"目标位姿不可达: {solution.status} - {solution.reason}")
            result = self.move_to_joints(solution.joint_positions, timeout_s)
            if not result.success:
                raise RobotAdapterError("IK 目标执行失败", detail=result.error)
            outputs = dict(result.outputs)
            outputs["position_error_m"] = float(solution.error_m)
            return SkillResult(
                skill_id="adapter.move_to_pose", status=ExecutionStatus.SUCCESS,
                outputs=outputs,
                execution_time_ms=(time.perf_counter() - start) * 1000,
                source=self.source,
            )
        except Exception as exc:  # noqa: BLE001
            res = SkillResult.failure("adapter.move_to_pose", exc, source=self.source)
            res.execution_time_ms = (time.perf_counter() - start) * 1000
            return res

    def execute_trajectory(self, trajectory: Trajectory) -> SkillResult:
        start = time.perf_counter()
        try:
            self._guard()
            if not isinstance(trajectory, Trajectory):
                raise RobotAdapterError("trajectory 必须为 Trajectory")
            if trajectory.kind == "joint":
                final_target = None
                for index, point in enumerate(trajectory.points):
                    q = np.asarray(point.values, dtype=float)
                    if q.shape != (self._model.dof,):
                        raise RobotAdapterError("轨迹关节维度不匹配", index=index)
                    if not np.all(np.isfinite(q)) or not self._model.within_limits(q):
                        raise RobotAdapterError("轨迹关节值非法或超限", index=index)
                    final_target = q
                times = list(trajectory.timestamps)
                for index in range(len(trajectory.points) - 1):
                    q0 = np.asarray(trajectory.points[index].values, dtype=float)
                    q1 = np.asarray(trajectory.points[index + 1].values, dtype=float)
                    dt_seg = float(times[index + 1] - times[index])
                    steps = max(1, int(math.ceil(dt_seg / self._timestep)))
                    for step in range(1, steps + 1):
                        u = step / steps
                        self._data.ctrl[:] = q0 + (q1 - q0) * u
                        mujoco.mj_step(self._mj_model, self._data)
                # 保持终点并等待稳定
                self._data.ctrl[:] = final_target
                settle_steps = max(20, int(round(1.0 / self._timestep)))
                error = float("inf")
                for _ in range(settle_steps):
                    mujoco.mj_step(self._mj_model, self._data)
                    actual = self._current_q()
                    error = float(np.max(np.abs(actual - final_target)))
                    vel = float(np.max(np.abs(self._current_qd())))
                    if error <= 2e-4 and vel <= 5e-4:
                        break
                if error > JOINT_MOTION_TOLERANCE:
                    raise RobotAdapterError(
                        "轨迹执行后未到达终点", max_joint_error=error)
                self._mark_joint_sample()
                return SkillResult(
                    skill_id="adapter.execute_trajectory", status=ExecutionStatus.SUCCESS,
                    outputs={"steps": len(trajectory.points)},
                    execution_time_ms=(time.perf_counter() - start) * 1000,
                    source=self.source,
                )
            if trajectory.kind == "cartesian":
                for index, point in enumerate(trajectory.points):
                    res = self.move_to_pose(point)
                    if not res.success:
                        raise RobotAdapterError(
                            "笛卡尔轨迹执行失败", step=index, detail=res.error)
                return SkillResult(
                    skill_id="adapter.execute_trajectory", status=ExecutionStatus.SUCCESS,
                    outputs={"steps": len(trajectory.points)},
                    execution_time_ms=(time.perf_counter() - start) * 1000,
                    source=self.source,
                )
            raise RobotAdapterError("未知轨迹类型", kind=trajectory.kind)
        except Exception as exc:  # noqa: BLE001
            res = SkillResult.failure("adapter.execute_trajectory", exc, source=self.source)
            res.execution_time_ms = (time.perf_counter() - start) * 1000
            return res

    # ---------- 夹爪与抓取（weld 约束） ----------
    def close_gripper(self, object_id: str | None = None) -> SkillResult:
        start = time.perf_counter()
        try:
            self._guard()
            if self._gripper.is_gripping:
                raise RobotAdapterError("夹爪已持有其他物体", held=self._gripper.object_id)
            if not object_id:
                self._gripper = GripperState(open_amount=0.0, is_gripping=False, object_id=None)
                self._mark_state_sample()
                return SkillResult(
                    skill_id="adapter.close_gripper", status=ExecutionStatus.SUCCESS,
                    outputs={"object_id": None, "is_gripping": False, "grasp": False},
                    execution_time_ms=(time.perf_counter() - start) * 1000,
                    source=self.source,
                )
            if object_id not in self._active_ids:
                raise RobotAdapterError("目标物体不存在", object_id=object_id)
            ee = self.get_end_effector_pose()
            obj_pose = self._read_object_pose(object_id)
            distance = float(np.linalg.norm(ee.position - obj_pose.position))
            if distance > GRASP_DISTANCE_TOLERANCE:
                raise RobotAdapterError(
                    "末端未到达物体附近，抓取失败",
                    object_id=object_id, distance_m=distance,
                    tolerance_m=GRASP_DISTANCE_TOLERANCE,
                )
            # 计算物体相对末连杆的位姿，写入 weld 等式并激活
            body = self._object_body[object_id]
            R_link = np.array(
                self._data.xmat[self._last_link_id], dtype=float).reshape(3, 3)
            p_link = np.array(self._data.xpos[self._last_link_id], dtype=float)
            R_obj = np.array(self._data.xmat[body], dtype=float).reshape(3, 3)
            p_obj = np.array(self._data.xpos[body], dtype=float)
            rel_pos = R_link.T @ (p_obj - p_link)
            rel_rot = R_link.T @ R_obj
            quat_xyzw = rotmat_to_quat(rel_rot)
            weld = self._object_weld[object_id]
            self._mj_model.eq_data[weld][0:3] = 0.0
            self._mj_model.eq_data[weld][3:6] = rel_pos
            self._mj_model.eq_data[weld][6:10] = self._pose_xyzw_to_wxyz(quat_xyzw)
            self._mj_model.eq_data[weld][10] = 1.0
            self._data.eq_active[weld] = 1
            self._data.ctrl[:] = self._current_q()
            for _ in range(10):
                mujoco.mj_step(self._mj_model, self._data)
            gripped_pose = self._read_object_pose(object_id)
            after_distance = float(np.linalg.norm(
                gripped_pose.position - self.get_end_effector_pose().position))
            if after_distance > 0.1:
                self._data.eq_active[weld] = 0
                raise RobotAdapterError(
                    "仿真抓取约束未建立", object_id=object_id,
                    distance_m=after_distance)
            self._attached_object_id = object_id
            self._gripper = GripperState(open_amount=0.0, is_gripping=True,
                                         object_id=object_id)
            self._mark_joint_sample()
            return SkillResult(
                skill_id="adapter.close_gripper", status=ExecutionStatus.SUCCESS,
                outputs={"object_id": object_id, "is_gripping": True, "grasp": True,
                         "distance_m": distance, "distance_after_m": after_distance},
                execution_time_ms=(time.perf_counter() - start) * 1000,
                source=self.source,
            )
        except Exception as exc:  # noqa: BLE001
            res = SkillResult.failure("adapter.close_gripper", exc, source=self.source)
            res.execution_time_ms = (time.perf_counter() - start) * 1000
            return res

    def open_gripper(self) -> SkillResult:
        start = time.perf_counter()
        try:
            self._guard()
            released = self._gripper.object_id if self._gripper.is_gripping else None
            if released is not None and released in self._object_weld:
                self._data.eq_active[self._object_weld[released]] = 0
            self._attached_object_id = None
            self._gripper = GripperState(open_amount=1.0, is_gripping=False, object_id=None)
            # 保持当前关节目标，让物体在重力/桌面接触下自然落稳
            if released is not None:
                self._data.ctrl[:] = self._current_q()
                for _ in range(max(20, int(round(0.2 / self._timestep)))):
                    mujoco.mj_step(self._mj_model, self._data)
            self._mark_joint_sample()
            released_pose = (self._read_object_pose(released)
                             if released in self._object_meta else None)
            return SkillResult(
                skill_id="adapter.open_gripper", status=ExecutionStatus.SUCCESS,
                outputs={"open_amount": 1.0, "released_object_id": released,
                         "released_pose": released_pose},
                execution_time_ms=(time.perf_counter() - start) * 1000,
                source=self.source,
            )
        except Exception as exc:  # noqa: BLE001
            return SkillResult.failure("adapter.open_gripper", exc, source=self.source)

    def emergency_stop(self) -> SkillResult:
        self._stopped = True
        self._data.ctrl[:] = self._current_q()
        for adr in self._joint_dof:
            self._data.qvel[adr] = 0.0
        self._mark_state_sample()
        return SkillResult(
            skill_id="adapter.emergency_stop", status=ExecutionStatus.SUCCESS,
            outputs={"stopped": True}, source=self.source)

    def step(self, n: int = 1) -> None:
        """显式推进仿真（测试/调试用途）；正常技能执行会自动步进。"""
        if not isinstance(n, (int, np.integer)) or int(n) < 0:
            raise RobotAdapterError("step 次数必须为非负整数")
        for _ in range(int(n)):
            mujoco.mj_step(self._mj_model, self._data)
        if int(n) > 0:
            self._mark_joint_sample()

    def reset(self) -> None:
        """恢复初始场景：关节、夹爪、物体位置与 weld 全部复位。"""
        self._stopped = False
        self._gripper = GripperState()
        self._attached_object_id = None
        mujoco.mj_resetData(self._mj_model, self._data)
        # mj_resetData 只复位到编译期初始状态；这里重新写入场景初始物体位姿
        for oid in self._active_ids:
            self._data.eq_active[self._object_weld[oid]] = 0
            self._write_object_pose(oid, self._initial_poses[oid])
        mujoco.mj_forward(self._mj_model, self._data)
        self._mark_joint_sample()

    # 供上层只读核对：FK 与仿真末端应一致
    def fk_pose(self) -> Pose:
        return forward_kinematics(self._current_q(), self._model)

    # ---------- 相机渲染 ----------
    def list_cameras(self) -> list[str]:
        """返回场景中的 MuJoCo 相机名称（固定 overview/top 与末连杆 wrist）。"""
        names: list[str] = []
        for index in range(int(self._mj_model.ncam)):
            name = mujoco.mj_id2name(
                self._mj_model, mujoco.mjtObj.mjOBJ_CAMERA, index)
            if name:
                names.append(name)
        return names

    def _ensure_renderer(self, width: int, height: int):
        if not isinstance(width, (int, np.integer)) or not isinstance(height, (int, np.integer)):
            raise RobotAdapterError("相机图像宽高必须为整数", width=width, height=height)
        width, height = int(width), int(height)
        if width <= 0 or height <= 0 or width > 4096 or height > 4096:
            raise RobotAdapterError("相机图像宽高必须在 (0, 4096] 内",
                                    width=width, height=height)
        size = (width, height)
        if self._renderer is not None and self._renderer_size != size:
            self.close()
        if self._renderer is None:
            if hasattr(self._mj_model, "vis") and hasattr(self._mj_model.vis, "global_"):
                self._mj_model.vis.global_.offwidth = max(
                    int(self._mj_model.vis.global_.offwidth), width)
                self._mj_model.vis.global_.offheight = max(
                    int(self._mj_model.vis.global_.offheight), height)
            try:
                self._renderer = mujoco.Renderer(
                    self._mj_model, height=height, width=width)
            except Exception as exc:  # noqa: BLE001
                raise RobotAdapterError(
                    "MuJoCo 离屏渲染器创建失败（需要可用的 OpenGL 环境）",
                    reason=str(exc)) from exc
            self._renderer_size = size
        return self._renderer

    def render_rgb(self, camera: str = "overview",
                   width: int = 640, height: int = 480) -> np.ndarray:
        """使用 MuJoCo 相机渲染当前仿真画面，返回 (H, W, 3) uint8 RGB 数组。"""
        cameras = self.list_cameras()
        if camera not in cameras:
            raise RobotAdapterError("未知的 MuJoCo 相机",
                                    camera=camera, available=cameras)
        renderer = self._ensure_renderer(width, height)
        renderer.update_scene(self._data, camera=camera)
        image = renderer.render()
        return np.array(image, dtype=np.uint8, copy=True)

    def save_snapshot(self, path: str | Path, camera: str = "overview",
                      width: int = 640, height: int = 480) -> Path:
        """把当前相机画面保存为 PNG。需要可选依赖 Pillow。"""
        try:
            from PIL import Image
        except Exception as exc:  # noqa: BLE001
            raise RobotAdapterError("保存相机画面需要 Pillow", reason=str(exc)) from exc
        image = self.render_rgb(camera=camera, width=width, height=height)
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(image).save(target)
        return target

    def close(self) -> None:
        """释放离屏渲染器资源。"""
        if self._renderer is not None:
            try:
                self._renderer.close()
            finally:
                self._renderer = None
                self._renderer_size = None


__all__ = ["MuJoCoAdapter", "GRASP_DISTANCE_TOLERANCE", "JOINT_MOTION_TOLERANCE"]
