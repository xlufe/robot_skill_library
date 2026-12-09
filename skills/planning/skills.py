"""skills.planning.skills — 规划技能（复用 common 基础算法，不重复实现）。

依赖语义：本模块直接调用 common 的 Python 函数，属于「代码库依赖」，
不声明为 Skill dependencies（那是运行时通过 Executor 调用其他技能才使用的）。
"""
from __future__ import annotations

import numpy as np

from core import (
    BaseSkill, SkillMetadata, SkillCategory, SkillLevel, ImplementationType,
    Pose, Trajectory, JointVector, PlanningConstraints, VerificationInfo, SkillParameter,
    ObjectState, ValidationError, ConfigurationError, quat_to_rotmat,
)
from common.kinematics import inverse_kinematics


def _planning_constraints(inputs, model):
    constraints = inputs.get("constraints")
    if constraints is None:
        return PlanningConstraints.from_robot_model(model)
    if not isinstance(constraints, PlanningConstraints):
        raise ValidationError("constraints 必须为 PlanningConstraints")
    return constraints.for_model(model)


class ComputeGraspPoseSkill(BaseSkill):
    @classmethod
    def build_metadata(cls):
        return SkillMetadata(
            skill_id="planning.compute_grasp_pose", name="Compute Grasp Pose",
            description="根据物体位姿与抓取策略生成抓取位姿",
            category=SkillCategory.PLANNING, level=SkillLevel.L2,
            inputs={"object_pose": "Pose", "strategy": "str"},
            outputs={"grasp_pose": "Pose", "approach_height_m": "float"},
            implementation_type=ImplementationType.SOLVER, tags=["grasp"],
        )

    def execute(self, inputs, context):
        obj_pose = inputs["object_pose"]
        strategy = inputs.get("strategy", "top_grasp")
        if not isinstance(obj_pose, Pose):
            raise ValidationError("object_pose 必须为 Pose")
        if strategy not in ("top_grasp", "side_grasp"):
            raise ConfigurationError("不支持的抓取策略", strategy=strategy)

        # 平面机械臂 position-only IK 仅支持 XY：抓取位姿 Z 保持 0。
        # 接近高度作为任务语义输出，供 Mock 场景状态模拟使用，不参与 IK。
        approach_height = 0.02 if strategy == "top_grasp" else 0.0
        lateral = np.array([-0.03, 0.0]) if strategy == "side_grasp" else np.array([0.0, 0.0])
        target_xy = np.asarray(obj_pose.position, dtype=float)[:2] + lateral
        grasp_pose = Pose(
            np.array([target_xy[0], target_xy[1], 0.0]),
            np.array([0.0, 0.0, 0.0, 1.0]), frame_id="base",
        )
        if context is not None:
            context.set("grasp_pose", grasp_pose)
            context.set("grasp_strategy", strategy)
        return {"grasp_pose": grasp_pose, "approach_height_m": approach_height}

    def verify(self, result, context=None):
        pose = result.get("grasp_pose")
        ok = isinstance(pose, Pose) and pose.valid
        return VerificationInfo(ok, {"grasp_pose_valid": ok})


class SolveConstrainedIKSkill(BaseSkill):
    @classmethod
    def build_metadata(cls):
        return SkillMetadata(
            skill_id="planning.solve_constrained_ik", name="Solve Constrained IK",
            scope="planar_revolute 的 XY 位置求解；目标须为 base 或 world 系、Z 为零、无末端姿态约束",
            parameter_specs=(SkillParameter("constraints", "PlanningConstraints", required=False,
                                            description="可选附加约束，关节限位与模型硬限位取交集"),),
            description="带关节限位、位置容差与超时的 position-only 约束逆解",
            category=SkillCategory.PLANNING, level=SkillLevel.L2,
            inputs={"target_pose": "Pose"},
            unsupported_conditions=("非零 Z 目标", "非恒等末端姿态", "坐标系不匹配",
                                    "请求碰撞检测但无检测器", "有效关节限位无交集"),
            success_criteria=("IK 收敛、位置误差达标且解满足有效关节限位",),
            units={"error_m": "m"},
            outputs={"joint_positions": "np.ndarray", "converged": "bool",
                     "error_m": "float", "status": "str", "reason": "str"},
            implementation_type=ImplementationType.SOLVER, tags=["ik", "constrained"],
        )

    def execute(self, inputs, context):
        model = context.require_model()
        constraints = _planning_constraints(inputs, model)

        report: dict[str, str] = {
            "joint_limits": "verified", "position_tolerance": "verified",
            "collision_free": "unsupported", "orientation": "not_requested",
            "velocity": "not_requested", "acceleration": "not_requested",
            "timeout": "verified",
        }
        # 请求碰撞检测但无检测器：强制约束 -> 失败
        if constraints.collision_free:
            raise ConfigurationError(
                "请求了 collision_free 约束，但当前无碰撞检测器，明确不支持",
                constraint="collision_free", report=report,
            )

        eff_lo, eff_hi = constraints.joint_lower, constraints.joint_upper

        # 姿态：position-only IK 不满足完整姿态约束
        target_pose = inputs["target_pose"]
        if not np.allclose(target_pose.orientation, [0, 0, 0, 1], atol=1e-6):
            raise ConfigurationError("position-only IK 不支持末端姿态约束", report=report)
        report["orientation"] = "not_requested"

        tolerance = min(constraints.position_tolerance, 1e-3)
        result = inverse_kinematics(
            target_pose, model, position_tolerance=tolerance,
            timeout_s=constraints.timeout_s, joint_limits=(eff_lo, eff_hi),
        )
        if not result.success:
            raise ValidationError(f"IK 失败: {result.status} - {result.reason}",
                                  status=result.status, error_m=result.error_m, report=report)
        q = result.joint_positions
        if not np.all((q >= eff_lo) & (q <= eff_hi)):
            raise ValidationError("IK 解超出有效关节限位")
        return {
            "joint_positions": q, "converged": True,
            "error_m": result.error_m, "status": result.status, "reason": result.reason,
            "constraint_report": report,
        }

    def verify(self, result, context=None):
        ok = (bool(result["converged"]) and result["status"] == "ok"
              and result["error_m"] <= 1e-3)
        return VerificationInfo(ok, {"converged": ok, "status": result["status"]})


class PlanTrajectorySkill(BaseSkill):
    @classmethod
    def build_metadata(cls):
        return SkillMetadata(
            skill_id="planning.plan_trajectory", name="Plan Trajectory",
            scope="关节空间五次插值，起终点满足模型限位；不验证碰撞",
            parameter_specs=(
                SkillParameter("constraints", "PlanningConstraints", required=False,
                               description="附加关节、速度及加速度约束"),
                SkillParameter("steps", "int", required=False, default=10, description="轨迹点数，至少 2"),
                SkillParameter("duration_s", "float", required=False, default=2.0, unit="s",
                               description="请求时长，速度或加速度受限时可延长"),
            ),
            description="五次多项式时间参数化关节轨迹（真实速度/加速度计算与约束验证）",
            category=SkillCategory.PLANNING, level=SkillLevel.L2,
            inputs={"start_joints": "np.ndarray", "goal_joints": "np.ndarray"},
            outputs={"trajectory": "Trajectory", "max_joint_velocity": "float",
                     "max_joint_acceleration": "float", "trajectory_type": "str",
                     "duration_s": "float", "constraint_report": "dict"},
            implementation_type=ImplementationType.SOLVER, tags=["trajectory"],
        )

    def execute(self, inputs, context):
        start = np.asarray(inputs["start_joints"], dtype=float)
        goal = np.asarray(inputs["goal_joints"], dtype=float)
        if context is None:
            raise ConfigurationError("轨迹规划需要机器人模型以确定硬限位")
        model = context.require_model()
        if start.shape != (model.dof,) or goal.shape != (model.dof,):
            raise ValidationError("起终点关节维度必须等于模型 dof", start=start.shape, goal=goal.shape)
        if not (np.all(np.isfinite(start)) and np.all(np.isfinite(goal))):
            raise ValidationError("起终点关节向量必须有限")
        constraints = _planning_constraints(inputs, model)

        # 关节限位：所有插值点必须在限位内（五次多项式单调 between endpoints）
        lo, hi = constraints.joint_lower, constraints.joint_upper
        if not np.all((start >= lo) & (start <= hi) & (goal >= lo) & (goal <= hi)):
            raise ValidationError("轨迹起终点超出关节限位")

        # 时间参数化：五次多项式，根据速度/加速度约束自动重新参数化时长
        delta = goal - start
        requested_duration = float(inputs.get("duration_s", 2.0))
        if requested_duration <= 0 or not np.isfinite(requested_duration):
            raise ValidationError("duration_s 必须为正且有限")
        duration = requested_duration
        if constraints.max_velocity is not None:
            need = np.max(1.875 * np.abs(delta) / constraints.max_velocity)
            duration = max(duration, float(need))
        if constraints.max_acceleration is not None:
            need = np.max(np.sqrt(5.774 * np.abs(delta) / constraints.max_acceleration))
            duration = max(duration, float(need))
        if not np.isfinite(duration) or duration <= 0:
            raise ValidationError("无法生成满足约束的轨迹时长")

        # 五次多项式 q(t)=a0+a1 t+a2 t²+a3 t³+a4 t⁴+a5 t⁵，起止速度/加速度=0
        # 峰值速度 ≈ 1.875*delta/T，峰值加速度 ≈ 5.774*delta/T²
        peak_vel_est = 1.875 * np.abs(delta) / duration
        peak_acc_est = 5.774 * np.abs(delta) / (duration ** 2)

        # 约束：若给定 max_velocity/max_acceleration，则检查；不满足则报错（不做虚假验证）
        report: dict[str, str] = {
            "joint_limits": "verified",
            "position_tolerance": "not_requested",
            "collision_free": "unsupported",
            "orientation": "not_requested",
            "velocity": "not_requested",
            "acceleration": "not_requested",
        }
        if constraints.max_velocity is not None:
            report["velocity"] = "verified"
            if np.any(peak_vel_est > constraints.max_velocity + 1e-9):
                raise ValidationError("轨迹峰值速度超过 max_velocity 约束（需重新时间参数化）",
                                      peak_velocity=peak_vel_est.tolist(),
                                      max_velocity=constraints.max_velocity.tolist())
        if constraints.max_acceleration is not None:
            report["acceleration"] = "verified"
            if np.any(peak_acc_est > constraints.max_acceleration + 1e-9):
                raise ValidationError("轨迹峰值加速度超过 max_acceleration 约束（需重新时间参数化）",
                                      peak_acceleration=peak_acc_est.tolist(),
                                      max_acceleration=constraints.max_acceleration.tolist())

        steps = int(inputs.get("steps", 10))
        if steps < 2:
            raise ValidationError("轨迹点数至少为 2")
        times = np.linspace(0.0, duration, steps)

        points, velocities = [], []
        for t in times:
            u = t / duration
            # 五次多项式平滑函数 s(u)=10u³-15u⁴+6u⁵，s'(0)=s'(1)=0, s''(0)=s''(1)=0
            s = 10 * u**3 - 15 * u**4 + 6 * u**5
            # 起终点已校验；避免接近硬限位时插值的浮点舍入越界。
            q = goal if t == duration else np.clip(start + delta * s, lo, hi)
            points.append(JointVector(q.copy(), timestamp=float(t)))
            velocities.append(JointVector(delta * (30*u**2 - 60*u**3 + 30*u**4) / duration,
                                          timestamp=float(t)))

        traj = Trajectory(points=points, kind="joint", timestamps=[float(t) for t in times])
        max_vel = float(np.max(np.abs(peak_vel_est)))
        max_acc = float(np.max(np.abs(peak_acc_est)))
        return {
            "trajectory": traj, "max_joint_velocity": max_vel,
            "max_joint_acceleration": max_acc, "trajectory_type": "timed_quintic",
            "duration_s": duration, "constraint_report": report,
        }

    def verify(self, result, context=None):
        traj = result.get("trajectory")
        ok = (traj is not None and len(traj) >= 2
              and traj.timestamps and all(b > a for a, b in zip(traj.timestamps, traj.timestamps[1:])))
        return VerificationInfo(ok, {"has_trajectory": ok, "strictly_increasing_timestamps": ok})


class ComputeLiftPoseSkill(BaseSkill):
    @classmethod
    def build_metadata(cls):
        return SkillMetadata(
            skill_id="planning.compute_lift_pose", name="Compute Lift Pose",
            description="生成抬升目标位姿（仅适用于支持 Z 轴运动的机器人）",
            category=SkillCategory.PLANNING, level=SkillLevel.L2,
            inputs={"object_pose": "Pose", "lift_height_m": "float"},
            outputs={"lift_pose": "Pose", "lift_height_m": "float"},
            implementation_type=ImplementationType.SOLVER, tags=["lift"],
        )

    def execute(self, inputs, context):
        model = context.require_model()
        missing = model.capabilities.missing("vertical_motion")
        if missing:
            raise ConfigurationError(
                "机器人不支持垂直抬升运动，无法规划抬升位姿",
                missing_capabilities=missing, execution_mode=model.capabilities.execution_mode,
            )
        obj_pose = inputs["object_pose"]
        height = float(inputs["lift_height_m"])
        if height <= 0 or not np.isfinite(height):
            raise ValidationError("抬升高度必须为正且有限")
        lift_pose = Pose(
            obj_pose.position + np.array([0.0, 0.0, height]),
            obj_pose.orientation, frame_id=obj_pose.frame_id,
        )
        return {"lift_pose": lift_pose, "lift_height_m": height}

    def verify(self, result, context=None):
        ok = isinstance(result.get("lift_pose"), Pose)
        return VerificationInfo(ok, {"has_lift_pose": ok})


def _slerp(q0: np.ndarray, q1: np.ndarray, s: float) -> np.ndarray:
    """四元数球面插值（xyzw，始终走短弧，返回单位四元数）。"""
    q0 = np.asarray(q0, dtype=float) / np.linalg.norm(q0)
    q1 = np.asarray(q1, dtype=float) / np.linalg.norm(q1)
    dot = float(np.dot(q0, q1))
    if dot < 0:
        q1, dot = -q1, -dot
    if dot > 0.9995:
        blended = (1 - s) * q0 + s * q1
        return blended / np.linalg.norm(blended)
    theta0 = float(np.arccos(np.clip(dot, -1.0, 1.0)))
    theta = theta0 * s
    perp = q1 - dot * q0
    perp = perp / np.linalg.norm(perp)
    return np.cos(theta) * q0 + np.sin(theta) * perp


class ComputeTargetPoseSkill(BaseSkill):
    @classmethod
    def build_metadata(cls):
        return SkillMetadata(
            skill_id="planning.compute_target_pose", name="Compute Target Pose",
            description="以物体位姿为基准，将物体局部偏移经姿态旋转变换后叠加接近高度生成目标位姿",
            category=SkillCategory.PLANNING, level=SkillLevel.L2,
            inputs={"object_pose": "Pose"},
            parameter_specs=(
                SkillParameter("offset_m", "np.ndarray", required=False,
                               default=np.zeros(3), unit="m",
                               description="物体局部坐标系下的 (dx,dy,dz) 偏移，"
                                           "经 R_obj=quat_to_rotmat(orientation) 变换到 frame_id"),
                SkillParameter("approach_height_m", "float", required=False, default=0.0,
                               unit="m", description="沿 object_pose.frame_id 世界 +Z 的接近高度",
                               value_range=(0.0, 1.0)),
                SkillParameter("frame_id", "str", required=False, allows_none=True,
                               description="目标坐标系；缺省与 object_pose 相同，不同则拒绝"),
            ),
            outputs={"target_pose": "Pose", "offset_m": "np.ndarray",
                     "approach_height_m": "float"},
            output_semantics={
                "target_pose": "p_obj + R_obj·offset_m + [0,0,approach] 得到的目标位姿；"
                               "姿态与坐标系保持与 object_pose 一致",
                "offset_m": "原样回显的物体局部偏移（不是世界坐标偏移），单位 m",
                "approach_height_m": "沿 object_pose.frame_id +Z 的接近高度，单位 m",
            },
            units={"offset_m": "m", "approach_height_m": "m"},
            math_formula="R_obj = quat_to_rotmat(q_obj); "
                         "p_target = p_obj + R_obj @ offset_m + [0, 0, approach_height_m]",
            unsupported_conditions=("object_pose 无效", "offset_m 不是有限三维向量",
                                    "approach_height_m 为负或非有限",
                                    "目标坐标系与物体坐标系不一致",
                                    "计算结果不是有限三维位置"),
            success_criteria=("target_pose 位置有限，姿态与 frame_id 均与 object_pose 一致",),
            scope="只做几何变换：offset_m 在物体局部系，approach 沿 frame_id 的 +Z；"
                  "不检查可达性或碰撞，不查询 TF",
            implementation_type=ImplementationType.SOLVER, tags=["pose", "target"],
        )

    def execute(self, inputs, context):
        obj_pose = inputs["object_pose"]
        if not isinstance(obj_pose, Pose) or not obj_pose.valid:
            raise ValidationError("object_pose 必须为有效 Pose")
        offset = np.asarray(inputs.get("offset_m", np.zeros(3)), dtype=float)
        if offset.shape != (3,) or not np.all(np.isfinite(offset)):
            raise ValidationError("offset_m 必须为有限三维向量", shape=offset.shape)
        approach = float(inputs.get("approach_height_m", 0.0))
        if not np.isfinite(approach) or approach < 0:
            raise ValidationError("approach_height_m 必须为非负有限值", value=approach)
        frame = inputs.get("frame_id")
        if frame is None:
            frame = obj_pose.frame_id
        if frame != obj_pose.frame_id:
            raise ValidationError("目标坐标系与物体坐标系不一致，拒绝叠加偏移",
                                  object_frame=obj_pose.frame_id, target_frame=frame)
        # offset_m 在物体局部坐标系中定义：先经物体姿态旋转到 frame_id 坐标系，
        # 再叠加沿 frame_id +Z 的接近高度。不得把局部偏移当作世界偏移直接相加。
        rotation = quat_to_rotmat(obj_pose.orientation)
        offset_in_frame = rotation @ offset
        position = (obj_pose.position + offset_in_frame
                    + np.array([0.0, 0.0, approach]))
        if position.shape != (3,) or not np.all(np.isfinite(position)):
            raise ValidationError("计算结果不是有限三维位置", position=position.tolist())
        target_pose = Pose(position, obj_pose.orientation.copy(), frame_id=frame)
        if context is not None:
            context.set("target_pose", target_pose)
        return {"target_pose": target_pose, "offset_m": offset.copy(),
                "approach_height_m": approach}

    def verify(self, result, context=None):
        pose = result.get("target_pose")
        return VerificationInfo(isinstance(pose, Pose) and pose.valid,
                                {"target_pose_valid": isinstance(pose, Pose)})


class ComputePlacementPoseSkill(BaseSkill):
    @classmethod
    def build_metadata(cls):
        return SkillMetadata(
            skill_id="planning.compute_placement_pose", name="Compute Placement Pose",
            description="按桌面支撑面或堆叠目标计算物体放置中心位姿",
            category=SkillCategory.PLANNING, level=SkillLevel.L2,
            inputs={"object_state": "ObjectState"},
            parameter_specs=(
                SkillParameter("target_xy", "np.ndarray", required=False, allows_none=True,
                               unit="m", description="目标 XY (x,y)；缺省沿用物体或堆叠目标 XY"),
                SkillParameter("support_surface_z", "float", required=False, default=0.0,
                               unit="m", description="支撑面高度"),
                SkillParameter("mode", "str", required=False, default="on_surface",
                               description="on_surface=物体底面贴合支撑面；center=物体中心在支撑面"),
                SkillParameter("stack_on", "ObjectState", required=False, allows_none=True,
                               description="可选堆叠目标物体；提供时按其顶面计算中心高度"),
            ),
            outputs={"placement_pose": "Pose", "placement_mode": "str",
                     "release_height_m": "float", "target_xy": "np.ndarray",
                     "support_surface_z": "float"},
            output_semantics={
                "placement_pose": "物体中心的目标位姿",
                "release_height_m": "目标中心高度相对物体当前中心的高度变化，单位 m",
            },
            units={"target_xy": "m", "support_surface_z": "m", "release_height_m": "m"},
            math_formula="on_surface: z=support_z+h/2; stack: z=stack_z+(stack_h+h)/2",
            unsupported_conditions=("物体尺寸非法", "stack_on 与物体坐标系不一致",
                                    "未知 mode"),
            success_criteria=("返回有限目标位姿且坐标系一致",),
            scope="轴对齐长方体、无姿态旋转；不检查可达性或碰撞",
            implementation_type=ImplementationType.SOLVER, tags=["placement", "pose"],
        )

    def execute(self, inputs, context):
        obj = inputs["object_state"]
        if not isinstance(obj, ObjectState) or not obj.valid:
            raise ValidationError("object_state 必须为有效 ObjectState")
        dims = np.asarray(obj.dimensions, dtype=float)
        if dims.shape != (3,) or not np.all(np.isfinite(dims) & (dims > 0)):
            raise ValidationError("物体尺寸必须是三个有限正数", object_id=obj.object_id)
        stack_on = inputs.get("stack_on")
        if stack_on is not None and not isinstance(stack_on, ObjectState):
            raise ValidationError("stack_on 必须为 ObjectState")
        target_xy = inputs.get("target_xy")
        if target_xy is not None:
            target_xy = np.asarray(target_xy, dtype=float)
            if target_xy.shape != (2,) or not np.all(np.isfinite(target_xy)):
                raise ValidationError("target_xy 必须为有限二维向量", shape=target_xy.shape)

        if stack_on is not None:
            if stack_on.pose.frame_id != obj.pose.frame_id:
                raise ValidationError("stack_on 与物体坐标系不一致",
                                      object_frame=obj.pose.frame_id,
                                      stack_frame=stack_on.pose.frame_id)
            target_xy = target_xy if target_xy is not None else stack_on.pose.position[:2]
            stack_z = float(stack_on.pose.position[2])
            center_z = stack_z + (float(stack_on.dimensions[2]) + float(dims[2])) / 2
            mode = "stack"
            frame = stack_on.pose.frame_id
        else:
            mode = str(inputs.get("mode", "on_surface"))
            if mode not in ("on_surface", "center"):
                raise ValidationError("不支持的 placement mode", mode=mode)
            target_xy = target_xy if target_xy is not None else obj.pose.position[:2]
            support = float(inputs.get("support_surface_z", 0.0))
            if not np.isfinite(support):
                raise ValidationError("support_surface_z 必须有限")
            center_z = support + float(dims[2]) / 2 if mode == "on_surface" else support
            frame = obj.pose.frame_id
        placement_pose = Pose(
            np.array([target_xy[0], target_xy[1], center_z]),
            obj.pose.orientation.copy(), frame_id=frame,
        )
        release_height = center_z - float(obj.pose.position[2])
        if context is not None:
            context.set("placement_pose", placement_pose)
        return {
            "placement_pose": placement_pose, "placement_mode": mode,
            "release_height_m": float(release_height),
            "target_xy": target_xy.copy(),
            "support_surface_z": float(inputs.get("support_surface_z", 0.0)),
        }

    def verify(self, result, context=None):
        pose = result.get("placement_pose")
        ok = isinstance(pose, Pose) and pose.valid and np.all(np.isfinite(pose.position))
        return VerificationInfo(ok, {"placement_pose_valid": ok})


class PlanCartesianTrajectorySkill(BaseSkill):
    @classmethod
    def build_metadata(cls):
        return SkillMetadata(
            skill_id="planning.plan_cartesian_trajectory", name="Plan Cartesian Trajectory",
            description="在笛卡尔空间生成五阶平滑位置插值 + 四元数球面插值轨迹",
            category=SkillCategory.PLANNING, level=SkillLevel.L2,
            inputs={"start_pose": "Pose", "goal_pose": "Pose"},
            parameter_specs=(
                SkillParameter("steps", "int", required=False, default=10,
                               description="轨迹点数，至少 2", value_range=(2, 1000)),
                SkillParameter("duration_s", "float", required=False, default=2.0,
                               unit="s", description="运动时长", value_range=(1e-6, 1e6)),
                SkillParameter("constraints", "PlanningConstraints", required=False,
                               allows_none=True, description="可选约束；collision_free 不支持"),
            ),
            outputs={"trajectory": "Trajectory", "duration_s": "float", "steps": "int",
                     "max_step_m": "float", "max_orientation_step_rad": "float",
                     "trajectory_type": "str", "constraint_report": "dict"},
            output_semantics={
                "trajectory": "kind=cartesian 的 Pose 轨迹，时间戳严格递增",
                "max_step_m": "相邻轨迹点最大位置步长，单位 m",
            },
            units={"max_step_m": "m", "max_orientation_step_rad": "rad", "duration_s": "s"},
            math_formula="s(u)=10u³-15u⁴+6u⁵; p=(1-s)p0+s·p1; q=slerp(q0,q1,s)",
            unsupported_conditions=("起终点坐标系不一致", "请求 collision_free",
                                    "时长或点数非法",
                                    "执行端仅支持位置求解时的非恒等姿态轨迹"),
            success_criteria=("轨迹点有限、时间戳严格递增，首末点等于起终点",),
            scope="位置用五阶平滑参数化，姿态用球面插值；不做可达性/碰撞检查",
            implementation_type=ImplementationType.SOLVER, tags=["trajectory", "cartesian"],
        )

    def execute(self, inputs, context):
        start, goal = inputs["start_pose"], inputs["goal_pose"]
        for name, pose in (("start_pose", start), ("goal_pose", goal)):
            if not isinstance(pose, Pose) or not pose.valid:
                raise ValidationError(f"{name} 必须为有效 Pose", name=name)
        if start.frame_id != goal.frame_id:
            raise ConfigurationError("起终点坐标系不一致",
                                     start_frame=start.frame_id, goal_frame=goal.frame_id)
        steps = int(inputs.get("steps", 10))
        duration = float(inputs.get("duration_s", 2.0))
        if steps < 2:
            raise ValidationError("轨迹点数至少为 2", steps=steps)
        if not np.isfinite(duration) or duration <= 0:
            raise ValidationError("duration_s 必须为正且有限", duration_s=duration)
        constraints = inputs.get("constraints")
        report = {"collision_free": "not_requested"}
        if constraints is not None:
            if not isinstance(constraints, PlanningConstraints):
                raise ValidationError("constraints 必须为 PlanningConstraints")
            if constraints.collision_free:
                report["collision_free"] = "unsupported"
                raise ConfigurationError(
                    "请求了 collision_free 约束，但当前无碰撞检测器，明确不支持",
                    constraint="collision_free", report=report)
        times = np.linspace(0.0, duration, steps)
        points, last_pos, last_ori = [], None, None
        max_step, max_ori_step = 0.0, 0.0
        for t in times:
            u = float(t / duration)
            s = 10 * u**3 - 15 * u**4 + 6 * u**5
            position = (1 - s) * start.position + s * goal.position
            orientation = _slerp(start.orientation, goal.orientation, s)
            if last_pos is not None:
                max_step = max(max_step, float(np.linalg.norm(position - last_pos)))
                dot = float(np.clip(abs(np.dot(orientation, last_ori)), -1.0, 1.0))
                max_ori_step = max(max_ori_step, 2 * float(np.arccos(dot)))
            points.append(Pose(position, orientation, frame_id=start.frame_id,
                               timestamp=float(t)))
            last_pos, last_ori = position, orientation
        trajectory = Trajectory(points=points, kind="cartesian",
                                timestamps=times.tolist(), frame_id=start.frame_id)
        return {
            "trajectory": trajectory, "duration_s": float(duration), "steps": int(steps),
            "max_step_m": max_step, "max_orientation_step_rad": max_ori_step,
            "trajectory_type": "quintic_cartesian_slerp", "constraint_report": report,
        }

    def verify(self, result, context=None):
        traj = result.get("trajectory")
        ok = (isinstance(traj, Trajectory) and traj.kind == "cartesian" and len(traj) >= 2
              and all(b > a for a, b in zip(traj.timestamps, traj.timestamps[1:])))
        return VerificationInfo(ok, {"cartesian_trajectory_valid": ok})
