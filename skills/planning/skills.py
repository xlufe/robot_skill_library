"""skills.planning.skills — 规划技能（复用 common 基础算法，不重复实现）。

依赖语义：本模块直接调用 common 的 Python 函数，属于「代码库依赖」，
不声明为 Skill dependencies（那是运行时通过 Executor 调用其他技能才使用的）。
"""
from __future__ import annotations

import numpy as np

from core import (
    BaseSkill, SkillMetadata, SkillCategory, SkillLevel, ImplementationType,
    Pose, Trajectory, JointVector, PlanningConstraints, VerificationInfo, SkillParameter,
    ValidationError, ConfigurationError,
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
