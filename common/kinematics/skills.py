"""common.kinematics.skills — 运动学技能（L1）。"""
from __future__ import annotations

import numpy as np

from core import BaseSkill, SkillMetadata, SkillCategory, SkillLevel, Pose, VerificationInfo, SkillParameter
from .core import (
    forward_kinematics, compute_jacobian, inverse_kinematics,
    check_joint_limits, check_reachability,
)


class ForwardKinematicsSkill(BaseSkill):
    @classmethod
    def build_metadata(cls):
        return SkillMetadata(
            skill_id="common.kinematics.forward_kinematics", name="Forward Kinematics",
            description="关节角 → 末端位姿", category=SkillCategory.COMMON, level=SkillLevel.L1,
            inputs={"joint_positions": "np.ndarray"},
            parameter_specs=(SkillParameter(
                "robot_model", "RobotModel", required=False, allows_none=True,
                description="可选显式模型；缺省时使用 context 的模型（纯计算输入）",
            ),),
            outputs={"end_effector_pose": "Pose"}, tags=["kinematics", "fk"],
        )

    def execute(self, inputs, context):
        model = inputs.get("robot_model") or (context.require_model() if context else None)
        return {"end_effector_pose": forward_kinematics(inputs["joint_positions"], model)}


class InverseKinematicsSkill(BaseSkill):
    @classmethod
    def build_metadata(cls):
        return SkillMetadata(
            skill_id="common.kinematics.inverse_kinematics", name="Inverse Kinematics",
            description="目标位姿 → 关节角（数值解）",
            category=SkillCategory.COMMON, level=SkillLevel.L1,
            inputs={"target_pose": "Pose"},
            parameter_specs=(SkillParameter(
                "robot_model", "RobotModel", required=False, allows_none=True,
                description="可选显式模型；缺省时使用 context 的模型（纯计算输入）",
            ),),
            unsupported_conditions=("非零 Z 目标", "非恒等末端姿态", "坐标系不匹配", "目标超出工作空间"),
            success_criteria=("position-only IK 收敛且 FK 回代误差在容差内",),
            units={"error_m": "m"}, frame_requirement="Pose.frame_id 必须为 base 或 world",
            outputs={"joint_positions": "np.ndarray", "converged": "bool", "error_m": "float"},
            tags=["kinematics", "ik"],
        )

    def execute(self, inputs, context):
        model = inputs.get("robot_model") or (context.require_model() if context else None)
        result = inverse_kinematics(inputs["target_pose"], model)
        return {
            "joint_positions": result.joint_positions, "converged": result.converged,
            "error_m": result.error_m, "status": result.status, "reason": result.reason,
        }

    def verify(self, result, context=None):
        ok = bool(result["converged"]) and result["status"] == "ok" and result["error_m"] <= 1e-3
        return VerificationInfo(ok, {"ik_converged": ok, "status": result["status"], "error_ok": result["error_m"] <= 1e-3})


class ComputeJacobianSkill(BaseSkill):
    @classmethod
    def build_metadata(cls):
        return SkillMetadata(
            skill_id="common.kinematics.compute_jacobian", name="Compute Jacobian",
            description="计算末端位置雅可比矩阵",
            category=SkillCategory.COMMON, level=SkillLevel.L1,
            inputs={"joint_positions": "np.ndarray"},
            parameter_specs=(SkillParameter(
                "robot_model", "RobotModel", required=False, allows_none=True,
                description="可选显式模型；缺省时使用 context 的模型（纯计算输入）",
            ),),
            outputs={"jacobian": "np.ndarray"}, tags=["kinematics", "jacobian"],
        )

    def execute(self, inputs, context):
        model = inputs.get("robot_model") or (context.require_model() if context else None)
        return {"jacobian": compute_jacobian(inputs["joint_positions"], model)}


class CheckJointLimitsSkill(BaseSkill):
    @classmethod
    def build_metadata(cls):
        return SkillMetadata(
            skill_id="common.kinematics.check_joint_limits", name="Check Joint Limits",
            description="检查关节限位并给出裁剪值",
            category=SkillCategory.COMMON, level=SkillLevel.L1,
            inputs={"joint_positions": "np.ndarray"},
            parameter_specs=(SkillParameter(
                "robot_model", "RobotModel", required=False, allows_none=True,
                description="可选显式模型；缺省时使用 context 的模型（纯计算输入）",
            ),),
            outputs={"within_limits": "bool", "clipped": "np.ndarray"},
            tags=["kinematics", "safety"],
        )

    def execute(self, inputs, context):
        model = inputs.get("robot_model") or (context.require_model() if context else None)
        within, clipped = check_joint_limits(inputs["joint_positions"], model)
        return {"within_limits": within, "clipped": clipped}

    def verify(self, result, context=None):
        return VerificationInfo(bool(result["within_limits"]), {"within_limits": bool(result["within_limits"])})


class CheckReachabilitySkill(BaseSkill):
    @classmethod
    def build_metadata(cls):
        return SkillMetadata(
            skill_id="common.kinematics.check_reachability", name="Check Reachability",
            description="目标位姿可达性分析",
            category=SkillCategory.COMMON, level=SkillLevel.L1,
            inputs={"target_pose": "Pose"},
            parameter_specs=(SkillParameter(
                "robot_model", "RobotModel", required=False, allows_none=True,
                description="可选显式模型；缺省时使用 context 的模型（纯计算输入）",
            ),),
            outputs={"reachable": "bool", "joint_positions": "np.ndarray", "error_m": "float"},
            tags=["kinematics", "planning"],
        )

    def execute(self, inputs, context):
        model = inputs.get("robot_model") or (context.require_model() if context else None)
        result = check_reachability(inputs["target_pose"], model)
        return {
            "reachable": result.success, "joint_positions": result.joint_positions,
            "error_m": result.error_m, "status": result.status, "reason": result.reason,
        }
