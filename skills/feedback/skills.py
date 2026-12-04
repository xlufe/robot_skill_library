"""skills.feedback.skills — 结果验证与失败诊断技能。

验证技能基于 Mock 场景的真实物体状态，不只看末端位置或夹爪标志。
注意：技能 SUCCESS 表示"验证动作成功执行"；输出 success=False 表示
一次有效的失败判定（物理任务未完成），两者语义不同（P2）。
"""
from __future__ import annotations

import numpy as np

from core import (
    BaseSkill, SkillMetadata, SkillCategory, SkillLevel, ImplementationType,
    Pose, VerificationInfo, ValidationError, SkillParameter,
)


class VerifyGraspSkill(BaseSkill):
    @classmethod
    def build_metadata(cls):
        return SkillMetadata(
            skill_id="feedback.verify_grasp", name="Verify Grasp",
            description="验证抓取结果：夹爪附着 + 物体位置同步",
            category=SkillCategory.FEEDBACK, level=SkillLevel.L2,
            inputs={"object_id": "str"},
            outputs={"success": "bool", "source": "str", "object_position": "np.ndarray"},
            implementation_type=ImplementationType.RULE, tags=["verification"],
        )

    def execute(self, inputs, context):
        adapter = context.require_adapter()
        state = adapter.get_robot_state()
        oid = inputs["object_id"]
        attached = state.gripper.is_gripping and state.gripper.object_id == oid
        obj_pose = adapter.get_object_pose(oid)
        # 附着时物体应跟随末端，距离应很小（抓取偏移）
        distance = None
        if attached and obj_pose is not None:
            distance = float(np.linalg.norm(obj_pose.position - state.end_effector_pose.position))
        success = bool(attached and obj_pose is not None and distance is not None and distance <= 0.1)
        return {
            "success": success, "source": state.source,
            "object_position": obj_pose.position.copy() if obj_pose else None,
            "attached": attached, "distance_to_ee_m": distance,
        }

    def verify(self, result, context=None):
        ok = isinstance(result.get("success"), bool)
        return VerificationInfo(ok, {"result_is_bool": ok})


class VerifyPlacementSkill(BaseSkill):
    @classmethod
    def build_metadata(cls):
        return SkillMetadata(
            skill_id="feedback.verify_placement", name="Verify Placement",
            description="验证物体实际放置位姿（支持 full_3d / xy_position 显式模式）",
            category=SkillCategory.FEEDBACK, level=SkillLevel.L2,
            inputs={"object_id": "str", "target_pose": "Pose"},
            parameter_specs=(
                SkillParameter("tolerance_m", "float", required=False, default=0.01, unit="m",
                               description="位置容差", value_range=(1e-9, 1.0)),
                SkillParameter("verification_mode", "str", required=False, default="full_3d",
                               description="full_3d 检查完整三维；xy_position 仅检查平面"),
            ),
            unsupported_conditions=("物体不存在", "物体与目标坐标系不一致"),
            success_criteria=("物体已释放且位置误差在容差内",),
            outputs={"success": "bool", "position_error_m": "float", "xy_error_m": "float",
                     "z_error_m": "float", "source": "str", "object_position": "np.ndarray",
                     "released": "bool", "verification_mode": "str"},
            implementation_type=ImplementationType.RULE, tags=["verification"],
        )

    def execute(self, inputs, context):
        adapter = context.require_adapter()
        oid = inputs["object_id"]
        target = inputs["target_pose"]
        tolerance = float(inputs.get("tolerance_m", 0.01))
        mode = inputs.get("verification_mode", "full_3d")
        if tolerance <= 0 or not np.isfinite(tolerance):
            raise ValidationError("tolerance_m 必须为正且有限")
        if mode not in ("full_3d", "xy_position"):
            raise ValidationError("不支持的 verification_mode", mode=mode)
        if target.frame_id not in ("base", "world"):
            raise ValidationError("目标坐标系无效", frame_id=target.frame_id)

        obj_pose = adapter.get_object_pose(oid)
        if obj_pose is None:
            return {"success": False, "position_error_m": float("inf"),
                    "xy_error_m": float("inf"), "z_error_m": float("inf"),
                    "source": adapter.source, "object_position": None,
                    "released": False, "verification_mode": mode,
                    "failure_reason": "物体不存在"}
        if obj_pose.frame_id != target.frame_id:
            raise ValidationError("物体与目标坐标系不一致，拒绝比较",
                                  object_frame=obj_pose.frame_id, target_frame=target.frame_id)

        state = adapter.get_robot_state()
        released = (not state.gripper.is_gripping) or state.gripper.object_id != oid
        diff = obj_pose.position - target.position
        xy_error = float(np.linalg.norm(diff[:2]))
        z_error = float(abs(diff[2]))
        position_error = float(np.linalg.norm(diff)) if mode == "full_3d" else xy_error
        within = position_error <= tolerance
        success = bool(released and within)
        return {
            "success": success, "position_error_m": position_error,
            "xy_error_m": xy_error, "z_error_m": z_error,
            "source": adapter.source, "object_position": obj_pose.position.copy(),
            "released": released, "verification_mode": mode,
        }

    def verify(self, result, context=None):
        ok = "success" in result and "position_error_m" in result
        return VerificationInfo(ok, {"has_success": ok, "has_error": "position_error_m" in result})


class VerifyStackSkill(BaseSkill):
    @classmethod
    def build_metadata(cls):
        return SkillMetadata(
            skill_id="feedback.verify_stack", name="Verify Stack",
            description="验证轴对齐长方体的水平投影重叠、对中偏差和上下表面间隙",
            category=SkillCategory.FEEDBACK, level=SkillLevel.L2,
            inputs={"source_id": "str", "target_id": "str"},
            parameter_specs=(
                SkillParameter("tolerance_m", "float", required=False, default=0.02, unit="m",
                               description="XY 支撑位置容差", value_range=(1e-9, 1.0)),
                SkillParameter("penetration_tolerance_m", "float", required=False, default=0.002, unit="m",
                               description="允许的几何穿透上限", value_range=(1e-9, 1.0)),
                SkillParameter("contact_tolerance_m", "float", required=False, default=0.002, unit="m",
                               description="接触面间隙容差", value_range=(1e-9, 1.0)),
            ),
            unsupported_conditions=("源物体与目标为同一对象", "源物体仍被持有", "物体尺寸非法"),
            success_criteria=("XY 对中、上下表面间隙满足、穿透不超上限",),
            outputs={"success": "bool", "horizontal_offset_m": "float",
                     "vertical_gap_m": "float", "penetration_m": "float",
                     "source": "str", "scope": "str"},
            implementation_type=ImplementationType.RULE, tags=["verification", "stack"],
        )

    def execute(self, inputs, context):
        adapter = context.require_adapter()
        src_id, tgt_id = inputs["source_id"], inputs["target_id"]
        if src_id == tgt_id:
            raise ValidationError("不能把物体堆叠到自身", object_id=src_id)
        horizontal_tol = float(inputs.get("tolerance_m", 0.02))
        contact_tol = float(inputs.get("contact_tolerance_m", 0.002))
        penetration_tol = float(inputs.get("penetration_tolerance_m", 0.002))
        if not all(np.isfinite(t) and t > 0 for t in (horizontal_tol, contact_tol, penetration_tol)):
            raise ValidationError("水平、接触与穿透容差必须为有限正数")

        simulator = getattr(context, "task_simulator", None)
        if simulator is not None:
            src_obj, tgt_obj = simulator.get_object(src_id), simulator.get_object(tgt_id)
            held = simulator.held_object_id == src_id
        else:
            src_obj, tgt_obj = adapter.get_object(src_id), adapter.get_object(tgt_id)
            state = adapter.get_robot_state()
            held = state.gripper.is_gripping and state.gripper.object_id == src_id
        if src_obj is None or tgt_obj is None:
            return {"success": False, "horizontal_offset_m": float("inf"),
                    "vertical_gap_m": float("inf"), "penetration_m": float("inf"),
                    "source": adapter.source, "scope": "axis_aligned_boxes",
                    "failure_reason": "物体不存在"}
        if not src_obj.pose.frame_id or src_obj.pose.frame_id != tgt_obj.pose.frame_id:
            raise ValidationError("堆叠物体必须使用相同的非空坐标系",
                                  source_frame=src_obj.pose.frame_id, target_frame=tgt_obj.pose.frame_id)
        for obj in (src_obj, tgt_obj):
            size = np.asarray(obj.dimensions)
            if size.shape != (3,) or not np.all(np.isfinite(size) & (size > 0)):
                raise ValidationError("物体的三个尺寸必须为有限正数", object_id=obj.object_id)
            q = obj.pose.orientation
            if np.shape(q) != (4,) or not np.allclose(np.abs(q), [0, 0, 0, 1], rtol=0, atol=1e-9):
                raise ValidationError("仅支持单位旋转的轴对齐长方体", object_id=obj.object_id)
        if held:
            return {"success": False, "horizontal_offset_m": float("inf"),
                    "vertical_gap_m": float("inf"), "penetration_m": float("inf"),
                    "source": adapter.source, "scope": "axis_aligned_boxes",
                    "failure_reason": "源物体仍被持有"}

        # 每个水平轴上的中心间距须严格小于两个半宽之和，边缘相切没有重叠面积。
        xy_delta = src_obj.pose.position[:2] - tgt_obj.pose.position[:2]
        half_width_sum = src_obj.dimensions[:2] / 2 + tgt_obj.dimensions[:2] / 2
        footprints_overlap = np.all(np.abs(xy_delta) < half_width_sum)
        horizontal = float(np.linalg.norm(xy_delta))
        src_bottom = src_obj.pose.position[2] - src_obj.dimensions[2] / 2
        tgt_top = tgt_obj.pose.position[2] + tgt_obj.dimensions[2] / 2
        vertical_gap = src_bottom - tgt_top
        penetration = max(0.0, -vertical_gap)
        success = bool(footprints_overlap and horizontal <= horizontal_tol
                       and src_obj.pose.position[2] > tgt_obj.pose.position[2]
                       and -penetration_tol <= vertical_gap <= contact_tol)
        return {
            "success": success, "horizontal_offset_m": horizontal,
            "vertical_gap_m": float(vertical_gap), "penetration_m": penetration,
            "center_height_error_m": float(abs(vertical_gap)), "source": adapter.source,
            "execution_mode": getattr(simulator, "execution_mode", "kinematics") if simulator else "kinematics",
            "scope": "axis_aligned_boxes",
        }

    def verify(self, result, context=None):
        return VerificationInfo(isinstance(result.get("success"), bool), {"has_success": "success" in result})


class DiagnoseFailureSkill(BaseSkill):
    @classmethod
    def build_metadata(cls):
        return SkillMetadata(
            skill_id="feedback.diagnose_failure", name="Diagnose Failure",
            description="根据失败结果诊断原因",
            category=SkillCategory.FEEDBACK, level=SkillLevel.L2,
            inputs={"failed_skill_id": "str", "error": "str"},
            outputs={"cause": "str", "suggestion": "str"},
            implementation_type=ImplementationType.RULE, tags=["diagnosis"],
        )

    def execute(self, inputs, context):
        error = inputs.get("error", "")
        skill_id = inputs["failed_skill_id"]
        if "限位" in error or "limit" in error.lower():
            cause, suggestion = "joint_limit_violation", "检查目标关节是否在限位内"
        elif "不可达" in error or "unreachable" in error.lower():
            cause, suggestion = "target_unreachable", "调整目标位姿或更换机器人模型"
        elif "附近" in error or "distance" in error.lower():
            cause, suggestion = "grasp_distance_violation", "先移动末端到物体附近再抓取"
        elif "验证" in error:
            cause, suggestion = "verification_failed", "检查执行后状态与后置条件"
        else:
            cause, suggestion = "unknown_error", f"检查 {skill_id} 的输入与执行日志"
        if context is not None:
            context.set("last_diagnosis", cause)
        return {"cause": cause, "suggestion": suggestion}

    def verify(self, result, context=None):
        ok = bool(result.get("cause"))
        return VerificationInfo(ok, {"has_cause": ok})


class VerifyLiftSkill(BaseSkill):
    @classmethod
    def build_metadata(cls):
        return SkillMetadata(
            skill_id="feedback.verify_lift", name="Verify Lift",
            description="验证物体是否真实抬升到指定高度（仍被持有 + 高度变化达标）",
            category=SkillCategory.FEEDBACK, level=SkillLevel.L2,
            inputs={"object_id": "str", "initial_height_m": "float", "required_lift_m": "float"},
            outputs={"success": "bool", "held": "bool", "initial_height_m": "float",
                     "current_height_m": "float", "height_change_m": "float", "source": "str"},
            implementation_type=ImplementationType.RULE, tags=["verification", "lift"],
        )

    def execute(self, inputs, context):
        adapter = context.require_adapter()
        oid = inputs["object_id"]
        initial = float(inputs["initial_height_m"])
        required = float(inputs["required_lift_m"])
        if required <= 0 or not np.isfinite(required):
            raise ValidationError("required_lift_m 必须为正且有限")

        state = adapter.get_robot_state()
        held = bool(state.gripper.is_gripping and state.gripper.object_id == oid)
        pose = adapter.get_object_pose(oid)
        current = float(pose.position[2]) if pose is not None else float("nan")
        change = current - initial
        success = bool(held and pose is not None and np.isfinite(change) and change >= required - 1e-6)
        return {"success": success, "held": held, "initial_height_m": initial,
                "current_height_m": current, "height_change_m": change,
                "source": adapter.source}

    def verify(self, result, context=None):
        return VerificationInfo(isinstance(result.get("success"), bool), {"has_success": "success" in result})
