"""skills.feedback.skills — 结果验证与失败诊断技能。

验证技能基于 Mock 场景的真实物体状态，不只看末端位置或夹爪标志。
注意：技能 SUCCESS 表示"验证动作成功执行"；输出 success=False 表示
一次有效的失败判定（物理任务未完成），两者语义不同（P2）。
"""
from __future__ import annotations

import numpy as np

from core import (
    BaseSkill, SkillMetadata, SkillCategory, SkillLevel, ImplementationType,
    Pose, WorldState, ObjectState, VerificationInfo, ValidationError, ConfigurationError,
    SkillParameter, quat_to_rotmat,
)
from common.geometry.collision import collision_pairs


def _quat_angle(q0: np.ndarray, q1: np.ndarray) -> float:
    """两个单位四元数之间的旋转角（rad），取最短弧。"""
    a = np.asarray(q0, dtype=float) / np.linalg.norm(q0)
    b = np.asarray(q1, dtype=float) / np.linalg.norm(q1)
    dot = float(np.clip(abs(np.dot(a, b)), -1.0, 1.0))
    return 2.0 * float(np.arccos(dot))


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


class CompareSceneChangesSkill(BaseSkill):
    @classmethod
    def build_metadata(cls):
        return SkillMetadata(
            skill_id="feedback.compare_scene_changes", name="Compare Scene Changes",
            description="比较执行前后的世界状态，输出新增、移除、移动与未变化的物体",
            category=SkillCategory.FEEDBACK, level=SkillLevel.L2,
            inputs={"before": "WorldState", "after": "WorldState"},
            parameter_specs=(SkillParameter(
                "tolerance_m", "float", required=False, default=1e-6, unit="m",
                description="位置变化超过该值视为移动", value_range=(0.0, 1.0),
            ),),
            outputs={"added": "list", "removed": "list", "moved": "list",
                     "added_count": "int", "removed_count": "int", "moved_count": "int",
                     "unchanged_count": "int"},
            output_semantics={"added": "after 中存在而 before 中不存在的物体",
                              "removed": "before 中存在而 after 中不存在的物体",
                              "moved": "双方都存在但位置或姿态变化超过容差的物体"},
            units={"tolerance_m": "m"},
            unsupported_conditions=("输入不是 WorldState", "同一物体在两帧中坐标系不一致"),
            success_criteria=("计数与列表一致，且每个移动物体记录位移与姿态变化",),
            scope="轴对齐/刚体状态差分；不做像素级视觉差分",
            implementation_type=ImplementationType.RULE, tags=["verification", "diff"],
        )

    def execute(self, inputs, context):
        before, after = inputs["before"], inputs["after"]
        for name, world in (("before", before), ("after", after)):
            if not isinstance(world, WorldState) or not world.valid:
                raise ValidationError(f"{name} 必须为有效 WorldState", name=name)
        tolerance = float(inputs.get("tolerance_m", 1e-6))
        if not np.isfinite(tolerance) or tolerance < 0:
            raise ValidationError("tolerance_m 必须为非负有限值", value=tolerance)

        added, removed, moved = [], [], []
        for oid in sorted(set(after.objects) - set(before.objects)):
            added.append({"object_id": oid,
                          "position": after.objects[oid].pose.position.copy()})
        for oid in sorted(set(before.objects) - set(after.objects)):
            removed.append({"object_id": oid,
                            "position": before.objects[oid].pose.position.copy()})
        for oid in sorted(set(before.objects) & set(after.objects)):
            b_obj, a_obj = before.objects[oid], after.objects[oid]
            if b_obj.pose.frame_id != a_obj.pose.frame_id:
                raise ConfigurationError("同一物体在两帧中的坐标系不一致",
                                         object_id=oid, before_frame=b_obj.pose.frame_id,
                                         after_frame=a_obj.pose.frame_id)
            displacement = float(np.linalg.norm(a_obj.pose.position - b_obj.pose.position))
            orientation_change = _quat_angle(b_obj.pose.orientation, a_obj.pose.orientation)
            if displacement > tolerance or orientation_change > tolerance:
                moved.append({
                    "object_id": oid, "displacement_m": displacement,
                    "orientation_change_rad": orientation_change,
                    "before_position": b_obj.pose.position.copy(),
                    "after_position": a_obj.pose.position.copy(),
                })
        unchanged = len(before.objects) - len(removed) - len(moved)
        return {
            "added": added, "removed": removed, "moved": moved,
            "added_count": len(added), "removed_count": len(removed),
            "moved_count": len(moved), "unchanged_count": int(unchanged),
        }

    def verify(self, result, context=None):
        ok = (isinstance(result.get("added"), list) and isinstance(result.get("removed"), list)
              and isinstance(result.get("moved"), list))
        return VerificationInfo(ok, {"change_lists_valid": ok})


class VerifyTargetPoseSkill(BaseSkill):
    @classmethod
    def build_metadata(cls):
        return SkillMetadata(
            skill_id="feedback.verify_target_pose", name="Verify Target Pose",
            description="比较目标位姿与实际位姿的位置/姿态误差并给出达成判定",
            category=SkillCategory.FEEDBACK, level=SkillLevel.L2,
            inputs={"target_pose": "Pose", "actual_pose": "Pose"},
            parameter_specs=(
                SkillParameter("tolerance_m", "float", required=False, default=0.01,
                               unit="m", description="位置容差", value_range=(1e-9, 1.0)),
                SkillParameter("orientation_tolerance_rad", "float", required=False,
                               default=0.05, unit="rad", description="姿态角容差",
                               value_range=(1e-9, 3.15)),
                SkillParameter("check_orientation", "bool", required=False, default=True,
                               description="是否检查姿态"),
            ),
            outputs={"success": "bool", "position_error_m": "float",
                     "orientation_error_rad": "float", "within_position": "bool",
                     "within_orientation": "bool", "frame_id": "str"},
            output_semantics={"success": "位置与姿态均满足容差（或姿态未检查）",
                              "orientation_error_rad": "最短弧旋转角误差，单位 rad"},
            units={"position_error_m": "m", "orientation_error_rad": "rad"},
            unsupported_conditions=("目标与实际坐标系不一致", "位姿无效"),
            success_criteria=("误差为有限值且 success 与容差判定一致",),
            scope="位置欧氏距离 + 四元数短弧角；不做轨迹跟踪误差统计",
            implementation_type=ImplementationType.RULE, tags=["verification", "pose"],
        )

    def execute(self, inputs, context):
        target, actual = inputs["target_pose"], inputs["actual_pose"]
        for name, pose in (("target_pose", target), ("actual_pose", actual)):
            if not isinstance(pose, Pose) or not pose.valid:
                raise ValidationError(f"{name} 必须为有效 Pose", name=name)
        if target.frame_id != actual.frame_id:
            raise ConfigurationError("目标与实际位姿坐标系不一致",
                                     target_frame=target.frame_id,
                                     actual_frame=actual.frame_id)
        pos_tol = float(inputs.get("tolerance_m", 0.01))
        ori_tol = float(inputs.get("orientation_tolerance_rad", 0.05))
        check_orientation = bool(inputs.get("check_orientation", True))
        if not np.isfinite(pos_tol) or pos_tol <= 0:
            raise ValidationError("tolerance_m 必须为正且有限", value=pos_tol)
        if not np.isfinite(ori_tol) or ori_tol <= 0:
            raise ValidationError("orientation_tolerance_rad 必须为正且有限", value=ori_tol)
        position_error = float(np.linalg.norm(actual.position - target.position))
        orientation_error = _quat_angle(target.orientation, actual.orientation)
        within_position = position_error <= pos_tol
        within_orientation = (orientation_error <= ori_tol) if check_orientation else True
        return {
            "success": bool(within_position and within_orientation),
            "position_error_m": position_error,
            "orientation_error_rad": orientation_error,
            "within_position": bool(within_position),
            "within_orientation": bool(within_orientation),
            "frame_id": target.frame_id,
        }

    def verify(self, result, context=None):
        ok = isinstance(result.get("success"), bool) and np.isfinite(
            float(result.get("position_error_m", float("nan"))))
        return VerificationInfo(ok, {"has_success": ok})


class EvaluateTaskSuccessSkill(BaseSkill):
    @classmethod
    def build_metadata(cls):
        return SkillMetadata(
            skill_id="feedback.evaluate_task_success", name="Evaluate Task Success",
            description="汇总多项检查结果，按必需项判定任务整体是否成功",
            category=SkillCategory.FEEDBACK, level=SkillLevel.L2,
            inputs={"checks": "list"},
            parameter_specs=(SkillParameter(
                "required_checks", "list", required=False, allows_none=True,
                description="必须通过的检查名列表；缺省时所有检查均为必需",
            ),),
            outputs={"success": "bool", "total": "int", "passed": "int", "failed": "int",
                     "failed_checks": "list", "required_checks": "list"},
            output_semantics={"success": "所有必需检查均为 True",
                              "failed_checks": "必需检查中 success=False 的名称列表"},
            unsupported_conditions=("checks 不是非空列表", "检查项缺少 name/success",
                                    "required_checks 引用了不存在的检查", "检查名重复"),
            success_criteria=("计数一致且 success 等于必需项全通过",),
            scope="纯结果聚合；不重新执行或验证物理任务",
            implementation_type=ImplementationType.RULE, tags=["verification", "aggregation"],
        )

    def execute(self, inputs, context):
        checks = inputs["checks"]
        if not isinstance(checks, list) or not checks:
            raise ValidationError("checks 必须为非空列表")
        names, normalized = [], {}
        for item in checks:
            if not isinstance(item, dict):
                raise ValidationError("每个检查项必须为字典")
            name, success = item.get("name"), item.get("success")
            if not isinstance(name, str) or not name.strip():
                raise ValidationError("检查项缺少非空 name")
            if not isinstance(success, bool):
                raise ValidationError("检查项 success 必须为 bool", name=name)
            if name in normalized:
                raise ValidationError("检查名重复", name=name)
            names.append(name)
            normalized[name] = success
        required = inputs.get("required_checks") or names
        if not isinstance(required, list) or any(not isinstance(n, str) for n in required):
            raise ValidationError("required_checks 必须为字符串列表")
        missing = [n for n in required if n not in normalized]
        if missing:
            raise ValidationError("required_checks 引用了不存在的检查", missing=missing)
        failed = [n for n in required if not normalized[n]]
        passed = sum(1 for n in names if normalized[n])
        success = not failed
        if context is not None:
            context.set("task_success", success)
        return {
            "success": bool(success), "total": len(names), "passed": int(passed),
            "failed": len(names) - int(passed), "failed_checks": failed,
            "required_checks": list(required),
        }

    def verify(self, result, context=None):
        ok = (isinstance(result.get("success"), bool)
              and result.get("total") == result.get("passed", -1) + result.get("failed", -1))
        return VerificationInfo(ok, {"counts_consistent": ok})


class DetectObjectSlippageSkill(BaseSkill):
    @classmethod
    def build_metadata(cls):
        return SkillMetadata(
            skill_id="feedback.detect_object_slippage", name="Detect Object Slippage",
            description="比较夹爪所持物体当前位姿与抓取时记录的期望位姿，判定是否滑落",
            category=SkillCategory.FEEDBACK, level=SkillLevel.L2,
            inputs={"object_id": "str", "expected_pose": "Pose"},
            parameter_specs=(SkillParameter(
                "tolerance_m", "float", required=False, default=0.005, unit="m",
                description="允许的位移上限", value_range=(1e-9, 1.0),
            ),),
            outputs={"slipped": "bool", "held": "bool", "assessable": "bool",
                     "displacement_m": "float", "tolerance_m": "float",
                     "object_position": "np.ndarray", "source": "str"},
            output_semantics={"slipped": "位移超过容差或夹爪声称持有但物体位姿缺失",
                              "assessable": "False 表示物体未被持有，无法评估滑动"},
            units={"displacement_m": "m", "tolerance_m": "m"},
            unsupported_conditions=("物体未被夹爪持有（返回 assessable=False）",
                                    "期望位姿与物体坐标系不一致"),
            success_criteria=("slipped 为 bool；可评估时 displacement 有限",),
            scope="基于 Mock/适配器状态的位置差分；不包含真实力觉或视觉滑移检测",
            implementation_type=ImplementationType.RULE, tags=["monitoring", "slippage"],
        )

    def execute(self, inputs, context):
        adapter = context.require_adapter()
        oid = inputs["object_id"]
        expected = inputs["expected_pose"]
        if not isinstance(expected, Pose) or not expected.valid:
            raise ValidationError("expected_pose 必须为有效 Pose")
        tolerance = float(inputs.get("tolerance_m", 0.005))
        if not np.isfinite(tolerance) or tolerance <= 0:
            raise ValidationError("tolerance_m 必须为正且有限", value=tolerance)

        state = adapter.get_robot_state()
        held = bool(state.gripper.is_gripping and state.gripper.object_id == oid)
        if not held:
            return {"slipped": False, "held": False, "assessable": False,
                    "displacement_m": None, "tolerance_m": tolerance,
                    "object_position": None, "source": adapter.source,
                    "failure_reason": "object_not_held"}
        pose = adapter.get_object_pose(oid)
        if pose is None:
            return {"slipped": True, "held": True, "assessable": True,
                    "displacement_m": None, "tolerance_m": tolerance,
                    "object_position": None, "source": adapter.source,
                    "failure_reason": "object_pose_missing"}
        if pose.frame_id != expected.frame_id:
            raise ConfigurationError("期望位姿与物体坐标系不一致",
                                     expected_frame=expected.frame_id,
                                     object_frame=pose.frame_id)
        displacement = float(np.linalg.norm(pose.position - expected.position))
        return {
            "slipped": bool(displacement > tolerance), "held": True, "assessable": True,
            "displacement_m": displacement, "tolerance_m": tolerance,
            "object_position": pose.position.copy(), "source": adapter.source,
        }

    def verify(self, result, context=None):
        ok = (isinstance(result.get("slipped"), bool)
              and isinstance(result.get("assessable"), bool))
        return VerificationInfo(ok, {"slippage_decision_valid": ok})


class DetectCollisionEventSkill(BaseSkill):
    """比较执行前后物体集合，检测新出现/解除的包围盒碰撞对。"""

    @classmethod
    def build_metadata(cls):
        return SkillMetadata(
            skill_id="feedback.detect_collision_event", name="Detect Collision Event",
            description="比较执行前后的物体集合，报告新出现、解除与持续的包围盒碰撞对",
            category=SkillCategory.FEEDBACK, level=SkillLevel.L2,
            inputs={"before_objects": "dict", "after_objects": "dict"},
            parameter_specs=(
                SkillParameter("padding_m", "float", required=False, default=0.0,
                               unit="m", value_range=(0.0, 1.0),
                               description="每个包围盒向外扩张的余量"),
                SkillParameter("frame_id", "str", required=False, default=None,
                               allows_none=True,
                               description="可选坐标系；提供时必须与物体坐标系一致"),
            ),
            outputs={"collision_event": "bool", "new_pairs": "list",
                     "resolved_pairs": "list", "persisting_pairs": "list",
                     "before_pair_count": "int", "after_pair_count": "int",
                     "frame_id": "str"},
            output_semantics={
                "collision_event": "执行后出现 before 中不存在的碰撞对时为 true",
                "new_pairs": "after - before 的碰撞对",
                "resolved_pairs": "before - after 的碰撞对",
                "persisting_pairs": "before 与 after 的交集",
                "before_pair_count": "执行前碰撞对数量",
                "after_pair_count": "执行后碰撞对数量",
                "frame_id": "比较所用坐标系",
            },
            units={"padding_m": "m"},
            frame_requirement="before_objects 与 after_objects 的所有位姿必须处于同一坐标系。",
            unsupported_conditions=("物体集合坐标系不一致", "物体不是有效 ObjectState"),
            success_criteria=("new/resolved/persisting 三组与前后碰撞对集合一致",),
            scope="基于 ObjectState 有向包围盒的状态差分；不接入碰撞引擎或事件流。",
            math_formula="P(t)={pairs colliding}; new=P(after)-P(before); resolved=P(before)-P(after)",
            algorithm="分别对前后物体集合做 OBB SAT，比较碰撞对集合。",
            exceptions=("VALIDATION_ERROR: 物体集合或坐标系统不一致",),
            examples=({"inputs": {
                "before_objects": {"a": {"$type": "ObjectState", "object_id": "a",
                                         "pose": {"$type": "Pose", "position": [0, 0, 0],
                                                  "frame_id": "base"},
                                         "dimensions": [0.1, 0.1, 0.1]},
                                   "b": {"$type": "ObjectState", "object_id": "b",
                                         "pose": {"$type": "Pose", "position": [0.5, 0, 0],
                                                  "frame_id": "base"},
                                         "dimensions": [0.1, 0.1, 0.1]}},
                "after_objects": {"a": {"$type": "ObjectState", "object_id": "a",
                                        "pose": {"$type": "Pose", "position": [0, 0, 0],
                                                 "frame_id": "base"},
                                        "dimensions": [0.1, 0.1, 0.1]},
                                  "b": {"$type": "ObjectState", "object_id": "b",
                                        "pose": {"$type": "Pose", "position": [0.05, 0, 0],
                                                 "frame_id": "base"},
                                        "dimensions": [0.1, 0.1, 0.1]}}},
                "outputs": {"collision_event": True}},
                      ),
            implementation_type=ImplementationType.RULE,
            tags=["collision", "event", "monitoring"],
        )

    def execute(self, inputs, context):
        before = inputs["before_objects"]
        after = inputs["after_objects"]
        for label, objects in (("before_objects", before), ("after_objects", after)):
            if not isinstance(objects, dict):
                raise ValidationError(f"{label} 必须为 object_id → ObjectState 字典")
            for name, obj in objects.items():
                if not isinstance(obj, ObjectState) or not obj.valid:
                    raise ValidationError(f"{label} 的值必须为有效 ObjectState", object_id=name)
        padding = float(inputs.get("padding_m", 0.0))
        if not np.isfinite(padding) or padding < 0:
            raise ValidationError("padding_m 必须为非负有限值")
        all_objects = list(before.values()) + list(after.values())
        frames = {obj.pose.frame_id for obj in all_objects}
        if len(frames) > 1:
            raise ValidationError("碰撞事件检测要求前后物体处于同一坐标系",
                                  frames=sorted(frames))
        object_frame = next(iter(frames), "unknown")
        requested_frame = inputs.get("frame_id")
        if requested_frame is not None:
            if not isinstance(requested_frame, str) or not requested_frame.strip():
                raise ValidationError("frame_id 必须为非空字符串或 None")
            if all_objects and requested_frame != object_frame:
                raise ValidationError("frame_id 与物体坐标系不一致",
                                      expected=object_frame, actual=requested_frame)
            object_frame = requested_frame
        before_pairs = set(collision_pairs(before, padding))
        after_pairs = set(collision_pairs(after, padding))
        new_pairs = sorted(after_pairs - before_pairs)
        resolved = sorted(before_pairs - after_pairs)
        persisting = sorted(before_pairs & after_pairs)
        return {
            "collision_event": bool(new_pairs),
            "new_pairs": [[a, b] for a, b in new_pairs],
            "resolved_pairs": [[a, b] for a, b in resolved],
            "persisting_pairs": [[a, b] for a, b in persisting],
            "before_pair_count": len(before_pairs),
            "after_pair_count": len(after_pairs),
            "frame_id": object_frame,
        }

    def verify(self, result, context=None):
        groups = ("new_pairs", "resolved_pairs", "persisting_pairs")
        ok = (isinstance(result.get("collision_event"), (bool, np.bool_))
              and all(isinstance(result.get(name), list) for name in groups)
              and result.get("collision_event") == bool(result.get("new_pairs")))
        return VerificationInfo(bool(ok), {"collision_event_consistent": bool(ok)})


class VerifyInsertionSkill(BaseSkill):
    """按插入方向、同轴度、横向偏移与插入深度验证装配插入结果。"""

    @classmethod
    def build_metadata(cls):
        return SkillMetadata(
            skill_id="feedback.verify_insertion", name="Verify Insertion",
            description="按同轴度、横向偏移与插入深度验证物体是否已插入目标",
            category=SkillCategory.FEEDBACK, level=SkillLevel.L2,
            inputs={"inserted_object": "ObjectState", "receptacle": "ObjectState",
                    "approach_direction": "np.ndarray"},
            parameter_specs=(
                SkillParameter("insertion_axis", "np.ndarray", required=False,
                               default=np.array([0.0, 0.0, 1.0]),
                               description="两个物体局部坐标中的插入轴方向"),
                SkillParameter("axis_tolerance_rad", "float", required=False, default=0.05,
                               unit="rad", value_range=(1e-9, 3.141592653589793),
                               description="同轴度允许的最大夹角"),
                SkillParameter("position_tolerance_m", "float", required=False, default=0.005,
                               unit="m", value_range=(1e-9, 1.0),
                               description="垂直于插入方向的最大横向偏移"),
                SkillParameter("min_insertion_depth_m", "float", required=False, default=0.005,
                               unit="m", value_range=(0.0, 10.0),
                               description="判定插入成功的最小深度"),
            ),
            outputs={"inserted": "bool", "aligned": "bool", "position_ok": "bool",
                     "depth_ok": "bool", "axis_error_rad": "float",
                     "lateral_offset_m": "float", "insertion_depth_m": "float",
                     "reason": "str", "frame_id": "str",
                     "axis_tolerance_rad": "float", "position_tolerance_m": "float",
                     "min_insertion_depth_m": "float"},
            output_semantics={
                "inserted": "aligned 且 position_ok 且 depth_ok",
                "aligned": "两物体局部插入轴夹角 <= axis_tolerance_rad",
                "position_ok": "垂直于插入方向的横向偏移 <= position_tolerance_m",
                "depth_ok": "insertion_depth_m >= min_insertion_depth_m",
                "axis_error_rad": "两物体局部插入轴的最小夹角（rad）",
                "lateral_offset_m": "两物体中心差在垂直于插入方向平面上的投影长度",
                "insertion_depth_m": "插入物体中心沿接近方向越过目标近端面的有符号距离",
                "reason": "ok 或首个失败项 axis_misaligned / lateral_offset / insufficient_depth",
                "frame_id": "两个物体共同的坐标系",
                "axis_tolerance_rad": "本次使用的同轴度容差",
                "position_tolerance_m": "本次使用的横向偏移容差",
                "min_insertion_depth_m": "本次使用的最小插入深度",
            },
            units={"axis_tolerance_rad": "rad", "position_tolerance_m": "m",
                   "min_insertion_depth_m": "m", "axis_error_rad": "rad",
                   "lateral_offset_m": "m", "insertion_depth_m": "m"},
            frame_requirement="inserted_object 与 receptacle 的 pose.frame_id 必须相同；"
                              "approach_direction 在该坐标系中表达。",
            unsupported_conditions=("物体坐标系不一致", "approach_direction/insertion_axis 为零向量",
                                    "无插入几何模型或传感器时不代表真实装配成功"),
            success_criteria=("三项布尔均按几何量计算，inserted 等于三者逻辑与",),
            scope=("仅验证几何关系（OBB 中心、尺寸、方向）；不执行插入动作、不做接触力或"
                   "真实装配质量评估。"),
            math_formula=("axis_err=acos(|a_ins·a_rec|); lateral=||Δ-(Δ·u)u||; "
                          "depth=Δ·u+h_rec(u)"),
            algorithm="把局部插入轴变换到共同坐标系，计算夹角、横向偏移与沿接近方向的深度。",
            exceptions=("VALIDATION_ERROR: 物体/方向/容差非法",),
            examples=({"inputs": {
                "inserted_object": {"$type": "ObjectState", "object_id": "peg",
                                    "pose": {"$type": "Pose", "position": [0, 0, 0.05],
                                             "frame_id": "base"},
                                    "dimensions": [0.02, 0.02, 0.10]},
                "receptacle": {"$type": "ObjectState", "object_id": "hole",
                               "pose": {"$type": "Pose", "position": [0, 0, 0],
                                        "frame_id": "base"},
                               "dimensions": [0.08, 0.08, 0.04]},
                "approach_direction": [0, 0, -1]},
                "outputs": {"inserted": True}},
                      ),
            implementation_type=ImplementationType.SOLVER,
            tags=["assembly", "insertion", "verification"],
        )

    def execute(self, inputs, context):
        inserted = inputs["inserted_object"]
        receptacle = inputs["receptacle"]
        for label, obj in (("inserted_object", inserted), ("receptacle", receptacle)):
            if not isinstance(obj, ObjectState) or not obj.valid:
                raise ValidationError(f"{label} 必须为有效 ObjectState")
        if inserted.pose.frame_id != receptacle.pose.frame_id:
            raise ValidationError("插入物体与目标坐标系不一致",
                                  inserted_frame=inserted.pose.frame_id,
                                  receptacle_frame=receptacle.pose.frame_id)
        approach = self._unit_vector(inputs["approach_direction"], "approach_direction")
        axis = self._unit_vector(inputs.get("insertion_axis", [0.0, 0.0, 1.0]),
                                 "insertion_axis")
        axis_tolerance = float(inputs.get("axis_tolerance_rad", 0.05))
        position_tolerance = float(inputs.get("position_tolerance_m", 0.005))
        min_depth = float(inputs.get("min_insertion_depth_m", 0.005))
        for name, value, lower, upper in (
                ("axis_tolerance_rad", axis_tolerance, 0.0, np.pi),
                ("position_tolerance_m", position_tolerance, 0.0, 1.0),
                ("min_insertion_depth_m", min_depth, -1e-12, 10.0)):
            if not np.isfinite(value) or value <= lower or value > upper:
                raise ValidationError(f"{name} 超出允许范围", value=value)

        R_ins = quat_to_rotmat(np.asarray(inserted.pose.orientation, dtype=float))
        R_rec = quat_to_rotmat(np.asarray(receptacle.pose.orientation, dtype=float))
        axis_ins = R_ins @ axis
        axis_rec = R_rec @ axis
        dot = float(np.clip(abs(np.dot(axis_ins, axis_rec)), -1.0, 1.0))
        axis_error = float(np.arccos(dot))

        delta = np.asarray(inserted.pose.position, dtype=float) - np.asarray(
            receptacle.pose.position, dtype=float)
        lateral_vec = delta - float(np.dot(delta, approach)) * approach
        lateral = float(np.linalg.norm(lateral_vec))

        half_rec = np.asarray(receptacle.dimensions, dtype=float) / 2.0
        local_approach = R_rec.T @ approach
        receptacle_radius = float(np.sum(np.abs(local_approach) * half_rec))
        depth = float(np.dot(delta, approach) + receptacle_radius)

        aligned = bool(axis_error <= axis_tolerance)
        position_ok = bool(lateral <= position_tolerance)
        depth_ok = bool(depth >= min_depth)
        inserted_ok = bool(aligned and position_ok and depth_ok)
        if not aligned:
            reason = "axis_misaligned"
        elif not position_ok:
            reason = "lateral_offset"
        elif not depth_ok:
            reason = "insufficient_depth"
        else:
            reason = "ok"
        return {
            "inserted": inserted_ok, "aligned": aligned, "position_ok": position_ok,
            "depth_ok": depth_ok, "axis_error_rad": axis_error,
            "lateral_offset_m": lateral, "insertion_depth_m": depth,
            "reason": reason, "frame_id": inserted.pose.frame_id,
            "axis_tolerance_rad": axis_tolerance,
            "position_tolerance_m": position_tolerance,
            "min_insertion_depth_m": min_depth,
        }

    @staticmethod
    def _unit_vector(value, name: str) -> np.ndarray:
        vector = np.asarray(value, dtype=float)
        if vector.shape != (3,) or not np.all(np.isfinite(vector)):
            raise ValidationError(f"{name} 必须为有限三维向量")
        norm = float(np.linalg.norm(vector))
        if norm <= 1e-12:
            raise ValidationError(f"{name} 不得为零向量")
        return vector / norm

    def verify(self, result, context=None):
        flags = ("inserted", "aligned", "position_ok", "depth_ok")
        ok = (all(isinstance(result.get(name), (bool, np.bool_)) for name in flags)
              and result.get("inserted") == (
                  result.get("aligned") and result.get("position_ok")
                  and result.get("depth_ok"))
              and np.isfinite(result.get("axis_error_rad", np.nan))
              and np.isfinite(result.get("lateral_offset_m", np.nan))
              and np.isfinite(result.get("insertion_depth_m", np.nan)))
        return VerificationInfo(bool(ok), {"insertion_assessment_consistent": bool(ok)})
