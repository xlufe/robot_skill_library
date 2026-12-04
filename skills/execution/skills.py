"""skills.execution.skills — 执行技能（通过 RobotAdapter 接口，不绑定具体 SDK）。

职责：接收 Planning 输出（关节解 / 轨迹），调用 RobotAdapter 执行。
不在此重复求解 IK（P1-A）。
"""
from __future__ import annotations

import numpy as np

from core import (
    BaseSkill, SkillMetadata, SkillCategory, SkillLevel, ImplementationType,
    Pose, Trajectory, VerificationInfo, ValidationError, SkillParameter,
)


class MoveToPoseSkill(BaseSkill):
    @classmethod
    def build_metadata(cls):
        return SkillMetadata(
            skill_id="execution.move_to_pose", name="Move To Pose",
            description="移动到目标位姿；若提供规划关节解则直接执行，不重复 IK",
            category=SkillCategory.EXECUTION, level=SkillLevel.L2,
            inputs={"target_pose": "Pose"},
            parameter_specs=(SkillParameter(
                "joint_positions", "np.ndarray", required=False,
                description="Planning 给出的关节解；提供时直接执行，不再求解 IK",
            ),),
            required_capabilities=("translation_xy",),
            unsupported_conditions=("目标超出平面工作空间", "非恒等末端姿态目标"),
            success_criteria=("运动执行成功且 FK 回代误差在容差内",),
            outputs={"position_error_m": "float", "source_of_motion": "str"},
            implementation_type=ImplementationType.CONTROLLER, tags=["motion"],
        )

    def execute(self, inputs, context):
        adapter = context.require_adapter()
        # 优先使用 Planning 给出的关节解：规划与执行形成数据链
        planned_q = inputs.get("joint_positions")
        if planned_q is not None:
            move = adapter.move_to_joints(np.asarray(planned_q, dtype=float))
            source_of_motion = "planned_joint_positions"
        else:
            target = inputs["target_pose"]
            if not isinstance(target, Pose):
                raise ValidationError("target_pose 必须为 Pose")
            move = adapter.move_to_pose(target)
            source_of_motion = "adapter_ik"
        if not move.success:
            raise ValidationError("运动执行失败", detail=move.error, source_of_motion=source_of_motion)
        return {
            "position_error_m": move.outputs.get("position_error_m", 0.0),
            "source_of_motion": source_of_motion,
        }


class ExecuteTrajectorySkill(BaseSkill):
    @classmethod
    def build_metadata(cls):
        return SkillMetadata(
            skill_id="execution.execute_trajectory", name="Execute Trajectory",
            description="执行 Planning 生成的轨迹（关节或笛卡尔）",
            category=SkillCategory.EXECUTION, level=SkillLevel.L2,
            inputs={"trajectory": "Trajectory"},
            required_capabilities=("translation_xy",),
            unsupported_conditions=("轨迹含超出关节限位的点",),
            success_criteria=("轨迹所有点执行成功",),
            outputs={"steps": "int"},
            implementation_type=ImplementationType.CONTROLLER, tags=["trajectory"],
        )

    def execute(self, inputs, context):
        adapter = context.require_adapter()
        trajectory = inputs["trajectory"]
        if not isinstance(trajectory, Trajectory):
            raise ValidationError("trajectory 必须为 Trajectory 实例")
        result = adapter.execute_trajectory(trajectory)
        if not result.success:
            raise ValidationError("轨迹执行失败", detail=result.error)
        return {"steps": result.outputs.get("steps", len(trajectory))}


class GraspSkill(BaseSkill):
    @classmethod
    def build_metadata(cls):
        return SkillMetadata(
            skill_id="execution.grasp", name="Grasp",
            description="闭合夹爪抓取目标物体（经过存在性与距离检查）",
            category=SkillCategory.EXECUTION, level=SkillLevel.L2,
            inputs={"object_id": "str"},
            required_capabilities=("grasping",),
            unsupported_conditions=("物体不存在", "末端距物体超过 Mock 抓取容差", "夹爪已持有其他物体"),
            success_criteria=("夹爪持有指定物体且物体随末端附着",),
            outputs={"grasped": "bool", "object_id": "str", "distance_m": "float"},
            implementation_type=ImplementationType.CONTROLLER, tags=["manipulation"],
        )

    def execute(self, inputs, context):
        adapter = context.require_adapter()
        oid = inputs["object_id"]
        # 执行技能：抓取失败是执行失败，必须抛出异常而非返回 grasped=False 的成功结果
        result = adapter.close_gripper(oid)
        if not result.success:
            raise ValidationError("抓取执行失败", detail=result.error, object_id=oid)
        state = adapter.get_robot_state()
        grasped = bool(state.gripper.is_gripping and state.gripper.object_id == oid)
        if not grasped:
            raise ValidationError("抓取后夹爪未持有目标物体", object_id=oid)
        if context is not None:
            context.set("grasped_object_id", oid)
        return {
            "grasped": True, "object_id": oid,
            "distance_m": result.outputs.get("distance_m", 0.0),
        }


class PlaceSkill(BaseSkill):
    @classmethod
    def build_metadata(cls):
        return SkillMetadata(
            skill_id="execution.place", name="Place",
            description="释放前验证物体位置，verification_mode 默认 full_3d，可显式选择 xy_position",
            category=SkillCategory.EXECUTION, level=SkillLevel.L2,
            inputs={"object_id": "str", "target_pose": "Pose"},
            parameter_specs=(
                SkillParameter("joint_positions", "np.ndarray", required=False,
                               description="已规划的关节目标，提供时直接执行不重复 IK"),
                SkillParameter("tolerance_m", "float", required=False, default=0.01, unit="m",
                               description="释放前物体位置与目标位姿的容差", value_range=(1e-9, 1.0)),
                SkillParameter("verification_mode", "str", required=False, default="full_3d",
                               description="full_3d 检查完整三维；xy_position 仅检查平面"),
            ),
            required_capabilities=("grasping",),
            conditional_required_capabilities={"planned_motion": ("translation_xy",), "release_only": ()},
            unsupported_conditions=("夹爪为空", "持有物体与输入 ID 不一致",
                                    "物体未到达目标容差内", "坐标系不一致"),
            success_criteria=("指定物体已释放且释放前位置误差在容差内",),
            outputs={"released": "bool", "object_id": "str",
                     "object_position": "np.ndarray", "position_error_m": "float",
                     "verification_mode": "str", "z_checked": "bool", "z_error_m": "float"},
            implementation_type=ImplementationType.CONTROLLER, tags=["manipulation"],
        )

    def execute(self, inputs, context):
        adapter = context.require_adapter()
        oid = inputs["object_id"]
        target = inputs["target_pose"]
        tolerance = float(inputs.get("tolerance_m", 0.01))
        if not np.isfinite(tolerance) or tolerance <= 0:
            raise ValidationError("tolerance_m 必须为正且有限")

        # 前置条件 1：必须持有指定物体（执行前提，优先于目标位姿校验）
        state = adapter.get_robot_state()
        if not state.gripper.is_gripping:
            raise ValidationError("夹爪为空，允许执行 Place 的前提不成立")
        if state.gripper.object_id != oid:
            raise ValidationError("夹爪持有的物体与输入不一致",
                                  held=state.gripper.object_id, requested=oid)

        mode = inputs.get("verification_mode", "full_3d")
        if not isinstance(mode, str) or mode not in ("full_3d", "xy_position"):
            raise ValidationError("不支持的 verification_mode", mode=mode)
        if not isinstance(target, Pose) or not target.valid:
            raise ValidationError("target_pose 必须为有效的 Pose")
        if np.shape(target.position) != (3,) or not np.all(np.isfinite(target.position)):
            raise ValidationError("target_pose 的位置必须是有限的三维向量")
        # 两种模式均只验证位置；恒等四元数（含等价负号）表示无姿态约束。
        if np.shape(target.orientation) != (4,) or not np.allclose(
            np.abs(target.orientation), [0, 0, 0, 1], atol=1e-6, rtol=0
        ):
            raise ValidationError("放置位置验证不支持末端姿态约束")

        def observed_pose():
            pose = adapter.get_object_pose(oid)
            if not isinstance(pose, Pose) or not pose.valid:
                raise ValidationError("目标物体位姿缺失或无效", object_id=oid)
            if pose.frame_id != target.frame_id:
                raise ValidationError("物体与目标位姿坐标系不一致，拒绝放置",
                                      object_frame=pose.frame_id, target_frame=target.frame_id)
            if np.shape(pose.position) != (3,) or not np.all(np.isfinite(pose.position)):
                raise ValidationError("物体位置必须是有限的三维向量", object_id=oid)
            return pose

        obj_pose = observed_pose()
        if target.frame_id not in ("base", "world"):
            raise ValidationError("目标位姿坐标系无效", target_frame=target.frame_id)

        # 运动：优先使用已规划的关节解（不重复 IK）
        planned_q = inputs.get("joint_positions")
        if planned_q is not None:
            move = adapter.move_to_joints(np.asarray(planned_q, dtype=float))
            if not move.success:
                raise ValidationError("执行规划运动失败", detail=move.error)
            # 关节运动后刷新物体位姿（物体随末端移动）
            obj_pose = observed_pose()

        # 目标位姿必须真正使用：释放前校验物体已到达目标容差内
        diff = obj_pose.position - target.position
        z_checked = mode == "full_3d"
        z_error = float(abs(diff[2]))
        error = float(np.linalg.norm(diff if z_checked else diff[:2]))
        if error > tolerance:
            raise ValidationError(
                "物体尚未到达目标位姿，拒绝释放",
                object_id=oid, position_error_m=error, tolerance_m=tolerance,
                verification_mode=mode, z_checked=z_checked, z_error_m=z_error,
                actual_position=obj_pose.position.tolist(),
                target_position=target.position.tolist(),
            )

        # 释放：open_gripper 不接受目标坐标，物体位置由运动状态推导
        opened = adapter.open_gripper()
        if not opened.success:
            raise ValidationError("夹爪释放失败", detail=opened.error)
        released_id = opened.outputs.get("released_object_id")
        after = adapter.get_robot_state()
        released = (not after.gripper.is_gripping) and released_id == oid
        if not released:
            raise ValidationError("释放后物体状态异常", released_id=released_id, expected=oid)
        final_pose = adapter.get_object_pose(oid)
        if context is not None:
            context.set("released", True)
            context.set("placed_object_id", oid)
        return {
            "released": True, "object_id": oid,
            "object_position": final_pose.position.copy() if final_pose else None,
            "position_error_m": error, "verification_mode": mode,
            "z_checked": z_checked, "z_error_m": z_error,
        }
