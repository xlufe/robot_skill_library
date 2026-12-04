"""Cube Lift 复合技能：抓取并真实抬升方块。

能力边界：抬升需要机器人支持 Z 轴运动。planar_revolute 平面臂不具备该能力，
本技能明确返回「能力不支持」，不得仅凭 verify_grasp 成功判定 Lift 成功。
"""
from __future__ import annotations

from core import BaseSkill, SkillMetadata, SkillCategory, SkillLevel, ImplementationType, VerificationInfo, SkillParameter
from core.exceptions import ConfigurationError
from workflows._common import call_skill, WorkflowError


class CubeLiftSkill(BaseSkill):
    @classmethod
    def build_metadata(cls):
        return SkillMetadata(
            skill_id="workflow.cube_lift", name="Cube Lift",
            description="抓取并抬升方块（需要 vertical_motion 能力）",
            category=SkillCategory.PLANNING, level=SkillLevel.L3,
            inputs={"object_id": "str"},
            parameter_specs=(SkillParameter(
                "lift_height_m", "float", required=False, default=0.05, unit="m",
                description="抬升高度", value_range=(1e-9, 1.0),
            ),),
            required_capabilities=("translation_z", "grasping"),
            unsupported_conditions=("机器人不支持垂直抬升", "抓取失败", "物体未被持有"),
            success_criteria=("抓取验证通过且物体高度变化达到指定抬升量",),
            outputs={"success": "bool", "object_id": "str", "steps": "list",
                     "verification": "dict", "failure_reason": "str"},
            skill_dependencies=("perception.detect_object", "perception.estimate_object_pose",
                                "decision.select_grasp_strategy", "execution.grasp", "feedback.verify_grasp",
                                "planning.plan_trajectory", "execution.execute_trajectory",
                                "planning.compute_grasp_pose", "planning.solve_constrained_ik",
                                "planning.compute_lift_pose", "feedback.verify_lift"),
            required_state=("robot_model", "robot_adapter", "world_state"),
            implementation_type=ImplementationType.COMPOSITE, tags=["composite", "lift"],
        )

    def execute(self, inputs, context):
        executor = context.require_executor()
        adapter = context.require_adapter()
        model = context.require_model()
        steps, oid = [], inputs["object_id"]
        lift_height = float(inputs.get("lift_height_m", 0.05))

        # 能力前置检查：平面臂无真实 Z 抬升能力
        missing = model.capabilities.missing("vertical_motion")
        if missing:
            # 能力不支持必须明确失败，不得返回成功
            raise ConfigurationError(
                "Cube Lift 需要 vertical_motion 能力，当前机器人不支持",
                failure_reason="capability_unsupported: vertical_motion",
                missing=list(missing), execution_mode=model.capabilities.execution_mode,
                object_id=oid,
            )

        # 1. 感知
        detect = call_skill(executor, context, "perception.detect_object", {})
        steps.append("perception.detect_object")
        objects = detect.outputs["objects"]
        if oid not in objects:
            raise WorkflowError("目标物体不存在", object_id=oid)
        pose_res = call_skill(executor, context, "perception.estimate_object_pose", {"object_id": oid})
        steps.append("perception.estimate_object_pose")

        # 2. 决策策略
        strategy = call_skill(executor, context, "decision.select_grasp_strategy", {
            "object_state": objects[oid],
        }).outputs["strategy"]
        steps.append("decision.select_grasp_strategy")

        # 3. 抓取
        grasp_pose = call_skill(executor, context, "planning.compute_grasp_pose", {
            "object_pose": pose_res.outputs["pose"], "strategy": strategy,
        }).outputs["grasp_pose"]
        steps.append("planning.compute_grasp_pose")
        ik = call_skill(executor, context, "planning.solve_constrained_ik", {"target_pose": grasp_pose})
        steps.append("planning.solve_constrained_ik(grasp)")
        traj = call_skill(executor, context, "planning.plan_trajectory", {
            "start_joints": adapter.get_joint_positions().values,
            "goal_joints": ik.outputs["joint_positions"], "steps": 5,
        })
        steps.append("planning.plan_trajectory(grasp)")
        call_skill(executor, context, "execution.execute_trajectory", {"trajectory": traj.outputs["trajectory"]})
        steps.append("execution.execute_trajectory(grasp)")
        executor.execute("execution.grasp", {"object_id": oid}, context)
        steps.append("execution.grasp")
        verify_grasp = executor.execute("feedback.verify_grasp", {"object_id": oid}, context)
        steps.append("feedback.verify_grasp")
        if not verify_grasp.success or not verify_grasp.outputs["success"]:
            return {"success": False, "object_id": oid, "steps": steps,
                    "verification": {}, "failure_reason": "grasp_failed"}

        # 4. 抬升目标生成 + 规划 + 执行
        initial_z = float(adapter.get_object_pose(oid).position[2])
        lift_pose = call_skill(executor, context, "planning.compute_lift_pose", {
            "object_pose": adapter.get_object_pose(oid), "lift_height_m": lift_height,
        }).outputs["lift_pose"]
        steps.append("planning.compute_lift_pose")
        lift_ik = call_skill(executor, context, "planning.solve_constrained_ik", {"target_pose": lift_pose})
        steps.append("planning.solve_constrained_ik(lift)")
        lift_traj = call_skill(executor, context, "planning.plan_trajectory", {
            "start_joints": adapter.get_joint_positions().values,
            "goal_joints": lift_ik.outputs["joint_positions"], "steps": 5,
        })
        steps.append("planning.plan_trajectory(lift)")
        call_skill(executor, context, "execution.execute_trajectory", {"trajectory": lift_traj.outputs["trajectory"]})
        steps.append("execution.execute_trajectory(lift)")

        # 5. 高度验证：不能仅凭 grasp 成功判定 Lift 成功
        verify_lift = executor.execute("feedback.verify_lift", {
            "object_id": oid, "initial_height_m": initial_z, "required_lift_m": lift_height,
        }, context)
        steps.append("feedback.verify_lift")
        success = bool(verify_lift.success and verify_lift.outputs["success"])
        return {
            "success": success, "object_id": oid, "steps": steps,
            "verification": verify_lift.outputs if verify_lift.success else {"error": verify_lift.error},
            "failure_reason": "" if success else "lift_verification_failed",
        }

    def verify(self, result, context=None):
        # 能力不支持是明确的结果，不是验证失败；verify 只检查结构完整性
        ok = isinstance(result.get("success"), bool) and "failure_reason" in result
        return VerificationInfo(ok, {"result_structured": ok})
