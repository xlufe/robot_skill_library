"""Cube Stack 复合技能：源物体堆叠到目标物体上方。

能力边界：真实堆叠需要 Z 轴升降能力。planar_revolute 平面臂不支持，
本技能明确返回「能力不支持」。如需验证三维任务编排，使用独立的
TaskStateSimulator（execution_mode=task_state_simulation），并在结果中标注，
不得与机器人运动学执行混淆。

约定：ObjectState.pose 表示物体中心。堆叠目标中心 =
target_z + target_height/2 + source_height/2。
"""
from __future__ import annotations

import numpy as np

from core import BaseSkill, SkillMetadata, SkillCategory, SkillLevel, ImplementationType, Pose, VerificationInfo
from core.exceptions import ConfigurationError
from workflows._common import call_skill, WorkflowError


class CubeStackSkill(BaseSkill):
    _motion_skills = (
        "planning.compute_grasp_pose", "planning.solve_constrained_ik", "planning.plan_trajectory",
        "execution.execute_trajectory", "execution.grasp", "feedback.verify_grasp",
        "planning.compute_lift_pose", "execution.place",
    )

    @classmethod
    def build_metadata(cls):
        return SkillMetadata(
            skill_id="workflow.cube_stack", name="Cube Stack",
            description="方块堆叠（需要 vertical_motion，或显式 task_state_simulation 模式）",
            category=SkillCategory.PLANNING, level=SkillLevel.L3,
            inputs={"source_id": "str", "target_id": "str"},
            conditional_required_capabilities={
                "kinematics": ("translation_z", "grasping"),
                "task_state_simulation": (),
            },
            unsupported_conditions=("源物体与目标为同一对象", "运动学模式下不支持垂直抬升", "堆叠验证失败"),
            success_criteria=("源物体位于目标物体上方且无穿透，或任务级模拟状态满足堆叠关系",),
            outputs={"success": "bool", "steps": "list", "stack_pose": "object",
                     "verification": "dict", "execution_mode": "str", "failure_reason": "str"},
            skill_dependencies=("perception.detect_object", "perception.estimate_object_pose",
                                "decision.select_grasp_strategy", "feedback.verify_stack", *cls._motion_skills),
            conditional_skill_dependencies=cls._motion_skills,
            scope="任务级状态模拟可验证编排；运动学分支需要垂直运动能力",
            required_state=("robot_model", "robot_adapter", "world_state"),
            implementation_type=ImplementationType.COMPOSITE, tags=["composite", "stack"],
        )

    def execute(self, inputs, context):
        executor = context.require_executor()
        adapter = context.require_adapter()
        model = context.require_model()
        steps = []
        source_id, target_id = inputs["source_id"], inputs["target_id"]
        if source_id == target_id:
            raise ConfigurationError("不能把物体堆叠到自身", object_id=source_id)

        # 能力判定：区分「机器人运动学执行」与「任务级状态模拟」
        simulator = getattr(context, "task_simulator", None)
        if simulator is not None:
            execution_mode = "task_state_simulation"
        else:
            missing = model.capabilities.missing("vertical_motion")
            if missing:
                raise ConfigurationError(
                    "Cube Stack 需要 vertical_motion 能力，当前机器人不支持（可用 TaskStateSimulator 做任务级模拟）",
                    failure_reason="capability_unsupported: vertical_motion",
                    missing=list(missing), execution_mode=model.capabilities.execution_mode,
                )
            execution_mode = model.capabilities.execution_mode
            executor.registry.require_branch_dependencies(self.metadata.skill_id, "robot_motion", self._motion_skills)

        # 1. 感知
        detect = call_skill(executor, context, "perception.detect_object", {})
        steps.append("perception.detect_object")
        objects = detect.outputs["objects"]
        for oid in (source_id, target_id):
            if oid not in objects:
                raise WorkflowError("堆叠所需方块不存在", object_id=oid)
        src_pose = call_skill(executor, context, "perception.estimate_object_pose",
                              {"object_id": source_id}).outputs["pose"]
        tgt_pose = call_skill(executor, context, "perception.estimate_object_pose",
                              {"object_id": target_id}).outputs["pose"]
        steps.append("perception.estimate_object_pose(x2)")

        # 2. 决策策略
        strategy = call_skill(executor, context, "decision.select_grasp_strategy", {
            "object_state": objects[source_id],
        }).outputs["strategy"]
        steps.append("decision.select_grasp_strategy")

        # 堆叠目标中心：按双方实际尺寸计算
        src_h = float(objects[source_id].dimensions[2])
        tgt_h = float(objects[target_id].dimensions[2])
        stack_z = tgt_pose.position[2] + tgt_h / 2 + src_h / 2
        stack_pose = Pose(
            np.array([tgt_pose.position[0], tgt_pose.position[1], stack_z]),
            tgt_pose.orientation, frame_id="base",
        )
        context.set("stack_pose", stack_pose)

        # 3. 任务级状态模拟模式：显式声明，不经过运动学执行
        if simulator is not None:
            g = simulator.task_grasp(source_id)
            if not g.success:
                return {"success": False, "steps": steps + ["simulator.task_grasp"],
                        "stack_pose": stack_pose, "verification": {"error": g.error},
                        "execution_mode": execution_mode, "failure_reason": "grasp_failed"}
            steps.append("simulator.task_grasp")
            p = simulator.task_move_and_place(source_id, stack_pose)
            if not p.success:
                return {"success": False, "steps": steps + ["simulator.task_move_and_place"],
                        "stack_pose": stack_pose, "verification": {"error": p.error},
                        "execution_mode": execution_mode, "failure_reason": "place_failed"}
            steps.append("simulator.task_move_and_place")

            check = call_skill(executor, context, "feedback.verify_stack", {
                "source_id": source_id, "target_id": target_id,
                "tolerance_m": 0.02, "penetration_tolerance_m": 0.002,
            })
            steps.append("feedback.verify_stack")
            success = bool(check.outputs["success"])
            return {"success": success, "steps": steps, "stack_pose": stack_pose,
                    "verification": check.outputs, "execution_mode": execution_mode,
                    "failure_reason": "" if success else "stack_verification_failed"}

        # 4. 机器人运动学执行（仅支持 vertical_motion 的适配器可到达）
        grasp_pose = call_skill(executor, context, "planning.compute_grasp_pose", {
            "object_pose": src_pose, "strategy": strategy,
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
        executor.execute("execution.grasp", {"object_id": source_id}, context)
        steps.append("execution.grasp")
        verify = executor.execute("feedback.verify_grasp", {"object_id": source_id}, context)
        steps.append("feedback.verify_grasp")
        if not verify.success or not verify.outputs["success"]:
            return {"success": False, "steps": steps, "stack_pose": stack_pose,
                    "verification": {}, "execution_mode": execution_mode,
                    "failure_reason": "grasp_failed"}

        # 抬升 + 放置在堆叠位姿
        lift = call_skill(executor, context, "planning.compute_lift_pose", {
            "object_pose": src_pose, "lift_height_m": src_h,
        }).outputs["lift_pose"]
        steps.append("planning.compute_lift_pose")
        lift_ik = call_skill(executor, context, "planning.solve_constrained_ik", {"target_pose": lift})
        steps.append("planning.solve_constrained_ik(lift)")
        call_skill(executor, context, "execution.execute_trajectory", {
            "trajectory": call_skill(executor, context, "planning.plan_trajectory", {
                "start_joints": adapter.get_joint_positions().values,
                "goal_joints": lift_ik.outputs["joint_positions"], "steps": 5,
            }).outputs["trajectory"],
        })
        steps.append("execution.execute_trajectory(lift)")
        place_ik = call_skill(executor, context, "planning.solve_constrained_ik", {"target_pose": stack_pose})
        place_traj = call_skill(executor, context, "planning.plan_trajectory", {
            "start_joints": adapter.get_joint_positions().values,
            "goal_joints": place_ik.outputs["joint_positions"], "steps": 5,
        }).outputs["trajectory"]
        call_skill(executor, context, "execution.execute_trajectory", {"trajectory": place_traj})
        steps.append("execution.execute_trajectory(place)")
        call_skill(executor, context, "execution.place", {
            "object_id": source_id, "target_pose": stack_pose,
        })
        steps.append("execution.place")
        check = call_skill(executor, context, "feedback.verify_stack", {
            "source_id": source_id, "target_id": target_id,
            "tolerance_m": 0.02, "penetration_tolerance_m": 0.002,
        })
        steps.append("feedback.verify_stack")
        success = bool(check.outputs["success"])
        return {"success": success, "steps": steps, "stack_pose": stack_pose,
                "verification": check.outputs, "execution_mode": execution_mode,
                "failure_reason": "" if success else "stack_verification_failed"}

    def verify(self, result, context=None):
        ok = isinstance(result.get("success"), bool) and "failure_reason" in result
        return VerificationInfo(ok, {"result_structured": ok})
