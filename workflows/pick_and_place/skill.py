"""Pick-and-Place 复合技能：真正打通 Perception→Decision→Planning→Execution→Feedback。"""
from __future__ import annotations

from core import BaseSkill, SkillMetadata, SkillCategory, SkillLevel, ImplementationType, VerificationInfo
from workflows._common import call_skill, WorkflowError


class PickAndPlaceSkill(BaseSkill):
    _diagnosis_skills = ("feedback.diagnose_failure",)

    @classmethod
    def build_metadata(cls):
        return SkillMetadata(
            skill_id="workflow.pick_and_place", name="Pick and Place",
            description="抓取物体并放置到目标位姿（使用规划输出，物体状态可验证）",
            category=SkillCategory.PLANNING, level=SkillLevel.L3,
            inputs={"object_id": "str", "target_pose": "Pose"},
            required_capabilities=("grasping", "translation_xy"),
            unsupported_conditions=("目标物体不存在", "目标位姿不可达", "抓取或放置验证失败"),
            success_criteria=("物体被真实搬运到目标位姿容差内并释放",),
            outputs={"success": "bool", "steps": "list", "placement_error_m": "float",
                     "object_position": "np.ndarray"},
            skill_dependencies=("perception.detect_object", "decision.select_target_object",
                                "decision.select_grasp_strategy", "planning.compute_grasp_pose",
                                "planning.solve_constrained_ik", "planning.plan_trajectory",
                                "execution.execute_trajectory", "execution.grasp", "execution.place",
                                "feedback.verify_grasp", "feedback.verify_placement", *cls._diagnosis_skills),
            conditional_skill_dependencies=cls._diagnosis_skills,
            required_state=("robot_model", "robot_adapter", "world_state"),
            implementation_type=ImplementationType.COMPOSITE, tags=["composite", "pick_place"],
        )

    def execute(self, inputs, context):
        executor = context.require_executor()
        adapter = context.require_adapter()
        steps, oid, target = [], inputs["object_id"], inputs["target_pose"]

        def plan_and_execute(pose, label):
            """规划 → 轨迹 → 执行：关节解由 Planning 产生，Execution 直接使用。"""
            ik = call_skill(executor, context, "planning.solve_constrained_ik", {"target_pose": pose})
            steps.append(f"planning.solve_constrained_ik({label})")
            traj = call_skill(executor, context, "planning.plan_trajectory", {
                "start_joints": adapter.get_joint_positions().values,
                "goal_joints": ik.outputs["joint_positions"], "steps": 5,
            })
            steps.append(f"planning.plan_trajectory({label})")
            call_skill(executor, context, "execution.execute_trajectory", {
                "trajectory": traj.outputs["trajectory"],
            })
            steps.append(f"execution.execute_trajectory({label})")
            return ik

        # 1. 感知 + 决策（策略真正使用）
        detect = call_skill(executor, context, "perception.detect_object", {})
        steps.append("perception.detect_object")
        objects = detect.outputs["objects"]
        if oid not in objects:
            raise WorkflowError("目标物体不存在", object_id=oid, available=list(objects))
        call_skill(executor, context, "decision.select_target_object", {"objects": objects})
        steps.append("decision.select_target_object")
        strategy = call_skill(executor, context, "decision.select_grasp_strategy", {
            "object_state": objects[oid],
        }).outputs["strategy"]
        steps.append("decision.select_grasp_strategy")

        # 前置可达性检查
        try:
            call_skill(executor, context, "planning.solve_constrained_ik", {"target_pose": target})
            steps.append("planning.solve_constrained_ik(precheck)")
        except WorkflowError as exc:
            executor.registry.require_branch_dependencies(self.metadata.skill_id, "target_unreachable", self._diagnosis_skills)
            call_skill(executor, context, "feedback.diagnose_failure", {
                "failed_skill_id": "planning.solve_constrained_ik", "error": exc.detail,
            })
            steps.append("feedback.diagnose_failure")
            return {"success": False, "steps": steps, "placement_error_m": float("inf"),
                    "object_position": None, "failure_reason": "target_unreachable"}

        # 2. 抓取：先执行抓取轨迹，再闭合夹爪，最后验证
        grasp_pose = call_skill(executor, context, "planning.compute_grasp_pose", {
            "object_pose": objects[oid].pose, "strategy": strategy,
        }).outputs["grasp_pose"]
        steps.append("planning.compute_grasp_pose")
        ik = plan_and_execute(grasp_pose, "grasp")

        # 首次抓取：正常路径必须在这里完成，不进入诊断/重试
        grasp = executor.execute("execution.grasp", {"object_id": oid}, context)
        steps.append("execution.grasp")
        verify = executor.execute("feedback.verify_grasp", {"object_id": oid}, context)
        steps.append("feedback.verify_grasp")
        grasp_ok = bool(
            grasp.success and verify.success and verify.outputs.get("success", False)
        )

        # 3. 失败恢复：仅首次抓取真实失败时进入；重试后必须再次验证
        if not grasp_ok:
            executor.registry.require_branch_dependencies(self.metadata.skill_id, "grasp_recovery", self._diagnosis_skills)
            failure_detail = grasp.error or verify.error or "首次抓取验证未通过"
            call_skill(executor, context, "feedback.diagnose_failure", {
                "failed_skill_id": "feedback.verify_grasp", "error": failure_detail,
            })
            steps.append("feedback.diagnose_failure")
            retry_grasp = executor.execute("execution.grasp", {"object_id": oid}, context)
            steps.append("execution.grasp(retry)")
            verify = executor.execute("feedback.verify_grasp", {"object_id": oid}, context)
            steps.append("feedback.verify_grasp(retry)")
            if not (retry_grasp.success and verify.success and verify.outputs.get("success", False)):
                return {"success": False, "steps": steps, "placement_error_m": float("inf"),
                        "object_position": None,
                        "failure_reason": "grasp_failed_after_retry", "error": verify.error}

        # 4. 放置：先确认仍持有指定物体，再执行放置轨迹
        state = adapter.get_robot_state()
        if not state.gripper.is_gripping or state.gripper.object_id != oid:
            return {"success": False, "steps": steps, "placement_error_m": float("inf"),
                    "object_position": None,
                    "failure_reason": "object_not_held_before_place"}
        plan_and_execute(target, "place")
        call_skill(executor, context, "execution.place", {
            "object_id": oid, "target_pose": target,
        })
        steps.append("execution.place")

        # 5. 放置验证：检查物体实际位置
        verify_place = executor.execute("feedback.verify_placement", {
            "object_id": oid, "target_pose": target, "tolerance_m": 0.01,
        }, context)
        steps.append("feedback.verify_placement")
        success = bool(verify_place.success and verify_place.outputs["success"])
        return {
            "success": success, "steps": steps,
            "placement_error_m": verify_place.outputs.get("position_error_m", float("inf")),
            "object_position": verify_place.outputs.get("object_position"),
            "grasp_error_m": ik.outputs["error_m"],
            "failure_reason": "" if success else "placement_verification_failed",
        }

    def verify(self, result, context=None):
        ok = result["success"] and len(result["steps"]) >= 12
        return VerificationInfo(ok, {"placement_verified": result["success"],
                                     "all_steps_called": len(result["steps"]) >= 12})
