"""skills.decision.skills — 规则式决策技能（第一阶段不使用 LLM）。"""
from __future__ import annotations

from core import (
    BaseSkill, SkillMetadata, SkillCategory, SkillLevel, ImplementationType,
    VerificationInfo, ValidationError,
)


class SelectTargetObjectSkill(BaseSkill):
    @classmethod
    def build_metadata(cls):
        return SkillMetadata(
            skill_id="decision.select_target_object", name="Select Target Object",
            description="按语义标签或规则选择目标物体",
            category=SkillCategory.DECISION, level=SkillLevel.L2,
            inputs={"objects": "dict"}, outputs={"object_id": "str", "reason": "str"},
            implementation_type=ImplementationType.RULE, tags=["selection"],
        )

    def execute(self, inputs, context):
        objects = inputs["objects"]
        if not objects:
            raise ValidationError("物体列表为空")
        target_label = None
        if context is not None:
            target_label = context.get("target_label")
        if target_label is None:
            # 默认选择首个物体，规则确定可复现
            selected = sorted(objects.keys())[0]
            reason = "default_first_sorted"
        else:
            matches = [oid for oid, obj in objects.items() if obj.semantic_label == target_label]
            if not matches:
                raise ValidationError("未找到匹配语义标签的物体", target_label=target_label)
            selected = sorted(matches)[0]
            reason = "semantic_label_match"
        if context is not None:
            context.set("target_object_id", selected)
        return {"object_id": selected, "reason": reason}

    def verify(self, result, context=None):
        ok = bool(result.get("object_id"))
        return VerificationInfo(ok, {"has_target": ok})


class SelectGraspStrategySkill(BaseSkill):
    @classmethod
    def build_metadata(cls):
        return SkillMetadata(
            skill_id="decision.select_grasp_strategy", name="Select Grasp Strategy",
            description="按物体尺寸与任务选择抓取策略",
            category=SkillCategory.DECISION, level=SkillLevel.L2,
            inputs={"object_state": "ObjectState"}, outputs={"strategy": "str"},
            implementation_type=ImplementationType.RULE, tags=["strategy"],
        )

    def execute(self, inputs, context):
        obj = inputs["object_state"]
        max_dim = max(float(v) for v in obj.dimensions)
        if max_dim <= 0.06:
            strategy = "top_grasp"
        elif max_dim <= 0.15:
            strategy = "side_grasp"
        else:
            strategy = "two_hand_grasp"
        return {"strategy": strategy}

    def verify(self, result, context=None):
        ok = result.get("strategy") in ("top_grasp", "side_grasp", "two_hand_grasp")
        return VerificationInfo(ok, {"valid_strategy": ok})


class GenerateTaskSequenceSkill(BaseSkill):
    @classmethod
    def build_metadata(cls):
        return SkillMetadata(
            skill_id="decision.generate_task_sequence", name="Generate Task Sequence",
            description="返回三个基线任务的参考技能列表，供示例程序查询",
            category=SkillCategory.DECISION, level=SkillLevel.L3,
            inputs={"task_type": "str"}, outputs={"sequence": "list"},
            implementation_type=ImplementationType.RULE, tags=["planning", "sequence"],
        )

    def execute(self, inputs, context):
        task_type = inputs["task_type"]
        sequences = {
            "cube_lift": ["perception.detect_object", "perception.estimate_object_pose",
                          "decision.select_target_object", "planning.compute_grasp_pose",
                          "planning.solve_constrained_ik", "execution.move_to_pose",
                          "execution.grasp", "feedback.verify_grasp"],
            "pick_and_place": ["perception.detect_object", "decision.select_target_object",
                               "planning.compute_grasp_pose", "execution.grasp",
                               "feedback.verify_grasp", "execution.place",
                               "feedback.verify_placement"],
            "cube_stack": ["perception.detect_object", "decision.select_target_object",
                           "planning.compute_grasp_pose", "execution.grasp",
                           "execution.place", "feedback.verify_placement"],
        }
        if task_type not in sequences:
            raise ValidationError("未知任务类型", task_type=task_type, supported=list(sequences))
        return {"sequence": list(sequences[task_type])}

    def verify(self, result, context=None):
        seq = result.get("sequence", [])
        ok = isinstance(seq, list) and len(seq) > 0
        return VerificationInfo(ok, {"non_empty_sequence": ok})
