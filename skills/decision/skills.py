"""skills.decision.skills — 规则式决策技能（第一阶段不使用 LLM）。"""
from __future__ import annotations

import re

import numpy as np

from core import (
    BaseSkill, SkillMetadata, SkillCategory, SkillLevel, ImplementationType,
    VerificationInfo, ValidationError, ConfigurationError, SkillParameter,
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
            description="按物体尺寸选择当前单臂模型可执行的抓取策略",
            category=SkillCategory.DECISION, level=SkillLevel.L2,
            inputs={"object_state": "ObjectState"}, outputs={"strategy": "str"},
            output_semantics={
                "strategy": "top_grasp（最大边 <= 0.06 m）或 side_grasp（<= 0.15 m）；"
                            "更大的物体需要双臂，当前明确不支持",
            },
            unsupported_conditions=("object_state 不是有效 ObjectState",
                                    "最大边 > 0.15 m，需要 two_hand_grasp（双臂未实现）"),
            success_criteria=("只返回 top_grasp 或 side_grasp",),
            scope="单臂平面抓取策略选择；不返回双臂策略，也不把 two_hand 改名伪装为单臂策略",
            implementation_type=ImplementationType.RULE, tags=["strategy"],
        )

    def execute(self, inputs, context):
        obj = inputs["object_state"]
        if not hasattr(obj, "dimensions") or not getattr(obj, "valid", False):
            raise ValidationError("object_state 必须为有效 ObjectState")
        max_dim = max(float(v) for v in obj.dimensions)
        if not np.isfinite(max_dim) or max_dim <= 0:
            raise ValidationError("物体尺寸必须为正且有限", max_dimension=max_dim)
        if max_dim <= 0.06:
            strategy = "top_grasp"
        elif max_dim <= 0.15:
            strategy = "side_grasp"
        else:
            raise ConfigurationError(
                "two_hand_grasp 需要双臂能力，当前单臂模型未实现；"
                "拒绝返回下游无法执行的策略",
                strategy="two_hand_grasp", max_dimension_m=max_dim,
                supported_strategies=["top_grasp", "side_grasp"])
        return {"strategy": strategy}

    def verify(self, result, context=None):
        ok = result.get("strategy") in ("top_grasp", "side_grasp")
        return VerificationInfo(ok, {"valid_single_arm_strategy": ok})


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


def _query_tokens(text: str) -> set[str]:
    """与 MCP 检索一致的检索词：英文/数字词 + 中文双字 bigram。"""
    words = set(re.findall(r"[a-z0-9_]+", text))
    for phrase in re.findall(r"[一-鿿]{2,}", text):
        words.update(phrase[i:i + 2] for i in range(len(phrase) - 1))
    return {word for word in words if word}


def _score_metadata(meta, text: str, words: set[str]) -> tuple[int, list[str]]:
    skill_id, name = meta.skill_id.lower(), meta.name.lower()
    tags = [tag.lower() for tag in meta.tags]
    description, scope = (meta.description or "").lower(), (meta.scope or "").lower()
    score, matched = 0, []

    def hit(points: int, field: str) -> None:
        nonlocal score
        score += points
        matched.append(field)

    if text == skill_id:
        hit(100, "skill_id")
    elif text == name:
        hit(90, "name")
    elif text in tags:
        hit(85, "tags")
    else:
        if text and text in skill_id:
            hit(60, "skill_id")
        if text and text in name:
            hit(50, "name")
        if text and any(text in tag for tag in tags):
            hit(40, "tags")
        if text and text in description:
            hit(20, "description")
        if text and text in scope:
            hit(10, "scope")
    for word in words:
        if word in skill_id:
            hit(12, "skill_id")
        if word in name:
            hit(10, "name")
        if any(word in tag for tag in tags):
            hit(8, "tags")
        if word in description:
            hit(4, "description")
        if word in scope:
            hit(2, "scope")
    return score, list(dict.fromkeys(matched))


class SelectSkillSkill(BaseSkill):
    @classmethod
    def build_metadata(cls):
        return SkillMetadata(
            skill_id="decision.select_skill", name="Select Skill",
            description="按任务描述从注册表检索候选技能，返回相关性最高的 skill_id",
            category=SkillCategory.DECISION, level=SkillLevel.L2,
            inputs={"task_description": "str"},
            parameter_specs=(
                SkillParameter("category", "str", required=False, allows_none=True,
                               description="可选能力域过滤（perception/decision/planning/execution/feedback/common）"),
                SkillParameter("level", "str", required=False, allows_none=True,
                               description="可选层级过滤（L1/L2/L3）"),
                SkillParameter("top_k", "int", required=False, default=5,
                               description="返回候选数量上限", value_range=(1, 20)),
            ),
            outputs={"skill_id": "str", "candidates": "list", "match_mode": "str",
                     "total": "int"},
            output_semantics={
                "skill_id": "最相关技能的 ID；无匹配时为 None（有效否定判定）",
                "candidates": "按相关性降序的候选列表，含 score 与 matched_fields",
            },
            required_state=("skill_executor",),
            unsupported_conditions=("任务描述为空", "未知 category 或 level", "无任何技能匹配"),
            success_criteria=("返回有序候选；match_mode=ranked 时 skill_id 为最高分候选",),
            scope="仅基于 skill_id/name/description/tags/scope 的规则打分，不做语义模型匹配",
            implementation_type=ImplementationType.RULE, tags=["selection", "retrieval"],
        )

    def execute(self, inputs, context):
        text = inputs["task_description"].strip().lower()
        if not text:
            raise ValidationError("task_description 不能为空")
        if context is None:
            raise ConfigurationError("select_skill 需要 ExecutionContext 以访问技能注册表")
        registry = context.require_executor().registry

        category = inputs.get("category")
        domain = None
        if category is not None:
            try:
                domain = SkillCategory(str(category).strip().lower())
            except ValueError as exc:
                raise ValidationError("未知 category", category=category) from exc
        level = inputs.get("level")
        wanted_level = None
        if level is not None:
            try:
                wanted_level = SkillLevel(str(level).strip().upper())
            except ValueError as exc:
                raise ValidationError("未知 level", level=level) from exc
        top_k = int(inputs.get("top_k", 5))
        if top_k < 1:
            raise ValidationError("top_k 必须为正整数", top_k=top_k)
        top_k = min(top_k, 20)

        words = _query_tokens(text)
        ranked = []
        for skill in registry.list_all():
            meta = skill.metadata
            if meta.skill_id == self.metadata.skill_id:
                continue
            if domain is not None and meta.category != domain:
                continue
            if wanted_level is not None and meta.level != wanted_level:
                continue
            score, fields = _score_metadata(meta, text, words)
            if score > 0:
                ranked.append((-score, meta.skill_id, {
                    "skill_id": meta.skill_id, "name": meta.name,
                    "level": meta.level.value, "category": meta.category.value,
                    "score": score, "matched_fields": fields,
                }))
        ranked.sort(key=lambda item: (item[0], item[1]))
        candidates = [item[2] for item in ranked[:top_k]]
        best = candidates[0]["skill_id"] if candidates else None
        if context is not None:
            context.set("selected_skill_id", best)
        return {
            "skill_id": best, "candidates": candidates,
            "match_mode": "ranked" if candidates else "no_match",
            "total": len(candidates),
        }

    def verify(self, result, context=None):
        cands, mode = result.get("candidates"), result.get("match_mode")
        ok = (isinstance(cands, list) and mode in ("ranked", "no_match")
              and ((mode == "no_match" and not cands) or (mode == "ranked" and bool(cands))))
        return VerificationInfo(ok, {"candidates_consistent": ok})


class DecideRecoveryActionSkill(BaseSkill):
    @classmethod
    def build_metadata(cls):
        return SkillMetadata(
            skill_id="decision.decide_recovery_action", name="Decide Recovery Action",
            description="根据失败技能、错误信息与已尝试次数，规则化决定 retry / replan / abort",
            category=SkillCategory.DECISION, level=SkillLevel.L2,
            inputs={"failed_skill_id": "str", "error": "str"},
            parameter_specs=(
                SkillParameter("attempt", "int", required=False, default=0,
                               description="已重试次数（从 0 开始）", value_range=(0, 100)),
                SkillParameter("max_attempts", "int", required=False, default=2,
                               description="最大重试次数", value_range=(1, 100)),
            ),
            outputs={"action": "str", "reason": "str", "attempt": "int",
                     "max_attempts": "int", "retry_allowed": "bool",
                     "failed_skill_id": "str"},
            output_semantics={"action": "retry=原样重试；replan=调整目标或重新规划；abort=停止任务"},
            unsupported_conditions=("attempt 或 max_attempts 非法",),
            success_criteria=("action 为 retry/replan/abort 之一，且重试次数未超上限",),
            scope="基于错误文本关键词的确定性规则；不包含安全性裁决",
            implementation_type=ImplementationType.RULE, tags=["recovery", "failure"],
        )

    def execute(self, inputs, context):
        skill_id = inputs["failed_skill_id"]
        text = (inputs.get("error") or "").lower()
        attempt = int(inputs.get("attempt", 0))
        max_attempts = int(inputs.get("max_attempts", 2))
        if attempt < 0 or max_attempts < 1:
            raise ValidationError("attempt 必须非负且 max_attempts 必须为正",
                                  attempt=attempt, max_attempts=max_attempts)
        retry_allowed = attempt < max_attempts
        unsafe = ("collision", "碰撞", "unsupported", "不支持", "capability", "能力",
                  "force", "力控", "emergency", "急停", "penetration", "穿透")
        replan = ("unreachable", "不可达", "limit", "限位", "ik", "逆解", "out of range")
        transient = ("timeout", "超时", "distance", "距离", "verification", "验证",
                     "grasp", "抓取", "lost", "丢失")
        if any(key in text for key in unsafe):
            action, reason = "abort", "unsafe_or_unsupported"
        elif any(key in text for key in replan):
            action, reason = "replan", "adjust_target_or_plan"
        elif any(key in text for key in transient):
            action = "retry" if retry_allowed else "abort"
            reason = "transient_failure_retry" if retry_allowed else "retry_budget_exhausted"
        else:
            action = "retry" if retry_allowed else "abort"
            reason = "unknown_failure_retry" if retry_allowed else "retry_budget_exhausted"
        if context is not None:
            context.set("recovery_action", action)
            context.set("recovery_reason", reason)
        return {
            "action": action, "reason": reason, "attempt": attempt,
            "max_attempts": max_attempts, "retry_allowed": retry_allowed,
            "failed_skill_id": skill_id,
        }

    def verify(self, result, context=None):
        ok = result.get("action") in ("retry", "replan", "abort")
        return VerificationInfo(ok, {"valid_action": ok})
