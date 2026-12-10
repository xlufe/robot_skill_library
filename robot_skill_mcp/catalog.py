"""Translate registry metadata to a wire contract (including older 'object' inputs)."""
import re

from core import COORDINATE_CONVENTIONS, SkillCategory, SkillLevel, SkillParameter, ValidationError
from .codec import encode

ALIASES = dict(zip(("感知", "决策", "规划", "执行", "反馈", "公共"), (
    "perception", "decision", "planning", "execution", "feedback", "common")))
POSE = {"$type": "Pose", "position": [0.5, 0, 0], "frame_id": "base"}
BOX = {"$type": "ObjectState", "object_id": "red_cube", "pose": POSE, "dimensions": [.04, .04, .04]}
EXAMPLES = {
    "vector": [3, 4], "point": [0, 0, 0], "points": [[0, 0, 0]], "start": [0, 0, 0],
    "end": [1, 0, 0], "steps": 5, "transform": [[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]],
    "matrix": [[1,0,0],[0,1,0],[0,0,1]], "quaternion": [0,0,0,1],
    "transforms": [
        [[1,0,0,0.1],[0,1,0,0],[0,0,1,0],[0,0,0,1]],
        [[1,0,0,0],[0,1,0,0.2],[0,0,1,0],[0,0,0,1]],
    ],
    "pose": {"$type": "Pose", "position": [0, 0, 0], "orientation": [0, 0, 0, 1],
             "frame_id": "base"},
    "pose_a": {"$type": "Pose", "position": [0, 0, 0], "orientation": [0, 0, 0, 1],
               "frame_id": "base"},
    "pose_b": {"$type": "Pose", "position": [0, 0, 0], "orientation": [0, 0, 0, 1],
               "frame_id": "camera"},
    "joint_positions": [0,0,0], "start_joints": [0,0,0], "goal_joints": [.1,.2,0],
    "target_pose": POSE,
    "object_id": "red_cube", "source_id": "red_cube", "target_id": "green_cube",
    "object_state": BOX, "objects": {"red_cube": BOX}, "strategy": "top_grasp",
    "wrench": [0.0, 0.0, 5.0, 0.0, 0.0, 0.0],
    "before_objects": {"red_cube": BOX},
    "after_objects": {"red_cube": BOX},
    "inserted_object": BOX,
    "receptacle": {"$type": "ObjectState", "object_id": "receptacle",
                   "pose": {"$type": "Pose", "position": [0.4, 0, 0], "frame_id": "base"},
                   "dimensions": [.08, .08, .04]},
    "approach_direction": [0.0, 0.0, -1.0],
    "task_type": "pick_and_place", "error": "target unreachable", "failed_skill_id": "planning.solve_constrained_ik",
    "lift_height_m": .04, "required_lift_m": .04, "initial_height_m": 0,
    "trajectory": {"$type": "Trajectory", "points": [{"values":[0,0,0]}, {"values":[.1,0,0]}],
                   "timestamps": [0,1]},
    "task_description": "grasp the red cube",
    "attempt": 0, "max_attempts": 2,
    "offset_m": [0, 0, 0], "approach_height_m": 0.02, "target_xy": [.4, 0],
    "support_surface_z": 0.0, "start_pose": POSE, "goal_pose": POSE,
    "actual_pose": POSE, "expected_pose": POSE,
    "pixel": [320, 240], "depth_m": 0.5,
    "camera_intrinsics": {"fx": 500, "fy": 500, "cx": 320, "cy": 240},
    "camera_pose": POSE,
    "checks": [{"name": "grasp", "success": True}],
    "before": {"$type": "WorldState", "source": "mock", "objects": {},
               "robot_state": {"$type": "RobotState", "source": "mock",
                               "joint_positions": {"$type": "JointVector",
                                                   "values": [0, 0, 0]}}},
    "after": {"$type": "WorldState", "source": "mock", "objects": {},
              "robot_state": {"$type": "RobotState", "source": "mock",
                              "joint_positions": {"$type": "JointVector",
                                                  "values": [0, 0, 0]}}},
}
PROVENANCE_GUIDE = (
    "Provenance is authoritative for execution origin. Read result.provenance.execution_source, "
    "adapter_source and validation_environment. SkillResult.source is a compatibility field: "
    "it can be mock for pure computation and alone cannot establish mock or hardware execution."
)
SEARCH_FIELDS = ("skill_id", "name", "tags", "description", "scope")
MAX_TOP_K = 50


def _category(value) -> SkillCategory | None:
    """把 domain/category 参数解析为 SkillCategory（支持英文与中文别名）。"""
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    name = ALIASES.get(text, text.lower())
    try:
        return SkillCategory(name)
    except ValueError as exc:
        raise ValidationError("未知 category/domain", value=value,
                              allowed=[item.value for item in SkillCategory]) from exc


def select(registry, domain=None, level=None):
    category = _category(domain)
    if level is not None:
        level = SkillLevel(level.strip().upper())
    return [s.metadata for s in registry.list_all()
            if (category is None or s.metadata.category == category)
            and (level is None or s.metadata.level == level)]


def summary(meta):
    return {"skill_id": meta.skill_id, "name": meta.name, "description": meta.description,
            "domain": meta.category.value, "level": meta.level.value,
            "tags": list(meta.tags)}


def _tokenize(query: str) -> set[str]:
    """把查询拆成检索词：英文/数字词 + 中文双字 bigram。"""
    words = set(re.findall(r"[a-z0-9_]+", query))
    for phrase in re.findall(r"[\u4e00-\u9fff]{2,}", query):
        words.update(phrase[i:i + 2] for i in range(len(phrase) - 1))
    return {word for word in words if word}


def _score_metadata(meta, query: str, words: set[str]) -> tuple[int, list[str]]:
    """按字段加权打分；返回 (score, matched_fields)。score=0 表示不匹配。"""
    skill_id = meta.skill_id.lower()
    name = meta.name.lower()
    tags = [tag.lower() for tag in meta.tags]
    description = (meta.description or "").lower()
    scope = (meta.scope or "").lower()
    matched: list[str] = []
    score = 0

    if query == skill_id:
        score += 100
        matched.append("skill_id")
    elif query == name:
        score += 90
        matched.append("name")
    elif query in tags:
        score += 85
        matched.append("tags")
    else:
        if query and query in skill_id:
            score += 60
            matched.append("skill_id")
        if query and query in name:
            score += 50
            matched.append("name")
        if query and any(query in tag for tag in tags):
            score += 40
            matched.append("tags")
        if query and query in description:
            score += 20
            matched.append("description")
        if query and query in scope:
            score += 10
            matched.append("scope")

    # 分词匹配：完全命中 skill_id/name/tag 的 token 权重更高，避免描述性噪声压过标识符
    for word in words:
        if word in skill_id:
            score += 12
            matched.append("skill_id")
        if word in name:
            score += 10
            matched.append("name")
        if any(word in tag for tag in tags):
            score += 8
            matched.append("tags")
        if word in description:
            score += 4
            matched.append("description")
        if word in scope:
            score += 2
            matched.append("scope")
    return score, list(dict.fromkeys(matched))


def search(registry, query: str | None = None, *, category=None, top_k: int = 10) -> dict:
    """检索技能：支持 skill_id/name/description/tags 字段与 category 过滤、相关性排序、top_k。

    - query 为空且未给 category：抛 ValidationError（明确不返回全部技能）；
    - query 为空但给了 category：按 category 过滤（category_only 模式）；
    - 无匹配：返回空 skills 与 ``match_mode='no_match'``，不返回全量兜底结果。
    """
    text = (query or "").strip().lower()
    domain = _category(category)
    try:
        limit = int(top_k)
    except (TypeError, ValueError) as exc:
        raise ValidationError("top_k 必须为整数", top_k=top_k) from exc
    limit = max(1, min(limit, MAX_TOP_K))
    metas = [s.metadata for s in registry.list_all()
             if domain is None or s.metadata.category == domain]

    if not text:
        if domain is None:
            raise ValidationError(
                "query 不能为空；search_skills 不会默认返回全部技能，"
                "请提供检索词或 category 过滤条件")
        ranked = sorted(metas, key=lambda meta: meta.skill_id)
        skills = [{**summary(meta), "score": 0, "matched_fields": ["category"]}
                  for meta in ranked[:limit]]
        return {"skills": skills, "query": "", "category": domain.value,
                "top_k": limit, "total": len(skills), "match_mode": "category_only"}

    words = _tokenize(text)
    matches = []
    for meta in metas:
        score, fields = _score_metadata(meta, text, words)
        if score > 0:
            matches.append((-score, meta.skill_id, {**summary(meta), "score": score,
                                                    "matched_fields": fields}))
    matches.sort(key=lambda item: (item[0], item[1]))
    skills = [item[2] for item in matches[:limit]]
    return {
        "skills": skills, "query": text,
        "category": domain.value if domain else None,
        "top_k": limit, "total": len(skills),
        "match_mode": "ranked" if skills else "no_match",
        "message": "" if skills else "No matching skills; query is not changed or expanded",
    }


def parameters(meta):
    """Build the wire parameter contract from the skill's own declared specs.

    SkillParameter is the single source of truth for optional parameters, defaults,
    types, units and ranges. Legacy ``inputs`` is only a fallback that marks a
    parameter as required with its type name; it never invents optional fields.
    """
    declared = {spec.name for spec in meta.parameter_specs}
    params = {}
    for name, kind in meta.inputs.items():
        if name not in declared:
            spec = SkillParameter(name, kind)
            payload = spec.to_dict()
            payload["contract_source"] = "legacy_inputs"
            params[name] = payload
    for spec in meta.parameter_specs:
        payload = spec.to_dict()
        payload["contract_source"] = "skill_parameter"
        params[spec.name] = payload
    return params


def _example_inputs(meta, params) -> dict:
    required = {name: params[name] for name in params if params[name]["required"]}
    return {
        name: (POSE if p["type_name"] == "Pose" else EXAMPLES.get(name, f"<{p['type_name']}>"))
        for name, p in required.items()
    }


def _compact(meta, params) -> dict:
    """精简模式：只给调用必需信息（功能、输入输出摘要、范围、约束），不含公式/示例。"""
    return {
        "metadata_mode": "compact",
        "skill_id": meta.skill_id, "name": meta.name,
        "description": meta.description,
        "domain": meta.category.value, "level": meta.level.value,
        "tags": list(meta.tags),
        "inputs": {
            name: {
                "type_name": p["type_name"], "required": p["required"],
                "unit": p["unit"], "default": p["default"],
                "value_range": p["value_range"], "semantic": p["semantic"],
            }
            for name, p in sorted(params.items(), key=lambda item: not item[1]["required"])
        },
        "outputs": {
            name: {"type_name": kind, "semantics": meta.output_semantics.get(name, "")}
            for name, kind in meta.outputs.items()
        },
        "scope": meta.scope,
        "frames": meta.frame_requirement,
        "preconditions": list(meta.preconditions),
        "unsupported_conditions": list(meta.unsupported_conditions),
        "success_criteria": list(meta.success_criteria),
        "exceptions": list(meta.exceptions),
        "usage_hint": "调用 get_skill_metadata(skill_id, mode='full') 可获取完整契约（公式/算法/示例）",
    }


def describe(registry, skill_id, mode: str = "full") -> dict:
    """返回技能契约。mode='full'（默认，兼容既有 Client）或 'compact'（精简）。"""
    mode = (mode or "full").strip().lower()
    if mode not in ("full", "compact"):
        raise ValidationError("metadata mode 只能为 full 或 compact", mode=mode)
    meta = registry.get(skill_id).metadata
    params = parameters(meta)
    if mode == "compact":
        return encode(_compact(meta, params))
    args = _example_inputs(meta, params)
    contract = {
        "what_it_does": meta.description,
        "inputs": params,
        "outputs": {
            name: {"type_name": kind, "semantics": meta.output_semantics.get(name, "")}
            for name, kind in meta.outputs.items()
        },
        "units": meta.units,
        "coordinate_conventions": COORDINATE_CONVENTIONS,
        "frames": meta.frame_requirement or (
            "Pose.frame_id identifies the frame; comparisons require matching frames."
        ),
        "preconditions": list(meta.preconditions),
        "required_state": list(meta.required_state),
        "required_capabilities": list(meta.required_capabilities),
        "conditional_required_capabilities": {
            branch: list(caps) for branch, caps in meta.conditional_required_capabilities.items()
        },
        "unsupported_conditions": list(meta.unsupported_conditions),
        "success_criteria": list(meta.success_criteria),
        "scope": meta.scope,
        "result_semantics": {
            "execution": (
                "result.status describes the CALL outcome, not whether the physical task succeeded. "
                "For verification skills, status=success with outputs.success=false is a valid "
                "negative assessment. Consult success_criteria, outputs and postconditions."
            ),
            "provenance": PROVENANCE_GUIDE,
        },
    }
    payload = encode({**registry.describe(skill_id), **summary(meta),
                      "metadata_mode": "full",
                      "parameters": params, "agent_contract": contract,
                      "math_formula": meta.math_formula,
                      "algorithm": meta.algorithm,
                      "exceptions": list(meta.exceptions),
                      "examples": [dict(item) for item in meta.examples],
                      "example": {"skill_id": skill_id, "inputs": args,
                                  "context_id": "<context_id>"}})
    return payload
