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

_JOINT_LIMIT_TERMS = frozenset({
    "limit", "limits", "joint_limits", "check_joint_limits", "clip", "clipped",
    "限位", "关节",
})
_SAFETY_STOP_STRONG_TERMS = frozenset({
    "safety_stop", "estop", "e_stop", "watchdog", "emergency", "safety_lock",
    "急停", "安全锁", "看门狗",
})
_SAFETY_TERMS = frozenset({"safety", "safe", "安全"})
_STOP_OR_RESET_TERMS = frozenset({
    "stop", "reset", "clear", "release", "unlock", "recover", "recovery", "fault",
    "protect", "protection", "runtime", "复位", "清除", "解除", "恢复", "保护",
})

_STATIC_CHECK_PREFIXES = (
    "common.verification.",
    "feedback.",
)
_STATIC_CHECK_IDS = frozenset({
    "common.kinematics.check_joint_limits",
    "common.kinematics.check_reachability",
    "common.kinematics.check_reachability_3d",
    "planning.check_collision",
    "perception.detect_contact",
})


def capability_profile(meta, *, execution_mode: str = "offline") -> dict:
    """Classify a skill's capability role and execution-mode availability."""
    impl = getattr(meta.implementation_type, "value", str(meta.implementation_type))
    req_state = set(meta.required_state or ())
    requires_adapter = impl == "controller" or "robot_adapter" in req_state
    requires_world = impl == "mock" or "world_state" in req_state
    offline_supported = not (requires_adapter or requires_world)

    if requires_adapter:
        kind = "runtime_control"
        note = (
            "Requires a connected RobotAdapter (--mode mock or --mode simulation); "
            "unavailable in offline mode and cannot control external RLL Runtime or clear safety_stop."
        )
    elif requires_world:
        kind = "offline_simulation"
        note = (
            "Requires a valid mock/simulation world_state snapshot (--mode mock or --mode simulation); "
            "unavailable in bare offline mode."
        )
    elif meta.skill_id == "decision.decide_recovery_action":
        kind = "recovery_advisor"
        note = (
            "Offline rule-based text recommendation (retry/replan/abort) only; "
            "does NOT modify robot state or clear/reset RLL Runtime safety_stop."
        )
    elif meta.skill_id in _STATIC_CHECK_IDS or meta.skill_id.startswith(_STATIC_CHECK_PREFIXES):
        kind = "static_check"
        note = (
            "Pure offline static check/assessment on caller-provided inputs only; "
            "does NOT evaluate unmodeled joints/dynamics or clear runtime safety_stop."
        )
    else:
        kind = "offline_computation"
        note = (
            "Pure offline computation on caller-provided inputs; "
            "does NOT evaluate whole-body dynamic safety or execute physical actions."
        )

    available = offline_supported or execution_mode in ("mock", "simulation")
    return {
        "implementation_type": impl,
        "capability_kind": kind,
        "offline_supported": offline_supported,
        "available_in_current_mode": available,
        "requires_robot_adapter": requires_adapter,
        "requires_world_snapshot": requires_world,
        "can_clear_runtime_safety_stop": False,
        "availability_note": note,
    }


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
    """把查询拆成检索词：英文/数字/下划线标识符 + 中文双字 bigram。"""
    words = set(re.findall(r"[a-z0-9_]+", query))
    for phrase in re.findall(r"[\u4e00-\u9fff]{2,}", query):
        words.update(phrase[i:i + 2] for i in range(len(phrase) - 1))
    return {word for word in words if word}


def _field_tokens(text: str) -> set[str]:
    """Extract word/identifier tokens from a metadata field (splitting '.', '_', punctuation)."""
    tokens: set[str] = set()
    for ident in re.findall(r"[a-z0-9_]+", text):
        tokens.add(ident)
        if "_" in ident:
            for part in ident.split("_"):
                if part:
                    tokens.add(part)
    return tokens


def _word_matches_field(word: str, raw_text: str, tokens: set[str]) -> bool:
    """Match a query word without false mid-word substring hits (e.g. 'move' in 'remove')."""
    if any("\u4e00" <= ch <= "\u9fff" for ch in word):
        return word in raw_text
    if word in tokens:
        return True
    if len(word) >= 4:
        return any(tok.startswith(word) or (len(tok) >= 4 and word.startswith(tok)) for tok in tokens)
    return False


def _is_safety_stop_reset_query(text: str, words: set[str]) -> bool:
    """Detect queries seeking runtime safety-stop / e-stop / watchdog clear or reset."""
    if words & _JOINT_LIMIT_TERMS:
        return False
    if words & _SAFETY_STOP_STRONG_TERMS:
        return True
    if "safety stop" in text or "safety_stop" in text or "emergency stop" in text:
        return True
    if (words & _SAFETY_TERMS) and (words & _STOP_OR_RESET_TERMS):
        return True
    if text in ("safety", "robot safety", "stop", "emergency", "safety stop", "safety_stop"):
        return True
    if ("stop" in words) and bool(words & {"robot", "state", "clear", "reset", "release", "recover"}):
        return True
    return False


def _safety_stop_boundary(execution_mode: str) -> dict:
    return {
        "requested_capability": "runtime_safety_stop_reset",
        "supported": False,
        "can_clear_rll_runtime_protection": False,
        "execution_mode": execution_mode,
        "reason": (
            "RobotSkillLibrary has NO interface to clear, reset, release, or override "
            "a runtime safety_stop, emergency stop, or watchdog protection in RLL Runtime."
        ),
        "capability_distinction": {
            "static_check": (
                "Static limit/geometry checks (e.g., common.kinematics.check_joint_limits) "
                "only inspect numeric joint vectors against a model; they do not read or clear runtime locks."
            ),
            "recovery_advisor": (
                "decision.decide_recovery_action only returns rule-based text advice "
                "(retry/replan/abort) and returns abort for emergency/unsafe errors; it cannot clear safety_stop."
            ),
            "offline_simulation": (
                "Mock/MuJoCo simulation backends (--mode mock / --mode simulation) are isolated "
                "planar-arm adapters and cannot clear external RLL Runtime protection."
            ),
            "runtime_control": (
                "execution.* controller skills are unavailable in offline mode and include no safety-lock reset API."
            ),
        },
        "non_reset_related_skills": [
            {
                "skill_id": "common.kinematics.check_joint_limits",
                "capability_kind": "static_check",
                "can_clear_runtime_safety_stop": False,
                "note": "Static hard-limit check for modeled joints only; not a safety_stop reset tool.",
            },
            {
                "skill_id": "decision.decide_recovery_action",
                "capability_kind": "recovery_advisor",
                "can_clear_runtime_safety_stop": False,
                "note": "Rule-based retry/replan/abort text advisor only; not a safety_stop reset tool.",
            },
        ],
        "next_step_diagnostics": [
            "Inspect the external RLL Runtime / robot backend safety_triggered event reason and joint violation details.",
            "Check whether unmodeled joints (e.g., opposite arm joints omitted from a single-arm IK model) or torso coupling triggered runtime protection.",
            "Do not loop calling MCP search_skills/list_skills for a safety_stop reset tool: no reset or unlock skill exists in RobotSkillLibrary.",
        ],
    }


def _score_metadata(meta, query: str, words: set[str]) -> tuple[int, list[str]]:
    """按字段加权打分；返回 (score, matched_fields)。score=0 表示不匹配。"""
    skill_id = meta.skill_id.lower()
    name = meta.name.lower()
    tags = [tag.lower() for tag in meta.tags]
    description = (meta.description or "").lower()
    scope = (meta.scope or "").lower()

    id_tokens = _field_tokens(skill_id)
    name_tokens = _field_tokens(name)
    tag_tokens = set().union(*(_field_tokens(t) for t in tags)) if tags else set()
    desc_tokens = _field_tokens(description)
    scope_tokens = _field_tokens(scope)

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
        if query and (query in id_tokens or ("." in query and query in skill_id)):
            score += 60
            matched.append("skill_id")
        if query and (query in name_tokens or (" " in query and query in name)):
            score += 50
            matched.append("name")
        if query and any(query == tag or query in _field_tokens(tag) for tag in tags):
            score += 40
            matched.append("tags")
        if query and _word_matches_field(query, description, desc_tokens):
            score += 20
            matched.append("description")
        if query and _word_matches_field(query, scope, scope_tokens):
            score += 10
            matched.append("scope")

    # 分词匹配：词边界/前缀匹配，避免如 "move" 误命中 "remove_outliers"
    for word in words:
        if _word_matches_field(word, skill_id, id_tokens):
            score += 12
            matched.append("skill_id")
        if _word_matches_field(word, name, name_tokens):
            score += 10
            matched.append("name")
        if _word_matches_field(word, " ".join(tags), tag_tokens):
            score += 8
            matched.append("tags")
        if _word_matches_field(word, description, desc_tokens):
            score += 4
            matched.append("description")
        if _word_matches_field(word, scope, scope_tokens):
            score += 2
            matched.append("scope")
    return score, list(dict.fromkeys(matched))


def search(
    registry,
    query: str | None = None,
    *,
    category=None,
    top_k: int = 10,
    execution_mode: str = "offline",
) -> dict:
    """检索技能：支持 skill_id/name/description/tags 字段与 category 过滤、相关性排序、top_k。

    - query 为空且未给 category：抛 ValidationError（明确不返回全部技能）；
    - query 为空但给了 category：按 category 过滤（category_only 模式）；
    - 无匹配或请求不存在的运行时 safety_stop 复位能力：返回空 skills、``match_mode='no_match'``
      与明确能力边界提示，避免将弱相关技能当作复位方案。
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
        skills = [
            {
                **summary(meta),
                **capability_profile(meta, execution_mode=execution_mode),
                "score": 0,
                "matched_fields": ["category"],
            }
            for meta in ranked[:limit]
        ]
        return {
            "skills": skills, "query": "", "category": domain.value,
            "top_k": limit, "total": len(skills), "match_mode": "category_only",
            "execution_mode": execution_mode,
        }

    words = _tokenize(text)
    if _is_safety_stop_reset_query(text, words):
        boundary = _safety_stop_boundary(execution_mode)
        return {
            "skills": [],
            "query": text,
            "category": domain.value if domain else None,
            "top_k": limit,
            "total": 0,
            "match_mode": "no_match",
            "execution_mode": execution_mode,
            "message": (
                "No safety_stop reset/clear/unlock skill exists in RobotSkillLibrary; "
                "static limit checks and rule-based recovery advice cannot clear RLL Runtime protection."
            ),
            "capability_boundary": boundary,
        }

    matches = []
    for meta in metas:
        score, fields = _score_metadata(meta, text, words)
        if score > 0:
            profile = capability_profile(meta, execution_mode=execution_mode)
            matches.append((
                -score,
                meta.skill_id,
                {
                    **summary(meta),
                    **profile,
                    "score": score,
                    "matched_fields": fields,
                },
            ))
    matches.sort(key=lambda item: (item[0], item[1]))
    skills = [item[2] for item in matches[:limit]]

    capability_boundary = None
    if skills and execution_mode == "offline":
        unavailable = [s["skill_id"] for s in skills if not s["available_in_current_mode"]]
        if unavailable and not skills[0]["available_in_current_mode"]:
            capability_boundary = {
                "requested_capability": "runtime_control_or_simulation",
                "supported": False,
                "execution_mode": execution_mode,
                "unavailable_matched_skills": unavailable,
                "reason": (
                    "Matched execution/controller or mock-scene skills require a connected "
                    "RobotAdapter or world snapshot (--mode mock or --mode simulation) and "
                    "cannot execute in offline mode."
                ),
                "next_step_diagnostics": [
                    "In offline mode, only offline_computation, static_check, and recovery_advisor skills are executable.",
                    "Use RLL Runtime's own robot execution interface for physical/simulated robot motion.",
                ],
            }

    payload = {
        "skills": skills, "query": text,
        "category": domain.value if domain else None,
        "top_k": limit, "total": len(skills),
        "match_mode": "ranked" if skills else "no_match",
        "execution_mode": execution_mode,
        "message": "" if skills else "No matching skills; query is not changed or expanded",
    }
    if capability_boundary is not None:
        payload["capability_boundary"] = capability_boundary
    return payload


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


IK_3D_EXTENSIONS: dict[str, dict] = {
    "fixed_joints": {
        "type_name": "dict",
        "required": False,
        "description": "按关节名指定的硬固定值 {joint_name: value}（prismatic 用 m，revolute 用 rad）；保持完整串联链与全维输出且固定关节零漂移",
        "example": {"idx01_body_joint1": 0.17, "idx02_body_joint2": 0.54},
    },
    "joint_bounds": {
        "type_name": "dict",
        "required": False,
        "description": "按关节名指定的硬区间约束 {joint_name: [min, max] | {min, max, max_delta, delta_min, delta_max}}；相对约束需 reference_q 或 seed_q，只能收窄不能放宽模型硬限位",
        "example": {"idx01_body_joint1": {"max_delta": 0.08}, "idx02_body_joint2": {"delta_min": -0.2, "delta_max": 0.7}},
    },
    "constraint_stages": {
        "type_name": "list",
        "required": False,
        "description": "调用方显式授权的分级放宽阶段列表 [{name, fixed_joints, joint_bounds, random_starts, max_iterations, timeout_s, stop_on_converged}]；共享全局 timeout_s，不得放宽顶层硬约束",
    },
    "reference_q": {
        "type_name": "np.ndarray | dict",
        "required": False,
        "description": "当前关节参考状态（长度 dof 向量或完整 {joint_name: value} 映射），用于相对区间约束与归一化位移排序；缺省时回退到 seed_q",
    },
    "candidate_ranking": {
        "type_name": "dict",
        "required": False,
        "description": "仅作用于满足位姿容差与硬约束的有效候选的软偏好 {priority_joints, diversity_joints, displacement_scales, weights, diversity_weight}；weights 仅支持 {priority_displacement, continuity, limit_margin, pose_error}（不得传关节名，逐关节尺度请放 displacement_scales）；按量程或正尺度归一化，不直接把米和弧度相加",
    },
}

POSE_WIRE_SCHEMA = {
    "allowed_fields": ["position", "orientation", "frame_id", "timestamp", "valid"],
    "required_for_3d_kinematics": ["position", "orientation", "frame_id"],
    "orientation_format": "xyzw unit quaternion [x, y, z, w] (do NOT use 'quaternion')",
    "minimal_example": {"position": [0.5, 0.0, 0.5], "orientation": [0.0, 0.0, 0.0, 1.0], "frame_id": "base"},
}

JOINT_MODEL_WIRE_SCHEMA = {
    "origin_quaternion_format": "xyzw unit quaternion [x, y, z, w] (parent link frame -> joint zero frame)",
    "origin_position_unit": "m",
    "axis_frame": "joint zero frame unit vector",
    "limits_unit": "rad (revolute) or m (prismatic)",
    "base_frame_default": "base",
}


def _wire_schemas_for(meta, params) -> dict[str, dict]:
    schemas: dict[str, dict] = {}
    has_pose = (
        any(p["type_name"] == "Pose" for p in params.values())
        or any(kind == "Pose" for kind in meta.outputs.values())
    )
    has_model = any(p["type_name"] == "RobotModel" for p in params.values())
    if has_pose:
        schemas["Pose"] = dict(POSE_WIRE_SCHEMA)
    if has_model:
        schemas["JointModel"] = dict(JOINT_MODEL_WIRE_SCHEMA)
    return schemas


def skill_extensions(meta) -> dict[str, dict]:
    """Return optional backward-compatible extension inputs declared for a skill."""
    if meta.skill_id == "common.kinematics.inverse_kinematics_3d":
        return {k: dict(v) for k, v in IK_3D_EXTENSIONS.items()}
    return {}


def _example_inputs(meta, params) -> dict:
    required = {name: params[name] for name in params if params[name]["required"]}
    return {
        name: (POSE if p["type_name"] == "Pose" else EXAMPLES.get(name, f"<{p['type_name']}>"))
        for name, p in required.items()
    }


def _safety_and_scope_note(meta, profile: dict) -> str:
    if meta.skill_id in (
        "common.kinematics.inverse_kinematics_3d",
        "common.kinematics.inverse_kinematics",
        "common.kinematics.check_reachability_3d",
        "common.kinematics.check_reachability",
    ):
        return (
            "MCP status=success only means the call completed; check outputs.status=='CONVERGED' "
            "and diagnostics.status_layers. IK only checks modeled joints' static limits and FK error; "
            "unmodeled joints, whole-body dynamic safety, collision, and task completion are NOT evaluated."
        )
    if profile["capability_kind"] == "runtime_control":
        return (
            "Requires connected RobotAdapter (--mode mock or --mode simulation); returns "
            "UNSUPPORTED_OPERATION in offline mode and cannot clear external RLL Runtime safety_stop."
        )
    if profile["capability_kind"] == "recovery_advisor":
        return (
            "Rule-based offline text recommendation (retry/replan/abort) only; "
            "cannot clear or reset runtime safety_stop."
        )
    return profile["availability_note"]


def _compact(meta, params, *, execution_mode: str = "offline") -> dict:
    """精简模式：提供完整可调用的输入/输出摘要、能力边界与离线可用性，不含公式/示例。"""
    profile = capability_profile(meta, execution_mode=execution_mode)
    extensions = skill_extensions(meta)
    wire_schemas = _wire_schemas_for(meta, params)
    payload = {
        "metadata_mode": "compact",
        "skill_id": meta.skill_id, "name": meta.name,
        "description": meta.description,
        "domain": meta.category.value, "level": meta.level.value,
        "tags": list(meta.tags),
        "implementation_type": profile["implementation_type"],
        "capability_kind": profile["capability_kind"],
        "offline_supported": profile["offline_supported"],
        "available_in_current_mode": profile["available_in_current_mode"],
        "required_state": list(meta.required_state),
        "required_capabilities": list(meta.required_capabilities),
        "inputs": {
            name: {
                "type_name": p["type_name"], "required": p["required"],
                "unit": p["unit"], "default": p["default"],
                "allows_none": p["allows_none"],
                "value_range": p["value_range"],
                "description": p["description"],
                "semantic": p["semantic"],
            }
            for name, p in sorted(params.items(), key=lambda item: not item[1]["required"])
        },
        "outputs": {
            name: {"type_name": kind, "semantics": meta.output_semantics.get(name, "")}
            for name, kind in meta.outputs.items()
        },
        "units": dict(meta.units),
        "coordinate_conventions": {
            "length_unit": COORDINATE_CONVENTIONS["length_unit"],
            "angle_unit": COORDINATE_CONVENTIONS["angle_unit"],
            "quaternion_order": COORDINATE_CONVENTIONS["quaternion_order"],
        },
        "scope": meta.scope,
        "frames": meta.frame_requirement,
        "preconditions": list(meta.preconditions),
        "unsupported_conditions": list(meta.unsupported_conditions),
        "success_criteria": list(meta.success_criteria),
        "exceptions": list(meta.exceptions),
        "safety_and_scope_note": _safety_and_scope_note(meta, profile),
        "usage_hint": "调用 get_skill_metadata(skill_id, mode='full') 可获取完整契约（公式/算法/示例）",
    }
    if wire_schemas:
        payload["wire_schemas"] = wire_schemas
    if extensions:
        payload["extensions"] = {
            "optional_inputs": extensions,
            "fallback": (
                "If an older server omits 'extensions', fall back to standard seed_q, "
                "include_alternatives=true, max_solutions<=10 and filter candidates client-side."
            ),
        }
    return payload


def describe(registry, skill_id, mode: str = "full", *, execution_mode: str = "offline") -> dict:
    """返回技能契约。mode='full'（默认，兼容既有 Client）或 'compact'（精简）。"""
    mode = (mode or "full").strip().lower()
    if mode not in ("full", "compact"):
        raise ValidationError("metadata mode 只能为 full 或 compact", mode=mode)
    meta = registry.get(skill_id).metadata
    params = parameters(meta)
    if mode == "compact":
        return encode(_compact(meta, params, execution_mode=execution_mode))
    profile = capability_profile(meta, execution_mode=execution_mode)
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
        "capability_profile": profile,
        "result_semantics": {
            "execution": (
                "result.status describes the CALL outcome, not whether the physical task succeeded. "
                "For verification skills, status=success with outputs.success=false is a valid "
                "negative assessment. Consult success_criteria, outputs, diagnostics.status_layers and postconditions."
            ),
            "safety_and_scope": _safety_and_scope_note(meta, profile),
            "provenance": PROVENANCE_GUIDE,
        },
    }
    extensions = skill_extensions(meta)
    wire_schemas = _wire_schemas_for(meta, params)
    extra = {}
    if wire_schemas:
        extra["wire_schemas"] = wire_schemas
    if extensions:
        extra["extensions"] = {
            "optional_inputs": extensions,
            "fallback": (
                "If an older server omits 'extensions', fall back to standard seed_q, "
                "include_alternatives=true, max_solutions<=10 and filter candidates client-side."
            ),
        }
    payload = encode({**registry.describe(skill_id), **summary(meta),
                      "metadata_mode": "full",
                      "capability_kind": profile["capability_kind"],
                      "offline_supported": profile["offline_supported"],
                      "available_in_current_mode": profile["available_in_current_mode"],
                      "safety_and_scope_note": _safety_and_scope_note(meta, profile),
                      **extra,
                      "parameters": params, "agent_contract": contract,
                      "math_formula": meta.math_formula,
                      "algorithm": meta.algorithm,
                      "exceptions": list(meta.exceptions),
                      "examples": [dict(item) for item in meta.examples],
                      "example": {"skill_id": skill_id, "inputs": args,
                                  "context_id": "<context_id>"}})
    return payload
