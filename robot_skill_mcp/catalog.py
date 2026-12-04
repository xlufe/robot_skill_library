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
    "joint_positions": [0,0,0], "start_joints": [0,0,0], "goal_joints": [.1,.2,0],
    "object_id": "red_cube", "source_id": "red_cube", "target_id": "green_cube",
    "object_state": BOX, "objects": {"red_cube": BOX}, "strategy": "top_grasp",
    "task_type": "pick_and_place", "error": "target unreachable", "failed_skill_id": "planning.solve_constrained_ik",
    "lift_height_m": .04, "required_lift_m": .04, "initial_height_m": 0,
    "trajectory": {"$type": "Trajectory", "points": [{"values":[0,0,0]}, {"values":[.1,0,0]}],
                   "timestamps": [0,1]},
}
PROVENANCE_GUIDE = (
    "Provenance is authoritative for execution origin. Read result.provenance.execution_source, "
    "adapter_source and validation_environment. SkillResult.source is a compatibility field: "
    "it can be mock for pure computation and alone cannot establish mock or hardware execution."
)


def select(registry, domain=None, level=None):
    if domain is not None:
        domain = SkillCategory(ALIASES.get(domain.strip(), domain.strip().lower()))
    if level is not None:
        level = SkillLevel(level.strip().upper())
    return [s.metadata for s in registry.list_all()
            if (domain is None or s.metadata.category == domain) and (level is None or s.metadata.level == level)]


def summary(meta):
    return {"skill_id": meta.skill_id, "name": meta.name, "description": meta.description,
            "domain": meta.category.value, "level": meta.level.value}


def search(registry, query, domain):
    query = query.strip().lower()
    if not query:
        raise ValidationError("query cannot be empty")
    words = set(re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]+", query))
    for phrase in re.findall(r"[\u4e00-\u9fff]{2,}", query):
        words.update(phrase[i:i+2] for i in range(len(phrase)-1))
    matches = []
    for meta in select(registry, domain):
        haystack = " ".join((meta.name, meta.skill_id, meta.description, meta.scope, *meta.tags)).lower()
        score = 5 * (query in haystack) + sum(len(w) for w in words if w in haystack)
        if score:
            matches.append((-score, meta.skill_id, summary(meta)))
    return [item for _, _, item in sorted(matches)]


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


def describe(registry, skill_id):
    meta = registry.get(skill_id).metadata
    params = parameters(meta)
    args = {name: POSE if p["type_name"] == "Pose" else EXAMPLES.get(name, f"<{p['type_name']}>")
            for name, p in params.items() if p["required"]}
    # Agent-facing contract: what it does / inputs / outputs / units & frames /
    # preconditions / robot capabilities / unsupported cases / success criteria.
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
    return encode({**registry.describe(skill_id), **summary(meta),
                   "parameters": params, "agent_contract": contract,
                   "example": {"skill_id": skill_id, "inputs": args, "context_id": "<context_id>"}})
