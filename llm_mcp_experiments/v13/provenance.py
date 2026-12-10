"""v1.3 Provenance 校验：执行来源、环境与上下文引用必须完整且自洽。

关键动作步骤（机器人动作、workflow、mock 状态操作）必须具备：

    execution_source / execution_mode / validation_environment / run_id / context_id

来源枚举严格区分 computation / mock / simulation / hardware；缺失关键字段、
来源与环境不匹配、把 mock 写成 simulation/hardware 都会被拒绝通过（返回问题列表）。
"""
from __future__ import annotations

import json
from typing import Any

EXECUTION_SOURCES = ("computation", "mock", "simulation", "hardware")
REQUIRED_PROVENANCE_FIELDS = (
    "execution_source",
    "execution_mode",
    "validation_environment",
)
REQUIRED_STEP_FIELDS = ("run_id", "context_id")

ALLOWED_ENVIRONMENTS: dict[str, frozenset[str]] = {
    "computation": frozenset({"offline"}),
    "mock": frozenset({"mock_scene", "task_state_simulation"}),
    "simulation": frozenset({"simulation"}),
    "hardware": frozenset({"hardware"}),
}

MANAGED_ACTION_PREFIXES = ("execution.", "workflow.")
MANAGED_MOCK_STATE_SKILLS = frozenset({
    "perception.detect_object",
    "perception.estimate_object_pose",
    "perception.get_scene_state",
    "perception.estimate_object_dimensions",
    "perception.estimate_robot_state",
    "feedback.verify_grasp",
    "feedback.verify_placement",
    "feedback.verify_stack",
    "feedback.verify_lift",
    "feedback.detect_object_slippage",
})


def validate_provenance(provenance: Any, *, run_id: str | None = None,
                        context_id: str | None = None,
                        require_refs: bool = True) -> list[str]:
    """校验一份 provenance；返回问题列表，空列表表示通过。"""
    problems: list[str] = []
    if not isinstance(provenance, dict):
        return ["provenance is missing or not an object"]
    for field_name in REQUIRED_PROVENANCE_FIELDS:
        value = provenance.get(field_name)
        if value is None or (isinstance(value, str) and not value.strip()):
            problems.append(f"missing provenance.{field_name}")
    source = provenance.get("execution_source")
    environment = provenance.get("validation_environment")
    if source is not None and source not in EXECUTION_SOURCES:
        problems.append(f"unknown execution_source={source!r}")
    if source in ALLOWED_ENVIRONMENTS and environment is not None:
        if environment not in ALLOWED_ENVIRONMENTS[source]:
            problems.append(
                f"validation_environment={environment!r} does not match execution_source={source!r}")
    if require_refs:
        actual_run = provenance.get("run_id") or run_id
        actual_context = provenance.get("context_id") or context_id
        if not actual_run:
            problems.append("missing run_id")
        if not actual_context:
            problems.append("missing context_id")
    return problems


def validate_action_steps(steps: list[dict[str, Any]], *, mode: str | None = None) -> list[str]:
    """校验任务记录中的关键动作步骤（execution_steps）。

    参数
    ----
    steps:
        ``TaskRecord.execution_steps``（或等价的 execution 列表）。
    mode:
        任务运行模式（offline/mock）。offline 不允许 mock/simulation/hardware 动作。
    """
    problems: list[str] = []
    for index, step in enumerate(steps or []):
        skill_id = str(step.get("skill_id", ""))
        provenance = step.get("provenance") or {}
        source = provenance.get("execution_source") if isinstance(provenance, dict) else None
        is_action = skill_id.startswith(MANAGED_ACTION_PREFIXES)
        is_mock_state = skill_id in MANAGED_MOCK_STATE_SKILLS
        if not (is_action or is_mock_state or source not in (None, "computation")):
            continue
        label = f"step[{index}] {skill_id or '<unknown>'}"
        if not isinstance(provenance, dict) or not provenance:
            problems.append(f"{label}: missing provenance")
            continue
        for item in validate_provenance(
                provenance, run_id=step.get("run_id"), context_id=step.get("context_id")):
            problems.append(f"{label}: {item}")
        if mode == "offline" and source in ("mock", "simulation", "hardware"):
            problems.append(f"{label}: offline mode cannot have execution_source={source!r}")
        if mode == "mock" and source in ("simulation", "hardware"):
            problems.append(f"{label}: mock mode cannot claim execution_source={source!r}")
    return problems


def _as_document(record: Any) -> dict:
    if hasattr(record, "to_dict"):
        record = record.to_dict()
    return record if isinstance(record, dict) else {}


def _canonical(value: Any) -> str:
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
    except (TypeError, ValueError):
        return str(value)


def _collect_step_sources(document: dict) -> list[tuple[str, list[dict]]]:
    """收集所有非空执行步骤列表，支持 TaskRecord 与实验 JSON 的常见包裹形状。"""
    sources: list[tuple[str, list[dict]]] = []
    seen_lists: set[int] = set()

    def add(label: str, value: Any) -> None:
        if not isinstance(value, list) or not value:
            return
        if id(value) in seen_lists:
            return
        steps = [item for item in value if isinstance(item, dict)]
        if not steps:
            return
        seen_lists.add(id(value))
        sources.append((label, steps))

    containers = [("record", document)]
    inner = document.get("record")
    if isinstance(inner, dict) and inner is not document:
        containers.append(("record.record", inner))
    agent = document.get("agent")
    if isinstance(agent, dict):
        containers.append(("agent", agent))
    for prefix, container in containers:
        add(f"{prefix}.execution_steps", container.get("execution_steps"))
        add(f"{prefix}.executions", container.get("executions"))
    return sources


def _collect_modes(document: dict) -> tuple[str | None, list[str]]:
    values: list[tuple[str, str]] = []

    def add(label: str, value: Any) -> None:
        if isinstance(value, str) and value.strip():
            values.append((label, value.strip()))

    add("mode", document.get("mode"))
    inner = document.get("record")
    if isinstance(inner, dict):
        add("record.mode", inner.get("mode"))
    agent = document.get("agent")
    if isinstance(agent, dict):
        add("agent.mode", agent.get("mode"))
    for label, container in (("environment", document.get("environment")),
                             ("record.environment",
                              inner.get("environment") if isinstance(inner, dict) else None)):
        if isinstance(container, dict):
            add(f"{label}.execution_mode", container.get("execution_mode"))
    distinct = {value for _, value in values}
    if len(distinct) > 1:
        return None, [
            "conflicting mode/environment values: "
            + ", ".join(f"{label}={value}" for label, value in values)]
    return (next(iter(distinct)) if distinct else None), []


def _richness(steps: list[dict]) -> int:
    return sum(1 for step in steps
               if isinstance(step.get("provenance"), dict) and step["provenance"])


def _step_key(step: dict, ordinal: int) -> tuple:
    key = (step.get("index"), step.get("run_id"), step.get("context_id"),
           step.get("skill_id"))
    if all(value in (None, "") for value in key):
        return ("ordinal", ordinal)
    return key


def _merge_step_sources(sources: list[tuple[str, list[dict]]]
                        ) -> tuple[list[dict], list[str]]:
    """按 index/run/context/skill 合并；空 provenance 被更完整来源补齐，冲突不静默。"""
    if not sources:
        return [], []
    problems: list[str] = []
    ordered = sorted(sources, key=lambda item: (-_richness(item[1]), item[0]))
    merged: list[dict] = []
    positions: dict[tuple, int] = {}
    index_keys: dict[Any, tuple] = {}
    for label, steps in ordered:
        for ordinal, step in enumerate(steps):
            key = _step_key(step, ordinal)
            index = step.get("index")
            if index is not None:
                previous = index_keys.get(index)
                if previous is not None and previous != key:
                    problems.append(
                        f"conflicting steps for index={index}: {previous!r} vs {key!r}")
                index_keys[index] = key
            provenance = step.get("provenance")
            if key not in positions:
                positions[key] = len(merged)
                merged.append(dict(step))
                continue
            current = merged[positions[key]]
            current_prov = current.get("provenance")
            if not current_prov and provenance:
                merged[positions[key]] = dict(step)
            elif (isinstance(current_prov, dict) and isinstance(provenance, dict)
                  and current_prov and provenance
                  and _canonical(current_prov) != _canonical(provenance)):
                problems.append(
                    f"conflicting provenance for {key!r}: "
                    f"{label} differs from earlier source")
    return merged, problems


def validate_record(record: Any) -> list[str]:
    """校验 TaskRecord / 实验 JSON / 包裹信封中的关键 provenance。

    支持的执行步骤位置：TaskRecord 对象、to_dict()、execution_steps、executions、
    agent.execution_steps、agent.executions、record.execution_steps/executions，
    以及实验 JSON 顶层 executions。某字段存在但为空时继续读取其他位置；多个来源
    以 provenance 更完整者优先，重复步骤按 index/run/context/skill 合并，冲突不静默。
    """
    document = _as_document(record)
    if not document:
        return ["record is not a dict"]
    mode, mode_problems = _collect_modes(document)
    sources = _collect_step_sources(document)
    if not sources:
        return mode_problems
    merged, merge_problems = _merge_step_sources(sources)
    problems = list(mode_problems) + list(merge_problems)
    problems.extend(validate_action_steps(merged, mode=mode))
    # 去重但保留首次出现顺序。
    return list(dict.fromkeys(problems))


__all__ = [
    "EXECUTION_SOURCES", "REQUIRED_PROVENANCE_FIELDS", "REQUIRED_STEP_FIELDS",
    "ALLOWED_ENVIRONMENTS", "MANAGED_ACTION_PREFIXES", "MANAGED_MOCK_STATE_SKILLS",
    "validate_provenance", "validate_action_steps", "validate_record",
]
