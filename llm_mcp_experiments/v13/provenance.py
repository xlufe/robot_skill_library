"""v1.3 Provenance 校验：执行来源、环境与上下文引用必须完整且自洽。

关键动作步骤（机器人动作、workflow、mock 状态操作）必须具备：

    execution_source / execution_mode / validation_environment / run_id / context_id

来源枚举严格区分 computation / mock / simulation / hardware；缺失关键字段、
来源与环境不匹配、把 mock 写成 simulation/hardware 都会被拒绝通过（返回问题列表）。
"""
from __future__ import annotations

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
        is_action = skill_id.startswith(("execution.", "workflow."))
        is_mock_state = skill_id in {
            "perception.detect_object", "perception.estimate_object_pose",
            "perception.get_scene_state", "perception.estimate_object_dimensions",
            "perception.estimate_robot_state", "feedback.verify_grasp",
            "feedback.verify_placement", "feedback.verify_stack", "feedback.verify_lift",
            "feedback.detect_object_slippage",
        }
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


def validate_record(record: Any) -> list[str]:
    """校验 TaskRecord / record dict 的关键 provenance，供 Oracle 与测试使用。"""
    if hasattr(record, "to_dict"):
        record = record.to_dict()
    if not isinstance(record, dict):
        return ["record is not a dict"]
    return validate_action_steps(
        list(record.get("execution_steps") or []),
        mode=record.get("mode"),
    )


__all__ = [
    "EXECUTION_SOURCES", "REQUIRED_PROVENANCE_FIELDS", "REQUIRED_STEP_FIELDS",
    "ALLOWED_ENVIRONMENTS", "validate_provenance", "validate_action_steps", "validate_record",
]
