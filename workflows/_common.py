"""workflows._common — 复合技能共享的调度辅助。"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from core import SkillResult, ExecutionStatus, VerificationInfo
from core.exceptions import SkillLibraryError


@dataclass
class WorkflowStepResult:
    """复合技能结构化步骤执行记录。"""
    skill_id: str
    status: str
    execution_time_ms: float = 0.0
    outputs: dict[str, Any] | None = None
    failure_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "skill_id": self.skill_id, "status": self.status,
            "execution_time_ms": self.execution_time_ms,
            "outputs_keys": sorted((self.outputs or {}).keys()),
            "failure_reason": self.failure_reason,
        }


class WorkflowError(SkillLibraryError):
    """复合技能流程错误。

    除继承的 details 字典外，提供 detail / skill_id 便捷属性，
    供复合技能在失败分支中读取子技能错误并诊断。
    """

    def __init__(self, message: str, **details: object) -> None:
        super().__init__(message, **details)
        self.detail = details.get("detail", "")
        self.skill_id = details.get("skill_id", "")


def call_skill(executor, context, skill_id: str, inputs: dict) -> SkillResult:
    """调用已注册的底层技能，失败时抛出 WorkflowError（含子技能信息）。"""
    result = executor.execute(skill_id, inputs, context)
    if not result.success:
        raise WorkflowError(
            f"子技能 {skill_id} 执行失败",
            skill_id=skill_id,
            detail=result.error,
            status=result.status.value,
        )
    return result


def retry_skill(executor, context, skill_id: str, inputs: dict, attempts: int = 2) -> SkillResult:
    """失败重试：按 attempts 次数重新执行同一技能。"""
    last = None
    for i in range(max(1, attempts)):
        last = executor.execute(skill_id, inputs, context)
        if last.success:
            return last
    raise WorkflowError(f"子技能 {skill_id} 重试 {attempts} 次后仍失败", skill_id=skill_id, detail=last.error if last else "")


def make_result(skill_id: str, outputs: dict, verification: VerificationInfo, source: str = "mock") -> SkillResult:
    """构造复合技能结果。"""
    status = ExecutionStatus.SUCCESS if verification.passed else ExecutionStatus.VERIFICATION_FAILED
    return SkillResult(skill_id=skill_id, status=status, outputs=outputs, verification=verification, source=source)
