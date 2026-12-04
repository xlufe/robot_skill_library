"""core.skill_result — 统一技能执行结果。"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from .exceptions import SkillLibraryError


class ExecutionStatus(str, Enum):
    """技能执行状态。"""
    PENDING = "pending"
    RUNNING = "running"
    SUCCESS = "success"
    FAILED = "failed"
    VERIFICATION_FAILED = "verification_failed"


@dataclass
class VerificationInfo:
    """结果验证信息。passed 表示验证动作本身完成；checks 为各项判定。"""
    passed: bool
    checks: dict[str, bool] = field(default_factory=dict)
    message: str = ""

    def all_checks_passed(self) -> bool:
        """所有检查项均为 True 且验证成功。"""
        return self.passed and all(self.checks.values())

    @property
    def assessment(self) -> bool:
        """任务评估结论：检查项全部通过。用于与「验证动作是否执行成功」区分。"""
        return self.all_checks_passed()


@dataclass(frozen=True)
class Provenance:
    """执行来源追踪：区分执行来源、观察来源、适配器类型与验证环境。"""
    execution_source: str = "mock"
    observation_source: str = "mock"
    adapter_type: str = "none"
    validation_environment: str = "mock_scene"
    adapter_source: str = "none"
    execution_mode: str = "unspecified"

    @classmethod
    def computation(cls) -> "Provenance":
        return cls(execution_source="computation", observation_source="none",
                   execution_mode="computation", validation_environment="computation")

    @property
    def result_source(self) -> str:
        # SkillResult 的兼容字段仅接受 mock / simulation / hardware。
        return "mock" if self.execution_source == "computation" else self.execution_source

    def to_dict(self) -> dict[str, str]:
        return {
            "execution_source": self.execution_source,
            "observation_source": self.observation_source,
            "adapter_type": self.adapter_type,
            "validation_environment": self.validation_environment,
            "adapter_source": self.adapter_source,
            "execution_mode": self.execution_mode,
        }


@dataclass
class SkillResult:
    """统一技能执行结果。

    source: 执行来源（mock / simulation / hardware），禁止把 mock 标为 hardware。
    provenance: 结构化来源追踪；timestamp: 真实执行时间戳（Unix 秒）。
    """
    skill_id: str
    status: ExecutionStatus
    outputs: dict[str, Any] = field(default_factory=dict)
    error: str = ""
    error_type: str = ""
    execution_time_ms: float = 0.0
    verification: VerificationInfo | None = None
    source: str = "mock"
    logs: list[str] = field(default_factory=list)
    timestamp: float = 0.0
    provenance: Provenance | None = None

    def __post_init__(self) -> None:
        if self.source not in ("mock", "simulation", "hardware"):
            raise SkillLibraryError("SkillResult.source 必须为 mock / simulation / hardware", source=self.source)
        if self.timestamp <= 0:
            self.timestamp = time.time()  # 真实时间戳，不再默认 0
        if self.provenance is None:
            self.provenance = Provenance(execution_source=self.source)

    @property
    def success(self) -> bool:
        return self.status == ExecutionStatus.SUCCESS

    @classmethod
    def failure(cls, skill_id: str, exc: BaseException, source: str = "mock") -> "SkillResult":
        return cls(
            skill_id=skill_id, status=ExecutionStatus.FAILED,
            error=str(exc), error_type=type(exc).__name__, source=source,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "skill_id": self.skill_id,
            "status": self.status.value,
            "outputs": self.outputs,
            "error": self.error,
            "error_type": self.error_type,
            "execution_time_ms": self.execution_time_ms,
            "verification": None if self.verification is None else {
                "passed": self.verification.passed,
                "checks": self.verification.checks,
                "message": self.verification.message,
            },
            "source": self.source,
            "provenance": self.provenance.to_dict() if self.provenance else None,
            "logs": list(self.logs),
            "timestamp": self.timestamp,
        }
