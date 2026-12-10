"""core.skill_result — 统一技能执行结果。"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from .exceptions import SkillLibraryError, error_code_for, is_recoverable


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
    def computation(cls, *, observation_source: str = "none",
                    adapter_type: str = "none",
                    adapter_source: str = "none") -> "Provenance":
        """构造计算来源 Provenance。

        computation 的执行验证环境统一记为 ``offline``。观测来源和适配器来源
        独立保留，因此“计算 + Mock 观测”不会被改写为 Mock 执行，也不会把
        Mock 观测伪装成真实传感器数据。
        """
        return cls(
            execution_source="computation",
            observation_source=observation_source,
            adapter_type=adapter_type,
            validation_environment="offline",
            adapter_source=adapter_source,
            execution_mode="computation",
        )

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
    error_code: str = ""
    error_details: dict[str, Any] = field(default_factory=dict)
    recoverable: bool = False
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
        """由异常构造失败结果，并提取统一错误码 / details / recoverable。

        异常可在 details 中显式覆盖 ``error_code``（例如既有 ValidationError
        路径把“数值越界”标为 OUT_OF_RANGE），未覆盖时按异常类映射。
        """
        details = dict(getattr(exc, "details", {}) or {})
        explicit_code = details.pop("error_code", None)
        explicit_recoverable = details.pop("recoverable", None)
        code = explicit_code if isinstance(explicit_code, str) and explicit_code else error_code_for(exc)
        recoverable = bool(explicit_recoverable) if explicit_recoverable is not None else is_recoverable(exc)
        return cls(
            skill_id=skill_id, status=ExecutionStatus.FAILED,
            error=str(exc), error_type=type(exc).__name__, source=source,
            error_code=code, error_details=details, recoverable=recoverable,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "skill_id": self.skill_id,
            "status": self.status.value,
            "outputs": self.outputs,
            "error": self.error,
            "error_type": self.error_type,
            "error_code": self.error_code,
            "error_details": dict(self.error_details),
            "recoverable": self.recoverable,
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
