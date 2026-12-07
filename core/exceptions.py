"""core.exceptions — 统一异常类型与结构化错误码。

错误码规范（MCP 执行结果与工具调用的 ``error.error_code`` 使用同一枚举）：

- ``VALIDATION_ERROR``：输入参数/数据结构不合法（可修正后重试）；
- ``UNSUPPORTED_OPERATION``：当前实现/环境不支持该操作（如 offline 模式下的机器人动作）；
- ``OUT_OF_RANGE``：数值超出允许范围/资源上限（可修正输入后重试）；
- ``UNREACHABLE``：目标在工作空间/可达范围之外（可调整目标后重试）；
- ``NUMERICAL_FAILURE``：数值算法未收敛或一致性校验失败；
- ``DEPENDENCY_ERROR``：技能依赖缺失或未满足；
- ``INTERNAL_ERROR``：未预期内部错误（不可通过重试输入修复）。

所有本库异常均继承 :class:`SkillLibraryError`；``error_code`` 与 ``recoverable``
是类级常量，由 ``SkillResult.failure`` 记录并透传到 MCP 错误对象。
"""
from __future__ import annotations

ERROR_CODES = (
    "VALIDATION_ERROR",
    "UNSUPPORTED_OPERATION",
    "OUT_OF_RANGE",
    "UNREACHABLE",
    "NUMERICAL_FAILURE",
    "DEPENDENCY_ERROR",
    "INTERNAL_ERROR",
)


class SkillLibraryError(Exception):
    """技能库异常基类。所有本库抛出的异常均继承此类。"""

    error_code = "INTERNAL_ERROR"
    recoverable = False

    def __init__(self, message: str, **details: object) -> None:
        super().__init__(message)
        self.message = message
        self.details = details

    def __str__(self) -> str:
        return f"{self.message} | {self.details}" if self.details else self.message


class ValidationError(SkillLibraryError):
    """输入参数或数据结构校验失败。"""

    error_code = "VALIDATION_ERROR"
    recoverable = True


class SkillNotFoundError(SkillLibraryError):
    """按 skill_id 未找到已注册技能。"""

    error_code = "VALIDATION_ERROR"
    recoverable = True


class DuplicateSkillError(SkillLibraryError):
    """重复注册同一 skill_id。"""

    error_code = "VALIDATION_ERROR"
    recoverable = False


class DependencyError(SkillLibraryError):
    """技能依赖缺失、循环或未满足。"""

    error_code = "DEPENDENCY_ERROR"
    recoverable = False


class MissingSkillDependency(DependencyError):
    """已进入的工作流分支缺少它需要的注册技能。"""


class PreconditionError(SkillLibraryError):
    """技能执行前置条件不满足（当前状态下该操作不可用）。"""

    error_code = "UNSUPPORTED_OPERATION"
    recoverable = False


class PostconditionError(SkillLibraryError):
    """技能执行后置条件不满足。"""

    error_code = "INTERNAL_ERROR"
    recoverable = False


class ExecutionError(SkillLibraryError):
    """技能执行过程中发生错误。"""

    error_code = "INTERNAL_ERROR"
    recoverable = False


class RobotAdapterError(SkillLibraryError):
    """机器人适配器接口错误。"""

    error_code = "INTERNAL_ERROR"
    recoverable = False


class ConfigurationError(SkillLibraryError):
    """配置或元数据错误。"""

    error_code = "VALIDATION_ERROR"
    recoverable = True


# ---- 细粒度错误类型（供新算法与严格模式使用；旧异常类型保持不变） ----

class UnsupportedOperationError(SkillLibraryError):
    """当前实现或运行环境不支持该操作。"""

    error_code = "UNSUPPORTED_OPERATION"
    recoverable = False


class OutOfRangeError(ValidationError):
    """数值超出允许范围或资源上限。"""

    error_code = "OUT_OF_RANGE"
    recoverable = True


class UnreachableError(SkillLibraryError):
    """目标在工作空间/可达范围之外。"""

    error_code = "UNREACHABLE"
    recoverable = True


class NumericalFailureError(ExecutionError):
    """数值算法未收敛或数值一致性校验失败。"""

    error_code = "NUMERICAL_FAILURE"
    recoverable = True


def error_code_for(exc: BaseException) -> str:
    """返回异常对应的统一错误码（未知异常归为 INTERNAL_ERROR）。"""
    code = getattr(exc, "error_code", "") or getattr(type(exc), "error_code", "")
    return code if code in ERROR_CODES else "INTERNAL_ERROR"


def is_recoverable(exc: BaseException) -> bool:
    """按异常类型判断调用方可否通过修正输入/重试恢复。"""
    return bool(getattr(exc, "recoverable", getattr(type(exc), "recoverable", False)))
