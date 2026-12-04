"""core.exceptions — 统一异常类型。"""
from __future__ import annotations


class SkillLibraryError(Exception):
    """技能库异常基类。所有本库抛出的异常均继承此类。"""

    def __init__(self, message: str, **details: object) -> None:
        super().__init__(message)
        self.message = message
        self.details = details

    def __str__(self) -> str:
        return f"{self.message} | {self.details}" if self.details else self.message


class ValidationError(SkillLibraryError):
    """输入参数或数据结构校验失败。"""


class SkillNotFoundError(SkillLibraryError):
    """按 skill_id 未找到已注册技能。"""


class DuplicateSkillError(SkillLibraryError):
    """重复注册同一 skill_id。"""


class DependencyError(SkillLibraryError):
    """技能依赖缺失、循环或未满足。"""


class MissingSkillDependency(DependencyError):
    """已进入的工作流分支缺少它需要的注册技能。"""


class PreconditionError(SkillLibraryError):
    """技能执行前置条件不满足。"""


class PostconditionError(SkillLibraryError):
    """技能执行后置条件不满足。"""


class ExecutionError(SkillLibraryError):
    """技能执行过程中发生错误。"""


class RobotAdapterError(SkillLibraryError):
    """机器人适配器接口错误。"""


class ConfigurationError(SkillLibraryError):
    """配置或元数据错误。"""
