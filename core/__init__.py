"""core — 统一数据类型与异常。

所有技能共享的数据契约，避免重复定义。
坐标与单位约定见 types.py 的 COORDINATE_CONVENTIONS。
"""
from .exceptions import (
    SkillLibraryError, ValidationError, SkillNotFoundError,
    DuplicateSkillError, DependencyError, MissingSkillDependency, PreconditionError,
    PostconditionError, ExecutionError, RobotAdapterError,
    ConfigurationError,
)
from .types import (
    COORDINATE_CONVENTIONS, RobotCapabilities, Pose, JointVector, Trajectory,
    PlanningConstraints, RobotModel, quat_to_rotmat, rotmat_to_quat,
    quat_multiply, quat_conjugate,
)
from .states import GripperState, RobotState, ObjectState, WorldState
from .skill_result import ExecutionStatus, VerificationInfo, Provenance, SkillResult
from .skill import (
    SkillCategory, SkillLevel, ImplementationType, SkillStatus,
    SkillParameter, SkillMetadata, BaseSkill,
)

__all__ = [
    "SkillLibraryError", "ValidationError", "SkillNotFoundError",
    "DuplicateSkillError", "DependencyError", "MissingSkillDependency", "PreconditionError",
    "PostconditionError", "ExecutionError", "RobotAdapterError",
    "ConfigurationError", "COORDINATE_CONVENTIONS", "RobotCapabilities", "Pose", "JointVector",
    "Trajectory", "PlanningConstraints", "RobotModel", "quat_to_rotmat",
    "rotmat_to_quat", "quat_multiply", "quat_conjugate", "GripperState", "RobotState",
    "ObjectState", "WorldState", "ExecutionStatus", "VerificationInfo", "Provenance",
    "SkillResult", "SkillCategory", "SkillLevel", "ImplementationType",
    "SkillStatus", "SkillParameter", "SkillMetadata", "BaseSkill",
]
