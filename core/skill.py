"""core.skill — 统一技能元数据与技能接口。"""
from __future__ import annotations

import json
import re
import time
from abc import ABC, abstractmethod
from copy import deepcopy
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional

import numpy as np
import yaml

from .exceptions import ValidationError, ExecutionError
from .skill_result import ExecutionStatus, SkillResult, VerificationInfo, Provenance
from .states import GripperState, ObjectState, RobotState, WorldState
from .types import JointVector, PlanningConstraints, Pose, RobotModel, Trajectory


class SkillCategory(str, Enum):
    PERCEPTION = "perception"
    DECISION = "decision"
    PLANNING = "planning"
    EXECUTION = "execution"
    FEEDBACK = "feedback"
    COMMON = "common"


class SkillLevel(str, Enum):
    L1 = "L1"
    L2 = "L2"
    L3 = "L3"


class ImplementationType(str, Enum):
    FUNCTION = "function"
    SOLVER = "solver"
    RULE = "rule"
    CONTROLLER = "controller"
    COMPOSITE = "composite"
    MOCK = "mock"
    LEARNED = "learned"


class SkillStatus(str, Enum):
    CANDIDATE = "candidate"
    UNIT_TESTED = "unit_tested"
    SIMULATION_VERIFIED = "simulation_verified"
    HARDWARE_VERIFIED = "hardware_verified"
    RELEASED = "released"
    DEPRECATED = "deprecated"


@dataclass
class SkillParameter:
    """结构化技能参数契约。"""
    name: str
    type_name: str
    required: bool = True
    default: Any = None
    allows_none: bool = False
    description: str = ""
    unit: str | None = None
    value_range: tuple[float, float] | None = None
    semantic: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name, "type_name": self.type_name,
            "required": self.required, "default": self.default,
            "allows_none": self.allows_none, "description": self.description,
            "unit": self.unit, "value_range": self.value_range,
            "semantic": self.semantic,
        }


@dataclass
class SkillMetadata:
    """机器可读的技能描述。字段与 configs/skills 下的 YAML 一一对应。"""
    skill_id: str
    name: str
    description: str
    category: SkillCategory
    level: SkillLevel
    inputs: dict[str, str] = field(default_factory=dict)
    outputs: dict[str, str] = field(default_factory=dict)
    dependencies: tuple[str, ...] = ()
    preconditions: tuple[str, ...] = ()
    postconditions: tuple[str, ...] = ()
    implementation_type: ImplementationType = ImplementationType.FUNCTION
    status: SkillStatus = SkillStatus.CANDIDATE
    version: str = "0.1.0"
    tags: tuple[str, ...] = ()
    # 结构化契约（可选，逐步取代字符串字典）
    parameter_specs: tuple[SkillParameter, ...] = ()
    skill_dependencies: tuple[str, ...] = ()   # 所有可能在运行时调用的技能
    required_state: tuple[str, ...] = ()       # 执行前必须具备的状态/观察
    scope: str = ""  # 适用条件、模型或验证环境的边界
    conditional_skill_dependencies: tuple[str, ...] = ()  # skill_dependencies 中仅在特定分支调用的子集
    required_capabilities: tuple[str, ...] = ()
    conditional_required_capabilities: dict[str, tuple[str, ...]] = field(default_factory=dict)
    # Agent 可读的技能说明字段（任务3）：输出语义、单位/坐标系、不支持场景、成功判据
    output_semantics: dict[str, str] = field(default_factory=dict)
    units: dict[str, str] = field(default_factory=dict)
    frame_requirement: str = ""
    unsupported_conditions: tuple[str, ...] = ()
    success_criteria: tuple[str, ...] = ()
    # 完整 Metadata（full 模式）字段：数学公式、算法说明、异常清单、调用示例
    math_formula: str = ""
    algorithm: str = ""
    exceptions: tuple[str, ...] = ()
    examples: tuple[dict[str, Any], ...] = ()

    def __post_init__(self) -> None:
        if isinstance(self.category, str):
            self.category = SkillCategory(self.category)
        if isinstance(self.level, str):
            self.level = SkillLevel(self.level)
        if isinstance(self.implementation_type, str):
            self.implementation_type = ImplementationType(self.implementation_type)
        if isinstance(self.status, str):
            self.status = SkillStatus(self.status)
        self.validate()

    def validate(self) -> None:
        if not self.skill_id or "." not in self.skill_id:
            raise ValidationError("skill_id 必须非空且形如 domain.skill_name", skill_id=self.skill_id)
        if not self.name or not self.description:
            raise ValidationError("技能 name 与 description 不得为空")
        if not self.version:
            raise ValidationError("技能 version 不得为空")
        if not isinstance(self.inputs, dict) or not isinstance(self.outputs, dict):
            raise ValidationError("inputs / outputs 必须为字典")
        # 版本格式：x.y.z
        if not re.fullmatch(r"\d+\.\d+\.\d+", self.version):
            raise ValidationError("version 必须符合 x.y.z 格式", version=self.version)
        for field_name in ("dependencies", "skill_dependencies", "conditional_skill_dependencies"):
            deps = getattr(self, field_name)
            if not isinstance(deps, (tuple, list)):
                raise ValidationError(f"{field_name} 必须为技能 ID 列表")
            for dep in deps:
                if not isinstance(dep, str) or not re.fullmatch(r"[^.\s]+(?:\.[^.\s]+)+", dep):
                    raise ValidationError("依赖 skill_id 格式非法", field=field_name, dependency=dep)
            setattr(self, field_name, tuple(deps))
        if not set(self.conditional_skill_dependencies).issubset(self.skill_dependencies):
            raise ValidationError("条件依赖必须包含在 skill_dependencies 中")
        def capability_names(values):
            if not isinstance(values, (list, tuple)) or any(
                not isinstance(name, str) or not name.strip() for name in values
            ):
                raise ValidationError("能力要求必须是非空能力名称的列表")
            return tuple(values)

        self.required_capabilities = capability_names(self.required_capabilities)
        branches = self.conditional_required_capabilities
        if not isinstance(branches, dict) or any(not isinstance(k, str) or not k.strip() for k in branches):
            raise ValidationError("条件能力要求必须以分支名为键")
        self.conditional_required_capabilities = {k: capability_names(v) for k, v in branches.items()}

        # 说明类字段：结构化且可追溯，避免 Agent 从 skill_id 猜测
        for field_name in ("output_semantics", "units"):
            value = getattr(self, field_name)
            if not isinstance(value, dict) or any(
                not isinstance(k, str) or not k or not isinstance(v, str) or not v
                for k, v in value.items()
            ):
                raise ValidationError(f"{field_name} 必须为非空字符串键值对")
        for field_name in ("unsupported_conditions", "success_criteria"):
            value = getattr(self, field_name)
            if not isinstance(value, (tuple, list)) or any(
                not isinstance(item, str) or not item.strip() for item in value
            ):
                raise ValidationError(f"{field_name} 必须为非空字符串列表")
            setattr(self, field_name, tuple(value))
        if not isinstance(self.frame_requirement, str):
            raise ValidationError("frame_requirement 必须为字符串")
        for field_name in ("math_formula", "algorithm"):
            if not isinstance(getattr(self, field_name), str):
                raise ValidationError(f"{field_name} 必须为字符串")
        for field in ("exceptions",):
            value = getattr(self, field)
            if not isinstance(value, (tuple, list)) or any(
                not isinstance(item, str) or not item.strip() for item in value
            ):
                raise ValidationError(f"{field} 必须为非空字符串列表")
            setattr(self, field, tuple(value))
        examples = self.examples
        if not isinstance(examples, (tuple, list)) or any(
            not isinstance(item, dict) or not item for item in examples
        ):
            raise ValidationError("examples 必须为非空字典列表")
        self.examples = tuple(examples)

        names = set()
        for spec in self.parameter_specs:
            if not isinstance(spec, SkillParameter) or not isinstance(spec.name, str) or not spec.name:
                raise ValidationError("参数契约字段非法")
            if not isinstance(spec.type_name, str) or not spec.type_name.strip():
                raise ValidationError("参数类型名必须为非空字符串", name=spec.name)
            if spec.name in names:
                raise ValidationError("参数契约重复", name=spec.name)
            names.add(spec.name)
            if spec.unit is not None and (not isinstance(spec.unit, str) or not spec.unit.strip()):
                raise ValidationError("参数单位必须为非空字符串", name=spec.name)
            if spec.value_range is not None:
                bounds = np.asarray(spec.value_range)
                if (bounds.shape != (2,) or bounds.dtype.kind not in "iuf"
                        or np.any(np.isnan(bounds)) or bounds[0] > bounds[1]):
                    raise ValidationError("参数范围必须是有序的数值上下界", name=spec.name)

    def to_dict(self) -> dict[str, Any]:
        return {
            "skill_id": self.skill_id, "name": self.name, "description": self.description,
            "category": self.category.value, "level": self.level.value,
            "inputs": dict(self.inputs), "outputs": dict(self.outputs),
            "dependencies": list(self.dependencies),
            "preconditions": list(self.preconditions), "postconditions": list(self.postconditions),
            "implementation_type": self.implementation_type.value,
            "status": self.status.value, "version": self.version, "tags": list(self.tags),
            "parameter_specs": [sp.to_dict() for sp in self.parameter_specs],
            "skill_dependencies": list(self.skill_dependencies),
            "conditional_skill_dependencies": list(self.conditional_skill_dependencies),
            "required_state": list(self.required_state), "scope": self.scope,
            "required_capabilities": list(self.required_capabilities),
            "conditional_required_capabilities": {k: list(v) for k, v in self.conditional_required_capabilities.items()},
            "output_semantics": dict(self.output_semantics),
            "units": dict(self.units),
            "frame_requirement": self.frame_requirement,
            "unsupported_conditions": list(self.unsupported_conditions),
            "success_criteria": list(self.success_criteria),
            "math_formula": self.math_formula,
            "algorithm": self.algorithm,
            "exceptions": list(self.exceptions),
            "examples": [dict(item) for item in self.examples],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SkillMetadata":
        try:
            fields = dict(data)
            fields["parameter_specs"] = tuple(
                SkillParameter(**spec) if isinstance(spec, dict) else spec
                for spec in fields.get("parameter_specs", ())
            )
            for key in ("required_state", "preconditions", "postconditions", "tags",
                        "exceptions"):
                if key in fields:
                    fields[key] = tuple(fields[key])
            if "examples" in fields:
                fields["examples"] = tuple(dict(item) for item in fields["examples"])
            meta = cls(**fields)
        except TypeError as exc:
            raise ValidationError("技能元数据字段不合法", detail=str(exc)) from exc
        meta.validate()
        return meta

    def to_yaml(self) -> str:
        return yaml.safe_dump(self.to_dict(), allow_unicode=True, sort_keys=False)

    @classmethod
    def from_yaml(cls, text: str) -> "SkillMetadata":
        data = yaml.safe_load(text)
        if not isinstance(data, dict):
            raise ValidationError("技能元数据 YAML 必须为映射")
        return cls.from_dict(data)

    @classmethod
    def from_json(cls, text: str) -> "SkillMetadata":
        data = json.loads(text)
        if not isinstance(data, dict):
            raise ValidationError("技能元数据 JSON 必须为对象")
        return cls.from_dict(data)


class BaseSkill(ABC):
    """所有技能的统一接口：metadata / validate / execute / verify / run。

    run 负责编排 validate → execute → verify 并返回标准 SkillResult；
    SkillExecutor 在其外层承担依赖检查、上下文管理与统一异常兜底。
    """

    def __init__(self, metadata: Optional[SkillMetadata] = None) -> None:
        self._metadata = metadata or self.build_metadata()
        self._metadata.validate()

    @property
    def metadata(self) -> SkillMetadata:
        return self._metadata

    @classmethod
    @abstractmethod
    def build_metadata(cls) -> SkillMetadata:
        """子类提供技能元数据。"""

    _parameter_types = {
        "object": object, "Any": object, "int": (int, np.integer),
        "float": (int, float, np.integer, np.floating), "bool": (bool, np.bool_),
        "str": str, "dict": dict, "list": list, "tuple": tuple,
        "Pose": Pose, "JointVector": JointVector, "Trajectory": Trajectory,
        "PlanningConstraints": PlanningConstraints, "RobotModel": RobotModel,
        "GripperState": GripperState, "ObjectState": ObjectState,
        "RobotState": RobotState, "WorldState": WorldState,
        "np.ndarray": np.ndarray,
        "numpy.ndarray": np.ndarray, "ndarray": np.ndarray,
    }

    def _prepare_inputs(self, inputs: dict[str, Any], *, copy_defaults: bool = False) -> dict[str, Any]:
        """裸值采用声明单位；带单位的数值可用 {value, unit} 显式传入。"""
        if not self.metadata.parameter_specs:
            return inputs
        prepared = inputs.copy()
        for spec in self.metadata.parameter_specs:
            if spec.name not in prepared:
                if spec.required:
                    raise ValidationError("缺少必填输入", name=spec.name)
                if spec.default is None and not spec.allows_none:
                    continue
                prepared[spec.name] = deepcopy(spec.default) if copy_defaults else spec.default
            value = prepared[spec.name]
            if (spec.unit and spec.type_name not in ("dict", "object", "Any")
                    and isinstance(value, dict) and value.keys() == {"value", "unit"}):
                if value["unit"] != spec.unit:
                    raise ValidationError("输入单位不匹配", name=spec.name, expected=spec.unit,
                                          actual=value["unit"])
                prepared[spec.name] = value["value"]
        return prepared

    def validate(self, inputs: dict[str, Any], context: Any = None) -> None:
        """默认校验：必填输入存在且类型匹配。子类可扩展。"""
        inputs = self._prepare_inputs(inputs)
        declared = set()
        for spec in self.metadata.parameter_specs:
            name = spec.name
            declared.add(name)
            if name not in inputs:
                continue
            value = inputs[name]
            if value is None:
                if not spec.allows_none:
                    raise ValidationError("参数不允许 None", name=name)
                continue
            expected = self._parameter_types.get(spec.type_name)
            if expected is None:
                raise ValidationError("无法校验未声明的参数类型", name=name, type_name=spec.type_name)
            if not isinstance(value, expected) or (
                spec.type_name in ("int", "float") and isinstance(value, (bool, np.bool_))
            ):
                raise ValidationError("输入参数类型错误", name=name, expected=spec.type_name,
                                      actual=type(value).__name__)
            if spec.value_range is not None:
                arr = np.asarray(value.values if isinstance(value, JointVector) else value)
                lo, hi = spec.value_range
                if arr.dtype.kind not in "iuf" or not np.all(np.isfinite(arr) & (arr >= lo) & (arr <= hi)):
                    raise ValidationError("输入数值超出范围", name=name, value_range=spec.value_range,
                                          unit=spec.unit, error_code="OUT_OF_RANGE")
        for name, type_name in self.metadata.inputs.items():
            if name in declared:
                continue
            if name not in inputs or inputs[name] is None:
                raise ValidationError(f"缺少必填输入: {name}", skill_id=self.metadata.skill_id)
            value = inputs[name]
            if type_name == "np.ndarray" and not hasattr(value, "shape"):
                raise ValidationError(f"输入 {name} 应为 numpy 数组", actual=type(value).__name__)
            elif type_name in ("int", "float", "str", "bool", "dict", "list"):
                expected = {"int": int, "float": (int, float), "str": str,
                            "bool": bool, "dict": dict, "list": list}[type_name]
                if not isinstance(value, expected):
                    raise ValidationError(f"输入 {name} 类型错误，期望 {type_name}", actual=type(value).__name__)

    @abstractmethod
    def execute(self, inputs: dict[str, Any], context: Any) -> dict[str, Any]:
        """执行技能业务逻辑，返回输出字典。"""

    def verify(self, result: dict[str, Any], context: Any = None) -> VerificationInfo:
        """默认验证：输出非空。子类可覆盖为具体后置条件检查。"""
        return VerificationInfo(passed=bool(result), checks={"non_empty_output": bool(result)})

    def run(self, inputs: dict[str, Any], context: Any = None) -> SkillResult:
        """统一执行入口，返回标准 SkillResult。

        状态语义：SUCCESS 表示技能执行及其定义的验证全部通过；
        使用 all_checks_passed() 而非仅 passed，避免检查项失败仍标记成功。
        """
        start = time.perf_counter()
        logs: list[str] = []
        provenance = context.provenance() if context is not None else Provenance.computation()
        try:
            self.validate(inputs, context)
            inputs = self._prepare_inputs(inputs, copy_defaults=True)
            logs.append("validate: passed")
            if context is not None:
                provenance = context.provenance(self.metadata)
            outputs = self.execute(inputs, context)
            if context is not None:
                provenance = context.provenance(self.metadata, outputs)
            logs.append("execute: done")
            verification = self.verify(outputs, context)
            checks_ok = verification.all_checks_passed()
            logs.append(f"verify: {'passed' if checks_ok else 'failed'}")
            status = ExecutionStatus.SUCCESS if checks_ok else ExecutionStatus.VERIFICATION_FAILED
            return SkillResult(
                skill_id=self.metadata.skill_id, status=status,
                outputs=outputs, verification=verification,
                execution_time_ms=(time.perf_counter() - start) * 1000,
                source=provenance.result_source, provenance=provenance, logs=logs,
            )
        except Exception as exc:  # 统一转换为标准结果，由 Executor 记录
            logs.append(f"error: {type(exc).__name__}: {exc}")
            result = SkillResult.failure(self.metadata.skill_id, exc, source=provenance.result_source)
            result.provenance = provenance
            result.execution_time_ms = (time.perf_counter() - start) * 1000
            result.logs = logs
            return result
