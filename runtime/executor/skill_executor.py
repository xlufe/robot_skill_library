"""runtime.executor.skill_executor — 统一技能执行器。

职责：按 skill_id 调度、自动输入校验、依赖检查、上下文管理、异常归一、
计时、执行日志、结果验证。不承担具体机器人算法实现。

每次执行都会把当前 Executor 注入 Context（P1-A），保证自定义 Context
下复合技能同样可调用底层技能，且不同 Context 状态隔离。
"""
from __future__ import annotations

import time
from typing import Any

from core.exceptions import DependencyError, SkillLibraryError, ConfigurationError
from core.skill_result import SkillResult
from runtime.registry import SkillRegistry

from .context import SkillContext


class SkillExecutor:
    """统一技能执行器。"""

    def __init__(self, registry: SkillRegistry, context: SkillContext | None = None) -> None:
        self.registry = registry
        self.context = context or SkillContext()
        self.context.bind_executor(self)

    def execute(
        self,
        skill_id: str,
        inputs: dict[str, Any] | None = None,
        context: SkillContext | None = None,
        skip_dependency_check: bool = False,
    ) -> SkillResult:
        """执行指定技能并返回标准 SkillResult。"""
        ctx = context or self.context

        # P1-A：每次执行注入当前 Executor，防止使用其他 Executor 或空引用
        if ctx.executor is not None and ctx.executor is not self:
            raise ConfigurationError(
                "Context 已绑定其他 SkillExecutor，拒绝执行",
                skill_id=skill_id,
            )
        ctx.bind_executor(self)

        inputs = inputs or {}
        start = time.perf_counter()
        exec_logs: list[str] = [f"execute: {skill_id}"]

        try:
            skill = self.registry.get(skill_id)
            if not skip_dependency_check:
                missing = self.registry.check_dependencies(skill_id)
                if missing:
                    raise DependencyError("技能依赖缺失", skill_id=skill_id, missing=missing)
            exec_logs.append("dependencies: ok")

            result = skill.run(inputs, ctx)

            result.execution_time_ms = (time.perf_counter() - start) * 1000
            result.logs = exec_logs + result.logs
            ctx.log(f"{skill_id} -> {result.status.value}")
            return result
        except Exception as exc:
            provenance = ctx.provenance()
            result = SkillResult.failure(skill_id, exc, source=provenance.result_source)
            result.provenance = provenance
            result.execution_time_ms = (time.perf_counter() - start) * 1000
            result.logs = exec_logs + [f"error: {type(exc).__name__}: {exc}"]
            ctx.log(f"{skill_id} -> failed: {type(exc).__name__}")
            return result

    def execute_validated(self, skill_id: str, inputs: dict[str, Any], context: SkillContext | None = None) -> SkillResult:
        """显式先校验输入再执行（skill.run 内部也会校验，此处提供独立入口）。"""
        ctx = context or self.context
        if ctx.executor is not None and ctx.executor is not self:
            raise ConfigurationError("Context 已绑定其他 SkillExecutor", skill_id=skill_id)
        ctx.bind_executor(self)
        skill = self.registry.get(skill_id)
        try:
            skill.validate(inputs, ctx)
        except Exception as exc:
            provenance = ctx.provenance()
            result = SkillResult.failure(skill_id, exc, source=provenance.result_source)
            result.provenance = provenance
            result.logs = ["validation: failed"]
            return result
        return self.execute(skill_id, inputs, ctx)
