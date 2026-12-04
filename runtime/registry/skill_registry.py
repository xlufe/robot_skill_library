"""runtime.registry.skill_registry — 技能注册中心。

支持注册/注销、按 id / 名称 / 能力域 / 标签 / 层级检索、依赖检查、
重复注册检查，以及 YAML/JSON 元数据导入。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import yaml

from core.exceptions import (
    DuplicateSkillError, SkillNotFoundError, MissingSkillDependency, ValidationError,
)
from core.skill import BaseSkill, SkillCategory, SkillLevel, SkillMetadata


class SkillRegistry:
    """技能注册与检索。"""

    def __init__(self) -> None:
        self._skills: dict[str, BaseSkill] = {}

    def register(self, skill: BaseSkill) -> None:
        """注册技能，执行元数据与接口完整性检查。"""
        if not isinstance(skill, BaseSkill):
            raise ValidationError("注册对象必须是 BaseSkill 实例")
        meta = skill.metadata
        meta.validate()
        for method in ("validate", "execute", "verify"):
            if not callable(getattr(skill, method, None)):
                raise ValidationError("技能缺少必需接口方法", skill_id=meta.skill_id, method=method)
        if meta.skill_id in self._skills:
            raise DuplicateSkillError("技能重复注册", skill_id=meta.skill_id)
        self._skills[meta.skill_id] = skill

    def unregister(self, skill_id: str) -> None:
        if skill_id not in self._skills:
            raise SkillNotFoundError("技能未注册", skill_id=skill_id)
        del self._skills[skill_id]

    def get(self, skill_id: str) -> BaseSkill:
        if skill_id not in self._skills:
            raise SkillNotFoundError("技能未注册", skill_id=skill_id)
        return self._skills[skill_id]

    def contains(self, skill_id: str) -> bool:
        return skill_id in self._skills

    def describe(self, skill_id: str) -> dict:
        """返回可序列化的技能契约和调用模板。inputs 列出必填项。"""
        meta = self.get(skill_id).metadata
        required = dict.fromkeys(meta.inputs, True)
        required.update((spec.name, spec.required) for spec in meta.parameter_specs)
        arguments = ", ".join(f"{name!r}: {name}" for name, needed in required.items() if needed)
        return {
            **meta.to_dict(),
            "usage": f"executor.execute({skill_id!r}, {{{arguments}}})",
            "runtime_dependencies": list(self.get_dependencies(skill_id)),
        }

    def list_all(self) -> list[BaseSkill]:
        return [self._skills[k] for k in sorted(self._skills)]

    def query_by_category(self, category: SkillCategory | str) -> list[BaseSkill]:
        if isinstance(category, str):
            category = SkillCategory(category)
        return [s for s in self.list_all() if s.metadata.category == category]

    def query_by_name(self, name: str) -> list[BaseSkill]:
        return [s for s in self.list_all() if s.metadata.name == name]

    def query_by_tag(self, tag: str) -> list[BaseSkill]:
        return [s for s in self.list_all() if tag in s.metadata.tags]

    def query_by_level(self, level: SkillLevel | str) -> list[BaseSkill]:
        if isinstance(level, str):
            level = SkillLevel(level)
        return [s for s in self.list_all() if s.metadata.level == level]

    def get_dependencies(self, skill_id: str) -> tuple[str, ...]:
        """返回运行时依赖（含技能运行依赖声明）。"""
        meta = self.get(skill_id).metadata
        return tuple(dict.fromkeys(meta.dependencies + meta.skill_dependencies))

    def check_dependencies(self, skill_id: str, *, include_conditional: bool = False) -> list[str]:
        """执行前检查必需依赖；完整审计还包含只在特定分支调用的依赖。"""
        meta = self.get(skill_id).metadata
        deferred = set() if include_conditional else set(meta.conditional_skill_dependencies).difference(meta.dependencies)
        return [dep for dep in self.get_dependencies(skill_id) if dep not in deferred and dep not in self._skills]

    def check_all_dependencies(self) -> dict[str, list[str]]:
        """返回所有技能的缺失依赖映射。"""
        return {sid: missing for sid in sorted(self._skills)
                if (missing := self.check_dependencies(sid, include_conditional=True))}

    def require_branch_dependencies(self, skill_id: str, branch: str, dependencies: Iterable[str]) -> None:
        """先核对工作流的条件依赖声明，再检查所选分支的技能是否已注册。"""
        meta = self.get(skill_id).metadata
        missing = []
        for dep in dependencies:
            if dep not in meta.skill_dependencies:
                raise ValidationError("分支依赖未在 skill_dependencies 中声明",
                                      skill_id=skill_id, branch=branch, dependency=dep)
            if dep not in meta.conditional_skill_dependencies:
                raise ValidationError("分支依赖未在 conditional_skill_dependencies 中声明",
                                      skill_id=skill_id, branch=branch, dependency=dep)
            if dep not in self._skills:
                missing.append(dep)
        if missing:
            raise MissingSkillDependency("工作流分支缺少技能依赖", skill_id=skill_id,
                                         branch=branch, missing=missing)

    def detect_cycles(self) -> list[list[str]]:
        """检测依赖环，返回环列表。"""
        cycles: list[list[str]] = []
        visiting: set[str] = set()
        visited: set[str] = set()
        stack: list[str] = []

        def visit(sid: str) -> None:
            if sid in visiting:
                idx = stack.index(sid)
                cycles.append(stack[idx:] + [sid])
                return
            if sid in visited:
                return
            visiting.add(sid)
            stack.append(sid)
            for dep in self.get_dependencies(sid):
                if dep in self._skills:
                    visit(dep)
            stack.pop()
            visiting.discard(sid)
            visited.add(sid)

        for sid in sorted(self._skills):
            visit(sid)
        return cycles

    def load_metadata_file(self, path: str | Path) -> list[SkillMetadata]:
        """从 YAML/JSON 文件加载技能元数据（仅校验，不注册实现）。"""
        path = Path(path)
        text = path.read_text(encoding="utf-8")
        data = yaml.safe_load(text) if path.suffix in (".yaml", ".yml") else json.loads(text)
        items = data if isinstance(data, list) else [data]
        return [SkillMetadata.from_dict(item) for item in items]

    def __len__(self) -> int:
        return len(self._skills)

    def __contains__(self, skill_id: str) -> bool:
        return skill_id in self._skills
