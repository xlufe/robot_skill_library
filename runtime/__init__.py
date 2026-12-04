"""runtime — 机器人运行基础设施。"""
from .interfaces import RobotAdapter
from .registry import SkillRegistry
from .executor import SkillContext, SkillExecutor
from .adapters.mock import MockRobotAdapter

__all__ = ["RobotAdapter", "SkillRegistry", "SkillContext", "SkillExecutor", "MockRobotAdapter"]
