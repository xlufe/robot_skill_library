"""workflows — L3 复合任务技能。"""
from ._common import WorkflowError, call_skill, retry_skill, make_result
from .cube_lift.skill import CubeLiftSkill
from .pick_and_place.skill import PickAndPlaceSkill
from .cube_stack.skill import CubeStackSkill

ALL_WORKFLOW_CLASSES = [CubeLiftSkill, PickAndPlaceSkill, CubeStackSkill]

__all__ = [
    "WorkflowError", "call_skill", "retry_skill", "make_result",
    "CubeLiftSkill", "PickAndPlaceSkill", "CubeStackSkill", "ALL_WORKFLOW_CLASSES",
]
