"""skills — 五大能力域技能。"""
from .perception import DetectObjectSkill, EstimateObjectPoseSkill, GetSceneStateSkill
from .decision import SelectTargetObjectSkill, SelectGraspStrategySkill, GenerateTaskSequenceSkill
from .planning import (
    ComputeGraspPoseSkill, SolveConstrainedIKSkill, PlanTrajectorySkill, ComputeLiftPoseSkill,
)
from .execution import MoveToPoseSkill, ExecuteTrajectorySkill, GraspSkill, PlaceSkill
from .feedback import (
    VerifyGraspSkill, VerifyPlacementSkill, VerifyStackSkill, VerifyLiftSkill, DiagnoseFailureSkill,
)

ALL_SKILL_CLASSES = [
    DetectObjectSkill, EstimateObjectPoseSkill, GetSceneStateSkill,
    SelectTargetObjectSkill, SelectGraspStrategySkill, GenerateTaskSequenceSkill,
    ComputeGraspPoseSkill, SolveConstrainedIKSkill, PlanTrajectorySkill, ComputeLiftPoseSkill,
    MoveToPoseSkill, ExecuteTrajectorySkill, GraspSkill, PlaceSkill,
    VerifyGraspSkill, VerifyPlacementSkill, VerifyStackSkill, VerifyLiftSkill, DiagnoseFailureSkill,
]

__all__ = [cls.__name__ for cls in ALL_SKILL_CLASSES] + ["ALL_SKILL_CLASSES"]
