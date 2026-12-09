"""skills — 五大能力域技能。"""
from .perception import (
    DetectObjectSkill, EstimateObjectPoseSkill, GetSceneStateSkill,
    EstimateObjectDimensionsSkill, EstimateRobotStateSkill,
    PixelToWorldPointSkill, DepthToPointCloudSkill,
)
from .decision import (
    SelectTargetObjectSkill, SelectGraspStrategySkill, GenerateTaskSequenceSkill,
    SelectSkillSkill, DecideRecoveryActionSkill,
)
from .planning import (
    ComputeGraspPoseSkill, SolveConstrainedIKSkill, PlanTrajectorySkill, ComputeLiftPoseSkill,
    ComputeTargetPoseSkill, ComputePlacementPoseSkill, PlanCartesianTrajectorySkill,
)
from .execution import (
    MoveToPoseSkill, ExecuteTrajectorySkill, GraspSkill, PlaceSkill,
    MoveToJointsSkill, OpenGripperSkill, CloseGripperSkill,
)
from .feedback import (
    VerifyGraspSkill, VerifyPlacementSkill, VerifyStackSkill, VerifyLiftSkill,
    DiagnoseFailureSkill, CompareSceneChangesSkill, VerifyTargetPoseSkill,
    EvaluateTaskSuccessSkill, DetectObjectSlippageSkill,
)

ALL_SKILL_CLASSES = [
    DetectObjectSkill, EstimateObjectPoseSkill, GetSceneStateSkill,
    EstimateObjectDimensionsSkill, EstimateRobotStateSkill,
    PixelToWorldPointSkill, DepthToPointCloudSkill,
    SelectTargetObjectSkill, SelectGraspStrategySkill, GenerateTaskSequenceSkill,
    SelectSkillSkill, DecideRecoveryActionSkill,
    ComputeGraspPoseSkill, SolveConstrainedIKSkill, PlanTrajectorySkill, ComputeLiftPoseSkill,
    ComputeTargetPoseSkill, ComputePlacementPoseSkill, PlanCartesianTrajectorySkill,
    MoveToPoseSkill, ExecuteTrajectorySkill, GraspSkill, PlaceSkill,
    MoveToJointsSkill, OpenGripperSkill, CloseGripperSkill,
    VerifyGraspSkill, VerifyPlacementSkill, VerifyStackSkill, VerifyLiftSkill,
    DiagnoseFailureSkill, CompareSceneChangesSkill, VerifyTargetPoseSkill,
    EvaluateTaskSuccessSkill, DetectObjectSlippageSkill,
]

__all__ = [cls.__name__ for cls in ALL_SKILL_CLASSES] + ["ALL_SKILL_CLASSES"]
