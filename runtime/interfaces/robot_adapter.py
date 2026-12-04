"""runtime.interfaces.robot_adapter — 统一机器人适配器接口。

技能只依赖此接口，不直接绑定任何厂商 SDK。
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from core.types import JointVector, Pose, Trajectory
from core.states import RobotState
from core.skill_result import SkillResult


class RobotAdapter(ABC):
    """统一机器人接口。所有实现（Mock / MuJoCo / 真实机械臂）须遵循此协议。"""

    @property
    @abstractmethod
    def source(self) -> str:
        """结果来源标记：mock / simulation / hardware。"""

    @property
    @abstractmethod
    def robot_model(self) -> Any:
        """机器人模型描述。"""

    @abstractmethod
    def get_joint_positions(self) -> JointVector:
        """读取当前关节位置。"""

    @abstractmethod
    def get_joint_velocities(self) -> JointVector:
        """读取当前关节速度。"""

    @abstractmethod
    def get_end_effector_pose(self) -> Pose:
        """读取当前末端执行器位姿。"""

    @abstractmethod
    def move_to_joints(self, q: Any, timeout_s: float = 5.0) -> SkillResult:
        """关节空间运动。"""

    @abstractmethod
    def move_to_pose(self, target_pose: Pose, timeout_s: float = 5.0) -> SkillResult:
        """笛卡尔空间运动。"""

    @abstractmethod
    def execute_trajectory(self, trajectory: Trajectory) -> SkillResult:
        """执行轨迹。"""

    @abstractmethod
    def open_gripper(self) -> SkillResult:
        """张开夹爪：仅释放物体，物体位姿由运动状态推导，禁止瞬移。"""

    @abstractmethod
    def close_gripper(self, object_id: str | None = None) -> SkillResult:
        """闭合夹爪，可携带物体 ID。"""

    @abstractmethod
    def get_robot_state(self) -> RobotState:
        """读取完整机器人状态。"""

    @abstractmethod
    def emergency_stop(self) -> SkillResult:
        """急停。"""
