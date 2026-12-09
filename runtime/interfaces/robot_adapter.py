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
        """读取当前关节位置。

        ``JointVector.timestamp`` 必须是该关节样本的采集/更新时刻，而不是读取
        请求时刻；无法提供可信样本时间戳时不得用当前时间伪造，上层会据此拒绝
        执行后新鲜度验证。

        关节顺序契约：若提供 ``JointVector.names``，名称集合必须与
        ``RobotModel.joint_names`` 完全一致（允许顺序不同，上层会重排）；
        重复、未知、缺失或数量不一致的名称会被拒绝。若 names 为空，则 values
        必须严格按 ``RobotModel.joint_names`` 的顺序排列。
        """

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
        """读取完整机器人状态。

        ``RobotState.timestamp`` 是完整状态容器的时间戳，不能单独证明其内部
        ``joint_positions`` 是新样本；关节新鲜度以 ``JointVector.timestamp`` 为准。
        内部 ``joint_positions`` 同样必须满足 ``get_joint_positions`` 的关节名称
        与顺序契约，否则上层会回退到独立关节读取或拒绝该数据源。
        """

    @abstractmethod
    def emergency_stop(self) -> SkillResult:
        """急停。"""
