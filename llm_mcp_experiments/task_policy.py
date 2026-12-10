"""任务级技能的授权策略与 MCP 调用守卫。

设计目标：
- 默认只开放经过审查的纯计算技能（Common L1 + 无状态 L2）。
- 状态读取、执行器动作、工作流分别需要显式开关，且只允许白名单内的技能。
- 在 MCP 调用层强制“先检索、再读 Metadata、后执行”的顺序，LLM 无法绕过。
- 所有拒绝都返回结构化错误，并记录在 TaskRecord 中，便于审计。

本模块不修改 MCP 工具签名、SkillRegistry、SkillExecutor 或 RobotAdapter。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .v13.recovery import RecoveryStateMachine

# ---------------------------------------------------------------- 白名单

COMPUTE_SKILLS: frozenset[str] = frozenset({
    # Common L1（28）
    "common.math.normalize_vector", "common.math.transform_points",
    "common.math.interpolate_segment",
    "common.geometry.rotmat_to_quat", "common.geometry.quat_to_rotmat",
    "common.geometry.decompose_transform", "common.geometry.coordinate_transform",
    "common.geometry.pose_compose", "common.geometry.pose_inverse",
    "common.geometry.transform_compose", "common.geometry.transform_inverse",
    "common.geometry.pose_to_transform", "common.geometry.transform_to_pose",
    "common.kinematics.forward_kinematics", "common.kinematics.inverse_kinematics",
    "common.kinematics.compute_jacobian", "common.kinematics.check_joint_limits",
    "common.kinematics.check_reachability",
    "common.kinematics.forward_kinematics_3d", "common.kinematics.inverse_kinematics_3d",
    "common.kinematics.compute_jacobian_6d", "common.kinematics.check_reachability_3d",
    "common.verification.rotation_matrix_validity",
    "common.verification.quaternion_validity",
    "common.verification.transform_inverse_consistency",
    "common.verification.pose_error", "common.verification.fk_ik_residual",
    "common.verification.jacobian_numerical_verification",
    # 无状态感知（调用方提供数据）
    "perception.pixel_to_world_point", "perception.depth_to_point_cloud",
    "perception.segment_object", "perception.detect_contact",
    # 决策（规则/检索）
    "decision.select_target_object", "decision.select_grasp_strategy",
    "decision.generate_task_sequence", "decision.select_skill",
    "decision.decide_recovery_action",
    # 规划（纯几何/数值，不接触机器人）
    "planning.compute_grasp_pose", "planning.solve_constrained_ik",
    "planning.plan_trajectory", "planning.compute_lift_pose",
    "planning.compute_target_pose", "planning.compute_placement_pose",
    "planning.plan_cartesian_trajectory", "planning.check_collision",
    # 无状态反馈（显式输入，不读机器人）
    "feedback.diagnose_failure", "feedback.compare_scene_changes",
    "feedback.verify_target_pose", "feedback.evaluate_task_success",
    "feedback.detect_collision_event", "feedback.verify_insertion",
})

# 需要有效 WorldState / RobotAdapter 的状态读取技能。
MOCK_STATE_SKILLS: frozenset[str] = frozenset({
    "perception.detect_object", "perception.estimate_object_pose",
    "perception.get_scene_state", "perception.estimate_object_dimensions",
    "perception.estimate_robot_state",
    "feedback.verify_grasp", "feedback.verify_placement",
    "feedback.verify_stack", "feedback.verify_lift",
    "feedback.detect_object_slippage",
})

# 机器人动作：只在显式 mock 模式下开放，且默认只开放任务编排必需的 5 个。
MOCK_EXECUTION_SKILLS: frozenset[str] = frozenset({
    "execution.move_to_pose", "execution.move_to_joints",
    "execution.execute_trajectory", "execution.grasp", "execution.place",
})
# 夹爪原语是更底层的动作，需要额外开关。
MOCK_GRIPPER_SKILLS: frozenset[str] = frozenset({
    "execution.open_gripper", "execution.close_gripper",
})

WORKFLOW_SKILLS: frozenset[str] = frozenset({
    "workflow.cube_lift", "workflow.pick_and_place", "workflow.cube_stack",
})

ALL_SKILL_IDS: frozenset[str] = (
    COMPUTE_SKILLS | MOCK_STATE_SKILLS | MOCK_EXECUTION_SKILLS
    | MOCK_GRIPPER_SKILLS | WORKFLOW_SKILLS
)


def skill_tier(skill_id: str) -> str | None:
    if skill_id in COMPUTE_SKILLS:
        return "compute"
    if skill_id in MOCK_STATE_SKILLS:
        return "mock_state"
    if skill_id in MOCK_EXECUTION_SKILLS:
        return "mock_execution"
    if skill_id in MOCK_GRIPPER_SKILLS:
        return "mock_gripper"
    if skill_id in WORKFLOW_SKILLS:
        return "workflow"
    return None


@dataclass
class SkillPolicy:
    """一次任务运行的技能授权策略。

    ``mode`` 必须与 MCP Context 的 execution_mode 一致（offline / mock）。
    Mock 动作与工作流都需要调用方显式打开，绝不由 offline 自动回退。
    """

    mode: str = "offline"
    allow_mock_actions: bool = False
    allow_gripper_primitives: bool = False
    allow_workflows: bool = False
    max_recovery_attempts: int = 2

    def __post_init__(self) -> None:
        if self.mode not in ("offline", "mock"):
            raise ValueError("mode 必须为 offline 或 mock")
        if self.max_recovery_attempts < 0:
            raise ValueError("max_recovery_attempts 不能为负")

    @property
    def allowed_skill_ids(self) -> frozenset[str]:
        allowed = set(COMPUTE_SKILLS)
        if self.mode == "mock" and self.allow_mock_actions:
            allowed |= MOCK_STATE_SKILLS | MOCK_EXECUTION_SKILLS
            if self.allow_gripper_primitives:
                allowed |= MOCK_GRIPPER_SKILLS
        if self.mode == "mock" and self.allow_workflows:
            allowed |= WORKFLOW_SKILLS
        return frozenset(allowed)

    def allows(self, skill_id: str) -> bool:
        return skill_id in self.allowed_skill_ids

    def requires_mock(self, skill_id: str) -> bool:
        return skill_tier(skill_id) in {
            "mock_state", "mock_execution", "mock_gripper", "workflow"}


def _policy_error(code: str, message: str, skill_id: str = "", **details: Any) -> dict:
    return {
        "status": "error",
        "error": {
            "error_code": code,
            "message": message,
            "details": {"policy": True, "skill_id": skill_id, **details},
            "skill_id": skill_id,
            "recoverable": False,
            "code": "policy_denied",
        },
    }


@dataclass
class PolicyBridge:
    """包在真实 McpBridge 外层的授权守卫。

    只拦截 ``call``；``tools`` 等属性透传，因此 LlmAgent 无需感知策略层。
    """

    bridge: Any
    policy: SkillPolicy
    discovered: set[str] = field(default_factory=set)
    metadata_read: set[str] = field(default_factory=set)
    denials: list[dict] = field(default_factory=list)
    executions: list[dict] = field(default_factory=list)
    failed_executions: int = 0
    retry_attempts: int = 0
    failure_streak: int = 0
    retry_since_failure: int = 0
    recovery_limit_hit: bool = False
    recovery: RecoveryStateMachine | None = None
    auditor: Any = None

    def __post_init__(self) -> None:
        if self.recovery is None:
            self.recovery = RecoveryStateMachine(
                max_recovery_attempts=self.policy.max_recovery_attempts)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.bridge, name)

    async def _call_bridge(self, name: str, arguments: dict) -> Any:
        """调用底层 MCP；确定性实验可注入 auditor 记录完整工具轨迹。"""
        import time
        started = time.perf_counter()
        payload = await self.bridge.call(name, arguments)
        if self.auditor is not None and hasattr(self.auditor, "record_from_result"):
            self.auditor.record_from_result(
                tool_call_id=f"deterministic-{len(getattr(self.auditor, 'calls', [])) + 1}",
                turn=0, tool_name=name, arguments=arguments, result=payload,
                is_error=(not isinstance(payload, dict)
                          or payload.get("status") == "error"
                          or bool(payload.get("error"))),
                duration_s=time.perf_counter() - started,
                origin="deterministic_harness")
        return payload

    @property
    def recovery_attempts(self) -> int:
        return self.recovery.recovery_attempts if self.recovery is not None else self.retry_attempts

    def recovery_snapshot(self) -> dict:
        return self.recovery.snapshot() if self.recovery is not None else {}

    async def call(self, name: str, arguments: dict) -> dict:
        if name in ("search_skills", "list_skills"):
            return await self._call_discovery(name, arguments)
        if name == "get_skill_metadata":
            return await self._call_metadata(arguments)
        if name == "execute_skill":
            return await self._call_execute(arguments)
        if name == "get_execution_trace":
            # Trace 查询不计入恢复次数。
            payload = await self._call_bridge(name, arguments)
            if self.recovery is not None:
                self.recovery.on_trace_query(arguments.get("run_id"))
            return payload
        return await self._call_bridge(name, arguments)

    async def _call_discovery(self, name: str, arguments: dict) -> dict:
        payload = await self._call_bridge(name, arguments)
        if not isinstance(payload, dict) or "skills" not in payload:
            return payload
        allowed = self.policy.allowed_skill_ids
        visible = [item for item in payload.get("skills", [])
                   if item.get("skill_id") in allowed]
        hidden = len(payload.get("skills", [])) - len(visible)
        for item in visible:
            self.discovered.add(item["skill_id"])
        result = dict(payload)
        result["skills"] = visible
        result["total"] = len(visible)
        result["policy"] = {
            "allowed_skill_count": len(allowed),
            "hidden_skill_count": hidden,
            "note": "Only reviewed skills are visible in this task.",
        }
        return result

    async def _call_metadata(self, arguments: dict) -> dict:
        skill_id = str(arguments.get("skill_id", ""))
        if not self.policy.allows(skill_id):
            return self._deny(
                "SKILL_NOT_ALLOWED",
                "该技能不在本次任务的安全白名单内", skill_id)
        if skill_id not in self.discovered:
            return self._deny(
                "SEARCH_REQUIRED",
                "执行前必须先通过 search_skills 或 list_skills 检索到该技能", skill_id)
        payload = await self._call_bridge("get_skill_metadata", arguments)
        if isinstance(payload, dict) and payload.get("status") != "error":
            self.metadata_read.add(skill_id)
        return payload

    async def _call_execute(self, arguments: dict) -> dict:
        skill_id = str(arguments.get("skill_id", ""))
        if not self.policy.allows(skill_id):
            return self._deny(
                "SKILL_NOT_ALLOWED",
                "该技能不在本次任务的安全白名单内", skill_id)
        if skill_id not in self.metadata_read:
            return self._deny(
                "METADATA_REQUIRED",
                "执行前必须先用 get_skill_metadata 读取该技能契约", skill_id)
        if self.policy.requires_mock(skill_id) and self.policy.mode != "mock":
            return self._deny(
                "MODE_NOT_ALLOWED",
                "offline 模式不允许执行需要机器人状态或动作的技能", skill_id)
        # v1.3：恢复预算在调用前强制检查；诊断/查询/决策不经过这里计数。
        denial = self.recovery.before_execute(skill_id) if self.recovery is not None else None
        if denial is not None:
            self.recovery_limit_hit = True
            return self._deny(
                "RECOVERY_LIMIT_REACHED",
                denial["message"], skill_id,
                max_recovery_attempts=denial.get("max_recovery_attempts"))
        payload = await self._call_bridge("execute_skill", arguments)
        classification = "normal"
        attempt_index = None
        if self.recovery is not None:
            classification = self.recovery.on_execution_result(
                skill_id, dict(arguments.get("inputs") or {}), payload,
                execution_index=len(self.executions))
            if classification == "recovery":
                attempt_index = self.recovery.recovery_attempts
        self.executions.append({
            "skill_id": skill_id,
            "arguments": arguments,
            "result": payload,
            "is_retry": classification == "recovery",
            "recovery_class": classification,
            "recovery_attempt": attempt_index,
        })
        if _execution_failed(payload):
            self.failed_executions += 1
        self.retry_attempts = self.recovery_attempts
        self.recovery_limit_hit = bool(
            self.recovery.recovery_limit_hit if self.recovery is not None
            else self.recovery_limit_hit)
        # 旧字段保留，仅用于兼容既有记录；新逻辑以 RecoveryStateMachine 为准。
        self.failure_streak = 1 if (self.recovery is not None
                                    and self.recovery.pending_failure is not None) else 0
        self.retry_since_failure = self.recovery_attempts
        return payload

    def _deny(self, code: str, message: str, skill_id: str, **details: Any) -> dict:
        error = _policy_error(code, message, skill_id, **details)
        self.denials.append({"code": code, "message": message, "skill_id": skill_id})
        return error


def _execution_failed(payload: Any) -> bool:
    if not isinstance(payload, dict):
        return True
    if payload.get("status") == "error" or payload.get("error"):
        return True
    result = payload.get("result")
    if isinstance(result, dict):
        return result.get("status") != "success"
    return True
