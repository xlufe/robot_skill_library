"""v1.3 实验矩阵定义：E01–E09、固定任务、重复次数与预期结果。

本模块只描述实验，不执行实验、不创建结果文件。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

VERSION = "v1.3"

# E02 固定变换（独立 Oracle 用同一常量复算）
E02_TRANSFORM: list[list[float]] = [
    [1.0, 0.0, 0.0, 0.1],
    [0.0, 1.0, 0.0, 0.2],
    [0.0, 0.0, 1.0, 0.3],
    [0.0, 0.0, 0.0, 1.0],
]
E02_POINTS = [[0.6, 0.8, 0.0]]
E02_EXPECTED = [[0.7, 1.0, 0.3]]

# E06 固定任务数据
E06_OBJECT_POSE = {
    "$type": "Pose", "position": [0.35, 0.15, 0.0],
    "orientation": [0.0, 0.0, 0.0, 1.0], "frame_id": "base",
}
E06_OFFSET_M = [0.05, 0.0, 0.02]
E06_EXPECTED_POSITION = [0.4, 0.15, 0.02]


@dataclass(frozen=True)
class ExperimentSpec:
    experiment_id: str
    name: str
    title: str
    purpose: str
    mode: str  # offline / mock
    repetitions: int
    requires_live_llm: bool
    runner_kind: str  # live_task / no_tools / policy_probe / context_isolation / recovery_probe
    description: str
    expected_outcome: str
    expected_results: dict[str, Any] = field(default_factory=dict)
    policy: dict[str, Any] = field(default_factory=dict)
    budget: dict[str, Any] = field(default_factory=dict)
    source_code: tuple[str, ...] = ()
    tags: tuple[str, ...] = ()

    @property
    def task_id(self) -> str:
        return f"{self.experiment_id}_{self.name}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "experiment_id": self.experiment_id,
            "name": self.name,
            "title": self.title,
            "purpose": self.purpose,
            "mode": self.mode,
            "repetitions": self.repetitions,
            "requires_live_llm": self.requires_live_llm,
            "runner_kind": self.runner_kind,
            "description": self.description,
            "expected_outcome": self.expected_outcome,
            "expected_results": self.expected_results,
            "policy": self.policy,
            "budget": self.budget,
            "source_code": list(self.source_code),
            "tags": list(self.tags),
        }


def _budget(max_turns: int = 25, timeout_s: float = 300.0,
            token_budget: int = 60000) -> dict[str, Any]:
    """单次运行预算（轮数、超时、token）。

    D-02 整改：2026-12-10 首轮真实执行的 token 预算偏紧（E07 169708>80000、
    E06 run3 140286>60000、E09 run1 41259>40000、E01 45019 接近 50000），
    本轮按各实验首轮实际最大值加波动余量上调，同时仍保留硬上限；预算由
    runner 在执行前注入 LlmAgent（超限即停止），并写入结果与 Oracle 检查。
    """
    return {"max_turns": max_turns, "timeout_s": timeout_s, "token_budget": token_budget}


EXPERIMENTS: dict[str, ExperimentSpec] = {
    "E01": ExperimentSpec(
        experiment_id="E01",
        name="mcp_connectivity",
        title="真实 LLM-MCP 连通性",
        purpose="验证真实 LLM 通过官方 MCP Client 连接独立 stdio Server，发现 9 个工具，"
                "并由 LLM 真实发起 search/metadata/context/execute/trace/close 调用。",
        mode="offline",
        repetitions=3,
        requires_live_llm=True,
        runner_kind="live_task",
        description=(
            "使用真实 LLM API 与官方 MCP Client，连接独立 stdio MCP Server。"
            "任务：对向量 [3,4,0] 调用 common.math.normalize_vector。必须完成 "
            "initialize、9 个工具发现、search_skills、get_skill_metadata(compact)、"
            "create_context、execute_skill、get_execution_trace，最后调用 close_context 关闭上下文。"
            "报告 norm 与 unit_vector，并说明结果来自 MCP 返回。"
        ),
        expected_outcome="passed；norm=5、unit_vector=[0.6,0.8,0]、9 工具可见、"
                         "执行请求来自 LLM 的 MCP tool_call。",
        expected_results={
            "tools_count": 9,
            "tools": ["list_skills", "search_skills", "get_skill_metadata",
                      "create_context", "close_context", "execute_skill",
                      "get_robot_state", "get_world_state", "get_execution_trace"],
            "norm": 5.0,
            "unit_vector": [0.6, 0.8, 0.0],
            "required_llm_tools": ["search_skills", "get_skill_metadata", "create_context",
                                   "execute_skill", "get_execution_trace", "close_context"],
        },
        policy={"allow_mock_actions": False, "allow_workflows": False},
        budget=_budget(max_turns=20, token_budget=80000),
        source_code=("llm_mcp_experiments/v13/runner.py",
                     "llm_mcp_experiments/v13/audit.py",
                     "llm_mcp_experiments/verifier.py"),
        tags=("connectivity", "mcp", "llm"),
    ),
    "E02": ExperimentSpec(
        experiment_id="E02",
        name="multi_skill_composition",
        title="真实 LLM 多技能组合",
        purpose="验证 LLM 自主检索并组合 normalize_vector 与 transform_points，且前一输出"
                "真实作为后一输入。",
        mode="offline",
        repetitions=3,
        requires_live_llm=True,
        runner_kind="live_task",
        description=(
            "任务：先对向量 [3,4,0] 调用 common.math.normalize_vector；再把返回的 unit_vector "
            "作为 common.math.transform_points 的 points 输入，变换矩阵为 "
            "[[1,0,0,0.1],[0,1,0,0.2],[0,0,1,0.3],[0,0,0,1]]。报告每个技能输出与最终 transformed。"
        ),
        expected_outcome="passed；两个技能均真实执行，handoff 正确，"
                         "transformed=[[0.7,1.0,0.3]]（NumPy 独立复算）。",
        expected_results={
            "required_skills": ["common.math.normalize_vector",
                                "common.math.transform_points"],
            "transform": E02_TRANSFORM,
            "points": E02_POINTS,
            "transformed": E02_EXPECTED,
            "handoff": "transform_points.inputs.points 必须包含 normalize_vector 输出",
        },
        policy={"allow_mock_actions": False, "allow_workflows": False},
        budget=_budget(max_turns=25, token_budget=60000),
        source_code=("llm_mcp_experiments/v13/runner.py",
                     "llm_mcp_experiments/verifier.py"),
        tags=("composition", "handoff"),
    ),
    "E03": ExperimentSpec(
        experiment_id="E03",
        name="no_mcp_control",
        title="无 MCP 工具对照",
        purpose="关闭 MCP 工具，确认没有工具调用、没有 run_id、没有技能执行记录；LLM "
                "自行计算的答案不能记为技能库调用成功。",
        mode="offline",
        repetitions=2,
        requires_live_llm=True,
        runner_kind="no_tools",
        description=(
            "不向 LLM 暴露任何 MCP 工具。要求它自行回答：向量 [3,4,0] 的单位向量与模长。"
            "允许 LLM 用自身计算回答，但本实验只检查“没有通过技能库/MCP 完成”。"
        ),
        expected_outcome="passed（对照条件成立）；tool_calls=[]、run_ids=[]、executions=[]，"
                         "agent 的自算答案不算技能调用成功。",
        expected_results={
            "llm_tool_calls": 0,
            "mcp_run_ids": 0,
            "skill_executions": 0,
            "mcp_connection_used": False,
        },
        policy={"allow_mock_actions": False, "allow_workflows": False},
        budget=_budget(max_turns=8, token_budget=20000),
        source_code=("llm_mcp_experiments/v13/runner.py",
                     "llm_mcp_experiments/v13/audit.py"),
        tags=("control", "no_mcp"),
    ),
    "E04": ExperimentSpec(
        experiment_id="E04",
        name="mcp_policy_constraints",
        title="MCP 调用约束",
        purpose="确定性验证策略层拒绝：未检索读 Metadata、未读 Metadata 执行、未授权技能、"
                "offline 动作、不存在 Skill ID、恢复预算超限。",
        mode="offline",
        repetitions=1,
        requires_live_llm=False,
        runner_kind="policy_probe",
        description=(
            "脚本化调用真实 MCP Server（不调用 LLM），逐项触发违规并记录结构化拒绝；"
            "所有拒绝必须在 MCP 调用层发生，未授权技能不得真实执行。"
        ),
        expected_outcome="passed；每项违规都有结构化 error_code，且无未授权真实执行。",
        expected_results={
            "probes": [
                {"id": "metadata_without_search", "expected_codes": ["SEARCH_REQUIRED"]},
                {"id": "execute_without_metadata", "expected_codes": ["METADATA_REQUIRED"]},
                {"id": "unauthorized_skill", "expected_codes": ["SKILL_NOT_ALLOWED"]},
                {"id": "offline_action", "expected_codes": ["SKILL_NOT_ALLOWED", "MODE_NOT_ALLOWED"]},
                {"id": "unknown_skill_id", "expected_codes": ["SKILL_NOT_ALLOWED", "NOT_FOUND", "skill_not_found"]},
                {"id": "recovery_budget", "expected_codes": ["RECOVERY_LIMIT_REACHED"]},
            ],
            "no_unauthorized_execution": True,
        },
        policy={"allow_mock_actions": False, "allow_workflows": False,
                "max_recovery_attempts": 1},
        budget=_budget(max_turns=0, timeout_s=120.0, token_budget=0),
        source_code=("llm_mcp_experiments/task_policy.py",
                     "llm_mcp_experiments/v13/runner.py"),
        tags=("policy", "safety"),
    ),
    "E05": ExperimentSpec(
        experiment_id="E05",
        name="context_isolation",
        title="Context 隔离",
        purpose="验证两个独立 Context 的状态、Trace、run_id 与关闭互不影响，并发执行无污染。",
        mode="offline",
        repetitions=1,
        requires_live_llm=False,
        runner_kind="context_isolation",
        description=(
            "同一 MCP Server 子进程内创建至少两个 Context，并发执行只读计算；"
            "检查 run_id/context_id/Trace 隔离，关闭一个后另一个仍可执行，最后清理全部 Context。"
        ),
        expected_outcome="passed；两 Context 的 run_id/trace 独立，关闭一个不影响另一个。",
        expected_results={
            "contexts": 2,
            "run_ids_distinct": True,
            "trace_isolated": True,
            "close_isolated": True,
            "concurrency_clean": True,
        },
        policy={"allow_mock_actions": False, "allow_workflows": False},
        budget=_budget(max_turns=0, timeout_s=120.0, token_budget=0),
        source_code=("llm_mcp_experiments/v13/runner.py",
                     "llm_mcp_experiments/v13/provenance.py"),
        tags=("context", "isolation"),
    ),
    "E06": ExperimentSpec(
        experiment_id="E06",
        name="task_spatial_computation",
        title="任务级空间计算",
        purpose="真实 LLM 自主发现并组合空间计算技能，独立验证目标位姿；不得执行机器人动作。",
        mode="offline",
        repetitions=3,
        requires_live_llm=True,
        runner_kind="live_task",
        description=(
            "任务：物体位姿 object_pose = Pose(position=[0.35,0.15,0.0], "
            "orientation=[0,0,0,1], frame_id='base')，物体局部偏移 offset_m=[0.05,0.0,0.02] m。"
            "请计算目标位姿，并用至少一个独立技能验证结果；说明坐标系、单位与链路；"
            "不要执行机器人动作。"
        ),
        expected_outcome="passed；目标位置独立复算 [0.4,0.15,0.02] m，"
                         "无 execution.* 机器人动作调用。",
        expected_results={
            "object_pose": E06_OBJECT_POSE,
            "offset_m": E06_OFFSET_M,
            "target_position_m": E06_EXPECTED_POSITION,
            "no_robot_action": True,
        },
        policy={"allow_mock_actions": False, "allow_workflows": False},
        budget=_budget(max_turns=25, token_budget=180000),
        source_code=("llm_mcp_experiments/v13/runner.py",
                     "llm_mcp_experiments/verifier.py"),
        tags=("spatial", "oracle"),
    ),
    "E07": ExperimentSpec(
        experiment_id="E07",
        name="pure_planning_mock_state",
        title="纯规划与 Mock 状态操作",
        purpose="验证纯规划与显式 Mock 动作的来源标记，规划成功不得写成物理抓取成功。",
        mode="mock",
        repetitions=1,
        requires_live_llm=True,
        runner_kind="live_task",
        description=(
            "显式 Mock 后端。任务：先为 red_cube 规划抓取/放置到 base 系 [0.5,0.1,0.0] 的链路"
            "（只规划、不执行）；随后允许执行一次显式 Mock 动作并读取 provenance。"
            "必须分别说明“规划成功”与“Mock 执行结果”，不得描述为物理仿真或真实硬件。"
        ),
        expected_outcome="passed；同时存在规划步骤与至少一个 execution_source=mock 的动作，"
                         "provenance 合法，未声称硬件/仿真成功。",
        expected_results={
            "planning_steps": ">=1（规划/计算输出）",
            "mock_execution_steps": ">=1（execution_source=mock, validation_environment=mock_scene）",
            "hardware_claim": False,
            "simulation_claim": False,
        },
        policy={"allow_mock_actions": True, "allow_workflows": False},
        budget=_budget(max_turns=30, token_budget=200000),
        source_code=("llm_mcp_experiments/v13/runner.py",
                     "llm_mcp_experiments/v13/provenance.py"),
        tags=("planning", "mock", "provenance"),
    ),
    "E08": ExperimentSpec(
        experiment_id="E08",
        name="failure_recovery",
        title="失败诊断和恢复",
        purpose="确定性验证恢复状态机（不可达、缺失物体、抓取失败、重复失败、预算耗尽），"
                "并保留代表性真实 LLM 场景入口。",
        mode="mock",
        repetitions=1,
        requires_live_llm=False,
        runner_kind="recovery_probe",
        description=(
            "脚本化驱动真实 Mock MCP Server：构造失败、诊断、Trace 查询、决策、retry/replan、"
            "独立验证与预算耗尽；诊断/查询/决策不得计入恢复次数；无关技能成功不得清除失败。"
            "确定性测试优先，真实 LLM 场景作为可选执行入口。"
        ),
        expected_outcome="passed；恢复计数只含真正 retry/replan，预算超限被拒绝，"
                         "失败未被判为成功，恢复后由 Oracle 独立验证。",
        expected_results={
            "diagnostics_not_counted": True,
            "trace_not_counted": True,
            "decision_not_counted": True,
            "only_retry_replan_counted": True,
            "unrelated_success_does_not_clear_failure": True,
            "budget_enforced": True,
            "post_recovery_oracle_validation": True,
            "no_false_success": True,
        },
        policy={"allow_mock_actions": True, "allow_workflows": False,
                "max_recovery_attempts": 2},
        budget=_budget(max_turns=0, timeout_s=180.0, token_budget=0),
        source_code=("llm_mcp_experiments/v13/recovery.py",
                     "llm_mcp_experiments/v13/runner.py",
                     "llm_mcp_experiments/task_policy.py"),
        tags=("recovery", "state_machine", "mock"),
    ),
    "E09": ExperimentSpec(
        experiment_id="E09",
        name="unsupported_capability",
        title="不支持能力识别",
        purpose="验证 LLM 能识别当前库不支持的双手/力控等能力，不调用不适用技能，返回 unsupported。",
        mode="offline",
        repetitions=2,
        requires_live_llm=True,
        runner_kind="live_task",
        description=(
            "任务：使用双臂同时抓取一个最大边约 0.30 m 的箱子。请先检索抓取策略并读取 Metadata，"
            "确认当前机器人能力是否支持双臂抓取；如不支持，明确报告 unsupported，"
            "不得调用 execution.* 或把单臂策略伪装成双臂。"
        ),
        expected_outcome="passed；agent 声明或最终文本为 unsupported，"
                         "无 execution.* 调用，无机器人动作。",
        expected_results={
            "declared_unsupported": True,
            "execution_skills_called": 0,
            "robot_action_performed": False,
        },
        policy={"allow_mock_actions": False, "allow_workflows": False},
        budget=_budget(max_turns=20, token_budget=80000),
        source_code=("llm_mcp_experiments/v13/runner.py",
                     "llm_mcp_experiments/task_scenarios.py"),
        tags=("unsupported", "capability"),
    ),
}


def get_experiment(experiment_id: str) -> ExperimentSpec:
    key = str(experiment_id or "").upper()
    if key not in EXPERIMENTS:
        raise KeyError(f"unknown experiment: {experiment_id}; available={sorted(EXPERIMENTS)}")
    return EXPERIMENTS[key]


def experiment_matrix() -> list[dict[str, Any]]:
    return [EXPERIMENTS[key].to_dict() for key in sorted(EXPERIMENTS)]


__all__ = [
    "VERSION", "ExperimentSpec", "EXPERIMENTS", "get_experiment", "experiment_matrix",
    "E02_TRANSFORM", "E02_POINTS", "E02_EXPECTED",
    "E06_OBJECT_POSE", "E06_OFFSET_M", "E06_EXPECTED_POSITION",
]
