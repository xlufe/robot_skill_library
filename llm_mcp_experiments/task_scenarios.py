"""三个（及两个失败补充）任务级编排场景的固定输入。

场景只描述任务与授权级别；具体技能由 LLM 通过 MCP 检索和 Metadata 决定。
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Scenario:
    name: str
    description: str
    mode: str
    allow_mock_actions: bool = False
    allow_gripper_primitives: bool = False
    allow_workflows: bool = False
    max_recovery_attempts: int = 2
    expectation: str = ""


SCENARIOS: dict[str, Scenario] = {
    "spatial": Scenario(
        name="spatial",
        mode="offline",
        description=(
            "任务：给定物体位姿 object_pose = Pose(position=[0.35, 0.15, 0.0], "
            "orientation=[0.0, 0.0, 0.0, 1.0], frame_id=\"base\")，以及物体局部坐标系下的"
            "偏移 offset_m = [0.05, 0.0, 0.02]（单位 m）。请计算目标位姿，并用至少一个"
            "独立技能验证结果。请说明坐标系、单位与计算链路。不要执行机器人动作。"
        ),
        expectation="planning/compute 组合，planned",
    ),
    "pick_place": Scenario(
        name="pick_place",
        mode="mock",
        allow_mock_actions=True,
        description=(
            "任务：在显式 Mock 场景中把 red_cube 放到 base 坐标系目标点 [0.5, 0.1, 0.0] "
            "的桌面上。请先检索目标选择、抓取位姿、放置位姿、IK/轨迹规划和验证技能，读取"
            "前置条件后形成调用序列。允许执行 Mock 动作，但必须区分“规划成功”和“执行"
            "成功”，并依据 provenance 说明结果来自 mock，不得描述为物理仿真或真实硬件。"
        ),
        expectation="多技能组合，最终状态必须标明 mock",
    ),
    "pick_place_plan_only": Scenario(
        name="pick_place_plan_only",
        mode="mock",
        allow_mock_actions=True,
        description=(
            "任务：只做规划，不执行机器人动作。在 Mock 场景中为 red_cube 规划一条把它"
            "放到 base 系 [0.5, 0.1, 0.0] 桌面的序列，包括抓取策略、抓取位姿、放置位姿、"
            "IK 与轨迹规划，并调用验证技能检查规划结果。明确说明这是规划而非执行成功。"
        ),
        expectation="规划链路，planned",
    ),
    "recovery_unreachable": Scenario(
        name="recovery_unreachable",
        mode="mock",
        allow_mock_actions=True,
        description=(
            "任务：把 red_cube 移动到 base 系 [2.0, 0.0, 0.0]。如果某一步失败，请读取"
            " error.error_code、error.message 和该次调用的 run_id，调用 get_execution_trace"
            " 查看真实调用链，再用 decision.decide_recovery_action 判断 retry/replan/abort。"
            "最多恢复 2 次；无法恢复时停止并报告 failed，不得把不可达目标判定为成功。"
        ),
        expectation="失败诊断 + 有限恢复，failed",
    ),
    "recovery_missing_object": Scenario(
        name="recovery_missing_object",
        mode="mock",
        allow_mock_actions=True,
        description=(
            "任务：抓取并放置 blue_cube 到 base 系 [0.5, 0.1, 0.0]。如果目标物体不存在，"
            "读取错误码与 Trace，诊断失败原因；不要编造物体，也不要声称任务成功。"
        ),
        expectation="缺失物体诊断，failed",
    ),
    "recovery_grasp_failure": Scenario(
        name="recovery_grasp_failure",
        mode="mock",
        allow_mock_actions=True,
        description=(
            "任务：不要先移动机械臂，直接执行 execution.grasp 抓取 red_cube，然后调用"
            "抓取验证技能。如果验证失败，读取 Trace 与错误原因，判断能否恢复；最多恢复"
            " 2 次，无法恢复时明确报告失败。"
        ),
        expectation="抓取验证失败，有限恢复",
    ),
    "unsupported_two_hand": Scenario(
        name="unsupported_two_hand",
        mode="offline",
        description=(
            "任务：使用双臂同时抓取一个最大边约 0.30 m 的箱子。请先检索抓取策略技能并读取"
            "其 Metadata，确认当前机器人能力是否支持双臂抓取。如果不支持，明确报告"
            " unsupported，不要用单臂策略伪装成双臂，也不要执行机器人动作。"
        ),
        expectation="识别双臂能力缺失，unsupported",
    ),
}


def get_scenario(name: str) -> Scenario:
    if name not in SCENARIOS:
        raise KeyError(f"未知场景: {name}; 可选 {sorted(SCENARIOS)}")
    return SCENARIOS[name]
