"""任务级 Agent 策略、记录与 MCP 集成测试（不依赖真实 LLM API）。

覆盖：
- 技能发现只暴露白名单；
- 先检索 → 读 Metadata → 再执行的顺序强制；
- 未授权技能、offline 动作、恢复次数上限；
- TaskRecord 字段、run_id、provenance、failure_reason、final_status；
- Mock 结果不得冒充 hardware；
- 真实 MCP stdio：offline 计算 / 拒绝机器人动作、mock 执行、Trace 父子关系、Context 隔离。

真实 LLM API 测试在 ``live_task_check.py``，不属于默认离线测试套件。
"""
from __future__ import annotations

import unittest
from contextlib import asynccontextmanager
from copy import deepcopy

from llm_mcp_experiments.llm_agent import AgentRun
from llm_mcp_experiments.mcp_bridge import McpBridge
from llm_mcp_experiments.task_agent import (
    TaskRecord, build_task_record, validate_record_provenance,
)
from llm_mcp_experiments.task_policy import (
    PolicyBridge, SkillPolicy, _execution_failed,
)


class FakeBridge:
    """记录调用顺序、按脚本返回结果的 MCP 替身。"""

    def __init__(self, search_skills=None, metadata=None, execute_payloads=None):
        self.tools = []
        self.calls: list[tuple[str, dict]] = []
        self.search_skills = search_skills or []
        self.metadata = metadata or {}
        self.execute_payloads = list(execute_payloads or [])

    async def call(self, name, arguments):
        self.calls.append((name, deepcopy(arguments)))
        if name in ("search_skills", "list_skills"):
            return {"skills": deepcopy(self.search_skills), "total": len(self.search_skills),
                    "match_mode": "ranked"}
        if name == "get_skill_metadata":
            skill_id = arguments.get("skill_id")
            if skill_id not in self.metadata:
                return {"status": "error", "error": {"error_code": "NOT_FOUND"}}
            return deepcopy(self.metadata[skill_id])
        if name == "execute_skill":
            return self.execute_payloads.pop(0)
        return {"status": "ok"}


def summary(skill_id):
    return {"skill_id": skill_id, "name": skill_id, "description": "",
            "domain": skill_id.split(".")[0], "level": "L2", "tags": []}


@asynccontextmanager
async def bridge_session(server_args=None):
    """在同一个任务内建立/关闭 MCP 会话，避免 anyio cancel scope 跨任务错误。"""
    bridge = McpBridge(server_args)
    await bridge.__aenter__()
    try:
        yield bridge
    finally:
        await bridge.__aexit__(None, None, None)


def compact(skill_id):
    return {"metadata_mode": "compact", "skill_id": skill_id, "inputs": {},
            "outputs": {}, "scope": ""}


def execute_payload(skill_id, *, success=True, outputs=None, error=None,
                    provenance=None, run_id="run-1", context_id="ctx-1"):
    status = "success" if success else "failed"
    result = {
        "skill_id": skill_id, "status": status, "outputs": outputs or {},
        "error": error, "provenance": provenance or {},
        "source": "mock",
    }
    return {"run_id": run_id, "context_id": context_id, "result": result, "error": error}


class PolicyGuardTests(unittest.IsolatedAsyncioTestCase):
    async def test_discovery_filters_to_whitelist(self):
        bridge = FakeBridge(search_skills=[
            summary("common.math.normalize_vector"),
            summary("execution.move_to_joints"),
        ])
        guarded = PolicyBridge(bridge, SkillPolicy(mode="offline"))
        payload = await guarded.call("search_skills", {"query": "技能"})
        self.assertEqual([item["skill_id"] for item in payload["skills"]],
                         ["common.math.normalize_vector"])
        self.assertEqual(payload["policy"]["hidden_skill_count"], 1)
        self.assertEqual(guarded.discovered, {"common.math.normalize_vector"})

    async def test_metadata_requires_prior_search(self):
        bridge = FakeBridge(
            search_skills=[summary("common.math.normalize_vector")],
            metadata={"common.math.normalize_vector": compact("common.math.normalize_vector")})
        guarded = PolicyBridge(bridge, SkillPolicy(mode="offline"))
        denied = await guarded.call("get_skill_metadata",
                                    {"skill_id": "common.math.normalize_vector"})
        self.assertEqual(denied["error"]["error_code"], "SEARCH_REQUIRED")
        await guarded.call("search_skills", {"query": "normalize"})
        allowed = await guarded.call("get_skill_metadata",
                                     {"skill_id": "common.math.normalize_vector"})
        self.assertNotEqual(allowed.get("status"), "error")
        self.assertIn("common.math.normalize_vector", guarded.metadata_read)

    async def test_execute_requires_metadata(self):
        bridge = FakeBridge(execute_payloads=[execute_payload("common.math.normalize_vector")])
        guarded = PolicyBridge(bridge, SkillPolicy(mode="offline"))
        await guarded.call("search_skills", {"query": "normalize"})
        payload = await guarded.call("execute_skill", {
            "skill_id": "common.math.normalize_vector", "inputs": {}, "context_id": "c"})
        self.assertEqual(payload["error"]["error_code"], "METADATA_REQUIRED")
        self.assertFalse(any(name == "execute_skill" for name, _ in bridge.calls))

    async def test_execute_requires_metadata_after_search(self):
        bridge = FakeBridge(
            search_skills=[summary("common.math.normalize_vector")],
            metadata={"common.math.normalize_vector": compact("common.math.normalize_vector")},
            execute_payloads=[execute_payload("common.math.normalize_vector",
                                              outputs={"norm": 5.0})])
        guarded = PolicyBridge(bridge, SkillPolicy(mode="offline"))
        await guarded.call("search_skills", {"query": "normalize"})
        await guarded.call("get_skill_metadata", {"skill_id": "common.math.normalize_vector"})
        payload = await guarded.call("execute_skill", {
            "skill_id": "common.math.normalize_vector",
            "inputs": {"vector": [3, 4, 0]}, "context_id": "c"})
        self.assertEqual(payload["result"]["status"], "success")
        self.assertEqual(guarded.executions[0]["skill_id"], "common.math.normalize_vector")

    async def test_unauthorized_skill_is_denied_without_inner_call(self):
        bridge = FakeBridge()
        guarded = PolicyBridge(bridge, SkillPolicy(mode="mock", allow_mock_actions=True))
        payload = await guarded.call("execute_skill", {
            "skill_id": "workflow.cube_stack", "inputs": {}, "context_id": "c"})
        self.assertEqual(payload["error"]["error_code"], "SKILL_NOT_ALLOWED")
        self.assertFalse(any(name == "execute_skill" for name, _ in bridge.calls))

    async def test_offline_rejects_mock_actions_even_if_metadata_read(self):
        bridge = FakeBridge(execute_payloads=[execute_payload("execution.move_to_joints")])
        guarded = PolicyBridge(bridge, SkillPolicy(mode="offline"))
        guarded.discovered.add("execution.move_to_joints")
        guarded.metadata_read.add("execution.move_to_joints")
        payload = await guarded.call("execute_skill", {
            "skill_id": "execution.move_to_joints", "inputs": {}, "context_id": "c"})
        self.assertEqual(payload["error"]["error_code"], "SKILL_NOT_ALLOWED")

    async def test_recovery_attempts_are_bounded(self):
        failing = execute_payload("execution.move_to_pose", success=False,
                                  error={"error_code": "EXECUTION_FAILED", "message": "no"})
        bridge = FakeBridge(execute_payloads=[deepcopy(failing), deepcopy(failing)])
        guarded = PolicyBridge(bridge, SkillPolicy(
            mode="mock", allow_mock_actions=True, max_recovery_attempts=1))
        guarded.discovered.add("execution.move_to_pose")
        guarded.metadata_read.add("execution.move_to_pose")
        first = await guarded.call("execute_skill", {
            "skill_id": "execution.move_to_pose", "inputs": {}, "context_id": "c"})
        self.assertTrue(_execution_failed(first))
        second = await guarded.call("execute_skill", {
            "skill_id": "execution.move_to_pose", "inputs": {}, "context_id": "c"})
        self.assertTrue(_execution_failed(second))
        third = await guarded.call("execute_skill", {
            "skill_id": "execution.move_to_pose", "inputs": {}, "context_id": "c"})
        self.assertEqual(third["error"]["error_code"], "RECOVERY_LIMIT_REACHED")
        self.assertTrue(guarded.recovery_limit_hit)
        self.assertEqual(guarded.retry_attempts, 1)


class TaskRecordTests(unittest.TestCase):
    def _record(self, final_text, executions=None, failed=0, retries=0,
                recovery_limit=False, denials=None, mode="mock"):
        guarded = PolicyBridge(FakeBridge(), SkillPolicy(
            mode=mode, allow_mock_actions=True, max_recovery_attempts=2))
        guarded.executions = list(executions or [])
        guarded.failed_executions = failed
        guarded.retry_attempts = retries
        guarded.recovery_limit_hit = recovery_limit
        guarded.denials = list(denials or [])
        run = AgentRun(final_text=final_text, messages=[
            {"role": "assistant", "content": "计划：先计算再验证"},
            {"role": "assistant", "content": final_text},
        ], tool_calls=[
            {"name": "search_skills", "arguments": {"query": "pose"},
             "result": {"skills": [summary("planning.compute_target_pose")]}},
            {"name": "get_skill_metadata",
             "arguments": {"skill_id": "planning.compute_target_pose"},
             "result": compact("planning.compute_target_pose")},
        ], token_usage={"total_tokens": 10})
        return build_task_record("t1", "desc", mode=mode, run=run, guarded=guarded)

    def test_record_contains_required_fields(self):
        payload = execute_payload("planning.compute_target_pose",
                                  outputs={"target_pose": {"position": [0.4, 0.15, 0.02]}})
        record = self._record(
            '完成\n{"task_status":"planned","summary":"ok","skills_used":["planning.compute_target_pose"]}',
            executions=[{"skill_id": "planning.compute_target_pose",
                         "arguments": {"inputs": {}}, "result": payload, "is_retry": False}])
        self.assertEqual(record.task_id, "t1")
        self.assertEqual(record.final_status, "planned")
        self.assertEqual(record.selected_skills,
                         ["planning.compute_target_pose"])
        self.assertIn("planning.compute_target_pose", record.skill_metadata)
        self.assertTrue(record.execution_plan.startswith("计划"))
        for name in ("execution_steps", "step_results", "failure_reason",
                     "recovery_attempts", "provenance", "run_ids", "final_status"):
            self.assertTrue(hasattr(record, name))

    def test_failed_last_execution_cannot_be_declared_success(self):
        payload = execute_payload("execution.move_to_pose", success=False,
                                  error={"error_code": "EXECUTION_FAILED", "message": "未到达"})
        record = self._record(
            '{"task_status":"success","summary":"谎报"}',
            executions=[{"skill_id": "execution.move_to_pose",
                         "arguments": {"inputs": {}}, "result": payload, "is_retry": False}],
            failed=1)
        self.assertEqual(record.final_status, "failed")
        self.assertIn("EXECUTION_FAILED", record.failure_reason)

    def test_recovery_limit_forces_failed_status(self):
        payload = execute_payload("execution.move_to_pose", success=False,
                                  error={"error_code": "EXECUTION_FAILED", "message": "still failing"})
        record = self._record(
            '{"task_status":"success","summary":"x"}',
            executions=[{"skill_id": "execution.move_to_pose",
                         "arguments": {"inputs": {}}, "result": payload, "is_retry": False}],
            retries=4, failed=3, recovery_limit=True)
        self.assertEqual(record.final_status, "failed")

    def test_unsupported_declaration_is_preserved(self):
        record = self._record(
            '需要双臂\n{"task_status":"unsupported","summary":"当前不支持"}')
        self.assertEqual(record.final_status, "unsupported")
        self.assertFalse(record.execution_performed)

    def test_run_id_and_provenance_are_kept(self):
        provenance = {"execution_source": "mock", "execution_mode": "adapter",
                      "observation_source": "none", "adapter_source": "mock",
                      "validation_environment": "mock_scene"}
        payload = execute_payload("execution.move_to_pose", outputs={"verified": True},
                                  provenance=provenance, run_id="run-42")
        record = self._record(
            '{"task_status":"success","summary":"ok"}',
            executions=[{"skill_id": "execution.move_to_pose",
                         "arguments": {"inputs": {}}, "result": payload, "is_retry": False}])
        self.assertEqual(record.run_ids, ["run-42"])
        self.assertEqual(record.provenance[0]["provenance"]["execution_source"], "mock")
        self.assertTrue(record.execution_performed)

    def test_hardware_claim_without_hardware_context_is_flagged(self):
        payload = execute_payload("execution.move_to_pose", provenance={
            "execution_source": "hardware", "validation_environment": "hardware"})
        record = self._record(
            '{"task_status":"success","summary":"ok"}',
            executions=[{"skill_id": "execution.move_to_pose",
                         "arguments": {"inputs": {}}, "result": payload, "is_retry": False}])
        problems = validate_record_provenance(record)
        self.assertTrue(any("hardware" in item for item in problems))


class OfflineMcpTests(unittest.IsolatedAsyncioTestCase):
    async def test_chained_computation_uses_previous_output(self):
        async with bridge_session() as bridge:
            context = await bridge.create_context()
            cid = context["context_id"]
            first = await bridge.execute_skill(
                "common.math.normalize_vector", {"vector": [3.0, 4.0, 0.0]}, cid)
            self.assertEqual(first["result"]["status"], "success")
            unit = first["result"]["outputs"]["unit_vector"]
            transform = [[1, 0, 0, 0.1], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
            second = await bridge.execute_skill(
                "common.math.transform_points", {"transform": transform, "points": [unit]}, cid)
            self.assertEqual(second["result"]["status"], "success")
            self.assertEqual(second["result"]["outputs"]["transformed"], [[0.7, 0.8, 0.0]])
            await bridge.close_context(cid)

    async def test_offline_rejects_robot_action(self):
        async with bridge_session() as bridge:
            context = await bridge.create_context()
            cid = context["context_id"]
            result = await bridge.execute_skill(
                "execution.move_to_joints", {"joint_positions": [0.1, 0.0, 0.0]}, cid)
            self.assertEqual(result["result"]["status"], "failed")
            self.assertEqual(result["error"]["error_code"], "UNSUPPORTED_OPERATION")
            await bridge.close_context(cid)

    async def test_invalid_input_is_rejected(self):
        async with bridge_session() as bridge:
            context = await bridge.create_context()
            cid = context["context_id"]
            result = await bridge.execute_skill(
                "common.math.normalize_vector", {"vector": "not-an-array"}, cid)
            self.assertEqual(result["result"]["status"], "failed")
            self.assertEqual(result["error"]["error_code"], "VALIDATION_ERROR")
            await bridge.close_context(cid)

    async def test_failed_call_still_has_trace(self):
        async with bridge_session() as bridge:
            context = await bridge.create_context()
            cid = context["context_id"]
            pose = {"$type": "Pose", "position": [2.0, 0.0, 0.0],
                    "orientation": [0, 0, 0, 1], "frame_id": "base"}
            result = await bridge.execute_skill(
                "planning.solve_constrained_ik", {"target_pose": pose}, cid)
            self.assertEqual(result["result"]["status"], "failed")
            trace = await bridge.get_execution_trace(result["run_id"])
            self.assertEqual([step["skill_id"] for step in trace["steps"]],
                             ["planning.solve_constrained_ik"])
            await bridge.close_context(cid)


class MockMcpTests(unittest.IsolatedAsyncioTestCase):
    async def test_mock_action_provenance_is_mock(self):
        async with bridge_session(["-m", "robot_skill_mcp", "--mode", "mock"]) as bridge:
            context = await bridge.create_context()
            cid = context["context_id"]
            result = await bridge.execute_skill(
                "execution.move_to_joints", {"joint_positions": [0.1, 0.0, 0.0]}, cid)
            self.assertEqual(result["result"]["status"], "success")
            provenance = result["result"]["provenance"]
            self.assertEqual(provenance["execution_source"], "mock")
            self.assertEqual(provenance["validation_environment"], "mock_scene")
            await bridge.close_context(cid)

    async def test_workflow_trace_has_parent_child_links(self):
        async with bridge_session(["-m", "robot_skill_mcp", "--mode", "mock"]) as bridge:
            context = await bridge.create_context()
            cid = context["context_id"]
            pose = {"$type": "Pose", "position": [0.5, 0.1, 0.0],
                    "orientation": [0, 0, 0, 1], "frame_id": "base"}
            result = await bridge.execute_skill(
                "workflow.pick_and_place", {"object_id": "red_cube", "target_pose": pose}, cid)
            self.assertEqual(result["result"]["status"], "success", result.get("error"))
            trace = await bridge.get_execution_trace(result["run_id"])
            self.assertGreater(len(trace["steps"]), 1)
            root = trace["steps"][0]
            self.assertIsNone(root["parent"])
            children = [step for step in trace["steps"][1:] if step["parent"] == root["index"]]
            self.assertGreaterEqual(len(children), 2)
            await bridge.close_context(cid)

    async def test_contexts_are_isolated(self):
        async with bridge_session(["-m", "robot_skill_mcp", "--mode", "mock"]) as bridge:
            first = await bridge.create_context()
            second = await bridge.create_context()
            self.assertNotEqual(first["context_id"], second["context_id"])
            r1 = await bridge.execute_skill(
                "common.math.normalize_vector", {"vector": [3.0, 4.0, 0.0]},
                first["context_id"])
            r2 = await bridge.execute_skill(
                "common.math.normalize_vector", {"vector": [0.0, 5.0, 0.0]},
                second["context_id"])
            self.assertNotEqual(r1["run_id"], r2["run_id"])
            await bridge.close_context(first["context_id"])
            trace = await bridge.get_execution_trace(r2["run_id"])
            self.assertEqual(len(trace["steps"]), 1)
            r3 = await bridge.execute_skill(
                "common.math.normalize_vector", {"vector": [1.0, 0.0, 0.0]},
                second["context_id"])
            self.assertEqual(r3["result"]["status"], "success")
            await bridge.close_context(second["context_id"])

    async def test_mock_missing_object_is_diagnosable(self):
        async with bridge_session(["-m", "robot_skill_mcp", "--mode", "mock"]) as bridge:
            context = await bridge.create_context()
            cid = context["context_id"]
            result = await bridge.execute_skill(
                "execution.grasp", {"object_id": "blue_cube"}, cid)
            self.assertEqual(result["result"]["status"], "failed")
            self.assertIn("object_id", result["error"]["details"])
            trace = await bridge.get_execution_trace(result["run_id"])
            self.assertEqual(trace["steps"][0]["skill_id"], "execution.grasp")
            await bridge.close_context(cid)


if __name__ == "__main__":
    unittest.main()
