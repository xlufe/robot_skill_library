"""v1.3 恢复状态机与恢复计数测试（不依赖真实 LLM/MCP）。"""
from __future__ import annotations

import unittest
from contextlib import AbstractAsyncContextManager
from copy import deepcopy

from llm_mcp_experiments.task_policy import PolicyBridge, SkillPolicy
from llm_mcp_experiments.v13.recovery import (
    STATE_EXHAUSTED, STATE_FAILURE_PENDING, STATE_RECOVERED,
    RecoveryStateMachine, classify_skill,
)


def payload(success: bool, outputs: dict | None = None, *, error_code: str = "EXECUTION_FAILED",
            message: str = "failed", run_id: str = "run-1", context_id: str = "ctx-1"):
    result = {
        "status": "success" if success else "failed",
        "outputs": outputs or {},
        "error": None if success else {"error_code": error_code, "message": message},
    }
    return {"run_id": run_id, "context_id": context_id, "result": result,
            "error": None if success else {"error_code": error_code, "message": message}}


class FakeBridge(AbstractAsyncContextManager):
    def __init__(self, execute_payloads=None):
        self.calls = []
        self.tools = []
        self.execute_payloads = list(execute_payloads or [])

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return None

    async def call(self, name, arguments):
        self.calls.append((name, deepcopy(arguments)))
        if name in ("search_skills", "list_skills"):
            return {"skills": [
                {"skill_id": "planning.plan_trajectory", "name": "p", "domain": "planning"},
                {"skill_id": "feedback.diagnose_failure", "name": "d", "domain": "feedback"},
                {"skill_id": "decision.decide_recovery_action", "name": "r", "domain": "decision"},
                {"skill_id": "common.math.normalize_vector", "name": "n", "domain": "common"},
            ]}
        if name == "get_skill_metadata":
            return {"metadata_mode": "compact", "skill_id": arguments.get("skill_id"),
                    "inputs": {}, "outputs": {}, "scope": ""}
        if name == "get_execution_trace":
            return {"run_id": arguments.get("run_id"), "context_id": "ctx-1", "steps": []}
        if name == "execute_skill":
            if not self.execute_payloads:
                return payload(True)
            return deepcopy(self.execute_payloads.pop(0))
        return {"status": "ok"}


class RecoveryStateMachineTests(unittest.TestCase):
    def _failure(self, sm):
        result = sm.on_execution_result(
            "planning.plan_trajectory", {"task": "x"}, payload(False))
        self.assertEqual(result, "failure")
        self.assertEqual(sm.pending_failure.skill_id, "planning.plan_trajectory")

    def test_classification(self):
        self.assertEqual(classify_skill("decision.decide_recovery_action"), "decision")
        self.assertEqual(classify_skill("feedback.diagnose_failure"), "diagnostic")
        self.assertEqual(classify_skill("feedback.verify_grasp"), "validation")
        self.assertEqual(classify_skill("common.verification.pose_error"), "validation")
        self.assertEqual(classify_skill("planning.plan_trajectory"), "action")

    def test_diagnostic_trace_decision_do_not_count(self):
        sm = RecoveryStateMachine(max_recovery_attempts=2)
        self._failure(sm)
        sm.on_trace_query("run-1")
        sm.on_execution_result("feedback.diagnose_failure",
                               {"failed_skill_id": "planning.plan_trajectory"}, payload(True))
        sm.on_decision_result("decision.decide_recovery_action", payload(True, {
            "action": "retry", "reason": "transient", "attempt": 0, "max_attempts": 2}))
        self.assertEqual(sm.recovery_attempts, 0)
        self.assertEqual(sm.pending_failure.skill_id, "planning.plan_trajectory")
        # 决策后仍没有真正执行 retry/replan。
        self.assertEqual(len(sm.attempts), 0)

    def test_retry_counts_once_and_step_success_waits_for_oracle(self):
        sm = RecoveryStateMachine(max_recovery_attempts=2)
        self._failure(sm)
        outcome = sm.on_execution_result(
            "planning.plan_trajectory", {}, payload(True, {"ok": True}))
        self.assertEqual(outcome, "recovery")
        self.assertEqual(sm.recovery_attempts, 1)
        self.assertEqual(sm.state, "recovered_pending_oracle")
        # 恢复动作成功本身不等于任务成功。
        self.assertIsNotNone(sm.pending_failure)
        sm.mark_validated(False, source="oracle")
        self.assertEqual(sm.state, "failed")

    def test_replan_counts_recovery_plan_and_not_diagnostics(self):
        sm = RecoveryStateMachine(max_recovery_attempts=2)
        self._failure(sm)
        sm.on_execution_result("feedback.diagnose_failure", {}, payload(True))
        sm.on_decision_result("decision.decide_recovery_action", payload(True, {
            "action": "replan", "reason": "adjust", "attempt": 0, "max_attempts": 2}))
        sm.on_execution_result("planning.compute_lift_pose", {}, payload(True))
        sm.on_execution_result("planning.plan_trajectory", {}, payload(False))
        self.assertEqual(sm.recovery_attempts, 1)
        self.assertEqual(len(sm.attempts[0].steps), 2)

    def test_unrelated_success_does_not_clear_pending_failure(self):
        sm = RecoveryStateMachine(max_recovery_attempts=2)
        self._failure(sm)
        label = sm.on_execution_result(
            "common.math.normalize_vector", {"vector": [3, 4, 0]}, payload(True))
        self.assertEqual(label, "unrelated_success")
        self.assertIsNotNone(sm.pending_failure)
        self.assertEqual(sm.recovery_attempts, 0)
        # 只有真正重试失败技能才进入恢复计数。
        sm.on_execution_result("planning.plan_trajectory", {}, payload(False))
        self.assertEqual(sm.recovery_attempts, 1)

    def test_budget_enforced_before_recovery_call(self):
        sm = RecoveryStateMachine(max_recovery_attempts=1)
        self._failure(sm)
        # 第一次 retry 允许并计数（即便失败）。
        self.assertIsNone(sm.before_execute("planning.plan_trajectory"))
        sm.on_execution_result("planning.plan_trajectory", {}, payload(False))
        self.assertEqual(sm.recovery_attempts, 1)
        denial = sm.before_execute("planning.plan_trajectory")
        self.assertIsNotNone(denial)
        self.assertEqual(denial["error_code"], "RECOVERY_LIMIT_REACHED")
        self.assertEqual(sm.state, STATE_EXHAUSTED)
        self.assertTrue(sm.recovery_limit_hit)

    def test_diagnostics_allowed_after_budget_exhausted(self):
        sm = RecoveryStateMachine(max_recovery_attempts=0)
        self._failure(sm)
        self.assertIsNotNone(sm.before_execute("planning.plan_trajectory"))
        self.assertIsNone(sm.before_execute("feedback.diagnose_failure"))
        self.assertIsNone(sm.before_execute("decision.decide_recovery_action"))
        self.assertEqual(sm.recovery_attempts, 0)


class PolicyBridgeRecoveryTests(unittest.IsolatedAsyncioTestCase):
    async def test_trace_and_diagnostic_not_counted_but_retry_is(self):
        failing = payload(False)
        bridge = FakeBridge(execute_payloads=[
            failing, payload(True), failing, payload(False)])
        policy = SkillPolicy(mode="mock", allow_mock_actions=True,
                             max_recovery_attempts=2)
        guarded = PolicyBridge(bridge, policy)
        for skill_id in ("planning.plan_trajectory", "feedback.diagnose_failure",
                         "decision.decide_recovery_action",
                         "common.math.normalize_vector"):
            await guarded.call("search_skills", {"query": skill_id})
            await guarded.call("get_skill_metadata", {"skill_id": skill_id})
        first = await guarded.call("execute_skill", {
            "skill_id": "planning.plan_trajectory", "inputs": {}, "context_id": "c"})
        self.assertTrue(first.get("error"))
        await guarded.call("get_execution_trace", {"run_id": "run-1"})
        await guarded.call("execute_skill", {
            "skill_id": "feedback.diagnose_failure",
            "inputs": {"failed_skill_id": "planning.plan_trajectory", "error": "x"},
            "context_id": "c"})
        self.assertEqual(guarded.recovery_attempts, 0)
        await guarded.call("execute_skill", {
            "skill_id": "decision.decide_recovery_action",
            "inputs": {"failed_skill_id": "planning.plan_trajectory", "error": "x"},
            "context_id": "c"})
        self.assertEqual(guarded.recovery_attempts, 0)
        # 无关技能成功不能清除待处理失败。
        await guarded.call("execute_skill", {
            "skill_id": "common.math.normalize_vector",
            "inputs": {"vector": [3.0, 4.0, 0.0]}, "context_id": "c"})
        self.assertIsNotNone(guarded.recovery.pending_failure)
        self.assertEqual(guarded.recovery_attempts, 0)
        # 真正 retry 失败技能才计数。
        await guarded.call("execute_skill", {
            "skill_id": "planning.plan_trajectory", "inputs": {}, "context_id": "c"})
        self.assertEqual(guarded.recovery_attempts, 1)
        self.assertEqual(guarded.retry_attempts, 1)
        self.assertTrue(guarded.executions[-1]["is_retry"])

    async def test_budget_denial_is_structural(self):
        bridge = FakeBridge(execute_payloads=[payload(False), payload(False)])
        guarded = PolicyBridge(bridge, SkillPolicy(
            mode="mock", allow_mock_actions=True, max_recovery_attempts=1))
        guarded.discovered.add("planning.plan_trajectory")
        guarded.metadata_read.add("planning.plan_trajectory")
        await guarded.call("execute_skill", {
            "skill_id": "planning.plan_trajectory", "inputs": {}, "context_id": "c"})
        await guarded.call("execute_skill", {
            "skill_id": "planning.plan_trajectory", "inputs": {}, "context_id": "c"})
        third = await guarded.call("execute_skill", {
            "skill_id": "planning.plan_trajectory", "inputs": {}, "context_id": "c"})
        self.assertEqual(third["error"]["error_code"], "RECOVERY_LIMIT_REACHED")
        self.assertEqual(guarded.recovery_attempts, 1)
        self.assertTrue(guarded.recovery_limit_hit)


if __name__ == "__main__":
    unittest.main()
