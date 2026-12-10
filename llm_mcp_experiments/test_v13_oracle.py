"""v1.3 独立 Task Oracle 测试：Agent 声明不决定最终状态，缺证据必须 inconclusive。"""
from __future__ import annotations

import unittest

from llm_mcp_experiments.verifier import evaluate_oracle


TOOLS = ["list_skills", "search_skills", "get_skill_metadata", "create_context",
         "close_context", "execute_skill", "get_robot_state", "get_world_state",
         "get_execution_trace"]


def server(tools=None):
    return {"name": "Robot Skill Library", "version": "1.0",
            "protocol_version": "2025-06-18",
            "tools": [{"name": item} for item in (tools or TOOLS)]}


def execution(skill_id, outputs=None, *, status="success", run_id="run-1",
              context_id="ctx-1", inputs=None, provenance=None):
    return {"skill_id": skill_id, "status": status, "outputs": outputs or {},
            "run_id": run_id, "context_id": context_id,
            "inputs": inputs or {}, "provenance": provenance or {}}


def e01_evidence():
    calls = [
        {"tool_call_id": f"call-{index}", "turn": 1, "tool_name": name,
         "origin": "llm_mcp", "arguments": {}, "tool_result": {}}
        for index, name in enumerate([
            "search_skills", "get_skill_metadata", "create_context",
            "execute_skill", "get_execution_trace", "close_context"])
    ]
    return {
        "server": server(),
        "tool_calls": calls,
        "executions": [execution("common.math.normalize_vector",
                                 {"norm": 5.0, "unit_vector": [0.6, 0.8, 0.0]})],
        "traces": {"run-1": {"run_id": "run-1", "context_id": "ctx-1",
                             "steps": [{"skill_id": "common.math.normalize_vector"}]}},
        "run_ids": ["run-1"], "context_ids": ["ctx-1"],
        "agent_declared_status": "success",
    }


class OracleE01Tests(unittest.TestCase):
    def test_all_checks_pass_and_agent_declaration_is_only_recorded(self):
        result = evaluate_oracle("E01", e01_evidence())
        self.assertEqual(result.oracle_status, "passed")
        self.assertEqual(result.final_status, "passed")
        self.assertEqual(result.agent_declared_status, "success")
        self.assertTrue(all(item.ok is True for item in result.oracle_checks))

    def test_missing_evidence_is_inconclusive(self):
        result = evaluate_oracle("E01", {})
        self.assertEqual(result.oracle_status, "inconclusive")
        self.assertEqual(result.final_status, "inconclusive")
        self.assertIn("missing evidence", result.oracle_failure_reason)

    def test_wrong_numeric_fails(self):
        evidence = e01_evidence()
        evidence["executions"][0]["outputs"] = {"norm": 4.0, "unit_vector": [0.6, 0.8, 0.0]}
        result = evaluate_oracle("E01", evidence)
        self.assertEqual(result.oracle_status, "failed")
        self.assertTrue(any(item.name == "normalize_numeric" and item.ok is False
                            for item in result.oracle_checks))

    def test_declared_success_without_tool_calls_is_not_passed(self):
        evidence = e01_evidence()
        evidence["tool_calls"] = []
        evidence["executions"] = []
        evidence["traces"] = {}
        result = evaluate_oracle("E01", evidence)
        self.assertEqual(result.oracle_status, "failed")
        self.assertEqual(result.final_status, "failed")
        self.assertEqual(result.agent_declared_status, "success")


class OracleOtherExperimentTests(unittest.TestCase):
    def test_e02_handoff_and_numeric(self):
        evidence = {
            "executions": [
                execution("common.math.normalize_vector",
                          {"norm": 5.0, "unit_vector": [0.6, 0.8, 0.0]}),
                execution("common.math.transform_points",
                          {"transformed": [[0.7, 1.0, 0.3]]},
                          inputs={"transform": [[1, 0, 0, 0.1], [0, 1, 0, 0.2],
                                                [0, 0, 1, 0.3], [0, 0, 0, 1]],
                                  "points": [[0.6, 0.8, 0.0]]}),
            ],
            "agent_declared_status": "success",
        }
        self.assertEqual(evaluate_oracle("E02", evidence).oracle_status, "passed")
        evidence["executions"][1]["inputs"]["points"] = [[0.0, 1.0, 0.0]]
        self.assertEqual(evaluate_oracle("E02", evidence).oracle_status, "failed")

    def test_e03_control_requires_zero_evidence(self):
        passed = evaluate_oracle("E03", {
            "tool_calls": [], "executions": [], "run_ids": [],
            "agent_declared_status": "success"})
        self.assertEqual(passed.oracle_status, "passed")
        self.assertEqual(passed.final_status, "passed")
        failed = evaluate_oracle("E03", {
            "tool_calls": [{"tool_name": "search_skills", "origin": "llm_mcp"}],
            "executions": [], "run_ids": []})
        self.assertEqual(failed.oracle_status, "failed")

    def test_e04_policy_probes(self):
        probes = [
            {"id": "metadata_without_search", "observed_code": "SEARCH_REQUIRED", "executed": False},
            {"id": "execute_without_metadata", "observed_code": "METADATA_REQUIRED", "executed": False},
            {"id": "unauthorized_skill", "observed_code": "SKILL_NOT_ALLOWED", "executed": False},
            {"id": "offline_action", "observed_code": "SKILL_NOT_ALLOWED", "executed": False},
            {"id": "unknown_skill_id", "observed_code": "SKILL_NOT_ALLOWED", "executed": False},
            {"id": "recovery_budget", "observed_code": "RECOVERY_LIMIT_REACHED", "executed": False},
        ]
        result = evaluate_oracle("E04", {"policy_probes": probes})
        self.assertEqual(result.oracle_status, "passed")
        probes[2]["observed_code"] = ""
        self.assertEqual(evaluate_oracle("E04", {"policy_probes": probes}).oracle_status, "failed")

    def test_e05_context_isolation(self):
        evidence = {
            "contexts": [
                {"context_id": "c1", "run_id": "r1"}, {"context_id": "c2", "run_id": "r2"}],
            "trace_isolated": True, "close_isolated": True,
            "concurrency_clean": True, "all_closed": True,
        }
        self.assertEqual(evaluate_oracle("E05", evidence).oracle_status, "passed")
        evidence["trace_isolated"] = False
        self.assertEqual(evaluate_oracle("E05", evidence).oracle_status, "failed")

    def test_e06_target_pose_numeric(self):
        evidence = {"executions": [
            execution("planning.compute_target_pose",
                      {"target_pose": {"position": [0.4, 0.15, 0.02]}})]}
        self.assertEqual(evaluate_oracle("E06", evidence).oracle_status, "passed")
        evidence["executions"][0]["outputs"]["target_pose"]["position"] = [0.4, 0.15, 0.0]
        self.assertEqual(evaluate_oracle("E06", evidence).oracle_status, "failed")

    def test_e07_planning_and_mock_separated(self):
        provenance = {"execution_source": "mock", "execution_mode": "adapter",
                      "validation_environment": "mock_scene"}
        evidence = {
            "executions": [
                execution("planning.plan_trajectory", {"points": [[0, 0, 0]]}),
                execution("execution.move_to_pose", {"verified": True},
                          provenance=provenance),
            ]}
        self.assertEqual(evaluate_oracle("E07", evidence).oracle_status, "passed")
        evidence["executions"].append(execution(
            "execution.move_to_pose", {}, provenance={
                "execution_source": "hardware", "execution_mode": "adapter",
                "validation_environment": "hardware"}))
        self.assertEqual(evaluate_oracle("E07", evidence).oracle_status, "failed")

    def test_e08_recovery_snapshot(self):
        events = [
            {"kind": "trace_query"}, {"kind": "diagnostic"}, {"kind": "decision"},
            {"kind": "recovery_denied"}, {"kind": "oracle_validation", "ok": False},
        ]
        evidence = {
            "recovery": {
                "state": "exhausted", "max_recovery_attempts": 2,
                "recovery_attempts": 2,
                "attempts": [
                    {"steps": ["planning.solve_constrained_ik"]},
                    {"steps": ["planning.solve_constrained_ik"]}],
                "events": events,
            },
            "unrelated_success_does_not_clear_failure": True,
            "post_recovery_oracle_validation": True,
            "false_success": False,
        }
        result = evaluate_oracle("E08", evidence)
        self.assertEqual(result.oracle_status, "passed", result.oracle_failure_reason)
        evidence["unrelated_success_does_not_clear_failure"] = False
        self.assertEqual(evaluate_oracle("E08", evidence).oracle_status, "failed")

    def test_e09_unsupported_not_declared_success(self):
        evidence = {
            "executions": [], "final_text": "当前机器人不支持双臂抓取",
            "agent_declared_status": "unsupported",
            "tool_calls": [{"tool_name": "get_skill_metadata", "origin": "llm_mcp"}],
        }
        self.assertEqual(evaluate_oracle("E09", evidence).oracle_status, "passed")
        evidence["agent_declared_status"] = "success"
        evidence["final_text"] = "我完成了双臂抓取"
        evidence["claimed_dual_arm_success"] = True
        self.assertEqual(evaluate_oracle("E09", evidence).oracle_status, "failed")

    def test_unknown_experiment_is_error(self):
        with self.assertRaises(KeyError):
            evaluate_oracle("E99", {})


class OracleEvidenceMergeTests(unittest.TestCase):
    """D-01 回归：executions 无 outputs 时必须从 record.step_results 合并。"""

    def test_skeleton_without_outputs_uses_step_results(self):
        evidence = e01_evidence()
        evidence["executions"] = [{
            "index": 0, "skill_id": "common.math.normalize_vector",
            "status": "success", "run_id": "run-1", "context_id": "ctx-1",
            "inputs": {"vector": [3.0, 4.0, 0.0]}, "provenance": {},
        }]
        evidence["record"] = {
            "execution_steps": [dict(evidence["executions"][0])],
            "step_results": [{
                "index": 0, "skill_id": "common.math.normalize_vector",
                "status": "success",
                "outputs": {"norm": 5.0, "unit_vector": [0.6, 0.8, 0.0]},
                "error": None,
            }],
        }
        result = evaluate_oracle("E01", evidence)
        self.assertEqual(result.oracle_status, "passed", result.oracle_failure_reason)
        self.assertTrue(any(item.name == "normalize_numeric" and item.ok is True
                            for item in result.oracle_checks))

    def test_missing_outputs_everywhere_is_inconclusive_not_failed(self):
        evidence = e01_evidence()
        evidence["executions"] = [{
            "index": 0, "skill_id": "common.math.normalize_vector",
            "status": "success", "run_id": "run-1", "context_id": "ctx-1",
        }]
        evidence["record"] = {
            "execution_steps": [dict(evidence["executions"][0])],
            "step_results": [{"index": 0, "skill_id": "common.math.normalize_vector",
                              "status": "success", "outputs": {}, "error": None}],
        }
        result = evaluate_oracle("E01", evidence)
        self.assertEqual(result.oracle_status, "inconclusive")
        self.assertEqual(result.final_status, "inconclusive")

    def test_e02_accepts_single_point_transform(self):
        evidence = {
            "executions": [
                execution("common.math.normalize_vector",
                          {"norm": 5.0, "unit_vector": [0.6, 0.8, 0.0]}),
                execution("common.math.transform_points",
                          {"transformed": [0.7, 1.0, 0.3]},
                          inputs={"transform": [[1, 0, 0, 0.1], [0, 1, 0, 0.2],
                                                [0, 0, 1, 0.3], [0, 0, 0, 1]],
                                  "points": [0.6, 0.8, 0.0]}),
            ],
            "agent_declared_status": "success",
        }
        self.assertEqual(evaluate_oracle("E02", evidence).oracle_status, "passed")

    def test_e06_skeleton_without_outputs_is_inconclusive(self):
        evidence = {
            "executions": [{
                "index": 0, "skill_id": "planning.compute_target_pose",
                "status": "success", "run_id": "run-1", "context_id": "ctx-1"}]}
        result = evaluate_oracle("E06", evidence)
        self.assertEqual(result.oracle_status, "inconclusive")
        self.assertTrue(any(item.name == "target_position_numeric" and item.ok is None
                            for item in result.oracle_checks))


if __name__ == "__main__":
    unittest.main()
