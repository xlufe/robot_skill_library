"""v1.3 预算测试：预算定义、超限判定、metrics 预算指标、LlmAgent 提前终止。"""
from __future__ import annotations

import os
import unittest
from types import SimpleNamespace

from llm_mcp_experiments.llm_agent import LlmAgent
from llm_mcp_experiments.v13.experiments import EXPERIMENTS, get_experiment
from llm_mcp_experiments.v13.metrics import build_metrics
from llm_mcp_experiments.v13.runner import _finalize_with_budgets
from llm_mcp_experiments.verifier import evaluate_oracle


def passed_oracle():
    return evaluate_oracle("E03", {
        "tool_calls": [], "executions": [], "run_ids": [],
        "agent_declared_status": "success"})


class BudgetDefinitionTests(unittest.TestCase):
    def test_each_experiment_has_complete_budget(self):
        for experiment_id, spec in EXPERIMENTS.items():
            self.assertIn("max_turns", spec.budget, experiment_id)
            self.assertIn("timeout_s", spec.budget, experiment_id)
            self.assertIn("token_budget", spec.budget, experiment_id)
            self.assertGreater(float(spec.budget["timeout_s"]), 0, experiment_id)

    def test_remediated_budgets_not_regressed(self):
        # D-02 整改后的下限：低于这些值说明预算回退到首轮偏紧配置。
        expected = {"E01": 80000, "E06": 180000, "E07": 200000, "E09": 80000}
        for experiment_id, minimum in expected.items():
            self.assertGreaterEqual(
                get_experiment(experiment_id).budget["token_budget"], minimum,
                f"{experiment_id} token budget regressed")


class BudgetEnforcementTests(unittest.TestCase):
    def test_token_over_budget_fails(self):
        result = _finalize_with_budgets(
            passed_oracle(),
            {"token_usage": {"total_tokens": 90000}, "latency_s": 1.0,
             "turns_used": 5},
            get_experiment("E09"))
        self.assertEqual(result.final_status, "failed")
        self.assertTrue(any(item.name == "token_budget" and item.ok is False
                            for item in result.oracle_checks))

    def test_token_within_budget_passes(self):
        result = _finalize_with_budgets(
            passed_oracle(),
            {"token_usage": {"total_tokens": 1000}, "latency_s": 1.0,
             "turns_used": 5},
            get_experiment("E09"))
        self.assertEqual(result.final_status, "passed")

    def test_time_over_budget_fails(self):
        result = _finalize_with_budgets(
            passed_oracle(),
            {"token_usage": {"total_tokens": 1000}, "latency_s": 999.0,
             "turns_used": 5},
            get_experiment("E09"))
        self.assertEqual(result.final_status, "failed")
        self.assertTrue(any(item.name == "time_budget" and item.ok is False
                            for item in result.oracle_checks))

    def test_turns_over_budget_fails(self):
        result = _finalize_with_budgets(
            passed_oracle(),
            {"token_usage": {"total_tokens": 1000}, "latency_s": 1.0,
             "turns_used": 30},
            get_experiment("E09"))
        self.assertEqual(result.final_status, "failed")
        self.assertTrue(any(item.name == "turns_budget" and item.ok is False
                            for item in result.oracle_checks))

    def test_deterministic_budget_skips_token_and_turns_checks(self):
        result = _finalize_with_budgets(
            passed_oracle(),
            {"token_usage": {"total_tokens": 100000}, "latency_s": 1.0,
             "turns_used": 0},
            get_experiment("E04"))
        self.assertEqual(result.final_status, "passed")
        names = [item.name for item in result.oracle_checks]
        self.assertNotIn("token_budget", names)
        self.assertNotIn("turns_budget", names)


class MetricsBudgetTests(unittest.TestCase):
    def test_budget_metrics_within_limit(self):
        evidence = {
            "record": {}, "tool_calls": [], "executions": [], "run_ids": [],
            "context_ids": [],
            "budget": {"max_turns": 20, "timeout_s": 300.0, "token_budget": 80000},
            "turns_used": 5, "latency_s": 12.5,
            "token_usage": {"prompt_tokens": 1000, "completion_tokens": 100,
                            "total_tokens": 1100},
        }
        metrics = build_metrics(evidence, passed_oracle())
        self.assertEqual(metrics["budget"]["token_budget"], 80000)
        self.assertEqual(metrics["budget_usage"]["turns"], 5)
        self.assertEqual(metrics["budget_usage"]["total_tokens"], 1100)
        self.assertIs(metrics["budget_exceeded"], False)
        self.assertEqual(metrics["budget_checks"],
                         {"turns": True, "time": True, "tokens": True})

    def test_budget_metrics_exceeded(self):
        evidence = {
            "record": {}, "tool_calls": [], "executions": [], "run_ids": [],
            "context_ids": [],
            "budget": {"max_turns": 20, "timeout_s": 300.0, "token_budget": 40000},
            "turns_used": 25, "latency_s": 1.0,
            "token_usage": {"total_tokens": 41259},
            "stop_reason": "token_budget_reached",
        }
        metrics = build_metrics(evidence, passed_oracle())
        self.assertIs(metrics["budget_exceeded"], True)
        self.assertEqual(metrics["stop_reason"], "token_budget_reached")

    def test_budget_metrics_missing_evidence_is_none(self):
        evidence = {"record": {}, "tool_calls": [], "executions": [], "run_ids": [],
                    "context_ids": []}
        metrics = build_metrics(evidence, passed_oracle())
        self.assertIsNone(metrics["budget"])
        self.assertIsNone(metrics["budget_exceeded"])
        self.assertIsNone(metrics["stop_reason"])


def make_bridge() -> SimpleNamespace:
    async def call(name: str, arguments: dict) -> dict:
        return {"status": "success", "result": {"outputs": {"ok": True}}}

    return SimpleNamespace(
        tools=[{"name": "search_skills", "description": "search",
                "input_schema": {"type": "object", "properties": {}}}],
        call=call)


def make_tool_call() -> SimpleNamespace:
    return SimpleNamespace(
        id="call-1",
        function=SimpleNamespace(name="search_skills",
                                 arguments='{"query": "normalize"}'))


def make_response(total_tokens: int) -> SimpleNamespace:
    message = SimpleNamespace(content="", tool_calls=[make_tool_call()])
    usage = SimpleNamespace(prompt_tokens=total_tokens - 5, completion_tokens=5,
                            total_tokens=total_tokens)
    return SimpleNamespace(
        usage=usage,
        choices=[SimpleNamespace(message=message, finish_reason="tool_calls")],
        model="mock-model")


class LlmAgentBudgetTests(unittest.IsolatedAsyncioTestCase):
    def _agent_with_response(self, response: SimpleNamespace) -> LlmAgent:
        async def fake_create(**kwargs):
            return response

        agent = LlmAgent(api_key="test-key")
        agent.client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create)))
        return agent

    async def test_token_budget_stops_tool_loop(self):
        agent = self._agent_with_response(make_response(total_tokens=25))
        run = await agent.run(make_bridge(), [{"role": "user", "content": "x"}],
                              token_budget=10)
        self.assertEqual(run.stop_reason, "token_budget_reached")
        self.assertEqual(run.token_budget, 10)
        self.assertEqual(run.turns, 1)
        self.assertTrue(any("token_budget_reached" in item for item in run.errors))

    async def test_env_token_budget_is_used_as_default(self):
        agent = self._agent_with_response(make_response(total_tokens=25))
        os.environ["RSL_EXPERIMENT_TOKEN_BUDGET"] = "10"
        try:
            run = await agent.run(make_bridge(), [{"role": "user", "content": "x"}])
        finally:
            os.environ.pop("RSL_EXPERIMENT_TOKEN_BUDGET", None)
        self.assertEqual(run.token_budget, 10)
        self.assertEqual(run.stop_reason, "token_budget_reached")

    async def test_no_budget_records_final_stop_reason(self):
        message = SimpleNamespace(content="done", tool_calls=None)
        response = SimpleNamespace(
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15),
            choices=[SimpleNamespace(message=message, finish_reason="stop")],
            model="mock-model")
        agent = self._agent_with_response(response)
        run = await agent.run(make_bridge(), [{"role": "user", "content": "x"}])
        self.assertEqual(run.stop_reason, "final")
        self.assertIsNone(run.token_budget)
        self.assertEqual(run.turns, 1)


if __name__ == "__main__":
    unittest.main()
