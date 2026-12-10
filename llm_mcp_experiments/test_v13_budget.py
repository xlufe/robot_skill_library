"""v1.3 预算测试：预算定义、超限判定、metrics 预算指标、LlmAgent 提前终止。"""
from __future__ import annotations

import copy
import json
import os
import unittest
from types import SimpleNamespace

from llm_mcp_experiments.llm_agent import (
    LlmAgent, MIN_COMPLETION_TOKENS, MIN_SAFETY_MARGIN_TOKENS,
    build_request_token_budget, compact_tool_result_for_llm,
    estimate_prompt_tokens,
)
from llm_mcp_experiments.v13.audit import MCPCallAuditor
from llm_mcp_experiments.v13.experiments import EXPERIMENTS, get_experiment
from llm_mcp_experiments.v13.metrics import build_metrics
from llm_mcp_experiments.v13.runner import _build_record, _finalize_with_budgets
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

    def test_missing_actual_token_usage_is_not_budget_compliant(self):
        result = _finalize_with_budgets(
            passed_oracle(),
            {"token_usage": {}, "latency_s": 1.0, "turns_used": 5},
            get_experiment("E09"))
        self.assertEqual(result.final_status, "inconclusive")
        token_check = next(item for item in result.oracle_checks
                           if item.name == "token_budget")
        self.assertIsNone(token_check.ok)
        self.assertIn("usage is missing", token_check.detail)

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
        self.assertEqual(metrics["budget_usage"]["prompt_tokens"], 1000)
        self.assertEqual(metrics["budget_usage"]["completion_tokens"], 100)
        self.assertEqual(metrics["budget_usage"]["actual_total_tokens"], 1100)
        self.assertIs(metrics["budget_exceeded"], False)
        self.assertEqual(metrics["budget_overrun_tokens"], 0)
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
        self.assertEqual(metrics["budget_overrun_tokens"], 1259)
        self.assertEqual(metrics["budget_usage"]["actual_total_tokens"], 41259)
        self.assertEqual(metrics["stop_reason"], "token_budget_reached")

    def test_budget_metrics_missing_evidence_is_none(self):
        evidence = {"record": {}, "tool_calls": [], "executions": [], "run_ids": [],
                    "context_ids": []}
        metrics = build_metrics(evidence, passed_oracle())
        self.assertIsNone(metrics["budget"])
        self.assertIsNone(metrics["budget_exceeded"])
        self.assertIsNone(metrics["stop_reason"])

    def test_missing_usage_cannot_be_overridden_by_explicit_false(self):
        evidence = {
            "record": {}, "tool_calls": [], "executions": [], "run_ids": [],
            "context_ids": [],
            "budget": {"max_turns": 20, "timeout_s": 300.0,
                       "token_budget": 80000},
            "turns_used": 1, "latency_s": 1.0,
            "token_usage": {"prompt_tokens": 100,
                            "completion_tokens": None,
                            "total_tokens": None},
            "budget_exceeded": False,
        }
        metrics = build_metrics(evidence, passed_oracle())
        self.assertIsNone(metrics["budget_checks"]["tokens"])
        self.assertIsNone(metrics["budget_exceeded"])
        self.assertIsNone(metrics["budget_overrun_tokens"])

    def test_runner_record_exposes_total_budget_fields(self):
        auditor = SimpleNamespace(llm_calls=lambda: [], internal_calls=lambda: [])
        bridge = SimpleNamespace(
            server_info={"name": "test", "version": "1", "protocol_version": "test"},
            tools=[])
        record = {
            "mode": "offline",
            "execution_steps": [],
            "step_results": [],
            "run_ids": [],
            "context_ids": [],
            "agent_declared_status": "unsupported",
            "final_text": "unsupported",
            "token_usage": {
                "prompt_tokens": 900,
                "completion_tokens": 100,
                "total_tokens": 1000,
            },
        }
        payload = _build_record(
            get_experiment("E09"), date="20261210", run_number=99,
            started_at="2026-12-10T00:00:00+00:00",
            finished_at="2026-12-10T00:00:01+00:00", mode="offline",
            bridge=bridge, auditor=auditor, record=record, traces={},
            evidence_extra={
                "latency_s": 1.0, "turns_used": 1,
                "token_usage": record["token_usage"], "stop_reason": "final",
                "budget_enforcement_mode": "estimated_preflight",
                "estimated_prompt_tokens": 700,
                "safety_margin_tokens": 4000,
                "budget_overrun_tokens": 0,
                "budget_exceeded": False,
                "token_estimation": {"provider": "deepseek"},
            },
            environment={},
        )
        self.assertEqual(payload["budget_enforcement_mode"],
                         "estimated_preflight")
        self.assertEqual(payload["estimated_prompt_tokens"], 700)
        self.assertEqual(payload["safety_margin_tokens"], 4000)
        self.assertEqual(payload["actual_total_tokens"], 1000)
        self.assertEqual(payload["budget_overrun_tokens"], 0)
        self.assertIs(payload["budget_exceeded"], False)
        self.assertEqual(payload["budget_usage"]["prompt_tokens"], 900)
        self.assertEqual(payload["budget_usage"]["completion_tokens"], 100)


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
        agent = self._agent_with_response(make_response(total_tokens=1200))
        run = await agent.run(make_bridge(), [{"role": "user", "content": "x"}],
                              token_budget=1000, max_turns=3)
        self.assertEqual(run.stop_reason, "token_budget_exceeded")
        self.assertEqual(run.token_budget, 1000)
        self.assertEqual(run.turns, 1)
        self.assertTrue(run.budget_exceeded)
        self.assertEqual(run.budget_overrun_tokens, 200)
        self.assertTrue(any("token_budget_exceeded" in item for item in run.errors))

    async def test_env_token_budget_is_used_as_default(self):
        agent = self._agent_with_response(make_response(total_tokens=1200))
        os.environ["RSL_EXPERIMENT_TOKEN_BUDGET"] = "1000"
        try:
            run = await agent.run(make_bridge(), [{"role": "user", "content": "x"}],
                                  max_turns=3)
        finally:
            os.environ.pop("RSL_EXPERIMENT_TOKEN_BUDGET", None)
        self.assertEqual(run.token_budget, 1000)
        self.assertEqual(run.stop_reason, "token_budget_exceeded")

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


class LlmAgentBudgetPrecheckTests(unittest.IsolatedAsyncioTestCase):
    """D-02 回归：请求前限流、耗尽后不得执行工具调用、并发预算互不污染。"""

    def _agent(self, response: SimpleNamespace, captured: list[dict]) -> LlmAgent:
        async def fake_create(**kwargs):
            captured.append(dict(kwargs))
            return response

        agent = LlmAgent(api_key="test-key")
        agent.client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create)))
        return agent

    async def test_max_tokens_reserves_prompt_and_safety_margin(self):
        captured: list[dict] = []
        agent = self._agent(make_response(total_tokens=25), captured)
        bridge = make_bridge()
        run = await agent.run(bridge, [{"role": "user", "content": "x"}],
                              token_budget=5000, max_turns=1)
        expected_safety = max(MIN_SAFETY_MARGIN_TOKENS, 250)
        expected_completion = (
            5000 - run.preflight_requests[0]["estimated_prompt_tokens"]
            - expected_safety)
        self.assertGreater(
            run.preflight_requests[0]["estimated_prompt_tokens"], 0)
        self.assertEqual(run.safety_margin_tokens, expected_safety)
        self.assertEqual(captured[0]["max_tokens"], expected_completion)
        self.assertLess(captured[0]["max_tokens"], 5000)
        self.assertEqual(run.requests[0]["estimated_prompt_tokens"],
                         run.preflight_requests[0]["estimated_prompt_tokens"])
        self.assertEqual(run.requests[0]["safety_margin_tokens"],
                         expected_safety)
        self.assertEqual(run.stop_reason, "max_turns_reached")

    async def test_budget_reached_does_not_execute_tool_calls(self):
        calls = {"n": 0}

        async def call(name, arguments):
            calls["n"] += 1
            return {"status": "success"}

        bridge = SimpleNamespace(
            tools=make_bridge().tools, call=call)
        agent = self._agent(make_response(total_tokens=5040), [])
        run = await agent.run(bridge, [{"role": "user", "content": "x"}],
                              token_budget=5000, max_turns=5)
        self.assertEqual(calls["n"], 0, "预算终止后不得继续执行工具调用")
        self.assertEqual(run.turns, 1)
        self.assertEqual(run.stop_reason, "token_budget_exceeded")
        self.assertTrue(run.budget_exceeded)
        self.assertEqual(run.budget_overrun_tokens, 40)

    async def test_zero_budget_stops_before_first_request(self):
        captured: list[dict] = []
        agent = self._agent(make_response(total_tokens=1), captured)
        run = await agent.run(make_bridge(), [{"role": "user", "content": "x"}],
                              token_budget=0)
        self.assertEqual(captured, [], "预算为 0 时不得发起 LLM 请求")
        self.assertEqual(run.stop_reason, "token_budget_reached")
        self.assertEqual(run.turns, 0)

    async def test_explicit_budget_does_not_mutate_global_env(self):
        os.environ.pop("RSL_EXPERIMENT_TOKEN_BUDGET", None)
        captured: list[dict] = []
        agent = self._agent(make_response(total_tokens=25), captured)
        run = await agent.run(make_bridge(), [{"role": "user", "content": "x"}],
                              token_budget=5000, max_turns=1)
        self.assertEqual(run.token_budget, 5000)
        self.assertNotIn("RSL_EXPERIMENT_TOKEN_BUDGET", os.environ)
        self.assertEqual(run.stop_reason, "max_turns_reached")

    async def test_explicit_budget_overrides_env(self):
        os.environ["RSL_EXPERIMENT_TOKEN_BUDGET"] = "5"
        try:
            captured: list[dict] = []
            agent = self._agent(make_response(total_tokens=25), captured)
            run = await agent.run(make_bridge(), [{"role": "user", "content": "x"}],
                                  token_budget=5000, max_turns=1)
            self.assertEqual(run.token_budget, 5000)
            self.assertEqual(os.environ["RSL_EXPERIMENT_TOKEN_BUDGET"], "5")
        finally:
            os.environ.pop("RSL_EXPERIMENT_TOKEN_BUDGET", None)

    async def test_concurrent_runs_keep_independent_budgets(self):
        import asyncio

        counts = {"a": 0, "b": 0}

        def bridge(name):
            async def call(tool, arguments):
                counts[name] += 1
                return {"status": "success"}
            return SimpleNamespace(tools=make_bridge().tools, call=call)

        agent_a = self._agent(make_response(total_tokens=25), [])
        agent_b = self._agent(make_response(total_tokens=25), [])
        run_a, run_b = await asyncio.gather(
            agent_a.run(bridge("a"), [{"role": "user", "content": "a"}],
                        token_budget=5000, max_turns=1),
            agent_b.run(bridge("b"), [{"role": "user", "content": "b"}],
                        token_budget=100, max_turns=5),
        )
        self.assertEqual(run_a.token_budget, 5000)
        self.assertEqual(run_b.token_budget, 100)
        self.assertEqual(counts["a"], 1)
        self.assertEqual(counts["b"], 0)
        self.assertNotIn("RSL_EXPERIMENT_TOKEN_BUDGET", os.environ)


class TokenPreflightTests(unittest.IsolatedAsyncioTestCase):
    def _agent(self, response: SimpleNamespace, captured: list[dict]) -> LlmAgent:
        async def fake_create(**kwargs):
            captured.append(dict(kwargs))
            return response

        agent = LlmAgent(api_key="test-key")
        agent.client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create)))
        return agent

    async def test_prompt_over_remaining_budget_does_not_send_request(self):
        captured: list[dict] = []
        agent = self._agent(make_response(total_tokens=1), captured)
        bridge = make_bridge()
        messages = [{"role": "user", "content": "x"}]
        prompt = estimate_prompt_tokens(
            messages, bridge.tools, model=agent.model)
        budget = prompt["estimated_prompt_tokens"] + MIN_SAFETY_MARGIN_TOKENS
        run = await agent.run(
            bridge, messages, token_budget=budget, max_turns=2)
        self.assertEqual(captured, [])
        self.assertEqual(run.turns, 0)
        self.assertEqual(run.stop_reason, "token_budget_preflight_insufficient")
        self.assertEqual(run.preflight_requests[0]["available_completion_tokens"], 0)

    def test_prompt_safety_and_completion_formula(self):
        prompt = {"estimated_prompt_tokens": 1200}
        plan = build_request_token_budget(
            5000, 800, prompt, max_completion_tokens=16384)
        self.assertEqual(plan["safety_margin_tokens"], 256)
        self.assertEqual(plan["available_completion_tokens"], 2744)
        self.assertEqual(plan["request_max_tokens"], 2744)
        self.assertTrue(plan["can_request"])

        too_small = build_request_token_budget(
            1500, 100, {"estimated_prompt_tokens": 1200},
            max_completion_tokens=16384)
        self.assertLess(
            too_small["available_completion_tokens"], MIN_COMPLETION_TOKENS)
        self.assertFalse(too_small["can_request"])

    def test_tokenizer_unavailable_uses_explicit_conservative_fallback(self):
        estimate = estimate_prompt_tokens(
            [{"role": "user", "content": "中文 JSON"}],
            make_bridge().tools, model="deepseek-flash",
            base_url="https://api.deepseek.com")
        self.assertFalse(estimate["reliable_tokenizer"])
        self.assertEqual(estimate["estimation_mode"], "estimated_preflight")
        self.assertEqual(estimate["provider"], "deepseek")
        self.assertGreater(estimate["estimated_prompt_tokens"], 0)

    async def test_usage_stats_equal_raw_api_usage(self):
        captured: list[dict] = []
        agent = self._agent(make_response(total_tokens=1200), captured)
        run = await agent.run(
            make_bridge(), [{"role": "user", "content": "x"}],
            token_budget=1000, max_turns=2)
        self.assertEqual(run.token_usage["prompt_tokens"], 1195)
        self.assertEqual(run.token_usage["completion_tokens"], 5)
        self.assertEqual(run.token_usage["total_tokens"], 1200)
        self.assertEqual(run.actual_total_tokens, 1200)
        self.assertEqual(run.budget_overrun_tokens, 200)
        self.assertEqual(run.requests[0]["total_tokens"], 1200)

    async def test_missing_provider_usage_stops_and_cannot_claim_compliance(self):
        calls = {"n": 0}

        async def call(name, arguments):
            calls["n"] += 1
            return {"status": "success"}

        bridge = SimpleNamespace(tools=make_bridge().tools, call=call)
        response = make_response(total_tokens=1)
        response.usage = None
        agent = self._agent(response, [])
        run = await agent.run(
            bridge, [{"role": "user", "content": "x"}],
            token_budget=5000, max_turns=3)
        self.assertEqual(calls["n"], 0)
        self.assertEqual(run.stop_reason, "token_usage_missing")
        self.assertIsNone(run.actual_total_tokens)
        self.assertIsNone(run.budget_exceeded)
        self.assertIsNone(run.token_usage["total_tokens"])


class ToolResultCompactionTests(unittest.TestCase):
    """工具结果压缩只作用于 LLM 对话，不修改原始证据。"""

    def raw_result(self):
        return {
            "run_id": "run-1", "context_id": "ctx-1",
            "result": {
                "skill_id": "common.math.transform_points",
                "status": "success",
                "outputs": {"transformed": [[float(i), 1.0, 2.0] for i in range(2000)]},
                "provenance": {"execution_source": "computation",
                               "execution_mode": "computation",
                               "observation_source": "none",
                               "validation_environment": "offline"},
                "verification": {"passed": True, "checks": {"shape": True}},
                "logs": ["x" * 5000],
            },
            "error": None,
        }

    def test_large_result_is_compacted(self):
        raw = self.raw_result()
        text = compact_tool_result_for_llm(raw)
        self.assertLess(len(text), len(json.dumps(raw, ensure_ascii=False)))
        payload = json.loads(text)
        self.assertEqual(payload["run_id"], "run-1")
        self.assertEqual(payload["context_id"], "ctx-1")
        self.assertEqual(payload["skill_id"], "common.math.transform_points")
        self.assertEqual(payload["status"], "success")
        self.assertEqual(payload["outputs"]["transformed"][0], [0.0, 1.0, 2.0])
        self.assertEqual(payload["provenance"]["validation_environment"], "offline")
        self.assertTrue(payload["verification"]["passed"])

    def test_compaction_does_not_mutate_raw_result(self):
        raw = self.raw_result()
        before = copy.deepcopy(raw)
        compact_tool_result_for_llm(raw)
        self.assertEqual(raw, before)

    def test_audit_keeps_full_raw_result(self):
        raw = self.raw_result()
        auditor = MCPCallAuditor()
        auditor.record_from_result(
            tool_call_id="call-1", turn=1, tool_name="execute_skill",
            arguments={"skill_id": "common.math.transform_points"},
            result=raw, is_error=False, duration_s=0.1)
        compact_tool_result_for_llm(raw)
        stored = auditor.calls[0].tool_result
        self.assertEqual(len(stored["result"]["outputs"]["transformed"]), 2000)
        self.assertEqual(stored, raw)

    def test_metadata_compaction_keeps_task_constraints(self):
        metadata = {
            "metadata_mode": "full", "skill_id": "planning.compute_target_pose",
            "inputs": {"object_pose": {"type_name": "Pose"}},
            "outputs": {"target_pose": {"type_name": "Pose"}},
            "scope": "只做几何变换", "unsupported_conditions": ["无效 Pose"],
            "success_criteria": ["有限位置"],
            "math_formula": "x" * 10000, "examples": [{"large": "x" * 10000}],
        }
        text = compact_tool_result_for_llm(metadata)
        payload = json.loads(text)
        self.assertEqual(payload["skill_id"], "planning.compute_target_pose")
        self.assertIn("inputs", payload)
        self.assertIn("unsupported_conditions", payload)
        self.assertNotIn("math_formula", payload)


class LlmAgentCompactionTests(unittest.IsolatedAsyncioTestCase):
    async def test_agent_uses_compacted_tool_message_and_keeps_raw(self):
        raw = ToolResultCompactionTests().raw_result()
        first = SimpleNamespace(
            usage=SimpleNamespace(prompt_tokens=100, completion_tokens=10,
                                  total_tokens=110),
            choices=[SimpleNamespace(message=SimpleNamespace(
                content="", tool_calls=[make_tool_call()]), finish_reason="tool_calls")],
            model="mock-model")
        final_message = SimpleNamespace(content="done", tool_calls=None)
        final = SimpleNamespace(
            usage=SimpleNamespace(prompt_tokens=100, completion_tokens=5,
                                  total_tokens=105),
            choices=[SimpleNamespace(message=final_message, finish_reason="stop")],
            model="mock-model")
        responses = [first, final]

        async def fake_create(**kwargs):
            return responses.pop(0)

        async def call(name, arguments):
            return raw

        agent = LlmAgent(api_key="test-key")
        agent.client = SimpleNamespace(chat=SimpleNamespace(
            completions=SimpleNamespace(create=fake_create)))
        bridge = SimpleNamespace(tools=make_bridge().tools, call=call)
        run = await agent.run(bridge, [{"role": "user", "content": "x"}])
        self.assertEqual(run.stop_reason, "final")
        self.assertEqual(run.tool_calls[0]["result"], raw)
        tool_messages = [m for m in run.messages if m.get("role") == "tool"]
        self.assertEqual(len(tool_messages), 1)
        self.assertLess(len(tool_messages[0]["content"]),
                        len(json.dumps(raw, ensure_ascii=False)))
        compacted = json.loads(tool_messages[0]["content"])
        self.assertEqual(compacted["run_id"], "run-1")
        self.assertEqual(compacted["context_id"], "ctx-1")

    async def test_compacted_output_can_be_used_for_next_skill(self):
        seen = []

        def response(tool_calls, content=""):
            return SimpleNamespace(
                usage=SimpleNamespace(prompt_tokens=10, completion_tokens=1,
                                      total_tokens=11),
                choices=[SimpleNamespace(message=SimpleNamespace(
                    content=content, tool_calls=tool_calls), finish_reason="tool_calls")],
                model="mock-model")

        async def call(name, arguments):
            seen.append((name, copy.deepcopy(arguments)))
            if name == "common.math.normalize_vector":
                return {"run_id": "r1", "context_id": "c1", "result": {
                    "skill_id": name, "status": "success",
                    "outputs": {"norm": 5.0, "unit_vector": [0.6, 0.8, 0.0]},
                    "provenance": {"execution_source": "computation",
                                   "validation_environment": "offline"}}}
            return {"run_id": "r2", "context_id": "c1", "result": {
                "skill_id": name, "status": "success",
                "outputs": {"transformed": [[0.7, 0.8, 0.0]]},
                "provenance": {"execution_source": "computation",
                               "validation_environment": "offline"}}}

        async def fake_create(**kwargs):
            messages = kwargs["messages"]
            if len([m for m in messages if m.get("role") == "tool"]) == 0:
                return response([SimpleNamespace(
                    id="call-1",
                    function=SimpleNamespace(
                        name="common.math.normalize_vector",
                        arguments=json.dumps({"vector": [3, 4, 0]})))])
            if len([m for m in messages if m.get("role") == "tool"]) == 1:
                tool_message = [m for m in messages if m.get("role") == "tool"][-1]
                unit = json.loads(tool_message["content"])["outputs"]["unit_vector"]
                return response([SimpleNamespace(
                    id="call-2",
                    function=SimpleNamespace(
                        name="common.math.transform_points",
                        arguments=json.dumps({
                            "transform": [[1, 0, 0, 0.1], [0, 1, 0, 0],
                                          [0, 0, 1, 0], [0, 0, 0, 1]],
                            "points": [unit]})))])
            final_message = SimpleNamespace(content="done", tool_calls=None)
            return SimpleNamespace(
                usage=SimpleNamespace(prompt_tokens=10, completion_tokens=1,
                                      total_tokens=11),
                choices=[SimpleNamespace(message=final_message, finish_reason="stop")],
                model="mock-model")

        agent = LlmAgent(api_key="test-key")
        agent.client = SimpleNamespace(chat=SimpleNamespace(
            completions=SimpleNamespace(create=fake_create)))
        bridge = SimpleNamespace(tools=make_bridge().tools, call=call)
        run = await agent.run(bridge, [{"role": "user", "content": "x"}])
        self.assertEqual(run.stop_reason, "final")
        self.assertEqual(seen[1][1]["points"], [[0.6, 0.8, 0.0]])
        self.assertEqual(run.tool_calls[1]["result"]["result"]["outputs"],
                         {"transformed": [[0.7, 0.8, 0.0]]})


if __name__ == "__main__":
    unittest.main()
