"""v1.3 确定性实验端到端测试：不依赖真实 LLM，结果写入临时目录后清理。

运行 E04/E05/E08 的确定性路径，检查命名、JSON Schema、Oracle/最终状态、
MCP 工具轨迹与 provenance/恢复证据。正式实验结果目录不会被创建。
"""
from __future__ import annotations

import asyncio
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import jsonschema

from llm_mcp_experiments.v13.experiments import get_experiment
from llm_mcp_experiments.v13.runner import ExperimentRunner, _environment

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCHEMA = json.loads((PROJECT_ROOT / "llm_mcp_experiments" / "v13" / "schema" /
                     "v1.3_experiment.schema.json").read_text(encoding="utf-8"))


class DeterministicRunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.output_root = Path(cls._tmp.name)
        cls.runner = ExperimentRunner(output_root=cls.output_root)
        cls.payloads = {
            key: asyncio.run(cls.runner.execute(key))
            for key in ("E04", "E05", "E08")
        }

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_artifacts_are_created_with_canonical_names(self):
        for key in ("E04", "E05", "E08"):
            payload = self.payloads[key]
            directory = (self.output_root / f"{key}_{payload['experiment_name']}")
            self.assertTrue(directory.is_dir())
            for ext in ("json", "jsonl", "log", "env.json"):
                path = directory / (f"v1.3_{payload['date']}_{key}_"
                                    f"{payload['experiment_name']}_run01.{ext}")
                self.assertTrue(path.is_file(), path)

    def test_payloads_validate_schema(self):
        for payload in self.payloads.values():
            jsonschema.validate(payload, SCHEMA)
            self.assertEqual(payload["final_status"], payload["oracle_status"])
            self.assertEqual(payload["schema_version"], "1.3")

    def test_tool_calls_have_full_audit_fields(self):
        required = {"tool_call_id", "turn", "tool_name", "arguments", "tool_result",
                    "is_error", "duration_s", "context_id", "run_id", "origin"}
        for payload in self.payloads.values():
            self.assertTrue(payload["tool_calls"])
            for call in payload["tool_calls"]:
                self.assertTrue(required <= set(call))
                self.assertIn(call["origin"], ("llm_mcp", "experiment_internal",
                                               "deterministic_harness"))
            text = json.dumps(payload, ensure_ascii=False)
            self.assertNotIn("sk-", text)

    def test_oracle_recovery_and_provenance(self):
        e04 = self.payloads["E04"]
        self.assertEqual(e04["oracle_status"], "passed")
        self.assertEqual(e04["metrics"]["policy_violation"], 0)
        e05 = self.payloads["E05"]
        self.assertEqual(e05["oracle_status"], "passed")
        self.assertTrue(e05["metrics"]["context_isolation"])
        e08 = self.payloads["E08"]
        self.assertEqual(e08["oracle_status"], "passed")
        self.assertEqual(e08["recovery"]["recovery_attempts"], 2)
        kinds = [item["kind"] for item in e08["recovery"]["events"]]
        self.assertIn("recovery_denied", kinds)
        self.assertIn("oracle_validation", kinds)
        self.assertIn("unrelated", kinds)

    def test_refuses_to_overwrite_existing_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            runner = ExperimentRunner(output_root=Path(tmp))
            first = asyncio.run(runner.execute("E05"))
            self.assertEqual(first["run_number"], 1)
            with self.assertRaises(FileExistsError):
                asyncio.run(runner.execute("E05", run_number=1))

    def test_budget_and_stop_reason_are_recorded(self):
        for key in ("E04", "E05", "E08"):
            payload = self.payloads[key]
            self.assertEqual(payload["budget"]["token_budget"], 0)
            self.assertIn("budget_usage", payload)
            self.assertIn("stop_reason", payload)
            self.assertIn("budget_exceeded", payload["metrics"])
            self.assertIn("budget_usage", payload["metrics"])

    def test_top_level_executions_carry_step_outputs(self):
        # D-01 回归：顶层 executions 必须与 agent.step_results 的 outputs 一致。
        for payload in self.payloads.values():
            step_outputs = {item.get("index"): (item.get("outputs") or {})
                            for item in (payload["agent"].get("step_results") or [])}
            for execution in payload.get("executions") or []:
                expected = step_outputs.get(execution.get("index"), {})
                self.assertEqual(execution.get("outputs") or {}, expected)
            self.assertEqual(payload["agent"]["execution_steps"],
                             payload["executions"])

    def test_decision_evidence_is_saved_for_replay(self):
        e04 = self.payloads["E04"]["evidence"]
        self.assertEqual(len(e04["policy_probes"]), 6)
        e05 = self.payloads["E05"]["evidence"]
        self.assertEqual(len(e05["contexts"]), 2)
        self.assertTrue(e05["context_isolation"])
        e08 = self.payloads["E08"]["evidence"]
        self.assertTrue(e08["unrelated_success_does_not_clear_failure"])
        self.assertTrue(e08["post_recovery_oracle_validation"])
        self.assertFalse(e08["false_success"])

    def test_environment_records_credential_status_without_secret(self):
        for payload in self.payloads.values():
            environment = payload["environment"]
            self.assertIn("live_llm_enabled", environment)
            self.assertIn("credential_loaded", environment)
            self.assertIn("credential_source", environment)
            self.assertNotIn("api_key_present", environment)
            self.assertNotIn("sk-", json.dumps(payload, ensure_ascii=False))

    def test_credential_source_is_recorded_without_secret(self):
        spec = get_experiment("E04")
        bridge = SimpleNamespace(server_info={})
        os.environ["DEEPSEEK_API_KEY"] = "sk-test-secret-value"
        try:
            environment = _environment(spec, bridge, credential_loaded=True)
        finally:
            os.environ.pop("DEEPSEEK_API_KEY", None)
        self.assertTrue(environment["credential_loaded"])
        self.assertEqual(environment["credential_source"], "environment")
        self.assertNotIn("sk-test-secret-value",
                         json.dumps(environment, ensure_ascii=False))

    def test_traces_are_saved(self):
        for payload in self.payloads.values():
            self.assertIsInstance(payload["traces"], dict)
        e05 = self.payloads["E05"]
        self.assertEqual(len(e05["traces"]), 2)


if __name__ == "__main__":
    unittest.main()
