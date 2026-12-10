"""v1.3 命名、JSON Schema、manifest 一致性与计划模式测试。"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import jsonschema

from llm_mcp_experiments.v13 import naming
from llm_mcp_experiments.v13.experiments import EXPERIMENTS
from llm_mcp_experiments.v13.naming import (
    artifact_paths, canonical_stem, ensure_new_artifacts, existing_run_numbers,
    filename, next_run_number, parse_filename, validate_run_paths,
)
from llm_mcp_experiments.v13.runner import plan_payload

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCHEMA_PATH = PROJECT_ROOT / "llm_mcp_experiments" / "v13" / "schema" / "v1.3_experiment.schema.json"


def sample_record() -> dict:
    metric_keys = [
        "mcp_connection", "tool_discovery", "skill_discovery", "metadata_coverage",
        "mcp_invocation", "execution_success", "numeric_correctness",
        "handoff_correctness", "task_oracle_accuracy", "policy_violation",
        "recovery_accuracy", "context_isolation", "provenance_validity",
        "latency_s", "token_usage", "cost",
    ]
    metrics = {
        "mcp_connection": True, "tool_discovery": 9, "skill_discovery": 1,
        "metadata_coverage": 1.0, "mcp_invocation": 0,
        "execution_success": {"executed": 0, "success": 0, "rate": None},
        "numeric_correctness": None, "handoff_correctness": None,
        "task_oracle_accuracy": 1.0, "policy_violation": 0,
        "recovery_accuracy": None, "context_isolation": None,
        "provenance_validity": True, "latency_s": 0.1,
        "token_usage": {}, "cost": {"currency": "USD", "estimated_cost": None},
    }
    assert set(metric_keys) <= set(metrics)
    return {
        "schema_version": "1.3",
        "experiment_id": "E04",
        "experiment_name": "mcp_policy_constraints",
        "task_id": "E04_mcp_policy_constraints",
        "run_number": 1,
        "date": "20261210",
        "started_at": "2026-12-10T00:00:00Z",
        "finished_at": "2026-12-10T00:00:01Z",
        "mode": "offline",
        "environment": {
            "version": "v1.3", "execution_mode": "offline",
            "validation_environment": "offline",
        },
        "llm": {},
        "server": {"name": "Robot Skill Library", "version": "1.0",
                   "protocol_version": "2025-06-18", "tools": []},
        "agent_declared_status": "",
        "oracle_status": "passed",
        "oracle_checks": [{"name": "x", "ok": True, "required": True}],
        "oracle_failure_reason": "",
        "final_status": "passed",
        "metrics": metrics,
        "tool_calls": [{
            "tool_call_id": "call-1", "turn": 1, "tool_name": "search_skills",
            "arguments": {}, "tool_result": {}, "is_error": False,
            "duration_s": 0.01, "context_id": "ctx-1", "run_id": None,
            "origin": "llm_mcp",
        }],
        "executions": [],
        "context_ids": ["ctx-1"],
        "run_ids": [],
        "provenance": {"execution_source": "computation",
                       "execution_mode": "offline",
                       "validation_environment": "offline"},
    }


class NamingTests(unittest.TestCase):
    def test_canonical_name_and_parse(self):
        stem = canonical_stem(date="20261210", experiment_id="E01",
                              experiment_name="mcp_connectivity", run_number=2)
        self.assertEqual(stem, "v1.3_20261210_E01_mcp_connectivity_run02")
        self.assertEqual(filename(date="20261210", experiment_id="E01",
                                  experiment_name="mcp_connectivity",
                                  run_number=2, ext="jsonl"),
                         "v1.3_20261210_E01_mcp_connectivity_run02.jsonl")
        parsed = parse_filename("v1.3_20261210_E01_mcp_connectivity_run02.env.json")
        self.assertEqual(parsed["ext"], "env.json")
        self.assertEqual(parsed["run_number"], 2)
        self.assertEqual(parsed["experiment_id"], "E01")
        self.assertEqual(parsed["date"], "20261210")

    def test_invalid_names_and_dates_rejected(self):
        with self.assertRaises(ValueError):
            parse_filename("bad_name.json")
        with self.assertRaises(ValueError):
            naming.validate_date("20261332")
        with self.assertRaises(ValueError):
            naming.validate_experiment_name("Bad Name")
        with self.assertRaises(ValueError):
            canonical_stem(date="20261210", experiment_id="E1",
                           experiment_name="x", run_number=1)

    def test_run_number_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = artifact_paths(root, date="20261210", experiment_id="E02",
                                   experiment_name="multi_skill_composition", run_number=1)
            self.assertEqual(paths["json"].name,
                             "v1.3_20261210_E02_multi_skill_composition_run01.json")
            paths["json"].parent.mkdir(parents=True, exist_ok=True)
            paths["json"].write_text("{}", encoding="utf-8")
            self.assertEqual(existing_run_numbers(root, experiment_id="E02",
                                                  experiment_name="multi_skill_composition"), [1])
            self.assertEqual(next_run_number(root, experiment_id="E02",
                                             experiment_name="multi_skill_composition"), 2)
            with self.assertRaises(FileExistsError):
                ensure_new_artifacts(paths)
            self.assertEqual(validate_run_paths(
                paths, experiment_id="E02",
                experiment_name="multi_skill_composition", date="20261210",
                run_number=1), [])


class PlanAndSchemaTests(unittest.TestCase):
    def test_plan_does_not_create_files(self):
        payload = plan_payload()
        self.assertFalse(payload["executed"])
        self.assertEqual(payload["status"], "planned")
        self.assertEqual(len(payload["experiments"]), 9)
        names = [item["experiment_id"] for item in payload["experiments"]]
        self.assertEqual(names, [f"E{index:02d}" for index in range(1, 10)])

    def test_schema_validates_sample(self):
        schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
        jsonschema.validate(sample_record(), schema)
        broken = sample_record()
        del broken["tool_calls"][0]["tool_call_id"]
        with self.assertRaises(jsonschema.ValidationError):
            jsonschema.validate(broken, schema)

    def test_manifest_v13_consistency(self):
        manifest = json.loads((PROJECT_ROOT / "examples" / "experiments" /
                               "manifest.json").read_text(encoding="utf-8"))
        versions = {item["version"]: item for item in manifest["versions"]}
        self.assertIn("v1.3", versions)
        entries = versions["v1.3"]["experiments"]
        self.assertEqual([item["experiment_id"] for item in entries],
                         [f"E{index:02d}" for index in range(1, 10)])
        for entry in entries:
            spec = EXPERIMENTS[entry["experiment_id"]]
            self.assertEqual(entry["experiment_name"], spec.name)
            self.assertIn(spec.name, entry["canonical_name"])
            self.assertIn("v1.3_YYYYMMDD_", entry["canonical_name"])
            if versions["v1.3"]["version_status"] == "planned":
                self.assertEqual(entry["raw_records"], [])

    def test_every_experiment_has_expected_results_and_budget(self):
        for experiment_id, spec in EXPERIMENTS.items():
            self.assertTrue(spec.expected_results, experiment_id)
            self.assertIn("max_turns", spec.budget)
            self.assertIn("timeout_s", spec.budget)
            self.assertIn("token_budget", spec.budget)
            self.assertGreaterEqual(spec.repetitions, 1)


if __name__ == "__main__":
    unittest.main()
