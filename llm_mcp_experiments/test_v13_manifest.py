"""v1.3 实验档案一致性测试：manifest Schema、17 次运行索引与磁盘记录一致。"""
from __future__ import annotations

import json
import unittest
from pathlib import Path

import jsonschema

from llm_mcp_experiments.v13.experiments import EXPERIMENTS
from llm_mcp_experiments.v13.naming import parse_filename

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = PROJECT_ROOT / "examples" / "experiments" / "manifest.json"
SCHEMA_PATH = PROJECT_ROOT / "examples" / "experiments" / "manifest.schema.json"
RUNS_ROOT = PROJECT_ROOT / "llm_mcp_experiments" / "_runs" / "v1.3"


def load_manifest() -> dict:
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def v13_entry(manifest: dict) -> dict:
    return next(item for item in manifest["versions"] if item["version"] == "v1.3")


class ManifestSchemaTests(unittest.TestCase):
    def test_manifest_matches_schema(self):
        schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
        jsonschema.validate(load_manifest(), schema)

    def test_manifest_schema_is_unique(self):
        # manifest Schema 只允许存在于 examples/experiments/manifest.schema.json。
        self.assertTrue(SCHEMA_PATH.is_file())
        duplicates = sorted(
            path for path in (PROJECT_ROOT / "llm_mcp_experiments").rglob("manifest*.schema.json"))
        self.assertEqual(duplicates, [])

    def test_v13_status_and_experiment_templates(self):
        entry = v13_entry(load_manifest())
        self.assertIn(entry["version_status"],
                      ("in_progress", "completed", "completed_with_reservations"))
        self.assertEqual(entry["experiment_date"], "2026-12-10")
        self.assertEqual(
            [item["experiment_id"] for item in entry["experiments"]],
            [f"E{index:02d}" for index in range(1, 10)])
        for item in entry["experiments"]:
            spec = EXPERIMENTS[item["experiment_id"]]
            self.assertEqual(item["experiment_name"], spec.name)
            self.assertIn(spec.name, item["canonical_name"])
            self.assertIn("v1.3_YYYYMMDD_", item["canonical_name"])
            self.assertEqual(len(item["raw_records"]), spec.repetitions)


class ManifestRunsTests(unittest.TestCase):
    def setUp(self):
        self.manifest = load_manifest()
        self.entry = v13_entry(self.manifest)
        self.runs = self.entry["runs"]

    def test_runs_index_matches_disk(self):
        disk = sorted(
            path.resolve() for path in RUNS_ROOT.glob("*/*.json") if ".env." not in path.name)
        indexed = sorted((PROJECT_ROOT / run["json"]).resolve() for run in self.runs)
        self.assertEqual(set(indexed), set(disk))
        self.assertEqual(len(indexed), len(disk))

    def test_run_artifacts_exist_and_are_canonically_named(self):
        for run in self.runs:
            for key in ("json", "jsonl", "log", "environment"):
                path = PROJECT_ROOT / run[key]
                self.assertTrue(path.is_file(), path)
                parsed = parse_filename(path.name)
                self.assertEqual(parsed["experiment_id"], run["experiment_id"])
                self.assertEqual(parsed["run_number"], run["run_number"])
                self.assertEqual(parsed["date"], run["date"])

    def test_run_status_matches_record_files(self):
        for run in self.runs:
            payload = json.loads((PROJECT_ROOT / run["json"]).read_text(encoding="utf-8"))
            self.assertEqual(payload["experiment_id"], run["experiment_id"])
            self.assertEqual(payload["run_number"], run["run_number"])
            self.assertEqual(payload["oracle_status"], run["oracle_status"])
            self.assertEqual(payload["final_status"], run["final_status"])

    def test_registered_counts_match_plan(self):
        counts: dict[str, int] = {}
        for run in self.runs:
            counts[run["experiment_id"]] = counts.get(run["experiment_id"], 0) + 1
        for experiment_id, spec in EXPERIMENTS.items():
            self.assertEqual(counts.get(experiment_id, 0), spec.repetitions,
                             f"{experiment_id} run count mismatch")
        self.assertEqual(len(self.runs), sum(spec.repetitions for spec in EXPERIMENTS.values()))

    def test_records_contain_no_secret(self):
        for run in self.runs:
            text = (PROJECT_ROOT / run["json"]).read_text(encoding="utf-8")
            self.assertNotIn("sk-", text)

    def test_reports_are_registered(self):
        independent = self.entry.get("independent_report")
        remediation = self.entry.get("remediation_report") or self.manifest.get(
            "remediation_report")
        self.assertTrue(independent, "independent_report path missing")
        self.assertTrue(remediation, "remediation_report path missing")


if __name__ == "__main__":
    unittest.main()
