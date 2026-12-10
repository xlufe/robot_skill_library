"""v1.3 实验档案一致性测试：manifest Schema、33 次运行索引与磁盘记录一致。"""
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
        counts = {experiment_id: 0 for experiment_id in EXPERIMENTS}
        for run in entry["runs"]:
            counts[run["experiment_id"]] += 1
        for item in entry["experiments"]:
            spec = EXPERIMENTS[item["experiment_id"]]
            self.assertEqual(item["experiment_name"], spec.name)
            self.assertIn(spec.name, item["canonical_name"])
            self.assertIn("v1.3_YYYYMMDD_", item["canonical_name"])
            self.assertEqual(len(item["raw_records"]), counts[item["experiment_id"]])


class ManifestRunsTests(unittest.TestCase):
    def setUp(self):
        self.manifest = load_manifest()
        self.entry = v13_entry(self.manifest)
        self.runs = self.entry["runs"]

    def test_runs_index_matches_disk(self):
        disk = sorted(
            path.resolve() for path in RUNS_ROOT.rglob("*.json")
            if "test_reports" not in path.parts
            and not path.name.endswith((".env.json", "_env.json", "_oracle.json")))
        indexed = sorted((PROJECT_ROOT / run["json"]).resolve() for run in self.runs)
        self.assertEqual(set(indexed), set(disk))
        self.assertEqual(len(indexed), len(disk))
        self.assertEqual(len(self.runs), 34)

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
        expected = {"E01": 6, "E02": 6, "E03": 2, "E04": 2, "E05": 2,
                    "E06": 6, "E07": 4, "E08": 2, "E09": 4}
        for experiment_id, count in expected.items():
            self.assertEqual(counts.get(experiment_id, 0), count,
                             f"{experiment_id} run count mismatch")
        self.assertEqual(len(self.runs), sum(expected.values()))

    def test_acceptance_status_fields(self):
        entry = self.entry
        self.assertEqual(entry["acceptance_status"], "accepted")
        for experiment in entry["experiments"]:
            if experiment["experiment_id"] == "E07":
                self.assertEqual(experiment["status"], "passed")
                self.assertEqual(experiment["acceptance_status"], "accepted")
            else:
                self.assertEqual(experiment["status"], "passed")
                self.assertEqual(experiment["acceptance_status"], "accepted")
        for run in self.runs:
            self.assertIn(run["phase"], ("initial", "remediation", "final_acceptance"))
            self.assertIn(run["acceptance_status"],
                          ("accepted", "rejected", "pending", "superseded", "not_applicable"))
            self.assertIn(run["status"], ("passed", "failed", "inconclusive"))

    def test_e07_run03_failed_and_rejected(self):
        e07 = {run["run_number"]: run for run in self.runs
               if run["experiment_id"] == "E07"}
        self.assertEqual(sorted(e07), [1, 2, 3, 4])
        self.assertEqual(e07[3]["status"], "failed")
        self.assertEqual(e07[3]["oracle_status"], "failed")
        self.assertEqual(e07[3]["acceptance_status"], "rejected")
        self.assertEqual(e07[3]["phase"], "final_acceptance")
        self.assertTrue((PROJECT_ROOT / e07[3]["oracle"]).is_file())

    def test_e07_run04_passed_and_accepted(self):
        run04 = next(run for run in self.runs
                     if run["experiment_id"] == "E07" and run["run_number"] == 4)
        self.assertEqual(run04["status"], "passed")
        self.assertEqual(run04["oracle_status"], "passed")
        self.assertEqual(run04["final_status"], "passed")
        self.assertEqual(run04["acceptance_status"], "accepted")
        self.assertEqual(run04["phase"], "final_acceptance")
        for key in ("json", "jsonl", "log", "environment", "oracle"):
            self.assertTrue((PROJECT_ROOT / run04[key]).is_file(), key)

    def test_e07_run02_original_record_unchanged(self):
        import hashlib
        e07_run02 = next(run for run in self.runs
                         if run["experiment_id"] == "E07" and run["run_number"] == 2)
        payload = json.loads((PROJECT_ROOT / e07_run02["json"]).read_text(encoding="utf-8"))
        self.assertEqual(payload["oracle_status"], "passed")
        self.assertEqual(payload["final_status"], "passed")
        digest = hashlib.sha256((PROJECT_ROOT / e07_run02["json"]).read_bytes()).hexdigest()
        self.assertEqual(
            digest,
            "eabaea2b86c09b52ad3df06f6e2b57d2ac8e1a78dfb564901595d97c5db22280")

    def test_run_numbers_are_unique_and_not_reused(self):
        pairs = [(run["experiment_id"], run["run_number"]) for run in self.runs]
        self.assertEqual(len(pairs), len(set(pairs)))
        for experiment_id in {pair[0] for pair in pairs}:
            numbers = sorted(n for eid, n in pairs if eid == experiment_id)
            self.assertEqual(numbers, list(range(1, len(numbers) + 1)))

    def test_no_simulation_or_hardware_claims(self):
        for run in self.runs:
            payload = json.loads((PROJECT_ROOT / run["json"]).read_text(encoding="utf-8"))
            self.assertIn(payload.get("mode"), ("offline", "mock"))
            environment = payload.get("environment") or {}
            self.assertTrue(environment.get("no_mujoco"))
            self.assertTrue(environment.get("no_real_hardware"))
            self.assertNotEqual(environment.get("execution_mode"), "hardware")
            for item in payload.get("provenance") or []:
                provenance = item.get("provenance") if isinstance(item, dict) else {}
                if not isinstance(provenance, dict):
                    provenance = {}
                source = provenance.get("execution_source")
                self.assertNotIn(source, ("hardware", "simulation"))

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
