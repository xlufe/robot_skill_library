"""v1.3 Provenance 校验测试。"""
from __future__ import annotations

import unittest

from llm_mcp_experiments.v13.provenance import (
    validate_action_steps, validate_provenance, validate_record,
)


def provenance(**overrides):
    payload = {
        "execution_source": "mock",
        "execution_mode": "adapter",
        "validation_environment": "mock_scene",
        "run_id": "run-1",
        "context_id": "ctx-1",
    }
    payload.update(overrides)
    return payload


class ProvenanceTests(unittest.TestCase):
    def test_valid_mock_provenance(self):
        self.assertEqual(validate_provenance(provenance()), [])

    def test_missing_required_fields_rejected(self):
        problems = validate_provenance({"execution_source": "mock"})
        self.assertTrue(any("validation_environment" in item for item in problems))
        self.assertTrue(any("run_id" in item for item in problems))
        self.assertTrue(any("context_id" in item for item in problems))

    def test_source_environment_mismatch(self):
        problems = validate_provenance(provenance(
            execution_source="hardware", validation_environment="mock_scene"))
        self.assertTrue(any("does not match" in item for item in problems))
        problems = validate_provenance(provenance(
            execution_source="computation", validation_environment="mock_scene"))
        self.assertTrue(any("does not match" in item for item in problems))

    def test_unknown_source_rejected(self):
        problems = validate_provenance(provenance(execution_source="simulated"))
        self.assertTrue(any("unknown execution_source" in item for item in problems))

    def test_action_step_requires_refs_and_valid_source(self):
        steps = [{"skill_id": "execution.move_to_pose", "run_id": None, "context_id": None,
                  "provenance": {"execution_source": "mock", "execution_mode": "adapter",
                                 "validation_environment": "mock_scene"}}]
        problems = validate_action_steps(steps, mode="mock")
        self.assertTrue(any("run_id" in item for item in problems))
        self.assertTrue(any("context_id" in item for item in problems))

    def test_offline_mock_action_rejected(self):
        steps = [{"skill_id": "execution.move_to_pose", "run_id": "r", "context_id": "c",
                  "provenance": provenance()}]
        problems = validate_action_steps(steps, mode="offline")
        self.assertTrue(any("offline mode" in item for item in problems))

    def test_computation_step_does_not_require_action_provenance(self):
        steps = [{"skill_id": "common.math.normalize_vector", "status": "success",
                  "provenance": {}}]
        self.assertEqual(validate_action_steps(steps, mode="offline"), [])

    def test_validate_record_reads_execution_steps(self):
        record = {
            "mode": "mock",
            "execution_steps": [
                {"skill_id": "execution.grasp", "run_id": "r", "context_id": "c",
                 "provenance": provenance(execution_source="hardware",
                                          validation_environment="hardware")},
            ],
        }
        problems = validate_record(record)
        self.assertTrue(problems)


if __name__ == "__main__":
    unittest.main()
