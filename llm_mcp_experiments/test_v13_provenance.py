"""v1.3 Provenance 校验测试。"""
from __future__ import annotations

import unittest

from core import RobotModel
from llm_mcp_experiments.task_agent import TaskRecord
from core.exceptions import ConfigurationError
from llm_mcp_experiments.v13.provenance import (
    validate_action_steps, validate_provenance, validate_record,
)
from runtime import MockRobotAdapter, SkillContext, SkillExecutor, SkillRegistry
from skills import ALL_SKILL_CLASSES
from skills.perception.skills import build_mock_world_state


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

    def test_computation_provenance_uses_offline(self):
        computation = provenance(
            execution_source="computation",
            execution_mode="computation",
            validation_environment="offline",
            observation_source="none",
        )
        self.assertEqual(validate_provenance(computation), [])

    def test_computation_can_preserve_mock_observation_source(self):
        computation = provenance(
            execution_source="computation",
            execution_mode="computation",
            validation_environment="offline",
            observation_source="mock",
            adapter_source="mock",
        )
        self.assertEqual(validate_provenance(computation), [])
        self.assertEqual(computation["observation_source"], "mock")
        self.assertEqual(computation["execution_source"], "computation")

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

    def test_get_scene_state_accepts_computation_with_mock_observation(self):
        steps = [{
            "skill_id": "perception.get_scene_state",
            "run_id": "run-1",
            "context_id": "ctx-1",
            "provenance": provenance(
                execution_source="computation",
                execution_mode="computation",
                validation_environment="offline",
                observation_source="mock",
                adapter_source="mock",
            ),
        }]
        self.assertEqual(validate_action_steps(steps, mode="mock"), [])

    def test_get_scene_state_rejects_wrong_environment(self):
        steps = [{
            "skill_id": "perception.get_scene_state",
            "run_id": "run-1",
            "context_id": "ctx-1",
            "provenance": provenance(
                execution_source="computation",
                execution_mode="computation",
                validation_environment="computation",
                observation_source="mock",
            ),
        }]
        problems = validate_action_steps(steps, mode="mock")
        self.assertTrue(any("does not match execution_source" in item
                            for item in problems))

    def test_execution_provenance_validation_still_requires_refs(self):
        steps = [{
            "skill_id": "execution.move_to_pose",
            "run_id": None,
            "context_id": None,
            "provenance": provenance(run_id=None, context_id=None),
        }]
        problems = validate_action_steps(steps, mode="mock")
        self.assertTrue(any("run_id" in item for item in problems))
        self.assertTrue(any("context_id" in item for item in problems))

    def test_simulation_and_hardware_are_not_mapped_to_offline(self):
        for source in ("simulation", "hardware"):
            problems = validate_provenance(provenance(
                execution_source=source,
                validation_environment="offline",
            ))
            self.assertTrue(any("does not match execution_source" in item
                                for item in problems), source)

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


class _Adapter:
    """仅用于 Provenance 分支测试的最小适配器。"""

    def __init__(self, source: str, model: RobotModel):
        self.source = source
        self.robot_model = model


class SkillContextProvenanceTests(unittest.TestCase):
    """真实 SkillContext.provenance() 回归，不使用人工构造的 Provenance 字典。"""

    def setUp(self):
        self.model = RobotModel.create_planar_arm()

    def context(self, source: str = "mock"):
        adapter = _Adapter(source, self.model)
        return SkillContext(robot_adapter=adapter, robot_model=self.model,
                            source=source)

    def test_computation_context_returns_offline(self):
        provenance = self.context("mock").provenance().to_dict()
        self.assertEqual(provenance["execution_source"], "computation")
        self.assertEqual(provenance["execution_mode"], "computation")
        self.assertEqual(provenance["validation_environment"], "offline")

    def test_mock_observation_keeps_computation_execution(self):
        provenance = self.context("mock").provenance(
            outputs={"source": "mock"}).to_dict()
        self.assertEqual(provenance["execution_source"], "computation")
        self.assertEqual(provenance["observation_source"], "mock")
        self.assertEqual(provenance["adapter_source"], "mock")
        self.assertEqual(provenance["validation_environment"], "offline")
        self.assertEqual(validate_provenance(
            provenance, run_id="r", context_id="c"), [])

    def test_task_state_simulation_remains_mock(self):
        context = self.context("mock")
        context.task_simulator = object()
        provenance = context.provenance(
            outputs={"execution_mode": "task_state_simulation", "source": "mock"}
        ).to_dict()
        self.assertEqual(provenance["execution_source"], "mock")
        self.assertEqual(provenance["execution_mode"], "task_state_simulation")
        self.assertEqual(provenance["validation_environment"], "task_state_simulation")

    def test_controller_mock_uses_mock_scene(self):
        metadata = type("M", (), {"implementation_type": "controller"})()
        provenance = self.context("mock").provenance(metadata).to_dict()
        self.assertEqual(provenance["execution_source"], "mock")
        self.assertEqual(provenance["execution_mode"], "adapter")
        self.assertEqual(provenance["validation_environment"], "mock_scene")

    def test_controller_simulation_uses_simulation(self):
        metadata = type("M", (), {"implementation_type": "controller"})()
        provenance = self.context("simulation").provenance(metadata).to_dict()
        self.assertEqual(provenance["execution_source"], "simulation")
        self.assertEqual(provenance["validation_environment"], "simulation")

    def test_controller_hardware_uses_hardware(self):
        metadata = type("M", (), {"implementation_type": "controller"})()
        provenance = self.context("hardware").provenance(metadata).to_dict()
        self.assertEqual(provenance["execution_source"], "hardware")
        self.assertEqual(provenance["validation_environment"], "hardware")

    def test_observation_source_must_match_context(self):
        with self.assertRaises(ConfigurationError):
            self.context("mock").provenance(outputs={"source": "hardware"})

    def test_get_scene_state_real_context_provenance(self):
        adapter = MockRobotAdapter(self.model)
        world = build_mock_world_state()
        context = SkillContext(robot_adapter=adapter, robot_model=self.model,
                               world_state=world, source="mock")
        registry = SkillRegistry()
        for cls in ALL_SKILL_CLASSES:
            registry.register(cls())
        result = SkillExecutor(registry, context).execute(
            "perception.get_scene_state", {})
        provenance = result.provenance.to_dict()
        self.assertEqual(provenance["execution_source"], "computation")
        self.assertEqual(provenance["observation_source"], "mock")
        self.assertEqual(provenance["validation_environment"], "offline")
        step = {"skill_id": "perception.get_scene_state", "run_id": "r",
                "context_id": "c", "provenance": provenance}
        self.assertEqual(validate_action_steps([step], mode="mock"), [])

    def test_serialized_result_provenance_still_valid(self):
        adapter = MockRobotAdapter(self.model)
        context = SkillContext(robot_adapter=adapter, robot_model=self.model,
                               world_state=build_mock_world_state(), source="mock")
        registry = SkillRegistry()
        for cls in ALL_SKILL_CLASSES:
            registry.register(cls())
        result = SkillExecutor(registry, context).execute(
            "perception.get_scene_state", {})
        payload = result.to_dict()
        self.assertEqual(
            validate_provenance(payload["provenance"], run_id="r", context_id="c"),
            [])
        # 同时验证实验记录形状：顶层 executions 由 validate_record 读取。
        record = {"mode": "mock", "executions": [{
            "skill_id": "perception.get_scene_state", "run_id": "r",
            "context_id": "c", "provenance": payload["provenance"],
        }]}
        self.assertEqual(validate_record(record), [])


class RecordShapeExtractionTests(unittest.TestCase):
    """validate_record 必须覆盖真实实验 JSON 的多种执行步骤位置。"""

    def bad_step(self, run_id="run-1", context_id="ctx-1"):
        return {
            "index": 0, "skill_id": "perception.get_scene_state",
            "run_id": run_id, "context_id": context_id,
            "provenance": {
                "execution_source": "computation",
                "execution_mode": "computation",
                "validation_environment": "computation",
                "observation_source": "mock",
            },
        }

    def assert_bad(self, record):
        problems = validate_record(record)
        self.assertTrue(any("does not match execution_source" in item
                            for item in problems), problems)

    def test_task_record_object(self):
        record = TaskRecord(task_id="t", task_description="d", mode="mock",
                            execution_steps=[self.bad_step()])
        self.assert_bad(record)

    def test_task_record_to_dict(self):
        record = TaskRecord(task_id="t", task_description="d", mode="mock",
                            execution_steps=[self.bad_step()]).to_dict()
        self.assert_bad(record)

    def test_execution_steps(self):
        self.assert_bad({"mode": "mock", "execution_steps": [self.bad_step()]})

    def test_executions(self):
        self.assert_bad({"mode": "mock", "executions": [self.bad_step()]})

    def test_agent_execution_steps(self):
        self.assert_bad({"mode": "mock",
                         "agent": {"execution_steps": [self.bad_step()]}})

    def test_agent_executions(self):
        self.assert_bad({"mode": "mock",
                         "agent": {"executions": [self.bad_step()]}})

    def test_top_level_payload_executions(self):
        payload = {"mode": "mock", "executions": [self.bad_step()],
                   "agent": {"execution_steps": []}}
        self.assert_bad(payload)

    def test_empty_execution_steps_falls_back_to_executions(self):
        payload = {"mode": "mock", "execution_steps": [],
                   "executions": [self.bad_step()]}
        self.assert_bad(payload)

    def test_conflicting_sources_are_not_silently_chosen(self):
        good = dict(self.bad_step())
        good["provenance"] = provenance(
            execution_source="computation", validation_environment="offline")
        payload = {"mode": "mock", "execution_steps": [self.bad_step()],
                   "executions": [good]}
        problems = validate_record(payload)
        self.assertTrue(any("conflicting provenance" in item for item in problems),
                        problems)

    def test_mode_from_environment_is_used(self):
        payload = {"environment": {"execution_mode": "offline"},
                   "executions": [{
                       "skill_id": "execution.move_to_pose", "run_id": "r",
                       "context_id": "c", "provenance": provenance()}]}
        problems = validate_record(payload)
        self.assertTrue(any("offline mode" in item for item in problems), problems)


if __name__ == "__main__":
    unittest.main()
