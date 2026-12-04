"""MCP 技能元数据自动发现回归测试。

覆盖：
- 所有注册技能返回完整一致的参数契约（不再由 Catalog 按 skill_id 推断）
- 能力要求由技能自身声明（required / conditional）
- Agent 可读说明 8 类字段完整
- Provenance 权威语义（result.source 仅为兼容字段）
- offline Context 明确区分离线模型 / 实际机器人 / 执行后端
"""
import unittest

from core import SkillParameter, ValidationError
from examples._setup import ALL_CLASSES
from robot_skill_mcp import catalog
from robot_skill_mcp.service import SkillService, Backend, BackendUnavailable
from runtime import SkillRegistry


class MetadataTestBase(unittest.TestCase):
    def setUp(self):
        self.registry = SkillRegistry()
        for cls in ALL_CLASSES:
            self.registry.register(cls())
        self.service = SkillService(registry=self.registry)


class TestParameterContract(MetadataTestBase):
    def test_all_skills_have_consistent_parameter_contracts(self):
        """每个技能的参数契约必须自洽：inputs 被覆盖、spec 字段合法、无重复。"""
        for skill in self.registry.list_all():
            with self.subTest(skill=skill.metadata.skill_id):
                meta = skill.metadata
                params = catalog.parameters(meta)
                self.assertTrue(set(meta.inputs).issubset(params), meta.skill_id)
                self.assertEqual(len({s.name for s in meta.parameter_specs}),
                                 len(meta.parameter_specs), meta.skill_id)
                for name, p in params.items():
                    self.assertEqual(p["name"], name)
                    self.assertTrue(p["type_name"].strip())
                    self.assertIn("contract_source", p)
                    self.assertIn(p["contract_source"], ("skill_parameter", "legacy_inputs"))
                    if p["unit"] is not None:
                        self.assertTrue(p["unit"].strip())
                    if p["value_range"] is not None:
                        self.assertLessEqual(p["value_range"][0], p["value_range"][1])

    def test_specs_override_legacy_inputs(self):
        """SkillParameter 是参数契约的唯一来源，覆盖 legacy inputs 中的同名项。"""
        meta = self.registry.get("execution.place").metadata
        params = catalog.parameters(meta)
        self.assertEqual(params["tolerance_m"]["contract_source"], "skill_parameter")
        self.assertEqual(params["tolerance_m"]["default"], 0.01)
        self.assertEqual(params["tolerance_m"]["unit"], "m")
        self.assertEqual(params["object_id"]["contract_source"], "legacy_inputs")

    def test_optional_parameters_declared_by_skill(self):
        """有可选参数的技能必须在自身 spec 中声明，而不是 Catalog 硬编码。"""
        expected = {
            "execution.move_to_pose": {"joint_positions"},
            "execution.place": {"joint_positions", "tolerance_m", "verification_mode"},
            "feedback.verify_placement": {"tolerance_m", "verification_mode"},
            "feedback.verify_stack": {"tolerance_m", "penetration_tolerance_m"},
            "workflow.cube_lift": {"lift_height_m"},
            "common.kinematics.inverse_kinematics": {"robot_model"},
        }
        for sid, names in expected.items():
            with self.subTest(skill=sid):
                declared = {s.name for s in self.registry.get(sid).metadata.parameter_specs}
                self.assertTrue(names.issubset(declared), f"{sid} 缺少 {names - declared}")

    def test_no_hardcoded_optional_or_capability_tables(self):
        """Catalog 不得维护按 skill_id 的 OPTIONAL / CAPABILITIES 表。"""
        source = open(catalog.__file__, encoding="utf-8").read()
        self.assertNotIn("OPTIONAL =", source)
        self.assertNotIn("CAPABILITIES =", source)


class TestCapabilityDeclaration(MetadataTestBase):
    def test_capabilities_declared_by_skill(self):
        expected = {
            "execution.grasp": ("grasping",),
            "execution.place": ("grasping",),
            "workflow.cube_lift": ("translation_z", "grasping"),
            "workflow.pick_and_place": ("grasping", "translation_xy"),
        }
        for sid, caps in expected.items():
            with self.subTest(skill=sid):
                self.assertEqual(self.registry.get(sid).metadata.required_capabilities, caps)

    def test_conditional_capabilities(self):
        stack = self.registry.get("workflow.cube_stack").metadata
        self.assertEqual(stack.required_capabilities, ())
        self.assertIn("kinematics", stack.conditional_required_capabilities)
        self.assertIn("translation_z", stack.conditional_required_capabilities["kinematics"])
        self.assertEqual(stack.conditional_required_capabilities["task_state_simulation"], ())

    def test_pure_computation_has_no_capability_requirement(self):
        meta = self.registry.get("common.math.normalize_vector").metadata
        self.assertEqual(meta.required_capabilities, ())
        self.assertEqual(meta.conditional_required_capabilities, {})


class TestAgentContract(MetadataTestBase):
    REQUIRED_KEYS = {
        "what_it_does", "inputs", "outputs", "units", "coordinate_conventions",
        "frames", "preconditions", "required_capabilities", "unsupported_conditions",
        "success_criteria", "result_semantics",
    }

    def test_all_skills_expose_full_agent_contract(self):
        for skill in self.registry.list_all():
            with self.subTest(skill=skill.metadata.skill_id):
                contract = self.service.get_skill_metadata(skill.metadata.skill_id)["agent_contract"]
                self.assertTrue(self.REQUIRED_KEYS.issubset(contract), skill.metadata.skill_id)
                self.assertTrue(contract["what_it_does"].strip())
                for name, out in contract["outputs"].items():
                    self.assertIn("type_name", out)
                    self.assertIn("semantics", out)

    def test_unsupported_and_success_criteria_declared_for_key_skills(self):
        for sid in ("execution.place", "workflow.cube_lift", "planning.solve_constrained_ik"):
            with self.subTest(skill=sid):
                contract = self.service.get_skill_metadata(sid)["agent_contract"]
                self.assertTrue(contract["unsupported_conditions"], sid)
                self.assertTrue(contract["success_criteria"], sid)


class TestProvenanceSemantics(MetadataTestBase):
    def test_computation_provenance_authoritative(self):
        ctx = self.service.create_context()
        result = self.service.execute_skill(
            "common.math.normalize_vector", {"vector": [3, 4]}, ctx["context_id"])
        self.assertEqual(result["result"]["source"], "mock")  # compatibility field
        provenance = result["result"]["provenance"]
        self.assertEqual(provenance["execution_source"], "computation")
        self.assertEqual(provenance["execution_mode"], "computation")
        self.assertNotEqual(provenance["execution_source"], result["result"]["source"])

    def test_provenance_guide_in_contract(self):
        contract = self.service.get_skill_metadata("common.math.normalize_vector")["agent_contract"]
        guide = contract["result_semantics"]["provenance"]
        self.assertIn("authoritative", guide)
        self.assertIn("compatibility", guide)

    def test_failed_result_keeps_provenance(self):
        ctx = self.service.create_context()
        result = self.service.execute_skill(
            "common.math.normalize_vector", {"vector": [0, 0]}, ctx["context_id"])
        self.assertIsNotNone(result["result"]["provenance"])
        self.assertEqual(result["result"]["provenance"]["execution_source"], "computation")


class TestOfflineContext(MetadataTestBase):
    def test_offline_context_distinguishes_model_from_robot(self):
        ctx = self.service.create_context()
        self.assertEqual(ctx["execution_mode"], "offline")
        self.assertEqual(ctx["model_role"], "offline_computation_model")
        self.assertFalse(ctx["robot_connected"])
        self.assertIsNone(ctx["connected_robot"])
        self.assertEqual(ctx["available_execution_backends"], ["computation"])
        self.assertIn("No robot is connected", ctx["notice"])

    def test_offline_mode_rejects_adapter(self):
        from core import RobotModel
        from runtime import MockRobotAdapter
        def factory():
            return Backend(model=RobotModel.create_planar_arm(), adapter=MockRobotAdapter())
        service = SkillService(registry=self.registry, execution_mode="offline", backend_factory=factory)
        with self.assertRaises(ValidationError):
            service.create_context()

    def test_mock_mode_requires_explicit_adapter(self):
        service = SkillService(registry=self.registry, execution_mode="mock")
        with self.assertRaises(ValidationError):
            service.create_context()

    def test_mock_mode_reports_connected_backend(self):
        from core import RobotModel
        from runtime import MockRobotAdapter
        def factory():
            return Backend(model=RobotModel.create_planar_arm(), adapter=MockRobotAdapter())
        service = SkillService(registry=self.registry, execution_mode="mock", backend_factory=factory)
        ctx = service.create_context()
        self.assertTrue(ctx["robot_connected"])
        self.assertEqual(ctx["model_role"], "connected_robot_model")
        self.assertEqual(ctx["connected_robot"]["source"], "mock")
        self.assertIn("mock", ctx["available_execution_backends"])

    def test_offline_robot_state_unavailable(self):
        ctx = self.service.create_context()
        state = self.service.get_robot_state(ctx["context_id"])
        self.assertEqual(state["status"], "unavailable")


if __name__ == "__main__":
    unittest.main()
