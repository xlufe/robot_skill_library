"""Skill Registry 注册与检索测试。"""
import unittest
from dataclasses import replace
import numpy as np

from core import (
    BaseSkill, SkillMetadata, SkillCategory, SkillLevel, ImplementationType,
    ValidationError, DuplicateSkillError, SkillNotFoundError, SkillParameter, Pose, JointVector, Trajectory,
)
from runtime import SkillRegistry
from core.exceptions import MissingSkillDependency


class DummySkill(BaseSkill):
    @classmethod
    def build_metadata(cls):
        return SkillMetadata(
            skill_id="common.dummy", name="Dummy", description="测试技能",
            category=SkillCategory.COMMON, level=SkillLevel.L1,
            inputs={"x": "float"}, outputs={"y": "float"},
            dependencies=(), tags=["test", "dummy"],
        )

    def execute(self, inputs, context):
        return {"y": inputs["x"] * 2}


class OtherSkill(BaseSkill):
    @classmethod
    def build_metadata(cls):
        return SkillMetadata(
            skill_id="perception.other", name="Other", description="另一个技能",
            category=SkillCategory.PERCEPTION, level=SkillLevel.L2,
            dependencies=("common.dummy",), tags=["test"],
        )

    def execute(self, inputs, context):
        return {"ok": True}


class BadSkill(BaseSkill):
    @classmethod
    def build_metadata(cls):
        return SkillMetadata(
            skill_id="planning.bad", name="Bad", description="缺依赖",
            category=SkillCategory.PLANNING, level=SkillLevel.L2,
            dependencies=("common.missing",),
        )

    def execute(self, inputs, context):
        return {}


class TestRegistry(unittest.TestCase):
    def setUp(self):
        self.r = SkillRegistry()

    def test_register_and_get(self):
        self.r.register(DummySkill())
        self.assertEqual(len(self.r), 1)
        self.assertTrue(self.r.contains("common.dummy"))
        self.assertEqual(self.r.get("common.dummy").metadata.name, "Dummy")

    def test_duplicate_rejected(self):
        self.r.register(DummySkill())
        with self.assertRaises(DuplicateSkillError):
            self.r.register(DummySkill())

    def test_unregister(self):
        self.r.register(DummySkill())
        self.r.unregister("common.dummy")
        self.assertFalse(self.r.contains("common.dummy"))
        with self.assertRaises(SkillNotFoundError):
            self.r.unregister("common.dummy")

    def test_query(self):
        d = DummySkill(); o = OtherSkill()
        self.r.register(d); self.r.register(o)
        self.assertEqual(len(self.r.query_by_category(SkillCategory.COMMON)), 1)
        self.assertEqual(len(self.r.query_by_category("perception")), 1)
        self.assertEqual(len(self.r.query_by_name("Dummy")), 1)
        self.assertEqual(len(self.r.query_by_tag("test")), 2)
        self.assertEqual(len(self.r.query_by_level(SkillLevel.L1)), 1)

    def test_dependencies(self):
        self.r.register(DummySkill()); self.r.register(OtherSkill())
        self.assertEqual(self.r.get_dependencies("perception.other"), ("common.dummy",))
        self.assertEqual(self.r.check_dependencies("perception.other"), [])

    def test_description_is_serializable_and_preserves_contract(self):
        import json
        from skills.planning.skills import PlanTrajectorySkill
        self.r.register(PlanTrajectorySkill())
        description = self.r.describe("planning.plan_trajectory")
        self.assertIn("executor.execute(", description["usage"])
        self.assertEqual(description["runtime_dependencies"], [])
        self.assertIn("关节空间", description["scope"])
        specs = {p["name"]: p for p in description["parameter_specs"]}
        self.assertEqual(specs["duration_s"]["unit"], "s")
        self.assertFalse(specs["steps"]["required"])
        self.assertEqual(json.loads(json.dumps(description)), description)
        meta = self.r.get("planning.plan_trajectory").metadata
        self.assertEqual(SkillMetadata.from_dict(meta.to_dict()).to_dict(), meta.to_dict())

    def test_selection_accepts_supplied_objects_without_detector(self):
        from runtime import SkillExecutor
        from skills.decision.skills import SelectTargetObjectSkill
        self.r.register(SelectTargetObjectSkill())
        executor = SkillExecutor(self.r)
        result = executor.execute("decision.select_target_object", {"objects": {"box": object()}})
        self.assertTrue(result.success, result.error)
        self.assertEqual(result.outputs["object_id"], "box")

    def test_missing_dependency(self):
        self.r.register(BadSkill())
        self.assertEqual(self.r.check_dependencies("planning.bad"), ["common.missing"])
        self.assertIn("planning.bad", self.r.check_all_dependencies())

    def test_cycles_and_missing_edges_across_dependency_fields(self):
        meta = DummySkill.build_metadata()
        self.r.register(DummySkill(replace(meta, skill_id="test.self", skill_dependencies=("test.self",))))
        self.r.register(DummySkill(replace(meta, skill_id="test.x", skill_dependencies=("test.y",))))
        self.r.register(DummySkill(replace(meta, skill_id="test.y", skill_dependencies=("test.x",))))
        self.r.register(DummySkill(replace(meta, skill_id="test.a", skill_dependencies=("test.b",))))
        self.r.register(DummySkill(replace(meta, skill_id="test.b", dependencies=("test.c",))))
        self.r.register(DummySkill(replace(meta, skill_id="test.c", skill_dependencies=("test.a", "test.missing"))))
        self.assertCountEqual(self.r.detect_cycles(), [
            ["test.self", "test.self"], ["test.x", "test.y", "test.x"],
            ["test.a", "test.b", "test.c", "test.a"]])
        self.assertEqual(self.r.check_all_dependencies(), {"test.c": ["test.missing"]})

    def test_malformed_skill_dependencies(self):
        for deps in ("test.skill", ["nodomain"], [".x"], ["x."], ["x..y"], ["x. y"], [1]):
            with self.subTest(deps=deps), self.assertRaises(ValidationError):
                replace(DummySkill.build_metadata(), skill_dependencies=deps)

    def test_conditional_edge_can_close_a_dependency_cycle(self):
        meta = DummySkill.build_metadata()
        self.r.register(DummySkill(replace(meta, skill_id="test.a", skill_dependencies=("test.b",),
                                           conditional_skill_dependencies=("test.b",))))
        self.assertEqual(self.r.check_dependencies("test.a"), [])
        self.assertEqual(self.r.check_all_dependencies(), {"test.a": ["test.b"]})
        self.r.register(DummySkill(replace(meta, skill_id="test.b", dependencies=("test.a",))))
        self.assertEqual(self.r.detect_cycles(), [["test.a", "test.b", "test.a"]])

    def test_non_skill_rejected(self):
        with self.assertRaises(ValidationError):
            self.r.register(object())

    def test_metadata_file_loader(self):
        import tempfile, os
        text = """skill_id: test.loaded
name: Loaded
description: 从文件加载
category: common
level: L1
version: 0.2.0
"""
        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False, encoding="utf-8") as f:
            f.write(text)
            path = f.name
        try:
            metas = self.r.load_metadata_file(path)
            self.assertEqual(metas[0].skill_id, "test.loaded")
        finally:
            os.unlink(path)


class TestBranchDependencies(unittest.TestCase):
    def setUp(self):
        self.registry = SkillRegistry()
        self.registry.register(DummySkill())
        self.workflow = "test.workflow"
        self.branch = "recovery"
        meta = replace(OtherSkill.build_metadata(), skill_id=self.workflow,
                       dependencies=("perception.other",),
                       skill_dependencies=("common.dummy", "test.absent", "test.unconditional"),
                       conditional_skill_dependencies=("common.dummy", "test.absent"))
        self.registry.register(OtherSkill(meta))
        self.registry.register(OtherSkill())

    def check(self, *deps):
        self.registry.require_branch_dependencies(self.workflow, self.branch, iter(deps))

    def test_registered_conditional_dependency_passes(self):
        self.check("common.dummy")

    def test_declared_but_unregistered(self):
        with self.assertRaises(MissingSkillDependency) as caught:
            self.check("common.dummy", "test.absent")
        self.assertEqual(caught.exception.details["missing"], ["test.absent"])

    def test_registered_legacy_dependency_is_not_a_skill_declaration(self):
        with self.assertRaisesRegex(ValidationError, "未在 skill_dependencies") as caught:
            self.check("test.absent", "perception.other")
        self.assertEqual(caught.exception.details, {
            "skill_id": self.workflow, "branch": self.branch, "dependency": "perception.other",
        })

    def test_unconditional_dependency_is_not_a_branch_dependency(self):
        with self.assertRaisesRegex(ValidationError, "未在 conditional_skill_dependencies"):
            self.check("test.unconditional")


class TestParameterContract(unittest.TestCase):
    def skill(self, spec):
        return DummySkill(replace(DummySkill.build_metadata(), parameter_specs=(spec,)))

    def test_default_passed_to_execute_without_changing_caller(self):
        skill = self.skill(SkillParameter("x", "float", required=False, default=2.0))
        inputs = {}
        self.assertEqual(skill.run(inputs).outputs["y"], 4.0)
        self.assertEqual(inputs, {})

    def test_required_type_range_and_units(self):
        skill = self.skill(SkillParameter("x", "float", unit="m", value_range=(0, 2)))
        for inputs in ({}, {"x": None}, {"x": True}, {"x": "1"}, {"x": 2.1}, {"x": np.nan},
                       {"x": {"value": 1, "unit": "cm"}}):
            with self.subTest(inputs=inputs), self.assertRaises(ValidationError):
                skill.validate(inputs)
        for x in (0, 2, {"value": 2, "unit": "m"}):
            self.assertTrue(skill.run({"x": x}).success)

    def test_none_and_optional_absence(self):
        self.skill(SkillParameter("x", "float", allows_none=True)).validate({"x": None})
        skill = self.skill(SkillParameter("x", "float", required=False))
        skill.validate({})
        with self.assertRaises(ValidationError):
            skill.validate({"x": None})

    def test_domain_types_and_array_range(self):
        q = JointVector([0])
        for type_name, value in (("Pose", Pose.identity()), ("JointVector", q),
                                 ("Trajectory", Trajectory([q], timestamps=[0])),
                                 ("numpy.ndarray", np.zeros(2))):
            with self.subTest(type_name=type_name):
                skill = self.skill(SkillParameter("x", type_name))
                skill.validate({"x": value})
                with self.assertRaises(ValidationError):
                    skill.validate({"x": [0]})
        skill = self.skill(SkillParameter("x", "numpy.ndarray", value_range=(-1, 1)))
        with self.assertRaises(ValidationError):
            skill.validate({"x": np.array([0, 2])})

if __name__ == "__main__":
    unittest.main()
