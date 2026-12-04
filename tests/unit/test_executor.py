"""Skill Executor 执行、校验、异常归一测试。"""
import unittest

from core import (
    BaseSkill, SkillMetadata, SkillCategory, SkillLevel, SkillStatus,
    VerificationInfo, PreconditionError,
)
from runtime import SkillRegistry, SkillExecutor, SkillContext


class GoodSkill(BaseSkill):
    @classmethod
    def build_metadata(cls):
        return SkillMetadata(
            skill_id="common.good", name="Good", description="正常技能",
            category=SkillCategory.COMMON, level=SkillLevel.L1,
            inputs={"x": "float"}, outputs={"y": "float"},
        )

    def execute(self, inputs, context):
        return {"y": inputs["x"] + 1}

    def verify(self, result, context=None):
        return VerificationInfo(True, {"positive": result["y"] > 0})


class FailingSkill(BaseSkill):
    @classmethod
    def build_metadata(cls):
        return SkillMetadata(
            skill_id="common.fail", name="Fail", description="抛异常技能",
            category=SkillCategory.COMMON, level=SkillLevel.L1,
        )

    def execute(self, inputs, context):
        raise PreconditionError("前置条件不满足")


class FailedVerifySkill(BaseSkill):
    @classmethod
    def build_metadata(cls):
        return SkillMetadata(
            skill_id="common.badverify", name="BadVerify", description="验证失败",
            category=SkillCategory.COMMON, level=SkillLevel.L1,
        )

    def execute(self, inputs, context):
        return {"y": -1}

    def verify(self, result, context=None):
        return VerificationInfo(False, {"positive": result["y"] > 0}, "负值")


class DependentSkill(BaseSkill):
    @classmethod
    def build_metadata(cls):
        return SkillMetadata(
            skill_id="planning.dependent", name="Dependent", description="依赖测试",
            category=SkillCategory.PLANNING, level=SkillLevel.L2,
            dependencies=("common.good",),
        )

    def execute(self, inputs, context):
        return {"ok": True}


class TestExecutor(unittest.TestCase):
    def setUp(self):
        self.r = SkillRegistry()
        for s in (GoodSkill(), FailingSkill(), FailedVerifySkill(), DependentSkill()):
            self.r.register(s)
        self.e = SkillExecutor(self.r, SkillContext())

    def test_success(self):
        r = self.e.execute("common.good", {"x": 2.0})
        self.assertTrue(r.success)
        self.assertEqual(r.outputs["y"], 3.0)
        self.assertGreaterEqual(r.execution_time_ms, 0)
        self.assertEqual(r.source, "mock")
        self.assertTrue(any("validate" in l for l in r.logs))

    def test_invalid_params(self):
        r = self.e.execute("common.good", {})
        self.assertFalse(r.success)
        self.assertIn("ValidationError", r.error_type)

    def test_exception_normalized(self):
        r = self.e.execute("common.fail", {})
        self.assertFalse(r.success)
        self.assertIn("PreconditionError", r.error_type)

    def test_verification_failed_status(self):
        r = self.e.execute("common.badverify", {})
        self.assertFalse(r.success)
        self.assertEqual(r.status.value, "verification_failed")

    def test_dependency_check(self):
        self.r.unregister("common.good")
        r = self.e.execute("planning.dependent", {})
        self.assertFalse(r.success)
        self.assertIn("DependencyError", r.error_type)
        r2 = self.e.execute("planning.dependent", {}, skip_dependency_check=True)
        self.assertTrue(r2.success)

    def test_context_logging(self):
        ctx = SkillContext()
        e = SkillExecutor(self.r, ctx)
        e.execute("common.good", {"x": 1.0})
        self.assertTrue(any("common.good" in l for l in ctx.logs))


if __name__ == "__main__":
    unittest.main()
