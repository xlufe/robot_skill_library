"""统一错误码规范测试。

覆盖：
- 7 类错误码常量与异常类映射（VALIDATION_ERROR / UNSUPPORTED_OPERATION /
  OUT_OF_RANGE / UNREACHABLE / NUMERICAL_FAILURE / DEPENDENCY_ERROR / INTERNAL_ERROR）；
- SkillResult.failure 提取 error_code / details / recoverable，并支持 details 显式覆盖；
- MCP 工具级错误对象包含 error_code / message / details / skill_id / recoverable。
"""
from __future__ import annotations

import unittest

from core import (
    ERROR_CODES, SkillLibraryError, ValidationError, OutOfRangeError, UnreachableError,
    NumericalFailureError, DependencyError, UnsupportedOperationError, ExecutionError,
    SkillResult, error_code_for, is_recoverable,
)
from robot_skill_mcp.__main__ import _tool_error

EXPECTED_CODES = {
    "VALIDATION_ERROR",
    "UNSUPPORTED_OPERATION",
    "OUT_OF_RANGE",
    "UNREACHABLE",
    "NUMERICAL_FAILURE",
    "DEPENDENCY_ERROR",
    "INTERNAL_ERROR",
}


class TestErrorCodeMapping(unittest.TestCase):
    def test_unified_code_set(self):
        self.assertEqual(set(ERROR_CODES), EXPECTED_CODES)

    def test_exception_class_mapping(self):
        cases = {
            ValidationError("bad input"): "VALIDATION_ERROR",
            UnsupportedOperationError("offline"): "UNSUPPORTED_OPERATION",
            OutOfRangeError("too far"): "OUT_OF_RANGE",
            UnreachableError("unreachable"): "UNREACHABLE",
            NumericalFailureError("not converged"): "NUMERICAL_FAILURE",
            DependencyError("missing dep"): "DEPENDENCY_ERROR",
            ExecutionError("boom"): "INTERNAL_ERROR",
            SkillLibraryError("base"): "INTERNAL_ERROR",
            RuntimeError("unknown"): "INTERNAL_ERROR",
        }
        for exc, expected in cases.items():
            with self.subTest(exc=type(exc).__name__):
                self.assertEqual(error_code_for(exc), expected)

    def test_recoverable_flags(self):
        self.assertTrue(is_recoverable(ValidationError("x")))
        self.assertTrue(is_recoverable(OutOfRangeError("x")))
        self.assertTrue(is_recoverable(UnreachableError("x")))
        self.assertTrue(is_recoverable(NumericalFailureError("x")))
        self.assertFalse(is_recoverable(UnsupportedOperationError("x")))
        self.assertFalse(is_recoverable(DependencyError("x")))
        self.assertFalse(is_recoverable(ExecutionError("x")))
        self.assertFalse(is_recoverable(RuntimeError("x")))


class TestSkillResultStructuredError(unittest.TestCase):
    def test_failure_captures_code_details_recoverable(self):
        exc = ValidationError("向量不能为空", name="vector", norm=0.0)
        result = SkillResult.failure("common.math.normalize_vector", exc)
        self.assertFalse(result.success)
        self.assertEqual(result.error_code, "VALIDATION_ERROR")
        self.assertTrue(result.recoverable)
        self.assertEqual(result.error_details["name"], "vector")
        payload = result.to_dict()
        for key in ("error_code", "error_details", "recoverable"):
            self.assertIn(key, payload)

    def test_details_can_override_code(self):
        exc = ValidationError("steps 超范围", name="steps", error_code="OUT_OF_RANGE")
        result = SkillResult.failure("common.math.interpolate_segment", exc)
        self.assertEqual(result.error_code, "OUT_OF_RANGE")
        self.assertNotIn("error_code", result.error_details)

    def test_default_code_and_recoverable(self):
        result = SkillResult.failure("x.y", RuntimeError("boom"))
        self.assertEqual(result.error_code, "INTERNAL_ERROR")
        self.assertFalse(result.recoverable)


class TestToolErrorShape(unittest.TestCase):
    def test_tool_error_contains_required_fields(self):
        exc = ValidationError("query 不能为空", skill_id="")
        payload = _tool_error(exc, "validation_error")
        self.assertEqual(payload["status"], "error")
        error = payload["error"]
        for key in ("error_code", "message", "details", "skill_id", "recoverable"):
            self.assertIn(key, error)
        self.assertEqual(error["error_code"], "VALIDATION_ERROR")
        self.assertEqual(error["code"], "validation_error")  # 兼容字段
        self.assertTrue(error["recoverable"])

    def test_tool_error_for_unknown_exception(self):
        payload = _tool_error(RuntimeError("boom"), "internal_error")
        self.assertEqual(payload["error"]["error_code"], "INTERNAL_ERROR")
        self.assertFalse(payload["error"]["recoverable"])

    def test_tool_error_skill_id_extracted(self):
        payload = _tool_error(UnreachableError("目标不可达", skill_id="common.kinematics.inverse_kinematics"),
                              "execution_failed")
        self.assertEqual(payload["error"]["skill_id"], "common.kinematics.inverse_kinematics")
        self.assertEqual(payload["error"]["error_code"], "UNREACHABLE")


if __name__ == "__main__":
    unittest.main()
