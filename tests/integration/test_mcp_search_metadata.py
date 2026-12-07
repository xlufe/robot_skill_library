"""MCP 搜索、Metadata 双模式与结构化错误协议测试（service 级，无网络）。

覆盖：
- search_skills：skill_id/name/description/tags 检索、category 筛选、相关性排序、
  top_k、无匹配空结果、空 query 不返回全部技能；
- get_skill_metadata：compact 精简（保留调用约束）与 full 完整（公式/算法/异常/示例），
  默认 full 兼容既有 Client；未知 mode 报错；
- execute_skill 错误对象：error_code/message/details/skill_id/recoverable 五字段，
  预期拒绝（VALIDATION_ERROR / OUT_OF_RANGE）与环境不支持（UNSUPPORTED_OPERATION）。
"""
from __future__ import annotations

import json
import unittest

from examples._setup import ALL_CLASSES
from robot_skill_mcp.__main__ import public_tool
from robot_skill_mcp.service import SkillService
from runtime import SkillRegistry


class SearchMetadataTestBase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        registry = SkillRegistry()
        for cls_ in ALL_CLASSES:
            registry.register(cls_())
        cls.service = SkillService(registry=registry)

    def search(self, *args, **kwargs):
        return self.service.search_skills(*args, **kwargs)


class TestSearchSkills(SearchMetadataTestBase):
    def test_exact_skill_id_ranks_first(self):
        result = self.search("common.geometry.pose_compose")
        self.assertEqual(result["skills"][0]["skill_id"], "common.geometry.pose_compose")
        self.assertGreater(result["skills"][0]["score"], 0)
        self.assertIn("skill_id", result["skills"][0]["matched_fields"])

    def test_exact_name_ranks_first(self):
        result = self.search("Rotation Matrix Validity")
        self.assertEqual(result["skills"][0]["skill_id"],
                         "common.verification.rotation_matrix_validity")

    def test_name_field_match(self):
        result = self.search("normalize vector")
        self.assertEqual(result["skills"][0]["skill_id"], "common.math.normalize_vector")

    def test_description_field_match(self):
        result = self.search("batch")
        ids = [item["skill_id"] for item in result["skills"]]
        self.assertIn("common.math.normalize_vector", ids)
        self.assertIn("common.math.transform_points", ids)

    def test_tags_field_match(self):
        result = self.search("se3")
        ids = [item["skill_id"] for item in result["skills"]]
        self.assertIn("common.geometry.pose_compose", ids)
        self.assertIn("common.geometry.transform_inverse", ids)

    def test_category_filter(self):
        result = self.search("validity", category="common")
        self.assertTrue(result["skills"])
        self.assertTrue(all(item["skill_id"].startswith("common.") for item in result["skills"]))
        self.assertEqual(result["category"], "common")

    def test_chinese_category_alias(self):
        result = self.search("normalize", category="公共")
        self.assertEqual(result["skills"][0]["skill_id"], "common.math.normalize_vector")

    def test_top_k_limits_results(self):
        result = self.search("transform", top_k=3)
        self.assertLessEqual(len(result["skills"]), 3)
        self.assertEqual(result["top_k"], 3)
        all_result = self.search("transform", top_k=50)
        self.assertGreaterEqual(len(all_result["skills"]), len(result["skills"]))

    def test_relevance_is_descending(self):
        result = self.search("pose", top_k=10)
        scores = [item["score"] for item in result["skills"]]
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_no_match_returns_explicit_empty(self):
        result = self.search("no_such_skill_abcxyz")
        self.assertEqual(result["skills"], [])
        self.assertEqual(result["total"], 0)
        self.assertEqual(result["match_mode"], "no_match")
        self.assertTrue(result["message"])

    def test_empty_query_without_category_is_rejected(self):
        with self.assertRaises(Exception):
            self.search("")

    def test_empty_query_with_category_does_not_return_all_skills(self):
        result = self.search(None, category="common", top_k=5)
        self.assertEqual(result["match_mode"], "category_only")
        self.assertLessEqual(len(result["skills"]), 5)
        total_common = len([s for s in self.service.registry.list_all()
                            if s.metadata.category.value == "common"])
        self.assertLess(len(result["skills"]), total_common)

    def test_unknown_category_rejected(self):
        with self.assertRaises(Exception):
            self.search("pose", category="not_a_category")

    def test_tool_wrapper_returns_structured_error_for_empty_query(self):
        wrapped = public_tool(self.service.search_skills)
        payload = wrapped("")
        self.assertEqual(payload["status"], "error")
        error = payload["error"]
        for key in ("error_code", "message", "details", "skill_id", "recoverable"):
            self.assertIn(key, error)
        self.assertEqual(error["error_code"], "VALIDATION_ERROR")


class TestMetadataModes(SearchMetadataTestBase):
    def test_default_mode_is_full_for_compatibility(self):
        payload = self.service.get_skill_metadata("common.math.normalize_vector")
        self.assertEqual(payload["metadata_mode"], "full")
        self.assertIn("agent_contract", payload)
        self.assertIn("parameters", payload)

    def test_full_mode_has_formula_algorithm_exceptions_examples(self):
        payload = self.service.get_skill_metadata("common.geometry.pose_compose", mode="full")
        self.assertTrue(payload["math_formula"].strip())
        self.assertTrue(payload["algorithm"].strip())
        self.assertTrue(payload["exceptions"])
        self.assertTrue(payload["examples"])
        self.assertIn("agent_contract", payload)

    def test_compact_mode_keeps_call_constraints_but_is_smaller(self):
        full = self.service.get_skill_metadata("common.geometry.transform_compose")
        compact = self.service.get_skill_metadata("common.geometry.transform_compose",
                                                  mode="compact")
        self.assertEqual(compact["metadata_mode"], "compact")
        # 必要调用约束必须保留
        for key in ("inputs", "outputs", "scope", "frames", "unsupported_conditions",
                    "success_criteria", "exceptions"):
            self.assertIn(key, compact)
        self.assertIn("transforms", compact["inputs"])
        self.assertEqual(compact["inputs"]["transforms"]["type_name"], "np.ndarray")
        self.assertTrue(compact["inputs"]["transforms"]["required"])
        # 不重复传输 full 的大字段
        self.assertNotIn("agent_contract", compact)
        self.assertNotIn("parameters", compact)
        self.assertNotIn("math_formula", compact)
        self.assertLess(len(json.dumps(compact)), len(json.dumps(full)))

    def test_compact_preserves_value_range_and_units(self):
        compact = self.service.get_skill_metadata(
            "common.verification.transform_inverse_consistency", mode="compact")
        atol = compact["inputs"]["atol"]
        self.assertEqual(atol["unit"], "dimensionless")
        self.assertEqual(tuple(atol["value_range"]), (1e-15, 1e-2))
        self.assertIn("inverse", compact["outputs"])

    def test_unknown_mode_rejected(self):
        with self.assertRaises(Exception):
            self.service.get_skill_metadata("common.math.normalize_vector", mode="short")


class TestExecuteErrorProtocol(SearchMetadataTestBase):
    def setUp(self):
        self.context_id = self.service.create_context()["context_id"]

    def tearDown(self):
        self.service.close_context(self.context_id)

    def _execute(self, skill_id, inputs):
        return self.service.execute_skill(skill_id, inputs, self.context_id)

    def assert_error_shape(self, error):
        for key in ("error_code", "message", "details", "skill_id", "recoverable"):
            self.assertIn(key, error)
        self.assertIsInstance(error["message"], str)
        self.assertIsInstance(error["details"], dict)
        self.assertIsInstance(error["recoverable"], bool)

    def test_validation_error(self):
        result = self._execute("common.math.normalize_vector",
                               {"vector": [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]})
        self.assertNotEqual(result["result"]["status"], "success")
        self.assert_error_shape(result["error"])
        self.assertEqual(result["error"]["error_code"], "VALIDATION_ERROR")
        self.assertEqual(result["error"]["skill_id"], "common.math.normalize_vector")
        self.assertEqual(result["error"]["details"]["invalid_rows"], [1])

    def test_out_of_range_error_code(self):
        result = self._execute("common.math.interpolate_segment",
                               {"start": [0.0, 0.0], "end": [1.0, 1.0], "steps": 1})
        self.assert_error_shape(result["error"])
        self.assertEqual(result["error"]["error_code"], "OUT_OF_RANGE")
        self.assertTrue(result["error"]["recoverable"])

    def test_unsupported_operation_in_offline_mode(self):
        result = self._execute("execution.grasp", {"object_id": "red_cube"})
        self.assert_error_shape(result["error"])
        self.assertEqual(result["error"]["error_code"], "UNSUPPORTED_OPERATION")
        self.assertEqual(result["error"]["code"], "backend_unavailable")  # 兼容字段
        self.assertFalse(result["error"]["recoverable"])

    def test_numerical_failure_error_code(self):
        import numpy as np
        from core import quat_to_rotmat
        quaternion = np.array([0.3, 0.4, 0.5, 0.6])
        rotation = quat_to_rotmat(quaternion / np.linalg.norm(quaternion))
        T = np.eye(4)
        T[:3, :3] = rotation
        T[:3, 3] = [1e12, -2e12, 3e12]
        result = self._execute("common.verification.transform_inverse_consistency",
                               {"transform": T.tolist(), "atol": 1e-15, "strict": True})
        self.assert_error_shape(result["error"])
        self.assertEqual(result["error"]["error_code"], "NUMERICAL_FAILURE")
        self.assertTrue(result["error"]["recoverable"])

    def test_success_has_no_error(self):
        result = self._execute("common.geometry.pose_inverse", {
            "pose": {"position": [1.0, 0.0, 0.0], "orientation": [0, 0, 0, 1],
                     "frame_id": "base"}})
        self.assertEqual(result["result"]["status"], "success")
        self.assertIsNone(result["error"])


if __name__ == "__main__":
    unittest.main()
