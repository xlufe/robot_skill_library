"""v1.3 MCP 调用审计测试：完整字段、来源区分、脱敏、JSONL。"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from llm_mcp_experiments.v13.audit import (
    MCPCallAuditor, contains_secret, sanitize,
)


class AuditTests(unittest.TestCase):
    def test_record_has_all_required_fields_and_origins(self):
        auditor = MCPCallAuditor()
        auditor.record_from_result(
            tool_call_id="call-1", turn=1, tool_name="execute_skill",
            arguments={"skill_id": "common.math.normalize_vector",
                       "inputs": {"vector": [3, 4, 0]}},
            result={"run_id": "run-1", "context_id": "ctx-1",
                    "result": {"status": "success", "outputs": {"norm": 5}}},
            is_error=False, duration_s=0.12, origin="llm_mcp")
        item = auditor.calls[0].to_dict()
        for field in ("tool_call_id", "turn", "tool_name", "arguments", "tool_result",
                      "is_error", "duration_s", "context_id", "run_id", "origin"):
            self.assertIn(field, item)
        self.assertEqual(item["origin"], "llm_mcp")
        self.assertEqual(item["context_id"], "ctx-1")
        self.assertEqual(item["run_id"], "run-1")
        self.assertEqual(auditor.summary()["llm_mcp"], 1)

    def test_internal_calls_are_distinguished(self):
        auditor = MCPCallAuditor()
        auditor.record_from_result(
            tool_call_id="internal-1", turn=0, tool_name="get_execution_trace",
            arguments={"run_id": "run-1"}, result={"steps": []},
            is_error=False, duration_s=0.01, origin="experiment_internal")
        self.assertEqual(auditor.llm_calls(), [])
        self.assertEqual(len(auditor.internal_calls()), 1)
        with self.assertRaises(ValueError):
            auditor.record_from_result(
                tool_call_id="x", turn=0, tool_name="x", arguments={}, result={},
                is_error=False, duration_s=0.0, origin="other")

    def test_secrets_are_redacted(self):
        auditor = MCPCallAuditor()
        auditor.record_from_result(
            tool_call_id="call-1", turn=1, tool_name="execute_skill",
            arguments={"api_key": "sk-abcdefghijk123", "vector": [1, 2]},
            result={"note": "sk-abcdefghijk123", "api_key": "sk-abcdefghijk123"},
            is_error=False, duration_s=0.1)
        payload = json.dumps([item.to_dict() for item in auditor.calls], ensure_ascii=False)
        self.assertNotIn("sk-abcdefghijk123", payload)
        self.assertIn("***REDACTED***", payload)
        self.assertFalse(auditor.any_secret())
        self.assertTrue(contains_secret("sk-abcdefghijk123"))
        self.assertTrue(contains_secret({"text": "prefix sk-abcdefghijk123 suffix"}))

    def test_jsonl_roundtrip(self):
        auditor = MCPCallAuditor()
        auditor.record_from_result(
            tool_call_id="call-1", turn=1, tool_name="normalize_vector",
            arguments={"vector": [3, 4, 0]}, result={"status": "ok"},
            is_error=False, duration_s=0.01)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trace.jsonl"
            auditor.write_jsonl(path)
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["tool_call_id"], "call-1")

    def test_from_agent_run_legacy_tool_calls(self):
        class Run:
            tool_calls = [
                {"turn": 1, "name": "search_skills", "arguments": {"query": "math"},
                 "result": {"skills": []}, "is_error": False, "duration_s": 0.02},
            ]
        auditor = MCPCallAuditor.from_agent_run(Run())
        self.assertEqual(len(auditor.calls), 1)
        self.assertTrue(auditor.calls[0].tool_call_id.startswith("legacy-"))
        self.assertEqual(auditor.calls[0].origin, "llm_mcp")
        self.assertTrue(sanitize({"a": [Path("x").as_posix()]}))


if __name__ == "__main__":
    unittest.main()
