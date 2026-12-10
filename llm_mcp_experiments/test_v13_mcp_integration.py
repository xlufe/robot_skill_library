"""v1.3 真实 MCP（离线/Mock）集成测试：Context 隔离与已知缺陷复现。

不依赖真实 LLM API；每个用例独立启动 MCP Server 子进程。
"""
from __future__ import annotations

import unittest
from contextlib import asynccontextmanager

from llm_mcp_experiments.mcp_bridge import McpBridge
from llm_mcp_experiments.v13.known_defects import (
    defect_for_skill, reproduce_perception_dimensions_defect,
)


@asynccontextmanager
async def bridge_session(server_args=None):
    bridge = McpBridge(server_args)
    await bridge.__aenter__()
    try:
        yield bridge
    finally:
        await bridge.__aexit__(None, None, None)


class ContextIsolationMcpTests(unittest.IsolatedAsyncioTestCase):
    async def test_two_contexts_run_ids_traces_and_close_are_isolated(self):
        async with bridge_session() as bridge:
            first = await bridge.create_context()
            second = await bridge.create_context()
            cid1, cid2 = first["context_id"], second["context_id"]
            self.assertNotEqual(cid1, cid2)
            r1 = await bridge.execute_skill(
                "common.math.normalize_vector", {"vector": [3.0, 4.0, 0.0]}, cid1)
            r2 = await bridge.execute_skill(
                "common.math.normalize_vector", {"vector": [0.0, 5.0, 0.0]}, cid2)
            self.assertNotEqual(r1["run_id"], r2["run_id"])
            self.assertEqual(r1["result"]["outputs"]["unit_vector"], [0.6, 0.8, 0.0])
            self.assertEqual(r2["result"]["outputs"]["unit_vector"], [0.0, 1.0, 0.0])
            trace1 = await bridge.get_execution_trace(r1["run_id"])
            trace2 = await bridge.get_execution_trace(r2["run_id"])
            self.assertEqual(trace1["context_id"], cid1)
            self.assertEqual(trace2["context_id"], cid2)
            self.assertEqual(len(trace1["steps"]), 1)
            self.assertEqual(len(trace2["steps"]), 1)
            await bridge.close_context(cid1)
            # 关闭 cid1 不影响 cid2 的 Trace 与执行能力。
            trace2_after = await bridge.get_execution_trace(r2["run_id"])
            self.assertEqual(trace2_after["context_id"], cid2)
            r3 = await bridge.execute_skill(
                "common.math.normalize_vector", {"vector": [1.0, 0.0, 0.0]}, cid2)
            self.assertEqual(r3["result"]["status"], "success")
            await bridge.close_context(cid2)


class KnownDefectTests(unittest.IsolatedAsyncioTestCase):
    async def test_registry_entry(self):
        item = defect_for_skill("perception.estimate_object_dimensions")
        self.assertIsNotNone(item)
        self.assertEqual(item["skill_id"], "perception.estimate_object_dimensions")
        self.assertIn("'dict' object has no attribute 'dimensions'", item["symptom"])
        self.assertEqual(item["status"], "fixed")
        self.assertIn("ObjectState and plain dict", item["regression_resolution"])

    async def test_mcp_plain_dict_input_succeeds_after_fix(self):
        async with bridge_session(["-m", "robot_skill_mcp", "--mode", "mock"]) as bridge:
            result = await reproduce_perception_dimensions_defect(bridge)
        self.assertFalse(result["reproduced"], result)
        self.assertEqual(result["status"], "success")
        raw = result["raw_result"]
        self.assertEqual(raw["result"]["status"], "success")
        outputs = raw["result"]["outputs"]
        self.assertTrue(outputs["found"])
        self.assertEqual(outputs["dimensions_m"], [0.04, 0.04, 0.04])
        self.assertAlmostEqual(outputs["volume_m3"], 0.04 ** 3)
        self.assertIn("perception.estimate_object_dimensions", result["skill_id"])


if __name__ == "__main__":
    unittest.main()
