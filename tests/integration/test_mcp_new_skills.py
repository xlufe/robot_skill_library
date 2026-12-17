"""Real offline server process, official MCP client over stdio."""
import unittest
from tests.integration.test_mcp_protocol import call, with_session, EXPECTED_TOOLS
from tests.integration.test_perception_geometry_contract import NEW_IDS


class NewSkillsMCP(unittest.IsolatedAsyncioTestCase):
    async def test_stdio_discovery_execution_trace(self):
        async def exercise(client, _):
            tools = (await client.list_tools()).tools
            self.assertCountEqual([t.name for t in tools], EXPECTED_TOOLS)
            cid = (await call(client, "create_context", {}, self))["context_id"]
            try:
                for sid in NEW_IDS:
                    with self.subTest(sid=sid):
                        result = await call(client, "search_skills", {"query": sid}, self)
                        self.assertEqual(result["skills"][0]["skill_id"], sid)
                        m = await call(client, "get_skill_metadata", {"skill_id": sid}, self)
                        self.assertEqual(m["level"], "L2")
                        self.assertTrue(m["output_semantics"])
                        example = m["examples"][0]
                        args = dict(skill_id=sid, inputs=example["inputs"], context_id=cid)
                        result = await call(client, "execute_skill", args, self)
                        answer = result["result"]
                        self.assertEqual(answer["status"], "success", answer["error"])
                        self.assertEqual(answer["provenance"]["execution_source"], "computation")
                        self.assertEqual(answer["outputs"]["frame_id"], "base")
                        self.assertEqual(set(answer["outputs"]), set(m["outputs"]))
                        trace = await call(client, "get_execution_trace", {"run_id": result["run_id"]}, self)
                        self.assertEqual(trace["steps"][0]["skill_id"], sid)
                        self.assertEqual(trace["steps"][0]["status"], "success")
                invalid = dict(skill_id=NEW_IDS[2], context_id=cid,
                               inputs={"frame_id": "base", "points": [[0, 0, 1]], "voxel_size_m": 0})
                r = await call(client, "execute_skill", invalid, self)
                self.assertEqual(r["error"]["error_code"], "VALIDATION_ERROR")
                tr = await call(client, "get_execution_trace", {"run_id": r["run_id"]}, self)
                self.assertEqual(tr["steps"][0]["status"], "failed")
                no_plane = dict(skill_id=NEW_IDS[5], context_id=cid,
                                inputs=dict(points=[[0, 0, 0]]*3, frame_id="map", distance_threshold_m=.1))
                r = await call(client, "execute_skill", no_plane, self)
                out = r["result"]["outputs"]
                self.assertFalse(out["valid"])
                self.assertIsNone(out["plane"])
                self.assertEqual(out["failure_reason"], "duplicate_points")
            finally:
                await call(client, "close_context", {"context_id": cid}, self)
        await with_session(exercise)
