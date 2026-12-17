"""真实 MCP stdio 故障注入：V1/V2/V3 必须成为 verification_failed。"""
from contextlib import asynccontextmanager
import os
import sys
import unittest

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from tests.integration.test_mcp_protocol import PROJECT_ROOT, call

GEOMETRY_ID = "perception.estimate_object_geometry_from_points"
BOX_POINTS = [[x + 1., y - 2., z + .5]
              for x in (-1., 1.) for y in (-1.5, 1.5) for z in (-2., 2.)]
COPLANAR_POINTS = [[x, y, .5] for x in range(-2, 3) for y in range(-2, 3)]


def server_params_for(module):
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    return StdioServerParameters(command=sys.executable, args=["-m", module],
                                 cwd=str(PROJECT_ROOT), env=env)


@asynccontextmanager
async def session_for(module):
    async with stdio_client(server_params_for(module), errlog=sys.stderr) as streams:
        async with ClientSession(*streams) as session:
            await session.initialize()
            yield session


class GeometryVerifyMcpV1V3Tests(unittest.IsolatedAsyncioTestCase):
    async def test_v1_v2_v3_fault_injection_over_real_stdio(self):
        async def exercise(client):
            cid = (await call(client, "create_context", {}, self))["context_id"]
            try:
                for marker in ("fault:v1_zero_dimensions", "fault:v2_rms_inconsistent",
                               "fault:v3_zero_eigenvalues"):
                    with self.subTest(marker=marker):
                        reply = await call(client, "execute_skill", {
                            "skill_id": GEOMETRY_ID, "context_id": cid,
                            "inputs": {"points": BOX_POINTS, "frame_id": marker}}, self)
                        result = reply["result"]
                        self.assertEqual(result["status"], "verification_failed")
                        self.assertIsNotNone(reply["error"])
                        self.assertTrue(reply["error"]["message"])
                        self.assertTrue(result["verification"]["passed"])
                        self.assertFalse(result["verification"]["checks"]["geometry"])
                        self.assertFalse(all(result["verification"]["checks"].values()))
                        self.assertIn("verify: failed", result["logs"])
                        self.assertEqual(result["provenance"]["execution_source"],
                                         "computation")
                        trace = await call(client, "get_execution_trace",
                                           {"run_id": reply["run_id"]}, self)
                        step = trace["steps"][0]
                        self.assertEqual(step["skill_id"], GEOMETRY_ID)
                        self.assertEqual(step["status"], "verification_failed")
                        self.assertEqual(step["status"], result["status"])
                        self.assertEqual(step["verification"], result["verification"])
                        self.assertFalse(step["verification"]["checks"]["geometry"])
                        self.assertEqual(step["outputs"], result["outputs"])
                        self.assertEqual(step["inputs"]["frame_id"], marker)
                        self.assertIn("verify: failed", step["logs"])

                # 非故障 frame_id：正常有效与正常退化仍应为 success + verify 通过。
                for inputs, valid in (({"points": BOX_POINTS, "frame_id": "map"}, True),
                                      ({"points": COPLANAR_POINTS, "frame_id": "map"},
                                       False)):
                    reply = await call(client, "execute_skill", {
                        "skill_id": GEOMETRY_ID, "context_id": cid,
                        "inputs": inputs}, self)
                    self.assertIsNone(reply["error"])
                    result = reply["result"]
                    self.assertEqual(result["status"], "success")
                    self.assertEqual(result["outputs"]["valid"], valid)
                    self.assertTrue(result["verification"]["passed"])
                    self.assertTrue(all(result["verification"]["checks"].values()))
                    trace = await call(client, "get_execution_trace",
                                       {"run_id": reply["run_id"]}, self)
                    self.assertEqual(trace["steps"][0]["status"], "success")
                    self.assertEqual(trace["steps"][0]["outputs"], result["outputs"])
            finally:
                await call(client, "close_context", {"context_id": cid}, self)

        async with session_for("tests.integration.verify_fault_server_v1_v3") as client:
            await exercise(client)


if __name__ == "__main__":
    unittest.main()