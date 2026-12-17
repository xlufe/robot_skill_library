"""Batch 1.3 真实 MCP stdio：正常共面点、逆序特征值故障注入与历史七反例。"""
from contextlib import asynccontextmanager
import os
import sys
import unittest

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from tests.integration.test_mcp_protocol import PROJECT_ROOT, call, with_session

PLANE_ID = "perception.segment_plane"
GEOMETRY_ID = "perception.estimate_object_geometry_from_points"
THREE_COPLANAR = [[0., 0., 0.], [1., 0., 1.], [0., 1., 1.]]
PLANE_POINTS = [[0., 0., 1.], [0., 1., 1.], [1., 0., 1.]]
BOX_POINTS = [[x + 1., y - 2., z + .5]
              for x in (-1., 1.) for y in (-1.5, 1.5) for z in (-2., 2.)]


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


class GeometryVerifyMcpBatch13Tests(unittest.IsolatedAsyncioTestCase):
    async def test_normal_three_coplanar_points_default_server_success(self):
        async def exercise(client, _):
            cid = (await call(client, "create_context", {}, self))["context_id"]
            try:
                reply = await call(client, "execute_skill", {
                    "skill_id": GEOMETRY_ID, "context_id": cid,
                    "inputs": {"points": THREE_COPLANAR, "frame_id": "map"}}, self)
                self.assertIsNone(reply["error"])
                result = reply["result"]
                self.assertEqual(result["status"], "success")
                outputs = result["outputs"]
                self.assertFalse(outputs["valid"])
                self.assertFalse(outputs["geometry_reliable"])
                self.assertEqual(outputs["failure_reason"], "rank_deficient")
                self.assertEqual(outputs["degeneracy_type"], "coplanar")
                self.assertAlmostEqual(outputs["dimensions_m"][2],
                                       1.1102230246251565e-16, places=30)
                self.assertAlmostEqual(outputs["rms_thickness_m"],
                                       1.1933953349202769e-16, places=30)
                self.assertTrue(result["verification"]["passed"])
                self.assertTrue(all(result["verification"]["checks"].values()))
                self.assertIn("verify: passed", result["logs"])
                trace = await call(client, "get_execution_trace",
                                   {"run_id": reply["run_id"]}, self)
                step = trace["steps"][0]
                self.assertEqual(step["skill_id"], GEOMETRY_ID)
                self.assertEqual(step["status"], "success")
                self.assertEqual(step["status"], result["status"])
                self.assertEqual(step["outputs"], result["outputs"])
                self.assertEqual(step["verification"], result["verification"])
                self.assertIn("verify: passed", step["logs"])
            finally:
                await call(client, "close_context", {"context_id": cid}, self)

        await with_session(exercise)

    async def test_fault_injection_eigen_order_and_historical_seven(self):
        async def exercise(client):
            cid = (await call(client, "create_context", {}, self))["context_id"]
            try:
                # 正常有效输出仍为 success。
                ok_reply = await call(client, "execute_skill", {
                    "skill_id": GEOMETRY_ID, "context_id": cid,
                    "inputs": {"points": BOX_POINTS, "frame_id": "map"}}, self)
                self.assertEqual(ok_reply["result"]["status"], "success")
                self.assertTrue(ok_reply["result"]["outputs"]["valid"])
                self.assertTrue(all(ok_reply["result"]["verification"]["checks"].values()))

                faults = [
                    (GEOMETRY_ID, {"points": BOX_POINTS,
                                   "frame_id": "fault:eigenvalues_ascending"}),
                    # 历史 Batch 1.2 四个反例
                    (PLANE_ID, {"points": PLANE_POINTS,
                                "frame_id": "fault:segment_valid_reason",
                                "distance_threshold_m": .001}),
                    (PLANE_ID, {"points": [[0., 0., 0.], [1., 0., 0.]],
                                "frame_id": "fault:segment_two_points_unique99",
                                "distance_threshold_m": .001}),
                    (GEOMETRY_ID, {"points": BOX_POINTS,
                                   "frame_id": "fault:geometry_rel_zero"}),
                    (GEOMETRY_ID, {"points": BOX_POINTS,
                                   "frame_id": "fault:geometry_res_gt_thickness"}),
                    # 历史 V1/V2/V3 三个反例
                    (GEOMETRY_ID, {"points": BOX_POINTS,
                                   "frame_id": "fault:v1_zero_dimensions"}),
                    (GEOMETRY_ID, {"points": BOX_POINTS,
                                   "frame_id": "fault:v2_rms_inconsistent"}),
                    (GEOMETRY_ID, {"points": BOX_POINTS,
                                   "frame_id": "fault:v3_zero_eigenvalues"}),
                ]
                for sid, inputs in faults:
                    with self.subTest(marker=inputs["frame_id"]):
                        reply = await call(client, "execute_skill", {
                            "skill_id": sid, "context_id": cid,
                            "inputs": inputs}, self)
                        result = reply["result"]
                        self.assertEqual(result["status"], "verification_failed")
                        self.assertIsNotNone(reply["error"])
                        self.assertTrue(reply["error"]["message"])
                        self.assertTrue(result["verification"]["passed"])
                        self.assertFalse(result["verification"]["checks"]["geometry"])
                        self.assertFalse(all(result["verification"]["checks"].values()))
                        self.assertIn("verify: failed", result["logs"])
                        trace = await call(client, "get_execution_trace",
                                           {"run_id": reply["run_id"]}, self)
                        step = trace["steps"][0]
                        self.assertEqual(step["skill_id"], sid)
                        self.assertEqual(step["status"], "verification_failed")
                        self.assertEqual(step["status"], result["status"])
                        self.assertEqual(step["verification"], result["verification"])
                        self.assertEqual(step["outputs"], result["outputs"])
                        self.assertIn("verify: failed", step["logs"])
                        self.assertEqual(step["inputs"]["frame_id"],
                                         inputs["frame_id"])
            finally:
                await call(client, "close_context", {"context_id": cid}, self)

        async with session_for("tests.integration.verify_fault_server_batch1_3") as client:
            await exercise(client)


if __name__ == "__main__":
    unittest.main()