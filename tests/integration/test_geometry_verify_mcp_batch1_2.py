"""Batch 1.2 真实 MCP stdio 验证器一致性测试。

覆盖独立验收 4 个反例的错误注入、正常有效/退化输出、ExecutionTrace 与
最终执行状态一致性，并区分正常几何无效（success + valid=false）与验证器
拦截输出错误（verification_failed）。
"""
from contextlib import asynccontextmanager
import os
import sys
import unittest

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from tests.integration.test_mcp_protocol import (
    EXPECTED_TOOLS, PROJECT_ROOT, call, with_session,
)

PLANE_ID = "perception.segment_plane"
GEOMETRY_ID = "perception.estimate_object_geometry_from_points"
PLANE_POINTS = [[0., 0., 1.], [0., 1., 1.], [1., 0., 1.]]
BOX_POINTS = [[x, y, z] for x in (-1., 1.) for y in (-1.5, 1.5) for z in (-2., 2.)]
BOX_POINTS = [[x + 1., y - 2., z + .5] for x, y, z in BOX_POINTS]
COPLANAR_POINTS = [[x, y, .5] for x in range(-2, 3) for y in range(-2, 3)]
SLAB_POINTS = [[u, v, z] for u in (-.5, -.25, 0., .25, .5)
               for v in (-.5, -.25, 0., .25, .5) for z in (-.0005, .0005)]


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


class GeometryVerifyMcpBatch12Tests(unittest.IsolatedAsyncioTestCase):
    async def _normal_case(self, client, cid, sid, inputs):
        reply = await call(client, "execute_skill", {
            "skill_id": sid, "inputs": inputs, "context_id": cid}, self)
        self.assertIsNone(reply["error"])
        result = reply["result"]
        self.assertEqual(result["status"], "success")
        self.assertTrue(result["verification"]["passed"])
        self.assertTrue(all(result["verification"]["checks"].values()),
                        result["verification"]["checks"])
        self.assertIn("verify: passed", result["logs"])
        self.assertEqual(result["provenance"]["execution_source"], "computation")
        trace = await call(client, "get_execution_trace",
                           {"run_id": reply["run_id"]}, self)
        self.assertEqual(len(trace["steps"]), 1)
        step = trace["steps"][0]
        self.assertEqual(step["skill_id"], sid)
        self.assertEqual(step["status"], result["status"])
        self.assertEqual(step["outputs"], result["outputs"])
        self.assertEqual(step["verification"], result["verification"])
        self.assertEqual(step["provenance"]["execution_source"], "computation")
        self.assertIn("verify: passed", step["logs"])
        return result

    async def test_normal_valid_and_degenerate_results_over_stdio(self):
        async def exercise(client, _):
            tools = await client.list_tools()
            self.assertEqual({t.name for t in tools.tools}, EXPECTED_TOOLS)
            listed = await call(client, "list_skills", {}, self)
            self.assertEqual(len(listed["skills"]), 78)
            cid = (await call(client, "create_context", {}, self))["context_id"]
            try:
                valid_plane = await self._normal_case(client, cid, PLANE_ID, {
                    "points": PLANE_POINTS + [[1., 1., 1.], PLANE_POINTS[0], [0., 0., 5.]],
                    "frame_id": "map", "distance_threshold_m": .001,
                    "iterations": 64, "seed": 0})
                self.assertTrue(valid_plane["outputs"]["valid"])
                outs = valid_plane["outputs"]
                self.assertEqual(outs["unique_point_count"], 5)
                self.assertEqual(outs["duplicate_point_count"], 1)
                self.assertEqual(len(outs["inlier_indices"]) + len(outs["outlier_indices"]), 6)
                self.assertEqual(outs["outlier_indices"], [5])

                insufficient = await self._normal_case(client, cid, PLANE_ID, {
                    "points": [[0., 0., 0.], [1., 0., 0.]],
                    "frame_id": "map", "distance_threshold_m": .001})
                self.assertFalse(insufficient["outputs"]["valid"])
                self.assertEqual(insufficient["outputs"]["failure_reason"],
                                 "insufficient_points")
                self.assertEqual(insufficient["outputs"]["failure_detail"],
                                 "fewer_than_three_points")
                self.assertEqual(insufficient["outputs"]["unique_point_count"], 2)
                self.assertEqual(insufficient["outputs"]["duplicate_point_count"], 0)

                coincident = await self._normal_case(client, cid, PLANE_ID, {
                    "points": [[0., 0., 0.]] * 4, "frame_id": "map",
                    "distance_threshold_m": .001})
                self.assertFalse(coincident["outputs"]["valid"])
                self.assertEqual(coincident["outputs"]["failure_reason"], "duplicate_points")
                self.assertEqual(coincident["outputs"]["failure_detail"],
                                 "all_points_coincident")
                self.assertEqual(coincident["outputs"]["unique_point_count"], 1)
                self.assertEqual(coincident["outputs"]["duplicate_point_count"], 3)

                valid_geometry = await self._normal_case(client, cid, GEOMETRY_ID, {
                    "points": BOX_POINTS, "frame_id": "map"})
                self.assertTrue(valid_geometry["outputs"]["valid"])
                self.assertTrue(valid_geometry["outputs"]["geometry_reliable"])
                self.assertEqual(valid_geometry["outputs"]["degeneracy_type"], "none")
                self.assertIsNone(valid_geometry["outputs"]["measurement_resolution_m"])

                degenerate_geometry = await self._normal_case(client, cid, GEOMETRY_ID, {
                    "points": COPLANAR_POINTS, "frame_id": "map"})
                self.assertFalse(degenerate_geometry["outputs"]["valid"])
                self.assertEqual(degenerate_geometry["outputs"]["failure_reason"],
                                 "rank_deficient")
                self.assertEqual(degenerate_geometry["outputs"]["degeneracy_type"],
                                 "coplanar")
                self.assertEqual(degenerate_geometry["outputs"]["thickness_observability"],
                                 "degenerate_rank")

                resolution_degenerate = await self._normal_case(client, cid, GEOMETRY_ID, {
                    "points": SLAB_POINTS, "frame_id": "map",
                    "measurement_resolution_m": {"value": 0.01, "unit": "m"}})
                self.assertFalse(resolution_degenerate["outputs"]["valid"])
                self.assertEqual(resolution_degenerate["outputs"]["failure_reason"],
                                 "thickness_below_measurement_resolution")
                self.assertEqual(
                    resolution_degenerate["outputs"]["thickness_observability"],
                    "below_measurement_resolution")
            finally:
                await call(client, "close_context", {"context_id": cid}, self)

        await with_session(exercise)

    async def test_fault_injection_caught_as_verification_failed_over_stdio(self):
        async def exercise(client, _):
            tools = await client.list_tools()
            self.assertEqual(len(tools.tools), 9)
            cid = (await call(client, "create_context", {}, self))["context_id"]
            try:
                cases = [
                    (PLANE_ID, {
                        "points": PLANE_POINTS, "frame_id": "fault:segment_valid_reason",
                        "distance_threshold_m": .001}),
                    (PLANE_ID, {
                        "points": [[0., 0., 0.], [1., 0., 0.]],
                        "frame_id": "fault:segment_two_points_unique99",
                        "distance_threshold_m": .001}),
                    (PLANE_ID, {
                        "points": PLANE_POINTS, "frame_id": "fault:segment_count_mismatch",
                        "distance_threshold_m": .001}),
                    (PLANE_ID, {
                        "points": [[0., 0., 0.], [1., 0., 0.]],
                        "frame_id": "fault:segment_bad_detail",
                        "distance_threshold_m": .001}),
                    (GEOMETRY_ID, {
                        "points": BOX_POINTS, "frame_id": "fault:geometry_rel_zero"}),
                    (GEOMETRY_ID, {
                        "points": BOX_POINTS, "frame_id": "fault:geometry_res_gt_thickness"}),
                    (GEOMETRY_ID, {
                        "points": BOX_POINTS,
                        "frame_id": "fault:geometry_bad_observability"}),
                    (GEOMETRY_ID, {
                        "points": BOX_POINTS, "frame_id": "fault:geometry_bad_reliable"}),
                ]
                for sid, inputs in cases:
                    with self.subTest(marker=inputs["frame_id"]):
                        reply = await call(client, "execute_skill", {
                            "skill_id": sid, "inputs": inputs, "context_id": cid}, self)
                        result = reply["result"]
                        self.assertEqual(result["status"], "verification_failed")
                        self.assertIsNotNone(reply["error"])
                        self.assertTrue(reply["error"]["message"])
                        self.assertTrue(result["verification"]["passed"])
                        self.assertFalse(all(result["verification"]["checks"].values()))
                        self.assertFalse(result["verification"]["checks"]["geometry"])
                        self.assertIn("verify: failed", result["logs"])
                        self.assertEqual(result["provenance"]["execution_source"],
                                         "computation")
                        trace = await call(client, "get_execution_trace",
                                           {"run_id": reply["run_id"]}, self)
                        self.assertEqual(len(trace["steps"]), 1)
                        step = trace["steps"][0]
                        self.assertEqual(step["skill_id"], sid)
                        self.assertEqual(step["status"], "verification_failed")
                        self.assertEqual(step["status"], result["status"])
                        self.assertEqual(step["verification"], result["verification"])
                        self.assertFalse(step["verification"]["checks"]["geometry"])
                        self.assertEqual(step["outputs"], result["outputs"])
                        self.assertIn("verify: failed", step["logs"])
                        self.assertEqual(step["inputs"]["frame_id"], inputs["frame_id"])

                # 同一故障服务器普通 frame_id 无注入时仍应通过验证并保持 success。
                normal_plane = await self._normal_case(client, cid, PLANE_ID, {
                    "points": PLANE_POINTS, "frame_id": "map",
                    "distance_threshold_m": .001})
                self.assertTrue(normal_plane["outputs"]["valid"])
                normal_geo = await self._normal_case(client, cid, GEOMETRY_ID, {
                    "points": BOX_POINTS, "frame_id": "map"})
                self.assertTrue(normal_geo["outputs"]["valid"])
            finally:
                await call(client, "close_context", {"context_id": cid}, self)

        async with session_for("tests.integration.verify_fault_server_batch1_2") as client:
            await exercise(client, None)

    async def test_trace_matches_status_for_failed_and_geometric_invalid(self):
        async def exercise(client, _):
            cid = (await call(client, "create_context", {}, self))["context_id"]
            try:
                # 代码/参数执行失败：status=failed，trace 记录异常。
                failed_reply = await call(client, "execute_skill", {
                    "skill_id": GEOMETRY_ID, "context_id": cid,
                    "inputs": {"points": BOX_POINTS, "frame_id": "map",
                               "measurement_resolution_m": -1.0}}, self)
                self.assertEqual(failed_reply["result"]["status"], "failed")
                self.assertEqual(failed_reply["result"]["error_code"], "VALIDATION_ERROR")
                self.assertEqual(failed_reply["error"]["error_code"], "VALIDATION_ERROR")
                self.assertEqual(failed_reply["error"]["code"], "validation_error")
                trace = await call(client, "get_execution_trace",
                                   {"run_id": failed_reply["run_id"]}, self)
                step = trace["steps"][0]
                self.assertEqual(step["skill_id"], GEOMETRY_ID)
                self.assertEqual(step["status"], "failed")
                self.assertEqual(step["status"], failed_reply["result"]["status"])
                self.assertIn("ValidationError", step["error_type"])
                self.assertTrue(step["error"])
                self.assertEqual(step["inputs"]["measurement_resolution_m"], -1.0)

                # 正常算法判定几何无效：status=success + valid=false + 全部 verify 通过。
                invalid_geo = await self._normal_case(client, cid, GEOMETRY_ID, {
                    "points": COPLANAR_POINTS, "frame_id": "map"})
                self.assertFalse(invalid_geo["outputs"]["valid"])
                self.assertEqual(invalid_geo["status"], "success")

                # 验证器发现错误输出：与上面两种状态严格区分。
                fault_reply = await call(client, "execute_skill", {
                    "skill_id": GEOMETRY_ID, "context_id": cid,
                    "inputs": {"points": BOX_POINTS, "frame_id": "fault:geometry_rel_zero"}},
                    self)
                self.assertEqual(fault_reply["result"]["status"], "verification_failed")
            finally:
                await call(client, "close_context", {"context_id": cid}, self)

        async with session_for("tests.integration.verify_fault_server_batch1_2") as client:
            await exercise(client, None)


if __name__ == "__main__":
    unittest.main()