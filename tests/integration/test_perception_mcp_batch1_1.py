"""Batch 1.1 七个感知几何技能的 MCP stdio 协议级复核。

所有调用均通过真实本地 MCP stdio 子进程完成；仅使用公开 9 个工具。
另启动测试专用破坏输出服务器，通过完整链验证 verify() 失败会变成
verification_failed 并保留在 ExecutionTrace 中。
"""
from contextlib import asynccontextmanager
import os
import sys
import unittest

import numpy as np

from tests.integration.test_mcp_protocol import (
    EXPECTED_TOOLS, PROJECT_ROOT, call, payload, with_session,
)
from common.pointcloud.processing import segment_plane
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

NAMES = ("project_points", "unproject_pixels", "voxel_downsample", "pass_through_filter",
         "remove_outliers", "segment_plane", "estimate_object_geometry_from_points")
IDS = ["perception." + name for name in NAMES]
EXPECTED_FAILING_CHECKS = {
    "perception.project_points": "geometry",
    "perception.unproject_pixels": "alignment",
    "perception.voxel_downsample": "geometry",
    "perception.pass_through_filter": "alignment",
    "perception.remove_outliers": "geometry",
    "perception.segment_plane": "geometry",
    "perception.estimate_object_geometry_from_points": "geometry",
}


def assert_json_close(tc, actual, expected, path="$", allow_extra=False):
    if isinstance(expected, dict):
        tc.assertIsInstance(actual, dict, path)
        if allow_extra:
            tc.assertTrue(set(expected).issubset(set(actual)), path)
        else:
            tc.assertEqual(set(actual), set(expected), path)
        for key in expected:
            assert_json_close(tc, actual[key], expected[key], f"{path}.{key}", allow_extra)
    elif isinstance(expected, (list, tuple)):
        tc.assertIsInstance(actual, (list, tuple), path)
        tc.assertEqual(len(actual), len(expected), path)
        if expected and all(isinstance(x, (int, float)) and not isinstance(x, bool)
                            for x in expected):
            np.testing.assert_allclose(np.asarray(actual, dtype=float),
                                       np.asarray(expected, dtype=float),
                                       atol=1e-10, rtol=1e-10, err_msg=path)
        else:
            for i, (a, e) in enumerate(zip(actual, expected)):
                assert_json_close(tc, a, e, f"{path}[{i}]", allow_extra)
    elif isinstance(expected, bool) or expected is None or isinstance(expected, str):
        tc.assertEqual(actual, expected, path)
    elif isinstance(expected, float):
        tc.assertIsInstance(actual, (int, float), path)
        tc.assertAlmostEqual(float(actual), expected, places=10, msg=path)
    else:
        tc.assertEqual(actual, expected, path)


def server_params_for(module):
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    return StdioServerParameters(command=sys.executable,
                                 args=["-m", module],
                                 cwd=str(PROJECT_ROOT), env=env)


@asynccontextmanager
async def session_for(module):
    async with stdio_client(server_params_for(module), errlog=sys.stderr) as streams:
        async with ClientSession(*streams) as session:
            init = await session.initialize()
            yield session, init


class PerceptionMcpBatch11Tests(unittest.IsolatedAsyncioTestCase):
    async def test_discovery_compact_and_full_metadata_consistency(self):
        async def exercise(client, _):
            listed = await call(client, "list_skills",
                                {"domain": "perception", "level": "L2"}, self)
            listed_ids = {item["skill_id"] for item in listed["skills"]}
            self.assertTrue(set(IDS).issubset(listed_ids))
            for sid in IDS:
                with self.subTest(skill_id=sid):
                    found = await call(client, "search_skills", {"query": sid}, self)
                    self.assertEqual(found["skills"][0]["skill_id"], sid)
                    compact = await call(client, "get_skill_metadata",
                                         {"skill_id": sid, "mode": "compact"}, self)
                    full = await call(client, "get_skill_metadata",
                                      {"skill_id": sid, "mode": "full"}, self)
                    self.assertEqual(compact["metadata_mode"], "compact")
                    self.assertEqual(full["metadata_mode"], "full")
                    for key in ("skill_id", "name", "description", "domain", "level", "tags"):
                        self.assertEqual(compact[key], full[key], key)
                    self.assertEqual(compact["domain"], "perception")
                    self.assertEqual(compact["level"], "L2")
                    self.assertEqual(set(compact["inputs"]), set(full["parameters"]))
                    for name, spec in compact["inputs"].items():
                        real = full["parameters"][name]
                        self.assertEqual(spec["type_name"], real["type_name"])
                        self.assertEqual(spec["required"], real["required"])
                        self.assertEqual(spec["unit"], real["unit"])
                        self.assertEqual(spec["default"], real["default"])
                        self.assertEqual(spec["semantic"], real["semantic"])
                    self.assertEqual(set(compact["outputs"]), set(full["outputs"]))
                    for name, spec in compact["outputs"].items():
                        self.assertEqual(spec["type_name"], full["outputs"][name])
                        self.assertEqual(spec["semantics"], full["output_semantics"][name])
                        contract_out = full["agent_contract"]["outputs"][name]
                        self.assertEqual(spec["type_name"], contract_out["type_name"])
                        self.assertEqual(spec["semantics"], contract_out["semantics"])
                    self.assertTrue(full["math_formula"] and full["algorithm"])
                    self.assertTrue(full["examples"] and full["agent_contract"])
                    self.assertNotIn("examples", compact)
                    self.assertNotIn("math_formula", compact)
                    self.assertTrue(all(
                        p["contract_source"] == "skill_parameter"
                        for p in full["parameters"].values()))
            # 新增可选分辨率参数与诊断输出必须出现在 compact/full 契约中。
            geo = await call(client, "get_skill_metadata", {"skill_id": IDS[-1]}, self)
            res_param = geo["parameters"]["measurement_resolution_m"]
            self.assertFalse(res_param["required"])
            self.assertIsNone(res_param["default"])
            self.assertTrue(res_param["allows_none"])
            self.assertEqual(res_param["unit"], "m")
            for key in ("numerical_rank", "effective_rank", "independent_point_count",
                        "relative_thickness", "rms_thickness_m", "relative_thickness_floor",
                        "degeneracy_type", "geometry_reliable", "measurement_resolution_m",
                        "min_observable_thickness_m", "thickness_observability"):
                self.assertIn(key, geo["outputs"])
            plane = await call(client, "get_skill_metadata", {"skill_id": IDS[5]}, self)
            self.assertIn("唯一点", plane["description"])
            for key in ("failure_detail", "unique_point_count", "duplicate_point_count",
                        "degenerate_sample_count"):
                self.assertIn(key, plane["outputs"])
            compact = await call(client, "get_skill_metadata",
                                 {"skill_id": IDS[5], "mode": "compact"}, self)
            self.assertIn("failure_detail", compact["outputs"])
            tools = await client.list_tools()
            self.assertEqual({t.name for t in tools.tools}, EXPECTED_TOOLS)

        await with_session(exercise)

    async def test_numeric_outputs_and_trace_for_all_seven(self):
        async def exercise(client, _):
            ctx = await call(client, "create_context", {}, self)
            cid = ctx["context_id"]
            self.assertEqual(ctx["execution_mode"], "offline")
            self.assertFalse(ctx["robot_connected"])
            self.assertEqual(ctx["model_role"], "offline_computation_model")
            self.assertEqual(ctx["available_execution_backends"], ["computation"])
            self.addCleanup(lambda: None)
            try:
                full_meta = {}
                for sid in IDS:
                    full_meta[sid] = await call(client, "get_skill_metadata",
                                                {"skill_id": sid}, self)

                async def execute(sid, inputs):
                    reply = await call(client, "execute_skill", {
                        "skill_id": sid, "inputs": inputs, "context_id": cid}, self)
                    result = reply["result"]
                    self.assertIsNone(reply["error"], result)
                    self.assertEqual(result["status"], "success")
                    self.assertEqual(result["provenance"]["execution_source"], "computation")
                    self.assertEqual(result["provenance"]["validation_environment"], "offline")
                    self.assertEqual(result["provenance"]["execution_mode"], "computation")
                    self.assertEqual(result["source"], "mock")  # legacy compatibility field
                    self.assertNotIn("source", result["outputs"])
                    self.assertEqual(set(result["outputs"]),
                                     set(full_meta[sid]["outputs"]))
                    self.assertTrue(result["verification"]["passed"])
                    self.assertTrue(all(result["verification"]["checks"].values()))
                    trace = await call(client, "get_execution_trace",
                                       {"run_id": reply["run_id"]}, self)
                    self.assertEqual(len(trace["steps"]), 1)
                    step = trace["steps"][0]
                    self.assertEqual(step["skill_id"], sid)
                    self.assertEqual(step["status"], "success")
                    self.assertEqual(step["provenance"]["execution_source"], "computation")
                    assert_json_close(self, step["outputs"], result["outputs"], "trace.outputs")
                    assert_json_close(self, step["inputs"], inputs, "trace.inputs",
                                      allow_extra=True)
                    return result["outputs"]

                # 1. project_points：独立针孔公式预期像素、深度、掩码、原始索引。
                k = {"fx": 250., "fy": 200., "cx": 100., "cy": 80., "width": 200, "height": 160}
                pose = {"$type": "Pose", "position": [1., -2., 3.],
                        "orientation": [0., 0., 2 ** -.5, 2 ** -.5], "frame_id": "map"}
                out = await execute(IDS[0], {
                    "points": [[.8, -1.9, 5.], [1., -2., 4.], [1., -2., 2.]],
                    "frame_id": "map", "camera_intrinsics": k, "camera_pose": pose})
                np.testing.assert_allclose(out["pixels"], [[112.5, 100.], [100., 80.]], atol=1e-9)
                np.testing.assert_allclose(out["depth_m"], [2., 1.], atol=1e-12)
                self.assertEqual(out["indices"], [0, 1])
                self.assertEqual(out["valid_mask"], [True, True, False])
                self.assertEqual(out["frame_id"], "map")

                # 2. unproject_pixels：越界像素标无效，只输出有效行对应原始索引。
                k2 = {"fx": 100., "fy": 100., "cx": 50., "cy": 50., "width": 100, "height": 100}
                pose2 = {"$type": "Pose", "position": [0., 0., 0.],
                         "orientation": [0., 0., 0., 1.], "frame_id": "camera"}
                out = await execute(IDS[1], {
                    "pixels": [[75., 50.], [25., 25.], [150., 50.]],
                    "depth_m": [2., 4., 1.], "camera_intrinsics": k2,
                    "camera_pose": pose2})
                np.testing.assert_allclose(out["points"], [[.5, 0., 2.], [-1., -1., 4.]],
                                           atol=1e-12)
                self.assertEqual(out["indices"], [0, 1])
                self.assertEqual(out["valid_mask"], [True, True, False])

                # 3. voxel_downsample：质心、计数、体素键与点到体素映射。
                out = await execute(IDS[2], {
                    "points": [[-.2, 0, 0], [-.6, 0, 0], [0, 0, 0], [1, 1, 0], [.5, 0, 0]],
                    "frame_id": "map", "voxel_size_m": 1.})
                np.testing.assert_allclose(out["points"], [[-.4, 0, 0], [.25, 0, 0], [1, 1, 0]],
                                           atol=1e-12)
                self.assertEqual(out["counts"], [2, 2, 1])
                self.assertEqual(out["point_to_voxel"], [0, 0, 1, 2, 1])
                self.assertEqual(len(out["voxel_keys"]), 3)

                # 4. pass_through_filter：闭区间保留原始索引和掩码。
                points4 = [[1., 0., 0.], [2., 0., 0.], [3., 0., 0.]]
                out = await execute(IDS[3], {
                    "points": points4, "frame_id": "base", "axis": "x",
                    "minimum_m": 1., "maximum_m": 2.})
                self.assertEqual(out["indices"], [0, 1])
                self.assertEqual(out["valid_mask"], [True, True, False])
                np.testing.assert_allclose(out["points"], points4[:2], atol=0)

                # 5. remove_outliers：独立统计阈值与保留索引。
                points5 = [[0., 0., 0.], [1., 0., 0.], [2., 0., 0.], [12., 0., 0.]]
                out = await execute(IDS[4], {
                    "points": points5, "frame_id": "map", "k": 2})
                means = np.array([1.5, 1., 1.5, 10.5])
                threshold = float(means.mean() + means.std())
                np.testing.assert_allclose(out["mean_distances_m"], means, atol=1e-12)
                self.assertAlmostEqual(out["threshold_m"], threshold, places=12)
                self.assertEqual(out["indices"], [0, 1, 2])
                self.assertEqual(out["valid_mask"], [True, True, True, False])
                self.assertEqual(out["backend"], "numpy")
                np.testing.assert_allclose(out["points"], points5[:3], atol=0)

                # 6. segment_plane：重复点允许、平面方程、原始索引分区。
                rng = np.random.default_rng(31)
                xy = rng.uniform(-1, 1, (30, 2))
                plane = np.column_stack([xy, .2 * xy[:, 0] - .3 * xy[:, 1] + .5])
                dup = plane[:5]
                outlier = np.array([[0., 0., 5.]])
                cloud = np.vstack([plane, dup, outlier])
                plane_inputs = {
                    "points": cloud.tolist(), "frame_id": "map",
                    "distance_threshold_m": 1e-5, "iterations": 64, "seed": 7}
                out = await execute(IDS[5], plane_inputs)
                self.assertTrue(out["valid"])
                self.assertEqual(out["failure_detail"], "")
                self.assertEqual(out["unique_point_count"], 31)
                self.assertEqual(out["duplicate_point_count"], 5)
                normal_expected = np.array([-.2, .3, 1.]) / np.sqrt(1.13)
                np.testing.assert_allclose(out["normal"], normal_expected, atol=1e-9)
                np.testing.assert_allclose(out["plane"], np.r_[normal_expected, -.5 / np.sqrt(1.13)],
                                           atol=1e-9)
                inl, outl = out["inlier_indices"], out["outlier_indices"]
                self.assertEqual(sorted(inl + outl), list(range(len(cloud))))
                self.assertFalse(set(inl) & set(outl))
                self.assertIn(len(cloud) - 1, outl)
                residual = np.abs(cloud @ np.asarray(out["normal"]) + out["plane"][3])
                self.assertTrue(np.all(residual[inl] <= 1e-5))
                self.assertTrue(np.all(residual[outl] > 1e-5))
                direct = segment_plane(cloud, "map", 1e-5, iterations=64, seed=7)
                np.testing.assert_allclose(out["normal"], direct["normal"], atol=1e-12)
                np.testing.assert_allclose(out["plane"], direct["plane"], atol=1e-12)
                self.assertEqual(out["inlier_indices"], direct["inlier_indices"].tolist())
                self.assertEqual(out["outlier_indices"], direct["outlier_indices"].tolist())
                self.assertAlmostEqual(out["rms_m"], direct["rms_m"], places=12)
                repeated = await execute(IDS[5], plane_inputs)
                self.assertEqual(repeated["plane"], out["plane"])
                self.assertEqual(repeated["inlier_indices"], out["inlier_indices"])

                # 7. estimate_object_geometry_from_points：数值与诊断字段。
                from itertools import product
                box = np.array(list(product([-1., 1.], [-1.5, 1.5], [-2., 2.]))) + [1., -2., .5]
                out = await execute(IDS[6], {"points": box.tolist(), "frame_id": "map"})
                self.assertTrue(out["valid"])
                self.assertTrue(out["geometry_reliable"])
                self.assertEqual(out["degeneracy_type"], "none")
                self.assertEqual(out["failure_reason"], "")
                self.assertEqual(out["rank"], 3)
                self.assertEqual(out["numerical_rank"], 3)
                self.assertEqual(out["effective_rank"], 3)
                self.assertEqual(out["independent_point_count"], 8)
                self.assertEqual(out["thickness_observability"], "above_numerical_floor")
                self.assertIsNone(out["measurement_resolution_m"])
                np.testing.assert_allclose(np.sort(out["dimensions_m"]), [2., 3., 4.], atol=1e-9)
                np.testing.assert_allclose(out["centroid_m"], [1., -2., .5], atol=1e-12)
                slab = []
                x = np.linspace(-.5, .5, 7)
                y = np.linspace(-.5, .5, 7)
                for u in x:
                    for v in y:
                        slab.extend([[u, v, .0005], [u, v, -.0005]])
                out = await execute(IDS[6], {
                    "points": slab, "frame_id": "map",
                    "measurement_resolution_m": {"value": 0.01, "unit": "m"}})
                self.assertFalse(out["valid"])
                self.assertEqual(out["failure_reason"], "thickness_below_measurement_resolution")
                self.assertEqual(out["degeneracy_type"], "coplanar")
                self.assertEqual(out["measurement_resolution_m"], 0.01)
                self.assertEqual(out["thickness_observability"], "below_measurement_resolution")
            finally:
                await call(client, "close_context", {"context_id": cid}, self)

        await with_session(exercise)

    async def test_geometry_invalid_is_success_while_validation_is_failure(self):
        async def exercise(client, _):
            cid = (await call(client, "create_context", {}, self))["context_id"]
            try:
                # 全部点重合：几何无解 valid=false，但调用本身成功且无 error。
                reply = await call(client, "execute_skill", {
                    "skill_id": IDS[5], "context_id": cid,
                    "inputs": {"points": [[0, 0, 0]] * 5, "frame_id": "map",
                               "distance_threshold_m": .1}}, self)
                self.assertIsNone(reply["error"])
                out = reply["result"]["outputs"]
                self.assertEqual(reply["result"]["status"], "success")
                self.assertFalse(out["valid"])
                self.assertEqual(out["failure_reason"], "duplicate_points")
                self.assertEqual(out["failure_detail"], "all_points_coincident")
                self.assertEqual(out["unique_point_count"], 1)
                self.assertEqual(out["duplicate_point_count"], 4)
                self.assertIsNone(out["plane"])
                self.assertIsNone(out["normal"])
                self.assertEqual(out["inlier_indices"], [])
                self.assertEqual(out["outlier_indices"], [0, 1, 2, 3, 4])
                trace = await call(client, "get_execution_trace",
                                   {"run_id": reply["run_id"]}, self)
                self.assertEqual(trace["steps"][0]["status"], "success")
                self.assertEqual(trace["steps"][0]["outputs"]["valid"], False)

                # 代码执行失败：参数非法返回 failed / VALIDATION_ERROR，且 trace 可追溯异常。
                bad = await call(client, "execute_skill", {
                    "skill_id": IDS[2], "context_id": cid,
                    "inputs": {"points": [[0, 0, 1]], "frame_id": "map",
                               "voxel_size_m": 0}}, self)
                self.assertEqual(bad["result"]["status"], "failed")
                self.assertEqual(bad["result"]["error_code"], "VALIDATION_ERROR")
                self.assertEqual(bad["error"]["error_code"], "VALIDATION_ERROR")
                self.assertEqual(bad["error"]["code"], "validation_error")
                self.assertTrue(bad["error"]["message"])
                self.assertEqual(bad["result"]["provenance"]["execution_source"], "computation")
                tr = await call(client, "get_execution_trace", {"run_id": bad["run_id"]}, self)
                step = tr["steps"][0]
                self.assertEqual(step["status"], "failed")
                self.assertIn("ValidationError", step["error_type"])
                self.assertTrue(step["error"])
                self.assertEqual(step["skill_id"], IDS[2])
                self.assertEqual(step["inputs"]["voxel_size_m"], 0)

                # 未声明输入参数与错误 JSON 数组值在服务解码层拒绝。
                extra = await call(client, "execute_skill", {
                    "skill_id": IDS[5], "context_id": cid,
                    "inputs": {"points": [[0, 0, 0]], "frame_id": "m",
                               "distance_threshold_m": .1, "unexpected": 1}}, self)
                self.assertEqual(extra["result"]["status"], "failed")
                self.assertEqual(extra["error"]["error_code"], "VALIDATION_ERROR")
                self.assertIsNotNone(extra["run_id"])
                tr_extra = await call(client, "get_execution_trace",
                                      {"run_id": extra["run_id"]}, self)
                self.assertEqual(tr_extra["steps"][0]["status"], "failed")
                self.assertIn("unexpected", tr_extra["steps"][0]["inputs"])
                bad_value = await call(client, "execute_skill", {
                    "skill_id": IDS[0], "context_id": cid,
                    "inputs": {"points": [["x", 0, 0]], "frame_id": "map",
                               "camera_intrinsics": {"fx": 1, "fy": 1, "cx": 0, "cy": 0},
                               "camera_pose": {"$type": "Pose", "position": [0, 0, 0],
                                               "orientation": [0, 0, 0, 1],
                                               "frame_id": "map"}}}, self)
                self.assertEqual(bad_value["result"]["status"], "failed")
                self.assertEqual(bad_value["error"]["error_code"], "VALIDATION_ERROR")

                # 单位不匹配显式拒绝；合法单位包装可正确解码并参与计算。
                for sid in IDS:
                    missing = await call(client, "execute_skill", {
                        "skill_id": sid, "inputs": {}, "context_id": cid}, self)
                    self.assertEqual(missing["result"]["status"], "failed")
                    self.assertEqual(missing["error"]["error_code"], "VALIDATION_ERROR")
                wrong_unit = await call(client, "execute_skill", {
                    "skill_id": IDS[2], "context_id": cid,
                    "inputs": {"points": [[0, 0, 1]], "frame_id": "map",
                               "voxel_size_m": {"value": 1, "unit": "mm"}}}, self)
                self.assertEqual(wrong_unit["result"]["status"], "failed")
                self.assertEqual(wrong_unit["error"]["error_code"], "VALIDATION_ERROR")
            finally:
                await call(client, "close_context", {"context_id": cid}, self)

        await with_session(exercise)

    async def test_corrupt_outputs_are_intercepted_through_full_mcp_chain(self):
        async def exercise(client, _):
            tools = (await client.list_tools()).tools
            self.assertEqual({t.name for t in tools}, EXPECTED_TOOLS)
            cid = (await call(client, "create_context", {}, self))["context_id"]
            try:
                for sid in IDS:
                    with self.subTest(skill_id=sid):
                        meta = await call(client, "get_skill_metadata", {"skill_id": sid}, self)
                        inputs = meta["examples"][0]["inputs"]
                        reply = await call(client, "execute_skill", {
                            "skill_id": sid, "inputs": inputs, "context_id": cid}, self)
                        result = reply["result"]
                        self.assertEqual(result["status"], "verification_failed")
                        self.assertFalse(result["status"] == "success")
                        self.assertIsNotNone(reply["error"])
                        self.assertTrue(reply["error"]["message"])
                        self.assertEqual(result["verification"]["passed"], True)
                        checks = result["verification"]["checks"]
                        self.assertEqual(checks[EXPECTED_FAILING_CHECKS[sid]], False)
                        self.assertFalse(all(checks.values()))
                        self.assertIn("verify: failed", result["logs"])
                        trace = await call(client, "get_execution_trace",
                                           {"run_id": reply["run_id"]}, self)
                        step = trace["steps"][0]
                        self.assertEqual(step["skill_id"], sid)
                        self.assertEqual(step["status"], "verification_failed")
                        self.assertEqual(step["verification"]["checks"][
                            EXPECTED_FAILING_CHECKS[sid]], False)
                        assert_json_close(self, step["outputs"], result["outputs"],
                                          "corrupt.outputs")
                        assert_json_close(self, step["inputs"], inputs, "corrupt.inputs",
                                          allow_extra=True)
                        self.assertIn("verify: failed", step["logs"])
            finally:
                await call(client, "close_context", {"context_id": cid}, self)

        async with session_for("tests.integration.corrupt_geometry_server") as (client, _):
            await exercise(client, None)


if __name__ == "__main__":
    unittest.main()