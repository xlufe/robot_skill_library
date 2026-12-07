"""V9.2 §6.1 三维技能 Metadata / MCP 契约测试。"""
import asyncio
import json
import os
import sys
import unittest
from pathlib import Path

import numpy as np

from core import Pose, RobotModel
from examples._setup import ALL_CLASSES, build_system
from robot_skill_mcp import catalog
from robot_skill_mcp.codec import encode
from robot_skill_mcp.service import SkillService
from runtime import SkillRegistry

from tests.unit.kinematics_3d_fixtures import m3, mixed_rp, spatial_3dof, spatial_6dof

SKILL_IDS = {
    "fk": "common.kinematics.forward_kinematics_3d",
    "ik": "common.kinematics.inverse_kinematics_3d",
    "jac": "common.kinematics.compute_jacobian_6d",
    "reach": "common.kinematics.check_reachability_3d",
    "limits": "common.kinematics.check_joint_limits",
}


class TestMetadata3D(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.registry = SkillRegistry()
        for skill_class in ALL_CLASSES:
            cls.registry.register(skill_class())

    def test_23_metadata_counts_and_semantics(self):
        """V9.2 test 23：五张接口卡的 ID、输入/输出、语义与示例。"""
        expected = {
            "fk": (2, 3), "ik": (17, 31), "jac": (6, 15),
            "reach": (13, 25), "limits": (3, 2),
        }
        for key, skill_id in SKILL_IDS.items():
            with self.subTest(skill=skill_id):
                meta = self.registry.get(skill_id).metadata
                self.assertEqual(meta.skill_id, skill_id)
                params = catalog.parameters(meta)
                self.assertEqual(len(params), expected[key][0])
                self.assertEqual(len(meta.outputs), expected[key][1])
                self.assertEqual(len(meta.output_semantics), len(meta.outputs))
                for name in meta.outputs:
                    self.assertTrue(meta.output_semantics.get(name, "").strip(), name)
                self.assertTrue(meta.math_formula.strip())
                self.assertTrue(meta.algorithm.strip())
                self.assertTrue(meta.exceptions)
                self.assertTrue(meta.examples)
                self.assertTrue(meta.frame_requirement.strip())
                self.assertTrue(meta.scope.strip())
                self.assertTrue(meta.success_criteria)
                for spec in meta.parameter_specs:
                    self.assertTrue(spec.type_name.strip())
                    self.assertIsNotNone(spec.description)

    def test_18_return_keys_match_metadata(self):
        """V9.2 test 18：运行时输出键集合与 Metadata 声明一致。"""
        registry, executor, context, adapter = build_system()
        model = spatial_3dof()
        cases = [
            ("fk", {"joint_positions": np.zeros(3), "robot_model": model}),
            ("jac", {"joint_positions": np.zeros(3), "robot_model": model}),
            ("limits", {"joint_positions": np.zeros(3), "robot_model": model}),
            ("ik", {"target_pose": Pose([0.3, 0.2, 0], [0, 0, 0, 1], "base"),
                    "robot_model": model, "random_starts": 0}),
            ("reach", {"target_pose": Pose([0.3, 0.2, 0], [0, 0, 0, 1], "base"),
                       "robot_model": model, "random_starts": 0, "timeout_s": 5}),
        ]
        for key, inputs in cases:
            with self.subTest(skill=key):
                result = executor.execute(SKILL_IDS[key], inputs)
                self.assertTrue(result.success, result.error)
                meta = registry.get(SKILL_IDS[key]).metadata
                self.assertEqual(set(result.outputs), set(meta.outputs))
        # IK 非收敛状态同样返回固定键集合
        failure = executor.execute(SKILL_IDS["ik"], {
            "target_pose": Pose([10, 0, 0], [0, 0, 0, 1], "base"),
            "robot_model": model, "random_starts": 0,
        })
        self.assertTrue(failure.success, failure.error)  # 正常评估结果
        self.assertEqual(failure.outputs["status"], "GEOMETRICALLY_UNREACHABLE")
        self.assertEqual(set(failure.outputs), set(
            registry.get(SKILL_IDS["ik"]).metadata.outputs))


class TestMCPService3D(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.registry = SkillRegistry()
        for skill_class in ALL_CLASSES:
            cls.registry.register(skill_class())
        cls.service = SkillService(registry=cls.registry, execution_mode="offline")
        cls.model = spatial_3dof()

    def test_discovery_metadata_and_execute(self):
        """MCP list/search/metadata/execute 对四个新技能可用。"""
        listed = self.service.list_skills(domain="common")
        ids = {item["skill_id"] for item in listed["skills"]}
        for skill_id in SKILL_IDS.values():
            self.assertIn(skill_id, ids)
        searched = self.service.search_skills("forward_kinematics_3d")
        self.assertIn(SKILL_IDS["fk"], {item["skill_id"] for item in searched["skills"]})
        compact = self.service.get_skill_metadata(SKILL_IDS["fk"], mode="compact")
        full = self.service.get_skill_metadata(SKILL_IDS["ik"], mode="full")
        self.assertEqual(compact["metadata_mode"], "compact")
        self.assertEqual(len(compact["outputs"]), 3)
        self.assertEqual(len(full["outputs"]), 31)
        self.assertIn("parameters", full)
        ctx = self.service.create_context()
        executed = self.service.execute_skill(
            SKILL_IDS["fk"],
            {"joint_positions": [0, 0, 0], "robot_model": encode(self.model)},
            ctx["context_id"],
        )
        self.assertIsNotNone(executed["run_id"])
        self.assertEqual(executed["result"]["status"], "success")
        self.assertEqual(executed["result"]["outputs"]["end_effector_pose"]["frame_id"],
                         self.model.base_frame)
        # 错误输入返回结构化错误
        bad = self.service.execute_skill(
            SKILL_IDS["fk"], {"joint_positions": [0, 0]}, ctx["context_id"])
        self.assertIsNotNone(bad["error"])
        self.assertEqual(bad["error"]["error_code"], "VALIDATION_ERROR")
        self.service.close_context(ctx["context_id"])

    def test_codec_serial_chain_roundtrip(self):
        """MCP 编解码保持 serial_chain 的 joints/order/frame。"""
        payload = encode(spatial_6dof())
        self.assertEqual(payload["joints"][0]["$type"], "JointModel")
        decoded = self.service.registry  # keep service alive; decode via public tool path
        from robot_skill_mcp.codec import decode
        model = decode(payload, "RobotModel")
        self.assertEqual(model.joint_names, spatial_6dof().joint_names)
        self.assertEqual(model.kinematics_type, "serial_chain")
        np.testing.assert_allclose(model.joint_lower, spatial_6dof().joint_lower)


PROJECT_ROOT = Path(__file__).resolve().parents[2]


class TestMCPProtocol3D(unittest.IsolatedAsyncioTestCase):
    async def test_protocol_discovery_and_execution(self):
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        env = dict(os.environ)
        env["PYTHONUNBUFFERED"] = "1"
        params = StdioServerParameters(
            command=sys.executable, args=["-m", "robot_skill_mcp"],
            cwd=str(PROJECT_ROOT), env=env)

        async with stdio_client(params, errlog=sys.stderr) as streams:
            async with ClientSession(*streams) as session:
                await session.initialize()

                async def call(name, arguments):
                    result = await session.call_tool(name, arguments)
                    self.assertFalse(result.isError, result)
                    structured = getattr(result, "structuredContent", None)
                    if structured:
                        return structured
                    for block in result.content:
                        if getattr(block, "text", None):
                            return json.loads(block.text)
                    raise AssertionError("no structured content")

                listed = await call("list_skills", {"domain": "common"})
                ids = {item["skill_id"] for item in listed["skills"]}
                self.assertIn(SKILL_IDS["fk"], ids)
                self.assertIn(SKILL_IDS["ik"], ids)
                meta = await call("get_skill_metadata",
                                  {"skill_id": SKILL_IDS["jac"], "mode": "compact"})
                self.assertEqual(len(meta["outputs"]), 15)
                ctx = await call("create_context", {})
                result = await call("execute_skill", {
                    "skill_id": SKILL_IDS["fk"],
                    "inputs": {"joint_positions": [0, 0, 0],
                               "robot_model": encode(m3())},
                    "context_id": ctx["context_id"],
                })
                self.assertEqual(result["result"]["status"], "success")
                self.assertEqual(
                    result["result"]["outputs"]["end_effector_pose"]["position"],
                    [1.0, 0.0, 0.0])
                await call("close_context", {"context_id": ctx["context_id"]})


if __name__ == "__main__":
    unittest.main()
