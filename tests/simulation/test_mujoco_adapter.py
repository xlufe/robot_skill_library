"""MuJoCo 仿真适配器单元/集成测试（需要可选依赖 mujoco）。"""
import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np

from core import Pose, RobotModel, Trajectory, JointVector, quat_to_rotmat
from common.kinematics import forward_kinematics, inverse_kinematics

HAS_MUJOCO = importlib.util.find_spec("mujoco") is not None

if HAS_MUJOCO:
    from runtime.adapters.mujoco import MuJoCoAdapter, build_mujoco_world_state
    from runtime.adapters.mujoco.scene import build_scene_xml


@unittest.skipUnless(HAS_MUJOCO, "mujoco optional dependency not installed")
class MuJoCoAdapterTests(unittest.TestCase):
    def setUp(self):
        self.adapter = MuJoCoAdapter()
        self.model = self.adapter.robot_model

    def tearDown(self):
        self.adapter.close()

    def move_to_xy(self, x, y, adapter=None):
        adapter = adapter or self.adapter
        ik = inverse_kinematics(Pose([x, y, 0.0], frame_id="base"), adapter.robot_model)
        self.assertTrue(ik.success, ik.reason)
        result = adapter.move_to_joints(ik.joint_positions, timeout_s=5.0)
        self.assertTrue(result.success, result.error)
        return result

    def test_scene_and_source(self):
        self.assertEqual(self.adapter.source, "simulation")
        self.assertEqual(self.adapter.list_objects(), ["green_cube", "red_cube"])
        world = build_mujoco_world_state(self.adapter)
        self.assertEqual(world.source, "simulation")
        self.assertEqual(world.robot_state.source, "simulation")
        red = world.objects["red_cube"]
        self.assertEqual(red.source, "simulation")
        np.testing.assert_allclose(red.pose.position, [0.35, 0.15, 0.0], atol=1e-3)
        green = world.objects["green_cube"]
        np.testing.assert_allclose(green.pose.position, [0.45, -0.10, 0.0], atol=1e-3)
        self.assertIsInstance(build_scene_xml(self.model), str)

    def test_fk_matches_mujoco_site_pose(self):
        samples = (
            np.array([0.0, 0.0, 0.0]),
            np.array([0.3, -0.4, 0.2]),
            np.array([-0.68, 1.57, 0.95]),  # 约在 red_cube 上方
            np.array([0.28, -1.28, 2.03]),  # 约在 (0.5, 0) 上方
        )
        for q in samples:
            with self.subTest(q=q.tolist()):
                result = self.adapter.move_to_joints(q, timeout_s=5.0)
                self.assertTrue(result.success, result.error)
                actual_q = self.adapter.get_joint_positions().values
                self.assertLess(float(np.max(np.abs(actual_q - q))), 1e-3)
                mujoco_pose = self.adapter.get_end_effector_pose()
                fk_pose = forward_kinematics(actual_q, self.model)
                np.testing.assert_allclose(
                    mujoco_pose.position, fk_pose.position, atol=1e-6)
                R_diff = (quat_to_rotmat(mujoco_pose.orientation)
                          .T @ quat_to_rotmat(fk_pose.orientation))
                angle = float(np.arccos(np.clip((np.trace(R_diff) - 1.0) / 2.0, -1, 1)))
                self.assertLess(angle, 1e-6)

    def test_move_to_joints_updates_fresh_timestamp(self):
        before = self.adapter.get_joint_positions().timestamp
        target = np.array([0.3, -0.2, 0.1])
        result = self.adapter.move_to_joints(target, timeout_s=5.0)
        self.assertTrue(result.success, result.error)
        after = self.adapter.get_joint_positions()
        self.assertGreater(after.timestamp, before)
        self.assertLess(float(np.max(np.abs(after.values - target))), 1e-3)
        self.assertEqual(result.source, "simulation")

    def test_move_to_pose_uses_ik_and_reaches(self):
        target = Pose([0.5, 0.0, 0.0], frame_id="base")
        result = self.adapter.move_to_pose(target, timeout_s=5.0)
        self.assertTrue(result.success, result.error)
        pose = self.adapter.get_end_effector_pose()
        self.assertLess(float(np.linalg.norm(pose.position - target.position)), 5e-3)

    def test_execute_joint_trajectory(self):
        start = self.adapter.get_joint_positions().values
        goal = inverse_kinematics(
            Pose([0.5, 0.0, 0.0], frame_id="base"), self.model).joint_positions
        points = [
            JointVector(start + (goal - start) * s, timestamp=t)
            for s, t in ((0.0, 0.0), (0.5, 0.5), (1.0, 1.0))
        ]
        trajectory = Trajectory(points, kind="joint", timestamps=[0.0, 0.5, 1.0])
        result = self.adapter.execute_trajectory(trajectory)
        self.assertTrue(result.success, result.error)
        actual = self.adapter.get_joint_positions().values
        self.assertLess(float(np.max(np.abs(actual - goal))), 1e-3)

    def test_grasp_moves_object_and_release_rests_on_table(self):
        self.move_to_xy(0.35, 0.15)
        grasp = self.adapter.close_gripper("red_cube")
        self.assertTrue(grasp.success, grasp.error)
        state = self.adapter.get_robot_state()
        self.assertTrue(state.gripper.is_gripping)
        self.assertEqual(state.gripper.object_id, "red_cube")
        attached = self.adapter.get_object_pose("red_cube")
        ee = self.adapter.get_end_effector_pose()
        self.assertLess(
            float(np.linalg.norm(attached.position - ee.position)), 0.01)

        self.move_to_xy(0.5, 0.0)
        moved = self.adapter.get_object_pose("red_cube")
        np.testing.assert_allclose(moved.position[:2], [0.5, 0.0], atol=5e-3)

        opened = self.adapter.open_gripper()
        self.assertTrue(opened.success, opened.error)
        self.assertFalse(self.adapter.get_robot_state().gripper.is_gripping)
        released = self.adapter.get_object_pose("red_cube")
        np.testing.assert_allclose(released.position[:2], [0.5, 0.0], atol=5e-3)
        # 方块在桌面（桌面 z=-0.02，4cm 方块中心应落在 z≈0）
        self.assertAlmostEqual(float(released.position[2]), 0.0, delta=2e-3)

    def test_close_gripper_rejects_object_out_of_reach(self):
        result = self.adapter.close_gripper("red_cube")
        self.assertFalse(result.success)
        self.assertIn("抓取失败", result.error)
        self.assertFalse(self.adapter.get_robot_state().gripper.is_gripping)

    def test_emergency_stop_and_reset(self):
        self.move_to_xy(0.35, 0.15)
        self.assertTrue(self.adapter.close_gripper("red_cube").success)
        self.assertTrue(self.adapter.emergency_stop().success)
        self.assertFalse(self.adapter.move_to_joints(np.zeros(3)).success)
        self.adapter.reset()
        self.assertFalse(self.adapter.get_robot_state().gripper.is_gripping)
        np.testing.assert_allclose(
            self.adapter.get_joint_positions().values, np.zeros(3), atol=1e-6)
        red = self.adapter.get_object_pose("red_cube")
        np.testing.assert_allclose(red.position, [0.35, 0.15, 0.0], atol=1e-3)
        self.assertTrue(self.adapter.move_to_joints(np.zeros(3)).success)

    def test_cameras_render_rgb_and_save_snapshots(self):
        from core.exceptions import RobotAdapterError

        cameras = self.adapter.list_cameras()
        for expected in ("overview", "top", "wrist"):
            self.assertIn(expected, cameras)
        image = self.adapter.render_rgb("overview", width=320, height=240)
        self.assertEqual(image.shape, (240, 320, 3))
        self.assertEqual(image.dtype, np.uint8)
        self.assertGreater(float(image.std()), 5.0)

        before = image.copy()
        self.move_to_xy(0.35, 0.15)
        self.assertTrue(self.adapter.close_gripper("red_cube").success)
        wrist = self.adapter.render_rgb("wrist", width=320, height=240)
        self.assertEqual(wrist.shape, (240, 320, 3))
        self.assertGreater(float(wrist.std()), 5.0)
        self.assertFalse(np.array_equal(before, wrist))

        with tempfile.TemporaryDirectory() as tmp:
            path = self.adapter.save_snapshot(
                Path(tmp) / "shot.png", camera="overview", width=160, height=120)
            self.assertTrue(path.exists())
            self.assertGreater(path.stat().st_size, 0)

        with self.assertRaises(RobotAdapterError):
            self.adapter.render_rgb("no_such_camera", width=64, height=64)

    def test_set_objects_and_set_object_pose(self):
        world = build_mujoco_world_state(self.adapter)
        red = world.objects["red_cube"]
        green = world.objects["green_cube"]
        red.pose = Pose([0.40, 0.10, 0.0], frame_id="base")
        self.adapter.set_objects({"red_cube": red, "green_cube": green})
        np.testing.assert_allclose(
            self.adapter.get_object_pose("red_cube").position,
            [0.40, 0.10, 0.0], atol=1e-3)
        self.adapter.set_object_pose("green_cube", Pose([0.45, -0.05, 0.0]))
        np.testing.assert_allclose(
            self.adapter.get_object_pose("green_cube").position,
            [0.45, -0.05, 0.0], atol=1e-3)


@unittest.skipUnless(HAS_MUJOCO, "mujoco optional dependency not installed")
class MuJoCoWorkflowTests(unittest.TestCase):
    def setUp(self):
        from examples._setup import build_system
        self.adapter = MuJoCoAdapter()
        self.registry, self.executor, self.context, self.adapter = build_system(
            adapter=self.adapter)

    def test_pick_and_place_workflow_in_simulation(self):
        target = Pose([0.5, 0.0, 0.0], frame_id="base")
        result = self.executor.execute("workflow.pick_and_place", {
            "object_id": "red_cube", "target_pose": target,
        })
        self.assertTrue(result.success, f"{result.error} logs={result.logs}")
        self.assertTrue(result.outputs["success"])
        self.assertLess(result.outputs["placement_error_m"], 0.01)
        steps = result.outputs["steps"]
        self.assertTrue(any(s.startswith("execution.execute_trajectory") for s in steps))
        self.assertTrue(any(s == "execution.place" for s in steps))
        actual = self.adapter.get_object_pose("red_cube")
        np.testing.assert_allclose(actual.position[:2], [0.5, 0.0], atol=0.01)
        self.assertEqual(result.provenance.adapter_source, "simulation")
        self.assertEqual(self.context.effective_source(), "simulation")

    def test_pick_and_place_green_cube_alternate_target(self):
        target = Pose([0.42, 0.12, 0.0], frame_id="base")
        result = self.executor.execute("workflow.pick_and_place", {
            "object_id": "green_cube", "target_pose": target,
        })
        self.assertTrue(result.success, f"{result.error} logs={result.logs}")
        self.assertTrue(result.outputs["success"])
        self.assertLess(result.outputs["placement_error_m"], 0.01)

    def test_pick_and_place_unreachable_in_simulation(self):
        result = self.executor.execute("workflow.pick_and_place", {
            "object_id": "red_cube",
            "target_pose": Pose([10.0, 10.0, 0.0], frame_id="base"),
        })
        self.assertFalse(result.success)
        self.assertEqual(result.outputs.get("failure_reason"), "target_unreachable")

    def test_vertical_workflows_refused_in_planar_simulation(self):
        for skill_id, inputs in (
            ("workflow.cube_lift", {"object_id": "red_cube"}),
            ("workflow.cube_stack", {"source_id": "red_cube", "target_id": "green_cube"}),
        ):
            with self.subTest(skill_id=skill_id):
                result = self.executor.execute(skill_id, inputs)
                self.assertFalse(result.success)
                self.assertIn("capability_unsupported", result.error)

    def test_controller_skill_provenance_reports_simulation(self):
        result = self.executor.execute("execution.move_to_joints", {
            "joint_positions": np.array([0.2, 0.1, 0.0]),
        })
        self.assertTrue(result.success, result.error)
        self.assertEqual(result.source, "simulation")
        self.assertIsNotNone(result.provenance)
        self.assertEqual(result.provenance.execution_source, "simulation")
        self.assertEqual(result.provenance.adapter_source, "simulation")
        self.assertEqual(result.provenance.validation_environment, "simulation")

    def test_mcp_simulation_mode_backend(self):
        from robot_skill_mcp.backends import build_simulation_backend
        from robot_skill_mcp.service import SkillService

        service = SkillService(
            execution_mode="simulation", backend_factory=build_simulation_backend)
        ctx = service.create_context()
        try:
            self.assertTrue(ctx["robot_connected"])
            self.assertEqual(ctx["connected_robot"]["source"], "simulation")
            self.assertIn("simulation", ctx["available_execution_backends"])
            self.assertIn("MuJoCo", ctx["notice"])
            payload = service.execute_skill(
                "execution.move_to_joints",
                {"joint_positions": [0.2, 0.1, 0.0]}, ctx["context_id"])
            result = payload["result"]
            self.assertEqual(result["status"], "success", result.get("error"))
            self.assertEqual(result["source"], "simulation")
            self.assertEqual(
                result["provenance"]["execution_source"], "simulation")
            state = service.get_robot_state(ctx["context_id"])
            self.assertEqual(state["status"], "available")
        finally:
            service.close_context(ctx["context_id"])


if __name__ == "__main__":
    unittest.main()
