"""Mock Robot Adapter 测试。"""
import unittest
import numpy as np

from core.types import Pose, Trajectory, JointVector
from runtime import MockRobotAdapter
from common.kinematics import forward_kinematics


class TestMockAdapter(unittest.TestCase):
    def setUp(self):
        self.a = MockRobotAdapter()
        self.a.reset()

    def test_interface(self):
        self.assertEqual(self.a.source, "mock")
        self.assertIsNotNone(self.a.robot_model)

    def test_joint_read(self):
        jp = self.a.get_joint_positions()
        self.assertEqual(len(jp), 3)
        np.testing.assert_allclose(jp.values, np.zeros(3))

    def test_move_to_joints(self):
        r = self.a.move_to_joints([0.1, 0.2, 0.3])
        self.assertTrue(r.success)
        np.testing.assert_allclose(self.a.get_joint_positions().values, [0.1, 0.2, 0.3])

    def test_move_to_joints_limit(self):
        r = self.a.move_to_joints([4.0, 0.0, 0.0])
        self.assertFalse(r.success)
        self.assertIn("RobotAdapterError", r.error_type)

    def test_move_to_pose(self):
        target = Pose([0.5, 0.2, 0.0])
        r = self.a.move_to_pose(target)
        self.assertTrue(r.success, r.error)
        actual = self.a.get_end_effector_pose()
        self.assertLess(actual.distance_to(target), 1e-3)
        self.assertEqual(r.source, "mock")

    def test_unreachable_pose(self):
        target = Pose([10.0, 10.0, 0.0])
        r = self.a.move_to_pose(target)
        self.assertFalse(r.success)

    def test_gripper(self):
        self.a.open_gripper()
        self.assertFalse(self.a.get_robot_state().gripper.is_gripping)
        from core.states import ObjectState
        self.a.add_object(ObjectState("red_cube", Pose([0.5, 0.0, 0.0]), [0.04, 0.04, 0.04]))
        self.a.move_to_pose(Pose([0.5, 0.0, 0.0]))
        self.a.close_gripper("red_cube")
        self.assertTrue(self.a.get_robot_state().gripper.is_gripping)
        self.assertEqual(self.a.get_robot_state().gripper.object_id, "red_cube")

    def test_trajectory(self):
        traj = Trajectory(
            points=[JointVector([0.0, 0.0, 0.0]), JointVector([0.1, 0.0, 0.0])],
            kind="joint",
            timestamps=[0.0, 1.0],
        )
        r = self.a.execute_trajectory(traj)
        self.assertTrue(r.success)

    def test_emergency_stop(self):
        self.a.emergency_stop()
        r = self.a.move_to_joints([0.1, 0.0, 0.0])
        self.assertFalse(r.success)

    def test_all_results_marked_mock(self):
        for r in (self.a.move_to_joints([0.0, 0.0, 0.0]), self.a.open_gripper(), self.a.emergency_stop()):
            self.assertEqual(r.source, "mock")


if __name__ == "__main__":
    unittest.main()
