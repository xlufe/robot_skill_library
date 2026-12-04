"""第二轮 P2：Core 数据验证强化测试。"""
import unittest
import numpy as np

from core import (
    Pose, JointVector, Trajectory, PlanningConstraints, RobotModel,
    ValidationError, quat_to_rotmat,
)


class TestFiniteValidation(unittest.TestCase):
    def test_pose_reject_nan_position(self):
        with self.assertRaises(ValidationError):
            Pose([float("nan"), 0.0, 0.0])

    def test_pose_reject_inf_orientation(self):
        with self.assertRaises(ValidationError):
            Pose([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, float("inf")])

    def test_rotmat_orthogonality(self):
        bad = np.array([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 1.0]])
        from core import rotmat_to_quat
        with self.assertRaises(ValidationError):
            rotmat_to_quat(bad)

    def test_rotmat_determinant(self):
        bad = np.array([[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        from core import rotmat_to_quat
        with self.assertRaises(ValidationError):
            rotmat_to_quat(bad)

    def test_transform_last_row(self):
        bad = np.eye(4)
        bad[3, 0] = 0.1
        with self.assertRaises(ValidationError):
            Pose.from_transform_matrix(bad)

    def test_joint_vector_finite(self):
        with self.assertRaises(ValidationError):
            JointVector([0.0, np.nan, 0.1])

    def test_joint_vector_timestamp(self):
        with self.assertRaises(ValidationError):
            JointVector([0.0], timestamp=-1.0)

    def test_trajectory_monotonic_timestamps(self):
        points = [JointVector([0.0]), JointVector([0.1])]
        for times in ([1.0, 1.0], [1.0, 0.5], [], [0], [0, 1, 2], [0, np.nan], [0, np.inf]):
            with self.subTest(times=times), self.assertRaises(ValidationError):
                Trajectory(points=points, timestamps=times)
        with self.assertRaises(ValidationError):
            Trajectory(points=points)

    def test_trajectory_point_type(self):
        with self.assertRaises(ValidationError):
            Trajectory(points=[JointVector([0.0]), Pose([0.0, 0.0, 0.0])], timestamps=[0, 1])

    def test_trajectory_rechecks_point_values_and_dimensions(self):
        point = JointVector([0])
        with self.assertRaises(ValidationError):
            Trajectory([point, JointVector([0, 0])], timestamps=[0, 1])
        point.values[0] = np.inf
        with self.assertRaises(ValidationError):
            Trajectory([point], timestamps=[0])
        with self.assertRaises(ValidationError):
            Trajectory([Pose([0, 0, 0], timestamp=np.nan)], kind="cartesian", timestamps=[0])


class TestConstraintValidation(unittest.TestCase):
    def test_nonfinite_one_sided_limits(self):
        for field in ("joint_lower", "joint_upper"):
            for value in (np.nan, np.inf, -np.inf):
                with self.subTest(field=field, value=value), self.assertRaises(ValidationError):
                    PlanningConstraints(**{field: [value]})

    def test_negative_velocity(self):
        with self.assertRaises(ValidationError):
            PlanningConstraints(max_velocity=np.array([-1.0, 1.0, 1.0]))

    def test_invalid_timeout(self):
        with self.assertRaises(ValidationError):
            PlanningConstraints(timeout_s=0.0)

    def test_invalid_tolerance(self):
        with self.assertRaises(ValidationError):
            PlanningConstraints(position_tolerance=float("inf"))


class TestRobotModelValidation(unittest.TestCase):
    def test_reject_zero_link_length(self):
        with self.assertRaises(ValidationError):
            RobotModel.create_planar_arm(link_lengths=(0.3, 0.0))

    def test_reject_unsupported_kinematics(self):
        m = RobotModel.create_planar_arm()
        with self.assertRaises(ValidationError):
            RobotModel(
                name="bad", dof=1, joint_names=("j",),
                joint_lower=np.array([-1.0]), joint_upper=np.array([1.0]),
                link_lengths=np.array([0.3]), home_configuration=np.array([0.0]),
                kinematics_type="cartesian",
            )

    def test_reject_invalid_home(self):
        with self.assertRaises(ValidationError):
            RobotModel(
                name="bad", dof=1, joint_names=("j",),
                joint_lower=np.array([-1.0]), joint_upper=np.array([1.0]),
                link_lengths=np.array([0.3]), home_configuration=np.array([5.0]),
            )

    def test_reject_nan_link(self):
        with self.assertRaises(ValidationError):
            RobotModel.create_planar_arm(link_lengths=(0.3, float("nan")))


if __name__ == "__main__":
    unittest.main()
