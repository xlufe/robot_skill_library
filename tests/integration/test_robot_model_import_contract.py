import unittest
import numpy as np
from tests.unit.model_import_fixtures import read, URDF, MJCF, load_mjcf, oracle, central_difference
from common.kinematics.core_3d import compute_jacobian_6d, forward_kinematics_3d
from examples._setup import build_system


class ImportContract(unittest.TestCase):
    def test_independent_fk_jacobian(self):
        for m in [read(URDF), read(MJCF, loader=load_mjcf)]:
            for pair in [(0, 0), (.51, .1), (-.87, -.06), (1.1, .26), (-1.32, .18)]:
                with self.subTest(q=pair, velocity=m.max_velocity):
                    q = np.array(pair)
                    fk = forward_kinematics_3d(q, m).end_effector_pose.to_transform_matrix()
                    np.testing.assert_allclose(fk, oracle(q), atol=1e-12, rtol=0)
                    np.testing.assert_allclose(compute_jacobian_6d(q, m)["jacobian"],
                                               central_difference(q), atol=5e-9, rtol=0)

    def test_existing_executor(self):
        _, e, c, _ = build_system()
        c.robot_model = read(URDF)
        result = e.execute("common.kinematics.forward_kinematics_3d", {"joint_positions": np.zeros(2)})
        self.assertTrue(result.success, result.error)
        np.testing.assert_allclose(result.outputs["end_effector_pose"].position, oracle([0, 0])[:3, 3])
