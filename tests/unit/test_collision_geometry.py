"""common.geometry.collision 单元测试：OBB SAT、球体、碰撞对。"""
import math
import unittest

import numpy as np

from core import ObjectState, Pose, ValidationError
from common.geometry.collision import (
    common_frame, collision_pairs, end_effector_collisions,
    obb_from_object, obb_intersects, sphere_intersects_obb,
)


def box(object_id, position, dimensions=(0.1, 0.1, 0.1), yaw=0.0, frame="base"):
    quat = np.array([0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)])
    return ObjectState(object_id, Pose(np.array(position, dtype=float), quat, frame),
                       np.array(dimensions, dtype=float), source="mock")


class TestOBBIntersection(unittest.TestCase):
    def test_overlapping_boxes(self):
        a = obb_from_object(box("a", [0, 0, 0]))
        b = obb_from_object(box("b", [0.05, 0, 0]))
        self.assertTrue(obb_intersects(a, b))

    def test_separated_boxes(self):
        a = obb_from_object(box("a", [0, 0, 0]))
        b = obb_from_object(box("b", [0.5, 0, 0]))
        self.assertFalse(obb_intersects(a, b))

    def test_touching_faces_count_as_contact(self):
        a = obb_from_object(box("a", [0, 0, 0]))
        b = obb_from_object(box("b", [0.1, 0, 0]))
        self.assertTrue(obb_intersects(a, b))

    def test_padding_creates_contact(self):
        a = obb_from_object(box("a", [0, 0, 0]))
        b = obb_from_object(box("b", [0.12, 0, 0]))
        self.assertFalse(obb_intersects(a, b))
        self.assertTrue(obb_intersects(a, b, padding_m=0.02))

    def test_rotated_boxes(self):
        # 45° 旋转的盒子在 x 方向的有效半宽为 0.1/√2 ≈ 0.0707
        a = obb_from_object(box("a", [0, 0, 0], yaw=math.pi / 4))
        b = obb_from_object(box("b", [0.13, 0, 0], yaw=math.pi / 4))
        self.assertTrue(obb_intersects(a, b))
        c = obb_from_object(box("c", [0.15, 0, 0], yaw=math.pi / 4))
        self.assertFalse(obb_intersects(a, c))

    def test_axis_separated_in_z(self):
        a = obb_from_object(box("a", [0, 0, 0]))
        b = obb_from_object(box("b", [0, 0, 0.2]))
        self.assertFalse(obb_intersects(a, b))

    def test_invalid_padding_rejected(self):
        a = obb_from_object(box("a", [0, 0, 0]))
        with self.assertRaises(ValidationError):
            obb_intersects(a, a, padding_m=-0.1)


class TestSphereIntersection(unittest.TestCase):
    def test_sphere_hits_box(self):
        a = obb_from_object(box("a", [0, 0, 0]))
        self.assertTrue(sphere_intersects_obb(np.array([0, 0, 0.04]), 0.02, a))

    def test_sphere_misses_box(self):
        a = obb_from_object(box("a", [0, 0, 0]))
        self.assertFalse(sphere_intersects_obb(np.array([0, 0, 0.2]), 0.02, a))

    def test_sphere_radius_validation(self):
        a = obb_from_object(box("a", [0, 0, 0]))
        with self.assertRaises(ValidationError):
            sphere_intersects_obb(np.zeros(3), 0.0, a)


class TestCollisionPairs(unittest.TestCase):
    def test_pairs_are_sorted_and_deterministic(self):
        objects = {
            "c": box("c", [0.5, 0, 0]),
            "a": box("a", [0, 0, 0]),
            "b": box("b", [0.05, 0, 0]),
        }
        self.assertEqual(collision_pairs(objects), [("a", "b")])

    def test_end_effector_collisions_sorted(self):
        objects = {
            "z": box("z", [0, 0.05, 0]),
            "a": box("a", [0.05, 0, 0]),
        }
        self.assertEqual(
            end_effector_collisions(objects, np.zeros(3), 0.02), ["a", "z"])

    def test_frame_mismatch_rejected(self):
        objects = {"a": box("a", [0, 0, 0]), "b": box("b", [0, 0, 0], frame="world")}
        with self.assertRaises(ValidationError):
            common_frame(objects)


if __name__ == "__main__":
    unittest.main()
