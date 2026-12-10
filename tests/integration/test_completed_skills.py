"""补全的 L1/L2 技能集成测试。

覆盖：点云分割、接触判定、几何碰撞检查、碰撞事件、插入验证，以及
注册/Metadata/运行时输出键一致性。
"""
import math
import unittest

import numpy as np

from core import ObjectState, Pose
from examples._setup import build_system

NEW_SKILLS = (
    "perception.segment_object",
    "perception.detect_contact",
    "planning.check_collision",
    "feedback.detect_collision_event",
    "feedback.verify_insertion",
)


def box(object_id, position, dimensions=(0.1, 0.1, 0.1), yaw=0.0, frame="base"):
    quat = np.array([0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)])
    return ObjectState(object_id, Pose(np.array(position, dtype=float), quat, frame),
                       np.array(dimensions, dtype=float), source="mock")


class CompletedSkillsBase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.registry, cls.executor, cls.context, cls.adapter = build_system()

    def run_skill(self, skill_id, inputs):
        result = self.executor.execute(skill_id, inputs)
        self.assertTrue(result.success, f"{skill_id}: {result.error}")
        return result.outputs

    def expect_failure(self, skill_id, inputs):
        result = self.executor.execute(skill_id, inputs)
        self.assertFalse(result.success, f"{skill_id} 应失败但成功")
        self.assertIn("ValidationError", result.error_type)
        return result


class TestRegistrationAndMetadata(CompletedSkillsBase):
    def test_all_new_skills_registered(self):
        ids = {skill.metadata.skill_id for skill in self.registry.list_all()}
        for skill_id in NEW_SKILLS:
            self.assertIn(skill_id, ids)
        self.assertEqual(self.registry.check_all_dependencies(), {})
        self.assertEqual(self.registry.detect_cycles(), [])

    def test_metadata_outputs_cover_runtime_outputs(self):
        cases = {
            "perception.segment_object": {
                "points": np.array([[0, 0, 0], [0.01, 0, 0], [1, 0, 0]]),
                "cluster_tolerance_m": 0.05, "min_cluster_size": 1,
            },
            "perception.detect_contact": {"wrench": np.array([0, 0, 5.0, 0, 0, 0])},
            "planning.check_collision": {"objects": {
                "a": box("a", [0, 0, 0]), "b": box("b", [0.05, 0, 0])}},
            "feedback.detect_collision_event": {
                "before_objects": {"a": box("a", [0, 0, 0]), "b": box("b", [0.5, 0, 0])},
                "after_objects": {"a": box("a", [0, 0, 0]), "b": box("b", [0.05, 0, 0])},
            },
            "feedback.verify_insertion": {
                "inserted_object": box("peg", [0, 0, 0.01], (0.02, 0.02, 0.1)),
                "receptacle": box("hole", [0, 0, 0], (0.08, 0.08, 0.04)),
                "approach_direction": np.array([0, 0, -1.0]),
            },
        }
        for skill_id, inputs in cases.items():
            with self.subTest(skill=skill_id):
                meta = self.registry.get(skill_id).metadata
                outputs = self.run_skill(skill_id, inputs)
                self.assertEqual(set(outputs), set(meta.outputs))
                for name in outputs:
                    self.assertTrue(meta.output_semantics.get(name), name)


class TestSegmentObject(CompletedSkillsBase):
    def test_two_clusters_and_noise(self):
        points = np.array([
            [0.0, 0.0, 0.0], [0.01, 0.0, 0.0], [0.0, 0.01, 0.0],
            [1.0, 0.0, 0.0], [1.01, 0.0, 0.0], [1.0, 0.01, 0.0],
            [0.5, 0.5, 0.5],
        ])
        out = self.run_skill("perception.segment_object", {
            "points": points, "cluster_tolerance_m": 0.05, "min_cluster_size": 2,
        })
        self.assertEqual(out["point_count"], 7)
        self.assertEqual(out["cluster_count"], 2)
        self.assertEqual(out["noise_count"], 1)
        np.testing.assert_array_equal(out["labels"][:3], [0, 0, 0])
        np.testing.assert_array_equal(out["labels"][3:6], [1, 1, 1])
        self.assertEqual(out["labels"][6], -1)
        self.assertEqual([c["size"] for c in out["clusters"]], [3, 3])
        np.testing.assert_allclose(out["clusters"][0]["centroid"], [0.0033333333, 0.0033333333, 0],
                                   atol=1e-9)

    def test_noise_only_and_invalid_input(self):
        out = self.run_skill("perception.segment_object", {
            "points": np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
            "cluster_tolerance_m": 0.05, "min_cluster_size": 2,
        })
        self.assertEqual(out["cluster_count"], 0)
        self.assertEqual(out["noise_count"], 2)
        self.expect_failure("perception.segment_object", {"points": np.zeros((2, 2))})


class TestDetectContact(CompletedSkillsBase):
    def test_force_threshold(self):
        below = self.run_skill("perception.detect_contact", {
            "wrench": np.array([0, 0, 0.5, 0, 0, 0]), "force_threshold_n": 1.0})
        self.assertFalse(below["contact"])
        above = self.run_skill("perception.detect_contact", {
            "wrench": np.array([0, 0, 2.0, 0, 0, 0]), "force_threshold_n": 1.0})
        self.assertTrue(above["contact"])
        self.assertAlmostEqual(above["force_norm_n"], 2.0)

    def test_torque_threshold_optional(self):
        out = self.run_skill("perception.detect_contact", {
            "wrench": np.array([0, 0, 0, 0, 2.0, 0]),
            "force_threshold_n": 1.0, "torque_threshold_nm": 1.0})
        self.assertTrue(out["contact"])
        self.assertAlmostEqual(out["torque_norm_nm"], 2.0)
        ignored = self.run_skill("perception.detect_contact", {
            "wrench": np.array([0, 0, 0, 0, 2.0, 0]), "force_threshold_n": 1.0})
        self.assertFalse(ignored["contact"])
        self.assertIsNone(ignored["torque_threshold_nm"])

    def test_invalid_wrench_rejected(self):
        self.expect_failure("perception.detect_contact", {"wrench": np.zeros(3)})


class TestCheckCollision(CompletedSkillsBase):
    def test_object_pair_collision(self):
        out = self.run_skill("planning.check_collision", {
            "objects": {"a": box("a", [0, 0, 0]), "b": box("b", [0.05, 0, 0])}})
        self.assertTrue(out["collision"])
        self.assertEqual(out["colliding_pairs"], [["a", "b"]])
        self.assertEqual(out["checked_pair_count"], 1)
        self.assertEqual(out["end_effector_collisions"], [])

    def test_separated_objects_and_padding(self):
        objects = {"a": box("a", [0, 0, 0]), "b": box("b", [0.12, 0, 0])}
        out = self.run_skill("planning.check_collision", {"objects": objects})
        self.assertFalse(out["collision"])
        padded = self.run_skill("planning.check_collision", {
            "objects": objects, "padding_m": 0.02})
        self.assertTrue(padded["collision"])

    def test_end_effector_sphere(self):
        out = self.run_skill("planning.check_collision", {
            "objects": {"a": box("a", [0, 0, 0])},
            "end_effector_pose": Pose([0.04, 0, 0], frame_id="base"),
            "end_effector_radius_m": 0.02,
        })
        self.assertTrue(out["collision"])
        self.assertEqual(out["end_effector_collisions"], ["a"])

    def test_frame_mismatch_and_missing_radius(self):
        self.expect_failure("planning.check_collision", {
            "objects": {"a": box("a", [0, 0, 0], frame="base"),
                        "b": box("b", [0, 0, 0], frame="world")}})
        self.expect_failure("planning.check_collision", {
            "objects": {"a": box("a", [0, 0, 0])},
            "end_effector_pose": Pose([0, 0, 0], frame_id="base")})


class TestDetectCollisionEvent(CompletedSkillsBase):
    def test_new_collision_event(self):
        out = self.run_skill("feedback.detect_collision_event", {
            "before_objects": {"a": box("a", [0, 0, 0]), "b": box("b", [0.5, 0, 0])},
            "after_objects": {"a": box("a", [0, 0, 0]), "b": box("b", [0.05, 0, 0])},
        })
        self.assertTrue(out["collision_event"])
        self.assertEqual(out["new_pairs"], [["a", "b"]])
        self.assertEqual(out["resolved_pairs"], [])
        self.assertEqual(out["before_pair_count"], 0)
        self.assertEqual(out["after_pair_count"], 1)

    def test_resolved_collision(self):
        out = self.run_skill("feedback.detect_collision_event", {
            "before_objects": {"a": box("a", [0, 0, 0]), "b": box("b", [0.05, 0, 0])},
            "after_objects": {"a": box("a", [0, 0, 0]), "b": box("b", [0.5, 0, 0])},
        })
        self.assertFalse(out["collision_event"])
        self.assertEqual(out["resolved_pairs"], [["a", "b"]])

    def test_frame_mismatch_rejected(self):
        self.expect_failure("feedback.detect_collision_event", {
            "before_objects": {"a": box("a", [0, 0, 0], frame="base")},
            "after_objects": {"a": box("a", [0, 0, 0], frame="world")},
        })


class TestVerifyInsertion(CompletedSkillsBase):
    def test_aligned_insertion(self):
        out = self.run_skill("feedback.verify_insertion", {
            "inserted_object": box("peg", [0, 0, 0.01], (0.02, 0.02, 0.1)),
            "receptacle": box("hole", [0, 0, 0], (0.08, 0.08, 0.04)),
            "approach_direction": np.array([0, 0, -1.0]),
            "min_insertion_depth_m": 0.005,
        })
        self.assertTrue(out["inserted"])
        self.assertTrue(out["aligned"])
        self.assertTrue(out["position_ok"])
        self.assertTrue(out["depth_ok"])
        self.assertAlmostEqual(out["insertion_depth_m"], 0.01)
        self.assertEqual(out["reason"], "ok")

    def test_axis_misalignment(self):
        inserted = box("peg", [0, 0, 0.01], (0.02, 0.02, 0.1))
        inserted.pose = Pose(
            inserted.pose.position,
            np.array([math.sin(0.1), 0, 0, math.cos(0.1)]), "base")
        out = self.run_skill("feedback.verify_insertion", {
            "inserted_object": inserted,
            "receptacle": box("hole", [0, 0, 0], (0.08, 0.08, 0.04)),
            "approach_direction": np.array([0, 0, -1.0]),
        })
        self.assertFalse(out["inserted"])
        self.assertFalse(out["aligned"])
        self.assertEqual(out["reason"], "axis_misaligned")

    def test_lateral_and_depth_failures(self):
        lateral = self.run_skill("feedback.verify_insertion", {
            "inserted_object": box("peg", [0.02, 0, 0.01], (0.02, 0.02, 0.1)),
            "receptacle": box("hole", [0, 0, 0], (0.08, 0.08, 0.04)),
            "approach_direction": np.array([0, 0, -1.0]),
        })
        self.assertFalse(lateral["position_ok"])
        self.assertEqual(lateral["reason"], "lateral_offset")
        depth = self.run_skill("feedback.verify_insertion", {
            "inserted_object": box("peg", [0, 0, 0.05], (0.02, 0.02, 0.1)),
            "receptacle": box("hole", [0, 0, 0], (0.08, 0.08, 0.04)),
            "approach_direction": np.array([0, 0, -1.0]),
        })
        self.assertFalse(depth["depth_ok"])
        self.assertEqual(depth["reason"], "insufficient_depth")

    def test_frame_and_direction_validation(self):
        self.expect_failure("feedback.verify_insertion", {
            "inserted_object": box("peg", [0, 0, 0], frame="base"),
            "receptacle": box("hole", [0, 0, 0], frame="world"),
            "approach_direction": np.array([0, 0, -1.0]),
        })
        self.expect_failure("feedback.verify_insertion", {
            "inserted_object": box("peg", [0, 0, 0]),
            "receptacle": box("hole", [0, 0, 0]),
            "approach_direction": np.zeros(3),
        })


class TestMcpSerialization(unittest.TestCase):
    def test_typed_object_inputs_execute_through_service(self):
        from robot_skill_mcp.service import SkillService

        registry, *_ = build_system()
        service = SkillService(registry=registry)
        context_id = service.create_context()["context_id"]

        def payload(object_id, position, dimensions=(0.1, 0.1, 0.1)):
            return {
                "$type": "ObjectState", "object_id": object_id,
                "dimensions": list(dimensions),
                "pose": {"$type": "Pose", "position": list(position), "frame_id": "base"},
            }

        result = service.execute_skill("planning.check_collision", {
            "objects": {"a": payload("a", [0, 0, 0]),
                        "b": payload("b", [0.05, 0, 0])},
        }, context_id)
        self.assertEqual(result["result"]["status"], "success", result["error"])
        self.assertTrue(result["result"]["outputs"]["collision"])

        result = service.execute_skill("feedback.verify_insertion", {
            "inserted_object": payload("peg", [0, 0, 0.01], (0.02, 0.02, 0.1)),
            "receptacle": payload("hole", [0, 0, 0], (0.08, 0.08, 0.04)),
            "approach_direction": [0, 0, -1],
        }, context_id)
        self.assertEqual(result["result"]["status"], "success", result["error"])
        self.assertTrue(result["result"]["outputs"]["inserted"])


if __name__ == "__main__":
    unittest.main()
