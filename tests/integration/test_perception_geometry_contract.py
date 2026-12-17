from unittest import TestCase

import numpy as np
from core import SkillLevel, SkillCategory, SkillMetadata
from examples._setup import ALL_CLASSES, build_system
from robot_skill_mcp.service import SkillService

NAMES = ("project_points", "unproject_pixels", "voxel_downsample", "pass_through_filter",
         "remove_outliers", "segment_plane", "estimate_object_geometry_from_points")
NEW_IDS = ["perception." + x for x in NAMES]


class PerceptionGeometryContract(TestCase):
    def test_unique_rich_metadata(self):
        classes = [c for c in ALL_CLASSES if c.build_metadata().skill_id in NEW_IDS]
        self.assertEqual(len(classes), len(NEW_IDS))
        self.assertCountEqual([c.build_metadata().skill_id for c in classes], NEW_IDS)
        for cls in classes:
            m = SkillMetadata.from_dict(cls.build_metadata().to_dict())
            self.assertEqual(m.category, SkillCategory.PERCEPTION)
            self.assertEqual(m.level, SkillLevel.L2)
            self.assertEqual(set(m.outputs), set(m.output_semantics))
            self.assertTrue(m.examples and m.units and m.frame_requirement and m.scope)
            self.assertTrue(m.algorithm and m.success_criteria and m.unsupported_conditions)

    def test_wire_examples_and_verification(self):
        s = SkillService()
        cid = s.create_context()["context_id"]
        self.addCleanup(s.close_context, cid)
        for name in NEW_IDS:
            with self.subTest(name=name):
                meta = s.get_skill_metadata(name)
                example = meta["examples"][0]
                reply = s.execute_skill(name, example["inputs"], cid)["result"]
                self.assertEqual(reply["status"], "success", reply["error"])
                self.assertEqual(set(reply["outputs"]), set(meta["outputs"]))
                for k, v in example["outputs"].items():
                    if isinstance(v, list):
                        np.testing.assert_allclose(reply["outputs"][k], v, atol=1e-10)
                    else:
                        self.assertEqual(reply["outputs"][k], v)
                self.assertEqual(reply["provenance"]["execution_source"], "computation")

    def test_execution_and_legacy_snapshot_are_separate(self):
        _, e, c, _ = build_system()
        e.execute("perception.detect_object", {})
        snapshot = c.get("detected_objects")
        answer = e.execute(NEW_IDS[-1], dict(points=np.eye(3), frame_id="base"))
        self.assertTrue(answer.success, answer.error)
        self.assertFalse(answer.outputs["valid"])
        self.assertIs(snapshot, c.get("detected_objects"))
        old = e.execute("perception.estimate_object_pose", {"object_id": "red_cube"})
        np.testing.assert_allclose(old.outputs["pose"].position, snapshot["red_cube"].pose.position)

    def test_invalid_inputs_and_units(self):
        _, e, _, _ = build_system()
        for name in NEW_IDS:
            self.assertFalse(e.execute(name, {}).success)
        args = dict(points=np.eye(3), frame_id="camera", voxel_size_m={"value": 1, "unit": "mm"})
        self.assertFalse(e.execute(NEW_IDS[2], args).success)
        args["voxel_size_m"]["unit"] = "m"
        self.assertTrue(e.execute(NEW_IDS[2], args).success)

    def test_reject_corrupt_outputs(self):
        _, e, c, _ = build_system()
        for sid, args, key, bad in [
            (NEW_IDS[2], dict(points=np.eye(3), frame_id="map", voxel_size_m=.1), "counts", np.zeros(3)),
            (NEW_IDS[-1], dict(points=np.eye(3), frame_id="map"), "rotation_matrix", np.zeros((3, 3)))]:
            result = e.execute(sid, args)
            self.assertTrue(result.success)
            failed = e.registry.get(sid).verify(dict(result.outputs, **{key: bad}), c)
            self.assertFalse(failed.all_checks_passed())
