import json
import unittest

import numpy as np

from core import ObjectState, Pose
from skills.perception.skills import EstimateObjectDimensionsSkill


class EstimateObjectDimensionsTests(unittest.TestCase):
    def setUp(self):
        self.skill = EstimateObjectDimensionsSkill()

    def execute(self, object_value):
        result = self.skill.run({
            "object_id": "red_cube",
            "objects": {"red_cube": object_value},
        }, None)
        self.assertTrue(result.success, result.error)
        return result.outputs

    def assert_validation_failure(self, object_value):
        result = self.skill.run({
            "object_id": "red_cube",
            "objects": {"red_cube": object_value},
        }, None)
        self.assertFalse(result.success)
        self.assertEqual(result.error_code, "VALIDATION_ERROR")
        self.assertNotIn("has no attribute 'dimensions'", result.error)
        return result

    def test_objectstate_input(self):
        obj = ObjectState(
            "red_cube", Pose.identity(), np.array([0.04, 0.05, 0.06]),
            semantic_label="red_cube", source="mock")
        out = self.execute(obj)
        np.testing.assert_allclose(out["dimensions_m"], [0.04, 0.05, 0.06])
        self.assertEqual(out["semantic_label"], "red_cube")
        self.assertEqual(out["source"], "mock")

    def test_dict_input(self):
        out = self.execute({
            "dimensions": [0.04, 0.05, 0.06],
            "semantic_label": "red_cube",
            "source": "mock",
        })
        np.testing.assert_allclose(out["dimensions_m"], [0.04, 0.05, 0.06])
        self.assertEqual(out["semantic_label"], "red_cube")
        self.assertEqual(out["source"], "mock")

    def test_json_roundtrip_dict_input(self):
        payload = {
            "dimensions": [0.04, 0.05, 0.06],
            "semantic_label": "red_cube",
            "source": "mock",
        }
        decoded = json.loads(json.dumps({"red_cube": payload}))
        out = self.execute(decoded["red_cube"])
        np.testing.assert_allclose(out["dimensions_m"], payload["dimensions"])

    def test_missing_dimensions_rejected(self):
        result = self.assert_validation_failure({"semantic_label": "red_cube"})
        self.assertEqual(result.error_details["required_field"], "dimensions")

    def test_wrong_dimension_count_rejected(self):
        for dimensions in ([0.1, 0.2], [0.1, 0.2, 0.3, 0.4]):
            with self.subTest(dimensions=dimensions):
                result = self.assert_validation_failure({"dimensions": dimensions})
                self.assertEqual(result.error_details["object_id"], "red_cube")

    def test_nonfinite_dimensions_rejected(self):
        for value in (np.nan, np.inf, -np.inf):
            with self.subTest(value=value):
                self.assert_validation_failure({"dimensions": [0.1, value, 0.3]})

    def test_zero_and_negative_dimensions_rejected(self):
        for value in (0.0, -0.01):
            with self.subTest(value=value):
                self.assert_validation_failure({"dimensions": [0.1, value, 0.3]})

    def test_output_dimensions_volume_and_units(self):
        out = self.execute({"dimensions": [0.02, 0.03, 0.04], "source": "mock"})
        np.testing.assert_allclose(out["dimensions_m"], [0.02, 0.03, 0.04])
        self.assertAlmostEqual(out["max_dimension_m"], 0.04)
        self.assertAlmostEqual(out["min_dimension_m"], 0.02)
        self.assertAlmostEqual(out["volume_m3"], 0.02 * 0.03 * 0.04)
        metadata = self.skill.metadata
        self.assertEqual(metadata.units["dimensions_m"], "m")
        self.assertEqual(metadata.units["max_dimension_m"], "m")
        self.assertEqual(metadata.units["min_dimension_m"], "m")
        self.assertEqual(metadata.units["volume_m3"], "m^3")


if __name__ == "__main__":
    unittest.main()
