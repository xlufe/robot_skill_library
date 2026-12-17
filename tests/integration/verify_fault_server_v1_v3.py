"""Test-only MCP server injecting V1/V2/V3 geometry consistency faults."""
import numpy as np

from examples._setup import ALL_CLASSES
from robot_skill_mcp.__main__ import build_server
from robot_skill_mcp.service import SkillService
from runtime import SkillRegistry

MARKERS = {"fault:v1_zero_dimensions", "fault:v2_rms_inconsistent",
           "fault:v3_zero_eigenvalues"}


def _mutate_geometry(result, marker):
    if marker == "fault:v1_zero_dimensions":
        dims = np.array(result["dimensions_m"], dtype=float, copy=True)
        dims[2] = 0.0
        result["dimensions_m"] = dims
    elif marker == "fault:v2_rms_inconsistent":
        result["measurement_resolution_m"] = 0.01
        result["min_observable_thickness_m"] = 0.01
        result["rms_thickness_m"] = 100.0
        result["thickness_observability"] = "above_measurement_resolution"
    elif marker == "fault:v3_zero_eigenvalues":
        result["eigenvalues_m2"] = np.zeros(3, dtype=float)


def _wrapped_class(base_cls):
    class FaultyGeometrySkill(base_cls):
        def execute(self, inputs, context):
            result = dict(super().execute(inputs, context))
            marker = inputs.get("frame_id")
            if isinstance(marker, str) and marker in MARKERS:
                _mutate_geometry(result, marker)
            return result
    return FaultyGeometrySkill


def build_fault_registry():
    registry = SkillRegistry()
    for cls in ALL_CLASSES:
        if cls.build_metadata().skill_id == "perception.estimate_object_geometry_from_points":
            registry.register(_wrapped_class(cls)())
        else:
            registry.register(cls())
    return registry


def main():
    service = SkillService(registry=build_fault_registry(), execution_mode="offline")
    build_server(service).run(transport="stdio")


if __name__ == "__main__":
    main()