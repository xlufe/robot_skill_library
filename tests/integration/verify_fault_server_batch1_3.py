"""Batch 1.3 test-only MCP fault server: eigen ordering + historical seven faults."""
import numpy as np

from examples._setup import ALL_CLASSES
from robot_skill_mcp.__main__ import build_server
from robot_skill_mcp.service import SkillService
from runtime import SkillRegistry
from tests.integration import verify_fault_server_batch1_2 as b12
from tests.integration import verify_fault_server_v1_v3 as v13

EIGEN_MARKER = "fault:eigenvalues_ascending"
PLANE_MARKERS = set(b12.PLANE_MARKERS)
GEOMETRY_MARKERS = set(b12.GEOMETRY_MARKERS) | set(v13.MARKERS) | {EIGEN_MARKER}


def _mutate_geometry(result, marker):
    if marker == EIGEN_MARKER:
        result["eigenvalues_m2"] = np.array(
            result["eigenvalues_m2"], dtype=float, copy=True)[::-1].copy()
    elif marker in b12.GEOMETRY_MARKERS:
        b12._mutate_geometry(result, marker)
    else:
        v13._mutate_geometry(result, marker)


def _wrapped_class(base_cls, mutate, markers):
    class FaultyBatch13Skill(base_cls):
        def execute(self, inputs, context):
            result = dict(super().execute(inputs, context))
            marker = inputs.get("frame_id")
            if isinstance(marker, str) and marker in markers:
                mutate(result, marker)
            return result
    return FaultyBatch13Skill


def build_fault_registry():
    registry = SkillRegistry()
    for cls in ALL_CLASSES:
        sid = cls.build_metadata().skill_id
        if sid == "perception.segment_plane":
            registry.register(_wrapped_class(cls, b12._mutate_plane, PLANE_MARKERS)())
        elif sid == "perception.estimate_object_geometry_from_points":
            registry.register(_wrapped_class(cls, _mutate_geometry, GEOMETRY_MARKERS)())
        else:
            registry.register(cls())
    return registry


def main():
    service = SkillService(registry=build_fault_registry(), execution_mode="offline")
    build_server(service).run(transport="stdio")


if __name__ == "__main__":
    main()