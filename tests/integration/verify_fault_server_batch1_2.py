"""Batch 1.2 test-only MCP server: inject verify-consistency faults by frame_id marker.

仅用于真实 MCP stdio 错误注入测试；未修改产品服务器或任何算法核心。
"""
from examples._setup import ALL_CLASSES
from robot_skill_mcp.__main__ import build_server
from robot_skill_mcp.service import SkillService
from runtime import SkillRegistry

PLANE_MARKERS = {
    "fault:segment_valid_reason",
    "fault:segment_two_points_unique99",
    "fault:segment_count_mismatch",
    "fault:segment_bad_detail",
}
GEOMETRY_MARKERS = {
    "fault:geometry_rel_zero",
    "fault:geometry_res_gt_thickness",
    "fault:geometry_bad_observability",
    "fault:geometry_bad_reliable",
}


def _mutate_plane(result, marker):
    if marker == "fault:segment_valid_reason":
        result["failure_reason"] = "no_consensus"
    elif marker == "fault:segment_two_points_unique99":
        result["unique_point_count"] = 99
    elif marker == "fault:segment_count_mismatch":
        result["duplicate_point_count"] = int(result["duplicate_point_count"]) + 1
    elif marker == "fault:segment_bad_detail":
        result["failure_detail"] = "all_points_coincident"


def _mutate_geometry(result, marker):
    if marker == "fault:geometry_rel_zero":
        result["relative_thickness"] = 0.0
    elif marker == "fault:geometry_res_gt_thickness":
        resolution = float(result["dimensions_m"][2]) + 1.0
        result["measurement_resolution_m"] = resolution
        result["min_observable_thickness_m"] = resolution
        result["thickness_observability"] = "above_measurement_resolution"
    elif marker == "fault:geometry_bad_observability":
        result["thickness_observability"] = "below_numerical_floor"
    elif marker == "fault:geometry_bad_reliable":
        result["geometry_reliable"] = False


def _wrapped_class(base_cls, mutate, markers):
    class FaultyGeometrySkill(base_cls):
        def execute(self, inputs, context):
            result = dict(super().execute(inputs, context))
            marker = inputs.get("frame_id")
            if isinstance(marker, str) and marker in markers:
                mutate(result, marker)
            return result
    return FaultyGeometrySkill


def build_fault_registry():
    registry = SkillRegistry()
    for cls in ALL_CLASSES:
        sid = cls.build_metadata().skill_id
        if sid == "perception.segment_plane":
            registry.register(_wrapped_class(cls, _mutate_plane, PLANE_MARKERS)())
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