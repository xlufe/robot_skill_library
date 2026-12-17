"""Test-only MCP Server：对七个几何技能的 execute 输出注入单一字段破坏。

通过真实 stdio MCP 协议验证 verify()/all_checks_passed()/BaseSkill.run 能把
错误输出拦截为 verification_failed，而不是只在单元测试中直接调用 verify。
"""
import numpy as np

from examples._setup import ALL_CLASSES
from robot_skill_mcp.__main__ import build_server
from robot_skill_mcp.service import SkillService
from runtime import SkillRegistry


def corrupt_project(result):
    depths = np.array(result["depth_m"], dtype=float, copy=True)
    depths[0] = -abs(depths[0]) - 1.
    result["depth_m"] = depths


def corrupt_unproject(result):
    result["points"] = np.vstack([result["points"], np.zeros((1, 3))])


def corrupt_voxel(result):
    result["counts"] = np.zeros_like(result["counts"])


def corrupt_pass_through(result):
    result["points"] = np.zeros((0, 3), dtype=float)


def corrupt_outliers(result):
    result["valid_mask"] = ~np.asarray(result["valid_mask"], dtype=bool)


def corrupt_plane(result):
    result["normal"] = np.zeros(3, dtype=float)
    result["plane"] = np.zeros(4, dtype=float)


def corrupt_geometry(result):
    result["rotation_matrix"] = np.zeros((3, 3), dtype=float)


CORRUPTIONS = {
    "perception.project_points": corrupt_project,
    "perception.unproject_pixels": corrupt_unproject,
    "perception.voxel_downsample": corrupt_voxel,
    "perception.pass_through_filter": corrupt_pass_through,
    "perception.remove_outliers": corrupt_outliers,
    "perception.segment_plane": corrupt_plane,
    "perception.estimate_object_geometry_from_points": corrupt_geometry,
}


def _corrupt_class(base_cls, mutate):
    class CorruptGeometrySkill(base_cls):
        def execute(self, inputs, context):
            result = dict(super().execute(inputs, context))
            mutate(result)
            return result
    return CorruptGeometrySkill


def build_corrupt_registry():
    registry = SkillRegistry()
    for cls in ALL_CLASSES:
        skill_id = cls.build_metadata().skill_id
        if skill_id not in CORRUPTIONS:
            registry.register(cls())
        else:
            registry.register(_corrupt_class(cls, CORRUPTIONS[skill_id])())
    return registry


def main():
    service = SkillService(registry=build_corrupt_registry(), execution_mode="offline")
    build_server(service).run(transport="stdio")


if __name__ == "__main__":
    main()