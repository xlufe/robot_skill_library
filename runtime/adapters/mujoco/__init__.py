"""runtime.adapters.mujoco — MuJoCo 仿真适配器（可选依赖）。"""
from .scene import (
    DEFAULT_SCENE_OBJECTS, DEFAULT_TIMESTEP, MODEL_CAMERAS, SceneObjectSpec,
    build_scene_xml,
)
from .adapter import MuJoCoAdapter, GRASP_DISTANCE_TOLERANCE, JOINT_MOTION_TOLERANCE


def build_mujoco_world_state(adapter: MuJoCoAdapter):
    """从 MuJoCo 适配器当前仿真状态构造 source=simulation 的 WorldState。"""
    return adapter.build_world_state()


__all__ = [
    "MuJoCoAdapter", "build_mujoco_world_state", "build_scene_xml",
    "DEFAULT_SCENE_OBJECTS", "DEFAULT_TIMESTEP", "MODEL_CAMERAS", "SceneObjectSpec",
    "GRASP_DISTANCE_TOLERANCE", "JOINT_MOTION_TOLERANCE",
]
