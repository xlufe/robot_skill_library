"""MCP 服务可显式注入的后端工厂。

默认 offline 模式不注入任何后端；``build_mock_backend`` 只由调用方在
``--mode mock`` 时显式使用，``build_simulation_backend`` 只由调用方在
``--mode simulation`` 时显式使用。Mock 场景状态明确标记 ``source="mock"``，
MuJoCo 仿真后端标记 ``source="simulation"``；二者都不是真实硬件。
"""
from __future__ import annotations

from copy import deepcopy

from core import RobotModel
from runtime import MockRobotAdapter
from skills.perception.skills import build_mock_world_state

from .service import Backend


def build_mock_backend() -> Backend:
    """构造独立的 Mock 机器人 + 固定桌面场景（red_cube / green_cube）。"""
    model = RobotModel.create_planar_arm()
    adapter = MockRobotAdapter(model)
    world = build_mock_world_state()
    adapter.set_objects({oid: deepcopy(obj) for oid, obj in world.objects.items()})
    return Backend(model=model, world=world, adapter=adapter)


def build_simulation_backend() -> Backend:
    """构造独立的 MuJoCo 仿真后端；MuJoCo 缺失时抛出明确错误。"""
    from runtime.adapters.mujoco import MuJoCoAdapter

    model = RobotModel.create_planar_arm()
    adapter = MuJoCoAdapter(model)
    return Backend(model=model, world=adapter.build_world_state(), adapter=adapter)


__all__ = ["build_mock_backend", "build_simulation_backend"]
