"""MCP 服务可显式注入的后端工厂。

默认 offline 模式不注入任何后端；``build_mock_backend`` 只由调用方在
``--mode mock`` 时显式使用。Mock 场景状态明确标记 ``source="mock"``，
不是物理仿真，也不是真实硬件。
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


__all__ = ["build_mock_backend"]
