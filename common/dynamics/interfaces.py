"""common.dynamics.interfaces — 动力学扩展位。

按需求文档，第一阶段只建立接口与数据结构，不实现具体算法，
也不注册为可执行技能，避免空函数冒充已实现功能。
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class DynamicsResult:
    """动力学计算结果容器。"""
    values: np.ndarray
    valid: bool = True
    model_name: str = ""
    description: str = ""


class DynamicsProvider(ABC):
    """动力学求解器接口。后续阶段实现 mass_matrix / inverse_dynamics 时继承此类。"""

    @abstractmethod
    def mass_matrix(self, q: np.ndarray, model: Any) -> DynamicsResult:
        """质量矩阵 M(q)。"""

    @abstractmethod
    def inverse_dynamics(self, q: np.ndarray, qd: np.ndarray, qdd: np.ndarray, model: Any) -> DynamicsResult:
        """逆动力学：关节加速度 → 关节力矩。"""

    @abstractmethod
    def forward_dynamics(self, q: np.ndarray, qd: np.ndarray, tau: np.ndarray, model: Any) -> DynamicsResult:
        """正动力学：关节力矩 → 关节加速度。"""

    @abstractmethod
    def gravity_compensation(self, q: np.ndarray, model: Any) -> DynamicsResult:
        """重力补偿力矩。"""
