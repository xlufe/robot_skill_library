"""common.geometry.collision — 轴对齐/有向包围盒碰撞几何。

本模块只处理 ``ObjectState`` 的包围盒近似（尺寸为全边长、位姿为盒中心），
用于技能层的几何碰撞检查与碰撞事件检测；不依赖碰撞引擎，也不代表真实
机器人连杆网格。所有长度单位为 m。
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from core import ObjectState, quat_to_rotmat
from core.exceptions import ValidationError


@dataclass(frozen=True)
class OBB:
    """有向包围盒：中心、旋转矩阵（列为主轴）、半边长。"""

    center: np.ndarray
    rotation: np.ndarray
    half_extents: np.ndarray


def obb_from_object(state: ObjectState) -> OBB:
    """由 ObjectState 的中心位姿与全尺寸构造 OBB。"""
    if not isinstance(state, ObjectState):
        raise ValidationError("碰撞对象必须为 ObjectState", actual=type(state).__name__)
    center = np.asarray(state.pose.position, dtype=float)
    if center.shape != (3,) or not np.all(np.isfinite(center)):
        raise ValidationError("ObjectState.pose.position 必须为有限三维向量")
    rotation = quat_to_rotmat(np.asarray(state.pose.orientation, dtype=float))
    half = np.asarray(state.dimensions, dtype=float) / 2.0
    if half.shape != (3,) or not np.all(np.isfinite(half) & (half > 0)):
        raise ValidationError("ObjectState.dimensions 必须为有限正三维尺寸")
    return OBB(center, rotation, half)


def obb_intersects(first: OBB, second: OBB, padding_m: float = 0.0) -> bool:
    """两个 OBB 是否相交（分离轴定理，含 9 条叉积轴）。

    ``padding_m`` 同时向外扩张两个盒子的每个半边长；0 表示精确接触。
    轴平行时使用微小容差避免叉积轴退化。
    """
    if padding_m < 0 or not np.isfinite(padding_m):
        raise ValidationError("padding_m 必须为非负有限值")
    a = first.half_extents + padding_m
    b = second.half_extents + padding_m
    R = first.rotation.T @ second.rotation
    t = first.rotation.T @ (second.center - first.center)
    abs_R = np.abs(R) + 1e-12

    for i in range(3):
        if abs(t[i]) > a[i] + float(np.dot(b, abs_R[i, :])):
            return False
    for j in range(3):
        if abs(float(np.dot(t, R[:, j]))) > float(np.dot(a, abs_R[:, j])) + b[j]:
            return False
    for i in range(3):
        i1, i2 = (i + 1) % 3, (i + 2) % 3
        for j in range(3):
            j1, j2 = (j + 1) % 3, (j + 2) % 3
            ra = a[i1] * abs_R[i2, j] + a[i2] * abs_R[i1, j]
            rb = b[j1] * abs_R[i, j2] + b[j2] * abs_R[i, j1]
            value = abs(t[i2] * R[i1, j] - t[i1] * R[i2, j])
            if value > ra + rb:
                return False
    return True


def sphere_intersects_obb(center: np.ndarray, radius_m: float, box: OBB,
                         padding_m: float = 0.0) -> bool:
    """球体与 OBB 是否相交；``padding_m`` 只扩张盒子。"""
    center = np.asarray(center, dtype=float)
    if center.shape != (3,) or not np.all(np.isfinite(center)):
        raise ValidationError("球心必须为有限三维向量")
    if not np.isfinite(radius_m) or radius_m <= 0:
        raise ValidationError("球半径必须为正且有限")
    if padding_m < 0 or not np.isfinite(padding_m):
        raise ValidationError("padding_m 必须为非负有限值")
    half = box.half_extents + padding_m
    local = box.rotation.T @ (center - box.center)
    closest = np.clip(local, -half, half)
    return bool(np.linalg.norm(local - closest) <= radius_m)


def collision_pairs(objects: dict[str, ObjectState],
                    padding_m: float = 0.0) -> list[tuple[str, str]]:
    """返回所有相交物体对，按 (id_a, id_b) 字典序稳定排序。"""
    if not isinstance(objects, dict):
        raise ValidationError("objects 必须为 object_id → ObjectState 字典")
    names = sorted(objects)
    boxes = {name: obb_from_object(objects[name]) for name in names}
    pairs: list[tuple[str, str]] = []
    for first, second in combinations(names, 2):
        if obb_intersects(boxes[first], boxes[second], padding_m):
            pairs.append((first, second))
    return pairs


def end_effector_collisions(objects: dict[str, ObjectState], center: np.ndarray,
                            radius_m: float, padding_m: float = 0.0) -> list[str]:
    """返回与末端球体相交的物体 ID，升序。"""
    if not isinstance(objects, dict):
        raise ValidationError("objects 必须为 object_id → ObjectState 字典")
    center = np.asarray(center, dtype=float)
    hits = [
        name for name in sorted(objects)
        if sphere_intersects_obb(center, radius_m, obb_from_object(objects[name]), padding_m)
    ]
    return hits


def common_frame(objects: dict[str, ObjectState]) -> str:
    """要求所有物体位姿处于同一坐标系并返回该坐标系名。"""
    frames = {obj.pose.frame_id for obj in objects.values()}
    if len(frames) > 1:
        raise ValidationError("碰撞检查要求所有物体处于同一坐标系", frames=sorted(frames))
    return next(iter(frames), "unknown")
