"""URDF fixed-base tree subset, lengths in m, rotations in rad."""
import numpy as np
from core import JointType, RobotModel, ValidationError
from .parser_types import (Edge, euler, identifier, number, read_xml,
                           serial_model, single, transform, unit, vector)


def _edge(j):
    name = identifier(j.get("name"), "joint")
    kind = j.get("type")
    if kind not in ("fixed", "revolute", "prismatic"):
        raise ValidationError("不支持该 URDF 关节类型或限位未知", joint=name, kind=kind)
    if any(x.tag not in {"parent", "child", "origin", "limit", "axis", "dynamics",
                         "safety_controller", "calibration"} for x in j):
        raise ValidationError("不支持 mimic 或额外关节约束", joint=name)
    parent = identifier(single(j, "parent", True).get("link"), "parent")
    child = identifier(single(j, "child", True).get("link"), "child")
    origin = single(j, "origin")
    T = np.eye(4)
    if origin is not None:
        if set(origin.attrib) - {"xyz", "rpy"}:
            raise ValidationError("未知 URDF origin 表示")
        t = vector(origin.get("xyz", "0 0 0"), 3, "xyz")
        rpy = vector(origin.get("rpy", "0 0 0"), 3, "rpy")
        T = transform(t, euler(rpy, "XYZ"))
    if kind == "fixed":
        return Edge(parent, child, T, name)
    axis = single(j, "axis")
    direction = unit(vector("1 0 0" if axis is None else axis.get("xyz"), 3, "axis"))
    lim = single(j, "limit")
    if lim is None or any(key not in lim.attrib for key in ("lower", "upper")):
        raise ValidationError("关节位置限位未知，无法构造有限 JointModel", joint=name)
    limits = (number(lim.get("lower"), "lower"), number(lim.get("upper"), "upper"))
    velocity = number(lim.get("velocity"), "velocity") if "velocity" in lim.attrib else None
    if limits[0] >= limits[1] or (velocity is not None and velocity <= 0):
        raise ValidationError("无效限位或速度上限", joint=name)
    return Edge(parent, child, T, name, JointType(kind), direction, limits, velocity)


def load_urdf(path, *, base_link: str, end_effector_link: str) -> RobotModel:
    """Read a local file, selecting only a caller-named ancestor/descendant chain."""
    root = read_xml(path, "robot")
    if any(x.tag not in {"link", "joint", "material", "transmission", "gazebo"}
           for x in root):
        raise ValidationError("仅支持已展开的 URDF 树")
    links = [identifier(x.get("name"), "link") for x in root.findall("link")]
    edges = [_edge(j) for j in root.findall("joint")]
    return serial_model(root.get("name"), links, edges, base_link, end_effector_link)
