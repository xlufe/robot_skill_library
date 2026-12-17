"""Shared XML validation and reduction of named edges into core.RobotModel."""
from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

from core import (JointModel, JointType, RobotCapabilities, RobotModel,
                  ValidationError, rotmat_to_quat)


def read_xml(path, tag):
    try:
        raw = Path(path).read_bytes()
        if b"\x00" in raw or b"<!DOCTYPE" in raw.upper() or b"<!ENTITY" in raw.upper():
            raise ValidationError("只支持无 DTD 和实体声明的 UTF-8 XML")
        raw.decode("utf-8-sig")
        root = ET.fromstring(raw)
    except (ValueError, OSError, ET.ParseError, LookupError, TypeError) as err:
        raise ValidationError("无法读取模型 XML", reason=str(err)) from err
    if root.tag != tag:
        raise ValidationError("模型根元素不匹配", expected=tag, actual=root.tag)
    return root


def identifier(value, kind):
    if not isinstance(value, str) or not value.strip() or value.strip() != value:
        raise ValidationError("缺少有效名称", field=kind)
    return value


def single(node, tag, required=False):
    items = node.findall(tag)
    if len(items) > 1 or (required and not items):
        raise ValidationError("XML 元素缺失或重复", element=tag, count=len(items))
    return items[0] if items else None


def vector(raw, n, field):
    try:
        vals = np.array([float(x) for x in raw.split()])
    except (ValueError, AttributeError) as err:
        raise ValidationError("无法解析数值", field=field) from err
    if vals.size != n or not np.isfinite(vals).all():
        raise ValidationError("数值维度错误或含非有限值", field=field, expected=n)
    return vals


def number(raw, field):
    return float(vector(raw, 1, field)[0])


def unit(v):
    norm = np.linalg.norm(v)
    if not np.isfinite(norm) or norm < 1e-12:
        raise ValidationError("无效的关节轴或旋转轴")
    return v / norm


def transform(t, R=None):
    T = np.eye(4)
    T[:3, 3] = t
    if R is not None:
        T[:3, :3] = R
    return T


def euler(angles, sequence):
    R = np.eye(3)
    if len(sequence) != 3 or any(a not in "xyzXYZ" for a in sequence):
        raise ValidationError("不支持的欧拉顺序", sequence=sequence)
    for a, theta in zip(sequence, angles):
        k = "xyz".index(a.lower())
        i, j = (k + 1) % 3, (k + 2) % 3
        M = np.eye(3)
        M[i, i] = M[j, j] = np.cos(theta)
        M[j, i], M[i, j] = np.sin(theta), -np.sin(theta)
        R = R @ M if a.islower() else M @ R
    return R


@dataclass(frozen=True)
class Edge:
    # T_parent_child(q) = before @ motion(axis,q) @ after
    parent: str
    child: str
    before: np.ndarray
    name: str | None = None
    kind: JointType | None = None
    axis: np.ndarray | None = None
    limits: tuple[float, float] | None = None
    velocity: float | None = None
    after: np.ndarray | None = None


def serial_model(name, links, edges, base_link, end_effector_link) -> RobotModel:
    identifier(name, "robot name")
    identifier(base_link, "base_link")
    identifier(end_effector_link, "end_effector_link")
    nodes = set(links)
    if len(nodes) != len(links):
        raise ValidationError("连杆或 body 重名")
    if base_link not in nodes or end_effector_link not in nodes:
        raise ValidationError("基座或末端不存在", base=base_link, tip=end_effector_link)
    parents, names = {}, set()
    for e in edges:
        if e.parent not in nodes or e.child not in nodes or e.child in parents:
            raise ValidationError("无效连接或一个节点有多个父节点", child=e.child)
        parents[e.child] = e
        if e.name is not None:
            if e.name in names:
                raise ValidationError("关节重名", joint=e.name)
            names.add(e.name)
    roots = nodes.difference(parents)
    if len(roots) != 1:
        raise ValidationError("模型必须有唯一根且无环", roots=sorted(roots))
    seen = set(roots)
    for node in nodes:
        path = set()
        while node not in seen:
            if node in path:
                raise ValidationError("模型存在环", link=node)
            path.add(node)
            node = parents[node].parent
        seen.update(path)

    chain, cursor = [], end_effector_link
    while cursor != base_link:
        if cursor not in parents:
            raise ValidationError("末端不是所选基座的后代")
        chain.append(parents[cursor])
        cursor = parents[cursor].parent
    fixed, joints = np.eye(4), []
    for edge in reversed(chain):
        fixed = fixed @ edge.before
        if edge.kind is None:
            continue
        lo, hi = edge.limits
        if lo >= hi:
            raise ValidationError("关节限位须递增", joint=edge.name)
        joints.append(JointModel(
            name=edge.name, joint_type=edge.kind, axis=edge.axis,
            origin_position=fixed[:3, 3], origin_quaternion=rotmat_to_quat(fixed[:3, :3]),
            lower=lo, upper=hi, home=float(np.clip(0., lo, hi)),
            max_velocity=edge.velocity))
        fixed = edge.after if edge.after is not None else np.eye(4)
    if not joints:
        raise ValidationError("所选链无活动关节，无法构造 serial_chain")
    caps = RobotCapabilities(cartesian_translation_axes=(), supports_grasping=False)
    return RobotModel.create_serial_chain(
        name, joints, base_frame=base_link, end_effector_frame=end_effector_link,
        end_effector_offset=fixed, capabilities=caps)
