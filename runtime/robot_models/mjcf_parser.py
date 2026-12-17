"""Deliberately limited MJCF kinematic tree. No MuJoCo dependency."""
import numpy as np
from core import JointType, RobotModel, ValidationError, quat_to_rotmat
from .parser_types import (Edge, euler, identifier, number, read_xml,
                           serial_model, single, transform, unit, vector)


def _body_transform(body, scale, seq):
    kinds = set(body.attrib) & {"quat", "axisangle", "euler", "zaxis", "xyaxes"}
    if len(kinds) > 1 or kinds & {"zaxis", "xyaxes"}:
        raise ValidationError("不支持或冲突的 MJCF 朝向表示")
    R = np.eye(3)
    if "quat" in kinds:
        q = unit(vector(body.get("quat"), 4, "quat"))
        R = quat_to_rotmat(q[[1, 2, 3, 0]])  # MJCF wxyz -> library xyzw
    elif "euler" in kinds:
        R = euler(vector(body.get("euler"), 3, "euler") * scale, seq)
    elif "axisangle" in kinds:
        aa = vector(body.get("axisangle"), 4, "axisangle")
        half = aa[3] * scale * 0.5
        R = quat_to_rotmat(np.r_[unit(aa[:3]) * np.sin(half), np.cos(half)])
    return transform(vector(body.get("pos", "0 0 0"), 3, "pos"), R)


def _joint(j, parent, child, T, scale, auto):
    name = identifier(j.get("name"), "joint")
    kind = j.get("type", "hinge")
    if kind not in ("hinge", "slide") or number(j.get("ref", "0"), "ref") != 0:
        raise ValidationError("仅支持零 ref 的 hinge/slide", joint=name)
    if set(j.attrib) - {"name", "type", "pos", "axis", "range", "limited", "ref",
                        "springref", "armature", "damping", "frictionloss", "stiffness",
                        "margin", "group", "user", "solreflimit", "solimplimit"}:
        raise ValidationError("不支持的 MJCF 关节属性", joint=name)
    limited = j.get("limited", "auto")
    if limited not in ("true", "auto") or (limited == "auto" and not auto) or "range" not in j.attrib:
        raise ValidationError("关节有限范围未知或未启用", joint=name)
    lo, hi = vector(j.get("range"), 2, "range")
    if lo >= hi:
        raise ValidationError("range 必须递增", joint=name)
    if kind == "hinge":
        lo, hi = lo * scale, hi * scale
    axis = unit(vector(j.get("axis", "0 0 1"), 3, "axis"))
    anchor = vector(j.get("pos", "0 0 0"), 3, "joint.pos")
    jt = JointType.REVOLUTE if kind == "hinge" else JointType.PRISMATIC
    return Edge(parent, child, T @ transform(anchor), name, jt, axis,
                (float(lo), float(hi)), after=transform(-anchor))


def load_mjcf(path, *, base_link: str, end_effector_link: str) -> RobotModel:
    """Import named bodies or explicit 'world' base. Body positions are local."""
    root = read_xml(path, "mujoco")
    for e in root.iter():
        if e.tag in {"include", "default", "site", "frame", "replicate", "attach",
                     "freejoint", "equality", "composite", "flexcomp", "plugin"} or (
                "childclass" in e.attrib or "class" in e.attrib):
            raise ValidationError("不支持 MJCF 默认类、引用、站点或复合约束", tag=e.tag)
    for element in root:
        if element.tag not in {"compiler", "worldbody", "option", "size", "visual", "statistic",
                               "asset", "contact", "tendon", "actuator", "sensor", "keyframe", "custom"}:
            raise ValidationError("不支持的 MJCF 顶层元素", tag=element.tag)
    compiler = single(root, "compiler")
    cfg = compiler.attrib if compiler is not None else {}
    angle = cfg.get("angle", "degree")
    if (angle not in {"degree", "radian"} or cfg.get("coordinate", "local") != "local"
            or cfg.get("autolimits", "true") not in ("true", "false")
            or cfg.get("fusestatic", "false") != "false"):
        raise ValidationError("不支持的 compiler 设置")
    scale = np.pi / 180 if angle == "degree" else 1.
    world = single(root, "worldbody", True)
    if any(e.tag not in {"body", "light", "camera", "geom"} for e in world):
        raise ValidationError("worldbody 含不支持的结构")
    links, edges = ["world"], []
    stack = [(e, "world") for e in world.findall("body")]
    while stack:
        body, parent = stack.pop()
        if (body.get("mocap", "false") != "false" or
                any(x.tag not in {"body", "joint", "inertial", "geom", "camera", "light"}
                    for x in body)):
            raise ValidationError("无法表示的 body 结构")
        if set(body.attrib) - {"name", "pos", "quat", "axisangle", "euler", "xyaxes", "zaxis",
                               "mocap", "user", "gravcomp"}:
            raise ValidationError("未知 body 属性，不能确认变换语义")
        child = identifier(body.get("name"), "body")
        links.append(child)
        T = _body_transform(body, scale, cfg.get("eulerseq", "xyz"))
        j = single(body, "joint")
        edges.append(Edge(parent, child, T) if j is None else
                     _joint(j, parent, child, T, scale, cfg.get("autolimits", "true") == "true"))
        stack.extend((node, child) for node in body.findall("body"))
    return serial_model(root.get("model"), links, edges, base_link, end_effector_link)
