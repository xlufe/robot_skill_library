"""JSON boundary. Only explicit data classes may be reconstructed from agent input."""
from dataclasses import fields
from enum import Enum
import math
import re

import numpy as np

from core import (
    GripperState, JointModel, JointType, JointVector, ObjectState, PlanningConstraints, Pose,
    RobotCapabilities, RobotModel, RobotState, Trajectory, ValidationError, WorldState,
)

DATA_TYPES = {cls.__name__: cls for cls in (
    Pose, JointVector, Trajectory, PlanningConstraints, GripperState, RobotState, ObjectState, WorldState,
    RobotModel, RobotCapabilities, JointModel,
)}
MODEL_ARRAY_FIELDS = ("joint_lower", "joint_upper", "link_lengths", "home_configuration", "max_velocity")
CAPABILITY_AXES = ("x", "y", "z")
EXECUTION_MODES = ("kinematics", "task_state_simulation")
ARRAY_TYPES = {"ndarray", "np.ndarray", "numpy.ndarray"}
SENSITIVE = re.compile(r"password|passwd|secret|token|credential|api.?key|authorization|private.?key|cookie|config", re.I)
SAFE_PUBLIC_KEYS = frozenset({"diagnostic_configuration"})
SECRET_TEXT = re.compile(
    r"""(?i)(?:bearer\s+[\w.\-+/=]+|(?:password|secret|token|api[_-]?key)\s*[:=]\s*[^\s,;]+|sk-[\w-]{12,})"""
)


def encode(value):
    """JSON-safe public snapshot. Non-finite failure metrics become null."""
    if isinstance(value, Enum):
        return encode(value.value)
    if isinstance(value, np.ndarray):
        return encode(value.tolist())
    if isinstance(value, np.generic):
        return encode(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, str):
        return SECRET_TEXT.sub("[redacted]", value)
    if value is None or isinstance(value, (int, float, bool)):
        return value
    if isinstance(value, (tuple, list)):
        return [encode(item) for item in value]
    if isinstance(value, dict):
        return {
            str(k): ("[redacted]" if (str(k) not in SAFE_PUBLIC_KEYS and SENSITIVE.search(str(k)))
                     else encode(v))
            for k, v in value.items()
        }
    if type(value) in DATA_TYPES.values():
        return {"$type": type(value).__name__, **{f.name: encode(getattr(value, f.name)) for f in fields(value)}}
    raise ValidationError("Unsupported output type", type_name=type(value).__name__)


DATA_TYPE_EXAMPLES = {
    "Pose": {"position": [0.5, 0.0, 0.5], "orientation": [0.0, 0.0, 0.0, 1.0], "frame_id": "base"},
    "JointVector": {"values": [0.0, 0.0, 0.0], "names": ["j1", "j2", "j3"]},
}


def decode(value, expected=None, *, path: str = ""):
    if expected in ARRAY_TYPES:
        array = np.asarray(value, dtype=float)
        if not np.all(np.isfinite(array)):
            raise ValidationError("Array must contain finite numbers", field_path=path or None)
        return array
    if isinstance(value, list):
        return [decode(item, path=f"{path}[{i}]" if path else f"[{i}]") for i, item in enumerate(value)]
    if not isinstance(value, dict):
        if isinstance(value, float) and not math.isfinite(value):
            raise ValidationError("Number must be finite", field_path=path or None)
        return value
    tag = value.get("$type", expected if expected in DATA_TYPES else None)
    if tag is None:
        return {k: decode(v, path=f"{path}.{k}" if path else str(k)) for k, v in value.items()}
    if tag not in DATA_TYPES or (expected in DATA_TYPES and tag != expected):
        raise ValidationError("Unsupported or conflicting data type", expected=expected, field_path=path or None)
    cls = DATA_TYPES[tag]
    names = {f.name for f in fields(cls)}
    unknown = sorted(set(value) - names - {"$type"})
    if unknown:
        unknown_paths = [f"{path}.{k}" if path else k for k in unknown]
        details = {
            "type_name": tag,
            "field_path": path or tag,
            "unknown_fields": unknown,
            "unknown_field_paths": unknown_paths,
            "allowed_fields": sorted(names),
        }
        if tag in DATA_TYPE_EXAMPLES:
            details["minimal_example"] = DATA_TYPE_EXAMPLES[tag]
        if cls is Pose and any("quat" in field.lower() for field in unknown):
            details["hint"] = (
                "Pose uses 'orientation' (4-element xyzw quaternion [x, y, z, w]), not 'quaternion'."
            )
        raise ValidationError(
            f"Unknown data field(s) on {tag}: {', '.join(unknown_paths)}; "
            f"allowed fields: {', '.join(sorted(names))}",
            **details,
        )
    data = {k: decode(v, path=f"{path}.{k}" if path else str(k)) for k, v in value.items() if k != "$type"}
    if cls is Trajectory:
        kind = "JointVector" if data.get("kind", "joint") == "joint" else "Pose"
        data["points"] = [
            decode(point, kind, path=f"{path}.points[{i}]" if path else f"points[{i}]")
            for i, point in enumerate(value.get("points", []))
        ]
    if cls is ObjectState:
        data["pose"] = decode(value.get("pose"), "Pose", path=f"{path}.pose" if path else "pose")
        if not isinstance(data["pose"], Pose):
            raise ValidationError("ObjectState requires a Pose", field_path=f"{path}.pose" if path else "pose")
    if cls is RobotCapabilities:
        data = _decode_capabilities(data)
    if cls is RobotModel:
        data = _decode_robot_model(value, data)
    return cls(**data)


def _decode_capabilities(data):
    """Validate a RobotCapabilities payload before construction."""
    axes = data.get("cartesian_translation_axes")
    if axes is not None:
        if not isinstance(axes, list) or any(axis not in CAPABILITY_AXES for axis in axes):
            raise ValidationError(
                "RobotCapabilities.cartesian_translation_axes 只能包含 x/y/z",
                axes=axes,
            )
        if len(set(axes)) != len(axes):
            raise ValidationError("RobotCapabilities 平移轴不得重复", axes=axes)
        data["cartesian_translation_axes"] = tuple(axes)
    mode = data.get("execution_mode", "kinematics")
    if mode not in EXECUTION_MODES:
        raise ValidationError("RobotCapabilities.execution_mode 非法", execution_mode=mode)
    return data


def _decode_joint_model(raw):
    """Accept tagged or plain JointModel dicts, or an already decoded instance."""
    if isinstance(raw, JointModel):
        return raw
    if not isinstance(raw, dict):
        raise ValidationError("RobotModel.joints 元素必须为 JointModel 或对象")
    payload = dict(raw)
    payload.setdefault("$type", "JointModel")
    decoded = decode(payload, "JointModel")
    if not isinstance(decoded, JointModel):
        raise ValidationError("RobotModel.joints 元素必须为 JointModel")
    return decoded


def _decode_robot_model(raw, data):
    """Decode a RobotModel: nested capabilities, joints, arrays and dimensions."""
    name = data.get("name")
    if not isinstance(name, str) or not name.strip():
        raise ValidationError("RobotModel.name 必须为非空字符串", name=name)
    kinematics_type = data.get("kinematics_type", "planar_revolute")
    if kinematics_type not in ("planar_revolute", "serial_chain"):
        raise ValidationError("RobotModel.kinematics_type 非法", value=kinematics_type)
    data["kinematics_type"] = kinematics_type
    is_serial = kinematics_type == "serial_chain"

    raw_joints = data.get("joints")
    if raw_joints is None:
        raw_joints = []
    if not isinstance(raw_joints, (list, tuple)):
        raise ValidationError("RobotModel.joints 必须为数组")
    joints = tuple(_decode_joint_model(item) for item in raw_joints)
    if is_serial and not joints:
        raise ValidationError("serial_chain 必须提供非空 joints")
    if not is_serial and joints:
        raise ValidationError("planar_revolute 不允许 joints")
    data["joints"] = joints

    dof = data.get("dof")
    if is_serial and dof is None:
        dof = len(joints)
        data["dof"] = dof
    if isinstance(dof, bool) or not isinstance(dof, int) or dof <= 0:
        raise ValidationError("RobotModel.dof 必须为正整数", dof=dof)
    if is_serial and dof != len(joints):
        raise ValidationError("serial_chain 的 dof 必须等于 joints 长度",
                              dof=dof, joints=len(joints))

    if is_serial:
        data.setdefault("joint_names", [j.name for j in joints])
        data.setdefault("joint_lower", [j.lower for j in joints])
        data.setdefault("joint_upper", [j.upper for j in joints])
        data.setdefault("home_configuration", [j.home for j in joints])
        data.setdefault("link_lengths", [])

    joint_names = data.get("joint_names")
    if joint_names is not None:
        if not isinstance(joint_names, (list, tuple)) or any(
            not isinstance(item, str) or not item.strip() for item in joint_names
        ):
            raise ValidationError("RobotModel.joint_names 必须为非空字符串列表")
        data["joint_names"] = tuple(joint_names)

    for key in MODEL_ARRAY_FIELDS:
        value = data.get(key)
        if value is None:
            continue
        array = np.asarray(value, dtype=float)
        if array.ndim != 1:
            raise ValidationError(f"RobotModel.{key} 必须为一维数组", ndim=array.ndim)
        if not np.all(np.isfinite(array)):
            raise ValidationError(f"RobotModel.{key} 含 NaN 或 Inf")
        if is_serial and key == "link_lengths":
            if array.size != 0:
                raise ValidationError("serial_chain 不允许非空 link_lengths")
            data[key] = array
            continue
        if array.shape != (dof,):
            raise ValidationError(
                f"RobotModel.{key} 长度必须等于 dof", shape=array.shape, dof=dof,
            )
        data[key] = array

    offset = data.get("end_effector_offset")
    if offset is None:
        data["end_effector_offset"] = np.eye(4)
    else:
        array = np.asarray(offset, dtype=float)
        if array.shape != (4, 4):
            raise ValidationError("RobotModel.end_effector_offset 必须为 4x4",
                                  shape=array.shape)
        if not np.all(np.isfinite(array)):
            raise ValidationError("RobotModel.end_effector_offset 含 NaN 或 Inf")
        data["end_effector_offset"] = array
    data.setdefault("base_frame", "base")
    data.setdefault("end_effector_frame", "ee")
    data.setdefault("max_velocity", None)
    data.setdefault("valid", True)

    # Nested RobotCapabilities: accept both tagged and plain dicts from agents.
    capabilities = raw.get("capabilities")
    if capabilities is not None:
        if isinstance(capabilities, dict):
            capabilities = {**capabilities}
            capabilities.setdefault("$type", "RobotCapabilities")
        decoded = decode(capabilities, "RobotCapabilities")
        if not isinstance(decoded, RobotCapabilities):
            raise ValidationError("RobotModel.capabilities 必须为 RobotCapabilities")
        data["capabilities"] = decoded
    else:
        data["capabilities"] = None
    return data
