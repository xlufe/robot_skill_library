"""JSON boundary. Only explicit data classes may be reconstructed from agent input."""
from dataclasses import fields
from enum import Enum
import math
import re

import numpy as np

from core import (
    GripperState, JointVector, ObjectState, PlanningConstraints, Pose, RobotCapabilities,
    RobotState, Trajectory, ValidationError, WorldState,
)

DATA_TYPES = {cls.__name__: cls for cls in (
    Pose, JointVector, Trajectory, PlanningConstraints, GripperState, RobotState, ObjectState, WorldState,
)}
ARRAY_TYPES = {"ndarray", "np.ndarray", "numpy.ndarray"}
SENSITIVE = re.compile(r"password|passwd|secret|token|credential|api.?key|authorization|private.?key|cookie|config", re.I)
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
        return {str(k): "[redacted]" if SENSITIVE.search(str(k)) else encode(v) for k, v in value.items()}
    if type(value) in DATA_TYPES.values() or isinstance(value, RobotCapabilities):
        return {"$type": type(value).__name__, **{f.name: encode(getattr(value, f.name)) for f in fields(value)}}
    raise ValidationError("Unsupported output type", type_name=type(value).__name__)


def decode(value, expected=None):
    if expected in ARRAY_TYPES:
        array = np.asarray(value, dtype=float)
        if not np.all(np.isfinite(array)):
            raise ValidationError("Array must contain finite numbers")
        return array
    if isinstance(value, list):
        return [decode(item) for item in value]
    if not isinstance(value, dict):
        if isinstance(value, float) and not math.isfinite(value):
            raise ValidationError("Number must be finite")
        return value
    tag = value.get("$type", expected if expected in DATA_TYPES else None)
    if tag is None:
        return {k: decode(v) for k, v in value.items()}
    if tag not in DATA_TYPES or (expected in DATA_TYPES and tag != expected):
        raise ValidationError("Unsupported or conflicting data type", expected=expected)
    cls = DATA_TYPES[tag]
    names = {f.name for f in fields(cls)}
    if set(value) - names - {"$type"}:
        raise ValidationError("Unknown data field", type_name=tag)
    data = {k: decode(v) for k, v in value.items() if k != "$type"}
    if cls is Trajectory:
        kind = "JointVector" if data.get("kind", "joint") == "joint" else "Pose"
        data["points"] = [decode(point, kind) for point in value.get("points", [])]
    if cls is ObjectState:
        data["pose"] = decode(value.get("pose"), "Pose")
        if not isinstance(data["pose"], Pose):
            raise ValidationError("ObjectState requires a Pose")
    return cls(**data)
