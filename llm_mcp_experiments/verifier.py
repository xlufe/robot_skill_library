"""独立数值校验：只用 numpy 按数学定义复算，不复用技能库实现。

每个 check_* 接收 MCP execute_skill 的 outputs（JSON list），返回
{"ok": bool, "detail": str, "expected": ..., "actual": ...}。
"""
from __future__ import annotations

import numpy as np


def _array(value) -> np.ndarray:
    return np.asarray(value, dtype=float)


def _result(ok: bool, detail: str, expected=None, actual=None) -> dict:
    return {"ok": bool(ok), "detail": detail, "expected": expected, "actual": actual}


# ---------- 独立数学参考实现（逐点/逐元素，不复用技能代码） ----------

def ref_normalize(vector):
    v = _array(vector).reshape(-1)
    norm = float(np.sqrt(np.sum(v * v)))
    return norm, v / norm


def ref_rotation_from_quaternion(q):
    x, y, z, w = _array(q).reshape(-1)
    n = np.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def ref_transform_point(transform, point):
    T = _array(transform)
    p = _array(point).reshape(3)
    return T[:3, :3] @ p + T[:3, 3]


def ref_fk(q, link_lengths):
    q = _array(q).reshape(-1)
    lengths = _array(link_lengths).reshape(-1)
    position = np.zeros(3)
    angle = 0.0
    for index, length in enumerate(lengths):
        angle += q[index]
        position = position + length * np.array([np.cos(angle), np.sin(angle), 0.0])
    return position, angle


def ref_jacobian(q, link_lengths):
    q = _array(q).reshape(-1)
    lengths = _array(link_lengths).reshape(-1)
    end, _ = ref_fk(q, lengths)
    J = np.zeros((3, len(lengths)))
    position = np.zeros(3)
    angle = 0.0
    for index, length in enumerate(lengths):
        angle += q[index]
        direction = np.array([np.cos(angle), np.sin(angle), 0.0])
        delta = end - position
        J[0, index] = -delta[1]
        J[1, index] = delta[0]
        position = position + length * direction
    return J


DEFAULT_MODEL = {"link_lengths": (0.3, 0.25, 0.15), "dof": 3,
                 "joint_lower": (-np.pi, -np.pi, -np.pi), "joint_upper": (np.pi, np.pi, np.pi)}


# ---------- 各技能输出校验 ----------

def check_normalize(outputs: dict, vector) -> dict:
    if "unit_vector" not in outputs or "norm" not in outputs:
        return _result(False, "缺少 unit_vector/norm 输出", None, outputs)
    norm, unit = ref_normalize(vector)
    ok = (abs(float(outputs["norm"]) - norm) <= 1e-9
          and np.allclose(_array(outputs["unit_vector"]), unit, atol=1e-9))
    return _result(ok, f"独立复算 norm={norm:.6f}, unit={unit.tolist()}", unit.tolist(), outputs)


def check_transform_point(outputs: dict, transform, point) -> dict:
    key = "transformed_point" if "transformed_point" in outputs else "transformed"
    if key not in outputs:
        return _result(False, "缺少 transformed_point/transformed 输出", None, outputs)
    actual = _array(outputs[key]).reshape(-1)
    expected = ref_transform_point(transform, point)
    ok = np.allclose(actual, expected, atol=1e-9)
    return _result(ok, "独立复算 R·p+t", expected.tolist(), actual.tolist())


def check_transform_points(outputs: dict, transform, points) -> dict:
    if "transformed" not in outputs:
        return _result(False, "缺少 transformed 输出", None, outputs)
    actual = _array(outputs["transformed"])
    expected = np.array([ref_transform_point(transform, point) for point in points])
    ok = actual.shape == expected.shape and np.allclose(actual, expected, atol=1e-9)
    return _result(ok, "独立逐点复算 R·p+t", expected.tolist(), actual.tolist())


def check_interpolate(outputs: dict, start, end, steps) -> dict:
    if "points" not in outputs:
        return _result(False, "缺少 points 输出", None, outputs)
    actual = _array(outputs["points"])
    a, b = _array(start), _array(end)
    expected = np.array([a + (b - a) * (i / (steps - 1)) for i in range(steps)])
    ok = actual.shape == (steps, a.size) and np.allclose(actual, expected, atol=1e-9)
    return _result(ok, f"独立复算 {steps} 点线性插值", expected.tolist(), actual.tolist())


def check_quat_to_rotmat(outputs: dict, quaternion) -> dict:
    if "matrix" not in outputs:
        return _result(False, "缺少 matrix 输出", None, outputs)
    actual = _array(outputs["matrix"])
    expected = ref_rotation_from_quaternion(quaternion)
    ok = np.allclose(actual, expected, atol=1e-9)
    return _result(ok, "独立复算 R(q)", expected.tolist(), actual.tolist())


def check_rotmat_to_quat(outputs: dict, matrix) -> dict:
    if "quaternion" not in outputs:
        return _result(False, "缺少 quaternion 输出", None, outputs)
    q = _array(outputs["quaternion"]).reshape(-1)
    R = _array(matrix)
    unit_ok = abs(float(np.linalg.norm(q)) - 1.0) <= 1e-9
    roundtrip = ref_rotation_from_quaternion(q)
    roundtrip_ok = np.allclose(roundtrip, R, atol=1e-6)
    ok = unit_ok and roundtrip_ok
    return _result(ok, "q 单位范数且独立 R(q) 回代一致", R.tolist(), q.tolist())


def check_fk(outputs: dict, q, link_lengths=DEFAULT_MODEL["link_lengths"]) -> dict:
    pose = outputs.get("end_effector_pose")
    if not isinstance(pose, dict):
        return _result(False, "缺少 end_effector_pose 输出", None, outputs)
    actual = _array(pose.get("position", []))
    expected, angle = ref_fk(q, link_lengths)
    position_ok = actual.shape == (3,) and np.allclose(actual, expected, atol=1e-9)
    orientation = _array(pose.get("orientation", [0, 0, 0, 1]))
    expected_q = np.array([0.0, 0.0, np.sin(angle / 2), np.cos(angle / 2)])
    orientation_ok = np.allclose(orientation, expected_q, atol=1e-9) or np.allclose(
        orientation, -expected_q, atol=1e-9)
    ok = position_ok and orientation_ok
    return _result(ok, "独立复算平面臂 FK", expected.tolist(), actual.tolist())


def check_jacobian(outputs: dict, q, link_lengths=DEFAULT_MODEL["link_lengths"]) -> dict:
    if "jacobian" not in outputs:
        return _result(False, "缺少 jacobian 输出", None, outputs)
    actual = _array(outputs["jacobian"])
    expected = ref_jacobian(q, link_lengths)
    ok = actual.shape == expected.shape and np.allclose(actual, expected, atol=1e-9)
    return _result(ok, "独立复算 J_i = ẑ×(p_end−p_i)", expected.tolist(), actual.tolist())


def check_joint_limits(outputs: dict, q, link_lengths=None,
                       lower=DEFAULT_MODEL["joint_lower"], upper=DEFAULT_MODEL["joint_upper"]) -> dict:
    if "within_limits" not in outputs or "clipped" not in outputs:
        return _result(False, "缺少 within_limits/clipped 输出", None, outputs)
    values = _array(q).reshape(-1)
    lo, hi = _array(lower), _array(upper)
    clipped = np.clip(values, lo, hi)
    within = bool(np.all(np.abs(clipped - values) <= 1e-9))
    ok = bool(outputs["within_limits"]) == within and np.allclose(_array(outputs["clipped"]), clipped, atol=1e-9)
    return _result(ok, f"独立复算 within={within}", clipped.tolist(), outputs)


def check_reachability(outputs: dict, target_xy, link_lengths=DEFAULT_MODEL["link_lengths"]) -> dict:
    if "reachable" not in outputs:
        return _result(False, "缺少 reachable 输出", None, outputs)
    total = float(np.sum(_array(link_lengths)))
    distance = float(np.linalg.norm(_array(target_xy)))
    # 平面臂只能到达 [ |l_max - l_others|, total ] 的半径范围；这里只做保守范围判断
    reachable_possible = distance <= total + 1e-6
    ok = bool(outputs["reachable"]) == reachable_possible
    return _result(ok, f"total_length={total:.3f}, target_distance={distance:.3f}",
                   reachable_possible, bool(outputs["reachable"]))
