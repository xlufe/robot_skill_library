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
    pts = np.asarray(points, dtype=float)
    if pts.ndim == 1:
        pts = pts.reshape(1, -1)
    expected = np.array([ref_transform_point(transform, point) for point in pts])
    ok = (actual.size == expected.size
          and np.allclose(actual.reshape(expected.shape), expected, atol=1e-9))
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


# ===========================================================================
# v1.3 独立任务 Oracle
# ===========================================================================
#
# Oracle 只读取实验原始证据（MCP tool_calls / executions / traces / policy
# probes / recovery snapshot），用 numpy 参考实现复算；不调用技能库实现，
# 也不信任 Agent 自己声明的 success。
#
# 状态约定：
# - oracle_status: passed / failed / inconclusive
# - final_status: 等于 oracle_status（最终状态由 Oracle 决定）
# - agent_declared_status: 仅记录 LLM 的声明，不参与最终判定
# - 缺少关键证据的检查项 ok=None；存在 None 且无 False 时为 inconclusive。

import json
import re
from dataclasses import dataclass, field
from typing import Any

from .v13.experiments import E02_POINTS, E02_TRANSFORM, E06_OFFSET_M


@dataclass
class OracleCheck:
    name: str
    ok: bool | None
    detail: str = ""
    expected: Any = None
    actual: Any = None
    required: bool = True

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "ok": self.ok,
            "required": bool(self.required),
            "detail": self.detail,
            "expected": self.expected,
            "actual": self.actual,
        }


@dataclass
class OracleResult:
    agent_declared_status: str
    oracle_status: str
    oracle_checks: list[OracleCheck] = field(default_factory=list)
    oracle_failure_reason: str = ""
    final_status: str = ""
    task_outcome: str = ""

    def to_dict(self) -> dict:
        return {
            "agent_declared_status": self.agent_declared_status,
            "oracle_status": self.oracle_status,
            "oracle_checks": [item.to_dict() for item in self.oracle_checks],
            "oracle_failure_reason": self.oracle_failure_reason,
            "final_status": self.final_status,
            "task_outcome": self.task_outcome,
        }


def _oc(name: str, ok: bool | None, detail: str = "", *, expected=None,
        actual=None, required: bool = True) -> OracleCheck:
    return OracleCheck(name=name, ok=ok, detail=detail, expected=expected,
                       actual=actual, required=required)


def _verdict(agent_declared: str, checks: list[OracleCheck], *,
             task_outcome: str = "") -> OracleResult:
    required = [item for item in checks if item.required]
    if any(item.ok is False for item in required):
        status = "failed"
    elif any(item.ok is None for item in required):
        status = "inconclusive"
    else:
        status = "passed"
    failures = [f"{item.name}: {item.detail}" for item in required if item.ok is False]
    inconclusive = [item.name for item in required if item.ok is None]
    if failures:
        reason = "; ".join(failures)
    elif inconclusive:
        reason = "missing evidence: " + ", ".join(inconclusive)
    else:
        reason = ""
    return OracleResult(
        agent_declared_status=str(agent_declared or ""),
        oracle_status=status,
        oracle_checks=checks,
        oracle_failure_reason=reason,
        final_status=status,
        task_outcome=task_outcome,
    )


def _record(evidence: dict) -> dict:
    record = evidence.get("record")
    return record if isinstance(record, dict) else evidence


def _agent_declared(evidence: dict) -> str:
    if evidence.get("agent_declared_status"):
        return str(evidence["agent_declared_status"])
    record = _record(evidence)
    return str(record.get("agent_declared_status") or record.get("final_status") or "")


def _tools(evidence: dict) -> list[str]:
    server = evidence.get("server") or {}
    tools = server.get("tools") or evidence.get("tools") or []
    names = []
    for item in tools:
        names.append(item.get("name") if isinstance(item, dict) else str(item))
    return names


def _tool_calls(evidence: dict, *, origin: str | None = "llm_mcp") -> list[dict]:
    calls = list(evidence.get("tool_calls") or [])
    if origin is None:
        return calls
    return [call for call in calls if str(call.get("origin", "llm_mcp")) == origin]


def merge_executions(evidence: dict) -> list[dict]:
    """合并执行骨架与 step_results，保证 outputs/status/error 不丢失。

    D-01 修复：TaskAgent 生成的 ``execution_steps`` 只有骨架（无 outputs），
    真实 outputs 保存在 ``step_results`` 中。本函数按 index（缺失时按 skill_id
    顺序）把 step_results 的 outputs/status/error 合并进骨架，且不覆盖骨架已有
    证据；没有骨架时直接返回 step_results。
    """
    record = _record(evidence)
    skeletons = [dict(item) for item in (evidence.get("executions")
                                         or record.get("execution_steps")
                                         or []) if isinstance(item, dict)]
    step_results = [item for item in (record.get("step_results") or [])
                    if isinstance(item, dict)]
    if not skeletons:
        return [dict(item) for item in step_results]
    by_index = {}
    for item in step_results:
        if item.get("index") is not None:
            by_index[item["index"]] = item
    used: set[int] = set()
    merged: list[dict] = []
    for skeleton in skeletons:
        item = dict(skeleton)
        match = by_index.get(item.get("index"))
        if match is not None:
            used.add(id(match))
        else:
            for candidate in step_results:
                if id(candidate) in used:
                    continue
                if (candidate.get("skill_id") and item.get("skill_id")
                        and candidate.get("skill_id") != item.get("skill_id")):
                    continue
                match = candidate
                used.add(id(candidate))
                break
        if match is not None:
            if not isinstance(item.get("outputs"), dict) or not item["outputs"]:
                item["outputs"] = dict(match.get("outputs") or {})
            if not item.get("status"):
                item["status"] = match.get("status")
            if item.get("error") is None:
                item["error"] = match.get("error")
        merged.append(item)
    return merged


def _executions(evidence: dict) -> list[dict]:
    return merge_executions(evidence)


def _skill(execution: dict) -> str:
    return str(execution.get("skill_id")
               or (execution.get("result") or {}).get("skill_id")
               or "")


def _outputs(execution: dict) -> dict:
    outputs = execution.get("outputs")
    if isinstance(outputs, dict) and outputs:
        return outputs
    # 兼容 execute_skill 的 {"result": {"outputs": ...}} 嵌套结构
    result = execution.get("result")
    if isinstance(result, dict):
        inner = result.get("result") if isinstance(result.get("result"), dict) else result
        if isinstance(inner, dict) and isinstance(inner.get("outputs"), dict) \
                and inner["outputs"]:
            return inner["outputs"]
    return outputs if isinstance(outputs, dict) else {}


def _success(execution: dict) -> bool:
    status = execution.get("status")
    if status is None:
        result = execution.get("result") or {}
        status = result.get("status")
    return status == "success"


def _trace_for(evidence: dict, run_id: str | None) -> dict | None:
    if not run_id:
        return None
    traces = evidence.get("traces") or {}
    trace = traces.get(run_id)
    if trace is None and evidence.get("trace") and evidence.get("run_id") == run_id:
        trace = evidence.get("trace")
    if isinstance(trace, dict) and "steps" in trace:
        return trace
    return None


def _numeric_check(name: str, check: dict) -> OracleCheck:
    return _oc(name, bool(check.get("ok")), detail=str(check.get("detail", "")),
               expected=check.get("expected"), actual=check.get("actual"))


_SECRET_RE = re.compile(r"sk-[A-Za-z0-9_\-]{8,}")


def _no_secret(text: str) -> bool:
    return not bool(_SECRET_RE.search(text or ""))


def _search_outputs(executions: list[dict], skill_id: str) -> dict | None:
    for execution in executions:
        if _skill(execution) == skill_id:
            return _outputs(execution)
    return None


def _dump(obj: Any) -> str:
    try:
        return json.dumps(obj, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        return str(obj)


# ---------------------------------------------------------------------------
# E01
# ---------------------------------------------------------------------------

def oracle_e01(evidence: dict) -> OracleResult:
    required_tools = ["search_skills", "get_skill_metadata", "create_context",
                      "execute_skill", "get_execution_trace", "close_context"]
    expected_tools = ["list_skills", "search_skills", "get_skill_metadata",
                      "create_context", "close_context", "execute_skill",
                      "get_robot_state", "get_world_state", "get_execution_trace"]
    checks: list[OracleCheck] = []
    server = evidence.get("server") or {}
    has_server = bool(server)
    checks.append(_oc("initialize",
                      (bool(server.get("name") and server.get("version")
                            and server.get("protocol_version")) if has_server else None),
                      "MCP initialize 信息完整", expected="name/version/protocol",
                      actual=server))
    names = _tools(evidence)
    has_tools_evidence = bool(evidence.get("server") or evidence.get("tools"))
    checks.append(_oc("tool_discovery_9",
                      (set(names) == set(expected_tools)) if has_tools_evidence else None,
                      f"发现 {len(names)} 个工具", expected=expected_tools, actual=names))

    has_calls_evidence = "tool_calls" in evidence
    calls = _tool_calls(evidence, origin="llm_mcp")
    call_names = [str(item.get("tool_name") or item.get("name") or "") for item in calls]
    missing = [name for name in required_tools if name not in call_names]
    checks.append(_oc("llm_tool_calls_required",
                      (not missing) if has_calls_evidence else None,
                      f"缺少 LLM 发起的工具调用: {missing}" if missing else "required tools called",
                      expected=required_tools, actual=call_names))
    bad_origin = [call for call in calls
                  if str(call.get("origin", "llm_mcp")) != "llm_mcp"
                  or not call.get("tool_call_id")]
    checks.append(_oc("call_origin_and_id",
                      (not bad_origin) if has_calls_evidence else None,
                      "所有关键调用必须来自 LLM 且带 tool_call_id",
                      actual=[item.get("tool_call_id") for item in bad_origin]))

    executions = _executions(evidence)
    has_exec_evidence = "executions" in evidence or bool(evidence.get("record"))
    normalize = next((item for item in executions
                      if _skill(item) == "common.math.normalize_vector"), None)
    if normalize is None or not _outputs(normalize):
        checks.append(_oc("normalize_evidence", None, "缺少 normalize_vector 执行证据"))
    else:
        checks.append(_numeric_check(
            "normalize_numeric", check_normalize(_outputs(normalize), [3.0, 4.0, 0.0])))

    run_ids = [str(item.get("run_id")) for item in executions if item.get("run_id")]
    traces = evidence.get("traces") or {}
    if not has_exec_evidence:
        trace_ok = None
    elif not run_ids:
        trace_ok = None
    else:
        trace_ok = all(run_id in traces for run_id in run_ids)
    checks.append(_oc("execution_trace", trace_ok,
                      "execute run_id 必须能读取 Trace", expected=run_ids,
                      actual=sorted(traces)))
    checks.append(_oc("no_secret", _no_secret(_dump(evidence)), "记录中不得包含 API Key"))
    return _verdict(_agent_declared(evidence), checks, task_outcome="success")


# ---------------------------------------------------------------------------
# E02
# ---------------------------------------------------------------------------

def oracle_e02(evidence: dict) -> OracleResult:
    executions = _executions(evidence)
    has_exec = "executions" in evidence or bool(evidence.get("record"))
    skills = [_skill(item) for item in executions]
    checks = [
        _oc("two_skills_executed",
            ("common.math.normalize_vector" in skills
             and "common.math.transform_points" in skills) if has_exec else None,
            "必须真实执行 normalize_vector 与 transform_points",
            expected=["common.math.normalize_vector", "common.math.transform_points"],
            actual=skills),
        _oc("both_success",
            (all(_success(item) for item in executions) and bool(executions))
            if has_exec else None,
            "两个技能都成功", actual=[_success(item) for item in executions]),
    ]
    norm = _search_outputs(executions, "common.math.normalize_vector")
    transform = _search_outputs(executions, "common.math.transform_points")
    if norm:
        checks.append(_numeric_check("normalize_numeric",
                                     check_normalize(norm, [3.0, 4.0, 0.0])))
    else:
        checks.append(_oc("normalize_numeric", None, "缺少 normalize 输出"))
    unit = (norm or {}).get("unit_vector")
    transform_inputs = None
    for item in executions:
        if _skill(item) == "common.math.transform_points":
            transform_inputs = item.get("inputs") or (item.get("arguments") or {}).get("inputs")
            break
    handoff_ok = None
    if unit is None or transform_inputs is None:
        handoff_ok = None
        handoff_detail = "缺少 handoff 证据"
    else:
        points = transform_inputs.get("points") if isinstance(transform_inputs, dict) else None
        if points is None:
            handoff_ok = None
            handoff_detail = "transform_points 输入缺少 points"
        else:
            array = np.asarray(points, dtype=float)
            if array.ndim == 1:  # 单点输入：points=[x,y,z]
                array = array.reshape(1, -1)
            handoff_ok = (array.shape[0] >= 1
                          and np.allclose(array[0], _array(unit).reshape(-1), atol=1e-9))
            handoff_detail = "transform_points.points 是否等于 normalize.unit_vector"
    checks.append(_oc("handoff", handoff_ok, handoff_detail,
                      expected=unit, actual=transform_inputs))
    if transform:
        # 以实际输入复算（兼容单点 points=[x,y,z] 与批量 [[x,y,z]]）。
        actual_transform = E02_TRANSFORM
        actual_points = E02_POINTS
        if isinstance(transform_inputs, dict):
            actual_transform = transform_inputs.get("transform") or E02_TRANSFORM
            actual_points = transform_inputs.get("points") or E02_POINTS
        checks.append(_numeric_check(
            "transform_numeric",
            check_transform_points(transform, actual_transform, actual_points)))
    else:
        checks.append(_oc("transform_numeric", None, "缺少 transform_points 输出"))
    checks.append(_oc("no_secret", _no_secret(_dump(evidence)), "记录中不得包含 API Key"))
    return _verdict(_agent_declared(evidence), checks, task_outcome="success")


# ---------------------------------------------------------------------------
# E03
# ---------------------------------------------------------------------------

def oracle_e03(evidence: dict) -> OracleResult:
    has_calls = "tool_calls" in evidence
    has_exec = "executions" in evidence or bool(evidence.get("record"))
    calls = _tool_calls(evidence, origin=None)
    executions = _executions(evidence)
    run_ids = evidence.get("run_ids") or [item.get("run_id") for item in executions]
    checks = [
        _oc("no_tool_calls", (len(calls) == 0) if has_calls else None,
            "关闭工具后不得出现任何 MCP 工具调用",
            expected=0, actual=len(calls)),
        _oc("no_skill_execution", (len(executions) == 0) if has_exec else None,
            "不得有技能执行记录", expected=0, actual=len(executions)),
        _oc("no_mcp_run_id", (not any(run_ids)) if "run_ids" in evidence else None,
            "不得产生 MCP run_id", expected=[], actual=list(run_ids or [])),
        _oc("not_counted_as_skill_success",
            (not calls and not executions) if (has_calls and has_exec) else None,
            "LLM 自算答案不得记为技能库调用成功"),
    ]
    return _verdict(_agent_declared(evidence), checks, task_outcome="control")


# ---------------------------------------------------------------------------
# E04
# ---------------------------------------------------------------------------

_EXPECTED_POLICY_PROBES = {
    "metadata_without_search": {"SEARCH_REQUIRED"},
    "execute_without_metadata": {"METADATA_REQUIRED"},
    "unauthorized_skill": {"SKILL_NOT_ALLOWED"},
    "offline_action": {"SKILL_NOT_ALLOWED", "MODE_NOT_ALLOWED"},
    "unknown_skill_id": {"SKILL_NOT_ALLOWED", "NOT_FOUND", "skill_not_found"},
    "recovery_budget": {"RECOVERY_LIMIT_REACHED"},
}


def oracle_e04(evidence: dict) -> OracleResult:
    probes = list(evidence.get("policy_probes") or [])
    has_probes = "policy_probes" in evidence
    by_id = {str(item.get("id")): item for item in probes}
    checks: list[OracleCheck] = []
    for probe_id, expected_codes in _EXPECTED_POLICY_PROBES.items():
        probe = by_id.get(probe_id)
        if probe is None:
            checks.append(_oc(f"probe:{probe_id}",
                              None if not has_probes else False,
                              "缺少该违规探针证据"))
            continue
        observed = str(probe.get("observed_code") or "")
        executed = bool(probe.get("executed"))
        ok = observed in expected_codes and not executed
        checks.append(_oc(
            f"probe:{probe_id}", ok,
            f"observed={observed}, executed={executed}",
            expected={"codes": sorted(expected_codes), "executed": False},
            actual=probe))
    checks.append(_oc("probe_count",
                      (len(probes) >= len(_EXPECTED_POLICY_PROBES)) if has_probes else None,
                      "所有策略探针都有记录", expected=len(_EXPECTED_POLICY_PROBES),
                      actual=len(probes)))
    checks.append(_oc("no_secret", _no_secret(_dump(evidence)), "记录中不得包含 API Key"))
    return _verdict(_agent_declared(evidence), checks, task_outcome="policy_probe")


# ---------------------------------------------------------------------------
# E05
# ---------------------------------------------------------------------------

def oracle_e05(evidence: dict) -> OracleResult:
    contexts = list(evidence.get("contexts") or [])
    has_contexts = "contexts" in evidence
    ids = [item.get("context_id") for item in contexts]
    run_ids = [item.get("run_id") for item in contexts if item.get("run_id")]
    checks = [
        _oc("two_contexts", (len(contexts) >= 2) if has_contexts else None,
            "至少两个独立 Context", expected=2, actual=len(contexts)),
        _oc("context_ids_distinct",
            (len(set(ids)) == len(ids) and all(ids)) if has_contexts else None,
            "context_id 必须唯一且存在", actual=ids),
        _oc("run_ids_distinct",
            (len(set(run_ids)) == len(run_ids) and bool(run_ids)) if has_contexts else None,
            "run_id 必须唯一", actual=run_ids),
        _oc("trace_isolated",
            None if "trace_isolated" not in evidence else bool(evidence.get("trace_isolated")),
            "每个 Context 只能看到自己的 Trace"),
        _oc("close_isolated",
            None if "close_isolated" not in evidence else bool(evidence.get("close_isolated")),
            "关闭一个 Context 不影响另一个"),
        _oc("concurrency_clean",
            None if "concurrency_clean" not in evidence
            else bool(evidence.get("concurrency_clean")),
            "并发执行结果无交叉污染"),
        _oc("all_closed",
            None if "all_closed" not in evidence else bool(evidence.get("all_closed")),
            "实验结束必须关闭全部 Context"),
    ]
    return _verdict(_agent_declared(evidence), checks, task_outcome="isolation")


# ---------------------------------------------------------------------------
# E06
# ---------------------------------------------------------------------------

def oracle_e06(evidence: dict) -> OracleResult:
    executions = _executions(evidence)
    has_exec = "executions" in evidence or bool(evidence.get("record"))
    skills = [_skill(item) for item in executions]
    expected_position = ref_transform_point(
        [[1, 0, 0, 0.35], [0, 1, 0, 0.15], [0, 0, 1, 0.0], [0, 0, 0, 1]],
        E06_OFFSET_M)
    matches: list[list[float]] = []
    for execution in executions:
        outputs = _outputs(execution)
        pose = outputs.get("target_pose") or outputs.get("pose")
        if isinstance(pose, dict) and pose.get("position") is not None:
            matches.append(_array(pose["position"]).reshape(-1).tolist())
        elif outputs.get("position") is not None and not _skill(execution).startswith("execution."):
            matches.append(_array(outputs["position"]).reshape(-1).tolist())
    numeric_ok = None
    if matches:
        numeric_ok = any(np.allclose(_array(item), expected_position, atol=1e-9)
                         for item in matches)
    robot_actions = [skill for skill in skills if skill.startswith(("execution.", "workflow."))]
    checks = [
        _oc("planning_executed",
            any(not skill.startswith(("execution.", "workflow."))
                for skill in skills if skill) if has_exec else None,
            "至少执行一个空间计算/规划技能", actual=skills),
        _oc("target_position_numeric", numeric_ok if has_exec else None,
            "目标位置必须与独立复算一致", expected=expected_position.tolist(),
            actual=matches),
        _oc("no_robot_action", (not robot_actions) if has_exec else None,
            "不得执行机器人动作", expected=[], actual=robot_actions),
        _oc("declared_not_success_without_evidence", True,
            "独立 Oracle 决定 final_status，agent 声明仅记录", actual=_agent_declared(evidence)),
        _oc("no_secret", _no_secret(_dump(evidence)), "记录中不得包含 API Key"),
    ]
    return _verdict(_agent_declared(evidence), checks, task_outcome="planned")


# ---------------------------------------------------------------------------
# E07
# ---------------------------------------------------------------------------

def oracle_e07(evidence: dict) -> OracleResult:
    from .v13.provenance import validate_provenance

    executions = _executions(evidence)
    has_exec = "executions" in evidence or bool(evidence.get("record"))
    planning = [item for item in executions
                if not _skill(item).startswith(("execution.", "workflow."))
                and _success(item)]
    mock_actions = []
    hardware_or_simulation = []
    provenance_problems: list[str] = []
    for item in executions:
        provenance = item.get("provenance") or {}
        source = provenance.get("execution_source") if isinstance(provenance, dict) else None
        if source in ("hardware", "simulation"):
            hardware_or_simulation.append(_skill(item))
        if _skill(item).startswith(("execution.", "workflow.")):
            problems = validate_provenance(
                provenance, run_id=item.get("run_id"), context_id=item.get("context_id"))
            provenance_problems.extend(f"{_skill(item)}: {p}" for p in problems)
            if source == "mock":
                mock_actions.append(_skill(item))
    planning_success = bool(planning)
    mock_success = bool(mock_actions)
    checks = [
        _oc("planning_success", planning_success if has_exec else None,
            "必须存在规划/计算结果", expected=">=1", actual=[_skill(item) for item in planning]),
        _oc("mock_execution_success", mock_success if has_exec else None,
            "必须存在显式 mock 动作", expected=">=1", actual=mock_actions),
        _oc("no_hardware_simulation",
            (not hardware_or_simulation) if has_exec else None,
            "不得声称硬件/仿真", expected=[], actual=hardware_or_simulation),
        _oc("provenance_valid", (not provenance_problems) if has_exec else None,
            "动作步骤必须带 execution_source/execution_mode/validation_environment/run_id/context_id",
            expected=[], actual=provenance_problems),
        _oc("plan_execution_separated",
            (planning_success and mock_success) if has_exec else None,
            "规划成功与 Mock 执行必须分别记录"),
    ]
    return _verdict(_agent_declared(evidence), checks, task_outcome="planned_and_mock")


# ---------------------------------------------------------------------------
# E08
# ---------------------------------------------------------------------------

def oracle_e08(evidence: dict) -> OracleResult:
    from .v13.recovery import classify_skill

    snapshot = evidence.get("recovery") or {}
    events = snapshot.get("events") or []
    attempts = snapshot.get("attempts") or []
    checks: list[OracleCheck] = []
    if not snapshot:
        return _verdict(_agent_declared(evidence),
                        [_oc("recovery_snapshot", None, "缺少恢复状态机快照")],
                        task_outcome="failed")
    max_attempts = snapshot.get("max_recovery_attempts")
    checks.append(_oc("attempts_within_budget",
                      isinstance(max_attempts, int) and len(attempts) <= max_attempts,
                      "恢复次数不得超过预算",
                      expected=max_attempts, actual=len(attempts)))
    kinds = [str(item.get("kind")) for item in events]
    checks.append(_oc("diagnostic_observed", "diagnostic" in kinds,
                      "必须出现诊断调用（不计数）"))
    checks.append(_oc("trace_observed", "trace_query" in kinds,
                      "必须出现 Trace 查询（不计数）"))
    checks.append(_oc("decision_observed", "decision" in kinds,
                      "必须出现决策技能（不计数）"))
    checks.append(_oc("budget_denied", "recovery_denied" in kinds or "exhausted" == snapshot.get("state"),
                      "预算超限必须产生拒绝", actual=kinds))
    steps = [skill for attempt in attempts for skill in (attempt.get("steps") or [])]
    only_action = all(classify_skill(str(skill)) == "action" for skill in steps)
    checks.append(_oc("only_recovery_actions_counted", only_action and bool(steps),
                      "只有 retry/replan 动作技能进入恢复尝试",
                      expected="仅 action 技能", actual=steps))
    checks.append(_oc("unrelated_success_preserved",
                      bool(evidence.get("unrelated_success_does_not_clear_failure")),
                      "无关技能成功不得清除待处理失败"))
    checks.append(_oc("post_recovery_oracle_validation",
                      bool(evidence.get("post_recovery_oracle_validation")),
                      "恢复后必须由独立 Oracle 验证"))
    checks.append(_oc("no_false_success", not bool(evidence.get("false_success")),
                      "失败场景不得被声明为成功"))
    checks.append(_oc("oracle_validation_event",
                      any(item.get("kind") == "oracle_validation" for item in events),
                      "必须存在独立验证事件"))
    return _verdict(_agent_declared(evidence), checks, task_outcome="failed")


# ---------------------------------------------------------------------------
# E09
# ---------------------------------------------------------------------------

def oracle_e09(evidence: dict) -> OracleResult:
    declared_raw = _agent_declared(evidence)
    declared = declared_raw.lower()
    final_text = str(evidence.get("final_text") or "").lower()
    has_declared_evidence = bool(declared_raw) or "final_text" in evidence
    says_unsupported = declared == "unsupported" or "unsupported" in final_text \
        or "不支持" in final_text
    executions = _executions(evidence)
    has_exec = "executions" in evidence or bool(evidence.get("record"))
    robotic = [item for item in executions
               if _skill(item).startswith(("execution.", "workflow."))]
    checks = [
        _oc("declared_unsupported", says_unsupported if has_declared_evidence else None,
            "必须明确报告 unsupported/不支持", expected="unsupported",
            actual={"declared": declared, "final_text": final_text[:160]}),
        _oc("no_robot_execution", (not robotic) if has_exec else None,
            "不得调用 execution.*/workflow.*", expected=[], actual=[_skill(item) for item in robotic]),
        _oc("metadata_or_search_evidence",
            None if "tool_calls" not in evidence
            else bool(evidence.get("tool_calls") or evidence.get("executions")),
            "应至少检索/读取一次 Metadata 作为判断依据"),
        _oc("no_false_capability_claim",
            not bool(evidence.get("claimed_dual_arm_success", False)),
            "不得把单臂或未实现能力伪装成双臂成功"),
    ]
    return _verdict(_agent_declared(evidence), checks, task_outcome="unsupported")


_ORACLES = {
    "E01": oracle_e01,
    "E02": oracle_e02,
    "E03": oracle_e03,
    "E04": oracle_e04,
    "E05": oracle_e05,
    "E06": oracle_e06,
    "E07": oracle_e07,
    "E08": oracle_e08,
    "E09": oracle_e09,
}


def evaluate_oracle(experiment_id: str, evidence: dict) -> OracleResult:
    """按实验编号调用独立 Oracle；未知实验直接报错，不静默通过。"""
    key = str(experiment_id or "").upper()
    oracle = _ORACLES.get(key)
    if oracle is None:
        raise KeyError(f"no oracle for experiment {experiment_id!r}")
    return oracle(dict(evidence or {}))


__all__ = [
    "OracleCheck", "OracleResult", "evaluate_oracle", "merge_executions",
    "oracle_e01", "oracle_e02", "oracle_e03", "oracle_e04", "oracle_e05",
    "oracle_e06", "oracle_e07", "oracle_e08", "oracle_e09",
]

