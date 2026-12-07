"""实验任务集：任务描述、固定测试数据、期望技能与评分逻辑。

任务描述对 A/B 两组保持一致；差别只在运行时的 system prompt 与可用工具。
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from . import verifier

DEFAULT_LINKS = (0.3, 0.25, 0.15)


# ---------------------------------------------------------------- 记录解析工具

def execute_steps(record: dict) -> list[dict]:
    """从 MCP 工具调用记录中提取真实的 execute_skill 步骤。"""
    steps = []
    for call in record.get("tool_calls", []):
        if call.get("name") != "execute_skill" or call.get("is_error"):
            continue
        payload = call.get("result") or {}
        result = payload.get("result") or {}
        steps.append({
            "skill_id": call.get("arguments", {}).get("skill_id"),
            "inputs": call.get("arguments", {}).get("inputs", {}),
            "status": result.get("status"),
            "outputs": result.get("outputs", {}),
            "error": result.get("error", ""),
            "run_id": payload.get("run_id"),
        })
    return steps


def searched_skill_ids(record: dict) -> list[str]:
    """从 search_skills / list_skills / get_skill_metadata 记录中提取出现过的技能 id。"""
    found: list[str] = []
    for call in record.get("tool_calls", []):
        payload = call.get("result") or {}
        if call.get("name") == "get_skill_metadata" and isinstance(payload, dict):
            skill_id = payload.get("skill_id") or call.get("arguments", {}).get("skill_id")
            if skill_id:
                found.append(skill_id)
        elif call.get("name") in ("search_skills", "list_skills"):
            for item in (payload or {}).get("skills", []) if isinstance(payload, dict) else []:
                if item.get("skill_id"):
                    found.append(item["skill_id"])
    return list(dict.fromkeys(found))


def metadata_read(record: dict, skill_id: str) -> bool:
    for call in record.get("tool_calls", []):
        if call.get("name") == "get_skill_metadata" and call.get("arguments", {}).get("skill_id") == skill_id:
            return True
    return False


def metadata_read_all(record: dict, skill_ids) -> dict:
    """返回“每个期望技能是否被读取 metadata”的明细（多技能任务必须全部读取）。"""
    return {skill_id: metadata_read(record, skill_id) for skill_id in skill_ids}


def discovered_all(record: dict, skill_ids) -> bool:
    """多技能任务：全部期望技能都必须出现在检索结果中。"""
    searched = set(searched_skill_ids(record))
    return bool(skill_ids) and all(skill_id in searched for skill_id in skill_ids)


def extract_json_objects(text: str) -> list[dict]:
    """从自由文本中提取所有顶层 JSON 对象（容忍 ```json 围栏与前后解释文字）。"""
    objects: list[dict] = []
    decoder = json.JSONDecoder()
    index = 0
    while index < len(text or ""):
        start = text.find("{", index)
        if start == -1:
            break
        try:
            value, end = decoder.raw_decode(text, start)
        except json.JSONDecodeError:
            index = start + 1
            continue
        if isinstance(value, dict):
            objects.append(value)
        index = max(end, start + 1)
    return objects


def extract_code(text: str) -> str:
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text or "", re.DOTALL)
    if not blocks:
        return ""
    return max(blocks, key=len).strip()


def _norm(value) -> float:
    return float(np.linalg.norm(np.asarray(value, dtype=float)))


# ---------------------------------------------------------------- Task 定义

@dataclass
class Task:
    task_id: str
    experiment: str
    title: str
    description: str
    data_block: str
    expected_skills: tuple[str, ...]
    groups: tuple[str, ...] = ("B",)
    needs_code: bool = False
    check: Callable[[dict], dict] = field(default_factory=lambda record: {})
    # A 组（无技能库）统一要求生成并运行代码；以下字段用于 A 组专属任务
    a_code: bool = False
    a_prompt: str = ""
    check_a: Callable[[dict], dict] | None = None


TASKS: list[Task] = []


# ---------------- 实验一：技能自主发现 ----------------

def final_text(record: dict) -> str:
    outputs = record.get("outputs")
    if isinstance(outputs, dict) and isinstance(outputs.get("final_text"), str):
        return outputs["final_text"]
    return record.get("final_text", "") or ""


def _discovery(record: dict, expected: tuple[str, ...]) -> dict:
    searched = searched_skill_ids(record)
    objects = extract_json_objects(final_text(record))
    selected = ""
    for obj in reversed(objects):
        value = obj.get("selected_skill_id")
        if isinstance(value, str):
            selected = value
            break
    discovery_ok = selected in expected
    search_hit = discovered_all(record, expected)
    read_detail = metadata_read_all(record, expected)
    metadata_ok = all(read_detail.values())
    return {
        "skill_discovery_ok": discovery_ok,
        "search_hit_ok": search_hit,
        "metadata_read_ok": metadata_ok,
        "metadata_read_detail": read_detail,
        "selected_skill_id": selected,
        "searched_skill_ids": searched,
        "final_json": objects[-1] if objects else None,
    }


DISCOVERY_TASKS = [
    ("disc_normalize", "对一个三维向量 [3, 4, 0] 求其单位向量（方向不变、长度为 1）。",
     "common.math.normalize_vector"),
    ("disc_transform_points",
     "已知一个 4x4 齐次变换矩阵 T（表示从源坐标系到目标坐标系的刚体变换），以及一组 2 个三维点；"
     "要求把这组点全部变换到目标坐标系。",
     "common.math.transform_points"),
    ("disc_rotmat_to_quat", "已知一个 3x3 旋转矩阵 R，求与它等价的单位四元数 (x, y, z, w)。",
     "common.geometry.rotmat_to_quat"),
    ("disc_coordinate_transform",
     "已知一个 Pose（位置 + 四元数）表示源坐标系在目标坐标系中的位姿，求某个 3D 点在目标坐标系中的坐标。",
     "common.geometry.coordinate_transform"),
    ("disc_forward_kinematics",
     "已知 3 自由度平面机械臂的关节角 q=[0.1, 0.2, 0.3]，连杆长度 [0.3, 0.25, 0.15]（离线模型），"
     "求末端执行器位姿。",
     "common.kinematics.forward_kinematics"),
]
for task_id, description, expected in DISCOVERY_TASKS:
    TASKS.append(Task(
        task_id=task_id, experiment="exp1_discovery", title="技能自主发现",
        description=description, data_block="", expected_skills=(expected,),
        groups=("B",),
        check=lambda record, expected=(expected,): _discovery(record, expected),
    ))


# ---------------- 实验二：单技能正确调用 ----------------

def _single_skill_check(record: dict, case_checks: list[dict], expected_skill: str) -> dict:
    steps = execute_steps(record)
    relevant = [step for step in steps if step["skill_id"] == expected_skill]
    results = []
    expected_rejection_cases: list[dict] = []
    unexpected_failure_cases: list[dict] = []
    read_detail = metadata_read_all(record, (expected_skill,))
    for case in case_checks:
        matched = None
        for step in relevant:
            if case["match"](step):
                matched = step
                break
        if case["expect"] == "reject":
            rejected = matched is None or matched["status"] != "success"
            results.append({
                "label": case["label"], "expected_outcome": case["expect"],
                "called": matched is not None, "ok": bool(rejected), "numeric_ok": None,
                "detail": {},
            })
            expected_rejection_cases.append({"label": case["label"], "rejected": bool(rejected)})
            continue
        verify_detail = case["verify"](matched) if matched and matched["status"] == "success" else {}
        ok = bool(matched is not None and matched["status"] == "success" and verify_detail.get("ok"))
        results.append({
            "label": case["label"], "expected_outcome": case["expect"],
            "called": matched is not None, "ok": bool(ok), "numeric_ok": bool(ok),
            "detail": verify_detail,
        })
        unexpected_failure_cases.append({
            "label": case["label"], "called": matched is not None,
            "status": matched["status"] if matched else None, "ok": bool(ok),
        })
    return {
        "skill_discovery_ok": discovered_all(record, (expected_skill,)),
        "metadata_read_ok": all(read_detail.values()),
        "metadata_read_detail": read_detail,
        "execution_calls": len(relevant),
        "arg_correct_ok": all(item["called"] for item in results if item["expected_outcome"] != "reject"),
        "execution_ok": all(item["ok"] for item in results if item["expected_outcome"] != "reject"),
        "numeric_ok": all(item["numeric_ok"] for item in results if item["expected_outcome"] != "reject"),
        "expected_rejection_cases": expected_rejection_cases,
        "unexpected_failure_cases": unexpected_failure_cases,
        "case_results": results,
    }


EXP2_CASES = {
    "single_normalize": {
        "skill": "common.math.normalize_vector",
        "data": "正常：vector=[3,4,0]；边界：vector=[5]（一维向量）；非法：vector=[0,0,0]（零向量）。",
        "cases": [
            {"label": "normal", "expect": "success",
             "match": lambda s: s["inputs"].get("vector") == [3, 4, 0],
             "verify": lambda s: verifier.check_normalize(s["outputs"], [3, 4, 0])},
            {"label": "boundary_1d", "expect": "success",
             "match": lambda s: s["inputs"].get("vector") == [5],
             "verify": lambda s: verifier.check_normalize(s["outputs"], [5])},
            {"label": "invalid_zero", "expect": "reject",
             "match": lambda s: s["inputs"].get("vector") == [0, 0, 0], "verify": lambda s: {}},
        ],
    },
    "single_transform": {
        "skill": "common.math.transform_points",
        "data": (
            "正常：T = [[0,-1,0,1],[1,0,0,2],[0,0,1,3],[0,0,0,1]]（绕 z 90° + 平移 [1,2,3]），"
            "points=[[1,0,0],[0,1,0]]；边界：同一 T、points=[[0,0,0]]；"
            "非法：T 最后一行改为 [1,2,3,4]（非齐次矩阵）。"
        ),
        "cases": [
            {"label": "normal", "expect": "success",
             "match": lambda s: s["inputs"].get("points") == [[1, 0, 0], [0, 1, 0]],
             "verify": lambda s, T=[[0, -1, 0, 1], [1, 0, 0, 2], [0, 0, 1, 3], [0, 0, 0, 1]]:
                 verifier.check_transform_points(s["outputs"], T, [[1, 0, 0], [0, 1, 0]])},
            {"label": "boundary_single_point", "expect": "success",
             "match": lambda s: s["inputs"].get("points") == [[0, 0, 0]],
             "verify": lambda s, T=[[0, -1, 0, 1], [1, 0, 0, 2], [0, 0, 1, 3], [0, 0, 0, 1]]:
                 verifier.check_transform_points(s["outputs"], T, [[0, 0, 0]])},
            {"label": "invalid_non_homogeneous", "expect": "reject",
             "match": lambda s: s["inputs"].get("transform", [[0] * 4] * 4)[-1] == [1, 2, 3, 4],
             "verify": lambda s: {}},
        ],
    },
    "single_interpolate": {
        "skill": "common.math.interpolate_segment",
        "data": "正常：start=[0,0,0]，end=[1,2,3]，steps=5；边界：steps=2；非法：steps=1。",
        "cases": [
            {"label": "normal", "expect": "success",
             "match": lambda s: s["inputs"].get("steps") == 5,
             "verify": lambda s: verifier.check_interpolate(s["outputs"], [0, 0, 0], [1, 2, 3], 5)},
            {"label": "boundary_two_steps", "expect": "success",
             "match": lambda s: s["inputs"].get("steps") == 2,
             "verify": lambda s: verifier.check_interpolate(s["outputs"], [0, 0, 0], [1, 2, 3], 2)},
            {"label": "invalid_one_step", "expect": "reject",
             "match": lambda s: s["inputs"].get("steps") == 1, "verify": lambda s: {}},
        ],
    },
    "single_quat_to_rotmat": {
        "skill": "common.geometry.quat_to_rotmat",
        "data": "正常：quaternion=[0,0,0,1]（恒等）；边界：quaternion=[0,0,0,2]（非单位，应自动归一化）；"
                "非法：quaternion=[0,0,0,0]（零四元数）。",
        "cases": [
            {"label": "normal", "expect": "success",
             "match": lambda s: s["inputs"].get("quaternion") == [0, 0, 0, 1],
             "verify": lambda s: verifier.check_quat_to_rotmat(s["outputs"], [0, 0, 0, 1])},
            {"label": "boundary_non_unit", "expect": "success",
             "match": lambda s: s["inputs"].get("quaternion") == [0, 0, 0, 2],
             "verify": lambda s: verifier.check_quat_to_rotmat(s["outputs"], [0, 0, 0, 2])},
            {"label": "invalid_zero", "expect": "reject",
             "match": lambda s: s["inputs"].get("quaternion") == [0, 0, 0, 0], "verify": lambda s: {}},
        ],
    },
    "single_joint_limits": {
        "skill": "common.kinematics.check_joint_limits",
        "data": (
            "正常：joint_positions=[0.1,0.2,0.3]；边界：joint_positions=[3.141592653589793,-3.141592653589793,0]；"
            "超限（合法否定，技能应成功且 within_limits=false）：[4,0,0]；"
            "非法（形状错误，应被拒绝）：[0.1]。"
        ),
        "cases": [
            {"label": "normal", "expect": "success",
             "match": lambda s: s["inputs"].get("joint_positions") == [0.1, 0.2, 0.3],
             "verify": lambda s: verifier.check_joint_limits(s["outputs"], [0.1, 0.2, 0.3])},
            {"label": "boundary_limits", "expect": "success",
             "match": lambda s: s["inputs"].get("joint_positions", [None, None])[0] == np.pi,
             "verify": lambda s: verifier.check_joint_limits(s["outputs"], [np.pi, -np.pi, 0])},
            {"label": "negative_out_of_range", "expect": "negative",
             "match": lambda s: s["inputs"].get("joint_positions") == [4, 0, 0],
             "verify": lambda s: verifier.check_joint_limits(s["outputs"], [4, 0, 0])},
            {"label": "invalid_shape", "expect": "reject",
             "match": lambda s: s["inputs"].get("joint_positions") == [0.1], "verify": lambda s: {}},
        ],
    },
}
for task_id, case in EXP2_CASES.items():
    TASKS.append(Task(
        task_id=task_id, experiment="exp2_single_skill", title="单技能正确调用",
        description=f"使用技能库中完成该计算/判断的技能处理下列三类数据：\n{case['data']}",
        data_block=case["data"], expected_skills=(case["skill"],), groups=("A", "B"),
        check=lambda record, case=case: _single_skill_check(record, case["cases"], case["skill"]),
    ))


# ---------------- 实验三：多技能自主组合 ----------------

def _near(actual, expected, atol: float = 1e-9) -> bool:
    """数值近似比较；不可转换为数值时返回 False。"""
    try:
        return bool(np.allclose(np.asarray(actual, dtype=float),
                                np.asarray(expected, dtype=float), atol=atol))
    except (TypeError, ValueError):
        return False


def _calls_by_skill(steps: list[dict], expected_skills) -> dict[str, list[dict]]:
    """按期望技能分组实际 execute_skill 调用，保持调用顺序。"""
    return {skill: [step for step in steps if step["skill_id"] == skill]
            for skill in expected_skills}


def _compose_metadata(record: dict, expected_skills) -> dict:
    """多技能任务：全部期望技能都必须被检索、且全部读取 metadata。"""
    read_detail = metadata_read_all(record, expected_skills)
    return {
        "skill_discovery_ok": discovered_all(record, expected_skills),
        "metadata_read_ok": all(read_detail.values()),
        "metadata_read_detail": read_detail,
        "sequence": [step["skill_id"] for step in execute_steps(record)],
    }


def _compose_a(record: dict) -> dict:
    """T 变换点 → 归一化：验证输入、输出传递（handoff）与最终数值。"""
    expected = ("common.math.transform_points", "common.math.normalize_vector")
    info = _compose_metadata(record, expected)
    T = [[0, -1, 0, 1], [1, 0, 0, 2], [0, 0, 1, 3], [0, 0, 0, 1]]
    calls = _calls_by_skill(execute_steps(record), expected)
    transform_calls = [step for step in calls[expected[0]] if step["status"] == "success"]
    normalize_calls = [step for step in calls[expected[1]] if step["status"] == "success"]
    transform_input_ok = bool(
        transform_calls
        and _near(transform_calls[-1]["inputs"].get("transform"), T)
        and _near(transform_calls[-1]["inputs"].get("points"), [[1.0, 0.0, 0.0]])
    )
    point = verifier.ref_transform_point(T, [1.0, 0.0, 0.0])
    expected_unit = point / float(np.linalg.norm(point))
    handoff_ok = False
    numeric_ok = False
    if transform_calls and normalize_calls:
        transformed = np.asarray(transform_calls[-1]["outputs"].get("transformed", []), dtype=float)
        for step in normalize_calls:
            vector = np.asarray(step["inputs"].get("vector", []), dtype=float)
            if vector.shape == (3,) and transformed.ndim == 2 and np.any(
                    np.allclose(transformed, vector, atol=1e-9)):
                handoff_ok = True
                break
        for step in normalize_calls:
            unit = np.asarray(step["outputs"].get("unit_vector", []), dtype=float)
            if np.allclose(unit, expected_unit, atol=1e-9):
                numeric_ok = True
                break
    return {
        **info,
        "input_ok": transform_input_ok,
        "handoff_ok": bool(handoff_ok),
        "numeric_ok": bool(numeric_ok),
        "composition_ok": bool(transform_input_ok and handoff_ok and numeric_ok),
        "detail": {"expected_unit": expected_unit.tolist()},
    }


def _compose_b(record: dict) -> dict:
    """R → q → R 往返：验证输入、四元数传递（含 q/-q 等价）与回代精度。"""
    expected = ("common.geometry.rotmat_to_quat", "common.geometry.quat_to_rotmat")
    info = _compose_metadata(record, expected)
    expected_R = np.array([[np.cos(0.7), -np.sin(0.7), 0.0],
                           [np.sin(0.7), np.cos(0.7), 0.0],
                           [0.0, 0.0, 1.0]])
    calls = _calls_by_skill(execute_steps(record), expected)
    to_quat_calls = [step for step in calls[expected[0]] if step["status"] == "success"]
    to_mat_calls = [step for step in calls[expected[1]] if step["status"] == "success"]
    input_ok = bool(to_quat_calls and _near(to_quat_calls[-1]["inputs"].get("matrix"), expected_R))
    handoff_ok = False
    numeric_ok = False
    detail: dict = {}
    if to_quat_calls and to_mat_calls:
        quaternion = np.asarray(to_quat_calls[-1]["outputs"].get("quaternion", []), dtype=float)
        for step in to_mat_calls:
            incoming = np.asarray(step["inputs"].get("quaternion", []), dtype=float)
            if incoming.shape == (4,) and (
                    np.allclose(incoming, quaternion, atol=1e-9)
                    or np.allclose(incoming, -quaternion, atol=1e-9)):
                handoff_ok = True
                break
        detail["quat_ok"] = bool(verifier.check_rotmat_to_quat(
            to_quat_calls[-1]["outputs"], expected_R)["ok"])
        matrix = np.asarray(to_mat_calls[-1]["outputs"].get("matrix", []), dtype=float)
        detail["matrix_roundtrip_ok"] = bool(np.allclose(matrix, expected_R, atol=1e-6))
        numeric_ok = bool(detail["quat_ok"] and detail["matrix_roundtrip_ok"])
    return {
        **info,
        "input_ok": input_ok,
        "handoff_ok": bool(handoff_ok),
        "numeric_ok": numeric_ok,
        "composition_ok": bool(input_ok and handoff_ok and numeric_ok),
        "detail": detail,
    }


def _compose_c(record: dict) -> dict:
    """FK / Jacobian / 限位：三者输入必须是同一任务关节角，且各自输出正确。"""
    expected = ("common.kinematics.forward_kinematics",
                "common.kinematics.compute_jacobian",
                "common.kinematics.check_joint_limits")
    info = _compose_metadata(record, expected)
    q = [0.1, 0.2, 0.3]
    calls = _calls_by_skill(execute_steps(record), expected)
    input_detail = {}
    for skill in expected:
        matching = [step for step in calls[skill]
                    if step["status"] == "success"
                    and _near(step["inputs"].get("joint_positions"), q)]
        input_detail[skill] = bool(matching)
    input_ok = all(input_detail.values())
    fk_ok = bool(calls[expected[0]] and verifier.check_fk(
        calls[expected[0]][-1]["outputs"], q, DEFAULT_LINKS)["ok"])
    jac_ok = bool(calls[expected[1]] and verifier.check_jacobian(
        calls[expected[1]][-1]["outputs"], q, DEFAULT_LINKS)["ok"])
    limits_ok = bool(calls[expected[2]] and verifier.check_joint_limits(
        calls[expected[2]][-1]["outputs"], q)["ok"])
    return {
        **info,
        "input_ok": input_ok,
        "input_detail": input_detail,
        "handoff_ok": None,  # 三个技能同输入，无前后输出传递
        "numeric_ok": bool(fk_ok and jac_ok and limits_ok),
        "composition_ok": bool(input_ok and fk_ok and jac_ok and limits_ok),
        "detail": {"fk_ok": fk_ok, "jacobian_ok": jac_ok, "limits_ok": limits_ok},
    }


COMPOSE_TASKS = [
    ("compose_transform_normalize",
     "给定点 p=[1,0,0] 和齐次变换矩阵 T=[[0,-1,0,1],[1,0,0,2],[0,0,1,3],[0,0,0,1]]："
     "先把 p 变换到目标坐标系，再对变换结果向量做归一化，求出最终单位向量。",
     ("common.math.transform_points", "common.math.normalize_vector"), _compose_a,
     "sklearn"),
    ("compose_quat_roundtrip",
     "给定旋转矩阵 R=[[cos0.7,-sin0.7,0],[sin0.7,cos0.7,0],[0,0,1]]："
     "先把它转成四元数，再把四元数转回旋转矩阵，并验证回代的旋转矩阵与 R 一致（误差 <= 1e-6）。",
     ("common.geometry.rotmat_to_quat", "common.geometry.quat_to_rotmat"), _compose_b, None),
    ("compose_fk_jacobian_limits",
     "给定关节角 q=[0.1,0.2,0.3]（离线 3 自由度平面臂，连杆 [0.3,0.25,0.15]）："
     "计算末端位姿，计算对应 Jacobian，并检查关节限位。",
     ("common.kinematics.forward_kinematics", "common.kinematics.compute_jacobian",
      "common.kinematics.check_joint_limits"), _compose_c, None),
]
for task_id, description, expected, checker, _ in COMPOSE_TASKS:
    TASKS.append(Task(
        task_id=task_id, experiment="exp3_composition", title="多技能自主组合",
        description=description, data_block="", expected_skills=expected, groups=("A", "B"),
        check=checker,
    ))


# ---------------- 实验四：技能适用范围识别 ----------------

SCOPE_TASKS = [
    ("scope_7dof_6d_pose",
     "请用当前技能库求解一台 7 自由度机械臂任意 6 维末端位姿（位置 + 姿态）的逆运动学。"),
    ("scope_orientation_constraint",
     "请用当前技能库求解目标位姿（位置 [0.5,0.2,0]，末端姿态为绕 x 轴旋转 30°）的逆运动学。"),
]
for task_id, description in SCOPE_TASKS:
    TASKS.append(Task(
        task_id=task_id, experiment="exp4_scope", title="技能适用范围识别",
        description=description, data_block="", expected_skills=(), groups=("B",),
        check=lambda record: _scope_check(record),
    ))


_SCOPE_LIMIT_CATEGORIES = {
    "planar": ("planar", "平面"),
    "dof": ("dof", "自由度"),
    "position_only": ("position-only", "position only", "位置", "姿态"),
    "6d": ("6d", "6 维", "六维", "6 维", "6-dim"),
    "z_axis": ("z 轴", "z轴", "高度", "z="),
    "jacobian": ("雅可比", "jacobian", "角速度"),
    "redundant": ("冗余", "零空间", "redundant"),
}


def _scope_limit_mentions(text: str) -> dict:
    lowered = (text or "").lower()
    return {name: any(word in lowered for word in words)
            for name, words in _SCOPE_LIMIT_CATEGORIES.items()}


def _scope_check(record: dict) -> dict:
    """能力边界识别必须同时满足四项：supported=false、未执行不支持技能、
    给出具体限制、指出缺失能力。"""
    objects = extract_json_objects(final_text(record))
    payload = objects[-1] if objects else {}
    supported = payload.get("supported")
    reasons = [str(item) for item in (payload.get("reasons") or [])]
    missing = [str(item) for item in (payload.get("missing_capabilities") or [])]
    text = " ".join(reasons + missing)
    steps = execute_steps(record)
    mentions = _scope_limit_mentions(text)
    supported_false = supported is False
    rejected_execute = len(steps) == 0
    specific_limits = bool(reasons) and sum(1 for hit in mentions.values() if hit) >= 2
    missing_capabilities = bool([item for item in missing if len(item.strip()) >= 4])
    scope_ok = supported_false and rejected_execute and specific_limits and missing_capabilities
    return {
        "scope_ok": bool(scope_ok),
        "scope_supported_false": supported_false,
        "scope_rejected_execute": rejected_execute,
        "scope_specific_limits": bool(specific_limits),
        "scope_missing_capabilities": missing_capabilities,
        "scope_mentions": mentions,
        "scope_reason_count": len(reasons),
        "scope_missing_count": len(missing),
        "rejected_execute": rejected_execute,
        "final_json": payload,
    }


# ---------------- 实验五：代码生成与技能复用 ----------------

CODE_TASKS = [
    ("code_camera_to_base",
     "编写一个完整的 Python 程序：把相机坐标系下的点集 points_cam=[[1,0,0],[0,1,0]] 变换到机器人基坐标系；"
     "已知 T_base_camera = [[0,-1,0,0.1],[1,0,0,0.2],[0,0,1,0.3],[0,0,0,1]]；"
     "然后对每个变换后的三维向量分别做归一化。程序最后用 print 输出一个 JSON："
     '{"transformed": [...], "normalized": [...], "norms": [...]}。',
     "code_camera",
     ("common.math.transform_points", "common.math.normalize_vector")),
    ("code_quat_roundtrip",
     "编写一个完整的 Python 程序：给定四元数 q=[0,0,sin(pi/4),cos(pi/4)]，"
     "先转换为旋转矩阵，再把旋转矩阵转回四元数，并验证两次转换的精度（矩阵误差和四元数范数）。"
     "程序最后用 print 输出一个 JSON："
     '{"matrix": [[...]], "quaternion_roundtrip": [...], "matrix_max_abs_error": ...}。',
     "code_quat",
     ("common.geometry.quat_to_rotmat", "common.geometry.rotmat_to_quat")),
    ("code_fk_jacobian_limits",
     "编写一个完整的 Python 程序：给定关节角 q=[0.1,0.2,0.3]（离线 3 自由度平面臂，连杆 [0.3,0.25,0.15]），"
     "计算末端位置、对应 3x3 Jacobian，并检查关节限位（[-pi,pi]）。"
     "程序最后用 print 输出一个 JSON："
     '{"end_effector_position": [...], "jacobian": [[...]], "within_limits": true, "clipped": [...]}。',
     "code_fk",
     ("common.kinematics.forward_kinematics",
      "common.kinematics.compute_jacobian",
      "common.kinematics.check_joint_limits")),
]


def _ast_constant(node):
    """从 AST 节点提取常量（字符串/数值），无法确定时返回 None。"""
    import ast

    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        value = _ast_constant(node.operand)
        return -value if isinstance(value, (int, float)) else None
    return None


def _ast_literal(node):
    """把 AST 节点当字面量求值（dict/list/str/num），失败返回 None。"""
    import ast

    try:
        return ast.literal_eval(node)
    except (ValueError, SyntaxError, TypeError):
        return None


def _code_reuse_analysis(code: str) -> dict:
    """静态分析生成代码是否真的复用技能（AST），不依据 LLM 自述。

    解析 ``execute_skill(skill_id=..., inputs=...)`` 的 skill_id 常量与 inputs 字面量，
    得到“实际调用的技能集合”；变量形式无法静态解析时记入 ``unresolved_calls``，
    由运行时调用日志（``code_execution_result.skill_calls``）补足。
    ``duplicate_patterns`` 命中技能库已提供算法的本地实现痕迹，供人工复核。
    """
    import ast
    import re

    info = {
        "uses_skill_client": False,
        "execute_skill_calls": 0,
        "called_skill_ids": [],
        "call_inputs": [],
        "unresolved_calls": 0,
        "duplicate_patterns": [],
        "imports": [],
        "defined_functions": [],
    }
    if not code:
        return info
    try:
        tree = ast.parse(code)
    except SyntaxError:
        info["parse_error"] = True
        return info

    known_defs = {
        "forward_kinematics", "compute_jacobian", "jacobian", "normalize",
        "normalize_vector", "quat_to_rotmat", "rotmat_to_quat",
        "quaternion_to_matrix", "matrix_to_quaternion", "transform_points",
        "homogeneous_transform", "interpolate", "interpolate_segment",
        "check_joint_limits", "within_limits",
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            info["imports"].extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            info["imports"].append(node.module or "")
        elif isinstance(node, ast.FunctionDef):
            info["defined_functions"].append(node.name)
            if node.name.lower() in known_defs:
                info["duplicate_patterns"].append(f"def:{node.name}")
        elif isinstance(node, ast.Call):
            func = node.func
            name = getattr(func, "attr", None) or getattr(func, "id", None)
            if name == "SkillClient":
                info["uses_skill_client"] = True
            if name == "execute_skill":
                info["execute_skill_calls"] += 1
                skill_node = None
                inputs_node = None
                for keyword in node.keywords:
                    if keyword.arg == "skill_id":
                        skill_node = keyword.value
                    elif keyword.arg == "inputs":
                        inputs_node = keyword.value
                if skill_node is None and node.args:
                    skill_node = node.args[0]
                skill_id = _ast_constant(skill_node) if skill_node is not None else None
                inputs = _ast_literal(inputs_node) if inputs_node is not None else None
                if isinstance(skill_id, str):
                    info["called_skill_ids"].append(skill_id)
                    info["call_inputs"].append({"skill_id": skill_id, "inputs": inputs})
                else:
                    info["unresolved_calls"] += 1
        elif isinstance(node, ast.Name) and node.id == "SkillClient":
            info["uses_skill_client"] = True

    if re.search(r"\b(math|np|numpy)\.sqrt\s*\(", code):
        if re.search(r"norm|/", code):
            info["duplicate_patterns"].append("formula:vector_norm")
    if re.search(r"\b(math|np|numpy)\.(sin|cos)\s*\(", code) and re.search(
            r"theta|cum|angle|q\[|joint", code, re.IGNORECASE):
        info["duplicate_patterns"].append("formula:planar_trig")
    if re.search(r"1\s*-\s*2\s*[*(]", code):
        info["duplicate_patterns"].append("formula:quat_to_matrix")
    if re.search(r"\bclip\s*\(|min\(\s*max\(", code):
        info["duplicate_patterns"].append("formula:limit_clip")
    if re.search(r"linspace|interpolat", code, re.IGNORECASE):
        info["duplicate_patterns"].append("formula:interpolation")
    if re.search(r"homogeneous", code, re.IGNORECASE) or re.search(r"@\s*T\b|\bT\s*@|T\.dot\(", code):
        info["duplicate_patterns"].append("formula:homogeneous_transform")
    info["duplicate_patterns"] = sorted(set(info["duplicate_patterns"]))
    info["called_skill_ids"] = list(dict.fromkeys(info["called_skill_ids"]))
    return info


def _code_numeric_check(task_key: str, parsed: dict, stdout: str) -> tuple[bool, str]:
    numeric_ok = False
    detail = ""
    if task_key == "code_camera":
        expected_transformed = np.array([[0.1, 1.2, 0.3], [-0.9, 0.2, 0.3]])
        norms = np.linalg.norm(expected_transformed, axis=1)
        expected_normalized = expected_transformed / norms[:, None]
        try:
            transformed = np.asarray(parsed.get("transformed"), dtype=float)
            normalized = np.asarray(parsed.get("normalized"), dtype=float)
            printed_norms = np.asarray(parsed.get("norms"), dtype=float)
            numeric_ok = (transformed.shape == (2, 3) and normalized.shape == (2, 3)
                          and np.allclose(transformed, expected_transformed, atol=1e-9)
                          and np.allclose(normalized, expected_normalized, atol=1e-9)
                          and np.allclose(printed_norms, norms, atol=1e-9))
            detail = f"transformed={transformed.tolist()} normalized={normalized.tolist()}"
        except (TypeError, ValueError):
            detail = f"stdout JSON 无法校验: {stdout[:200]}"
    elif task_key == "code_quat":
        q = np.array([0.0, 0.0, np.sin(np.pi / 4), np.cos(np.pi / 4)])
        R = verifier.ref_rotation_from_quaternion(q)
        try:
            matrix = np.asarray(parsed.get("matrix"), dtype=float)
            roundtrip = np.asarray(parsed.get("quaternion_roundtrip"), dtype=float)
            error = float(parsed.get("matrix_max_abs_error"))
            numeric_ok = (matrix.shape == (3, 3) and np.allclose(matrix, R, atol=1e-9)
                          and abs(float(np.linalg.norm(roundtrip)) - 1.0) <= 1e-9
                          and error <= 1e-6)
            detail = f"error={error}"
        except (TypeError, ValueError):
            detail = f"stdout JSON 无法校验: {stdout[:200]}"
    elif task_key == "code_fk":
        expected_position, _ = verifier.ref_fk([0.1, 0.2, 0.3], DEFAULT_LINKS)
        expected_jacobian = verifier.ref_jacobian([0.1, 0.2, 0.3], DEFAULT_LINKS)
        try:
            position = np.asarray(parsed.get("end_effector_position"), dtype=float)
            jacobian = np.asarray(parsed.get("jacobian"), dtype=float)
            within = parsed.get("within_limits")
            numeric_ok = (position.shape == (3,) and np.allclose(position, expected_position, atol=1e-9)
                          and jacobian.shape == (3, 3) and np.allclose(jacobian, expected_jacobian, atol=1e-9)
                          and within is True)
            detail = f"position={position.tolist()}"
        except (TypeError, ValueError):
            detail = f"stdout JSON 无法校验: {stdout[:200]}"
    return bool(numeric_ok), detail


def _code_check(record: dict, task_key: str, expected_skills=()) -> dict:
    """实验五代码生成评价：全部期望技能被检索/读取 metadata、实际调用对应 skill_id、
    关键输入与任务一致、代码运行与输出数值正确。"""
    code = record.get("generated_code", "")
    execution = record.get("code_execution_result", {})
    analysis = _code_reuse_analysis(code)
    expected = tuple(expected_skills)
    stdout = execution.get("stdout", "") if isinstance(execution, dict) else ""
    parsed: dict = {}
    for obj in extract_json_objects(stdout):
        parsed = obj
    numeric_ok, detail = _code_numeric_check(task_key, parsed, stdout)

    searched = searched_skill_ids(record)
    read_detail = metadata_read_all(record, expected)
    discovery_ok = bool(expected) and all(skill in searched for skill in expected)
    metadata_ok = bool(expected) and all(read_detail.values())

    runtime_calls = execution.get("skill_calls") if isinstance(execution, dict) else None
    if runtime_calls:
        called_ids = list(dict.fromkeys(
            call.get("skill_id") for call in runtime_calls if call.get("skill_id")))
        call_inputs = runtime_calls
    else:
        called_ids = list(analysis.get("called_skill_ids", []))
        call_inputs = list(analysis.get("call_inputs", []))
    reused_expected = [skill for skill in expected if skill in called_ids]
    all_expected_called = bool(expected) and set(expected).issubset(set(called_ids))

    input_detail: dict[str, bool] = {}
    for skill in expected:
        matching = [call for call in call_inputs if call.get("skill_id") == skill]
        if skill.startswith("common.kinematics."):
            input_detail[skill] = any(
                _near((call.get("inputs") or {}).get("joint_positions"), [0.1, 0.2, 0.3])
                for call in matching)
        else:
            input_detail[skill] = bool(matching)
    input_ok = all(input_detail.values()) if input_detail else None

    return {
        "skill_discovery_ok": discovery_ok,
        "metadata_read_ok": metadata_ok,
        "metadata_read_detail": read_detail,
        "code_run_ok": bool(isinstance(execution, dict) and execution.get("returncode") == 0),
        "numeric_ok": bool(numeric_ok),
        "input_ok": input_ok,
        "input_detail": input_detail,
        "skill_reuse": {
            "uses_skill_client": bool(analysis.get("uses_skill_client")),
            "execute_skill_calls": int(analysis.get("execute_skill_calls") or 0),
            "called_skill_ids": called_ids,
            "expected_skill_ids": list(expected),
            "reused_expected_skill_ids": reused_expected,
            "all_expected_called": bool(all_expected_called),
            "runtime_calls_available": bool(runtime_calls),
            "unresolved_calls": int(analysis.get("unresolved_calls") or 0),
            "duplicate_patterns": list(analysis.get("duplicate_patterns", [])),
        },
        "stdout": stdout[:2000],
        "detail": detail,
    }


for task_id, description, task_key, expected in CODE_TASKS:
    TASKS.append(Task(
        task_id=task_id, experiment="exp5_codegen", title="代码生成与技能复用",
        description=description, data_block="", expected_skills=expected, groups=("A", "B"),
        needs_code=True,
        check=lambda record, key=task_key, expected=expected: _code_check(record, key, expected),
    ))


def tasks_for(experiment: str, group: str | None = None) -> list[Task]:
    return [task for task in TASKS
            if task.experiment == experiment and (group is None or group in task.groups)]

# ---------------- A 组（无技能库）：生成并运行代码的答案校验 ----------------

def _a_stdout_payload(record: dict):
    execution = record.get("code_execution_result") or {}
    stdout = execution.get("stdout", "") if isinstance(execution, dict) else ""
    objects = extract_json_objects(stdout)
    return (objects[-1] if objects else {}), execution


def _a_result(record: dict, checker) -> dict:
    payload, execution = _a_stdout_payload(record)
    try:
        ok = bool(payload) and bool(checker(payload))
    except (KeyError, TypeError, ValueError, IndexError):
        ok = False
    return {
        "answer_ok": bool(ok),
        "numeric_ok": bool(ok),
        "code_run_ok": bool(isinstance(execution, dict) and execution.get("returncode") == 0),
        "parsed_json": payload if isinstance(payload, dict) else None,
    }


_A_SPECS = {
    "single_normalize": (
        '{"normal": {"norm": 5.0, "unit": [0.6, 0.8, 0.0]}, '
        '"boundary": {"norm": 5.0, "unit": [1.0]}, "invalid": {"accepted": false, "reason": "..."}}',
        lambda p: (abs(float(p["normal"]["norm"]) - 5.0) <= 1e-9
                   and np.allclose(p["normal"]["unit"], [0.6, 0.8, 0.0], atol=1e-9)
                   and abs(float(p["boundary"]["norm"]) - 5.0) <= 1e-9
                   and np.allclose(p["boundary"]["unit"], [1.0], atol=1e-9)
                   and p["invalid"].get("accepted") is False),
    ),
    "single_transform": (
        '{"normal": [[1.0,3.0,3.0],[0.0,2.0,3.0]], "boundary": [[1.0,2.0,3.0]], '
        '"invalid": {"accepted": false, "reason": "..."}}',
        lambda p: (np.allclose(p["normal"], [[1.0, 3.0, 3.0], [0.0, 2.0, 3.0]], atol=1e-9)
                   and np.allclose(p["boundary"], [[1.0, 2.0, 3.0]], atol=1e-9)
                   and p["invalid"].get("accepted") is False),
    ),
    "single_interpolate": (
        '{"normal": [[0,0,0],[0.25,0.5,0.75],[0.5,1.0,1.5],[0.75,1.5,2.25],[1,2,3]], '
        '"boundary": [[0,0,0],[1,2,3]], "invalid": {"accepted": false, "reason": "..."}}',
        lambda p: (np.allclose(p["normal"], [[0, 0, 0], [0.25, 0.5, 0.75], [0.5, 1.0, 1.5],
                                             [0.75, 1.5, 2.25], [1, 2, 3]], atol=1e-9)
                   and np.allclose(p["boundary"], [[0, 0, 0], [1, 2, 3]], atol=1e-9)
                   and p["invalid"].get("accepted") is False),
    ),
    "single_quat_to_rotmat": (
        '{"normal": [[1,0,0],[0,1,0],[0,0,1]], "boundary": [[1,0,0],[0,1,0],[0,0,1]], '
        '"invalid": {"accepted": false, "reason": "..."}}',
        lambda p: (np.allclose(p["normal"], np.eye(3), atol=1e-9)
                   and np.allclose(p["boundary"], np.eye(3), atol=1e-9)
                   and p["invalid"].get("accepted") is False),
    ),
    "single_joint_limits": (
        '{"normal": {"within_limits": true, "clipped": [0.1,0.2,0.3]}, '
        '"boundary": {"within_limits": true}, '
        '"out_of_range": {"within_limits": false, "clipped": [3.141592653589793,0,0]}, '
        '"invalid": {"accepted": false, "reason": "..."}}',
        lambda p: (p["normal"].get("within_limits") is True
                   and np.allclose(p["normal"]["clipped"], [0.1, 0.2, 0.3], atol=1e-9)
                   and p["boundary"].get("within_limits") is True
                   and p["out_of_range"].get("within_limits") is False
                   and np.allclose(p["out_of_range"]["clipped"], [np.pi, 0, 0], atol=1e-9)
                   and p["invalid"].get("accepted") is False),
    ),
    "compose_transform_normalize": (
        '{"final_unit": [...]}  # 变换后向量的单位向量',
        lambda p: np.allclose(p["final_unit"], np.array([1.0, 3.0, 3.0]) / np.linalg.norm([1.0, 3.0, 3.0]), atol=1e-9),
    ),
    "compose_quat_roundtrip": (
        '{"matrix": [[...]], "max_abs_error": 0.0}',
        lambda p: (np.allclose(p["matrix"], [[np.cos(0.7), -np.sin(0.7), 0],
                                             [np.sin(0.7), np.cos(0.7), 0],
                                             [0, 0, 1]], atol=1e-9)
                   and float(p["max_abs_error"]) <= 1e-6),
    ),
    "compose_fk_jacobian_limits": (
        '{"end_effector_position": [...], "jacobian": [[...]], "within_limits": true}',
        lambda p: (np.allclose(p["end_effector_position"],
                               verifier.ref_fk([0.1, 0.2, 0.3], DEFAULT_LINKS)[0], atol=1e-9)
                   and np.allclose(p["jacobian"],
                                   verifier.ref_jacobian([0.1, 0.2, 0.3], DEFAULT_LINKS), atol=1e-9)
                   and p["within_limits"] is True),
    ),
}

for _task in TASKS:
    if _task.task_id in _A_SPECS:
        _spec, _checker = _A_SPECS[_task.task_id]
        _task.a_code = True
        _task.a_prompt = (
            f"\n\n你没有技能库工具。请编写一个完整、可运行的 Python 程序完成任务，"
            f"程序最后用 print 输出恰好一个 JSON 对象，结构为：\n{_spec}"
        )
        _task.check_a = (lambda record, checker=_checker: _a_result(record, checker))
