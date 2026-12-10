"""v1.3 已知技能缺陷登记与独立复现。

缺陷：``perception.estimate_object_dimensions`` 在通过 MCP 传入 plain dict 物体
（JSON 反序列化后的形态）时抛出 ``'dict' object has no attribute 'dimensions'``。

约束（任务书第 5 节）：
- 本轮**不修改感知技能算法**；
- 不允许静默绕过；实验/回归必须把该缺陷作为已知问题记录，若观察到就把
  ``known_defect_observed`` 写入证据，而不是假装成功；
- 若缺陷已被修复，复现函数返回 ``reproduced=False``，测试会提示更新本登记。
"""
from __future__ import annotations

from typing import Any

KNOWN_DEFECTS: dict[str, dict[str, Any]] = {
    "PERCEPTION_DIMENSIONS_DICT_ATTRIBUTE": {
        "defect_id": "PERCEPTION_DIMENSIONS_DICT_ATTRIBUTE",
        "skill_id": "perception.estimate_object_dimensions",
        "first_seen": "v1.2 任务级实验（历史记录保留）",
        "symptom": "'dict' object has no attribute 'dimensions'",
        "error_type": "AttributeError -> INTERNAL_ERROR",
        "reproduction": (
            "通过 MCP execute_skill 调用 perception.estimate_object_dimensions，"
            "inputs.object_id='red_cube'，inputs.objects 传入 JSON 形态的 plain dict："
            "{'red_cube': {'dimensions': [0.04,0.04,0.04], 'semantic_label': 'red_cube'}}"
        ),
        "root_cause_hypothesis": (
            "感知技能假设 objects[oid] 具有 .dimensions 属性；MCP 参数反序列化后是 dict，"
            "缺少属性访问兼容。"
        ),
        "impact": "该技能在任务级 MCP 编排中不可用；不得据此推断真实视觉测量能力。",
        "status": "fixed",
        "fixed_in": "phase1 remediation: ObjectState/dict compatible dimensions reader",
        "mitigation": (
            "不修改感知算法、不静默捕获；实验中若调用该技能，必须记录 error_code 与 "
            "known_defect_observed=True，并由 Oracle 判为失败/不相关，不得当作成功。"
        ),
        "owner_domain": "perception",
        "regression_resolution": (
            "ObjectState and plain dict inputs are normalized through one dimensions reader; "
            "three-value finite positive validation and m/m^3 outputs are preserved."
        ),
    },
}


def get_defect(defect_id: str) -> dict[str, Any]:
    try:
        return dict(KNOWN_DEFECTS[defect_id])
    except KeyError as exc:
        raise KeyError(f"unknown known-defect id: {defect_id}") from exc


def known_defect_ids() -> list[str]:
    return sorted(KNOWN_DEFECTS)


def defect_for_skill(skill_id: str) -> dict[str, Any] | None:
    for item in KNOWN_DEFECTS.values():
        if item["skill_id"] == skill_id:
            return dict(item)
    return None


async def reproduce_perception_dimensions_defect(bridge: Any, *, context_id: str | None = None) -> dict[str, Any]:
    """用真实 MCP 调用复现该缺陷；不修改技能实现，也不吞掉错误。

    返回结构化证据：reproduced / status / error_code / error_message / context_id。
    """
    created = context_id is None
    if context_id is None:
        context = await bridge.create_context()
        context_id = context["context_id"]
    payload = {
        "object_id": "red_cube",
        "objects": {
            "red_cube": {
                "dimensions": [0.04, 0.04, 0.04],
                "semantic_label": "red_cube",
                "source": "mock",
            }
        },
    }
    result = await bridge.execute_skill(
        "perception.estimate_object_dimensions", payload, context_id)
    try:
        if created:
            await bridge.close_context(context_id)
    except Exception:  # noqa: BLE001 - 清理失败不应掩盖缺陷证据
        pass
    error = (result or {}).get("error") or {}
    message = str(error.get("message") or "")
    status = ((result or {}).get("result") or {}).get("status") or (
        "error" if error else "unknown")
    reproduced = bool(
        status == "failed"
        and ("'dict' object has no attribute 'dimensions'" in message
             or "has no attribute 'dimensions'" in message)
    )
    return {
        "defect_id": "PERCEPTION_DIMENSIONS_DICT_ATTRIBUTE",
        "skill_id": "perception.estimate_object_dimensions",
        "reproduced": reproduced,
        "status": status,
        "error_code": error.get("error_code"),
        "error_message": message,
        "context_id": context_id,
        "raw_result": result,
    }


__all__ = [
    "KNOWN_DEFECTS", "get_defect", "known_defect_ids", "defect_for_skill",
    "reproduce_perception_dimensions_defect",
]
