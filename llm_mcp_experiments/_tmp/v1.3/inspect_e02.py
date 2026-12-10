"""检查 E02 历史记录的合并后执行证据（临时脚本，执行后删除）。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from llm_mcp_experiments.verifier import merge_executions  # noqa: E402

PATH = (ROOT / "llm_mcp_experiments" / "_runs" / "v1.3" / "E02_multi_skill_composition" /
        "v1.3_20261210_E02_multi_skill_composition_run01.json")
payload = json.loads(PATH.read_text(encoding="utf-8"))
record = payload["agent"]
evidence = {"record": record, "executions": payload["executions"]}
merged = merge_executions(evidence)
for item in merged:
    print("skill:", item.get("skill_id"))
    print("  inputs:", json.dumps(item.get("inputs"), ensure_ascii=False)[:400])
    print("  outputs:", json.dumps(item.get("outputs"), ensure_ascii=False)[:400])
print("--- step_results ---")
for item in record.get("step_results") or []:
    print(json.dumps(item, ensure_ascii=False)[:500])
print("--- tool_calls execute_skill ---")
for call in payload.get("tool_calls") or []:
    if call.get("tool_name") != "execute_skill":
        continue
    result = call.get("tool_result") or {}
    print("args:", json.dumps(call.get("arguments"), ensure_ascii=False)[:400])
    print("result:", json.dumps(result.get("result"), ensure_ascii=False)[:500])
