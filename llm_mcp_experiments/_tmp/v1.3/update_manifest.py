"""一次性整改脚本：把 17 次真实运行登记进 manifest.json（v1.3 runs）。

只读 `_runs/v1.3`，不修改任何原始记录；执行后删除。
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
MANIFEST = ROOT / "examples" / "experiments" / "manifest.json"
RUNS_ROOT = ROOT / "llm_mcp_experiments" / "_runs" / "v1.3"

CONCLUSIONS = {
    "E01": "已执行 3 次；Oracle 均 inconclusive（D-01 证据传递缺陷）。修复后离线复算应为 passed，待重跑复核。",
    "E02": "已执行 3 次；Oracle 均 inconclusive（D-01）。修复（含单点输入兼容）后离线复算应为 passed，待重跑复核。",
    "E03": "已执行 2 次，均 passed；无工具调用/无 run_id/无技能执行，对照条件成立。",
    "E04": "已执行 1 次，passed；6 类策略违规全部结构化拒绝。",
    "E05": "已执行 1 次，passed；两 Context 隔离、关闭互不干扰、并发无污染。",
    "E06": "已执行 3 次，均 failed（D-01 数值证据误判；run3 另 token 140286>60000）。修复与预算调整后离线复算应为 passed，待重跑复核。",
    "E07": "已执行 1 次，failed（token 169708>80000，D-02）；语义检查全部通过，预算调整后待重跑。",
    "E08": "已执行 1 次，passed；恢复计数/预算拒绝/恢复后独立验证均正确。",
    "E09": "已执行 2 次：run1 failed（token 41259>40000，D-02）、run2 passed；预算调整后待重跑。",
}
STATUS = {
    "E01": "inconclusive", "E02": "inconclusive", "E03": "passed", "E04": "passed",
    "E05": "passed", "E06": "failed", "E07": "failed", "E08": "passed", "E09": "failed",
}


def rel(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def build_runs() -> list[dict]:
    runs = []
    for path in sorted(RUNS_ROOT.glob("*/*.json")):
        if ".env." in path.name:
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        stem = path.name[:-len(".json")]
        directory = path.parent
        entry = {
            "experiment_id": payload["experiment_id"],
            "experiment_name": payload["experiment_name"],
            "run_number": payload["run_number"],
            "date": payload["date"],
            "oracle_status": payload["oracle_status"],
            "final_status": payload["final_status"],
            "json": rel(path),
            "jsonl": rel(directory / f"{stem}.jsonl"),
            "log": rel(directory / f"{stem}.log"),
            "environment": rel(directory / f"{stem}.env.json"),
        }
        if payload.get("stop_reason"):
            entry["stop_reason"] = payload["stop_reason"]
        runs.append(entry)
    return runs


def main() -> int:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    versions = {item["version"]: item for item in manifest["versions"]}
    v13 = versions["v1.3"]
    runs = build_runs()
    if len(runs) != 17:
        raise SystemExit(f"expected 17 runs, found {len(runs)}")
    starts = sorted(run["date"] for run in runs)
    started = sorted(json.loads((ROOT / run["json"]).read_text(encoding="utf-8"))["started_at"]
                     for run in runs)
    v13["experiment_date"] = "2026-12-10"
    v13["time_range_utc"] = f"{started[0].replace('+00:00', 'Z')} .. {started[-1].replace('+00:00', 'Z')}"
    v13["independent_report"] = "docs/LLM_MCP_v1.3独立实验报告.md"
    v13["remediation_report"] = "docs/LLM_MCP_v1.3整改实施记录.md"
    v13["remediation"] = [
        "D-01: Oracle 优先返回顶层 executions，未合并 record.step_results.outputs，导致 E01/E02/E06 误判（已修复，待重跑复核）。",
        "D-02: E06/E07/E09 token 预算偏紧（已调整，待重跑复核）。",
        "D-03: 多轮工具调用 token 成本高（已增加预算提前终止与预算/用量记录）。",
    ]
    by_experiment: dict[str, list[str]] = {}
    for run in runs:
        by_experiment.setdefault(run["experiment_id"], []).append(run["json"])
    for entry in v13["experiments"]:
        experiment_id = entry["experiment_id"]
        entry["conclusion"] = CONCLUSIONS[experiment_id]
        entry["status"] = STATUS[experiment_id]
        entry["raw_records"] = by_experiment.get(experiment_id, [])
        entry["executed_date"] = "2026-12-10"
    v13["runs"] = runs
    manifest["generated_at"] = "2026-12-10"
    manifest["note"] = ("原始记录未移动；raw_records 均为相对项目根目录的现有路径。"
                        "v1.3 已执行 17 次真实运行（2026-12-10），独立报告判定有条件通过；"
                        "D-01/D-02 整改中，重跑前不认定全量通过。")
    MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8")
    print(f"registered {len(runs)} runs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
