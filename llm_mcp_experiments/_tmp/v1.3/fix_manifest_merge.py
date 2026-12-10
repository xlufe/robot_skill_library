"""一次性整改脚本：以独立执行者版本为基线，为 manifest v1.3 追加 runs 索引。

不覆盖执行者写入的 conclusion/status/raw_records；只新增整改字段与真实 runs 清单。
执行后删除。
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BACKUP = ROOT / "llm_mcp_experiments" / "_tmp" / "v1.3" / "manifest.json.bak"
MANIFEST = ROOT / "examples" / "experiments" / "manifest.json"
RUNS_ROOT = ROOT / "llm_mcp_experiments" / "_runs" / "v1.3"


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
    manifest = json.loads(BACKUP.read_text(encoding="utf-8"))
    versions = {item["version"]: item for item in manifest["versions"]}
    v13 = versions["v1.3"]
    runs = build_runs()
    if len(runs) != 17:
        raise SystemExit(f"expected 17 runs, found {len(runs)}")
    started = sorted(json.loads((ROOT / run["json"]).read_text(encoding="utf-8"))["started_at"]
                     for run in runs)
    v13["time_range_utc"] = (
        f"{started[0].replace('+00:00', 'Z')} .. {started[-1].replace('+00:00', 'Z')}")
    v13["independent_report"] = "docs/LLM_MCP_v1.3独立实验报告.md"
    v13["remediation_report"] = "docs/LLM_MCP_v1.3整改实施记录.md"
    v13["remediation"] = [
        "D-01: Oracle 优先返回顶层 executions，未合并 record.step_results.outputs，"
        "导致 E01/E02/E06 误判；已修复并离线复算，待重跑复核。",
        "D-02: E06/E07/E09 token 预算偏紧；已上调并增加预算/用量记录，待重跑复核。",
        "D-03: 多轮工具调用 token 成本高；LlmAgent 已支持超预算提前终止与 stop_reason 记录。",
    ]
    v13["runs"] = runs
    manifest["generated_at"] = "2026-12-10"
    manifest["note"] = (
        "原始记录未移动；raw_records/runs 均为相对项目根目录的现有路径。"
        "v1.3 已执行 17 次真实运行（2026-12-10），独立报告判定有条件通过；"
        "D-01/D-02 整改实施中，重跑前不认定全量通过。")
    MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8")
    print(f"merged manifest: {len(runs)} runs, status={v13['version_status']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
