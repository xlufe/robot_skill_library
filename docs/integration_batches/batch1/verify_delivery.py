"""Read-only SHA-256 and runtime contract check. Run with -B from the delivered copy."""
from pathlib import Path
import argparse
import asyncio
import hashlib
import inspect
import json
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def read(name):
    return json.loads((HERE / name).read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--old-root", type=Path)
    args = parser.parse_args()
    before = read("before.json")
    delivery = read("delivery.json")
    changed = [k for k in before if k not in delivery and digest(ROOT / k) != before[k]]
    wrong = [k for k, v in delivery.items() if digest(ROOT / k) != v]
    history = {k for k in before if "/_runs/" in k or k.startswith("test_reports_phase2/")}
    actual = {p.relative_to(ROOT).as_posix() for d in (
        ROOT / "llm_mcp_experiments/_runs", ROOT / "test_reports_phase2")
        for p in d.rglob("*") if p.is_file() and p.suffix != ".pyc" and "__pycache__" not in p.parts}
    if history & delivery.keys() or changed or wrong or actual != history:
        raise SystemExit(f"unexpected files: {changed}, delivery mismatches: {wrong}, history: {actual ^ history}")
    print(f"Unchanged baseline files {len(set(before)-delivery.keys())}, "
          f"history {len(history)}, verified delivery files {len(delivery)}")
    if args.old_root:
        old = read("old.json")
        mismatch = [k for k, v in old.items() if digest(args.old_root / "roboskills" / k) != v]
        if mismatch:
            raise SystemExit(f"Old source mismatch: {mismatch}")
        print(f"Old source hashes verified: {len(old)}")

    sys.path.insert(0, str(ROOT))
    from examples._setup import ALL_CLASSES
    from runtime.interfaces.robot_adapter import RobotAdapter
    from core import RobotModel, JointModel, Pose
    from robot_skill_mcp.__main__ import build_server
    from robot_skill_mcp.service import SkillService
    tools = asyncio.run(build_server(SkillService()).list_tools())
    meta = {c.build_metadata().skill_id: c.build_metadata() for c in ALL_CLASSES}
    current = {
        "tools": {t.name: t.inputSchema for t in tools},
        "levels": {k: x.level.value for k, x in meta.items()},
        "contracts": {k: hashlib.sha256(json.dumps(x.to_dict(), ensure_ascii=False,
                                                   sort_keys=True, default=str).encode()).hexdigest()
                      for k, x in meta.items()},
        "signatures": {cls.__name__: {n: str(inspect.signature(v))
                                      for n, v in inspect.getmembers(cls, inspect.isroutine)
                                      if not n.startswith("_") or n == "__init__"}
                       for cls in (RobotAdapter, RobotModel, JointModel, Pose)},
    }
    base, expected = read("contract-before.json"), read("contract-after.json")
    if len(meta) != len(ALL_CLASSES) or current != expected:
        raise SystemExit("Runtime metadata or model/tool contracts differ from the reviewed copy")
    for section in ("tools", "signatures"):
        if base[section] != current[section]:
            raise SystemExit("Changed public contract: " + section)
    for section in ("levels", "contracts"):
        if any(current[section].get(k) != v for k, v in base[section].items()):
            raise SystemExit("Changed legacy contract: " + section)
    print(f"Original contracts {len(base['levels'])}, current {len(meta)}, MCP tools {len(tools)}")


if __name__ == "__main__":
    main()
