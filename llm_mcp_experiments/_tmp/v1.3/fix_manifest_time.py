"""一次性脚本：修正 manifest v1.3 时间范围为 started..finished，并用新 schema 校验。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
MANIFEST = ROOT / "examples" / "experiments" / "manifest.json"
SCHEMA = ROOT / "examples" / "experiments" / "manifest.schema.json"

import jsonschema  # noqa: E402

manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
v13 = next(item for item in manifest["versions"] if item["version"] == "v1.3")
started = []
finished = []
for run in v13["runs"]:
    payload = json.loads((ROOT / run["json"]).read_text(encoding="utf-8"))
    started.append(payload["started_at"])
    finished.append(payload["finished_at"])
v13["time_range_utc"] = (f"{min(started).replace('+00:00', 'Z')} .. "
                         f"{max(finished).replace('+00:00', 'Z')}")
MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8")
schema = json.loads(SCHEMA.read_text(encoding="utf-8"))
jsonschema.validate(manifest, schema)
print("time_range_utc =", v13["time_range_utc"])
print("manifest schema OK")
sys.exit(0)
