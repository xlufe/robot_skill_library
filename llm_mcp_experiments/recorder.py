"""实验记录器：保存每次运行的完整原始记录（不只汇总）。"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import REPORT_ROOT, redact


def _sanitize(value: Any) -> Any:
    """递归脱敏并保证 JSON 可序列化。"""
    if isinstance(value, str):
        return redact(value)
    if isinstance(value, dict):
        return {str(k): _sanitize(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize(item) for item in value]
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    return redact(str(value))


class ExperimentRecorder:
    def __init__(self, experiment: str, record_root: Path | None = None) -> None:
        self.experiment = experiment
        self.record_root = Path(record_root) if record_root else REPORT_ROOT / "experiments"
        self.directory = self.record_root / experiment
        self.directory.mkdir(parents=True, exist_ok=True)
        self.started_at = datetime.now(timezone.utc).isoformat()

    def save(self, record: dict) -> Path:
        payload = _sanitize({
            "experiment": self.experiment,
            "record_root": self.record_root.name,
            "recorded_at": datetime.now(timezone.utc).isoformat(),
            **record,
        })
        task_id = payload.get("task_id", "unknown")
        group = payload.get("group", "B")
        run = payload.get("run", 0)
        name = f"{task_id}__group{group}__run{run}.json".replace("/", "_")
        path = self.directory / name
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return path

    def append_index(self, record: dict) -> None:
        """JSONL 索引，便于快速汇总。"""
        index_path = self.directory / "index.jsonl"
        row = {
            "task_id": record.get("task_id"),
            "group": record.get("group"),
            "run": record.get("run"),
            "status": record.get("run_status"),
            "selected_skills": record.get("selected_skills", []),
            "token_usage": record.get("token_usage", {}),
            "execution_time_s": record.get("execution_time_s", 0),
            "correctness": record.get("correctness", {}),
        }
        with index_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(_sanitize(row), ensure_ascii=False) + "\n")

    @staticmethod
    def now() -> float:
        return time.perf_counter()
