"""v1.3 实验命名与结果路径规范。

统一命名：

    v1.3_YYYYMMDD_E##_experiment_name_run##.json
    v1.3_YYYYMMDD_E##_experiment_name_run##.jsonl
    v1.3_YYYYMMDD_E##_experiment_name_run##.log
    v1.3_YYYYMMDD_E##_experiment_name_run##.env.json

规则：日期取真实运行日期（不允许 mtime/伪造）；同一实验重复运行只递增 run；
run 编号由已存在文件扫描得出，不覆盖失败记录；未执行不创建文件。
"""
from __future__ import annotations

import re
from datetime import date as date_cls
from pathlib import Path
from typing import Any

VERSION = "v1.3"
VERSION_TAG = "v1.3"
_FILENAME_RE = re.compile(
    r"^(?P<version>v1\.3)_(?P<date>\d{8})_E(?P<eid>\d{2})_"
    r"(?P<name>[a-z0-9_]+)_run(?P<run>\d{2})\.(?P<ext>json|jsonl|log|env\.json|oracle\.json)$"
)
_EXPERIMENT_NAME_RE = re.compile(r"^[a-z][a-z0-9_]*$")
ARTIFACT_EXTS = ("json", "jsonl", "log", "env.json")


def validate_date(value: str) -> str:
    """校验 YYYYMMDD 是真实存在的日期（不校验是否为今天）。"""
    if not isinstance(value, str) or not re.fullmatch(r"\d{8}", value):
        raise ValueError("date must be YYYYMMDD")
    try:
        date_cls(int(value[:4]), int(value[4:6]), int(value[6:8]))
    except ValueError as exc:
        raise ValueError(f"invalid calendar date: {value}") from exc
    return value


def today_tag() -> str:
    """真实运行日期（本地时区，Asia/Shanghai 由执行环境决定）。"""
    return date_cls.today().strftime("%Y%m%d")


def validate_experiment_name(name: str) -> str:
    if not _EXPERIMENT_NAME_RE.fullmatch(name or ""):
        raise ValueError(f"invalid experiment name: {name!r} (lowercase/underscore required)")
    return name


def canonical_stem(*, version: str = VERSION, date: str, experiment_id: str,
                   experiment_name: str, run_number: int) -> str:
    validate_date(date)
    validate_experiment_name(experiment_name)
    if not re.fullmatch(r"E\d{2}", experiment_id or ""):
        raise ValueError(f"invalid experiment_id: {experiment_id!r}")
    if run_number < 1:
        raise ValueError("run_number must be >= 1")
    return f"{version}_{date}_{experiment_id}_{experiment_name}_run{run_number:02d}"


def filename(*, date: str, experiment_id: str, experiment_name: str,
             run_number: int, ext: str, version: str = VERSION) -> str:
    if ext not in ARTIFACT_EXTS:
        raise ValueError(f"unsupported artifact extension: {ext!r}")
    return canonical_stem(
        version=version, date=date, experiment_id=experiment_id,
        experiment_name=experiment_name, run_number=run_number) + f".{ext}"


def parse_filename(name: str) -> dict[str, Any]:
    normalized = Path(name).name.replace("_env.json", ".env.json").replace(
        "_oracle.json", ".oracle.json")
    match = _FILENAME_RE.match(normalized)
    if not match:
        raise ValueError(f"not a v1.3 experiment artifact name: {name!r}")
    payload = match.groupdict()
    validate_date(payload["date"])
    validate_experiment_name(payload["name"])
    return {
        "version": payload["version"],
        "date": payload["date"],
        "experiment_id": f"E{payload['eid']}",
        "experiment_name": payload["name"],
        "run_number": int(payload["run"]),
        "ext": payload["ext"],
    }


def experiment_dir(root: Path, *, experiment_id: str, experiment_name: str) -> Path:
    return Path(root) / f"{experiment_id}_{experiment_name}"


def artifact_paths(root: Path, *, date: str, experiment_id: str,
                   experiment_name: str, run_number: int) -> dict[str, Path]:
    directory = experiment_dir(root, experiment_id=experiment_id,
                               experiment_name=experiment_name)
    paths = {
        ext: directory / filename(
            date=date, experiment_id=experiment_id, experiment_name=experiment_name,
            run_number=run_number, ext=ext)
        for ext in ARTIFACT_EXTS
    }
    paths["directory"] = directory
    paths["manifest"] = directory / "manifest.jsonl"
    return paths


def existing_run_numbers(root: Path, *, experiment_id: str,
                         experiment_name: str) -> list[int]:
    directory = experiment_dir(root, experiment_id=experiment_id,
                               experiment_name=experiment_name)
    if not directory.is_dir():
        return []
    numbers: set[int] = set()
    for path in directory.iterdir():
        if not path.is_file():
            continue
        try:
            parsed = parse_filename(path.name)
        except ValueError:
            continue
        if (parsed["experiment_id"] == experiment_id
                and parsed["experiment_name"] == experiment_name):
            numbers.add(parsed["run_number"])
    return sorted(numbers)


def next_run_number(root: Path, *, experiment_id: str, experiment_name: str) -> int:
    numbers = existing_run_numbers(root, experiment_id=experiment_id,
                                   experiment_name=experiment_name)
    return (max(numbers) + 1) if numbers else 1


def ensure_new_artifacts(paths: dict[str, Path]) -> None:
    for key, path in paths.items():
        if key in ("directory", "manifest"):
            continue
        if path.exists():
            raise FileExistsError(f"refusing to overwrite existing run artifact: {path}")
    directory = paths.get("directory")
    if directory is not None and directory.exists():
        # 目录可以已存在，但同 run 的文件不得存在（上面已检查）。
        return


def validate_run_paths(paths: dict[str, Path], *, experiment_id: str,
                       experiment_name: str, date: str, run_number: int) -> list[str]:
    problems: list[str] = []
    for ext in ARTIFACT_EXTS:
        path = paths.get(ext)
        if path is None:
            problems.append(f"missing artifact path: {ext}")
            continue
        try:
            parsed = parse_filename(path.name)
        except ValueError as exc:
            problems.append(str(exc))
            continue
        if parsed["experiment_id"] != experiment_id:
            problems.append(f"{ext}: experiment_id mismatch")
        if parsed["experiment_name"] != experiment_name:
            problems.append(f"{ext}: experiment_name mismatch")
        if parsed["date"] != date:
            problems.append(f"{ext}: date mismatch")
        if parsed["run_number"] != run_number:
            problems.append(f"{ext}: run_number mismatch")
    return problems


__all__ = [
    "VERSION", "ARTIFACT_EXTS", "validate_date", "today_tag",
    "validate_experiment_name", "canonical_stem", "filename", "parse_filename",
    "experiment_dir", "artifact_paths", "existing_run_numbers", "next_run_number",
    "ensure_new_artifacts", "validate_run_paths",
]
