"""Common/MCP 接口优化性能对比基准（真实 MCP stdio 往返）。

对比三类优化前后（或对照路径）的：
- MCP 工具调用次数；
- 请求参数 + 响应载荷字符数（换算 Token 估算，3.5 字符/Token）；
- 端到端耗时（同一进程内顺序调用，3 次重复取中位数）。

场景：
1. normalize_vector：批量前 32 次单条调用 vs 优化后 1 次 (32,3) 批量调用；
2. transform_points：旧单点路径 32 次 coordinate_transform 调用 vs 优化后
   1 次 (32,3) 批量调用（同时记录旧批量路径作为对照）；
3. metadata：full vs compact 的模式载荷大小（24 个 Common 技能合计）；
4. search_skills：top_k=5 检索结果 vs list_skills 全量列表的载荷大小。

运行：
    python -m llm_mcp_experiments.benchmark_common_skills
"""
from __future__ import annotations

import asyncio
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from .config import PROJECT_ROOT, PYTHON_EXE, mcp_server_environment

CHARS_PER_TOKEN = 3.5
REPEATS = 3
BATCH_SIZE = 32
NORMALIZE = "common.math.normalize_vector"
TRANSFORM = "common.math.transform_points"
COORDINATE = "common.geometry.coordinate_transform"
DATA_DIR = PROJECT_ROOT / "docs"


def _payload(result) -> dict:
    structured = getattr(result, "structuredContent", None)
    if structured:
        return structured
    for block in result.content:
        text = getattr(block, "text", None)
        if text:
            try:
                return json.loads(text)
            except json.JSONDecodeError:
                return {"text": text}
    raise RuntimeError("tool result has no structured content")


async def _measure(session: ClientSession, calls: list[tuple[str, dict]]) -> dict:
    """执行一组工具调用，记录次数、载荷字符数与耗时。"""
    started = time.perf_counter()
    request_chars = 0
    response_chars = 0
    errors = 0
    for name, arguments in calls:
        request_chars += len(json.dumps(arguments, ensure_ascii=False))
        result = await session.call_tool(name, arguments)
        payload = _payload(result)
        response_chars += len(json.dumps(payload, ensure_ascii=False))
        if payload.get("error"):
            errors += 1
    elapsed = time.perf_counter() - started
    chars = request_chars + response_chars
    return {
        "calls": len(calls),
        "request_chars": request_chars,
        "response_chars": response_chars,
        "payload_chars": chars,
        "tokens_est": round(chars / CHARS_PER_TOKEN, 1),
        "elapsed_s": round(elapsed, 4),
        "errors": errors,
    }


async def _repeat(session: ClientSession, calls: list[tuple[str, dict]]) -> dict:
    runs = [await _measure(session, calls) for _ in range(REPEATS)]
    merged = dict(runs[0])
    merged["elapsed_s"] = round(statistics.median(run["elapsed_s"] for run in runs), 4)
    merged["elapsed_runs_s"] = [run["elapsed_s"] for run in runs]
    merged["repeats"] = REPEATS
    return merged


def _batch_vectors(count: int, dim: int = 3) -> np.ndarray:
    rng = np.random.default_rng(20261205)
    return rng.normal(size=(count, dim))


def _batch_points(count: int) -> np.ndarray:
    rng = np.random.default_rng(20261206)
    return rng.normal(size=(count, 3))


def _transform_matrix() -> list[list[float]]:
    angle = 0.4
    c, s = np.cos(angle), np.sin(angle)
    return [[c, -s, 0.0, 0.1], [s, c, 0.0, -0.2], [0.0, 0.0, 1.0, 0.3],
            [0.0, 0.0, 0.0, 1.0]]


async def run_benchmark() -> dict:
    parameters = StdioServerParameters(
        command=PYTHON_EXE, args=["-m", "robot_skill_mcp"],
        cwd=str(PROJECT_ROOT), env=mcp_server_environment())
    async with stdio_client(parameters, errlog=sys.stderr) as streams:
        async with ClientSession(*streams) as session:
            init = await session.initialize()
            tools = await session.list_tools()
            context = _payload(await session.call_tool("create_context", {}))
            context_id = context["context_id"]
            scenarios: dict[str, dict] = {}

            def execute(skill_id: str, inputs: dict) -> tuple[str, dict]:
                return "execute_skill", {"skill_id": skill_id,
                                         "inputs": inputs, "context_id": context_id}

            vectors = _batch_vectors(BATCH_SIZE)
            transform = _transform_matrix()
            points = _batch_points(BATCH_SIZE)
            pose = {"$type": "Pose", "position": [0.1, -0.2, 0.3],
                    "orientation": [0.0, 0.0, 0.19509032201612825, 0.9807852804032304],
                    "frame_id": "base"}

            # 1) normalize_vector：单条 32 次 vs 批量 1 次
            scenarios["normalize_vector"] = {
                "before_single_calls": await _repeat(session, [
                    execute(NORMALIZE, {"vector": row.tolist()}) for row in vectors]),
                "after_batch_call": await _repeat(session, [
                    execute(NORMALIZE, {"vector": vectors.tolist()})]),
            }

            # 2) transform_points：旧单点路径 32 次 vs 新批量 1 次；另记旧批量 1 次对照
            scenarios["transform_points"] = {
                "before_single_point_calls": await _repeat(session, [
                    execute(COORDINATE, {"point": point.tolist(), "pose": pose})
                    for point in points]),
                "old_batch_path": await _repeat(session, [
                    execute(TRANSFORM, {"transform": transform, "points": points.tolist()})]),
                "after_batch_call": await _repeat(session, [
                    execute(TRANSFORM, {"transform": transform, "points": points.tolist()})]),
            }

            # 3) metadata full vs compact（24 个 Common 技能合计）
            list_payload = _payload(await session.call_tool("list_skills", {}))
            common_ids = sorted(item["skill_id"] for item in list_payload["skills"]
                                if item["skill_id"].startswith("common."))
            metadata = {"skills": len(common_ids)}
            for mode in ("full", "compact"):
                started = time.perf_counter()
                total_chars = 0
                for skill_id in common_ids:
                    payload = _payload(await session.call_tool(
                        "get_skill_metadata", {"skill_id": skill_id, "mode": mode}))
                    total_chars += len(json.dumps(payload, ensure_ascii=False))
                metadata[mode] = {
                    "calls": len(common_ids),
                    "payload_chars": total_chars,
                    "tokens_est": round(total_chars / CHARS_PER_TOKEN, 1),
                    "mean_tokens_per_skill": round(
                        total_chars / CHARS_PER_TOKEN / max(len(common_ids), 1), 1),
                    "elapsed_s": round(time.perf_counter() - started, 4),
                }
            metadata["compact_vs_full_ratio"] = round(
                metadata["compact"]["payload_chars"] / max(metadata["full"]["payload_chars"], 1), 4)
            scenarios["metadata_modes"] = metadata

            # 4) search（top_k=5）vs list_skills 全量
            search_queries = ("normalize vector", "transform", "validity", "pose", "jacobian")
            search = {"queries": list(search_queries)}
            started = time.perf_counter()
            chars = 0
            for query in search_queries:
                payload = _payload(await session.call_tool("search_skills",
                                                           {"query": query, "top_k": 5}))
                chars += len(json.dumps(payload, ensure_ascii=False))
            search["top_k"] = {
                "calls": len(search_queries), "payload_chars": chars,
                "tokens_est": round(chars / CHARS_PER_TOKEN, 1),
                "elapsed_s": round(time.perf_counter() - started, 4),
            }
            list_chars = len(json.dumps(list_payload, ensure_ascii=False))
            search["list_all"] = {
                "calls": 1, "payload_chars": list_chars,
                "tokens_est": round(list_chars / CHARS_PER_TOKEN, 1),
            }
            scenarios["search_skills"] = search

            await session.call_tool("close_context", {"context_id": context_id})
            return {
                "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "mcp": {
                    "server": init.serverInfo.name,
                    "version": init.serverInfo.version,
                    "protocol": init.protocolVersion,
                    "tools": len(tools.tools),
                },
                "method": {
                    "batch_size": BATCH_SIZE,
                    "repeats": REPEATS,
                    "chars_per_token": CHARS_PER_TOKEN,
                    "tokens_est_formula": "(request args + response payload 字符数) / 3.5，"
                                          "不含 MCP/JSON-RPC 协议帧开销",
                    "time_measure": "同一 MCP 会话内顺序调用，重复 3 次取中位数",
                },
                "scenarios": scenarios,
            }


def main() -> int:
    result = asyncio.run(run_benchmark())
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = DATA_DIR / "benchmark_common_skills.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    scenarios = result["scenarios"]
    normalize = scenarios["normalize_vector"]
    transform = scenarios["transform_points"]
    metadata = scenarios["metadata_modes"]
    print(json.dumps({
        "normalize_vector": {
            "before_calls": normalize["before_single_calls"]["calls"],
            "after_calls": normalize["after_batch_call"]["calls"],
            "before_tokens_est": normalize["before_single_calls"]["tokens_est"],
            "after_tokens_est": normalize["after_batch_call"]["tokens_est"],
        },
        "transform_points": {
            "before_single_calls": transform["before_single_point_calls"]["calls"],
            "after_calls": transform["after_batch_call"]["calls"],
            "before_single_tokens_est": transform["before_single_point_calls"]["tokens_est"],
            "after_tokens_est": transform["after_batch_call"]["tokens_est"],
        },
        "metadata": {
            "full_tokens_est": metadata["full"]["tokens_est"],
            "compact_tokens_est": metadata["compact"]["tokens_est"],
            "ratio": metadata["compact_vs_full_ratio"],
        },
        "data_file": str(path),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
