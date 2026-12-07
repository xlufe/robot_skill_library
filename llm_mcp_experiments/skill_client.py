"""供生成的 Python 程序使用的同步 MCP 调用桥（全部工具调用统一追踪）。

该 Wrapper 通过官方 MCP Python Client（ClientSession + stdio 传输）连接真实的
Robot Skill MCP Server；不直接 import core/runtime/skill 实现，不暴露 Registry。

用法::

    from skill_client import SkillClient

    with SkillClient() as client:
        context_id = client.create_context()["context_id"]
        result = client.execute_skill(
            skill_id="common.math.normalize_vector",
            inputs={"vector": [3.0, 4.0, 0.0]},
            context_id=context_id,
        )
        print(result["result"]["outputs"])

调用追踪：**所有** MCP 工具调用统一在 ``_call_tool()`` 层记录，向
``RSL_CALL_LOG``（JSONL）追加一条记录；不是只记录 ``execute_skill``。

公共字段（9 个工具全部记录）::

    layer / call_id / tool_name / arguments / result / status /
    context_id / run_id / execution_time_ms / execution_time_s / error

``execute_skill`` 额外记录 ``skill_id`` / ``inputs`` / ``outputs``。

覆盖工具：list_skills / search_skills / get_skill_metadata / create_context /
close_context / execute_skill / get_execution_trace / get_robot_state /
get_world_state。

路径全部来自环境变量（由实验执行器注入，不含 API Key）：
- ``RSL_PROJECT_ROOT``：技能库项目根目录
- ``RSL_PYTHON``：启动 MCP Server 的 Python 解释器（默认当前解释器）
- ``RSL_YAML_SHIM``：可选 PyYAML 兼容 shim 路径
- ``RSL_CALL_LOG``：调用记录 JSONL 输出路径
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
import threading
import time
import uuid

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

PROJECT_ROOT = os.environ.get("RSL_PROJECT_ROOT", "")
PYTHON_EXE = os.environ.get("RSL_PYTHON") or sys.executable
YAML_SHIM = os.environ.get("RSL_YAML_SHIM", "")
CALL_LOG = os.environ.get("RSL_CALL_LOG", "")

# MCP Server 暴露的 9 个工具；全部调用都会写入 RSL_CALL_LOG
TRACKED_TOOLS = (
    "list_skills",
    "search_skills",
    "get_skill_metadata",
    "create_context",
    "close_context",
    "execute_skill",
    "get_execution_trace",
    "get_robot_state",
    "get_world_state",
)

# 子进程基础环境白名单：不包含任何 API Key / 凭据文件 / 用户目录变量
_ENV_ALLOWLIST = (
    "PATH", "SYSTEMROOT", "SYSTEMDRIVE", "WINDIR", "TEMP", "TMP",
    "COMSPEC", "PATHEXT", "NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE",
    "LANG", "LC_ALL",
)


def _base_environment() -> dict:
    environment = {key: os.environ[key] for key in _ENV_ALLOWLIST if key in os.environ}
    environment["PYTHONIOENCODING"] = "utf-8"
    environment["PYTHONUNBUFFERED"] = "1"
    return environment


def _server_environment() -> dict:
    """MCP Server 子进程环境：白名单 + 项目路径，不携带 API Key。"""
    environment = _base_environment()
    entries = [PROJECT_ROOT]
    if YAML_SHIM and os.path.isdir(YAML_SHIM):
        entries.insert(0, YAML_SHIM)
    environment["PYTHONPATH"] = os.pathsep.join(entries)
    return environment


def _json_default(value):
    if hasattr(value, "tolist"):
        return value.tolist()
    return str(value)


def _status_from_payload(tool_name: str, payload) -> str:
    """由返回载荷推断调用状态；execute_skill 使用技能结果状态。"""
    if payload is None:
        return "empty"
    if not isinstance(payload, dict):
        return "success"
    if tool_name == "execute_skill":
        result = payload.get("result") or {}
        return str(result.get("status") or "unknown")
    if payload.get("status") == "error" or payload.get("error"):
        return "failed"
    return "success"


def _error_from_payload(tool_name: str, payload) -> str:
    if not isinstance(payload, dict):
        return ""
    if tool_name == "execute_skill":
        result = payload.get("result") or {}
        return str(result.get("error") or "")
    error = payload.get("error")
    if isinstance(error, dict):
        return str(error.get("message") or json.dumps(error, ensure_ascii=False))
    return str(error or "")


def _write_call_record(record: dict) -> None:
    """把一条真实 MCP 工具调用追加到 RSL_CALL_LOG（JSONL）。"""
    if not CALL_LOG:
        return
    try:
        with open(CALL_LOG, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False, default=_json_default) + "\n")
    except OSError:
        pass


class SkillClient:
    """同步（阻塞）MCP 客户端；内部用后台事件循环维持长连接。"""

    def __init__(self, timeout: float = 180.0) -> None:
        if not PROJECT_ROOT:
            raise RuntimeError("RSL_PROJECT_ROOT 未设置：SkillClient 需要技能库项目根目录")
        self.timeout = timeout
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._ready = threading.Event()
        self._stop_event: asyncio.Event | None = None
        self._session: ClientSession | None = None
        self._error: BaseException | None = None
        self._context_id: str | None = None
        self._run_id: str | None = None

    # ---- 生命周期 ----
    def __enter__(self) -> "SkillClient":
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._run, name="skill-client", daemon=True)
        self._thread.start()
        if not self._ready.wait(self.timeout):
            raise TimeoutError("MCP 连接初始化超时")
        if self._error is not None:
            raise RuntimeError(f"MCP 连接失败: {type(self._error).__name__}: {self._error}")
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._loop is not None and not self._loop.is_closed():
            if self._stop_event is not None:
                self._loop.call_soon_threadsafe(self._stop_event.set)
            else:
                self._loop.call_soon_threadsafe(self._loop.stop)
            if self._thread is not None:
                self._thread.join(timeout=30)
        if self._loop is not None and not self._loop.is_closed():
            self._loop.close()

    def _run(self) -> None:
        asyncio.set_event_loop(self._loop)
        try:
            self._loop.run_until_complete(self._serve())
        except BaseException as exc:  # noqa: BLE001
            self._error = exc
            self._ready.set()
        finally:
            try:
                self._loop.close()
            except Exception:  # noqa: BLE001
                pass

    async def _serve(self) -> None:
        parameters = StdioServerParameters(
            command=PYTHON_EXE,
            args=["-m", "robot_skill_mcp"],
            cwd=PROJECT_ROOT,
            env=_server_environment(),
        )
        self._stop_event = asyncio.Event()
        try:
            async with stdio_client(parameters) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    self._session = session
                    self._ready.set()
                    await self._stop_event.wait()
        finally:
            self._ready.set()

    def _call(self, coroutine):
        if self._loop is None or self._session is None:
            raise RuntimeError("SkillClient 未连接")
        future = asyncio.run_coroutine_threadsafe(coroutine, self._loop)
        return future.result(self.timeout)

    # ---- 真实协议调用 ----
    def _invoke_tool(self, name: str, arguments: dict):
        """执行一次真实 MCP 工具调用（测试可替换此方法，不走网络）。"""

        async def invoke():
            result = await self._session.call_tool(name, arguments)
            text = "\n".join(
                getattr(item, "text", "") for item in result.content if getattr(item, "text", None))
            try:
                return json.loads(text) if text else None
            except json.JSONDecodeError:
                return {"raw": text}

        return self._call(invoke())

    def _call_tool(self, name: str, arguments: dict) -> dict:
        """所有 MCP 工具调用的统一入口：调用真实工具并记录完整调用轨迹。"""
        call_id = f"call_{uuid.uuid4().hex[:12]}"
        started = time.perf_counter()
        payload = None
        error = ""
        status = "error"
        try:
            payload = self._invoke_tool(name, arguments)
            status = _status_from_payload(name, payload)
            error = _error_from_payload(name, payload)
            return payload
        except Exception as exc:  # noqa: BLE001
            error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            if isinstance(payload, dict) and payload.get("context_id"):
                context_id = payload["context_id"]
            else:
                context_id = (arguments or {}).get("context_id") or self._context_id
            run_id = self._run_id
            if name == "get_execution_trace" and not run_id:
                run_id = (arguments or {}).get("run_id")
            if name == "execute_skill" and isinstance(payload, dict):
                if payload.get("run_id"):
                    self._run_id = payload["run_id"]
                run_id = self._run_id
            if name == "create_context" and isinstance(payload, dict):
                if payload.get("context_id"):
                    self._context_id = payload["context_id"]
            duration_s = time.perf_counter() - started
            record = {
                "layer": "generated_code_mcp",
                "call_id": call_id,
                "tool_name": name,
                "arguments": arguments or {},
                "result": payload,
                "status": status,
                "context_id": context_id,
                "run_id": run_id,
                "error": error,
                "execution_time_ms": round(duration_s * 1000.0, 3),
                "execution_time_s": round(duration_s, 4),
            }
            if name == "execute_skill":
                result = (payload or {}).get("result") or {} if isinstance(payload, dict) else {}
                record["skill_id"] = (arguments or {}).get("skill_id")
                record["inputs"] = (arguments or {}).get("inputs") or {}
                record["outputs"] = result.get("outputs") or {}
            _write_call_record(record)

    # ---- MCP 工具（真实协议调用）----
    def list_skills(self, domain: str | None = None, level: str | None = None) -> dict:
        arguments = {}
        if domain:
            arguments["domain"] = domain
        if level:
            arguments["level"] = level
        return self._call_tool("list_skills", arguments)

    def search_skills(self, query: str, domain: str | None = None) -> dict:
        arguments = {"query": query}
        if domain:
            arguments["domain"] = domain
        return self._call_tool("search_skills", arguments)

    def get_skill_metadata(self, skill_id: str) -> dict:
        return self._call_tool("get_skill_metadata", {"skill_id": skill_id})

    def create_context(self) -> dict:
        payload = self._call_tool("create_context", {})
        return payload

    def execute_skill(self, skill_id: str, inputs: dict, context_id: str | None = None) -> dict:
        context_id = context_id or self._context_id
        if not context_id:
            context_id = self.create_context().get("context_id")
        return self._call_tool("execute_skill", {
            "skill_id": skill_id, "inputs": inputs, "context_id": context_id,
        })

    def get_execution_trace(self, run_id: str) -> dict:
        return self._call_tool("get_execution_trace", {"run_id": run_id})

    def get_robot_state(self) -> dict:
        return self._call_tool("get_robot_state", {})

    def get_world_state(self) -> dict:
        return self._call_tool("get_world_state", {})

    def close_context(self, context_id: str | None = None) -> dict:
        payload = self._call_tool("close_context", {"context_id": context_id or self._context_id})
        self._context_id = None
        return payload
