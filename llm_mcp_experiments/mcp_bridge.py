"""官方 MCP Python Client 的异步封装：stdio 传输连接现有 Robot Skill MCP Server。"""
from __future__ import annotations

import json
import os
import sys
import time
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from .config import PYTHON_EXE, PROJECT_ROOT, mcp_server_environment, redact


@dataclass
class ToolCallRecord:
    name: str
    arguments: dict
    result: Any = None
    is_error: bool = False
    duration_s: float = 0.0
    error: str = ""


class McpBridge:
    """管理一个真实的 MCP stdio 连接，暴露 9 个工具的调用方法。"""

    def __init__(self, server_args: list[str] | None = None) -> None:
        self._stack: AsyncExitStack | None = None
        self._session: ClientSession | None = None
        self.server_args = list(server_args or ["-m", "robot_skill_mcp"])
        self.server_info: dict = {}
        self.tools: list[dict] = []
        # 每次工具调用的原始记录（含延迟/错误），供实验审计与断连诊断使用。
        self.call_records: list[ToolCallRecord] = []

    async def __aenter__(self) -> "McpBridge":
        parameters = StdioServerParameters(
            command=PYTHON_EXE,
            args=self.server_args,
            cwd=str(PROJECT_ROOT),
            env=mcp_server_environment(),
        )
        self._stack = AsyncExitStack()
        read, write = await self._stack.enter_async_context(stdio_client(parameters))
        self._session = await self._stack.enter_async_context(ClientSession(read, write))
        init = await self._session.initialize()
        self.server_info = {
            "name": init.serverInfo.name,
            "version": init.serverInfo.version,
            "protocol_version": init.protocolVersion,
        }
        listed = await self._session.list_tools()
        self.tools = [
            {"name": tool.name, "description": tool.description or "", "input_schema": tool.inputSchema}
            for tool in listed.tools
        ]
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        if self._stack is not None:
            await self._stack.aclose()
            self._stack = None
            self._session = None

    @property
    def session(self) -> ClientSession:
        if self._session is None:
            raise RuntimeError("MCP bridge 未连接")
        return self._session

    async def call(self, name: str, arguments: dict) -> dict:
        """调用一个 MCP 工具，返回解析后的载荷；同时保留调用记录。"""
        started = time.perf_counter()
        arguments = dict(arguments or {})
        if name not in {tool["name"] for tool in self.tools}:
            self.call_records.append(ToolCallRecord(
                name=name, arguments=arguments, is_error=True,
                duration_s=0.0, error="unknown_tool"))
            return {"status": "error", "error": {"code": "unknown_tool", "message": name}}
        try:
            result = await self.session.call_tool(name, arguments)
        except Exception as exc:  # noqa: BLE001 - 记录后原样抛出
            duration = time.perf_counter() - started
            self.call_records.append(ToolCallRecord(
                name=name, arguments=arguments, is_error=True, duration_s=duration,
                error=f"{type(exc).__name__}: {redact(str(exc))[:300]}"))
            raise
        duration = time.perf_counter() - started
        text = "\n".join(
            getattr(item, "text", "") for item in result.content if getattr(item, "text", None)
        )
        payload: Any
        try:
            payload = json.loads(text) if text else None
        except json.JSONDecodeError:
            payload = text
        is_error = bool(getattr(result, "isError", False))
        if is_error:
            payload = {"status": "error",
                       "error": {"code": "protocol_error",
                                 "message": redact(str(payload))}}
        self.call_records.append(ToolCallRecord(
            name=name, arguments=arguments, result=payload, is_error=is_error,
            duration_s=duration))
        return payload

    # ---- 工具级快捷方法 ----
    async def list_skills(self, domain: str | None = None, level: str | None = None) -> dict:
        args = {}
        if domain:
            args["domain"] = domain
        if level:
            args["level"] = level
        return await self.call("list_skills", args)

    async def search_skills(self, query: str, domain: str | None = None) -> dict:
        args = {"query": query}
        if domain:
            args["domain"] = domain
        return await self.call("search_skills", args)

    async def get_skill_metadata(self, skill_id: str) -> dict:
        return await self.call("get_skill_metadata", {"skill_id": skill_id})

    async def create_context(self) -> dict:
        return await self.call("create_context", {})

    async def execute_skill(self, skill_id: str, inputs: dict, context_id: str) -> dict:
        return await self.call("execute_skill", {
            "skill_id": skill_id, "inputs": inputs, "context_id": context_id,
        })

    async def get_execution_trace(self, run_id: str) -> dict:
        return await self.call("get_execution_trace", {"run_id": run_id})

    async def close_context(self, context_id: str) -> dict:
        return await self.call("close_context", {"context_id": context_id})


def openai_tool_schema(tools: list[dict]) -> list[dict]:
    """把 MCP 工具 schema 转成 OpenAI function calling 格式。"""
    return [
        {
            "type": "function",
            "function": {
                "name": tool["name"],
                "description": tool["description"],
                "parameters": tool["input_schema"],
            },
        }
        for tool in tools
    ]
