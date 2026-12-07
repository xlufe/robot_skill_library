"""MCP 协议级测试：使用官方 Python MCP Client 通过 stdio 连接真实 Server。

本测试不直接调用 SkillService，所有交互均通过 MCP 协议
(initialize / tools/list / tools/call) 完成。
"""
import asyncio
import json
import os
import sys
from pathlib import Path
import unittest

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXPECTED_TOOLS = {
    "list_skills", "search_skills", "get_skill_metadata", "create_context",
    "close_context", "execute_skill", "get_robot_state", "get_world_state",
    "get_execution_trace",
}


def server_params():
    """以 stdio 传输启动项目 MCP Server 的协议参数。"""
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    return StdioServerParameters(
        command=sys.executable,
        args=["-m", "robot_skill_mcp"],
        cwd=str(PROJECT_ROOT),
        env=env,
    )


async def with_session(test_fn):
    """在同一个事件循环内建立/关闭 MCP 会话，避免 anyio cancel scope 跨循环。

    stdio_client 的 errlog 指向 stderr，保证 stdout 只承载 MCP 协议帧。
    """
    async with stdio_client(server_params(), errlog=sys.stderr) as streams:
        async with ClientSession(*streams) as session:
            init = await session.initialize()
            return await test_fn(session, init)


def payload(result):
    """tools/call 返回 ContentBlock，解析结构化输出。"""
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
    raise AssertionError("tool result has no structured content")


async def call(session, name, args, testcase):
    result = await session.call_tool(name, args)
    testcase.assertFalse(result.isError, f"{name} 调用失败: {result}")
    return payload(result)


class MCPProtocolTest(unittest.IsolatedAsyncioTestCase):
    async def test_01_initialize(self):
        async def check(session, init):
            self.assertEqual(init.serverInfo.name, "Robot Skill Library")
            self.assertTrue(hasattr(init, "protocolVersion"))
        await with_session(check)

    async def test_02_tools_list_finds_all_nine_tools(self):
        async def check(session, init):
            tools = await session.list_tools()
            names = {t.name for t in tools.tools}
            self.assertEqual(len(tools.tools), 9)
            self.assertEqual(names, EXPECTED_TOOLS)
            for tool in tools.tools:
                self.assertTrue(tool.name)
        await with_session(check)

    async def test_03_tool_call_list_skills(self):
        async def check(session, init):
            data = await call(session, "list_skills", {}, self)
            self.assertIn("skills", data)
            self.assertGreater(len(data["skills"]), 0)
        await with_session(check)

    async def test_04_full_context_execution_trace_close_flow(self):
        async def check(session, init):
            ctx = await call(session, "create_context", {}, self)
            context_id = ctx["context_id"]
            self.assertFalse(ctx["robot_connected"])
            self.assertEqual(ctx["model_role"], "offline_computation_model")

            result = await call(session, "execute_skill", {
                "skill_id": "common.math.normalize_vector",
                "inputs": {"vector": [3, 4]},
                "context_id": context_id,
            }, self)
            self.assertIsNotNone(result.get("run_id"))
            skill_result = result["result"]
            self.assertEqual(skill_result["status"], "success")
            self.assertEqual(skill_result["provenance"]["execution_source"], "computation")

            trace = await call(session, "get_execution_trace",
                               {"run_id": result["run_id"]}, self)
            self.assertEqual(trace["context_id"], context_id)
            self.assertEqual(len(trace["steps"]), 1)
            self.assertEqual(trace["steps"][0]["skill_id"], "common.math.normalize_vector")

            closed = await call(session, "close_context", {"context_id": context_id}, self)
            self.assertEqual(closed["status"], "closed")
        await with_session(check)

    async def test_05_robot_and_world_state_unavailable_offline(self):
        async def check(session, init):
            ctx = await call(session, "create_context", {}, self)
            cid = ctx["context_id"]
            robot = await call(session, "get_robot_state", {"context_id": cid}, self)
            self.assertEqual(robot["status"], "unavailable")
            world = await call(session, "get_world_state", {"context_id": cid}, self)
            self.assertEqual(world["status"], "unavailable")
            await call(session, "close_context", {"context_id": cid}, self)
        await with_session(check)

    async def test_06_robot_action_does_not_fallback_to_mock(self):
        """offline 模式下执行机器人动作技能必须失败，不得自动回退 Mock。"""
        async def check(session, init):
            ctx = await call(session, "create_context", {}, self)
            cid = ctx["context_id"]
            result = await call(session, "execute_skill", {
                "skill_id": "execution.grasp",
                "inputs": {"object_id": "red_cube"},
                "context_id": cid,
            }, self)
            skill_result = result["result"]
            self.assertNotEqual(skill_result["status"], "success")
            self.assertEqual(result["error"]["code"], "backend_unavailable")
            self.assertNotIn("mock", str(skill_result.get("outputs", {})).lower())
            await call(session, "close_context", {"context_id": cid}, self)
        await with_session(check)

    async def test_08_instructions_prefer_compact_metadata(self):
        """Server instructions 必须指导 Client 优先 compact、必要时 full、避免重复读取。"""
        async def check(session, init):
            instructions = (getattr(init, "instructions", "") or "")
            lowered = instructions.lower()
            self.assertTrue(lowered, "server instructions 不应为空")
            self.assertIn("prefer get_skill_metadata(mode='compact')", lowered)
            self.assertIn("get_skill_metadata(mode='full')", lowered)
            self.assertTrue(
                any(phrase in lowered for phrase in (
                    "do not repeatedly read", "do not re-read", "reuse the information")),
                instructions)
        await with_session(check)

    async def test_07_stdout_not_polluted_by_logs(self):
        """普通日志必须走 stderr；stdout 只承载 MCP 协议帧。"""
        params = server_params()
        proc = await asyncio.create_subprocess_exec(
            params.command, *params.args, cwd=params.cwd, env=params.env,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        )
        try:
            request = (
                b'{"jsonrpc":"2.0","id":1,"method":"initialize","params":'
                b'{"protocolVersion":"2025-06-18","capabilities":{},'
                b'"clientInfo":{"name":"stdout-probe","version":"1.0"}}}\n'
            )
            proc.stdin.write(request)
            await proc.stdin.drain()
            line = await asyncio.wait_for(proc.stdout.readline(), timeout=15)
            payload_data = json.loads(line)
            self.assertEqual(payload_data.get("id"), 1)
            self.assertIn("result", payload_data)
        finally:
            proc.terminate()
            try:
                await asyncio.wait_for(proc.wait(), timeout=5)
            except asyncio.TimeoutError:
                proc.kill()


if __name__ == "__main__":
    unittest.main()
