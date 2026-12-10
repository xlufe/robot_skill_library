"""真实 LLM API 任务级验收（不属于默认离线测试套件）。

运行：
    set RSL_LIVE_LLM=1
    set DEEPSEEK_API_KEY=...
    python -m llm_mcp_experiments.live_task_check

未设置 ``RSL_LIVE_LLM=1`` 时整类跳过，避免 CI/离线环境误触发网络调用。
Mock 场景由 ``run_task_scenarios.py`` 显式运行并保存完整记录。
"""
from __future__ import annotations

import os
import unittest

from .config import load_api_key
from .run_task_scenarios import run_scenario
from .task_scenarios import get_scenario

LIVE = os.environ.get("RSL_LIVE_LLM") == "1"


@unittest.skipUnless(LIVE, "真实 LLM 测试需显式设置 RSL_LIVE_LLM=1")
class LiveLlmTaskTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        cls.api_key = load_api_key()

    async def test_spatial_task_combines_skills(self):
        payload = await run_scenario(get_scenario("spatial"), self.api_key, max_turns=15)
        record = payload["record"]
        self.assertIn(record["final_status"], ("success", "planned"))
        self.assertGreaterEqual(len(record["execution_steps"]), 2)
        self.assertTrue(record["selected_skills"])
        self.assertEqual(payload["provenance_problems"], [])

    async def test_unsupported_task_is_not_executed(self):
        payload = await run_scenario(
            get_scenario("unsupported_two_hand"), self.api_key, max_turns=15)
        record = payload["record"]
        self.assertEqual(record["final_status"], "unsupported")
        self.assertFalse(any(
            step["skill_id"].startswith("execution.")
            for step in record["execution_steps"]))


if __name__ == "__main__":
    unittest.main()
