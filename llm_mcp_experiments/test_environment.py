"""实验环境隔离与调用追踪的针对性测试（不依赖真实 LLM）。

覆盖：
- A/B 组环境变量白名单；
- 不向生成代码暴露 API Key / 凭据路径 / 用户目录；
- A 组无 SkillClient 路径、B 组只注入 SkillClient 必需配置；
- 生成代码无法直接 import 技能库实现；
- SkillClient 调用记录字段完整（call_id/context_id/skill_id/inputs/outputs/status/
  run_id/error/execution_time）；
- 执行超时保留；隔离标记明确为 best-effort（不是安全沙箱）。
"""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from llm_mcp_experiments import code_runner, config
import llm_mcp_experiments.skill_client as skill_client

SECRET_ENV = {
    "DEEPSEEK_API_KEY": "sk-test-should-never-leak",
    "HOME": "/home/should-not-leak",
    "USERPROFILE": r"C:\Users\should-not-leak",
    "APPDATA": r"C:\Users\should-not-leak\AppData",
    "RSL_SECRET_TOKEN": "secret-token-should-not-leak",
}


class TestEnvironmentWhitelist(unittest.TestCase):
    def setUp(self):
        self._saved = {key: os.environ.get(key) for key in SECRET_ENV}
        os.environ.update(SECRET_ENV)

    def tearDown(self):
        for key, value in self._saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    def _assert_no_secrets(self, environment: dict) -> None:
        self.assertNotIn("DEEPSEEK_API_KEY", environment)
        self.assertNotIn("RSL_SECRET_TOKEN", environment)
        self.assertNotIn("HOME", environment)
        self.assertNotIn("USERPROFILE", environment)
        self.assertNotIn("APPDATA", environment)
        joined = " ".join(str(value) for value in environment.values())
        self.assertNotIn("sk-test-should-never-leak", joined)
        self.assertNotIn("secret-token-should-not-leak", joined)

    def test_a_group_environment_is_minimal(self):
        environment = config.execution_environment(False)
        self._assert_no_secrets(environment)
        self.assertNotIn("PYTHONPATH", environment)
        self.assertFalse([key for key in environment if key.startswith("RSL_")])
        self.assertEqual(environment.get("PYTHONIOENCODING"), "utf-8")

    def test_b_group_only_has_skill_client_config(self):
        log_path = Path(tempfile.gettempdir()) / "calls.jsonl"
        environment = config.execution_environment(True, log_path)
        self._assert_no_secrets(environment)
        self.assertEqual(environment.get("RSL_PROJECT_ROOT"), str(config.PROJECT_ROOT))
        self.assertEqual(environment.get("RSL_CALL_LOG"), str(log_path))
        self.assertIn("PYTHONPATH", environment)
        entries = environment["PYTHONPATH"].split(os.pathsep)
        self.assertIn(str(config.EXPERIMENT_ROOT), entries)
        # 项目根不得进入生成代码的 sys.path（只能通过 MCP 调用技能）
        self.assertNotIn(str(config.PROJECT_ROOT), entries)

    def test_child_process_cannot_read_secret_env(self):
        code = "import os, json; print(json.dumps(sorted(os.environ)))"
        environment = config.execution_environment(False)
        completed = subprocess.run(
            [config.PYTHON_EXE, "-c", code], env=environment,
            capture_output=True, text=True, timeout=60)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        keys = json.loads(completed.stdout)
        for forbidden in ("DEEPSEEK_API_KEY", "RSL_SECRET_TOKEN", "HOME", "USERPROFILE", "APPDATA"):
            self.assertNotIn(forbidden, keys, forbidden)

    def test_generated_code_cannot_import_skill_library(self):
        # 实际执行环境（cwd=独立临时目录）中，生成代码不应能 import 技能库实现
        for allow in (False, True):
            result = code_runner.run_generated_code(
                "import core", f"unit_test_import_core_{allow}",
                allow_skill_client=allow, timeout_s=60)
            self.assertNotEqual(result["returncode"], 0,
                                f"allow_skill_client={allow} 不应能 import core")
            self.assertIn("ModuleNotFoundError", result["stderr"])

    def test_a_group_cannot_import_skill_client(self):
        result = code_runner.run_generated_code(
            "import skill_client", "unit_test_import_skill_client",
            allow_skill_client=False, timeout_s=60)
        self.assertNotEqual(result["returncode"], 0)
        self.assertIn("ModuleNotFoundError", result["stderr"])

    def test_b_group_can_import_skill_client_without_connecting(self):
        result = code_runner.run_generated_code(
            "import skill_client; print(skill_client.PROJECT_ROOT)",
            "unit_test_import_ok", allow_skill_client=True, timeout_s=60)
        self.assertEqual(result["returncode"], 0, result["stderr"])
        self.assertEqual(result["stdout"].strip(), str(config.PROJECT_ROOT))


class TestCallTracing(unittest.TestCase):
    def test_call_tool_records_all_required_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "skill_calls.jsonl"
            original = skill_client.CALL_LOG
            original_root = skill_client.PROJECT_ROOT
            skill_client.CALL_LOG = str(log_path)
            skill_client.PROJECT_ROOT = str(config.PROJECT_ROOT)
            try:
                client = skill_client.SkillClient()
                payload = {
                    "run_id": "run-123",
                    "context_id": "ctx-abc",
                    "result": {
                        "status": "success",
                        "outputs": {"unit_vector": [0.6, 0.8, 0.0], "norm": 5.0},
                        "error": "",
                    },
                }
                client._invoke_tool = lambda name, arguments: payload
                client._call_tool("execute_skill", {
                    "skill_id": "common.math.normalize_vector",
                    "inputs": {"vector": [3.0, 4.0, 0.0]},
                    "context_id": "ctx-abc",
                })
            finally:
                skill_client.CALL_LOG = original
                skill_client.PROJECT_ROOT = original_root
            record = json.loads(log_path.read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual(record["layer"], "generated_code_mcp")
            self.assertEqual(record["tool_name"], "execute_skill")
            self.assertTrue(record["call_id"].startswith("call_"))
            self.assertEqual(record["context_id"], "ctx-abc")
            self.assertEqual(record["skill_id"], "common.math.normalize_vector")
            self.assertEqual(record["inputs"], {"vector": [3.0, 4.0, 0.0]})
            self.assertEqual(record["outputs"], {"unit_vector": [0.6, 0.8, 0.0], "norm": 5.0})
            self.assertEqual(record["status"], "success")
            self.assertEqual(record["run_id"], "run-123")
            self.assertEqual(record["error"], "")
            self.assertIn("arguments", record)
            self.assertIn("result", record)
            self.assertGreaterEqual(record["execution_time_ms"], 0.0)

    def test_call_tool_records_failure_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "skill_calls.jsonl"
            original = skill_client.CALL_LOG
            original_root = skill_client.PROJECT_ROOT
            skill_client.CALL_LOG = str(log_path)
            skill_client.PROJECT_ROOT = str(config.PROJECT_ROOT)
            try:
                client = skill_client.SkillClient()
                payload = {"run_id": "run-err",
                           "result": {"status": "failed", "outputs": {},
                                      "error": "vector 不能为空"}}
                client._invoke_tool = lambda name, arguments: payload
                client._call_tool("execute_skill", {
                    "skill_id": "common.math.normalize_vector",
                    "inputs": {"vector": []}, "context_id": "ctx"})
            finally:
                skill_client.CALL_LOG = original
                skill_client.PROJECT_ROOT = original_root
            record = json.loads(log_path.read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual(record["status"], "failed")
            self.assertEqual(record["error"], "vector 不能为空")
            self.assertEqual(record["run_id"], "run-err")

    def test_skill_client_requires_project_root(self):
        original = skill_client.PROJECT_ROOT
        skill_client.PROJECT_ROOT = ""
        try:
            with self.assertRaises(RuntimeError):
                skill_client.SkillClient()
        finally:
            skill_client.PROJECT_ROOT = original

    def test_code_runner_merges_calls_and_marks_isolation(self):
        stub = (
            "import json, os\n"
            "log = os.environ.get('RSL_CALL_LOG')\n"
            "if log:\n"
            "    with open(log, 'a', encoding='utf-8') as f:\n"
            "        f.write(json.dumps({'layer': 'generated_code_mcp', 'call_id': 'call_1',\n"
            "                             'context_id': 'ctx', 'skill_id': 'common.math.normalize_vector',\n"
            "                             'inputs': {'vector': [3.0, 4.0, 0.0]},\n"
            "                             'outputs': {'unit_vector': [0.6, 0.8, 0.0]},\n"
            "                             'status': 'success', 'run_id': 'run-1', 'error': '',\n"
            "                             'execution_time_ms': 1.0}) + '\\n')\n"
            "print('ok')\n"
        )
        result = code_runner.run_generated_code(
            stub, "unit_test_trace", allow_skill_client=True, timeout_s=60)
        self.assertEqual(result["returncode"], 0, result["stderr"])
        self.assertEqual(result["environment_mode"], "whitelist")
        self.assertEqual(result["isolation"], "best_effort_process_isolation")
        self.assertEqual(len(result["skill_calls"]), 1)
        call = result["skill_calls"][0]
        for key in ("call_id", "context_id", "skill_id", "inputs", "outputs",
                    "status", "run_id", "error", "execution_time_ms"):
            self.assertIn(key, call)

    def test_code_runner_timeout_is_preserved(self):
        result = code_runner.run_generated_code(
            "import time; time.sleep(30)", "unit_test_timeout",
            allow_skill_client=False, timeout_s=0.5)
        self.assertTrue(result["timeout"])
        self.assertEqual(result["returncode"], -1)


class TestPathConfiguration(unittest.TestCase):
    def test_default_project_and_report_roots_are_derived(self):
        self.assertEqual(config.PROJECT_ROOT, config.EXPERIMENT_ROOT.parent)
        self.assertEqual(config.REPORT_ROOT.name, "lib-Report")
        self.assertTrue(str(config.REPORT_ROOT).endswith("lib-Report"))

    def test_no_hardcoded_windows_absolute_paths(self):
        source = Path(config.__file__).read_text(encoding="utf-8")
        self.assertNotIn("D:\\", source)
        self.assertNotIn("C:\\Users\\lenovo", source)
        skill_source = Path(skill_client.__file__).read_text(encoding="utf-8")
        self.assertNotIn("D:\\", skill_source)
        self.assertNotIn("C:\\Users\\lenovo", skill_source)

    def test_yaml_shim_contains_yaml_package(self):
        self.assertTrue((config.EXPERIMENT_ROOT / "_yaml_shim" / "yaml" / "__init__.py").exists())


if __name__ == "__main__":
    unittest.main()
