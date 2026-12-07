"""代码层 MCP 工具调用追踪与调用验证的针对性测试（不依赖真实 LLM / MCP Server）。

覆盖：
- SkillClient 在 ``_call_tool()`` 层记录全部 9 个 MCP 工具（不只 execute_skill），
  字段包含 call_id / tool_name / arguments / result / status / context_id / run_id /
  execution_time_ms / error，execute_skill 额外记录 skill_id / inputs / outputs；
- 调用失败（异常/技能失败状态）被记录且异常继续抛出；
- code_runner 返回完整 tool_calls 与 execute_skill 子集（兼容旧记录格式）；
- evaluate 的六项调用验证（完整性、顺序、call_id 唯一、参数/返回值、独立数值验证、
  Context 生命周期）；
- 分层调用统计视图与源码版本记录。
"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock
from uuid import uuid4

from llm_mcp_experiments import code_runner, config, evaluate, skill_client

COMMON_FIELDS = ("layer", "call_id", "tool_name", "arguments", "result", "status",
                 "context_id", "run_id", "execution_time_ms", "execution_time_s", "error")


def _client(log_path: Path, payloads: dict, project_root: Path | None = None):
    """构造不联网的 SkillClient：_invoke_tool 由 payloads 决定。"""
    original_root = skill_client.PROJECT_ROOT
    skill_client.PROJECT_ROOT = str(project_root or config.PROJECT_ROOT)
    client = skill_client.SkillClient()
    skill_client.PROJECT_ROOT = original_root

    def invoke(name, arguments):
        value = payloads[name]
        if isinstance(value, Exception):
            raise value
        return value

    client._invoke_tool = invoke
    return client


def _read_log(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def _execute_call(skill_id="common.math.normalize_vector",
                  inputs=None, outputs=None, status="success", call_id=None,
                  context_id="ctx-1"):
    inputs = inputs or {"vector": [3.0, 4.0, 0.0]}
    outputs = outputs if outputs is not None else {"unit_vector": [0.6, 0.8, 0.0], "norm": 5.0}
    return {
        "layer": "generated_code_mcp",
        "call_id": call_id or f"call_{uuid4().hex[:12]}",
        "tool_name": "execute_skill",
        "arguments": {"skill_id": skill_id, "inputs": inputs, "context_id": context_id},
        "result": {"run_id": "run-1", "result": {"status": status, "outputs": outputs,
                                                 "error": "" if status == "success" else "失败"}},
        "status": status,
        "context_id": context_id,
        "run_id": "run-1",
        "error": "" if status == "success" else "失败",
        "execution_time_ms": 1.2,
        "execution_time_s": 0.0012,
        "skill_id": skill_id,
        "inputs": inputs,
        "outputs": outputs,
    }


def _context_call(tool_name, context_id="ctx-1", result=None):
    result = result if result is not None else {"ok": True}
    return {
        "layer": "generated_code_mcp",
        "call_id": f"call_{uuid4().hex[:12]}",
        "tool_name": tool_name,
        "arguments": {"context_id": context_id} if tool_name == "close_context" else {},
        "result": result,
        "status": "success",
        "context_id": context_id,
        "run_id": None,
        "error": "",
        "execution_time_ms": 0.5,
        "execution_time_s": 0.0005,
    }


def _valid_runtime_calls():
    return [
        _context_call("create_context", context_id="ctx-1",
                      result={"context_id": "ctx-1"}),
        _context_call("get_skill_metadata"),
        _execute_call(),
        _context_call("close_context", context_id="ctx-1", result={"closed": True}),
    ]


def _record(group="B", code="print('ok')", recorded_calls=None):
    return {
        "task_id": "code_normalize",
        "experiment": "exp5_codegen",
        "group": group,
        "run": 1,
        "record_source": "unit-test",
        "generated_code": code,
        "code_mcp_calls": recorded_calls,
    }


class TestSkillClientToolTracing(unittest.TestCase):
    def setUp(self):
        self._original_log = skill_client.CALL_LOG
        self._tmp = tempfile.TemporaryDirectory()
        self.log_path = Path(self._tmp.name) / "calls.jsonl"
        skill_client.CALL_LOG = str(self.log_path)

    def tearDown(self):
        skill_client.CALL_LOG = self._original_log
        self._tmp.cleanup()

    def _all_payloads(self):
        return {
            "list_skills": {"skills": [{"skill_id": "common.math.normalize_vector"}]},
            "search_skills": {"skills": []},
            "get_skill_metadata": {"skill_id": "common.math.normalize_vector",
                                   "description": "normalize"},
            "create_context": {"context_id": "ctx-9", "status": "success"},
            "execute_skill": {"run_id": "run-9", "result": {
                "status": "success", "outputs": {"norm": 5.0, "unit_vector": [0.6, 0.8, 0.0]}}},
            "get_execution_trace": {"steps": []},
            "get_robot_state": {"joint_positions": [0.0, 0.0, 0.0]},
            "get_world_state": {"objects": []},
            "close_context": {"closed": True},
        }

    def test_all_nine_tools_are_logged(self):
        client = _client(self.log_path, self._all_payloads())
        client.list_skills()
        client.search_skills("normalize")
        client.get_skill_metadata("common.math.normalize_vector")
        context = client.create_context()
        client.execute_skill("common.math.normalize_vector",
                             {"vector": [3.0, 4.0, 0.0]}, context["context_id"])
        client.get_execution_trace("run-9")
        client.get_robot_state()
        client.get_world_state()
        client.close_context()
        records = _read_log(self.log_path)
        self.assertEqual(len(records), 9)
        self.assertEqual({record["tool_name"] for record in records}, set(skill_client.TRACKED_TOOLS))
        for record in records:
            for field in COMMON_FIELDS:
                self.assertIn(field, record, field)
            self.assertEqual(record["layer"], "generated_code_mcp")
            self.assertEqual(record["status"], "success")
            self.assertIsInstance(record["arguments"], dict)
            self.assertIsNotNone(record["result"])
        self.assertEqual(len({record["call_id"] for record in records}), 9)

    def test_execute_skill_records_extra_fields(self):
        client = _client(self.log_path, self._all_payloads())
        context = client.create_context()
        client.execute_skill("common.math.normalize_vector",
                             {"vector": [3.0, 4.0, 0.0]}, context["context_id"])
        record = [item for item in _read_log(self.log_path)
                  if item["tool_name"] == "execute_skill"][0]
        self.assertEqual(record["skill_id"], "common.math.normalize_vector")
        self.assertEqual(record["inputs"], {"vector": [3.0, 4.0, 0.0]})
        self.assertEqual(record["outputs"], {"norm": 5.0, "unit_vector": [0.6, 0.8, 0.0]})
        self.assertEqual(record["run_id"], "run-9")
        self.assertEqual(record["context_id"], "ctx-9")

    def test_failed_execute_skill_status_and_error_are_recorded(self):
        payloads = self._all_payloads()
        payloads["execute_skill"] = {"run_id": "run-x", "result": {
            "status": "failed", "outputs": {}, "error": "vector 不能为空"}}
        client = _client(self.log_path, payloads)
        context = client.create_context()
        client.execute_skill("common.math.normalize_vector", {"vector": []},
                             context["context_id"])
        record = [item for item in _read_log(self.log_path)
                  if item["tool_name"] == "execute_skill"][0]
        self.assertEqual(record["status"], "failed")
        self.assertEqual(record["error"], "vector 不能为空")

    def test_exception_is_logged_and_reraised(self):
        payloads = self._all_payloads()
        payloads["search_skills"] = RuntimeError("连接断开")
        client = _client(self.log_path, payloads)
        with self.assertRaises(RuntimeError):
            client.search_skills("normalize")
        record = _read_log(self.log_path)[0]
        self.assertEqual(record["tool_name"], "search_skills")
        self.assertEqual(record["status"], "error")
        self.assertIn("RuntimeError", record["error"])
        self.assertIn("连接断开", record["error"])

    def test_close_context_clears_context_id(self):
        client = _client(self.log_path, self._all_payloads())
        context = client.create_context()
        self.assertEqual(client._context_id, context["context_id"])
        client.close_context()
        self.assertIsNone(client._context_id)
        close_record = [item for item in _read_log(self.log_path)
                        if item["tool_name"] == "close_context"][0]
        self.assertEqual(close_record["arguments"]["context_id"], context["context_id"])


class TestCodeRunnerTracing(unittest.TestCase):
    def _stub(self, lines: list[dict]) -> str:
        payload = json.dumps(lines, ensure_ascii=False)
        return (
            "import json, os\n"
            f"lines = json.loads({payload!r})\n"
            "log = os.environ.get('RSL_CALL_LOG')\n"
            "if log:\n"
            "    with open(log, 'a', encoding='utf-8') as f:\n"
            "        for item in lines:\n"
            "            f.write(json.dumps(item, ensure_ascii=False) + '\\n')\n"
            "print('ok')\n"
        )

    def test_runner_captures_all_tools_not_only_execute(self):
        lines = [_context_call("create_context", result={"context_id": "ctx-1"}),
                 _execute_call(call_id="call_1"),
                 _context_call("close_context", result={"closed": True})]
        result = code_runner.run_generated_code(
            self._stub(lines), "unit_test_tool_trace", allow_skill_client=True, timeout_s=60)
        self.assertEqual(result["returncode"], 0, result["stderr"])
        self.assertEqual(len(result["tool_calls"]), 3)
        self.assertEqual(len(result["skill_calls"]), 1)
        self.assertEqual([call["tool_name"] for call in result["tool_calls"]],
                         ["create_context", "execute_skill", "close_context"])
        self.assertEqual(result["skill_calls"][0]["skill_id"],
                         "common.math.normalize_vector")

    def test_legacy_execute_only_log_is_compatible(self):
        legacy = {"layer": "generated_code_mcp", "call_id": "call_old",
                  "context_id": "ctx", "skill_id": "common.math.normalize_vector",
                  "inputs": {"vector": [3.0, 4.0, 0.0]},
                  "outputs": {"unit_vector": [0.6, 0.8, 0.0], "norm": 5.0},
                  "status": "success", "run_id": "run-1", "error": "",
                  "execution_time_ms": 1.0}
        result = code_runner.run_generated_code(
            self._stub([legacy]), "unit_test_legacy_trace", allow_skill_client=True, timeout_s=60)
        self.assertEqual(len(result["tool_calls"]), 1)
        self.assertEqual(len(result["skill_calls"]), 1)
        self.assertEqual(result["skill_calls"][0]["call_id"], "call_old")


class TestCodeCallVerification(unittest.TestCase):
    def _records(self, group="B", recorded_calls=None):
        recorded = recorded_calls
        if recorded is None:
            recorded = [_execute_call()]
        record = _record(group=group, recorded_calls=recorded)
        return {"exp5_codegen": [record]}

    def _runtime(self, calls=None):
        calls = calls if calls is not None else _valid_runtime_calls()
        return {"code_normalize__groupB__run1": {
            "returncode": 0, "tool_calls": calls,
            "skill_calls": [call for call in calls
                            if call.get("tool_name") == "execute_skill"]}}

    def test_six_checks_pass_for_valid_run(self):
        rows = evaluate.verify_code_calls(self._records(), self._runtime())
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertTrue(row["code_layer_applicable"])
        for name, value in row["checks"].items():
            self.assertIs(value, True, name)
        summary = evaluate.summarize_verification(rows)
        self.assertTrue(summary["all_checks_passed"])
        self.assertEqual(summary["code_layer_runs"], 1)
        self.assertEqual(summary["code_layer_tool_calls"], 4)
        self.assertEqual(summary["code_layer_execute_skill_calls"], 1)

    def test_context_lifecycle_missing_close_is_detected(self):
        calls = _valid_runtime_calls()[:3]  # 无 close_context
        rows = evaluate.verify_code_calls(self._records(), self._runtime(calls))
        self.assertFalse(rows[0]["checks"]["context_lifecycle_ok"])
        self.assertFalse(evaluate.summarize_verification(rows)["all_checks_passed"])

    def test_multiple_balanced_contexts_are_valid(self):
        calls = [
            _context_call("create_context", context_id="ctx-1",
                          result={"context_id": "ctx-1"}),
            _execute_call(context_id="ctx-1"),
            _context_call("close_context", context_id="ctx-1", result={"closed": True}),
            _context_call("create_context", context_id="ctx-2",
                          result={"context_id": "ctx-2"}),
            _execute_call(context_id="ctx-2"),
            _context_call("close_context", context_id="ctx-2", result={"closed": True}),
        ]
        recorded = [_execute_call(context_id="ctx-1"), _execute_call(context_id="ctx-2")]
        rows = evaluate.verify_code_calls(self._records(recorded_calls=recorded),
                                          self._runtime(calls))
        lifecycle = rows[0]["context_lifecycle"]
        self.assertTrue(lifecycle["ok"])
        self.assertEqual(lifecycle["context_count"], 2)
        self.assertTrue(rows[0]["checks"]["context_lifecycle_ok"])

    def test_execute_outside_context_is_detected(self):
        calls = [
            _execute_call(context_id="ctx-1"),
            _context_call("create_context", context_id="ctx-1",
                          result={"context_id": "ctx-1"}),
            _context_call("close_context", context_id="ctx-1", result={"closed": True}),
        ]
        rows = evaluate.verify_code_calls(self._records(), self._runtime(calls))
        lifecycle = rows[0]["context_lifecycle"]
        self.assertFalse(lifecycle["ok"])
        self.assertTrue(any("execute_outside_open_context" in error
                            for error in lifecycle["errors"]))

    def test_execute_order_mismatch_is_detected(self):
        calls = _valid_runtime_calls()
        other = _execute_call(skill_id="common.geometry.quat_to_rotmat",
                              inputs={"quaternion": [0.0, 0.0, 0.0, 1.0]},
                              outputs={"matrix": [[1, 0, 0], [0, 1, 0], [0, 0, 1]]})
        calls.insert(3, other)
        recorded = [other, _execute_call()]  # 原始记录顺序与重放相反
        rows = evaluate.verify_code_calls(self._records(recorded_calls=recorded),
                                          self._runtime(calls))
        self.assertFalse(rows[0]["checks"]["order_consistent"])
        self.assertFalse(rows[0]["checks"]["all_tool_calls_recorded"])

    def test_duplicate_call_id_is_detected(self):
        calls = _valid_runtime_calls()
        calls[2]["call_id"] = calls[1]["call_id"]
        rows = evaluate.verify_code_calls(self._records(), self._runtime(calls))
        self.assertFalse(rows[0]["checks"]["call_ids_unique"])

    def test_incomplete_fields_are_detected(self):
        calls = _valid_runtime_calls()
        del calls[1]["arguments"]
        rows = evaluate.verify_code_calls(self._records(), self._runtime(calls))
        self.assertFalse(rows[0]["checks"]["all_tool_calls_recorded"])
        self.assertFalse(rows[0]["checks"]["arguments_results_complete"])

    def test_wrong_execute_outputs_fail_numeric_verification(self):
        calls = _valid_runtime_calls()
        calls[2]["outputs"] = {"unit_vector": [1.0, 0.0, 0.0], "norm": 1.0}
        calls[2]["result"]["result"]["outputs"] = calls[2]["outputs"]
        rows = evaluate.verify_code_calls(self._records(), self._runtime(calls))
        self.assertFalse(rows[0]["checks"]["execute_outputs_verified"])

    def test_a_group_is_not_applicable(self):
        records = self._records(group="A", recorded_calls=[])
        rows = evaluate.verify_code_calls(records, {})
        self.assertFalse(rows[0]["code_layer_applicable"])
        for value in rows[0]["checks"].values():
            self.assertIsNone(value)
        self.assertEqual(evaluate.summarize_verification(rows)["code_layer_runs"], 0)


class TestLayerStatistics(unittest.TestCase):
    def test_layer_view_separates_llm_and_generated_code_calls(self):
        llm_calls = [{"name": "search_skills", "arguments": {"query": "normalize"}},
                     {"name": "execute_skill", "arguments": {"skill_id": "common.math.normalize_vector"}}]
        record = _record(group="B", recorded_calls=[_execute_call()])
        record["tool_calls"] = llm_calls
        runtime = {"code_normalize__groupB__run1": {
            "returncode": 0, "tool_calls": _valid_runtime_calls(),
            "skill_calls": [_execute_call()]}}
        view = evaluate.build_code_mcp_layer_view(
            {"exp5_codegen": [record]}, runtime, {"unique_runs": 1})
        llm_layer = view["layers"]["llm_dialog"]
        code_layer = view["layers"]["generated_code"]
        self.assertEqual(llm_layer["tool_calls_total"], 2)
        self.assertEqual(llm_layer["execute_skill_calls"], 1)
        self.assertEqual(code_layer["tool_calls_total"], 4)
        self.assertEqual(code_layer["execute_skill_calls"], 1)
        self.assertEqual(code_layer["context_creates"], 1)
        self.assertEqual(code_layer["context_closes"], 1)
        self.assertEqual(code_layer["by_tool"]["execute_skill"], 1)
        self.assertEqual(len(view["calls_by_run"]), 1)


class TestSourceVersion(unittest.TestCase):
    def test_source_version_records_git_and_tree_hash(self):
        info = config.source_version()
        self.assertIn("git_commit", info)
        self.assertIn("git_worktree_dirty", info)
        self.assertIn("source_tree_hash", info)
        self.assertTrue(info["git_commit"] is None or isinstance(info["git_commit"], str))
        self.assertTrue(info["git_worktree_dirty"] is None
                        or isinstance(info["git_worktree_dirty"], bool))
        self.assertEqual(len(info["source_tree_hash"]), 64)
        self.assertGreater(info["source_tree_file_count"], 0)
        self.assertEqual(info["source_tree_hash"], config.source_version()["source_tree_hash"])

    def test_source_version_handles_missing_git(self):
        config.source_version.cache_clear()
        with mock.patch.object(config, "_git", return_value=(-1, "not a git repository")):
            info = config.source_version()
        config.source_version.cache_clear()
        self.assertIsNone(info["git_commit"])
        self.assertIsNone(info["git_worktree_dirty"])
        self.assertIn("not a git repository", info["git_error"])
        self.assertEqual(len(info["source_tree_hash"]), 64)


if __name__ == "__main__":
    unittest.main()
