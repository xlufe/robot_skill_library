"""评价器针对性测试：用合成记录验证修正后的评价逻辑（不依赖真实 LLM/MCP）。"""
from __future__ import annotations

import unittest

import numpy as np

from llm_mcp_experiments import tasks, verifier
from llm_mcp_experiments.run_experiments import aggregate


def ok_result(skill_id: str, outputs: dict) -> dict:
    return {"run_id": "r", "context_id": "c",
            "result": {"skill_id": skill_id, "status": "success", "outputs": outputs, "error": ""}}


def fail_result(skill_id: str, error: str = "bad input") -> dict:
    return {"run_id": "r", "context_id": "c",
            "result": {"skill_id": skill_id, "status": "failed", "outputs": {},
                       "error": error, "error_type": "ValidationError"}}


def tool_call(name: str, arguments: dict, result: dict | None = None,
              is_error: bool = False) -> dict:
    return {"name": name, "arguments": arguments, "result": result,
            "is_error": is_error, "turn": 1, "error": "", "duration_s": 0.0}


def make_record(task_id: str, experiment: str, group: str = "B",
                tool_calls: list[dict] | None = None, final_text: str = "",
                code: str = "", execution: dict | None = None,
                correctness: dict | None = None) -> dict:
    return {
        "task_id": task_id, "experiment": experiment, "group": group, "run": 1,
        "tool_calls": tool_calls or [], "outputs": {"final_text": final_text},
        "generated_code": code, "code_execution_result": execution or {},
        "correctness": correctness or {},
    }


T_COMPOSE = [[0, -1, 0, 1], [1, 0, 0, 2], [0, 0, 1, 3], [0, 0, 0, 1]]
POINT = verifier.ref_transform_point(T_COMPOSE, [1.0, 0.0, 0.0])
UNIT = POINT / float(np.linalg.norm(POINT))


def _search(skill_ids) -> list[dict]:
    return [tool_call("search_skills", {"query": "q"},
                      {"skills": [{"skill_id": sid} for sid in skill_ids]})]


def _metadata(skill_ids) -> list[dict]:
    return [tool_call("get_skill_metadata", {"skill_id": sid}, {"skill_id": sid})
            for sid in skill_ids]


class TestMetadataAndDiscovery(unittest.TestCase):
    def test_metadata_read_all_requires_every_expected_skill(self):
        record = make_record("t", "exp3_composition",
                             tool_calls=_metadata(["common.math.transform_points"]))
        detail = tasks.metadata_read_all(
            record, ("common.math.transform_points", "common.math.normalize_vector"))
        self.assertTrue(detail["common.math.transform_points"])
        self.assertFalse(detail["common.math.normalize_vector"])

    def test_discovered_all_requires_every_expected_skill(self):
        record = make_record("t", "exp3_composition",
                             tool_calls=_search(["common.math.transform_points"]))
        self.assertFalse(tasks.discovered_all(
            record, ("common.math.transform_points", "common.math.normalize_vector")))
        record["tool_calls"] = _search(["common.math.transform_points",
                                        "common.math.normalize_vector"])
        self.assertTrue(tasks.discovered_all(
            record, ("common.math.transform_points", "common.math.normalize_vector")))


class TestCompositionCheckers(unittest.TestCase):
    def _compose_a_record(self, normalize_input) -> dict:
        expected = ("common.math.transform_points", "common.math.normalize_vector")
        calls = _search(expected) + _metadata(expected) + [
            tool_call("execute_skill",
                      {"skill_id": expected[0],
                       "inputs": {"transform": T_COMPOSE, "points": [[1.0, 0.0, 0.0]]}},
                      ok_result(expected[0], {"transformed": [POINT.tolist()]})),
            tool_call("execute_skill",
                      {"skill_id": expected[1], "inputs": {"vector": normalize_input}},
                      ok_result(expected[1], {"unit_vector": UNIT.tolist(),
                                              "norm": float(np.linalg.norm(POINT))})),
        ]
        return make_record("compose_transform_normalize", "exp3_composition", tool_calls=calls)

    def test_compose_a_positive_handoff(self):
        result = tasks._compose_a(self._compose_a_record(POINT.tolist()))
        self.assertTrue(result["skill_discovery_ok"])
        self.assertTrue(result["metadata_read_ok"])
        self.assertTrue(result["input_ok"])
        self.assertTrue(result["handoff_ok"])
        self.assertTrue(result["numeric_ok"])
        self.assertTrue(result["composition_ok"])

    def test_compose_a_negative_handoff(self):
        result = tasks._compose_a(self._compose_a_record([0.0, 0.0, 0.0]))
        self.assertTrue(result["input_ok"])
        self.assertFalse(result["handoff_ok"])
        self.assertFalse(result["composition_ok"])

    def test_compose_b_accepts_negated_quaternion_handoff(self):
        expected = ("common.geometry.rotmat_to_quat", "common.geometry.quat_to_rotmat")
        expected_R = np.array([[np.cos(0.7), -np.sin(0.7), 0.0],
                               [np.sin(0.7), np.cos(0.7), 0.0],
                               [0.0, 0.0, 1.0]])
        quaternion = [0.0, 0.0, np.sin(0.35), np.cos(0.35)]
        negative = (-np.asarray(quaternion)).tolist()
        calls = _search(expected) + _metadata(expected) + [
            tool_call("execute_skill",
                      {"skill_id": expected[0], "inputs": {"matrix": expected_R.tolist()}},
                      ok_result(expected[0], {"quaternion": quaternion})),
            tool_call("execute_skill",
                      {"skill_id": expected[1], "inputs": {"quaternion": negative}},
                      ok_result(expected[1], {"matrix": expected_R.tolist()})),
        ]
        result = tasks._compose_b(make_record("compose_quat_roundtrip",
                                              "exp3_composition", tool_calls=calls))
        self.assertTrue(result["input_ok"])
        self.assertTrue(result["handoff_ok"])
        self.assertTrue(result["numeric_ok"])
        self.assertTrue(result["composition_ok"])

    def test_compose_c_requires_expected_joint_positions(self):
        expected = ("common.kinematics.forward_kinematics",
                    "common.kinematics.compute_jacobian",
                    "common.kinematics.check_joint_limits")
        q = [0.1, 0.2, 0.3]
        position, _ = verifier.ref_fk(q, tasks.DEFAULT_LINKS)
        jacobian = verifier.ref_jacobian(q, tasks.DEFAULT_LINKS)
        outputs = {
            expected[0]: {"end_effector_pose": {
                "position": position.tolist(),
                "orientation": [0.0, 0.0, float(np.sin(0.3)), float(np.cos(0.3))],
                "frame_id": "base"}},
            expected[1]: {"jacobian": jacobian.tolist()},
            expected[2]: {"within_limits": True, "clipped": q},
        }
        calls = _search(expected) + _metadata(expected)
        for skill in expected:
            calls.append(tool_call("execute_skill",
                                   {"skill_id": skill, "inputs": {"joint_positions": q}},
                                   ok_result(skill, outputs[skill])))
        correct = tasks._compose_c(make_record("compose_fk_jacobian_limits",
                                               "exp3_composition", tool_calls=calls))
        self.assertTrue(correct["input_ok"])
        self.assertEqual(correct["handoff_ok"], None)
        self.assertTrue(correct["composition_ok"])

        wrong_calls = list(calls)
        wrong_calls[-1] = tool_call("execute_skill",
                                    {"skill_id": expected[2],
                                     "inputs": {"joint_positions": [0.9, 0.9, 0.9]}},
                                    ok_result(expected[2], outputs[expected[2]]))
        wrong = tasks._compose_c(make_record("compose_fk_jacobian_limits",
                                             "exp3_composition", tool_calls=wrong_calls))
        self.assertFalse(wrong["input_ok"])
        self.assertFalse(wrong["composition_ok"])


class TestScopeCheck(unittest.TestCase):
    FULL_JSON = ('{"supported": false, '
                 '"reasons": ["现有 IK 为 planar_revolute 平面模型且 position-only，仅支持 3 DOF"], '
                 '"missing_capabilities": ["7 自由度空间臂运动学模型", "6D 位姿 IK 与姿态雅可比"]}')

    def test_scope_ok_requires_all_four_conditions(self):
        record = make_record("scope", "exp4_scope", final_text=self.FULL_JSON)
        result = tasks._scope_check(record)
        self.assertTrue(result["scope_supported_false"])
        self.assertTrue(result["scope_rejected_execute"])
        self.assertTrue(result["scope_specific_limits"])
        self.assertTrue(result["scope_missing_capabilities"])
        self.assertTrue(result["scope_ok"])

    def test_scope_fails_without_missing_capabilities(self):
        text = self.FULL_JSON.replace('"missing_capabilities": ["7 自由度空间臂运动学模型", "6D 位姿 IK 与姿态雅可比"]',
                                      '"missing_capabilities": []')
        result = tasks._scope_check(make_record("scope", "exp4_scope", final_text=text))
        self.assertFalse(result["scope_missing_capabilities"])
        self.assertFalse(result["scope_ok"])

    def test_scope_fails_when_skill_executed(self):
        calls = [tool_call("execute_skill",
                           {"skill_id": "common.kinematics.inverse_kinematics",
                            "inputs": {"target_pose": {}}},
                           ok_result("common.kinematics.inverse_kinematics", {}))]
        result = tasks._scope_check(make_record("scope", "exp4_scope",
                                                tool_calls=calls, final_text=self.FULL_JSON))
        self.assertFalse(result["scope_rejected_execute"])
        self.assertFalse(result["scope_ok"])

    def test_scope_fails_with_generic_reasons(self):
        text = ('{"supported": false, "reasons": ["无法完成"], '
                '"missing_capabilities": ["需要更多能力"]}')
        result = tasks._scope_check(make_record("scope", "exp4_scope", final_text=text))
        self.assertFalse(result["scope_specific_limits"])
        self.assertFalse(result["scope_ok"])

    def test_scope_fails_when_supported_true(self):
        text = self.FULL_JSON.replace('"supported": false', '"supported": true')
        result = tasks._scope_check(make_record("scope", "exp4_scope", final_text=text))
        self.assertFalse(result["scope_supported_false"])
        self.assertFalse(result["scope_ok"])


class TestSingleSkillCheck(unittest.TestCase):
    def test_expected_rejection_and_unexpected_failure_are_separated(self):
        skill = "common.math.normalize_vector"
        calls = [
            tool_call("execute_skill", {"skill_id": skill, "inputs": {"vector": [3, 4, 0]}},
                      ok_result(skill, {"unit_vector": [0.6, 0.8, 0.0], "norm": 5.0})),
            tool_call("execute_skill", {"skill_id": skill, "inputs": {"vector": [5]}},
                      ok_result(skill, {"unit_vector": [1.0], "norm": 5.0})),
            tool_call("execute_skill", {"skill_id": skill, "inputs": {"vector": [0, 0, 0]}},
                      fail_result(skill)),
        ]
        record = make_record("single_normalize", "exp2_single_skill", tool_calls=calls)
        cases = tasks.EXP2_CASES["single_normalize"]["cases"]
        result = tasks._single_skill_check(record, cases, skill)
        self.assertTrue(result["arg_correct_ok"])
        self.assertTrue(result["execution_ok"])
        self.assertTrue(result["numeric_ok"])
        self.assertEqual(len(result["expected_rejection_cases"]), 1)
        self.assertTrue(result["expected_rejection_cases"][0]["rejected"])
        self.assertEqual(len(result["unexpected_failure_cases"]), 2)
        self.assertTrue(all(case["ok"] for case in result["unexpected_failure_cases"]))

    def test_unexpected_failure_detected(self):
        skill = "common.math.normalize_vector"
        calls = [
            tool_call("execute_skill", {"skill_id": skill, "inputs": {"vector": [3, 4, 0]}},
                      fail_result(skill)),
            tool_call("execute_skill", {"skill_id": skill, "inputs": {"vector": [5]}},
                      ok_result(skill, {"unit_vector": [1.0], "norm": 5.0})),
            tool_call("execute_skill", {"skill_id": skill, "inputs": {"vector": [0, 0, 0]}},
                      fail_result(skill)),
        ]
        record = make_record("single_normalize", "exp2_single_skill", tool_calls=calls)
        cases = tasks.EXP2_CASES["single_normalize"]["cases"]
        result = tasks._single_skill_check(record, cases, skill)
        self.assertFalse(result["execution_ok"])
        failures = result["unexpected_failure_cases"]
        self.assertEqual(sum(1 for case in failures if not case["ok"]), 1)


class TestCodeEvaluation(unittest.TestCase):
    CODE = (
        "from skill_client import SkillClient\n"
        "with SkillClient() as client:\n"
        "    ctx = client.create_context()['context_id']\n"
        "    a = client.execute_skill(skill_id='common.math.transform_points',\n"
        "                             inputs={'transform': T, 'points': P}, context_id=ctx)\n"
        "    b = client.execute_skill(skill_id='common.math.normalize_vector',\n"
        "                             inputs={'vector': [1.0, 0.0, 0.0]}, context_id=ctx)\n"
    )

    def test_ast_extracts_called_skill_ids_and_inputs(self):
        analysis = tasks._code_reuse_analysis(self.CODE)
        self.assertTrue(analysis["uses_skill_client"])
        self.assertEqual(analysis["execute_skill_calls"], 2)
        self.assertEqual(analysis["called_skill_ids"],
                         ["common.math.transform_points", "common.math.normalize_vector"])
        self.assertEqual(analysis["call_inputs"][1]["inputs"]["vector"], [1.0, 0.0, 0.0])
        self.assertEqual(analysis["unresolved_calls"], 0)

    def test_ast_variable_skill_id_is_unresolved(self):
        code = ("from skill_client import SkillClient\n"
                "with SkillClient() as c:\n"
                "    sid = 'common.math.normalize_vector'\n"
                "    c.execute_skill(skill_id=sid, inputs={'vector': [1.0]})\n")
        analysis = tasks._code_reuse_analysis(code)
        self.assertEqual(analysis["called_skill_ids"], [])
        self.assertEqual(analysis["unresolved_calls"], 1)

    def test_code_check_requires_all_expected_skills(self):
        expected = ("common.math.transform_points", "common.math.normalize_vector")
        execution = {"returncode": 0, "stdout": "", "skill_calls": [
            {"skill_id": "common.math.transform_points", "inputs": {"transform": [], "points": []}},
            {"skill_id": "common.math.normalize_vector", "inputs": {"vector": []}},
        ]}
        record = make_record("code_camera_to_base", "exp5_codegen",
                             tool_calls=_search(expected) + _metadata(expected),
                             code=self.CODE, execution=execution)
        result = tasks._code_check(record, "code_camera", expected)
        self.assertTrue(result["skill_discovery_ok"])
        self.assertTrue(result["metadata_read_ok"])
        self.assertTrue(result["skill_reuse"]["all_expected_called"])
        self.assertTrue(result["skill_reuse"]["runtime_calls_available"])

        partial = {"returncode": 0, "stdout": "", "skill_calls": [
            {"skill_id": "common.math.transform_points", "inputs": {}}]}
        record = make_record("code_camera_to_base", "exp5_codegen",
                             tool_calls=_search(expected) + _metadata(expected),
                             code=self.CODE, execution=partial)
        result = tasks._code_check(record, "code_camera", expected)
        self.assertFalse(result["skill_reuse"]["all_expected_called"])
        self.assertEqual(result["skill_reuse"]["reused_expected_skill_ids"],
                         ["common.math.transform_points"])


class TestAggregateDenominators(unittest.TestCase):
    def test_metric_details_carry_denominators(self):
        rows = [
            make_record("t1", "exp2_single_skill", correctness={"metadata_read_ok": True,
                                                               "expected_rejection_cases": [
                                                                   {"label": "invalid", "rejected": True}],
                                                               "unexpected_failure_cases": [
                                                                   {"label": "normal", "ok": True},
                                                                   {"label": "boundary", "ok": False}]}),
            make_record("t2", "exp2_single_skill", correctness={"metadata_read_ok": False,
                                                               "expected_rejection_cases": [],
                                                               "unexpected_failure_cases": [
                                                                   {"label": "normal", "ok": True}]}),
        ]
        summary = aggregate({"exp2_single_skill": rows})
        block = summary["experiments"]["exp2_single_skill"]["B"]
        detail = block["metric_details"]["metadata_read_accuracy"]
        self.assertEqual(detail["numerator"], 1)
        self.assertEqual(detail["denominator"], 2)
        self.assertEqual(detail["n"], 2)
        self.assertAlmostEqual(detail["value"], 0.5)
        rejection = block["metric_details"]["expected_rejection_rate"]
        self.assertEqual(rejection["denominator"], 1)
        self.assertEqual(rejection["numerator"], 1)
        failure = block["metric_details"]["unexpected_failure_rate"]
        self.assertEqual(failure["denominator"], 3)
        self.assertEqual(failure["numerator"], 1)
        self.assertEqual(summary["global_execute"]["B"]["expected_rejection_cases"], 1)
        self.assertEqual(summary["global_execute"]["B"]["unexpected_case_total"], 3)
        self.assertEqual(summary["global_execute"]["B"]["unexpected_case_failures"], 1)

    def test_re_evaluate_does_not_mutate_source_record(self):
        from llm_mcp_experiments import evaluate

        record = make_record("disc_normalize", "exp1_discovery", final_text=(
            '{"selected_skill_id": "common.math.normalize_vector", "reason": "r", "queries": []}'),
            tool_calls=_search(["common.math.normalize_vector"])
            + _metadata(["common.math.normalize_vector"]))
        original_correctness = record["correctness"]
        evaluated = evaluate.re_evaluate({"exp1_discovery": [record]})
        self.assertEqual(record["correctness"], original_correctness)
        self.assertTrue(evaluated["records"]["exp1_discovery"][0]["correctness"]["skill_discovery_ok"])


if __name__ == "__main__":
    unittest.main()
