"""Astra 1226 IK timeout reproduction, additive diagnostics & contract compatibility tests."""
from __future__ import annotations

import copy
import json
import math
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from common.kinematics import core_3d, forward_kinematics_3d
from common.kinematics.core_3d import inverse_kinematics_3d_with_report
from common.kinematics.skills_3d import IK_OUTPUTS
from core import Pose, ValidationError
from robot_skill_mcp import catalog
from robot_skill_mcp.codec import decode
from robot_skill_mcp.service import SkillService
from scripts.astra_1226_ik_replay import verify_candidates_independent_fk

FIXTURE_PATH = REPO_ROOT / "tests" / "fixtures" / "astra_1226_170609" / "ik_28_calls.json"


class ManualClock:
    def __init__(self, start: float = 0.0) -> None:
        self.value = float(start)

    def __call__(self) -> float:
        return self.value

    def advance(self, dt: float) -> None:
        self.value += float(dt)


def _load_fixture() -> dict:
    return json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))


class TestAstra1226IKTimeoutAndDiagnostics(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.fixture = _load_fixture()
        cls.models = cls.fixture["robot_models"]
        cls.calls_by_seq = {int(c["seq"]): c for c in cls.fixture["calls"]}

    def test_01_fixture_integrity_and_completeness(self) -> None:
        f = self.fixture
        self.assertEqual(f["task_fingerprint"], "a84a8123bff02946")
        self.assertEqual(f["task_seed"], 42)
        self.assertEqual(f["solver_random_seed"], 7)
        self.assertEqual(f["total_mcp_calls"], 50)
        self.assertEqual(f["total_ik_calls"], 28)
        self.assertEqual(f["historical_converged"], 26)
        self.assertEqual(f["historical_timeout"], 2)
        self.assertEqual(f["unique_model_count"], 5)
        self.assertEqual(f["audit"], {"truncated_count": 0, "redacted_count": 0, "unreplayable_count": 0})
        for call in f["calls"]:
            self.assertEqual(call["pose_convention"]["frame_id"], "base")
            self.assertEqual(call["pose_convention"]["position_unit"], "m")
            self.assertEqual(call["pose_convention"]["orientation_convention"], "xyzw_unit_quaternion")
            self.assertEqual(len(call["joint_names"]), 9)
            self.assertEqual(call["joint_units"], ["m"] + ["rad"] * 8)
            self.assertTrue(call["input_completeness"]["replayable"])

    def test_02_converged_fixture_calls_and_independent_fk_verification(self) -> None:
        service = SkillService(execution_mode="offline")
        cid = service.create_context()["context_id"]
        try:
            for seq in (62, 75, 97, 140, 172):
                call = self.calls_by_seq[seq]
                model_dict = self.models[call["model_id"]]
                inputs = copy.deepcopy(call["inputs"])
                inputs["robot_model"] = copy.deepcopy(model_dict)
                resp = service.execute_skill("common.kinematics.inverse_kinematics_3d", inputs, cid)
                inner = resp["result"]
                outputs = inner["outputs"]
                diag = resp["diagnostics"]
                ik_diag = diag["ik_diagnostics"]

                self.assertEqual(inner["status"], "success", f"seq {seq} MCP failed")
                self.assertIsNone(resp["error"])
                self.assertEqual(outputs["status"], "CONVERGED", f"seq {seq} status")
                self.assertTrue(outputs["converged"])
                self.assertIsNotNone(outputs["joint_positions"])
                self.assertIsNotNone(outputs["position_error_m"])
                self.assertIsNotNone(outputs["orientation_error_rad"])
                self.assertTrue(ik_diag["executable_solution_available"])
                self.assertIsNone(ik_diag["missing_residual_reason"])
                self.assertFalse(ik_diag["best_attempt_diagnostic_only"])
                self.assertEqual(ik_diag["iterations_meaning"], "selected_solution_seed_iteration")
                self.assertEqual(ik_diag["solver_random_seed"], 7)

                fk_ver = verify_candidates_independent_fk(model_dict, call["inputs"], outputs)
                self.assertTrue(fk_ver["verified"], f"seq {seq} FK failures: {fk_ver['failures']}")
                self.assertEqual(fk_ver["candidates_checked"], 1 + len(outputs["alternatives"]))
                self.assertEqual(fk_ver["max_fixed_drift"], 0.0)
                self.assertTrue(fk_ver["all_within_limits"])
        finally:
            service.close_context(cid)

    def test_03_infeasible_fixed_pitch_never_forges_solution_and_explains_null_residuals(self) -> None:
        call64 = self.calls_by_seq[64]
        model_dict = self.models[call64["model_id"]]
        service = SkillService(execution_mode="offline")
        cid = service.create_context()["context_id"]
        try:
            # A. Ultra-short wall budget triggers TIMEOUT via real offline MCP
            short_inputs = copy.deepcopy(call64["inputs"])
            short_inputs["robot_model"] = copy.deepcopy(model_dict)
            short_inputs["timeout_s"] = 0.05
            resp_to = service.execute_skill("common.kinematics.inverse_kinematics_3d", short_inputs, cid)
            out_to = resp_to["result"]["outputs"]
            diag_to = resp_to["diagnostics"]
            ik_diag_to = diag_to["ik_diagnostics"]

            self.assertEqual(resp_to["result"]["status"], "success")
            self.assertIsNone(resp_to["error"])
            self.assertEqual(out_to["status"], "TIMEOUT")
            self.assertFalse(out_to["converged"])
            self.assertIsNone(out_to["joint_positions"])
            self.assertIsNone(out_to["position_error_m"])
            self.assertIsNone(out_to["orientation_error_rad"])
            self.assertTrue(out_to["budget_exhausted"])
            self.assertEqual(diag_to["status_layers"]["mcp_call_succeeded"], True)
            self.assertEqual(diag_to["status_layers"]["numerical_converged"], False)
            self.assertEqual(diag_to["status_layers"]["execution_authorized"], False)
            self.assertFalse(ik_diag_to["executable_solution_available"])
            self.assertEqual(ik_diag_to["missing_residual_reason"], "timeout_no_converged_solution")

            # B. Exhausting seeds under fixed_joints without timeout -> MAX_ITERATIONS (infeasible)
            nofx_inputs = copy.deepcopy(call64["inputs"])
            nofx_inputs["robot_model"] = copy.deepcopy(model_dict)
            nofx_inputs["random_starts"] = 0
            nofx_inputs["max_iterations"] = 30
            nofx_inputs["timeout_s"] = None
            resp_inf = service.execute_skill("common.kinematics.inverse_kinematics_3d", nofx_inputs, cid)
            out_inf = resp_inf["result"]["outputs"]
            ik_diag_inf = resp_inf["diagnostics"]["ik_diagnostics"]

            self.assertEqual(resp_inf["result"]["status"], "success")
            self.assertIsNone(resp_inf["error"])
            self.assertEqual(out_inf["status"], "MAX_ITERATIONS")
            self.assertFalse(out_inf["converged"])
            self.assertIsNone(out_inf["joint_positions"])
            self.assertIsNone(out_inf["position_error_m"])
            self.assertIsNone(out_inf["orientation_error_rad"])
            self.assertIsNotNone(out_inf["best_attempt_joint_positions"])
            self.assertGreater(out_inf["best_attempt_position_error_m"], 0.002)
            self.assertTrue(ik_diag_inf["best_attempt_diagnostic_only"])
            self.assertEqual(ik_diag_inf["iterations_meaning"], "selected_best_attempt_seed_iteration")
            self.assertEqual(ik_diag_inf["missing_residual_reason"], "no_converged_solution_under_constraints")
            self.assertEqual(resp_inf["diagnostics"]["ik_constraints"]["failure_reason"], "no_solution_under_constraints")
        finally:
            service.close_context(cid)

    def test_04_deterministic_clock_ultra_short_budget_timeout(self) -> None:
        call64 = self.calls_by_seq[64]
        model = decode(self.models[call64["model_id"]], "RobotModel")
        tp = decode(call64["inputs"]["target_pose"], "Pose")
        clock = ManualClock(0.0)
        original_fk = core_3d._fk_internal

        def slow_fk(q, robot_model):
            clock.advance(0.1)
            return original_fk(q, robot_model)

        with patch("common.kinematics.core_3d._fk_internal", side_effect=slow_fk):
            res, rep = inverse_kinematics_3d_with_report(
                tp,
                model,
                mode="full_pose",
                position_tolerance=0.002,
                orientation_tolerance=0.02,
                fixed_joints={"idx02_body_joint2": 0.542735},
                random_starts=3,
                max_iterations=10,
                timeout_s=0.05,
                _clock=clock,
            )
        self.assertEqual(res["status"], "TIMEOUT")
        self.assertFalse(res["converged"])
        self.assertIsNone(res["joint_positions"])
        self.assertIsNone(res["position_error_m"])
        self.assertTrue(res["budget_exhausted"])
        self.assertEqual(rep["seeds_planned"], 4)
        self.assertEqual(rep["seeds_started"], 1)
        self.assertEqual(rep["missing_residual_reason"], "timeout_no_converged_solution")
        self.assertEqual(rep["converged_candidates_preserved"], 0)

    def test_05_deterministic_clock_budget_exhausted_after_first_valid_solution_preserved(self) -> None:
        call62 = self.calls_by_seq[62]
        model = decode(self.models[call62["model_id"]], "RobotModel")
        tp = decode(call62["inputs"]["target_pose"], "Pose")
        seed_q = decode(call62["inputs"]["seed_q"], "np.ndarray")

        # Baseline with seed_q converges quickly on constrained model with fixed lift joint
        fixed = {"idx01_body_joint1": float(seed_q[0])}
        clock = ManualClock(0.0)
        original_fk = core_3d._fk_internal
        baseline_res, _ = inverse_kinematics_3d_with_report(
            tp, model, mode="full_pose", position_tolerance=0.002, orientation_tolerance=0.02,
            fixed_joints=fixed, seed_q=seed_q, random_starts=0, max_iterations=100, timeout_s=None,
        )
        self.assertEqual(baseline_res["status"], "CONVERGED")

        # Run with random_starts=4 and expire deadline AFTER the initial seeds finish at least 1 valid solution
        fk_calls = {"n": 0}
        def slow_later_fk(q, robot_model):
            fk_calls["n"] += 1
            if fk_calls["n"] >= 60:
                clock.advance(0.1)
            else:
                clock.advance(0.001)
            return original_fk(q, robot_model)

        with patch("common.kinematics.core_3d._fk_internal", side_effect=slow_later_fk):
            res, rep = inverse_kinematics_3d_with_report(
                tp, model, mode="full_pose", position_tolerance=0.002, orientation_tolerance=0.02,
                fixed_joints=fixed, seed_q=seed_q, random_starts=4, max_iterations=100,
                timeout_s=0.35, _clock=clock,
            )
        self.assertEqual(res["status"], "CONVERGED")
        self.assertTrue(res["converged"])
        self.assertTrue(res["budget_exhausted"], "Expected budget exhaustion during later random starts")
        self.assertGreaterEqual(res["candidate_count"], 1)
        self.assertEqual(rep["converged_candidates_preserved"], res["candidate_count"])
        self.assertIsNone(rep["missing_residual_reason"])
        self.assertFalse(rep["best_attempt_diagnostic_only"])
        fk_ver = verify_candidates_independent_fk(
            self.models[call62["model_id"]],
            {**call62["inputs"], "fixed_joints": fixed},
            res,
        )
        self.assertTrue(fk_ver["verified"], fk_ver["failures"])

    def test_06_deterministic_clock_multistage_budget_exhaustion(self) -> None:
        call64 = self.calls_by_seq[64]
        model = decode(self.models[call64["model_id"]], "RobotModel")
        tp = decode(call64["inputs"]["target_pose"], "Pose")
        clock = ManualClock(0.0)
        original_fk = core_3d._fk_internal

        def ticking_fk(q, robot_model):
            clock.advance(0.05)
            return original_fk(q, robot_model)

        with patch("common.kinematics.core_3d._fk_internal", side_effect=ticking_fk):
            res, rep = inverse_kinematics_3d_with_report(
                tp, model, mode="full_pose", position_tolerance=0.002, orientation_tolerance=0.02,
                constraint_stages=[
                    {"name": "stage1_fixed_pitch", "fixed_joints": {"idx02_body_joint2": 0.542735}, "random_starts": 0, "max_iterations": 5, "timeout_s": 0.1},
                    {"name": "stage2_unreached", "fixed_joints": {"idx01_body_joint1": 0.16996}, "random_starts": 0, "max_iterations": 5, "timeout_s": 0.5},
                ],
                timeout_s=0.1,
                _clock=clock,
            )
        self.assertEqual(res["status"], "TIMEOUT")
        self.assertTrue(res["budget_exhausted"])
        self.assertEqual(len(rep["stages_attempted"]), 2)
        self.assertEqual(rep["stages_attempted"][0]["name"], "stage1_fixed_pitch")
        self.assertEqual(rep["stages_attempted"][1]["name"], "stage2_unreached")
        self.assertEqual(rep["stages_attempted"][1]["status"], "TIMEOUT")
        self.assertEqual(rep["stages_attempted"][1]["seeds_started"], 0)

    def test_07_multi_start_multi_candidate_fixed_joints_and_dedup(self) -> None:
        call62 = self.calls_by_seq[62]
        model_dict = self.models[call62["model_id"]]
        seed_q = call62["inputs"]["seed_q"]
        fixed = {"idx01_body_joint1": float(seed_q[0])}
        inputs = copy.deepcopy(call62["inputs"])
        inputs["robot_model"] = copy.deepcopy(model_dict)
        inputs["fixed_joints"] = fixed
        inputs["include_alternatives"] = True
        inputs["max_solutions"] = 10
        inputs["random_starts"] = 8

        service = SkillService(execution_mode="offline")
        cid = service.create_context()["context_id"]
        try:
            resp = service.execute_skill("common.kinematics.inverse_kinematics_3d", inputs, cid)
            outputs = resp["result"]["outputs"]
            self.assertEqual(outputs["status"], "CONVERGED")
            self.assertGreaterEqual(outputs["candidate_count"], 1 + len(outputs["alternatives"]))
            self.assertLessEqual(len(outputs["alternatives"]), 10)
            fk_ver = verify_candidates_independent_fk(model_dict, inputs, outputs)
            self.assertTrue(fk_ver["verified"], fk_ver["failures"])
            self.assertEqual(fk_ver["max_fixed_drift"], 0.0)
        finally:
            service.close_context(cid)

    def test_08_serialization_size_cap_and_old_client_compatibility(self) -> None:
        service = SkillService(execution_mode="offline")
        meta = service.registry.get("common.kinematics.inverse_kinematics_3d").metadata
        self.assertEqual(len(catalog.parameters(meta)), 17)
        self.assertEqual(len(meta.outputs), 31)

        cid = service.create_context()["context_id"]
        try:
            # Test both converged multi-alternative call (seq 62) and timeout call (seq 64 with short timeout)
            for seq, timeout_override in ((62, 8.0), (64, 0.05)):
                call = self.calls_by_seq[seq]
                inputs = copy.deepcopy(call["inputs"])
                inputs["robot_model"] = copy.deepcopy(self.models[call["model_id"]])
                inputs["timeout_s"] = timeout_override
                resp = service.execute_skill("common.kinematics.inverse_kinematics_3d", inputs, cid)
                blob = json.dumps(resp, ensure_ascii=False)
                self.assertLessEqual(len(blob), 11500, f"seq {seq} exceeded 11500 chars: {len(blob)}")

                outputs = resp["result"]["outputs"]
                self.assertEqual(set(outputs.keys()), set(IK_OUTPUTS.keys()))
                self.assertEqual(len(outputs), 31)

                # Simulate old client reading only V9.2 fields without looking at diagnostics
                legacy_ok = bool(resp["result"]["status"] == "success" and outputs["converged"] and outputs["joint_positions"] is not None)
                if seq == 62:
                    self.assertTrue(legacy_ok)
                else:
                    self.assertFalse(legacy_ok)
                    self.assertEqual(outputs["status"], "TIMEOUT")
                    self.assertIsNone(outputs["position_error_m"])
                    self.assertIsNone(outputs["orientation_error_rad"])
        finally:
            service.close_context(cid)

    def test_09_mcp_failure_vs_ik_non_convergence_separation(self) -> None:
        call62 = self.calls_by_seq[62]
        service = SkillService(execution_mode="offline")
        cid = service.create_context()["context_id"]
        try:
            bad_inputs = copy.deepcopy(call62["inputs"])
            bad_inputs["robot_model"] = copy.deepcopy(self.models[call62["model_id"]])
            del bad_inputs["target_pose"]["frame_id"]
            resp = service.execute_skill("common.kinematics.inverse_kinematics_3d", bad_inputs, cid)
            self.assertEqual(resp["result"]["status"], "failed")
            self.assertIsNotNone(resp["error"])
            diag = resp["diagnostics"]
            self.assertFalse(diag["status_layers"]["mcp_call_succeeded"])
            self.assertEqual(diag["status_layers"]["numerical_converged"], False)
            self.assertEqual(diag["outcome_category"], "input_error")
            self.assertFalse(diag["ik_diagnostics"]["executable_solution_available"])
            self.assertEqual(diag["ik_diagnostics"]["missing_residual_reason"], "mcp_call_failed:input_error")
        finally:
            service.close_context(cid)

    def test_10_metadata_quaternion_weights_mode_and_pose_hint_clarity(self) -> None:
        service = SkillService(execution_mode="offline")
        for sid in ("common.kinematics.forward_kinematics_3d", "common.kinematics.inverse_kinematics_3d"):
            compact = service.get_skill_metadata(sid, mode="compact")
            full = service.get_skill_metadata(sid, mode="full")
            self.assertLessEqual(len(json.dumps(compact, ensure_ascii=False)), 16000)

            for meta_payload in (compact, full):
                wire = meta_payload.get("wire_schemas") or {}
                self.assertIn("Pose", wire)
                self.assertIn("JointModel", wire)
                self.assertIn("[x, y, z, w]", wire["Pose"]["orientation_format"])
                self.assertIn("[x, y, z, w]", wire["JointModel"]["origin_quaternion_format"])
                self.assertEqual(wire["JointModel"]["base_frame_default"], "base")

            rm_sem = compact["inputs"]["robot_model"]["semantic"]
            self.assertIn("origin_quaternion", rm_sem)
            self.assertIn("[x, y, z, w]", rm_sem)
            self.assertIn("base_frame", rm_sem)

        ik_compact = service.get_skill_metadata("common.kinematics.inverse_kinematics_3d", mode="compact")
        self.assertEqual(ik_compact["inputs"]["mode"]["default"], "position")
        self.assertIn("full_pose", ik_compact["inputs"]["mode"]["semantic"])
        rank_desc = ik_compact["extensions"]["optional_inputs"]["candidate_ranking"]["description"]
        for weight_key in ("priority_displacement", "continuity", "limit_margin", "pose_error"):
            self.assertIn(weight_key, rank_desc)

        with self.assertRaises(ValidationError) as ctx:
            decode({"position": [0.0, 0.0, 0.0], "quaternion_xyzw": [0.0, 0.0, 0.0, 1.0], "frame_id": "base"}, "Pose")
        self.assertIn("orientation", ctx.exception.details.get("hint", ""))
        self.assertIn("[x, y, z, w]", ctx.exception.details.get("hint", ""))


if __name__ == "__main__":
    unittest.main()
