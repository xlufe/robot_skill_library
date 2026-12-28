"""End-to-end tests for IK scope audit, offline MCP search, failure semantics,
pure-computation caching, and independent replay statistics.

Covers every acceptance item from the RobotSkillLibrary rectification spec:
- Historical exp_lib_1 fixture counts & FK back-substitution for all 25 IK calls
- Reachable / unreachable / non-converged targets & 5-layer status separation
- Boundary joints & no silent clipping falsely claiming CONVERGED
- Wrong dimensions, named joint-order mismatch, and bare-vector order limitation
- Missing coordinate frames (target_pose.frame_id and robot_model.base_frame)
- Unmodeled left-arm joints (idx26_arm_l_joint6) & whole-body dynamic safety = not_evaluated
- Offline control capability boundary (execution.move_to_joints)
- Safety-stop reset queries (no false check_joint_limits/reset hits, no new unlock API)
- Normal joint-limit queries & "move joints execution" (no remove_outliers mismatch)
- Compact metadata completeness & backward compatibility
- All 6 failure/outcome categories (unknown_skill, input_error, unreachable,
  not_converged, offline_unsupported, backend_error)
- Per-context deterministic pure-computation caching boundaries
- Independent replay statistics stratified by tool and skill_id
"""
from __future__ import annotations

import copy
import json
import unittest
from pathlib import Path

import numpy as np

from common.kinematics.core_3d import _quaternion_error, forward_kinematics_3d
from core import JointModel, JointType, Pose, RobotAdapterError, RobotModel
from robot_skill_mcp.backends import build_mock_backend
from robot_skill_mcp.codec import decode, encode
from robot_skill_mcp.replay import (
    compare_before_after,
    expand_call_arguments,
    load_fixture,
    replay_fixture,
    summarize_historical_baseline,
)
from robot_skill_mcp.service import Backend, SkillService

FIXTURE_PATH = Path(__file__).resolve().parents[1] / "fixtures" / "exp_lib_1_mcp_replay.json"
IK_3D = "common.kinematics.inverse_kinematics_3d"


def _make_limited_1dof_model() -> RobotModel:
    """1-DOF revolute chain with narrow limits [-0.3, 0.3] rad and 1.0 m link."""
    joint = JointModel(
        name="j1",
        joint_type=JointType.REVOLUTE,
        axis=np.array([0.0, 0.0, 1.0]),
        origin_position=np.array([0.0, 0.0, 0.0]),
        origin_quaternion=np.array([0.0, 0.0, 0.0, 1.0]),
        lower=-0.3,
        upper=0.3,
        home=0.0,
    )
    offset = np.eye(4)
    offset[0, 3] = 1.0
    return RobotModel(
        name="limited_1dof",
        dof=1,
        joint_names=("j1",),
        joint_lower=np.array([-0.3]),
        joint_upper=np.array([0.3]),
        link_lengths=np.array([]),
        home_configuration=np.array([0.0]),
        kinematics_type="serial_chain",
        joints=(joint,),
        end_effector_offset=offset,
        base_frame="base",
        end_effector_frame="ee",
    )


class TestHistoricalFixtureAndFKAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = load_fixture(FIXTURE_PATH)

    def test_historical_call_counts_match_trace_facts(self):
        summary = self.fixture["summary_counts"]
        self.assertEqual(summary["total_mcp_calls"], 72)
        self.assertEqual(summary["by_tool"], {
            "execute_skill": 25,
            "search_skills": 28,
            "list_skills": 13,
            "get_skill_metadata": 5,
            "create_context": 1,
        })
        self.assertEqual(summary["execute_skill_by_skill_id"], {IK_3D: 25})
        self.assertEqual(summary["unique_ik_requests"], 13)
        self.assertEqual(summary["duplicate_ik_requests"], 12)

        # execution.move_to_joints and decision.decide_recovery_action were metadata-only
        meta_ids = [
            c["arguments"]["skill_id"]
            for c in self.fixture["calls"]
            if c["tool"] == "get_skill_metadata"
        ]
        self.assertIn("execution.move_to_joints", meta_ids)
        self.assertIn("decision.decide_recovery_action", meta_ids)
        exec_ids = {
            c["arguments"]["skill_id"]
            for c in self.fixture["calls"]
            if c["tool"] == "execute_skill"
        }
        self.assertEqual(exec_ids, {IK_3D})

    def test_all_25_historical_ik_solutions_pass_fk_and_static_limits(self):
        robot_models = self.fixture["robot_models"]
        ik_calls = [c for c in self.fixture["calls"] if c["tool"] == "execute_skill"]
        self.assertEqual(len(ik_calls), 25)

        for idx, call in enumerate(ik_calls, 1):
            # Missing fields in raw historical inputs are preserved (never filled with defaults)
            self.assertIn("robot_model.base_frame", call["raw_missing_fields"])
            self.assertIn("robot_model.end_effector_frame", call["raw_missing_fields"])
            if idx == 1:
                self.assertIn("inputs.seed_q", call["raw_missing_fields"])
            else:
                self.assertNotIn("inputs.seed_q", call["raw_missing_fields"])

            args = expand_call_arguments(call, robot_models)
            inp = args["inputs"]
            self.assertNotIn("base_frame", inp["robot_model"])
            model = decode(inp["robot_model"], "RobotModel")
            target = decode(inp["target_pose"], "Pose")

            # Verify 9-DOF model covers torso + right arm ONLY (no left arm!)
            self.assertEqual(model.dof, 9)
            self.assertEqual(model.name, "g1_right_arm_with_body")
            self.assertEqual(
                list(model.joint_names),
                [
                    "idx01_body_joint1",
                    "idx02_body_joint2",
                    "idx61_arm_r_joint1",
                    "idx62_arm_r_joint2",
                    "idx63_arm_r_joint3",
                    "idx64_arm_r_joint4",
                    "idx65_arm_r_joint5",
                    "idx66_arm_r_joint6",
                    "idx67_arm_r_joint7",
                ],
            )
            self.assertNotIn("idx26_arm_l_joint6", model.joint_names)
            self.assertFalse(any("arm_l" in name for name in model.joint_names))

            # Independent FK back-substitution
            outcome = call["historical_outcome"]
            self.assertEqual(outcome["mcp_result_status"], "success")
            self.assertEqual(outcome["ik_status"], "CONVERGED")
            q_hist = np.asarray(outcome["joint_positions"], dtype=float)
            self.assertEqual(q_hist.shape, (9,))
            self.assertTrue(model.within_limits(q_hist))

            fk = forward_kinematics_3d(q_hist, model)
            pos_err = float(np.linalg.norm(target.position - fk.end_effector_pose.position))
            q_t = target.orientation / np.linalg.norm(target.orientation)
            ori_err = float(np.linalg.norm(_quaternion_error(q_t, fk.end_effector_pose.orientation)))

            self.assertLessEqual(pos_err, inp["position_tolerance"])
            self.assertLessEqual(ori_err, inp["orientation_tolerance"])
            self.assertAlmostEqual(pos_err, outcome["position_error_m"], places=12)
            self.assertAlmostEqual(ori_err, outcome["orientation_error_rad"], places=12)

            margins = np.minimum(q_hist - model.joint_lower, model.joint_upper - q_hist)
            self.assertGreater(float(np.min(margins)), 0.05)


class TestIKScopeSafetyAndEdgeCases(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = load_fixture(FIXTURE_PATH)
        cls.g1_raw_model = copy.deepcopy(next(iter(cls.fixture["robot_models"].values())))
        cls.g1_model = decode(cls.g1_raw_model, "RobotModel")

    def setUp(self):
        self.service = SkillService(execution_mode="offline")
        self.cid = self.service.create_context()["context_id"]

    def tearDown(self):
        self.service.close_context(self.cid)

    def test_reachable_g1_target_separates_5_layers_and_reports_unmodeled_left_arm(self):
        # Use historical converged solution as seed_q so this test is fast (<0.1s)
        ik_call = next(c for c in self.fixture["calls"] if c["tool"] == "execute_skill")
        q_seed = ik_call["historical_outcome"]["joint_positions"]
        resp = self.service.execute_skill(
            IK_3D,
            {
                "target_pose": {"position": [0.7385, -0.5999, 0.665], "orientation": [1.0, 0.0, 0.0, 0.0], "frame_id": "base"},
                "robot_model": copy.deepcopy(self.g1_raw_model),
                "mode": "full_pose",
                "position_tolerance": 0.002,
                "orientation_tolerance": 0.01,
                "random_starts": 0,
                "seed_q": q_seed,
            },
            self.cid,
        )
        self.assertIsNone(resp["error"])
        self.assertEqual(resp["result"]["status"], "success")
        self.assertEqual(resp["result"]["outputs"]["status"], "CONVERGED")

        diag = resp["diagnostics"]
        self.assertEqual(diag["outcome_category"], "converged")
        layers = diag["status_layers"]
        self.assertTrue(layers["mcp_call_succeeded"])
        self.assertTrue(layers["numerical_converged"])
        self.assertEqual(layers["controlled_joints_static_limits"], "satisfied")
        self.assertEqual(layers["whole_body_dynamic_safety"], "not_evaluated")
        self.assertEqual(layers["task_completed"], "not_evaluated")
        self.assertFalse(layers["execution_authorized"])

        cov = diag["model_coverage"]
        self.assertEqual(cov["dof"], 9)
        self.assertNotIn("idx26_arm_l_joint6", cov["modeled_joint_names"])
        self.assertFalse(cov["base_frame_explicit"])
        self.assertFalse(cov["whole_body_state_provided"])
        self.assertFalse(cov["dynamics_model_provided"])
        self.assertTrue(any("unmodeled_joints" in item for item in diag["unchecked_items"]))
        self.assertTrue(any("whole_body_dynamic_safety" in item for item in diag["unchecked_items"]))
        self.assertTrue(any("robot_model.base_frame" in item for item in diag["implicit_defaults_used"]))

        margins = diag["joint_limit_margins"]
        self.assertEqual(margins["evaluated_on"], "solution")
        self.assertTrue(margins["within_limits"])
        self.assertIn("m", margins["min_margin_by_unit"])
        self.assertIn("rad", margins["min_margin_by_unit"])
        self.assertGreater(margins["min_margin"], 0.0)

    def test_geometrically_unreachable_target_reported_distinctly(self):
        resp = self.service.execute_skill(
            IK_3D,
            {
                "target_pose": {"position": [5.0, 0.0, 0.5], "orientation": [0, 0, 0, 1], "frame_id": "base"},
                "robot_model": copy.deepcopy(self.g1_raw_model),
                "mode": "full_pose",
                "random_starts": 0,
            },
            self.cid,
        )
        self.assertIsNone(resp["error"])
        self.assertEqual(resp["result"]["status"], "success")
        self.assertEqual(resp["result"]["outputs"]["status"], "GEOMETRICALLY_UNREACHABLE")
        self.assertIsNone(resp["result"]["outputs"]["joint_positions"])
        self.assertEqual(resp["diagnostics"]["outcome_category"], "unreachable")
        self.assertTrue(resp["diagnostics"]["status_layers"]["mcp_call_succeeded"])
        self.assertFalse(resp["diagnostics"]["status_layers"]["numerical_converged"])
        self.assertEqual(resp["diagnostics"]["status_layers"]["whole_body_dynamic_safety"], "not_evaluated")

    def test_not_converged_target_distinguished_from_unreachable_and_converged(self):
        model = _make_limited_1dof_model()
        # Angle 0.25 rad is reachable, but from 0 with max_iterations=1 and tiny step / hard target
        # Actually target at angle 0.8 rad is inside geometric radius 1.0m, outside joint limit 0.3 rad!
        target_pos = [float(np.cos(0.8)), float(np.sin(0.8)), 0.0]
        resp = self.service.execute_skill(
            IK_3D,
            {
                "target_pose": {"position": target_pos, "orientation": [0, 0, 0, 1], "frame_id": "base"},
                "robot_model": encode(model),
                "mode": "position",
                "position_tolerance": 1e-3,
                "random_starts": 0,
                "max_iterations": 20,
            },
            self.cid,
        )
        # Must NOT silently clip to 0.3 rad and report CONVERGED!
        out = resp["result"]["outputs"]
        self.assertNotEqual(out["status"], "CONVERGED")
        self.assertFalse(out["converged"])
        self.assertIsNone(out["joint_positions"])
        self.assertEqual(resp["diagnostics"]["outcome_category"], "not_converged")
        self.assertFalse(resp["diagnostics"]["status_layers"]["numerical_converged"])
        self.assertEqual(
            resp["diagnostics"]["joint_limit_margins"]["evaluated_on"],
            "best_attempt_not_converged",
        )

    def test_boundary_joint_near_limit_flagged_in_margins(self):
        model = _make_limited_1dof_model()
        q_near_upper = np.array([0.299])  # 0.001 rad margin (< NEAR_LIMIT_RAD = 0.05)
        fk_pose = forward_kinematics_3d(q_near_upper, model).end_effector_pose
        resp = self.service.execute_skill(
            IK_3D,
            {
                "target_pose": encode(fk_pose),
                "robot_model": encode(model),
                "mode": "position",
                "position_tolerance": 1e-4,
                "random_starts": 0,
                "seed_q": [0.29],
            },
            self.cid,
        )
        self.assertEqual(resp["result"]["outputs"]["status"], "CONVERGED")
        margins = resp["diagnostics"]["joint_limit_margins"]
        self.assertTrue(margins["within_limits"])
        self.assertLess(margins["min_margin"], 0.005)
        self.assertTrue(any(item["joint"] == "j1" and item["bound"] == "upper" for item in margins["near_limit_joints"]))

    def test_wrong_dimension_and_named_order_mismatch_rejected_and_bare_vector_limit_documented(self):
        # 1) Wrong seed_q dimension (8 instead of 9)
        bad_dim = self.service.execute_skill(
            IK_3D,
            {
                "target_pose": {"position": [0.7385, -0.5999, 0.665], "orientation": [1, 0, 0, 0], "frame_id": "base"},
                "robot_model": copy.deepcopy(self.g1_raw_model),
                "seed_q": [0.0] * 8,
                "random_starts": 0,
            },
            self.cid,
        )
        self.assertIsNotNone(bad_dim["error"])
        self.assertEqual(bad_dim["error"]["error_code"], "VALIDATION_ERROR")
        self.assertEqual(bad_dim["error"]["failure_category"], "input_error")

        # 2) Named joint_names order disagreeing with joints list order -> rejected
        swapped_names_model = copy.deepcopy(self.g1_raw_model)
        swapped_names_model["joint_names"] = list(reversed(swapped_names_model["joint_names"]))
        bad_order = self.service.execute_skill(
            IK_3D,
            {
                "target_pose": {"position": [0.7385, -0.5999, 0.665], "orientation": [1, 0, 0, 0], "frame_id": "base"},
                "robot_model": swapped_names_model,
                "random_starts": 0,
            },
            self.cid,
        )
        self.assertIsNotNone(bad_order["error"])
        self.assertEqual(bad_order["error"]["failure_category"], "input_error")

        # 3) Bare numeric vector cannot detect permuted caller order; limitation is documented in diagnostics
        fk_resp = self.service.execute_skill(
            "common.kinematics.forward_kinematics_3d",
            {"joint_positions": [0.1, 0.2, 0, 0, 0, 0, 0, 0, 0], "robot_model": copy.deepcopy(self.g1_raw_model)},
            self.cid,
        )
        self.assertIsNone(fk_resp["error"])
        self.assertTrue(
            any("Bare numeric joint vectors" in note for note in fk_resp["diagnostics"]["input_limitations"])
        )

    def test_missing_target_pose_frame_id_rejected_even_when_model_base_is_world(self):
        world_model = copy.deepcopy(self.g1_raw_model)
        world_model["base_frame"] = "world"
        resp = self.service.execute_skill(
            IK_3D,
            {
                "target_pose": {"position": [0.7385, -0.5999, 0.665], "orientation": [1, 0, 0, 0]},
                "robot_model": world_model,
                "random_starts": 0,
            },
            self.cid,
        )
        self.assertIsNotNone(resp["error"])
        self.assertEqual(resp["error"]["error_code"], "VALIDATION_ERROR")
        self.assertEqual(resp["error"]["failure_category"], "input_error")
        self.assertEqual(resp["diagnostics"]["outcome_category"], "input_error")


class TestOfflineSearchCapabilityAndErrors(unittest.TestCase):
    def setUp(self):
        self.service = SkillService(execution_mode="offline")
        self.cid = self.service.create_context()["context_id"]

    def tearDown(self):
        self.service.close_context(self.cid)

    def test_safety_stop_reset_queries_do_not_return_false_matches_or_unlock_api(self):
        # Registry must NOT contain any safety-stop unlock/clear skill
        all_ids = [s.metadata.skill_id for s in self.service.registry.list_all()]
        self.assertEqual(len(all_ids), 78)
        self.assertFalse(any("safety_stop" in sid or "clear_safety" in sid or "reset_safety" in sid for sid in all_ids))

        queries = [
            "safety stop",
            "safety_stop",
            "safety_stop clear reset recover",
            "safety stop clear reset",
            "clear safety stop reset emergency",
            "robot state safety stop",
            "safety stop clear reset recover watchdog",
            "stop",
            "safety",
        ]
        for q in queries:
            with self.subTest(query=q):
                res = self.service.search_skills(q, top_k=10)
                self.assertEqual(res["skills"], [])
                self.assertEqual(res["total"], 0)
                self.assertEqual(res["match_mode"], "no_match")
                boundary = res.get("capability_boundary")
                self.assertIsNotNone(boundary)
                self.assertFalse(boundary["supported"])
                self.assertFalse(boundary["can_clear_rll_runtime_protection"])
                self.assertIn("static_check", boundary["capability_distinction"])
                self.assertIn("recovery_advisor", boundary["capability_distinction"])
                self.assertIn("offline_simulation", boundary["capability_distinction"])
                self.assertIn("runtime_control", boundary["capability_distinction"])
                self.assertTrue(boundary["next_step_diagnostics"])

    def test_normal_joint_limit_queries_still_rank_check_joint_limits_first(self):
        for q in ("joint limits", "check joint limits", "check_joint_limits", "关节限位", "joint limit safety"):
            with self.subTest(query=q):
                res = self.service.search_skills(q, top_k=5)
                self.assertEqual(res["match_mode"], "ranked")
                self.assertEqual(res["skills"][0]["skill_id"], "common.kinematics.check_joint_limits")
                self.assertEqual(res["skills"][0]["capability_kind"], "static_check")
                self.assertTrue(res["skills"][0]["offline_supported"])

    def test_move_joints_execution_excludes_remove_outliers_and_flags_offline_unavailable(self):
        res = self.service.search_skills("move joints execution", top_k=5)
        ids = [s["skill_id"] for s in res["skills"]]
        self.assertEqual(ids[0], "execution.move_to_joints")
        self.assertNotIn("perception.remove_outliers", ids)
        self.assertEqual(res["skills"][0]["capability_kind"], "runtime_control")
        self.assertFalse(res["skills"][0]["offline_supported"])
        self.assertFalse(res["skills"][0]["available_in_current_mode"])
        self.assertIn("capability_boundary", res)
        self.assertFalse(res["capability_boundary"]["supported"])

    def test_compact_metadata_guides_calling_and_preserves_compatibility(self):
        ik_compact = self.service.get_skill_metadata(IK_3D, mode="compact")
        ik_full = self.service.get_skill_metadata(IK_3D, mode="full")
        self.assertLess(len(json.dumps(ik_compact)), len(json.dumps(ik_full)))
        self.assertTrue(ik_compact["offline_supported"])
        self.assertEqual(ik_compact["capability_kind"], "offline_computation")
        self.assertEqual(ik_compact["coordinate_conventions"]["quaternion_order"], "xyzw")
        self.assertTrue(ik_compact["inputs"]["mode"]["description"])
        self.assertTrue(ik_compact["inputs"]["seed_q"]["description"])
        self.assertIn("units", ik_compact)
        self.assertIn("safety_and_scope_note", ik_compact)

        move_compact = self.service.get_skill_metadata("execution.move_to_joints", mode="compact")
        self.assertFalse(move_compact["offline_supported"])
        self.assertFalse(move_compact["available_in_current_mode"])
        self.assertEqual(move_compact["capability_kind"], "runtime_control")

        rec_compact = self.service.get_skill_metadata("decision.decide_recovery_action", mode="compact")
        self.assertTrue(rec_compact["offline_supported"])
        self.assertEqual(rec_compact["capability_kind"], "recovery_advisor")

    def test_six_failure_categories_are_distinct(self):
        # 1) unknown_skill
        r_unknown = self.service.execute_skill("no.such.skill", {}, self.cid)
        self.assertEqual(r_unknown["error"]["code"], "skill_not_found")
        self.assertEqual(r_unknown["error"]["failure_category"], "unknown_skill")
        self.assertEqual(r_unknown["diagnostics"]["outcome_category"], "unknown_skill")

        # 2) input_error
        r_input = self.service.execute_skill("common.math.normalize_vector", {"vector": [0, 0, 0]}, self.cid)
        self.assertEqual(r_input["error"]["error_code"], "VALIDATION_ERROR")
        self.assertEqual(r_input["error"]["failure_category"], "input_error")

        # 3) offline_unsupported
        r_offline = self.service.execute_skill("execution.move_to_joints", {"joint_positions": [0, 0, 0]}, self.cid)
        self.assertEqual(r_offline["error"]["error_code"], "UNSUPPORTED_OPERATION")
        self.assertEqual(r_offline["error"]["failure_category"], "offline_unsupported")
        self.assertFalse(r_offline["error"]["recoverable"])

        # 4) backend_error (injected adapter raising RobotAdapterError)
        def broken_backend():
            be = build_mock_backend()

            def boom(_target):
                raise RobotAdapterError("simulated actuator communication timeout")

            be.adapter.move_to_joints = boom  # type: ignore[assignment]
            return Backend(model=be.model, world=be.world, adapter=be.adapter)

        mock_svc = SkillService(execution_mode="mock", backend_factory=broken_backend)
        mcid = mock_svc.create_context()["context_id"]
        try:
            r_backend = mock_svc.execute_skill("execution.move_to_joints", {"joint_positions": [0, 0, 0]}, mcid)
            self.assertEqual(r_backend["error"]["error_code"], "INTERNAL_ERROR")
            self.assertEqual(r_backend["error"]["failure_category"], "backend_error")
            self.assertEqual(r_backend["error"]["code"], "backend_error")
        finally:
            mock_svc.close_context(mcid)


class TestPureCacheAndReplayStats(unittest.TestCase):
    def test_per_context_pure_cache_isolation_and_side_effect_exclusion(self):
        svc = SkillService(execution_mode="offline", enable_pure_cache=True)
        c1 = svc.create_context()["context_id"]
        c2 = svc.create_context()["context_id"]
        try:
            r1 = svc.execute_skill("common.math.normalize_vector", {"vector": [3.0, 4.0]}, c1)
            r2 = svc.execute_skill("common.math.normalize_vector", {"vector": [3.0, 4.0]}, c1)
            r3 = svc.execute_skill("common.math.normalize_vector", {"vector": [3.0, 4.0]}, c2)
            self.assertFalse(r1["diagnostics"]["cache_hit"])
            self.assertTrue(r2["diagnostics"]["cache_hit"])
            self.assertFalse(r3["diagnostics"]["cache_hit"])
            self.assertEqual(r1["result"]["outputs"], r2["result"]["outputs"])

            # Decision skills write context state -> NEVER cached
            d1 = svc.execute_skill(
                "decision.decide_recovery_action",
                {"failed_skill_id": "x.y", "error": "timeout"},
                c1,
            )
            d2 = svc.execute_skill(
                "decision.decide_recovery_action",
                {"failed_skill_id": "x.y", "error": "timeout"},
                c1,
            )
            self.assertFalse(d1["diagnostics"]["cache_hit"])
            self.assertFalse(d2["diagnostics"]["cache_hit"])

            # Budget-exhausted / TIMEOUT IK results must NEVER be cached
            model = _make_limited_1dof_model()
            t1 = svc.execute_skill(
                IK_3D,
                {
                    "target_pose": {"position": [0.9, 0.2, 0.0], "orientation": [0, 0, 0, 1], "frame_id": "base"},
                    "robot_model": encode(model),
                    "timeout_s": 1e-12,
                    "random_starts": 5,
                },
                c1,
            )
            t2 = svc.execute_skill(
                IK_3D,
                {
                    "target_pose": {"position": [0.9, 0.2, 0.0], "orientation": [0, 0, 0, 1], "frame_id": "base"},
                    "robot_model": encode(model),
                    "timeout_s": 1e-12,
                    "random_starts": 5,
                },
                c1,
            )
            self.assertFalse(t1["diagnostics"]["cache_hit"])
            self.assertFalse(t2["diagnostics"]["cache_hit"])
        finally:
            svc.close_context(c1)
            svc.close_context(c2)

    def test_independent_replay_stats_before_after_comparison(self):
        fixture = load_fixture(FIXTURE_PATH)
        baseline = summarize_historical_baseline(fixture)
        after_fast = replay_fixture(fixture, execution_mode="offline", include_execute_skill=False)
        comp = compare_before_after(baseline, after_fast)

        self.assertEqual(baseline["total_calls"], 72)
        self.assertEqual(baseline["by_tool"]["execute_skill"]["call_count"], 25)
        self.assertEqual(baseline["by_skill_id"][IK_3D]["converged_count"], 25)
        self.assertEqual(comp["search_comparison"]["total_queries"], 28)
        self.assertEqual(comp["search_comparison"]["before_false_positive_count"], 25)
        self.assertEqual(comp["search_comparison"]["after_false_positive_count"], 0)
        self.assertEqual(comp["search_comparison"]["after_capability_boundary_count"], 28)


if __name__ == "__main__":
    unittest.main()
