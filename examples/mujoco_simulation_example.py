"""使用 MuJoCo 仿真环境运行技能库组合实验。

运行：
    python -m examples.mujoco_simulation_example
    python -m examples.mujoco_simulation_example --output docs/mujoco_simulation_results.json

实验内容：
1. 运动学一致性：MuJoCo 末端位姿 vs RobotModel FK；
2. 执行精度：move_to_joints / move_to_pose；
3. Pick-and-Place 组合任务（多物体、多目标）；
4. 失败场景：不可达目标、缺失物体；
5. 能力边界：平面模型下 Cube Lift / Cube Stack 的明确拒绝路径。

所有结果来源均为 ``simulation``；这是平面臂 + 刚体方块 + weld 抓取的简化仿真，
不是真实硬件验证，也不包含接触摩擦抓取、垂直升降或相机渲染。
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from core import Pose, quat_to_rotmat
from common.kinematics import forward_kinematics, inverse_kinematics
from examples._setup import build_system
from runtime.adapters.mujoco import MuJoCoAdapter


def _rotation_error_rad(q0, q1) -> float:
    R = quat_to_rotmat(q0).T @ quat_to_rotmat(q1)
    return float(np.arccos(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)))


def experiment_simulator_provenance():
    """直接执行 controller 技能，核对结果确实标记为 simulation。"""
    adapter = MuJoCoAdapter()
    _, executor, _, adapter = build_system(adapter=adapter)
    result = executor.execute("execution.move_to_joints", {
        "joint_positions": np.array([0.2, 0.1, 0.0]),
    })
    return {
        "name": "simulator_provenance",
        "success": bool(result.success),
        "error": result.error,
        "source": result.source,
        "provenance": result.provenance.to_dict() if result.provenance else None,
        "passed": bool(result.success and result.source == "simulation"
                       and result.provenance is not None
                       and result.provenance.execution_source == "simulation"
                       and result.provenance.validation_environment == "simulation"),
    }


def experiment_kinematics_consistency():
    adapter = MuJoCoAdapter()
    model = adapter.robot_model
    samples = [
        [0.0, 0.0, 0.0],
        [0.3, -0.4, 0.2],
        [-0.68, 1.57, 0.95],
        [0.28, -1.28, 2.03],
        [-0.9, -0.5, 1.2],
    ]
    max_pos = 0.0
    max_rot = 0.0
    for q in samples:
        result = adapter.move_to_joints(np.asarray(q, dtype=float), timeout_s=5.0)
        if not result.success:
            return {"name": "kinematics_consistency", "passed": False,
                    "error": result.error}
        actual_q = adapter.get_joint_positions().values
        ee = adapter.get_end_effector_pose()
        fk = forward_kinematics(actual_q, model)
        max_pos = max(max_pos, float(np.linalg.norm(ee.position - fk.position)))
        max_rot = max(max_rot, _rotation_error_rad(ee.orientation, fk.orientation))
    return {
        "name": "kinematics_consistency",
        "samples": len(samples),
        "max_position_error_m": max_pos,
        "max_orientation_error_rad": max_rot,
        "passed": bool(max_pos < 1e-5 and max_rot < 1e-5),
    }


def experiment_motion_accuracy():
    adapter = MuJoCoAdapter()
    targets = [Pose([0.50, 0.00, 0.0], frame_id="base"),
               Pose([0.42, 0.12, 0.0], frame_id="base"),
               Pose([0.35, -0.20, 0.0], frame_id="base")]
    max_joint_err = 0.0
    max_pose_err = 0.0
    for target in targets:
        ik = inverse_kinematics(target, adapter.robot_model)
        if not ik.success:
            return {"name": "motion_accuracy", "passed": False,
                    "error": f"IK failed: {ik.status}"}
        result = adapter.move_to_joints(ik.joint_positions, timeout_s=5.0)
        if not result.success:
            return {"name": "motion_accuracy", "passed": False, "error": result.error}
        actual_q = adapter.get_joint_positions().values
        max_joint_err = max(max_joint_err,
                            float(np.max(np.abs(actual_q - ik.joint_positions))))
        ee = adapter.get_end_effector_pose()
        max_pose_err = max(max_pose_err,
                           float(np.linalg.norm(ee.position - target.position)))
    return {
        "name": "motion_accuracy",
        "trials": len(targets),
        "max_joint_error_rad": max_joint_err,
        "max_end_effector_error_m": max_pose_err,
        "passed": bool(max_joint_err < 1e-3 and max_pose_err < 5e-3),
    }


def _run_workflow(object_id: str, target, missing_object: bool = False):
    adapter = MuJoCoAdapter()
    _, executor, _, adapter = build_system(adapter=adapter)
    target_pose = Pose(list(target), frame_id="base")
    wall_start = time.perf_counter()
    result = executor.execute("workflow.pick_and_place", {
        "object_id": object_id, "target_pose": target_pose,
    })
    wall_s = time.perf_counter() - wall_start
    actual = adapter.get_object_pose(object_id) if not missing_object else None
    placement_error = result.outputs.get("placement_error_m")
    if placement_error is not None and not math.isfinite(float(placement_error)):
        placement_error = None
    return {
        "object_id": object_id,
        "target": list(target),
        "success": bool(result.success and result.outputs.get("success", False)),
        "failure_reason": result.outputs.get("failure_reason", ""),
        "placement_error_m": placement_error,
        "actual_object_position": actual.position.tolist() if actual else None,
        "actual_object_z_m": float(actual.position[2]) if actual else None,
        "steps": result.outputs.get("steps", []),
        "step_count": len(result.outputs.get("steps", [])),
        "wall_time_s": wall_s,
        "sim_time_s": adapter.sim_time,
        "adapter_source": result.provenance.adapter_source if result.provenance else None,
        "error": result.error,
    }


def experiment_pick_and_place():
    trials = [
        ("red_cube", (0.50, 0.00, 0.0)),
        ("red_cube", (0.52, 0.08, 0.0)),
        ("green_cube", (0.42, 0.12, 0.0)),
        ("green_cube", (0.48, -0.05, 0.0)),
    ]
    results = []
    for oid, target in trials:
        record = _run_workflow(oid, target)
        record["passed"] = bool(
            record["success"]
            and record["placement_error_m"] is not None
            and record["placement_error_m"] <= 0.01
            and record["actual_object_z_m"] is not None
            and abs(record["actual_object_z_m"]) <= 0.005
        )
        results.append(record)
    return {
        "name": "pick_and_place",
        "trials": results,
        "passed": all(r["passed"] for r in results),
    }


def experiment_failure_paths():
    unreachable = _run_workflow("red_cube", (10.0, 10.0, 0.0))
    unreachable["passed"] = bool(
        not unreachable["success"]
        and unreachable["failure_reason"] == "target_unreachable")
    missing = _run_workflow("no_such_cube", (0.50, 0.00, 0.0), missing_object=True)
    missing["passed"] = bool(not missing["success"])
    return {
        "name": "failure_paths",
        "trials": [unreachable, missing],
        "passed": unreachable["passed"] and missing["passed"],
    }


def experiment_vertical_capability_boundary():
    adapter = MuJoCoAdapter()
    _, executor, _, adapter = build_system(adapter=adapter)
    results = []
    for skill_id, inputs in (
        ("workflow.cube_lift", {"object_id": "red_cube"}),
        ("workflow.cube_stack", {"source_id": "red_cube", "target_id": "green_cube"}),
    ):
        result = executor.execute(skill_id, inputs)
        results.append({
            "skill_id": skill_id,
            "success": bool(result.success),
            "error": result.error,
            "passed": bool(not result.success
                           and "capability_unsupported" in (result.error or "")),
        })
    return {
        "name": "vertical_capability_boundary",
        "trials": results,
        "passed": all(r["passed"] for r in results),
    }


def run_all():
    experiments = [
        experiment_simulator_provenance(),
        experiment_kinematics_consistency(),
        experiment_motion_accuracy(),
        experiment_pick_and_place(),
        experiment_failure_paths(),
        experiment_vertical_capability_boundary(),
    ]
    return {
        "environment": {
            "simulator": "mujoco",
            "adapter": "MuJoCoAdapter",
            "source": "simulation",
            "model": "planar_revolute 3-DOF (0.3, 0.25, 0.15 m)",
            "grasp_model": "MuJoCo weld equality (no contact-friction grasp)",
            "vertical_motion": False,
        },
        "experiments": experiments,
        "summary": {
            "total": len(experiments),
            "passed": sum(1 for e in experiments if e.get("passed")),
            "failed": sum(1 for e in experiments if not e.get("passed")),
        },
    }


def main():
    parser = argparse.ArgumentParser(description="MuJoCo 仿真实验")
    parser.add_argument("--output", type=Path, default=None,
                        help="可选：把完整结果写入 JSON 文件")
    args = parser.parse_args()
    report = run_all()
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2),
                               encoding="utf-8")
    for experiment in report["experiments"]:
        status = "PASS" if experiment.get("passed") else "FAIL"
        print(f"[{status}] {experiment['name']}")
        if experiment["name"] == "pick_and_place":
            for trial in experiment["trials"]:
                print(f"    {trial['object_id']} -> {trial['target'][:2]}: "
                      f"success={trial['success']} "
                      f"placement_error={trial['placement_error_m']} "
                      f"z={trial['actual_object_z_m']} "
                      f"sim_time={trial['sim_time_s']:.2f}s")
        elif experiment["name"] == "vertical_capability_boundary":
            for trial in experiment["trials"]:
                print(f"    {trial['skill_id']}: refused={not trial['success']}")
        elif experiment["name"] == "failure_paths":
            for trial in experiment["trials"]:
                print(f"    {trial['object_id']}: success={trial['success']} "
                      f"failure_reason={trial['failure_reason']}")
    summary = report["summary"]
    print(f"Summary: {summary['passed']}/{summary['total']} experiments passed")
    return 0 if summary["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
