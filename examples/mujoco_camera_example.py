"""MuJoCo 相机演示：输出仿真相机截图，或打开 MuJoCo 交互式可视化窗口。

运行：
    python -m examples.mujoco_camera_example
    python -m examples.mujoco_camera_example --out-dir docs/images/mujoco_camera
    python -m examples.mujoco_camera_example --viewer

默认离屏渲染并保存 overview / top / wrist 三个相机的截图到输出目录；
``--viewer`` 打开 MuJoCo 交互式窗口（默认视角为 overview 相机，可在左侧面板切换相机）。
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from core import Pose
from common.kinematics import inverse_kinematics
from runtime.adapters.mujoco import MuJoCoAdapter


def _move_to_xy(adapter: MuJoCoAdapter, x: float, y: float) -> None:
    ik = inverse_kinematics(Pose([x, y, 0.0], frame_id="base"), adapter.robot_model)
    if not ik.success:
        raise RuntimeError(f"IK failed for ({x}, {y}): {ik.reason}")
    result = adapter.move_to_joints(ik.joint_positions, timeout_s=5.0)
    if not result.success:
        raise RuntimeError(result.error)


def _save_and_report(adapter: MuJoCoAdapter, out_dir: Path,
                     camera: str, filename: str, width: int, height: int) -> dict:
    path = adapter.save_snapshot(out_dir / filename, camera=camera,
                                 width=width, height=height)
    image = adapter.render_rgb(camera=camera, width=width, height=height)
    stats = {
        "camera": camera,
        "path": str(path),
        "shape": list(image.shape),
        "mean": float(image.mean()),
        "std": float(image.std()),
        "non_blank": bool(image.std() > 5.0),
    }
    print(f"[camera] {camera:<8} -> {path} "
          f"shape={image.shape} mean={stats['mean']:.1f} std={stats['std']:.1f}")
    return stats


def run_snapshots(out_dir: Path, width: int, height: int) -> list[dict]:
    adapter = MuJoCoAdapter()
    results = []
    try:
        # 1) 初始场景
        for camera in ("overview", "top", "wrist"):
            results.append(_save_and_report(
                adapter, out_dir, camera, f"01_initial_{camera}.png", width, height))

        # 2) 移动到红色方块并抓取
        _move_to_xy(adapter, 0.35, 0.15)
        grasp = adapter.close_gripper("red_cube")
        if not grasp.success:
            raise RuntimeError(grasp.error)
        for camera in ("overview", "wrist"):
            results.append(_save_and_report(
                adapter, out_dir, camera, f"02_grasp_{camera}.png", width, height))

        # 3) 搬运到 (0.5, 0) 并释放
        _move_to_xy(adapter, 0.50, 0.0)
        placed = adapter.open_gripper()
        if not placed.success:
            raise RuntimeError(placed.error)
        for camera in ("overview", "wrist"):
            results.append(_save_and_report(
                adapter, out_dir, camera, f"03_placed_{camera}.png", width, height))
    finally:
        adapter.close()
    return results


def run_viewer() -> int:
    import mujoco
    import mujoco.viewer

    adapter = MuJoCoAdapter()
    try:
        with mujoco.viewer.launch_passive(
                adapter.mj_model, adapter.mj_data) as viewer:
            camera_id = mujoco.mj_name2id(
                adapter.mj_model, mujoco.mjtObj.mjOBJ_CAMERA, "overview")
            if camera_id >= 0:
                viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
                viewer.cam.fixedcamid = camera_id
            print("MuJoCo viewer 已打开（overview 相机；可在左侧面板切换 top / wrist）。关闭窗口结束。")
            while viewer.is_running():
                adapter.step(1)
                viewer.sync()
                time.sleep(adapter.timestep)
    finally:
        adapter.close()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="MuJoCo 相机演示")
    parser.add_argument("--out-dir", type=Path,
                        default=Path("docs/images/mujoco_camera"),
                        help="离屏截图输出目录")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--viewer", action="store_true",
                        help="打开 MuJoCo 交互式窗口（阻塞直到关闭）")
    args = parser.parse_args()
    if args.viewer:
        return run_viewer()
    results = run_snapshots(args.out_dir, args.width, args.height)
    non_blank = sum(1 for r in results if r["non_blank"])
    print(f"Saved {len(results)} snapshots, non-blank {non_blank}/{len(results)}")
    return 0 if non_blank == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())