"""示例 4：Pick-and-Place 完整调用。

运行：python3 examples/pick_and_place_example.py
"""
from core import Pose
from examples._setup import build_system


def main():
    registry, executor, context, adapter = build_system()
    # 目标与 Mock 物体统一使用 base 坐标系
    target = Pose([0.5, 0.0, 0.0], frame_id="base")

    result = executor.execute("workflow.pick_and_place", {
        "object_id": "red_cube", "target_pose": target,
    })

    print(f"Pick-and-Place: {result.status.value}")
    print(f"  来源: {result.source}")
    print(f"  结果: {result.outputs}")
    print(f"  执行日志:")
    for log in result.logs[:12]:
        print(f"    - {log}")
    print(f"\n上下文共享数据键: {sorted(context.data.keys())}")
    print(f"上下文执行日志条数: {len(context.logs)}")


if __name__ == "__main__":
    main()
