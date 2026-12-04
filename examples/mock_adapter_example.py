"""示例 2：Mock Robot Adapter 运行。

运行：python3 examples/mock_adapter_example.py
"""
from core import Pose
from runtime import MockRobotAdapter


def main():
    adapter = MockRobotAdapter()
    print(f"适配器来源: {adapter.source}（严禁标记为真实硬件）")

    print("\n初始关节:", adapter.get_joint_positions().values)
    print("初始末端:", adapter.get_end_effector_pose().position.round(4))

    # 先演示抓取条件检查：远距抓取必须被拒绝
    far = adapter.close_gripper("red_cube")
    print(f"\n远距抓取: {far.status.value} / {far.error_type}")

    # 注册物体并移动到其位置后再抓取
    from core import ObjectState
    adapter.add_object(ObjectState("red_cube", Pose([0.5, 0.2, 0.0]), [0.04, 0.04, 0.04]))
    r = adapter.move_to_pose(Pose([0.5, 0.2, 0.0]))
    print(f"\nmove_to_pose: {r.status.value}, 误差={r.outputs.get('position_error_m'):.6f}m")
    print("到达末端:", adapter.get_end_effector_pose().position.round(4))

    grab = adapter.close_gripper("red_cube")
    print(f"近距抓取: {grab.status.value}, 抓取成功={grab.outputs.get('grasp')}")
    print("抓取后夹爪:", adapter.get_robot_state().gripper)
    adapter.open_gripper()
    print("释放后夹爪:", adapter.get_robot_state().gripper)

    limit = adapter.move_to_joints([4.0, 0.0, 0.0])
    print(f"\n超限位运动: {limit.status.value} / {limit.error_type}")


if __name__ == "__main__":
    main()
