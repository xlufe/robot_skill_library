# runtime/adapters/mujoco — MuJoCo 仿真适配器

状态：**已实现平面臂简化仿真**（2026-12-24）。

- `adapter.py`：`MuJoCoAdapter` 实现统一 `RobotAdapter`，结果来源固定为 `source=simulation`；
- `scene.py`：按 `RobotModel`（`planar_revolute`）生成 MJCF 场景，包含平面连杆臂、
  两个 4cm 自由刚体方块、桌面平面与 weld 抓取约束；
- `__init__.py`：导出 `MuJoCoAdapter`、`build_mujoco_world_state` 等。

## 使用

```powershell
# 仿真实验（Pick-and-Place 多组 + 失败路径 + 能力边界）
python -m examples.mujoco_simulation_example --output docs/mujoco_simulation_results.json

# 相机截图（overview / top / wrist）或打开 MuJoCo 交互式窗口
python -m examples.mujoco_camera_example
python -m examples.mujoco_camera_example --viewer

# 仿真测试（需安装可选依赖 mujoco；缺失时测试 skip）
python -m unittest tests.simulation.test_mujoco_adapter -v

# MCP 服务显式启用仿真后端
python -m robot_skill_mcp --mode simulation
```

也可在 Python 中构建系统：

```python
from core import Pose
from examples._setup import build_system
from runtime.adapters.mujoco import MuJoCoAdapter

registry, executor, context, adapter = build_system(adapter=MuJoCoAdapter())
result = executor.execute("workflow.pick_and_place", {
    "object_id": "red_cube",
    "target_pose": Pose([0.5, 0.0, 0.0], frame_id="base"),
})
```

## 仿真内容与边界

- 物理：MuJoCo 3.8.1，位置执行器驱动平面关节，重力与桌面接触；
- 抓取：通过 `weld` 等式约束附着物体（**不模拟接触摩擦/夹持力**）；
- 运动：仅 XY 平面，`vertical_motion=false`；Cube Lift / Cube Stack 明确拒绝；
- 机械臂连杆关闭碰撞，不检查臂-物体碰撞与自碰撞；
- 相机：`overview`（斜俯视）、`top`（正俯视）、`wrist`（末连杆随动），通过
  `adapter.render_rgb(camera, width, height)` / `adapter.save_snapshot(path, ...)` 使用
  （保存 PNG 需 Pillow）；`--viewer` 可打开 MuJoCo 交互式窗口；
- 相机尚未接入视觉感知技能；无力控/柔顺控制、无真实硬件验证；
- 详细结果与限制见 [`docs/MuJoCo仿真验证报告.md`](../../../docs/MuJoCo仿真验证报告.md)。