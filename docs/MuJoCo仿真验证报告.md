# MuJoCo 仿真验证报告

> 日期：2026-12-24
> 环境：Windows 11 / Python 3.12 / MuJoCo 3.8.1 / NumPy
> 运行命令：
>
> ```powershell
> python -m examples.mujoco_simulation_example --output docs/mujoco_simulation_results.json
> python -m unittest tests.simulation.test_mujoco_adapter -v
> ```

## 一、目的与结论

本次在 MuJoCo 物理仿真环境中运行技能库组合实验，验证：

1. `MuJoCoAdapter` 是否遵循统一 `RobotAdapter` 接口并正确标记 `source=simulation`；
2. MuJoCo 中平面机械臂末端位姿是否与库内 `RobotModel` FK 一致；
3. 执行技能（`move_to_joints` / `move_to_pose` / `execute_trajectory`）的到位精度；
4. Pick-and-Place 复合技能能否在仿真中完成“感知→决策→规划→执行→反馈”；
5. 失败路径（不可达目标、缺失物体）与能力边界（Cube Lift / Cube Stack）是否保持明确拒绝。

**结论：6/6 组仿真实验通过；`tests/simulation` 16 项测试全部通过。**

## 二、仿真环境与能力边界

| 项 | 实现 |
|---|---|
| 机器人模型 | `planar_revolute` 3-DOF 平面臂，连杆 0.3 / 0.25 / 0.15 m，位于 z=0 平面 |
| 驱动方式 | MuJoCo position actuator（kp=200, kv=15），五次多项式插值 + 稳定等待 |
| 场景物体 | `red_cube` / `green_cube`，4cm 刚体方块，free joint，桌面平面 z=-0.02 |
| 抓取方式 | MuJoCo `weld` 等式约束（简化抓取） |
| 物理内容 | 刚体动力学、位置执行器、重力、方块与桌面接触、约束求解 |
| 相机 | 3 个 MuJoCo 相机：`overview`（斜俯视）、`top`（正俯视）、`wrist`（末连杆随动）；支持离屏渲染与 PNG 截图 |
| 来源标记 | `source=simulation`；controller 技能 provenance 为 `execution_source=simulation`、`validation_environment=simulation` |

**明确未实现/未验证（不得据此声称已具备）：**

- 不是接触摩擦抓取：夹爪闭合通过 weld 约束附着物体，不模拟夹持力、摩擦与滑移；
- 机械臂连杆关闭碰撞，不检查臂与方块的自碰撞/环境碰撞；
- 不支持垂直升降（`vertical_motion=false`），因此 Cube Lift / Cube Stack 的运动学分支明确拒绝；
- 相机仅提供仿真画面渲染/截图，尚未接入视觉感知技能（感知技能仍读取仿真物体状态快照，来源为 simulation）；
- 无动力学参数辨识、无力控/柔顺控制；
- 无真实硬件验证。

## 三、实验结果（本次实际运行）

| 实验 | 结果 | 关键指标 |
|---|---|---|
| 仿真来源与 provenance | PASS | controller 技能 `source=simulation`、`execution_source=simulation`、`validation_environment=simulation` |
| 运动学一致性（5 个关节构型） | PASS | 最大位置误差 3.32e-7 m；最大姿态误差 9.71e-7 rad |
| 运动精度（3 个目标位姿） | PASS | 最大关节误差 3.67e-5 rad；最大末端位置误差 2.73e-5 m |
| Pick-and-Place 组合（4 组） | PASS | 4/4 成功；放置误差 1.28e-4 ~ 2.16e-4 m；释放后方块中心 z=-1.08e-4 m（桌面） |
| 失败路径 | PASS | 不可达目标返回 `target_unreachable` 并调用诊断；缺失物体明确失败 |
| 能力边界 | PASS | Cube Lift / Cube Stack 均返回 `capability_unsupported: vertical_motion` |

### Pick-and-Place 明细

| 物体 | 目标 (x, y) | 成功 | 放置误差 (m) | 仿真耗时 (s) |
|---|---|---|---|---|
| red_cube | (0.50, 0.00) | 是 | 1.284e-4 | 6.79 |
| red_cube | (0.52, 0.08) | 是 | 2.156e-4 | 5.52 |
| green_cube | (0.42, 0.12) | 是 | 1.418e-4 | 6.78 |
| green_cube | (0.48, -0.05) | 是 | 1.590e-4 | 5.36 |

每组完整执行 15 个步骤：`perception.detect_object` → `decision.select_target_object` →
`decision.select_grasp_strategy` → `planning.solve_constrained_ik(precheck)` →
`planning.compute_grasp_pose` → `planning.solve_constrained_ik(grasp)` →
`planning.plan_trajectory(grasp)` → `execution.execute_trajectory(grasp)` →
`execution.grasp` → `feedback.verify_grasp` → 规划与执行放置轨迹 → `execution.place` →
`feedback.verify_placement`。

### 原始结果

完整 JSON 见 [`docs/mujoco_simulation_results.json`](mujoco_simulation_results.json)。

## 四、相机与可视化

- 适配器接口：`MuJoCoAdapter.list_cameras()`、`render_rgb(camera, width, height)`、
  `save_snapshot(path, camera, width, height)`、`close()`；
- 相机列表：`overview`、`top`、`wrist`；
- 示例命令：

```powershell
python -m examples.mujoco_camera_example
python -m examples.mujoco_camera_example --viewer  # 打开 MuJoCo 交互式窗口，默认 overview 相机
```

- 本次离屏截图（640×480，7/7 非空）保存在 [`docs/images/mujoco_camera/`](images/mujoco_camera/)：
  `01_initial_{overview,top,wrist}.png`、`02_grasp_{overview,wrist}.png`、
  `03_placed_{overview,wrist}.png`；
- 相机仅用于仿真可视化/截图，未接入视觉感知技能，也不构成真实相机标定验证。

## 五、测试与回归

| 测试集 | 命令 | 结果 |
|---|---|---|
| MuJoCo 仿真测试 | `python -m unittest tests.simulation.test_mujoco_adapter -v` | 16 项全部通过（约 2.6s；已纳入 `tests/run_tests.py` 分类） |
| 原单元测试 | `python -m unittest discover -s tests/unit -t .` | 541 项，OK（4 skipped） |
| 原集成测试 | `python -m unittest discover -s tests/integration -t .` | 428 项，OK |
| LLM-MCP 离线实验测试 | `python -m unittest discover -s llm_mcp_experiments -t . -p "test_*.py"` | 215 项，OK |

`tests/simulation/test_mujoco_adapter.py` 覆盖：

- 场景物体与 `source=simulation` 标记；
- 5 组关节构型下 MuJoCo 末端位姿与 `forward_kinematics` 一致；
- `move_to_joints` / `move_to_pose` / 关节轨迹执行与新鲜时间戳；
- 抓取 weld 附着、随末端移动、释放后落回桌面；
- 远距离抓取拒绝、急停与 reset、`set_objects` / `set_object_pose`；
- Pick-and-Place 两组物体/不同目标、不可达目标、缺失物体；
- Cube Lift / Cube Stack 能力拒绝；
- 相机渲染：`overview` / `top` / `wrist` 列表、RGB 图像非空、腕部画面随抓取变化、PNG 保存、未知相机拒绝；
- MCP `--mode simulation` 后端上下文创建、controller 技能执行与状态读取。

## 六、接入方式与说明

- 适配器：`runtime/adapters/mujoco/adapter.py`（`MuJoCoAdapter`）；
- 场景生成：`runtime/adapters/mujoco/scene.py`（按 `RobotModel` 生成 MJCF 字符串）；
- 示例/实验：`examples/mujoco_simulation_example.py`；
- MCP 模式：`python -m robot_skill_mcp --mode simulation`（显式开启，默认仍为 offline）。

说明：顶层复合技能 `workflow.pick_and_place` 的结果是编排计算（`Provenance.computation`），
其兼容字段 `result.source` 按库既有约定为 `mock`；但 `result.provenance.adapter_source=simulation`，
且内部实际执行动作的 controller 子技能 provenance 为 `execution_source=simulation`、
`validation_environment=simulation`。不要仅凭顶层旧兼容字段判断执行来源。