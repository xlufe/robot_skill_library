# Robot Skill Library — 分层机器人技能库

面向具身智能 Agent 的通用机器人技能库，参考 Code as Policies (CaP) 与 CaP-X 的代码生成、技能合成与复用思想。

## 架构主线

- **L1 基础计算技能**由工程师实现和验证，为坐标变换、正逆运动学等计算提供可靠结果。
- **L2 通用原子功能技能**由工程师建设，可随机器人能力和任务需求扩展。上层可独立调用目标选择、轨迹规划、抓取或放置验证等功能。
- **L3 开放的高层复合原语**未来优先由 LLM 根据任务自主生成、组合和封装。经过验证的高层程序可注册为 L3 技能，供后续任务检索和复用。

感知、决策、规划、执行、反馈是五个技能分类。上层程序可按任务自由组合任意适用的 L1/L2 技能，自定义函数、调用顺序、循环、条件分支和反馈逻辑。每次调用仍须满足数据类型、单位、坐标系、机器人硬限位、能力与安全检查，并保留结果来源。

Cube Lift、Pick-and-Place 和 Cube Stack 保留为组合示例、集成测试和实验基线。未来生成的程序可使用不同的步骤和恢复策略。[详细架构](docs/项目说明.md) · [组合示例](workflows/README.md) · [技能描述接口](runtime/registry/README.md)

## 当前状态（按实际实现，不按历史批次）

- **注册技能 78 个**（唯一 Skill ID）：
  - **Common L1 28 个**：数学 3、几何 10、平面运动学 5、3D 串联链运动学 4、数值验证 6。
  - **五大能力域 L2 原子技能 46 个**：感知 16、决策 4、规划 8、执行 7、反馈 11。
  - **L3 技能 4 个**：`decision.generate_task_sequence`、Cube Lift、Pick-and-Place、Cube Stack。
- 提供统一数据类型、技能注册/检索/执行接口、Mock 适配器、MuJoCo 平面臂简化仿真适配器、MCP stdio 接口与示例。
- 默认示例与集成测试仍使用 `source=mock`；`MuJoCoAdapter` 在 MuJoCo 3.8.1 中执行平面臂
  组合任务并输出 `source=simulation`（Pick-and-Place 等，见
  [`docs/MuJoCo仿真验证报告.md`](docs/MuJoCo仿真验证报告.md)）。
- 仿真是**简化平面模型**（weld 抓取、连杆关闭碰撞、无垂直升降/力控）；提供 `overview` / `top` / `wrist`
  三个 MuJoCo 相机，可离屏渲染截图或打开交互式 viewer；**仍没有接触摩擦抓取、
  三维堆叠/抬升仿真验证，也没有真实硬件验证**。
- 核心技能库**没有集成自主 LLM Agent**；`llm_mcp_experiments/` 是独立的实验模块。
  其中的任务级 Agent（`task_agent.py`）通过 MCP 完成技能检索、Metadata 读取、
  多技能编排、失败诊断与有限恢复，默认只开放纯计算技能，Mock 动作需显式 opt-in；
  它不修改技能算法，也不属于核心库的 L3 自动生成能力。

## Common 算法与 MCP 检索接口扩展（第三批）

- Common L1 技能 12 → **28**：新增 SE(3) 组合/求逆/转换 6 个、数值验证 6 个、
  3D 串联链运动学 4 个（`forward_kinematics_3d`、`inverse_kinematics_3d`、
  `compute_jacobian_6d`、`check_reachability_3d`）。
- `normalize_vector`/`transform_points` 支持单条与批量 Shape 兼容（批量调用把 N 次
  MCP 往返降为 1 次）。
- `search_skills` 支持 skill_id/name/description/tags 加权检索、category 筛选、
  相关性排序与 top_k，空 query 不返回全部技能、无匹配明确返回空结果。
- `get_skill_metadata` 新增 compact/full 双模式；错误返回统一为 7 类 `error_code`
  （含 message/details/skill_id/recoverable）。
- 性能与接口对比见 `docs/Common算法与MCP接口优化报告.md`，测试结果见 `docs/测试报告.md`。

## 第一批通用几何与模型导入

[本地导入 URDF/MJCF](runtime/robot_models/README.md) 生成现有串联链模型。[相机与点云技能](skills/perception/README.md) 使用外部提供的内外参、深度和点云。原 estimate_object_pose 保持快照查询语义。新几何估计只描述可见样本。算法依据和实测结果见[第一批报告](docs/integration_batches/batch1/implementation_report.md)。根目录 l2_skills.py 是旧 39 项的独立导出，当前数量以注册表为准。

## Skills 层 L2 原子技能（46 个）

- 感知（16）：`detect_object`、`estimate_object_pose`、`get_scene_state`、
  `estimate_object_dimensions`、`estimate_robot_state`、`pixel_to_world_point`、
  `depth_to_point_cloud`、`segment_object`、`detect_contact`、
  `project_points`、`unproject_pixels`、`voxel_downsample`、`pass_through_filter`、
  `remove_outliers`、`segment_plane`、`estimate_object_geometry_from_points`。
- 决策（4）：`select_target_object`、`select_grasp_strategy`、
  `select_skill`、`decide_recovery_action`。
- 规划（8）：`compute_grasp_pose`、`solve_constrained_ik`、`plan_trajectory`、
  `compute_lift_pose`、`compute_target_pose`、`compute_placement_pose`、
  `plan_cartesian_trajectory`、`check_collision`。
- 执行（7）：`move_to_pose`、`execute_trajectory`、`grasp`、`place`、
  `move_to_joints`、`open_gripper`、`close_gripper`。
- 反馈（11）：`verify_grasp`、`verify_placement`、`verify_stack`、`verify_lift`、
  `diagnose_failure`、`compare_scene_changes`、`verify_target_pose`、
  `evaluate_task_success`、`detect_object_slippage`、`detect_collision_event`、
  `verify_insertion`。

最近新增的 5 个可行技能均为纯计算/几何/Mock 观察实现，不修改 `RobotAdapter`：

| 技能 | 实际能力 | 明确边界 |
|---|---|---|
| `perception.segment_object` | 对调用方提供的 `(N,3)` 点云做欧氏聚类（空间哈希 + BFS） | 不是 RGB 图像语义/实例分割 |
| `perception.detect_contact` | 对调用方提供的六维力/力矩读数做阈值判定 | 不采集力觉/触觉传感器 |
| `planning.check_collision` | 物体级 OBB 两两 SAT + 可选末端球体检查 | 不检查机器人连杆网格、自碰撞或真实避障 |
| `feedback.detect_collision_event` | 比较执行前后物体包围盒碰撞对，报告新增/解除/持续 | 不是真实碰撞传感器事件流 |
| `feedback.verify_insertion` | 按同轴度、横向偏移与插入深度做几何验证 | 不执行 push/pull/insert 装配动作 |

## 快速开始

```bash
cd robot_skill_library
python3 -m pip install -e ".[test]"   # 含 mcp + openai，用于完整测试
python3 tests/run_tests.py            # 运行测试并生成报告
python3 -m examples.registry_example        # 注册与检索示例
python3 -m examples.mock_adapter_example    # Mock 适配器示例
python3 -m examples.fk_ik_example           # FK/IK 示例
python3 -m examples.pick_and_place_example  # 复合技能示例
python3 -m examples.mujoco_simulation_example  # MuJoCo 仿真实验（需已安装 mujoco）
python3 -m examples.mujoco_camera_example      # MuJoCo 相机截图（--viewer 打开交互窗口）
```

- 仅需运行技能库与基础测试时，安装 `pip install -e .` 即可（numpy + PyYAML）。
- MuJoCo 仿真适配器为可选能力，需额外安装 `mujoco`（本次验证版本 3.8.1）；
  未安装时核心库与 `tests/simulation` 以外测试不受影响。
- MCP Server 额外依赖 `mcp`；LLM-MCP 实验额外依赖 `openai`，见 `llm_mcp_experiments/requirements.txt`。
- 测试运行器优先使用已安装的 PyYAML；仅当确认无法导入时才注入
  `llm_mcp_experiments/_yaml_shim`，并在报告中记录本次采用的来源。
- 必须从项目根目录运行（用 `python3 -m examples.xxx`），否则相对导入会失败。

## 目录导览

- `core/` — 统一数据类型与异常（全局契约）
- `skills/` — 五大能力域技能实现
- `common/` — 跨领域复用的基础计算（28 个 L1 技能），含 `kinematics/core_3d.py` 与 `kinematics/skills_3d.py`
- `runtime/` — 机器人适配、注册与执行
- `robot_skill_mcp/` — MCP stdio 服务、catalog、codec 与执行上下文
- `workflows/` — 三个 Python 组合示例与实验基线
- `configs/` — 扩展位（机器人/技能 YAML 配置尚未实现）
- `tests/` — 单元 / 集成 / LLM-MCP 实验测试
- `examples/` — 可运行任务示例；`examples/experiments/` 为实验版本归档与 manifest
- `docs/` — 架构说明、审计与测试报告

## 验证状态说明

| 状态 | 当前情况 |
|---|---|
| 接口已实现 | 数据类型、注册/检索/执行、Mock Adapter、MuJoCoAdapter、MCP 9 个工具（offline / mock / simulation 模式） |
| 算法已实现并有数值测试 | Common 数学/几何/运动学/验证、平面 IK/FK/Jacobian、轨迹时间参数化 |
| Mock 验证 | 五大域技能、三个工作流、执行层安全校验；均 `source=mock` |
| 物理仿真验证 | **平面臂简化仿真已开展**：MuJoCo 3.8.1 中 Pick-and-Place、运动精度、FK 一致性与能力拒绝路径通过，相机 `overview`/`top`/`wrist` 离屏渲染与截图可用；接触摩擦抓取、垂直升降/堆叠、视觉感知接入与力控未验证（见 [`docs/MuJoCo仿真验证报告.md`](docs/MuJoCo仿真验证报告.md)） |
| 真实硬件验证 | **未开展**（无真实适配器与标定数据） |

严禁以空函数或占位实现冒充已完成功能；已实现、已测试、仅 Mock 验证、仿真验证、硬件验证在上述表格与各子目录 README 中明确区分。详细交付清单、核心接口说明与未实现清单见 `docs/项目说明.md`。
