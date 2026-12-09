# Robot Skill Library — 分层机器人技能库

面向具身智能 Agent 的通用机器人技能库，参考 Code as Policies (CaP) 与 CaP-X 的代码生成、技能合成与复用思想。

## 架构主线

- **L1 基础计算技能**由工程师实现和验证，为坐标变换、正逆运动学等计算提供可靠结果。
- **L2 通用原子功能技能**由工程师建设，可随机器人能力和任务需求扩展。上层可独立调用目标选择、轨迹规划、抓取或放置验证等功能。
- **L3 开放的高层复合原语**未来优先由 LLM 根据任务自主生成、组合和封装。经过验证的高层程序可注册为 L3 技能，供后续任务检索和复用。

感知、决策、规划、执行、反馈是五个技能分类。上层程序可按任务自由组合任意适用的 L1/L2 技能，自定义函数、调用顺序、循环、条件分支和反馈逻辑。每次调用仍须满足数据类型、单位、坐标系、机器人硬限位、能力与安全检查，并保留结果来源。

Cube Lift、Pick-and-Place 和 Cube Stack 保留为组合示例、集成测试和实验基线。未来生成的程序可使用不同的步骤和恢复策略。[详细架构](docs/项目说明.md) · [组合示例](workflows/README.md) · [技能描述接口](runtime/registry/README.md)

## 当前阶段（第一阶段 MVP — 已完成）
- 只实现技能库本身，**未引入 LLM / Agent / 自动技能生成 / VLA / 强化学习**。
- 已实现统一数据类型、技能注册与执行接口、Mock 适配器、公共计算技能、五大能力域技能和三个基线工作流。
- 可通过 `registry.list_all()` 查询当前注册的技能。
- 仿真平台规划为 MuJoCo，具体环境与任务由用户提供后接入；当前全部结果 `source=mock`。
- 目标机器人由用户提供后建立具体 RobotModel，当前使用平面测试模型。

## Common 算法与 MCP 检索接口扩展（第三批）
- Common L1 技能 12 → **24**：新增 SE(3) 组合/求逆/转换 6 个、数值验证 6 个；
  `normalize_vector`/`transform_points` 支持单条与批量 Shape 兼容（批量调用把 N 次
  MCP 往返降为 1 次）。
- `search_skills` 支持 skill_id/name/description/tags 加权检索、category 筛选、
  相关性排序与 top_k，空 query 不返回全部技能、无匹配明确返回空结果。
- `get_skill_metadata` 新增 compact/full 双模式；错误返回统一为 7 类 `error_code`
  （含 message/details/skill_id/recoverable）。
- 性能与接口对比见 `docs/Common算法与MCP接口优化报告.md`，测试结果见 `docs/测试报告.md`。

## Skills 层 L2 原子技能补全（第四批）
- 五大能力域原子技能 19 → **35**（注册表总数 50 → 66）：新增感知 4、决策 2、
  规划 3、执行 3、反馈 4，均按现有 Mock/规则/纯计算能力实现并注册，不引入占位函数。
- 感知：`estimate_object_dimensions`、`estimate_robot_state`、`pixel_to_world_point`、
  `depth_to_point_cloud`。
- 决策：`select_skill`（注册表加权检索）、`decide_recovery_action`（retry/replan/abort）。
- 规划：`compute_target_pose`、`compute_placement_pose`、`plan_cartesian_trajectory`
  （五阶位置插值 + 四元数 slerp）。
- 执行：`move_to_joints`、`open_gripper`、`close_gripper` 原语。
- 反馈：`compare_scene_changes`、`verify_target_pose`、`evaluate_task_success`、
  `detect_object_slippage`。
- 未实现的视觉分割、力控、碰撞检测、装配操作、双臂与 VLA 在 `docs/项目说明.md`
  未实现清单与各子域 README 中显式列出。

## 快速开始
```bash
cd robot_skill_library
python3 tests/run_tests.py           # 运行测试并生成报告
python3 -m examples.registry_example       # 注册与检索示例
python3 -m examples.mock_adapter_example   # Mock 适配器示例
python3 -m examples.fk_ik_example          # FK/IK 示例
python3 -m examples.pick_and_place_example # 复合技能示例
```

> 注意：必须从项目根目录运行（用 `python3 -m examples.xxx`），否则相对导入会失败。

## 目录导览
- `core/` — 统一数据类型与异常（全局契约）
- `skills/` — 五大能力域技能实现
- `common/` — 跨领域复用的基础计算
- `runtime/` — 机器人适配、注册与执行，以及为技能演化预留的扩展位置
- `workflows/` — 三个 Python 组合示例与实验基线
- `configs/` — 机器人配置与技能元数据
- `tests/` — 单元 / 集成 / 仿真测试
- `examples/` — 可运行任务示例
- `docs/` — 架构说明与技能开发规范

## 说明
第一阶段代码已全部实现并测试通过。严禁以空函数或占位实现冒充已完成功能；已实现 / 待实现 / 仅 Mock 验证 / 仿真验证 / 硬件验证须清晰区分。

详细交付清单、核心接口说明、未实现清单与下一阶段建议见 `docs/项目说明.md`。

