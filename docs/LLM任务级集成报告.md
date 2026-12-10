# LLM 任务级集成报告（第七阶段 A）

> 基线：`robot_skill_library(4).zip` 对应的当前工作区。
> 范围：任务级技能发现、Metadata 使用、多技能编排、失败诊断与有限恢复、
> Trace/provenance 审计、安全白名单、MuJoCo 接口准备。
> 未修改：FK/IK/Jacobian、`MoveToPoseSkill`、`ComputeTargetPoseSkill`、
> `RobotModel` 字段、现有 MCP 工具签名、`RobotAdapter` 方法签名、已有技能与测试。
> 未执行 Git commit；未实现 MuJoCo 或真实硬件控制。

## 1. 修改文件清单

| 文件 | 变更 |
|---|---|
| `llm_mcp_experiments/task_policy.py` | 新增：分级技能白名单、MCP 调用守卫、检索→Metadata→执行顺序强制、恢复次数上限 |
| `llm_mcp_experiments/task_agent.py` | 新增：TaskAgent、TaskRecord、任务状态派生、provenance 一致性检查 |
| `llm_mcp_experiments/task_scenarios.py` | 新增：空间计算、抓取放置、规划、不可达、缺失物体、抓取失败、双臂不支持场景 |
| `llm_mcp_experiments/run_task_scenarios.py` | 新增：真实 LLM 场景运行器，保存完整任务记录 |
| `llm_mcp_experiments/live_task_check.py` | 新增：真实 LLM API 验收测试（需显式 `RSL_LIVE_LLM=1`） |
| `llm_mcp_experiments/test_task_agent.py` | 新增：20 项离线策略/记录/MCP 集成测试 |
| `llm_mcp_experiments/mcp_bridge.py` | 允许显式传入 MCP Server 启动参数（默认行为不变） |
| `llm_mcp_experiments/config.py` | 修正 `real_yaml_available()`：不把内置 shim 误判为真实 PyYAML，保证 MCP 子进程正确注入 shim |
| `robot_skill_mcp/__main__.py` | 新增显式 `--mode offline|mock`；默认仍为 offline，无自动回退 |
| `robot_skill_mcp/backends.py` | 新增：显式 Mock 后端工厂（独立 MockRobotAdapter + 固定桌面场景） |
| `robot_skill_mcp/README.md`、`llm_mcp_experiments/README.md`、根 `README.md` | 同步任务级 Agent、白名单、mock 模式与测试说明 |

## 2. LLM 与 MCP 架构

```text
用户任务
  │
  ▼
TaskAgent (task_agent.py)
  │  system prompt: 先检索→读 Metadata→create_context→execute→读 Trace
  ▼
PolicyBridge (task_policy.py)          ← 白名单 / 顺序 / 恢复上限 / 模式检查
  │  过滤 search/list 结果；拒绝未授权或未读契约的执行
  ▼
LlmAgent (llm_agent.py)                ← 现有 OpenAI 兼容工具调用循环
  │  OpenAI function calling
  ▼
McpBridge (mcp_bridge.py)              ← 官方 MCP Client，stdio
  │  9 个工具，签名不变
  ▼
Robot Skill MCP Server (robot_skill_mcp)
  │  SkillService → SkillRegistry + RecordingExecutor + SkillContext
  ▼
L1/L2/L3 技能；offline 仅计算；mock 为显式注入的内存后端
```

- **复用**：`LlmAgent`、`McpBridge`、`SkillService`、`SkillRegistry`、
  `SkillExecutor`、Context 隔离、执行 Trace、provenance 均沿用现有实现。
- **不重复实现** MCP 通信、编解码、上下文或注册表。
- 每个技能调用保留 `run_id`；`get_execution_trace(run_id)` 返回步骤的
  `index/parent`，可还原父子调用关系。
- 任务记录另存 `selected_skills/skill_metadata/execution_steps/step_results/
  failure_reason/recovery_attempts/final_status/provenance`。

## 3. 技能白名单与安全机制

`SYSTEM_B` 原有 `config.ALLOWED_SKILL_PREFIXES = ("common.",)` 保持不变，继续用于
“生成代码”实验。任务级 Agent 使用独立、显式的分级白名单：

| 层级 | 数量 | 默认 | 说明 |
|---|---:|---|---|
| `COMPUTE_SKILLS` | 51 | 开放 | 28 个 Common L1 + 无状态感知 4 + 决策 5 + 规划 8 + 无状态反馈 6 |
| `MOCK_STATE_SKILLS` | 10 | 关闭 | 需要 WorldState/RobotAdapter 的感知与验证 |
| `MOCK_EXECUTION_SKILLS` | 5 | 关闭 | `move_to_pose`、`move_to_joints`、`execute_trajectory`、`grasp`、`place` |
| `MOCK_GRIPPER_SKILLS` | 2 | 关闭 | 夹爪原语，需额外开关 |
| `WORKFLOW_SKILLS` | 3 | 关闭 | L3 基线，需额外开关 |

强制规则（在 `PolicyBridge` 中实现，不依赖提示词自觉）：

1. `search_skills`/`list_skills` 结果只保留白名单技能；
2. 未通过检索发现的技能不能读取 Metadata（`SEARCH_REQUIRED`）；
3. 未读取 Metadata 的技能不能执行（`METADATA_REQUIRED`）；
4. 非白名单技能不能执行（`SKILL_NOT_ALLOWED`）；
5. offline 模式不能执行需要状态/动作的技能（`MODE_NOT_ALLOWED`）；
6. 连续失败后的恢复调用达到上限即拒绝（`RECOVERY_LIMIT_REACHED`）；
7. 一次成功恢复后重置连续失败计数，正常后续调用不受预算影响。

offline 行为保持不变：MCP Server 默认 `offline`，`create_context` 不附加
`RobotAdapter`，机器人动作返回 `UNSUPPORTED_OPERATION`，不会自动回退到 Mock。
Mock 场景必须显式启动 `python -m robot_skill_mcp --mode mock`，结果标记
`source=mock` / `execution_mode=mock` / `validation_environment=mock_scene`。

## 4. 任务级编排流程

1. LLM 用 `search_skills` / `list_skills` 检索，只能看到白名单技能。
2. 用 `get_skill_metadata(mode="compact")` 读取输入输出、单位、坐标系、
   前置条件和不支持条件；必要时再读 `full`。
3. `create_context` 创建并复用上下文。
4. 按依赖顺序调用 `execute_skill`，把前一技能输出作为后一技能输入。
5. 读取 `result.status/outputs/run_id/provenance`，区分“调用完成”“规划成功”
   “执行成功”“任务完成”。
6. 失败时读取 `error.error_code/message/details`，用
   `get_execution_trace(run_id)` 查看真实调用链，用
   `decision.decide_recovery_action` 判断 retry/replan/abort。
7. 达到恢复上限或无可行方案时停止，输出结构化 `task_status`。

## 5. 三个任务场景的实际结果

真实 LLM：DeepSeek `deepseek-flash`（`https://api.deepseek.com`），
关闭 thinking，temperature 0.3。完整记录保存在
`llm_mcp_experiments/_runs/task_agent/*.json`。

| 场景 | 模式 | 最终状态 | 读取/执行技能数 | 执行步数 | 恢复 | 拒绝 | 轮数 | provenance 问题 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| 空间计算（spatial） | offline | `planned` | 7 | 6 | 0 | 0 | 10 | 0 |
| 抓取放置（pick_place） | mock | `success` | 17 | 18 | 1 | 0 | 25 | 0 |
| 仅规划（pick_place_plan_only） | mock | `planned` | 8 | 11 | 0 | 2 | 15 | 0 |
| 不可达目标（recovery_unreachable） | mock | `failed` | 7 | 5 | 1 | 0 | 12 | 0 |
| 缺失物体（recovery_missing_object） | mock | `failed` | 3 | 3 | 1 | 0 | 11 | 0 |
| 抓取验证失败（recovery_grasp_failure） | mock | `failed` | 3 | 4 | 2 | 0 | 14 | 0 |
| 双臂不支持（unsupported_two_hand） | offline | `unsupported` | 2 | 0 | 0 | 0 | 7 | 0 |

要点：

- **空间计算**：LLM 自主组合 `planning.compute_target_pose`、
  `pose_to_transform`、`transform_compose`、`transform_to_pose`、
  `common.verification.pose_error`，得到 `[0.4, 0.15, 0.02] m`，并独立验证。
- **抓取放置**：检索并组合目标选择、抓取策略、抓取位姿、放置位姿、
  IK、轨迹、执行、抓取/放置验证；执行结果携带 `provenance.execution_source=mock`，
  没有被描述为物理仿真或硬件成功。
- **不可达**：`common.kinematics.check_reachability` 返回 `reachable=false`，
  `inverse_kinematics` 失败，Agent 调用 `decide_recovery_action` 后停止，未谎报成功。
- **缺失物体**：`execution.grasp` 返回 `object_id` 细节，Agent 诊断后停止。
- **抓取验证失败**：先失败后恢复 2 次，达到预算后 `failed`。
- **双臂不支持**：只读 Metadata，未执行任何技能，报告 `unsupported`。
- 规划场景出现 2 次 `METADATA_REQUIRED` 拒绝，Agent 随后读取 Metadata 并成功执行，
  证明“先读契约再执行”在 MCP 层真实生效，而非仅靠提示词。
- 抓取放置曾有一次早期运行因“恢复预算把成功后的额外验证也算作重试”被判为
  `failed`；修正为“连续失败才消耗恢复预算，一次成功恢复后重置”后重跑，
  最终结果为 `success`。早期记录保留在 `_runs/task_agent/` 便于审计。

## 6. 技能发现与 Metadata 使用

- 每次运行先调用 `search_skills`/`list_skills`；检索结果由 `PolicyBridge`
  按白名单过滤，并返回 `policy.allowed_skill_count/hidden_skill_count`。
- Metadata 读取覆盖输入类型、单位、坐标系、默认值、范围、scope、前置/不支持条件。
- 未授权或未检索的 Metadata/执行请求被结构化拒绝并记录在 `denials`。
- `test_task_agent.py` 覆盖：检索过滤、Metadata 前置、执行前置、未授权拒绝、
  offline 动作拒绝、恢复上限。

## 7. Trace 与 provenance

- 每个 `execute_skill` 返回 `run_id`；`get_execution_trace(run_id)` 返回
  `steps[index, parent, skill_id, inputs, status, ...]`。
- Mock MCP 测试用 `workflow.pick_and_place` 验证父子关系：根步骤 `parent=None`，
  子技能 `parent=0`，共 16 步。
- 失败调用同样保留 Trace（不可达 IK 的步骤可查）。
- 纯计算 provenance：`execution_source=computation`；
  Mock 动作：`execution_source=mock`、`execution_mode=adapter`、
  `validation_environment=mock_scene`。
- `validate_record_provenance()` 检查 mock/simulation/hardware 标记一致性；
  本次全部场景问题数为 0。

## 8. 安全限制验证

| 要求 | 验证方式 | 结果 |
|---|---|---|
| LLM 不直接访问厂商 SDK | 只暴露 MCP 9 工具 | 通过 |
| 不绕过 SkillExecutor | 执行只经 `execute_skill` → SkillExecutor | 通过 |
| 不直接修改 RobotModel | 工具输入仅数据类型解码，无写入入口 | 通过 |
| 不绕过关节限位 | 技能/执行层既有校验保留 | 通过（未改动） |
| 不绕过急停与安全检查 | Mock/Adapter 接口原样保留 | 通过（未改动） |
| 生成代码不能获得机器人控制权 | 任务 Agent 不使用 code_runner；仅 MCP 调用 | 通过 |
| 不把进程隔离描述为安全沙箱 | 沿用 best-effort 说明 | 通过 |
| Mock 不冒充仿真/硬件 | provenance 校验 + 记录 | 通过 |
| offline 不回退 Mock | `test_offline_rejects_robot_action` | 通过 |
| 未授权技能不可调用 | `SKILL_NOT_ALLOWED` 测试与场景 | 通过 |

## 9. 测试结果

| 类别 | 数量 / 结果 | 说明 |
|---|---|---|
| 默认离线全量 | **906 项通过，0 失败/错误/跳过，退出码 0** | 单元 429、集成 405、LLM-MCP 72 |
| 新增任务级离线测试 | 21 项通过 | 策略、记录、offline/mock MCP、Trace、Context 隔离 |
| 真实 LLM API 测试 | `live_task_check.py` 2 项通过 | 需 `RSL_LIVE_LLM=1`，不计入默认全量 |
| 真实场景运行 | 7 个场景完成 | 记录保存在 `_runs/task_agent/` |
| 物理仿真测试 | 0 | 未接入 MuJoCo |
| 真实硬件测试 | 0 | 未接入硬件 |

环境：已安装 PyYAML 6.0.4、mcp 1.x、openai 2.26.0；全量测试在真实 PyYAML 下通过。
同时保留 `llm_mcp_experiments/_yaml_shim` 作为无 PyYAML 环境的回退，并修正了
“shim 被误判为真实 PyYAML，导致 MCP 子进程导入失败”的问题；两条路径均有测试覆盖。

## 10. MuJoCo 接口差距

现有 `RobotAdapter` 已覆盖：`source`、`robot_model`、关节位置/速度读取、
末端位姿读取、关节/笛卡尔运动、轨迹执行、夹爪开合、完整状态、急停。
时间戳由 `JointVector.timestamp` / `Pose.timestamp` 表达，可满足新鲜度校验。

**缺少的能力（不在现有签名内）**：

| 能力 | 现状 | 兼容设计建议 |
|---|---|---|
| 模型映射 | `robot_model` 已有，`serial_chain`/`planar_revolute` 可用 | 用 URDF/MJCF 生成 `JointModel` 元组，保持字段不变 |
| 仿真重置 | Mock 有 `reset()`，非接口方法 | 新增可选 `SimulationControl` 协议：`reset_scene()` |
| 场景物体状态 | Mock 有 `set_objects/get_object/list_objects`，非接口 | 可选 `SceneQuery` 协议：`get_object_states()` |
| 接触/碰撞反馈 | 无 | 可选 `ContactFeedback` 协议：`get_contacts()` |
| 仿真步进/时间 | 无 | 可选 `SimulationControl.step(dt)` / `sim_time()` |
| 夹爪物理参数 | 只有开合结果 | 在模型/配置中声明宽度、力上限、接触几何 |
| 轨迹跟踪反馈 | 只有执行结果 | 可选 `get_trajectory_error()`，不修改现有方法 |

**兼容原则**：不修改 `RobotAdapter` 现有抽象方法；MuJoCoAdapter 同时实现
`RobotAdapter` 与上述可选 `typing.Protocol`，技能通过能力检测使用，
未实现时明确报 `unsupported`。

## 11. 下一阶段 MuJoCo 接入所需资产

1. **机器人模型**：URDF 或 MJCF；关节名称、类型、轴、零位、限位、速度/力矩上限；
   连杆几何、质量、惯性、碰撞体。
2. **夹爪模型**：开合范围、驱动方式、夹持点/接触几何、最大夹持力。
3. **场景资产**：桌面/地面尺寸与位姿、物体 mesh 与尺寸、初始位姿、摩擦/接触参数。
4. **任务定义**：物体 ID、目标位姿、成功判据、允许的初始状态范围。
5. **控制配置**：控制模式（位置/速度/力矩）、控制周期、时间步长、求解器参数。
6. **安全配置**：关节/速度/力矩硬限位、急停行为、工作空间限制。
7. **可选视觉配置**：相机内参/外参、分辨率、深度噪声模型（若接入真实感知）。
8. **反馈配置**：接触力阈值、碰撞检测开关、轨迹跟踪容差。

## 12. 尚未解决的问题

- 真实 LLM 输出具有随机性；场景结果记录的是本次运行，不是稳定成功率。
- 任务 Agent 只调用现有 L1/L2/L3 技能，不自动生成新技能或新工作流代码。
- `PolicyBridge` 的白名单是静态清单，新增技能需人工审查后加入。
- Mock 仍然是内存状态模拟，不做重力、碰撞、摩擦或物理稳定性。
- 未做多轮长任务的记忆压缩、预算成本控制或并发任务调度。
- MuJoCo 仅完成差距分析与兼容设计，未写适配器；真实设备仍未接入。
