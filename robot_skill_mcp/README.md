# robot_skill_mcp — MCP stdio 接口

状态：**已实现**（离线/Mock/显式 MuJoCo 仿真模式）。把技能库暴露为 MCP Server，让上层 Agent 通过
`search_skills` / `get_skill_metadata` / `execute_skill` 等工具检索和使用技能。
本模块只做协议适配与上下文管理，不实现技能算法，也不含真实机器人驱动。

## 模块职责

| 文件 | 职责 |
|---|---|
| `service.py` | `SkillService`：每个 Connection 一个服务实例，管理 `ContextEntry`（独立执行器、锁、关闭标志、并发 run）、`RunRecorder` 与执行 Trace；`RecordingExecutor` 在每次调用前后记录步骤、父子关系与结果，支持嵌套复合技能 |
| `catalog.py` | 把 `SkillMetadata` 转换为 Agent 可读契约：`list_skills`、`search_skills`（词边界加权、能力分类与安全停机复位能力边界提示）、`get_skill_metadata`（`full` / `compact`，含离线可用性与参数说明）、示例输入、中文 category 别名 |
| `diagnostics.py` | 为 `execute_skill` 生成五层状态语义（`mcp_call_succeeded` / `numerical_converged` / `controlled_joints_static_limits` / `whole_body_dynamic_safety=not_evaluated` / `task_completed=not_evaluated`）、六类失败分类、受控关节覆盖范围、未检查项与静态限位裕量 |
| `replay.py` | 独立离线 MCP 回放与按 `tool` / `skill_id` 分层的前后对比统计（配套 CLI：`scripts/mcp_replay_stats.py`） |
| `codec.py` | JSON 边界：编码 ndarray/Enum/非有限浮点；解码时只允许显式声明的数据类型（`Pose`、`JointVector`、`Trajectory`、`ObjectState`、`WorldState`、`RobotModel` 等）通过 `$type` 重建，并做输入校验与敏感字段脱敏 |
| `__main__.py` | 用 `FastMCP` 注册 9 个工具（`list_skills`、`search_skills`、`get_skill_metadata`、`create_context`、`close_context`、`execute_skill`、`get_robot_state`、`get_world_state`、`get_execution_trace`），以 stdio 启动；工具级异常统一为结构化错误对象 |
| `server.ini` | 默认 `execution_mode = offline`；启动时强制要求该配置 |

## 与注册表/执行器的关系

- `service.default_registry()` 注册 `examples._setup.ALL_CLASSES` 中的 78 个技能。
- 每次 `execute_skill` 经 `SkillRegistry` 查找元数据，再交给 `SkillExecutor`；
  `service.py` 的 `RecordingExecutor` 子类只增加 Trace 与后端可用性检查，
  不改变技能算法或执行器契约。
- `context` 隔离机器人适配器、世界状态与执行器；`offline` 模式不附加
  `RobotAdapter`，机器人动作会返回 `UNSUPPORTED_OPERATION`，不会伪造执行。

## 依赖与启动

```bash
python -m pip install -e ".[mcp]"    # 或 pip install -e ".[test]" 含 openai
python -m robot_skill_mcp            # 读取 robot_skill_mcp/server.ini，stdio 传输
python -m robot_skill_mcp --mode mock        # 显式注入独立 Mock 后端（任务级场景测试）
python -m robot_skill_mcp --mode simulation  # 显式注入独立 MuJoCo 平面臂仿真后端
# 或安装后：
robot-skill-mcp
```

- 默认 `offline`；`--mode mock` / `--mode simulation` 必须显式传入，分别注入
  `MockRobotAdapter`（`source=mock`）或 `MuJoCoAdapter`（`source=simulation`）。
  offline 不会自动回退到任何机器人后端。
- 可选依赖：`mcp>=1.26,<2`（见根 `pyproject.toml` 的 `mcp` extra）；`--mode simulation`
  额外需要 `mujoco`；`--mode mock` 不需要。
- 客户端连接与工具示例见 [`docs/MCP连接指南.md`](../docs/MCP连接指南.md)。
- `--mode simulation` 为平面臂简化仿真（weld 抓取、无垂直升降/接触摩擦；相机为 Python 侧渲染接口），
  仍未提供真实硬件后端；详见 [`docs/MuJoCo仿真验证报告.md`](../docs/MuJoCo仿真验证报告.md)。

新增 7 个几何技能通过原 search_skills、get_skill_metadata、execute_skill 和 get_execution_trace 调用。离线模式使用 computation 来源，测试用例见 tests/integration/test_mcp_new_skills.py。模型文件导入只在 Python 侧提供。传输数组要求有限数值。执行成功后仍需检查 valid 或 valid_mask。
