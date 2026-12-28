# runtime — 运行基础设施

状态：**已实现**（Mock 适配器、MuJoCo 平面臂简化仿真适配器与离线/Mock/显式 simulation MCP 执行）。包含统一机器人本体抽象、
Mock/MuJoCo 适配器、技能注册、执行调度与上下文；技能自动生成和验证评估仍是扩展位。

| 子目录 | 状态 | 内容 |
|---|---|---|
| `interfaces/` | 已实现 | `RobotAdapter` 抽象接口 |
| `adapters/mock/` | 已实现 | `MockRobotAdapter`：关节/末端读写、运动、夹爪、轨迹、急停、来源标记 |
| `registry/` | 已实现 | `SkillRegistry`：注册/检索/describe/依赖检查/环检测 |
| `executor/` | 已实现 | `SkillContext`、`SkillExecutor`：校验/依赖/异常归一/计时/日志 |
| `robot_models/` | 已实现 | `RobotModel` 的两种运动学类型及 [URDF/MJCF 串联链导入](robot_models/README.md) |
| `adapters/mujoco/` | 已实现（简化仿真） | `MuJoCoAdapter`：平面臂、刚体方块、weld 抓取、overview/top/wrist 相机，`source=simulation`；无垂直升降/接触摩擦 |
| `evaluation/` | 未实现 | 技能生命周期验证状态机仅为设想 |
| `synthesis/` | 未实现 | 技能自动生成与演化仅为设想 |

机器人实时控制、安全保护、急停及硬件驱动由受信任的运行时模块负责；禁止 Agent
生成代码绕过安全控制、关节限位、速度限制、碰撞检查和执行授权机制。
`runtime/` 不包含真实硬件驱动，所有执行结果必须保留 `Provenance` 来源。
