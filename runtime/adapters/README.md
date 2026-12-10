# runtime/adapters — 机器人与仿真适配器

状态：**Mock 适配器已实现**；MuJoCo 与真实硬件适配器**未实现**。

- `interfaces/robot_adapter.py` 定义统一 `RobotAdapter` 抽象接口。
- `mock/` 提供 `MockRobotAdapter`，用于无硬件时的开发、示例和集成测试；
  其执行结果 `source=mock`，不得冒充真实机器人验证。
- `mujoco/` 只有扩展位说明，未实现 `MuJoCoAdapter`；接入需用户提供具体仿真
  模型/场景与任务定义。

通过适配器机制接入不同厂商 SDK 与仿真平台；技能层只依赖统一接口。当前**没有**
真实厂商 SDK 适配器，也**没有**物理仿真验证。无硬件时使用 Mock Adapter 与接口
级测试，不得将模拟结果标记为真实机器人验证结果。
