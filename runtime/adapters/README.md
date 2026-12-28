# runtime/adapters — 机器人与仿真适配器

状态：**Mock 适配器与 MuJoCo 平面臂简化仿真适配器已实现**；真实硬件适配器**未实现**。

- `interfaces/robot_adapter.py` 定义统一 `RobotAdapter` 抽象接口。
- `mock/` 提供 `MockRobotAdapter`，用于无硬件时的开发、示例和集成测试；
  其执行结果 `source=mock`，不得冒充真实机器人验证。
- `mujoco/` 提供 `MuJoCoAdapter` 与按 `RobotModel` 生成场景的能力，执行结果
  `source=simulation`。当前为平面臂 + 刚体方块 + weld 抓取的简化仿真：
  不模拟接触摩擦抓取、不支持垂直升降，机械臂连杆关闭碰撞；提供 overview/top/wrist
  相机离屏渲染与截图。
  详见 [`mujoco/README.md`](mujoco/README.md) 与
  [`docs/MuJoCo仿真验证报告.md`](../../docs/MuJoCo仿真验证报告.md)。

通过适配器机制接入不同厂商 SDK 与仿真平台；技能层只依赖统一接口。当前**没有**
真实厂商 SDK 适配器。无硬件时使用 Mock Adapter 或上述简化仿真适配器，不得将
模拟结果标记为真实机器人验证结果。