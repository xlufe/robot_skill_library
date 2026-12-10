# workflows/cube_stack — Cube Stack

状态：**已实现**（机器人运动分支 + 任务级模拟分支）。方块堆叠的第一批复合技能之一。

- **机器人运动分支**：需要模型声明 `vertical_motion`；执行抓取、搬运与放置，
  最后由 `feedback.verify_stack` 按双方实际尺寸计算中心高度并检查穿透容差。
- **任务级模拟分支**：显式使用 `TaskStateSimulator`，结果标注
  `execution_mode=task_state_simulation` 与 `source=mock`，只验证编排和堆叠几何，
  不代表物理稳定性。
- 未声明能力且未选择模拟时会返回 `capability_unsupported: vertical_motion`。
- 未实现：真实 Z 堆叠、物理接触/穿透动力学、MuJoCo 与硬件验证。
