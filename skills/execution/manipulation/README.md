# execution/manipulation — 操作技能

范围：夹爪控制、抓取与释放、放置、推动、拉动、旋转、插入、对齐、紧固等装配操作。

已实现：
- `execution.open_gripper` — 张开/释放，不接收目标坐标
- `execution.close_gripper` — 闭合夹爪原语，可选物体 ID
- `execution.grasp` — 抓取并校验附着关系
- `execution.place` — 释放前校验持有状态与目标位置

未实现：push / pull / rotate / insert 等装配操作（适配器暂无对应能力）。
