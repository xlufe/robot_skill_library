# runtime/evaluation — 验证与生命周期管理

按技能类型建立验证方式：
- 基础计算技能：数学正确性、数值精度、边界条件、异常输入、与成熟实现对照；
- 规划技能：可达性、关节限位、碰撞检测、轨迹连续性、速度与加速度约束；
- 执行及复合技能：仿真成功率、不同初始状态、不同物体/位置、失败恢复、后置条件验证、经授权的真实机器人测试。

生命周期：Candidate → Unit Tested → Simulation Verified → Hardware Verified（适用时） → Released → Deprecated。

> 状态：骨架，待实现
