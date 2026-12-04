# runtime/adapters/mujoco — MuJoCo 仿真适配器

第一阶段指定仿真平台。
待用户提供具体仿真环境（模型/场景）与任务定义后，实现 RobotAdapter 接口并在 configs/robots 中登记模型配置。
验证时记录仿真任务成功率、不同初始状态与不同物体/目标位置测试、失败恢复测试。

> 状态：骨架，待实现
