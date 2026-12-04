# workflows — L3 组合示例与实验基线

本目录保留三个工程师编写的工作流，用作技能组合示例、集成测试和实验基线。

| 基线 | 用于检验的组合行为 |
|---|---|
| Cube Lift | 抓取、抬升和高度反馈，以及机器人缺少垂直运动能力时的拒绝路径 |
| Pick-and-Place | 从轨迹规划到抓取、释放和放置验证，以及抓取失败时的诊断和重试 |
| Cube Stack | 机器人运动分支与任务级模拟分支的选择、分支依赖和堆叠几何验证 |

这些步骤属于各自的实验。感知、决策、规划、执行、反馈用于分类；新任务可以从任意适用的 L1/L2 技能开始。未来优先由 LLM 根据任务编写高层函数，自主安排循环、分支和反馈。`decision.generate_task_sequence` 提供三个示例的参考列表，调用者也可直接按技能 ID 调度。

例如，有多个候选位姿时，可以先用普通 Python 函数逐个求解，找到解即返回给上层程序。

```python
def first_reachable(executor, poses):
    for pose in poses:
        result = executor.execute("planning.solve_constrained_ik", {"target_pose": pose})
        if result.success:
            return pose, result.outputs["joint_positions"]
    return None
```

上层程序自行决定下一次调用，可以改选目标、重新观察或结束任务。对于反馈技能，还需读取其任务判定（例如 `outputs["success"]`）。执行器返回成功表示该次技能调用完成。

需要积累和检索时，可将验证过的程序封装为 `BaseSkill`，在元数据中声明 `level=SkillLevel.L3`、输入输出、适用范围和直接调用的技能，再通过 `registry.register(skill)` 注册。各次调用继续遵守底层数据契约、机器人硬限位和安全检查，结果保留执行、观察、适配器和验证环境的来源记录。[详细架构](../docs/项目说明.md)
