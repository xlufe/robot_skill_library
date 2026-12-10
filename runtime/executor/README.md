# runtime/executor — 技能执行与调度

状态：**已实现**。`SkillContext` 保存机器人适配器、机器人模型、世界状态与来源；
`SkillExecutor` 负责：

- 按 `skill_id` 调度单次调用，校验必填参数与声明类型；
- 检查技能依赖与上下文（`require_adapter` / `require_executor`）；
- 把异常归一为 `SkillResult`，保留 `error_code/error_details/recoverable`；
- 计时（`execution_time_ms`）、执行日志、结果验证与 `Provenance` 来源覆盖；
- 复合技能经 `context.require_executor()` 调用子技能，结果统一为 `SkillResult`。

执行成功仅表示“该次技能调用完成”，不自动代表任务完成；反馈类技能的任务判定
还需读取 `outputs`（如 `success`）。执行器不包含真实控制器或安全 PLC 逻辑。
