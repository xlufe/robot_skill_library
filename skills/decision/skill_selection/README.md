# decision/skill_selection — 技能选择与编排

范围：技能检索与选择、技能组合及执行顺序确定、多任务优先级决策、重试/恢复/重新规划决策。

已实现：
- `decision.select_skill` — 基于 skill_id/name/tags/description/scope 的加权检索与 category/level 过滤
- `decision.generate_task_sequence` — 三个基线任务的参考技能列表

未实现：基于实时执行预算的自适应重排（当前由 `decision.decide_recovery_action` 给出规则建议）。
