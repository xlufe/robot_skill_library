# runtime/registry — 技能注册与检索

状态：**已实现**。`SkillRegistry` 支持注册/注销、按 id/名称/能力域/标签/层级检索、
`describe()`、依赖图审计与环检测、YAML/JSON 元数据加载。

技能描述须机器可读，支持 Agent 理解、检索、组合与验证。
元数据字段：唯一技能 ID、名称与功能描述、主能力域与辅助标签、抽象层级、输入输出类型、实现类型、前置/后置条件、依赖技能、执行约束、支持的机器人及环境、失败类型、验证状态、技能版本。
技能支持多标签分类，但保持唯一主类别与唯一实现入口；公共计算函数只注册有明确使用价值的接口。

通过 `registry.query_by_level("L2")`、`query_by_category` 或 `query_by_tag` 发现候选，再调用 `registry.describe(skill_id)`。返回值包含已声明的输入输出、可选参数说明、调用模板、适用范围、前置条件、所需状态、运行时依赖及版本。调用模板中的变量由调用者提供。例如 `registry.describe("planning.plan_trajectory")` 还列出了时间单位、默认轨迹点数和限位条件。

`skill_dependencies` 列出工作流可能直接调用的全部技能，`conditional_skill_dependencies` 标出其中的分支专属依赖。执行器在启动时检查无条件依赖。工作流进入分支时调用 `registry.require_branch_dependencies(skill_id, branch, dependencies)`，在该分支执行动作前检查所需技能。缺项会产生 `MissingSkillDependency`，包含工作流 ID、分支和缺失技能列表。例如，Cube Stack 在机器人运动分支检查 `execution.place`，任务级模拟可以独立运行。

`get_dependencies()`、`check_all_dependencies()` 和 `detect_cycles()` 审计完整依赖图，覆盖条件依赖和旧字段 `dependencies`。普通 Python 函数依赖留在代码中。可由上层提供的物体快照、位姿或其他状态，应在输入或状态说明中描述。

部分早期技能只声明了必填参数。未填写的适用范围表示资料待补充。新增或维护原子技能时，应同步记录可选参数、单位、坐标系、支持的模型、返回判定和已验证的环境。
