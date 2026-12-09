# decision/task_decomposition — 任务理解与分解

范围：自然语言任务理解、任务目标提取、任务分解。

已实现：`decision.generate_task_sequence` 为三个基线任务（cube_lift / pick_and_place / cube_stack）提供分解模板。

未实现：`decompose_task` 自然语言理解（第一阶段不引入 LLM/NLU；未知任务需调用方显式给出 task_type）。
