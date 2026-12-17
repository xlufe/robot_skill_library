# 第一批兼容性核对

以当前库 wait 分支 fe2fa267c37b0af8162540b042015bd510baf471 为基线，按 examples._setup.ALL_CLASSES 实例化技能。旧库实际导入登记 64 个 ID，与表中 64 项一致。现库基线 ID 与表中 71 项一致，逐项层级无差异。

|核对对象|修改前|修改后|核对结果|
|---|---:|---:|---|
|注册 ID|71|78|原 71 项均保留且层级不变|
|L1 / L2 / L3|28 / 39 / 4|28 / 46 / 4|只增加 7 项感知 L2|
|感知 / 决策 / 规划 / 执行 / 反馈 L2|9 / 4 / 8 / 7 / 11|16 / 4 / 8 / 7 / 11|无旧技能重命名|
|原 SkillMetadata 序列化摘要|71|71|逐个 SHA-256 一致|
|MCP 工具及 inputSchema|9|9|全部相同|
|RobotAdapter、RobotModel、JointModel、Pose|基线签名|复验签名|公开方法与构造函数签名一致|

使用 FastMCP.list_tools() 获取输入结构，使用 inspect.signature 比较公开方法。完整契约和签名见 [contract-before.json](contract-before.json) 与 [contract-after.json](contract-after.json)。已验证的 FK、IK、Jacobian 核心和 RobotAdapter 源文件均未改动。沿用既有 Provenance，新增七项离线执行来源为 computation。

|工具|必填参数|
|---|---|
|list_skills / search_skills / create_context|无|
|get_skill_metadata|skill_id|
|close_context / get_robot_state / get_world_state|context_id|
|execute_skill|skill_id、inputs、context_id|
|get_execution_trace|run_id|

原输入文件摘要 [before.json](before.json) 收录 577 个文件，含 299 个历史 _runs 文件和 2 个 test_reports_phase2 文件。旧库 [old.json](old.json) 覆盖 roboskills 下 31 个非缓存文件。跳过 .git、__pycache__、.pytest_cache 和 pyc。仅将验证过的源文件、测试、说明与报告同步回主线，不同步隔离副本生成的记录。复核脚本 [verify_delivery.py](verify_delivery.py) 支持只读重查原文件、交付物和旧库源码。
