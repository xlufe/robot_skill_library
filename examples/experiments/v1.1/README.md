# v1.1 — MCP 接口与性能优化实验

- **版本**：v1.1
- **版本状态**：completed
- **实验日期**：2026-12-05（`benchmark_common_skills.json.generated_at = 2026-12-05 12:14:06`）
- **实验目的**：验证批量接口、compact Metadata 与检索接口能否降低 MCP 往返次数、
  Token 消耗与耗时，同时保持输入输出契约不变。
- **实验环境**：真实 MCP stdio（Robot Skill Library Server，9 个工具，
  mcp 1.26.0，协议 2025-11-25）；不涉及 LLM 对话，不使用仿真或硬件。
- **实验代码**：`llm_mcp_experiments/benchmark_common_skills.py`。
- **原始数据**：`docs/benchmark_common_skills.json`（项目根目录相对路径）。
- **实验报告**：`docs/Common算法与MCP接口优化报告.md`。

## 实验清单

| 编号 | 实验 | 内容 | 原始记录 | 结论 |
|---|---|---|---|---|
| E01 | MCP 接口与性能基准 | normalize_vector / transform_points 单条 vs 批量（32 元素 × 3 次）；24 个技能 full/compact Metadata；5 组 search_skills | `docs/benchmark_common_skills.json` | 已验证 |

## 结论

- **E01 已验证**：
  - `normalize_vector` 批量调用把 32 次 MCP 往返降为 1 次，Token 估算
    10443.7 → 1635.7，耗时中位数约 96.0 ms → 3.5 ms。
  - `transform_points` 单点 32 次 vs 批量 1 次，Token 估算 11731.7 → 1485.7。
  - 24 个技能 full Metadata 约 36340.9 Token（est），compact 约 9805.4，
    比例 26.98%。
- 本实验是 **MCP 接口/性能测量**，不是 LLM 成功率和不是 Mock/仿真/硬件执行验证。
  Benchmark 中的 `errors=0` 只表示该次 MCP 调用无错误。

## 尚未解决的问题

- 基准是单机、单次会话的观测值，不能外推为所有网络/客户端环境的稳定性能。
- Token 为字符数/3.5 的估算值，不是 API usage 实测。
- 未覆盖并发、长时间运行、超大载荷与真实网络抖动。
- 本版本未涉及任务级 Agent、失败恢复或安全白名单。

## 索引与命名

- 原始文件保留原名 `docs/benchmark_common_skills.json`；规范名称见
  [`../manifest.json`](../manifest.json)：
  `v1.1_20261205_E01_mcp_interface_performance_run01`。
- 版本管理规则见 [`../README.md`](../README.md)。
