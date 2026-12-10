# docs — 文档

状态：**已实现**。包含架构说明、技能接口与元数据规范、算法审计报告、
实现差异/验收报告与自动化测试报告。

## 主要文档

| 文件 | 内容 |
|---|---|
| `项目说明.md` | 分层建设、目录树、已实现/未实现清单、核心接口说明 |
| `测试报告.md` | 由 `python tests/run_tests.py` 按真实 `TestResult` 生成 |
| `Common算法与MCP接口优化报告.md` | Common 扩展与 MCP 检索/Metadata 性能 |
| `三维运动学_V9.2_最终验收报告.md` | 3D 运动学 52 项测试映射、设计/代码一致性、冻结结论 |
| `三维运动学_V9.2_实现差异报告.md` | V9.2 设计与实现的差异记录 |
| `三维运动学_未解决问题清单.md` | 3D 运动学的已知限制与后续项 |
| `执行层安全与技能接口一致性整改报告.md` | MoveToJoints/ExecuteTrajectory/抓取与笛卡尔约束整改 |
| `LLM任务级集成报告.md` | 任务级 Agent、白名单、三场景结果、Trace/provenance、MuJoCo 差距 |
| `MoveToPose执行验证修复报告.md` | MoveToPose 名称/时间戳/FK 回代验证 |
| `ComputeTargetPose局部坐标修复报告.md` | 局部偏移与姿态旋转修复 |
| `MCP连接指南.md` | MCP Server 启动、工具与客户端连接 |
| `architecture.{html,png,svg}` | 架构图 |

历史实验的版本归档、原始记录索引与结论见
[`examples/experiments/README.md`](../examples/experiments/README.md) 和
[`manifest.json`](../examples/experiments/manifest.json)。该目录只建索引，
不移动原始运行记录。

> 文档描述以当前代码为准；历史附录保留整改时间线，不作为“已交付”的替代声明。
