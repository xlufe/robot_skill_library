# MCP Server 连接指南

本项目的 FastMCP Server 通过 **stdio** 传输暴露 9 个工具，供支持 MCP 的 Agent 连接。
所有对外交互均走 MCP 协议（`initialize` / `tools/list` / `tools/call`），不直接调用 Python API。

## 1. 安装

在项目根目录安装运行依赖与 MCP 可选依赖：

```bash
cd D:/桌面/mind_workroom/lib/robot_skill_library
python -m pip install -e .
python -m pip install -e '.[mcp]'      # 安装 mcp>=1.26,<2
```

验证安装：

```bash
python -c "from mcp import ClientSession, StdioServerParameters; print('MCP client ready')"
```

## 2. 启动 Server

```bash
python -m robot_skill_mcp
```

配置文件默认读取 `robot_skill_mcp/server.ini`，当前仅允许 `execution_mode = offline`：

```ini
[server]
execution_mode = offline
```

Server 通过 stdin 读取 MCP 消息，stdout 只输出协议帧；普通日志被重定向到 stderr，
因此 stdout 不会被日志污染（有协议级测试覆盖）。

## 3. Agent 连接配置示例

### 通用 stdio 配置（JSON）

```json
{
  "mcpServers": {
    "robot-skill-library": {
      "command": "python",
      "args": ["-m", "robot_skill_mcp"],
      "cwd": "D:/桌面/mind_workroom/lib/robot_skill_library"
    }
  }
}
```

- `command`：使用安装依赖的 Python 解释器（Windows 可用 `python`，或虚拟环境内的绝对路径）。
- `cwd`：必须是项目根目录，保证 `robot_skill_mcp` 包与 `core` 等模块可导入。
- 若 Python 不在 PATH，请写绝对路径，例如：
  `C:/Users/lenovo/.workbuddy/binaries/python/versions/3.13.12/python.exe`。

### Claude Desktop / WorkBuddy 等客户端

将上述 `mcpServers` 配置写入客户端的 MCP 配置文件即可。连接后客户端会自动执行
`initialize`，并通过 `tools/list` 发现下列 9 个工具。

## 4. 9 个工具

| 工具 | 用途 |
|---|---|
| `list_skills` | 列出技能，可按 domain / level 过滤 |
| `search_skills` | 按名称、ID、描述、scope、标签检索 |
| `get_skill_metadata` | 读取参数契约、单位、坐标系、能力要求、不支持场景、成功判据 |
| `create_context` | 创建隔离上下文，返回 context_id |
| `close_context` | 释放上下文 |
| `execute_skill` | 执行单个技能，返回 result 与 run_id |
| `get_robot_state` | 读取机器人状态；offline 返回 unavailable |
| `get_world_state` | 读取世界状态；offline 返回 unavailable |
| `get_execution_trace` | 按 run_id 读取完整调用链与 provenance |

## 5. 推荐调用流程

1. `get_skill_metadata(skill_id)` — 读取 `agent_contract`，理解输入/输出/单位/前置条件/能力要求。
2. `create_context()` — 获得 context_id。
3. `execute_skill(...)` — 传入 skill_id、inputs、context_id，记录 run_id。
4. `get_execution_trace(run_id)` — 查看真实调用步骤与 provenance。
5. `close_context(context_id)` — 释放资源。

## 6. 重要语义（Agent 必读）

- **Provenance 是执行来源的权威依据**：读 `result.provenance.execution_source`、
  `observation_source`、`adapter_source`、`validation_environment`、`execution_mode`。
- **`result.source` 只是兼容字段**：纯计算技能可能返回 `source=mock`，
  不能仅凭该字段判断是否发生了 Mock 或真实机器人执行。
- **offline 模式没有连接机器人**：`create_context` 返回
  `model_role=offline_computation_model`、`robot_connected=false`、
  `connected_robot=null`、`available_execution_backends=["computation"]`。
  默认的 `mock_planar_arm` 只是离线计算模型，**不是已连接的机器人**。
- **机器人动作不会自动回退 Mock**：offline 模式下调用 `execution.grasp` 等动作技能会返回
  `backend_unavailable`，不会静默用 Mock 代替。
- **验证技能的否定判定**：`result.status=success` 且 `outputs.success=false`
  表示一次有效的“未通过”判定，不等于执行失败。

## 7. 协议级测试

测试文件：`tests/integration/test_mcp_protocol.py`

这些测试**不直接调用 SkillService**，而是用官方 Python MCP Client 通过
`stdio_client` 启动真实 Server 进程，完整走协议：

- `initialize` 握手
- `tools/list` 发现全部 9 个工具
- `tools/call` 调用工具
- `create_context → execute_skill(normalize_vector) → get_execution_trace → close_context` 全流程
- offline 模式 `get_robot_state` / `get_world_state` 返回 `unavailable`
- 动作技能不自动回退 Mock
- stdout 不被日志污染（直接解析第一条 JSON-RPC 响应帧）

运行：

```bash
python -m unittest tests.integration.test_mcp_protocol -v
```

运行前必须完成第 1 步依赖安装，否则 `import mcp` 会失败。
