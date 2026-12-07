# Common 算法能力与 MCP 接口优化报告（2026-12-05）

> 本报告数字来自真实 MCP stdio 会话实测（`python -m llm_mcp_experiments.benchmark_common_skills`），
> 原始数据见 `docs/benchmark_common_skills.json`；测试结果见 `docs/测试报告.md`。
> 未修改既有 Common 算法实现，未重构 SkillExecutor，未新增技能之外的系统。

## 一、接口变化

| 接口 | 变化 | 兼容性 |
|---|---|---|
| `common.math.normalize_vector` | 输入 `vector` 支持 `(N,D)` 批量；`norm` 批量时返回 `(N,)`；任一零行整批拒绝并给 `invalid_rows` | 单条 `(D,)` 行为与输出字段不变 |
| `common.math.transform_points` | 输入 `points` 支持 `(3,)` 单点；输出保持输入秩 | 既有 `(N,3)` 行为不变 |
| `common.geometry.*` | 新增 6 个 SE(3) 技能（见项目说明附录 F） | 纯新增 |
| `common.verification.*` | 新增 6 个数值验证技能 | 纯新增 |
| `robot_skill_mcp.catalog.search` | 签名改为 `search(registry, query=None, *, category=None, top_k=10)`；返回 `skills/total/match_mode/message`，结果带 `score/matched_fields` | `query` 第一位仍兼容；新增参数可选 |
| `MCP search_skills` | 新增 `category`、`top_k` 参数；`domain` 保留为别名；空 query 无 category 报错 | 旧调用 `search_skills(query)` 行为等价（结果更精简） |
| `MCP get_skill_metadata` | 新增 `mode`（`full` 默认 / `compact`）；full 增加 `math_formula/algorithm/exceptions/examples` | 默认 full，旧 Client 无需修改 |
| `SkillResult` | 新增 `error_code/error_details/recoverable`（`to_dict` 同步输出） | 仅新增字段 |
| `execute_skill` 返回 `error` | 统一为 `error_code/message/details/skill_id/recoverable`，保留旧 `code` 字段 | 旧字段保留，新字段新增 |
| 异常体系 | 新增 `UnsupportedOperationError/OutOfRangeError/UnreachableError/NumericalFailureError` 与错误码常量 | 旧异常类名/语义不变 |
| `SkillMetadata` | 新增 `math_formula/algorithm/exceptions/examples`（可选） | 旧 YAML/JSON 元数据仍可加载 |

## 二、性能对比（32 个元素，真实 MCP stdio）

方法：同一 MCP 会话内顺序调用；调用次数为实际 `execute_skill` 次数；
Token 为“请求参数 + 响应载荷字符数 / 3.5”的估算（不含 MCP/JSON-RPC 协议帧开销）；
耗时重复 3 次取中位数。

### 1. normalize_vector（批量优化）

| 指标 | 优化前（逐条 32 次） | 优化后（批量 1 次） | 变化 |
|---|---|---|---|
| MCP 调用次数 | 32 | 1 | **−96.9%** |
| 载荷字符数 | 36,553 | 5,725 | −84.3% |
| Token（est） | 10,443.7 | 1,635.7 | **−84.3%** |
| 耗时中位数 | 96.0 ms | 3.5 ms | **−96.4%** |

### 2. transform_points（单点/批量兼容；旧批量路径保留）

| 路径 | 调用次数 | 载荷字符 | Token（est） | 耗时中位数 |
|---|---|---|---|---|
| 优化前单点路径（32 次 `coordinate_transform`） | 32 | 41,061 | 11,731.7 | 86.9 ms |
| 旧批量路径（1 次 `transform_points`） | 1 | 5,200 | 1,485.7 | 3.1 ms |
| 优化后批量（1 次，同上） | 1 | 5,200 | 1,485.7 | 2.9 ms |

> `transform_points` 原本已支持 `(N,3)` 批量，故批量路径的调用数/载荷不变；
> 本轮新增单点 `(3,)` 兼容，使“单点逐次调用”可被 1 次批量替代。

### 3. Metadata full vs compact（24 个 Common 技能合计）

| 模式 | 调用次数 | 载荷字符 | Token（est） | 每技能平均 Token | 耗时 |
|---|---|---|---|---|---|
| full（默认） | 24 | 127,193 | 36,340.9 | 1,514.2 | 73.1 ms |
| compact | 24 | 34,319 | 9,805.4 | 408.6 | 55.8 ms |
| 比例 | — | 26.98% | **26.98%** | 26.98% | 76.3% |

> compact 保留调用必需约束（必填/类型/单位/范围、frame、前置条件、不支持场景、
> 成功判据、异常），去掉公式/算法/示例等大字段；调用前读取 compact 可减少约 73% Token。

### 4. search_skills（top_k 精简）

| 模式 | 调用次数 | 载荷字符 | Token（est） |
|---|---|---|---|
| 5 个查询 × `top_k=5` | 5 | 4,804 | 1,372.6 |
| `list_skills` 全量列表（对照） | 1 | 9,384 | 2,681.1 |

> 优化后检索不再默认返回全部技能，结果按相关性排序并受 top_k 限制。

## 三、错误码协议

| error_code | recoverable | 典型触发 |
|---|---|---|
| `VALIDATION_ERROR` | true | 参数形状/类型/有限性不符、frame 不匹配 |
| `OUT_OF_RANGE` | true | `steps` 越界、链长超 256 等数值/资源上限 |
| `UNREACHABLE` | true | 目标超出可达范围（异常类保留，用于严格模式） |
| `NUMERICAL_FAILURE` | true | `transform_inverse_consistency(strict=True)` 不一致 |
| `UNSUPPORTED_OPERATION` | false | offline 模式下执行机器人动作、平台不支持 |
| `DEPENDENCY_ERROR` | false | 技能依赖缺失/未满足 |
| `INTERNAL_ERROR` | false | 未预期内部错误 |

MCP 错误对象示例（实测 `execution.grasp` offline）：

```json
{
  "error_code": "UNSUPPORTED_OPERATION",
  "message": "RobotAdapter unavailable in offline mode",
  "details": {},
  "skill_id": "execution.grasp",
  "recoverable": false,
  "code": "backend_unavailable"
}
```

## 四、测试与验证

- `tests/unit` 295 项、`tests/integration` 234 项、`llm_mcp_experiments` 51 项，
  共 **580 项全部通过**（`python tests/run_tests.py`，见 `docs/测试报告.md`）。
- 新增测试覆盖：SE(3) 组合/求逆/链式顺序与异常、批量 Shape 与非法元素、
  6 个验证技能正常/否定/strict、搜索排序/筛选/top_k/空结果、compact/full、
  7 类错误码与 MCP 错误对象结构。
- 未执行项：MuJoCo 仿真、真实机器人（保持 0，未标记为通过）。

## 五、限制

- 性能数字为同一宿主、同一 Python 解释器、真实 stdio 的实测；Token 为字符估算，
  不是 LLM 计费 Token，也不含 MCP/JSON-RPC 协议帧开销。
- 批量上限未单独设限（仅要求 N≥1、输入有限）；超大数组受内存/传输能力约束。
- `transform_compose` 链长上限 256（`OUT_OF_RANGE`），链式顺序为“第一个先作用于点”。
- 验证技能的否定判定为 `status=success` + outputs 结论，与任务失败语义区分。
