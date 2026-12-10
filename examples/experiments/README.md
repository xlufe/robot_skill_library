# examples/experiments — 长期实验版本管理规范

本目录只做**实验索引、版本归档与结论记录**，不存放或移动原始运行数据。
原始记录保留在原目录（`llm_mcp_experiments/_runs/`、项目外 `lib-Report/`、
`docs/`），本目录通过相对路径引用。技能算法、RobotModel、RobotAdapter 与
MCP 工具签名不因归档而修改。

> 除明确标注为 Markdown 链接外，本文件与各版本 README 中的路径均相对
> **项目根目录**（`robot_skill_library/`）。

> 版本号代表**一批实验**，不是软件版本号。
> 同一次实验重复运行只增加 run 编号，不增加版本号。
> 未执行的实验不创建结果文件，不伪造 run_id、日期或结论。

## 1. 实验版本定义

| 版本 | 主题 | 状态 | 实际实验日期 |
|---|---|---|---|
| v1.0 | LLM 与 MCP 基础能力实验 | completed | 2026-12-04 |
| v1.1 | MCP 接口与性能优化实验 | completed | 2026-12-05 |
| v1.2 | LLM 任务级 Agent 集成实验 | completed | 2026-12-09 |
| v1.3 | LLM-MCP 独立实验体系（最终验收） | completed | 2026-12-10（历史 32 次 + E07 run03 + 最终复核 run04 = 34 次） |

版本主题表示该批实验要回答的问题，不代表技能库版本或代码分支。

## 2. 版本递增规则

- **新增一批独立实验主题**时递增小版本：v1.0 → v1.1 → v1.2。
- 同一主题下**新增实验**只增加 E 编号，不升版本。
- **同一实验重复运行**只增加 run 编号，不升版本、不新增 E 编号。
- 修复后重跑同一实验：写为新 run；若属于新的验证问题，才新建 E 编号。
- 版本号不得因代码提交、依赖升级或文档修改而自动递增。
- 未执行的计划版本使用 `version_status=planned`，不创建结果文件。

## 3. 实验编号规则

- 格式：`E01`、`E02`……，版本内唯一、按登记顺序分配。
- E 编号一旦分配不复用；删除计划时保留编号并标记 `cancelled` 或说明原因。
- 同一 E 编号对应一个明确的实验问题、固定任务集与验收标准。
- 历史数据未按新规范命名的，在 `manifest.json` 中给出 `canonical_name`，
  **不重命名原文件**。

## 4. run 编号规则

- 格式：`run01`、`run02`……，同一 E 编号内递增。
- 每次真实执行（包括失败、超时、连接错误）都是一个独立 run，必须保留。
- 修复后重跑写为新 run，不覆盖旧 run。
- 未执行的 run 不创建文件、不占用编号、不写入 manifest。
- 同一 run 的 LLM 对话、工具调用、执行结果、Trace 属于同一条记录。

## 5. 日期规则

- 日期取**实际开始执行日期**，格式 `YYYYMMDD`。
- 优先依据原始记录中的 `recorded_at` 等时间字段；没有时间字段时，使用
  运行器写入文件名的时间戳。
- **禁止使用文件修改时间（mtime）或归档日期替代实验日期。**
- 无法确认日期的记录必须标记 `time_unconfirmed`，不得猜测。
- 跨时区记录以原始字段为准；本项目历史记录使用 UTC `recorded_at`，本地日期
  与 UTC 日期一致时才写入版本日期。

## 6. 文件命名规则

统一格式：

```text
v版本号_YYYYMMDD_E实验编号_实验名称_run运行编号.扩展名
```

示例：

```text
v1.3_20261210_E01_mcp_connectivity_run01.json
v1.3_20261210_E01_mcp_connectivity_run01.jsonl
v1.3_20261210_E01_mcp_connectivity_run01.log
```

- `.json`：结构化实验结果（任务、输入输出、状态、provenance）。
- `.jsonl`：调用轨迹（每次 MCP 调用一行）。
- `.log`：运行日志。
- `.md`：人工实验记录或分析报告。
- 实验名称使用简短英文小写/下划线，不含空格与中文。
- 历史文件保留原名；新实验按本规则命名。

## 7. 原始记录保存规则

- 原始结果、轨迹、日志一律保留在原位置，不转抄、不改写、不裁剪。
- 归档目录只保存索引、版本说明和结论，不复制大体积原始数据。
- `manifest.json` 中的 `raw_records` 必须是**实际存在**的路径；不得写不存在的
  文件或目录。
- 路径统一相对项目根目录记录，并在 manifest 中声明 `path_base`。
- 运行时产生的临时产物若不属于实验记录，应在结论中说明，不进入 manifest。

## 8. 失败记录保留规则

- 失败、错误、超时、连接中断、拒绝执行的记录全部保留。
- 失败记录不因后续成功重跑而删除或覆盖。
- 结论中必须区分“最终结论”与“失败 run 的原因”。
- 因环境阻塞（如无 API Key、网络不可达）未完成的实验标记 `blocked`，
  不得写成 `passed` 或 `failed`（除非任务本身已明确失败）。

## 9. 实验代码与结果的对应关系

每个实验必须记录：

- `source_code`：使用的脚本/模块（相对路径）。
- `raw_records`：原始结果文件或目录。
- `report`：正式报告或版本 README。
- `command`（建议）：可复现命令；不得包含 API Key。

同一脚本的不同配置或任务集视为不同实验或不同 run，必须在 `content` 中写明。
仅修改文档或修复测试不计入新实验。

## 10. 实验结论填写要求

每条结论必须简短，并标记以下之一：

| 标记 | 含义 |
|---|---|
| `已验证` | 实验目标由真实记录与独立校验支撑 |
| `部分验证` | 部分场景/指标通过，仍有未覆盖范围 |
| `未验证` | 未执行或缺少可核查记录 |
| `失败` | 实验目标未达成，原因明确 |
| `环境阻塞` | 依赖、网络、密钥或平台缺失导致无法执行 |

结论不得把 Mock 结果写成仿真或硬件验证；不得把规划成功写成执行成功；
不得把未执行写成通过。

## 11. Mock、Simulation、Hardware 区分规则

- **Mock**：内存状态/规则模拟，`source=mock`，无物理仿真。
- **Simulation**：MuJoCo 等物理引擎，`source=simulation`，当前未接入。
- **Hardware**：真实设备，`source=hardware`，当前未接入。
- 结论必须写明实验环境；Mock 实验结果只能标记为 Mock 验证。
- provenance 中的 `execution_source/validation_environment` 是来源判断依据，
  不能仅凭 `source` 字段推断硬件执行。
- 当前所有 LLM-MCP 实验均为 offline 计算或显式 Mock，**没有**仿真/硬件验证。

## 12. 实验状态管理规则

版本状态 `version_status`：

- `planned`：已登记、未开始；不创建结果文件。
- `in_progress`：已开始、未收齐 run。
- `completed`：计划内的实验已执行并有结论（允许包含失败 run）。
- `completed_with_reservations`：计划内实验已执行，但存在需整改/复议的问题，
  验收为“有条件通过”；不得据此认定全量通过，须在整改后以新 run 复核。

单次实验 `status`：

- `planned`、`running`、`executed`、`passed`、`failed`、`blocked`、`inconclusive`。
- `executed` 表示该实验已有真实 run，但结论需结合版本状态与报告阅读。

阶段验收 `acceptance_status`（版本/实验/单 run 分别记录）：

- 版本与实验：`pending`、`accepted`、`accepted_with_reservations`、`rejected`。
- 单 run：`accepted`、`rejected`、`pending`、`superseded`、`not_applicable`。
- `superseded` 表示该 run 的 Oracle 结果保留，但已被后续修复后 run 取代；
  不得删除或改写原 Oracle 结果。

规则：

- 失败记录不删除；用新 run 或新 E 编号继续验证。
- `passed` 必须能由 `raw_records` 与报告复核。
- 环境阻塞使用 `blocked`，不冒充 `failed` 或 `passed`。
- 计划实验只出现在 v1.3 README 与 manifest 的 `planned` 条目中；实验体系已建成
  但正式 run 尚未执行时，版本状态为 `in_progress`，单次实验仍为 `planned`，
  不创建结果文件。
- 版本状态为 `completed_with_reservations` 时，manifest 的 `remediation` 字段
  必须列出待整改缺陷，整改实施记录见 `docs/LLM_MCP_v1.3整改实施记录.md`。

## 目录结构

```text
examples/experiments/
├── README.md              # 本规范
├── manifest.json          # 统一实验清单（版本 / 实验 / run / 原始路径）
├── manifest.schema.json   # manifest.json 的 JSON Schema（唯一位置）
├── v1.0/README.md         # 基础 LLM-MCP 实验
├── v1.1/README.md         # MCP 接口与性能实验
├── v1.2/README.md         # 任务级 Agent 实验
└── v1.3/README.md         # v1.3 实验体系、运行规范与整改复核方式
```

## 未归类实验与时间待核实记录

**不归入 v1.x LLM-MCP 实验版本**（属于代码验证、审计或测试报告）：

- `docs/三维运动学*.md`、`tests/integration/test_kinematics_3d_contract.py`、
  `tests/unit/test_kinematics_3d_*.py`：3D 运动学算法验证与验收。
- `docs/执行层安全与技能接口一致性整改报告.md`、`tests/integration/test_execution_safety.py`：
  执行层安全整改与测试。
- `docs/MoveToPose执行验证修复报告.md`、`docs/ComputeTargetPose局部坐标修复报告.md`：
  代码修复记录。
- `docs/测试报告.md`、`tests/`：自动化单元/集成测试，不是 LLM-MCP 实验。
- `docs/benchmark_common_skills.json` 已归入 v1.1；其报告不是独立实验。

**时间无法确认的原始产物**（无 `recorded_at` 或运行时间字段，标记待核实）：

- `llm_mcp_experiments/_runs/*/generated_program.py`：生成代码原文，无执行时间字段。
- `llm_mcp_experiments/_runs/*/skill_calls.jsonl`：调用轨迹，只有耗时字段，
  无绝对时间；可通过对应实验记录间接定位，但不单独作为实验日期依据。
- `../../lib-Report/appendix/generated_code/*.py`：从记录导出的代码附录，无独立时间。
- `../../lib-Report/environment.md`、`appendix/*.md`：说明性文档，无运行时间。

这些文件不创建独立 run 编号，不写入 manifest 的 `raw_records` 作为实验记录；
需要日期时以对应实验的 `recorded_at` 为准。若无法对应，标记为“时间待核实”，
不得使用文件修改时间替代。

## 结论标记与本次归档

- v1.0 / v1.1 / v1.2 均为 `completed`，原始记录未移动、未覆盖。
- v1.3 的历史 32 次由首轮 17 次与前序整改复验 15 次构成，失败和 inconclusive 记录均保留。
- 前序独立执行 E07 run02、E08 run02、E09 run03–04 共 4 次，Oracle 均为 passed；
  记录归档到 E07/E08/E09 规定子目录，测试报告在 `test_reports/`。
- E07 run03 failed/rejected 记录保留；整改后的 SkillContext 计算步骤使用
  `validation_environment=offline`，`validate_record` 与 E07 Oracle 统一读取同一 JSON。
- 最终复核仅新增 E07 run04：真实 LLM、真实 MCP、独立 Mock Context 和 Oracle 均通过；
  实际 Token 175271/200000，规划与显式 Mock 动作均记录。
- 最终复核报告为 `docs/LLM_MCP_v1.3最终验收复核报告.md`。
- `manifest.json` v1.3 `runs` 登记磁盘实际 **34 次**记录（历史 32 + run03 + run04），
  每条含 `phase/status/acceptance_status/json/jsonl/log/environment/oracle`；
  `version_status`、`experiment.status`、`run.status`、`acceptance_status` 分别表示
  版本生命周期、实验总体、单次运行与阶段验收。
  题面“28 条”为整改前基线；此后独立执行者补完 E07 run02、E08 run02、E09 run03–04
  随后新增 E07 run03，最终复核再新增 run04，故按磁盘实际登记 34 次。
  所有索引路径均指向存在的原始文件。
- 2026-12-04 的 4 条 `APIConnectionError` 失败记录保留在原始目录。
- 2026-12-09 的早期 `pick_place` 失败记录保留，与后续成功 run 并列。
- 3D 运动学、执行层安全、自动化测试报告属于代码验证/审计，不是 LLM-MCP
  实验，不归入 v1.x 实验版本。
