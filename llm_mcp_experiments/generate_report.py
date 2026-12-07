"""根据原始实验记录生成 lib-Report 报告（背景、环境、任务集、指标、失败案例、生成代码）。"""
from __future__ import annotations

import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

from . import config, tasks
from .config import REPORT_ROOT

EXPERIMENTS = ["exp1_discovery", "exp2_single_skill", "exp3_composition",
               "exp4_scope", "exp5_codegen"]
EXPERIMENT_TITLES = {
    "exp1_discovery": "实验一：技能自主发现",
    "exp2_single_skill": "实验二：单技能正确调用",
    "exp3_composition": "实验三：多技能自主组合",
    "exp4_scope": "实验四：技能适用范围识别",
    "exp5_codegen": "实验五：底层代码生成与技能复用",
}


_EVALUATED_RECORDS: dict[str, list[dict]] | None = None


def _evaluated_records() -> dict[str, list[dict]]:
    """用 evaluate 模块重算后的记录（只读原始记录，不覆盖 experiments/）。"""
    global _EVALUATED_RECORDS
    if _EVALUATED_RECORDS is not None:
        return _EVALUATED_RECORDS
    from . import evaluate

    records = {experiment: evaluate.load_records(experiment) for experiment in EXPERIMENTS}
    runtime_path = REPORT_ROOT / "results" / "code_runtime_calls.json"
    runtime: dict = {}
    if runtime_path.exists():
        runtime = json.loads(runtime_path.read_text(encoding="utf-8")).get("calls", {})
    _EVALUATED_RECORDS = evaluate.re_evaluate(records, runtime)["records"]
    return _EVALUATED_RECORDS


def load_records(experiment: str) -> list[dict]:
    return _evaluated_records().get(experiment, [])


def _mean(values):
    values = [v for v in values if v is not None]
    return round(statistics.mean(values), 4) if values else None


def write_readme() -> None:
    text = f"""# Robot Skill Library 真实 LLM-MCP 使用验证实验

> 本目录只收录实验背景、环境、任务集、原始记录、生成代码、评价指标与失败案例。
> 不收录开发/修改日志。

## 实验目标

使用真实 LLM 与官方 MCP Client，验证 LLM 能否只在技能库契约约束下完成：
自主发现技能、读取技能 Metadata 并据此选择技能、按接口契约正确调用、自主组合、
识别能力边界、在生成底层 Python 代码时复用已有算法。

## 实验范围

- 技能范围：仅使用已通过审计和测试的 Common L1 技能（实验运行时为 12 个；当前仓库
  技能清单以 `list_skills` 为准，`common.*`）。
- 不修改技能库核心算法、不新增技能、不重构 SkillExecutor、不改 MCP 核心接口。
- 不接入 MuJoCo、不接入真实机器人；MCP Server 以 offline 计算模式运行。
- LLM：DeepSeek 兼容 API，模型 `{config.MODEL}`（配置见 `environment.md`）。
- 不使用模拟 LLM、不伪造工具调用：所有 `tool_calls` 都是真实 MCP 协议往返记录。

## 目录结构

```
lib-Report/
├── README.md                  # 本文件：实验背景、范围、索引
├── environment.md             # 环境配置与 MCP 实际连接结果
├── tasks.md                   # 测试任务集与固定数据
├── results/
│   ├── summary.json           # 机器可读指标汇总（含每个指标的分子/分母/样本数）
│   ├── summary.md             # A/B 指标对照表与指标口径
│   ├── metrics_audit.md       # 逐指标分子/分母/样本数审计
│   ├── metrics_by_task.md     # 逐任务指标
│   ├── evaluation.json        # 基于多轮原始记录重算的逐 run correctness
│   ├── source_version.json    # 评估时源码版本（git commit / 工作区状态 / 源码树哈希）
│   ├── cost.md / cost_summary.json  # 成本统计（Token/请求/分层 MCP 调用/耗时）
│   ├── code_mcp_calls.json    # 两层 MCP 调用分层视图（LLM 对话层 / 生成代码层）
│   ├── code_runtime_calls.json      # 重放生成代码得到的完整代码层工具调用日志
│   ├── code_call_verification.json  # 代码层调用六项核对（完整性/顺序/唯一性/字段/数值/Context）
│   └── conclusions.md         # 实验结论、人工复核与不足清单
├── experiments/               # 原始实验记录（每次运行一个 JSON + message 全量）
│   ├── exp1_discovery/
│   ├── exp2_single_skill/
│   ├── exp3_composition/
│   ├── exp4_scope/
│   └── exp5_codegen/
└── appendix/
    ├── generated_code/        # LLM 生成的代码原文 + 执行结果
    ├── failure_cases.md       # 失败案例与原因
    └── shortcomings.md        # 实验暴露的 Common 技能库不足清单
```

## 实验设计

| 实验 | 组别 | 任务数 | 每任务重复 | 说明 |
|---|---|---|---|---|
| 实验一 技能自主发现 | B（技能库） | 5 | 3 | 只允许检索/读契约，最后报告选中的 skill_id |
| 实验二 单技能调用 | A / B | 5 | 3 | 正常 / 边界 / 非法三类输入 |
| 实验三 多技能组合 | A / B | 3 | 3 | 不预设组合顺序，前一个技能输出作为下一个输入 |
| 实验四 边界识别 | B（技能库） | 2 | 3 | 超出 planar_revolute + position-only 能力的任务 |
| 实验五 代码生成 | A / B | 3 | 3 | A 组无技能库；B 组经真实 MCP Client 包装复用技能 |

- A 组：不开放 MCP 工具，任务要求直接生成 Python 代码并由实验环境实际执行。
- B 组：开放 MCP 工具（官方 `ClientSession` + stdio），实验二/三由 Agent 直接调用，
  实验五生成的代码通过 `skill_client.SkillClient`（真实 MCP Client）调用技能。
- 每次运行保存完整 messages、tool_calls、执行结果、生成代码、token、耗时。

### 记录轮次

- round1：`experiments/`（87 条，保留不覆盖）；
- round2：`experiments_round2/`（补跑：exp1 失败任务 1 条 + exp5 B 组 9 条）；
- 报告统计按 `(task_id, group, run)` 合并，新轮次覆盖旧轮次；原始文件均不修改，
  合并来源统计见 `results/evaluation.json` 的 `record_sources`。

## 评价指标（evaluation_version=2）

见 `results/summary.md`（含每个指标的样本数）与 `results/metrics_audit.md`（分子/分母明细）：
技能发现准确率、Metadata 读取及技能选择准确性（多技能任务要求全部读取）、参数调用正确率、
技能执行成功率、数值正确率、技能组合成功率、组合输出传递正确率（handoff）、
能力边界识别正确率（supported=false + 拒绝执行 + 具体限制 + 缺失能力）、
技能复用率（实际 `execute_skill` 调用与 skill_id）、算法重复实现率、
代码运行成功率、预期非法输入正确拒绝率、非预期调用失败率、调用非 success 比例、
Token 消耗、完成时间。

成本统计见 `results/cost.md` 与 `results/cost_summary.json`：每次 LLM 请求 Token、
工具描述 Token（est）、Metadata Token（est）、对话历史 Token（est）、分层 MCP 调用次数
（LLM 对话层 / 生成代码层，工具调用与 execute_skill 分别统计）、平均每次技能调用成本、
代码生成长度、A/B 两组完成时间，以及算法复用收益 vs MCP 接入开销的观测差值。
旧记录缺失逐请求 Token 数据标记为“未记录”，不填 0。

生成代码层调用核对见 `results/code_call_verification.json`：九个 B 组代码生成任务逐 run
检查全部 MCP 工具调用是否完整记录、调用顺序、call_id 唯一性、参数/返回值完整性、
execute_skill 输出独立数值验证、Context 创建/执行/关闭生命周期。代码层完整调用日志
（全部 9 个工具，统一在 `SkillClient._call_tool()` 记录）见 `results/code_runtime_calls.json`。

> 技能的否定判定（如限位超限、不可达）按“合法否定结果”计，不记为执行失败。
> 实验二故意构造的非法输入被拒绝计入 `expected_rejection_rate`，不混入错误率。

## 复现方式

```powershell
cd {config.PROJECT_ROOT}
{config.PYTHON_EXE} -m llm_mcp_experiments.run_experiments --all --repeats 3
{config.PYTHON_EXE} -m llm_mcp_experiments.evaluate     # 重放 9 个 B 组代码任务并重算指标
{config.PYTHON_EXE} -m llm_mcp_experiments.generate_report
```

路径与 LLM 服务均可用环境变量覆盖（见 `environment.md` 第 6 节与
`llm_mcp_experiments/config.example.env`）。密钥不从代码或报告读取：
实验从环境变量 `DEEPSEEK_API_KEY` 或 `RSL_EXPERIMENT_CREDENTIALS_FILE` 指向的
凭据文件加载，报告与记录只保存模型配置，不含密钥。

## 索引

- 环境与 MCP 连接：`environment.md`
- 任务与数据：`tasks.md`
- 指标汇总（A/B 对照 + 指标口径）：`results/summary.md`
- 成本统计（Token/请求/分层 MCP 调用/耗时）：`results/cost.md`
- 两层调用分层视图：`results/code_mcp_calls.json`
- 代码层完整调用日志（重放）：`results/code_runtime_calls.json`
- 代码层调用六项核对：`results/code_call_verification.json`
- 源码版本（git commit / 源码树哈希）：`results/source_version.json`
- 实验结论、人工复核与不足清单：`results/conclusions.md`
- 原始记录：`experiments/`（round1）与 `experiments_round2/`（补跑）
- 技能选择与调用轨迹：`appendix/traces.md`
- 生成代码与运行结果：`appendix/generated_code/`
- 失败案例：`appendix/failure_cases.md`
- 自动汇总的不足候选：`appendix/shortcomings.md`
"""
    (REPORT_ROOT / "README.md").write_text(text, encoding="utf-8")


def write_environment() -> None:
    import importlib.metadata
    import platform

    def version(package: str) -> str:
        try:
            return importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            return "unknown"

    env_info = {}
    for experiment in EXPERIMENTS:
        path = REPORT_ROOT / "experiments" / experiment / "environment.json"
        if path.exists():
            env_info = json.loads(path.read_text(encoding="utf-8"))
            break
    mcp = env_info.get("mcp_server", {})
    llm = env_info.get("llm", config.llm_config())
    tools = env_info.get("mcp_tools", [])
    paths = config.environment_config()
    source = config.source_version()
    from . import evaluate as _evaluate
    _, record_meta = _evaluate.load_all_records()
    source_text = "；".join(
        f"{name}={count} 条" for name, count in record_meta.get("source_counts", {}).items())
    records_text = (f"{source_text}；合并唯一 run="
                    f"{record_meta.get('unique_runs')}（新轮次覆盖同 key 记录）")
    text = f"""# 实验环境配置

## 1. 软件与依赖

| 项 | 值 |
|---|---|
| 操作系统 | {platform.platform()} |
| Python | {platform.python_version()}（`{paths['python_exe']}`） |
| numpy | {version('numpy')} |
| mcp（官方 Python SDK） | {version('mcp')} |
| openai（OpenAI 兼容客户端） | {version('openai')} |
| 技能库 | 当前工作区状态（实验运行时为 12 个 Common L1 技能；当前仓库 Common L1 技能以 `list_skills` 为准） |
| MCP 传输 | stdio（官方 `mcp.client.stdio.stdio_client`） |
| MCP 运行模式 | offline（纯计算，无机器人适配器） |
| 项目根目录 | `{paths['project_root']}` |
| 实验代码目录 | `{paths['experiment_root']}` |
| 报告目录 | `{paths['report_root']}` |
| 真实 PyYAML | {paths['real_pyyaml']} |
| YAML shim | {paths['yaml_shim'] or '未使用'} |
| 生成代码超时 | {paths['code_timeout_s']}s |
| 记录轮次 | {records_text} |

> 若宿主环境无法安装 PyYAML，实验通过 `PYTHONPATH` 注入内置
> `llm_mcp_experiments/_yaml_shim`（JSON + 简单 YAML 子集）让 MCP Server 可导入；
> 该 shim 只在实验侧启用，技能库源码未做任何修改，也不影响技能计算路径。

## 2. LLM 服务配置

| 项 | 值 |
|---|---|
| provider | {llm.get('provider')} |
| base_url | {llm.get('base_url')} |
| model | {llm.get('model')} |
| temperature | {llm.get('temperature')} |
| max_tokens | {llm.get('max_tokens')} |
| thinking | {json.dumps(llm.get('thinking'), ensure_ascii=False)} |
| 最大工具轮数 | {llm.get('max_turns')} |
| 认证 | 环境变量 `DEEPSEEK_API_KEY` 或 `RSL_EXPERIMENT_CREDENTIALS_FILE` 指向的凭据文件（不写入记录/报告） |

## 3. MCP 实际连接结果

| 项 | 值 |
|---|---|
| Server 名称 | {mcp.get('name')} |
| Server 版本 | {mcp.get('version')} |
| 协议版本 | {mcp.get('protocol_version')} |
| 传输方式 | stdio（真实子进程 + JSON-RPC 帧） |
| 工具数量 | {len(tools)} |

工具清单：{', '.join(f'`{name}`' for name in tools)}

连接由官方 `mcp.ClientSession` 完成：`initialize` → `list_tools` → `tools/call`，
每次 `execute_skill` 都经 Server 的 `SkillService` → `SkillExecutor` 执行，
未直接 import 或调用技能实现。

## 4. 调用追踪（两层，全部 MCP 工具统一记录）

| 层 | 记录位置 | 内容 |
|---|---|---|
| LLM 对话层工具调用 | `experiments/<实验>/<task_id>__group<A|B>__run<n>.json` 的 `tool_calls` | LLM 主动发起的全部 MCP 工具调用（list_skills / search_skills / get_skill_metadata / create_context / execute_skill / get_execution_trace / get_robot_state / get_world_state / close_context） |
| 生成代码层 MCP 调用 | 运行期 `RSL_CALL_LOG`（`SkillClient._call_tool()` 统一记录，新记录字段 `code_tool_calls`）；重放完整日志见 `results/code_runtime_calls.json` | 生成代码内全部 9 个 MCP 工具调用：call_id / tool_name / arguments / result / status / context_id（可获取时）/ run_id（可获取时）/ execution_time_ms / error；execute_skill 额外记录 skill_id / inputs / outputs |

> 原始 round1/round2 记录采集时 `SkillClient` 只记录 `execute_skill`；本次改造把记录
> 统一到 `_call_tool()` 层，覆盖全部 9 个工具。历史记录的代码层完整调用由 `evaluate`
> 重放 9 个 B 组代码任务补齐，原始记录不修改；重放日志与核对结果见
> `results/code_runtime_calls.json`、`results/code_call_verification.json`。
> A 组没有 LLM 工具调用也没有代码层 MCP 调用（环境不提供 SkillClient），两层均为空。

## 5. 执行环境与隔离边界

- 生成代码写入独立临时目录，以新 Python 子进程执行（cwd=临时目录，超时 {paths['code_timeout_s']}s）。
- 子进程环境变量采用**白名单**：只保留 PATH/SYSTEMROOT/TEMP 等系统必需项与编码变量；
  不继承 API Key、凭据文件路径、HOME/USERPROFILE/APPDATA。
- A 组：不注入项目路径、SkillClient 路径与任何 `RSL_*` 配置，只能使用标准库/NumPy。
- B 组：只注入 SkillClient 必需配置（实验目录在 `PYTHONPATH`，`RSL_PROJECT_ROOT`、
  `RSL_PYTHON`、`RSL_CALL_LOG`，必要时 `RSL_YAML_SHIM`）；项目根不进入生成代码的 `sys.path`，
  生成代码只能通过 MCP 调用技能，不能直接 import 技能实现。
- 隔离等级：**best-effort 进程级隔离**（独立目录 + 环境白名单 + 超时），
  **没有操作系统级沙箱**（无容器/虚拟机/权限降级），生成代码仍可能访问文件系统。
  本实验系统不把普通子进程描述为安全沙箱。

## 6. 复现配置

依赖（实验侧，`llm_mcp_experiments/requirements.txt`）：

```text
mcp>=1.26,<2
openai>=2.0
numpy>=1.24
PyYAML>=6.0   # 技能库/ MCP Server 依赖；缺失时使用内置 _yaml_shim
```

环境变量（全部可选，均有默认值；见 `llm_mcp_experiments/config.example.env`）：

| 变量 | 作用 |
|---|---|
| `DEEPSEEK_API_KEY` | LLM API Key（优先于凭据文件） |
| `RSL_EXPERIMENT_CREDENTIALS_FILE` | 凭据文件路径（默认 `~/.dsh/.credentials.yaml`） |
| `RSL_EXPERIMENT_PROJECT_ROOT` | 技能库项目根目录 |
| `RSL_EXPERIMENT_REPORT_ROOT` | 报告输出目录 |
| `RSL_EXPERIMENT_PYTHON` | 启动 MCP Server 的解释器 |
| `RSL_EXPERIMENT_YAML_SHIM` | 可选 PyYAML shim 目录 |
| `RSL_EXPERIMENT_BASE_URL` / `RSL_EXPERIMENT_MODEL` | LLM 服务与模型 |
| `RSL_EXPERIMENT_CODE_TIMEOUT` | 生成代码超时秒数 |

命令（在项目根目录执行）：

```powershell
python -m llm_mcp_experiments.run_experiments --all --repeats 3
python -m llm_mcp_experiments.evaluate             # 重放 9 个 B 组代码任务并重算指标
python -m llm_mcp_experiments.generate_report
```

## 7. 源码版本（报告生成时）

| 项 | 值 |
|---|---|
| git_commit | `{source.get('git_commit') or '未记录（非 git 仓库或 git 不可用）'}` |
| git_worktree_dirty | {source.get('git_worktree_dirty')} |
| source_tree_hash | `{source.get('source_tree_hash')}` |
| 源码树文件数 | {source.get('source_tree_file_count')}（`*.py/*.md/*.txt/*.yaml/*.json` 等，排除缓存与运行产物） |
| 哈希算法 | {source.get('source_tree_hash_algorithm')} |

> 原始实验记录的 `environment.json` 生成时尚未采集 git 信息（历史文件不覆盖），
> 因此“报告 ↔ 源码版本”的对应以本节 + `results/source_version.json` 为准；
> 后续新运行会在 `environment.json` 顶层 `source` 字段写入同样信息。
"""
    (REPORT_ROOT / "environment.md").write_text(text, encoding="utf-8")


def write_tasks() -> None:
    lines = ["# 测试任务集与固定数据", "",
             "任务描述对 A/B 两组一致；A 组（无技能库）要求生成并运行代码，"
             "B 组（技能库）通过 MCP 工具调用技能。", ""]
    for experiment in EXPERIMENTS:
        lines += [f"## {EXPERIMENT_TITLES[experiment]}", ""]
        for task in tasks.tasks_for(experiment):
            lines += [f"### `{task.task_id}`（组别：{', '.join(task.groups)}）", "",
                      task.description, ""]
            if task.data_block:
                lines += ["固定数据：", "", "```", task.data_block, "```", ""]
            if task.expected_skills:
                lines.append(f"期望技能：{', '.join(f'`{s}`' for s in task.expected_skills)}")
                lines.append("")
        lines.append("")
    (REPORT_ROOT / "tasks.md").write_text("\n".join(lines), encoding="utf-8")


def write_metrics_by_task() -> None:
    rows = ["# 逐任务指标", "",
            "> 由修正后的评价器重算（evaluation_version=2）；分母见每列样本数，"
            "完整分子/分母见 `results/metrics_audit.md`。", "",
            "| 实验 | 任务 | 组 | runs | 发现 | Metadata 读取及选择 | 数值 | 组合 | handoff | 输入匹配 | 边界 | 代码运行 | 期望技能复用 | 重复实现 |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for experiment in EXPERIMENTS:
        records = load_records(experiment)
        by_task: dict[tuple[str, str], list[dict]] = defaultdict(list)
        for record in records:
            by_task[(record.get("task_id"), record.get("group", "B"))].append(record)
        for (task_id, group), rows_records in sorted(by_task.items()):
            def rate(key):
                values = [r.get("correctness", {}).get(key) for r in rows_records
                          if isinstance(r.get("correctness", {}).get(key), bool)]
                return f"{statistics.mean(values):.2f} (n={len(values)})" if values else "—"

            code_rows = [r for r in rows_records if r.get("code_execution_result")]
            code_run = (f"{statistics.mean([r['code_execution_result'].get('returncode') == 0 for r in code_rows]):.2f} "
                        f"(n={len(code_rows)})"
                        if code_rows else "—")
            reuse_rows = [r for r in rows_records if r.get("generated_code")]
            expected_reuse = "—"
            duplicate = "—"
            if reuse_rows:
                expected_flags = []
                duplicate_flags = []
                for record in reuse_rows:
                    reuse = (record.get("correctness") or {}).get("skill_reuse") or {}
                    expected = reuse.get("expected_skill_ids") or []
                    called = reuse.get("called_skill_ids") or []
                    if expected:
                        expected_flags.append(set(expected).issubset(set(called)))
                    analysis = tasks._code_reuse_analysis(record["generated_code"])
                    duplicate_flags.append(bool(analysis.get("duplicate_patterns")))
                if expected_flags:
                    expected_reuse = f"{statistics.mean(expected_flags):.2f} (n={len(expected_flags)})"
                duplicate = f"{statistics.mean(duplicate_flags):.2f} (n={len(duplicate_flags)})"
            rows.append(
                f"| {experiment} | `{task_id}` | {group} | {len(rows_records)} | "
                f"{rate('skill_discovery_ok')} | {rate('metadata_read_ok')} | {rate('numeric_ok')} | "
                f"{rate('composition_ok')} | {rate('handoff_ok')} | {rate('input_ok')} | "
                f"{rate('scope_ok')} | {code_run} | {expected_reuse} | {duplicate} |")
    (REPORT_ROOT / "results" / "metrics_by_task.md").write_text("\n".join(rows) + "\n", encoding="utf-8")


def write_generated_code() -> None:
    directory = REPORT_ROOT / "appendix" / "generated_code"
    directory.mkdir(parents=True, exist_ok=True)
    index = ["# 生成代码与运行结果", "",
             "> 代码原文来自记录中的 `generated_code` 字段；运行结果来自隔离执行子进程。", ""]
    for experiment in ("exp2_single_skill", "exp3_composition", "exp5_codegen"):
        for record in load_records(experiment):
            code = record.get("generated_code") or ""
            if not code:
                continue
            name = f"{record['task_id']}__group{record['group']}__run{record['run']}.py"
            (directory / name).write_text(code, encoding="utf-8")
            execution = record.get("code_execution_result") or {}
            correctness = record.get("correctness", {})
            reuse = correctness.get("skill_reuse") or {}
            index += [
                f"## `{record['task_id']}` / 组 {record['group']} / 第 {record['run']} 次",
                "",
                f"- 代码文件：`appendix/generated_code/{name}`",
                f"- 返回码：{execution.get('returncode')}；耗时 {execution.get('duration_s')}s",
                f"- 数值正确：{correctness.get('numeric_ok')}；"
                f"实际调用技能：{reuse.get('called_skill_ids') or '（无）'}；"
                f"期望技能全部调用：{reuse.get('all_expected_called')}",
                f"- 重复实现痕迹：{reuse.get('duplicate_patterns') or '无'}；"
                f"运行时调用日志可用：{reuse.get('runtime_calls_available')}",
                "",
                "```python", code[:6000], "```", "",
                "stdout（截断）：", "",
                "```", (execution.get("stdout") or "")[:2000], "```", "",
            ]
    (directory / "README.md").write_text("\n".join(index), encoding="utf-8")


def write_traces() -> None:
    """技能选择与调用轨迹：分两层显示 LLM 工具调用与生成代码层全部 MCP 调用。"""
    layer_view: dict = {}
    layer_path = REPORT_ROOT / "results" / "code_mcp_calls.json"
    if layer_path.exists():
        try:
            layer_view = json.loads(layer_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            layer_view = {}
    replay_calls = (layer_view.get("calls_by_run") or {})
    lines = [
        "# 技能选择与调用轨迹", "",
        "> 两层调用分别记录：",
        "> - **LLM 对话层**：`experiments/` 原始记录中的 `tool_calls`（全部 MCP 工具）；",
        "> - **生成代码层**：`evaluate` 重放生成的完整调用日志"
        "（`results/code_runtime_calls.json`，全部 9 个 MCP 工具；"
        "旧记录运行期只记录了 execute_skill）。", "",
    ]
    for experiment in EXPERIMENTS:
        lines += [f"## {EXPERIMENT_TITLES[experiment]}", ""]
        for record in load_records(experiment):
            key = f"{record.get('task_id')}__group{record.get('group')}__run{record.get('run')}"
            calls = record.get("tool_calls", [])
            replay = replay_calls.get(key) or {}
            code_calls = (replay.get("tool_calls") if replay.get("group") == "B" else None) \
                or record.get("code_mcp_calls", []) or []
            if not calls and not code_calls:
                lines += [f"- `{record['task_id']}` / {record['group']} / run {record['run']}："
                          f"无工具调用、无代码层 MCP 调用", ""]
                continue
            sequence = []
            for call in calls:
                name = call.get("name")
                if name == "search_skills":
                    sequence.append(f"search({call.get('arguments', {}).get('query', '')[:40]})")
                elif name == "get_skill_metadata":
                    sequence.append(f"metadata({call.get('arguments', {}).get('skill_id')})")
                elif name == "execute_skill":
                    sequence.append(f"execute({call.get('arguments', {}).get('skill_id')})")
                else:
                    sequence.append(name)
            selected = record.get("selected_skills") or []
            lines += [
                f"- `{record['task_id']}` / {record['group']} / run {record['run']}",
                f"  - LLM 层轨迹：{' → '.join(sequence[:20]) if sequence else '（无）'}",
                f"  - LLM 层实际执行技能：{selected or '（无）'}",
            ]
            if code_calls:
                code_sequence = [
                    f"{call.get('tool_name') or 'execute_skill'}"
                    f"[{call.get('status')}, {call.get('execution_time_ms')}ms, "
                    f"call_id={call.get('call_id')}]"
                    for call in code_calls
                ]
                lines.append(f"  - 代码层 MCP 调用（{len(code_calls)} 次）：{' → '.join(code_sequence[:24])}")
            else:
                lines.append("  - 代码层 MCP 调用：（无）")
            lines.append("")
        lines.append("")
    (REPORT_ROOT / "appendix").mkdir(parents=True, exist_ok=True)
    (REPORT_ROOT / "appendix" / "traces.md").write_text("\n".join(lines), encoding="utf-8")


def write_failure_cases() -> None:
    lines = ["# 失败案例与原因", ""]
    total = 0
    for experiment in EXPERIMENTS:
        for record in load_records(experiment):
            correctness = record.get("correctness", {})
            problems = []
            if record.get("run_status") == "failed":
                problems.append("run_failed")
            for key in ("skill_discovery_ok", "metadata_read_ok", "numeric_ok",
                        "composition_ok", "handoff_ok", "input_ok",
                        "scope_ok", "answer_ok"):
                if correctness.get(key) is False:
                    problems.append(key)
            if record.get("code_execution_result", {}).get("returncode") not in (0, None):
                problems.append("code_run_failed")
            if isinstance(correctness.get("check_error"), str):
                problems.append("check_error")
            if not problems:
                continue
            total += 1
            lines += [
                f"## {record['task_id']} / 组 {record['group']} / run {record['run']}",
                "",
                f"- 实验：{record['experiment']}",
                f"- 失败指标：{', '.join(problems)}",
                f"- 选中技能：{record.get('selected_skills') or correctness.get('selected_skill_id') or '—'}",
                f"- 最终回答（截断）：{(record.get('outputs') or {}).get('final_text', '')[:500]}",
                f"- 代码返回码：{(record.get('code_execution_result') or {}).get('returncode')}",
                f"- stderr（截断）：{((record.get('code_execution_result') or {}).get('stderr') or '')[:500]}",
                "",
            ]
    if total == 0:
        lines.append("（没有失败案例）")

    # execute_skill 非 success 调用明细：区分“预期非法输入被拒绝”与“真实参数错误”
    rejection_entries: list[dict] = []
    for experiment in EXPERIMENTS:
        for record in load_records(experiment):
            for call in record.get("tool_calls") or []:
                if call.get("name") != "execute_skill":
                    continue
                payload = call.get("result") or {}
                result = payload.get("result") or {}
                if result.get("status") == "success":
                    continue
                rejection_entries.append({
                    "experiment": experiment,
                    "task_id": record.get("task_id"),
                    "group": record.get("group"),
                    "run": record.get("run"),
                    "skill_id": (call.get("arguments") or {}).get("skill_id"),
                    "inputs": (call.get("arguments") or {}).get("inputs"),
                    "status": result.get("status"),
                    "error": result.get("error"),
                    "record_source": record.get("record_source"),
                })
    if rejection_entries:
        lines += ["## execute_skill 非 success 调用明细（保留原始参数与错误）", "",
                  "> 实验二为故意构造的非法输入（正确拒绝，计入 `expected_rejection_rate`，"
                  "不计入错误率）；其余为真实调用失败。", "",
                  "| 实验 | 任务 | 组 | run | skill_id | 输入（截断） | 状态 | 错误（截断） |",
                  "|---|---|---|---|---|---|---|---|"]
        for item in rejection_entries:
            inputs = json.dumps(item["inputs"], ensure_ascii=False)[:120]
            error = str(item["error"] or "")[:160]
            lines.append(
                f"| {item['experiment']} | `{item['task_id']}` | {item['group']} | "
                f"{item['run']} | `{item['skill_id']}` | `{inputs}` | {item['status']} | {error} |")
        lines.append("")
    check_cases = [item for item in rejection_entries
                   if item.get("task_id") == "code_fk_jacobian_limits"]
    if check_cases:
        lines += ["## check_reachability 错误参数调用（保留记录，未剔除）", ""]
        for item in check_cases:
            lines += [
                f"- 实验五 B 组 `{item['task_id']}` run {item['run']}："
                f"`common.kinematics.check_reachability` 被误传 "
                f"`joint_positions={json.dumps(item['inputs'], ensure_ascii=False)}`，"
                f"Server 返回 `{item['status']}`：{item['error']}。",
                f"  - 该调用计入 LLM 工具层非 success 统计（`invalid_call_rate`），"
                f"不作为预期拒绝案例；原始记录 `{item['experiment']}/` 未修改。",
                "",
            ]

    # round2 重试尝试：保留但已不被合并统计采用（同 key 被成功重跑记录覆盖）
    attempts_root = REPORT_ROOT / "experiments_round2_attempts"
    attempts = []
    if attempts_root.is_dir():
        for path in sorted(attempts_root.rglob("*.json")):
            if path.name == "environment.json":
                continue
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                continue
            attempts.append(record)
    if attempts:
        lines += ["", "## round2 重试尝试（保留原始尝试，未计入合并统计）", ""]
        for record in attempts:
            lines += [
                f"### {record.get('task_id')} / 组 {record.get('group')} / run {record.get('run')}",
                "",
                f"- 失败原因：{record.get('error_details') or '无 error_details'}",
                f"- turns={((record.get('execution_trace') or {}).get('turns'))}，"
                f"tokens={(record.get('token_usage') or {}).get('total_tokens')}，"
                f"耗时={record.get('execution_time_s')}s",
                f"- 后续处理：同 key 已由重跑成功的记录覆盖；本尝试保留在 "
                f"`experiments_round2_attempts/`。",
                "",
            ]
    (REPORT_ROOT / "appendix").mkdir(parents=True, exist_ok=True)
    (REPORT_ROOT / "appendix" / "failure_cases.md").write_text("\n".join(lines), encoding="utf-8")


def _dedupe(items: list[str], limit: int = 30) -> list[str]:
    """按语义前缀去重，避免同一拒绝理由被多次运行重复列出。"""
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        text = str(item).strip()
        if not text:
            continue
        key = re.sub(r"\s+", "", text)[:40]
        if key in seen:
            continue
        seen.add(key)
        result.append(text)
        if len(result) >= limit:
            break
    return result


def write_shortcomings() -> None:
    """从实验数据提炼技能库不足候选（最终结论见 results/conclusions.md）。"""
    scope_reasons: list[str] = []
    for record in load_records("exp4_scope"):
        payload = record.get("correctness", {}).get("final_json") or {}
        for item in (payload.get("missing_capabilities") or []) + (payload.get("reasons") or []):
            scope_reasons.append(str(item))
    invalid_errors: list[str] = []
    for experiment in EXPERIMENTS:
        for record in load_records(experiment):
            for call in record.get("tool_calls", []):
                if call.get("name") == "execute_skill":
                    payload = call.get("result") or {}
                    if (payload.get("result") or {}).get("status") != "success":
                        invalid_errors.append(str((payload.get("result") or {}).get("error", ""))[:200])
    lines = ["# 实验暴露的 Common 技能库不足清单（自动汇总候选）", "",
             "> 由实验记录自动汇总并按语义去重；人工归纳后的最终结论见 "
             "`results/conclusions.md` 第五节。", "",
             "## 1. 能力边界（来自实验四 LLM 的拒绝理由/缺失能力）", ""]
    unique_scope = _dedupe(scope_reasons, limit=25)
    lines += [f"- {item}" for item in unique_scope] or ["- （无）"]
    lines += ["", "## 2. 真实 execute_skill 失败信息", "",
              "> 包含实验二故意构造的非法输入（被技能正确拒绝）与 1 次真实参数错误。", ""]
    unique_errors = _dedupe(invalid_errors, limit=25)
    lines += [f"- `{item}`" for item in unique_errors] or ["- （无）"]
    lines.append("")
    (REPORT_ROOT / "appendix" / "shortcomings.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    write_readme()
    write_environment()
    write_tasks()
    write_metrics_by_task()
    write_traces()
    write_generated_code()
    write_failure_cases()
    write_shortcomings()
    print(f"report written to {REPORT_ROOT}")


if __name__ == "__main__":
    main()
