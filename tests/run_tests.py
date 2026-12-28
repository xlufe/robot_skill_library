"""运行全部测试并生成分类测试报告。

运行：python tests/run_tests.py
报告输出：docs/测试报告.md

测试范围：tests/unit、tests/integration、tests/simulation（需可选依赖 mujoco，
缺失时自动 skip），以及 llm_mcp_experiments 的离线测试（评价器 / 环境隔离 /
调用追踪）。优先使用宿主已安装的 PyYAML；只有确认无法
导入 PyYAML 时才注入仓库内置 ``_yaml_shim``。报告中的分类状态与数量全部来自
本次真实 ``unittest.TestResult``。

退出码：存在断言失败、运行/导入错误或 unexpectedSuccess 时为非零；报告生成失败
同样为非零。
"""
from __future__ import annotations

import importlib
import io
import os
import sys
import traceback
import unittest
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Sequence

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORT_PATH = PROJECT_ROOT / "docs" / "测试报告.md"
SHIM = PROJECT_ROOT / "llm_mcp_experiments" / "_yaml_shim"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _is_shim_entry(entry: str) -> bool:
    """``sys.path`` 条目是否指向内置 shim 目录。"""
    try:
        return Path(entry or os.getcwd()).resolve() == SHIM.resolve()
    except (OSError, RuntimeError):
        return False


def detect_yaml_source(probe: Callable[[str], object] | None = None) -> str:
    """返回 ``"installed"`` 或 ``"shim"``，不改变 ``sys.path``。

    ``probe`` 可注入，供测试分别模拟“已安装 PyYAML”和“无法导入 PyYAML”两条路径。
    默认探测时先从搜索路径中剔除内置 shim，因此只要宿主安装了 PyYAML 就优先
    报告 ``"installed"``；解析到 ``llm_mcp_experiments/_yaml_shim`` 才视为 shim。
    """
    if probe is not None:
        try:
            module = probe("yaml")
        except ImportError:
            return "shim"
        path = getattr(module, "__file__", "") or ""
        return "shim" if "_yaml_shim" in path.replace("\\", "/") else "installed"

    import importlib.machinery

    search = [entry for entry in sys.path if not _is_shim_entry(entry)]
    spec = importlib.machinery.PathFinder.find_spec("yaml", search)
    if spec is None:
        return "shim"
    origin = (spec.origin or "").replace("\\", "/")
    return "shim" if "_yaml_shim" in origin else "installed"


def configure_yaml_import_path(python_path: list[str] | None = None, *,
                               probe: Callable[[str], object] | None = None
                               ) -> str:
    """优先真实 PyYAML；只有导入失败时才把内置 shim 放到路径最前。

    返回实际采用的来源（``"installed"`` / ``"shim"``），便于报告与测试断言。
    """
    path = sys.path if python_path is None else python_path
    source = detect_yaml_source(probe)
    shim_entry = str(SHIM)
    if source == "shim" and shim_entry not in path:
        path.insert(0, shim_entry)
    elif source == "installed" and probe is None:
        # 去掉可能由外部 PYTHONPATH 带入的 shim，确保后续 import 解析到真实 PyYAML。
        path[:] = [entry for entry in path if not _is_shim_entry(entry)]
    return source


# 只在实际缺依赖时注入 shim；宿主装好 PyYAML 时保持原样。
YAML_SOURCE = configure_yaml_import_path()
# 子进程（如协议级测试通过 stdio 启动 MCP Server）也需要同样的导入路径：
# 项目根始终加入 PYTHONPATH；shim 仅在确认缺少 PyYAML 时加入。
_existing = os.environ.get("PYTHONPATH", "")
_entries = [str(PROJECT_ROOT)] + (
    [str(SHIM)] if YAML_SOURCE == "shim" else []) + (
    [item for item in _existing.split(os.pathsep) if item] if _existing else [])
os.environ["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(_entries))

# 分类状态取值（全部由 TestResult 动态决定）。
STATUS_ALL_PASSED = "全部通过"
STATUS_FAILED = "存在失败"
STATUS_ERRORS = "存在错误"
STATUS_FAILED_AND_ERRORS = "未通过（存在失败和错误）"
STATUS_SKIPPED = "存在跳过"
STATUS_EXPECTED_FAILURES = "存在预期失败"
STATUS_UNEXPECTED_SUCCESS = "存在意外成功"
STATUS_NO_TESTS = "未发现测试"

CATEGORY_SPECS: tuple[tuple[str, str], ...] = (
    ("单元测试（tests/unit）", "tests/unit"),
    ("集成测试（tests/integration）", "tests/integration"),
    ("仿真测试（tests/simulation）", "tests/simulation"),
    ("LLM-MCP 实验系统测试（llm_mcp_experiments）", "llm_mcp_experiments"),
)


# 同一 TestCase 可能产生多种结果（例如子测试失败与跳过并存）。每个 TestCase
# 只归入一个最终分类；该顺序即优先级，错误/失败优先于非阻断结果。
OUTCOME_PRIORITY: tuple[str, ...] = (
    "errors",
    "failures",
    "unexpected_successes",
    "skipped",
    "expected_failures",
)


@dataclass(frozen=True)
class SuiteStats:
    """单个测试分类的真实统计。

    失败/错误/跳过/预期失败/意外成功均按 ``unittest.TestCase`` 去重计数：
    同一测试方法内多个 ``subTest`` 失败仍只算一个失败用例。原始失败事件
    （含每条堆栈）仍保留在 ``TestResult`` 与报告原始输出中。
    """

    name: str
    discovered: int
    executed: int
    passed: int
    failures: int
    errors: int
    skipped: int
    expected_failures: int
    unexpected_successes: int

    @property
    def status(self) -> str:
        """按执行结果生成分类状态，绝不按数量推断通过。"""
        if self.discovered == 0 and self.executed == 0:
            return STATUS_NO_TESTS
        if self.failures and self.errors:
            return STATUS_FAILED_AND_ERRORS
        if self.errors:
            return STATUS_ERRORS
        if self.failures:
            return STATUS_FAILED
        if self.unexpected_successes:
            return f"{STATUS_UNEXPECTED_SUCCESS}（{self.unexpected_successes} 项）"
        if self.skipped:
            return f"{STATUS_SKIPPED}（{self.skipped} 项）"
        if self.expected_failures:
            return f"{STATUS_EXPECTED_FAILURES}（{self.expected_failures} 项）"
        return STATUS_ALL_PASSED

    @property
    def has_blocking_issues(self) -> bool:
        """unittest 意义上的失败：断言失败、错误、意外成功。"""
        return bool(self.failures or self.errors or self.unexpected_successes)


@dataclass(frozen=True)
class CategoryReport:
    name: str
    stats: SuiteStats
    output: str


def count_tests(suite) -> int:
    """统计 TestSuite 中实际的测试用例数量（不重复执行）。"""
    total = 0
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            total += count_tests(item)
        else:
            total += 1
    return total


def _owning_test(test):
    """返回结果记录所属的 TestCase；``_SubTest`` 归并到其父测试。"""
    return getattr(test, "test_case", test)


def _outcome_tests(result: unittest.TestResult) -> dict[str, list]:
    """把 TestResult 的五类结果记录展开为测试对象列表。"""
    return {
        "errors": [entry[0] for entry in result.errors],
        "failures": [entry[0] for entry in result.failures],
        "unexpected_successes": list(result.unexpectedSuccesses),
        "skipped": [entry[0] for entry in result.skipped],
        "expected_failures": [entry[0] for entry in result.expectedFailures],
    }


def stats_from_result(name: str, result: unittest.TestResult,
                      discovered: int | None = None) -> SuiteStats:
    """从真实 TestResult 按 TestCase 归并计算分类统计。

    ``unittest`` 会为每个失败的 ``subTest`` 追加一条 failure 记录，但
    ``testsRun`` 只按 TestCase 计数。这里按父 TestCase 去重，再按
    ``OUTCOME_PRIORITY`` 分配唯一最终分类，从而保证：

    ``executed = passed + failures + errors + skipped + expected_failures
    + unexpected_successes``

    通过数不包含任何非通过结果；subTest 的原始记录与堆栈不被修改或丢弃。
    """
    tests_run = int(getattr(result, "testsRun", 0))
    outcomes = _outcome_tests(result)
    claimed: set[int] = set()
    counts: dict[str, int] = {}
    for outcome in OUTCOME_PRIORITY:
        unique: set[int] = set()
        for test in outcomes[outcome]:
            marker = id(_owning_test(test))
            if marker in claimed:
                continue
            claimed.add(marker)
            unique.add(marker)
        counts[outcome] = len(unique)
    # 类级错误（_ErrorHolder）不属于 testsRun，但仍需计入并保持数量守恒。
    executed = max(tests_run, len(claimed))
    passed = executed - len(claimed)
    return SuiteStats(
        name=name,
        discovered=executed if discovered is None else int(discovered),
        executed=executed,
        passed=passed,
        failures=counts["failures"],
        errors=counts["errors"],
        skipped=counts["skipped"],
        expected_failures=counts["expected_failures"],
        unexpected_successes=counts["unexpected_successes"],
    )


def aggregate_stats(categories: Sequence[CategoryReport],
                    name: str = "合计") -> SuiteStats:
    """把各分类统计相加；总数与各分类严格一致。"""
    return SuiteStats(
        name=name,
        discovered=sum(c.stats.discovered for c in categories),
        executed=sum(c.stats.executed for c in categories),
        passed=sum(c.stats.passed for c in categories),
        failures=sum(c.stats.failures for c in categories),
        errors=sum(c.stats.errors for c in categories),
        skipped=sum(c.stats.skipped for c in categories),
        expected_failures=sum(c.stats.expected_failures for c in categories),
        unexpected_successes=sum(c.stats.unexpected_successes for c in categories),
    )


def discover_suite(start_dir: str, *, base_root: Path | str | None = None,
                   pattern: str = "test_*.py"):
    root = Path(base_root) if base_root is not None else PROJECT_ROOT
    loader = unittest.TestLoader()
    return loader.discover(str(root / start_dir), pattern=pattern,
                           top_level_dir=str(root))


def run_suite(path: str, *, base_root: Path | str | None = None
              ) -> tuple[int, unittest.TestResult, str]:
    """发现并执行一个测试目录：只发现一次，返回发现数、真实结果与原始输出。"""
    suite = discover_suite(path, base_root=base_root)
    discovered = count_tests(suite)
    stream = io.StringIO()
    result = unittest.TextTestRunner(stream=stream, verbosity=1).run(suite)
    return discovered, result, stream.getvalue()


def collect_categories(specs: Sequence[tuple[str, str]] = CATEGORY_SPECS,
                       *, base_root: Path | str | None = None
                       ) -> list[CategoryReport]:
    reports: list[CategoryReport] = []
    for name, path in specs:
        discovered, result, output = run_suite(path, base_root=base_root)
        reports.append(CategoryReport(
            name=name,
            stats=stats_from_result(name, result, discovered),
            output=output,
        ))
    return reports


def categories_exit_code(categories: Sequence[CategoryReport]) -> int:
    """存在失败/错误/意外成功时返回非零；跳过的测试不改变退出码。"""
    return 1 if any(c.stats.has_blocking_issues for c in categories) else 0


def count_unimplemented() -> int:
    """从项目说明的未实现清单实际统计条目数，避免写死为 0。"""
    path = PROJECT_ROOT / "docs" / "项目说明.md"
    if not path.exists():
        return 0
    text = path.read_text(encoding="utf-8")
    marker = "## 九、未实现功能清单"
    if marker not in text:
        return 0
    section = text.split(marker, 1)[1].split("## ", 1)[0]
    return sum(1 for line in section.splitlines() if line.strip().startswith("- "))


def _summary_row(stats: SuiteStats) -> str:
    return (
        f"| {stats.name} | {stats.discovered} | {stats.executed} | {stats.passed} | "
        f"{stats.failures} | {stats.errors} | {stats.skipped} | "
        f"{stats.expected_failures} | {stats.unexpected_successes} | {stats.status} |"
    )


def render_report(categories: Sequence[CategoryReport], *,
                  timestamp: str | None = None,
                  skill_count: int = 0,
                  unimplemented: int = 0) -> str:
    """根据真实统计生成 Markdown 报告；原始输出原样保留。"""
    timestamp = timestamp or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    total = aggregate_stats(categories)
    names = {c.name: c for c in categories}
    unit = names.get(CATEGORY_SPECS[0][0])
    integ = names.get(CATEGORY_SPECS[1][0])
    sim = names.get(CATEGORY_SPECS[2][0])
    exp = names.get(CATEGORY_SPECS[3][0])
    unit_count = unit.stats.executed if unit else 0
    integ_count = integ.stats.executed if integ else 0
    sim_count = sim.stats.executed if sim else 0
    if sim is not None and sim.stats.executed > 0:
        simulation_status = (
            f"{sim.stats.passed} 通过 / {sim.stats.skipped} 跳过（平面臂简化仿真；"
            "接触摩擦抓取、垂直升降/堆叠与真实硬件未验证）")
    else:
        simulation_status = "0（本次未执行；需可选依赖 mujoco）"

    lines = [
        "# 自动化测试报告",
        "",
        f"> 生成时间：{timestamp}",
        "> 本报告只记录本次实际执行的测试；未执行项（如缺少 mujoco 时的仿真测试、真实硬件）明确标注。",
        "> 分类状态、通过/失败/错误/跳过数量全部由本次 `unittest.TestResult` 动态生成。",
        "",
        "## 一、测试分类汇总",
        "",
        "| 分类 | 发现 | 执行 | 通过 | 失败 | 错误 | 跳过 | 预期失败 | 意外成功 | 状态 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    lines.extend(_summary_row(c.stats) for c in categories)
    lines.append(_summary_row(total))
    lines.extend([
        "| 尚未实现 | - | - | - | - | - | - | - | - | "
        f"依据 docs/项目说明.md 未实现清单统计 {unimplemented} 项 |",
        "| 仅 Mock 验证 | - | - | - | - | - | - | - | - | "
        "功能测试（source=mock），非物理仿真 |",
        "| 数学验证 | - | - | - | - | - | - | - | - | "
        "IK/FK 回代、Jacobian 有限差分、五次多项式约束、SE(3) 组合/逆、验证技能 |",
        f"| 物理仿真验证 | - | - | - | - | - | - | - | - | {simulation_status} |",
        "| 真实硬件验证 | - | - | - | - | - | - | - | - | 0（未开展） |",
        "",
        f"**总计：执行 {total.executed} 个测试（发现 {total.discovered}），"
        f"通过 {total.passed}，失败 {total.failures}，错误 {total.errors}，"
        f"跳过 {total.skipped}，预期失败 {total.expected_failures}，"
        f"意外成功 {total.unexpected_successes}；总体状态：{total.status}**",
        "",
        "> 通过数不包含失败、错误、跳过、预期失败与意外成功；"
        "总数等于各分类统计之和。",
        "> 失败/错误/跳过等按 TestCase 去重：同一测试方法内多个 subTest 失败只计一个失败用例。"
        "原始输出中的 unittest 汇总（如 `failures=2`）仍按 subTest 事件计数，"
        "两种口径不同但原始事件完整保留。",
        "",
        "## 二、测试范围",
        "",
        f"### 单元测试（tests/unit，{unit_count} 个）",
        "",
        "- Core 数据结构：坐标/单位/四元数约定、Pose 变换、RobotModel、SkillMetadata YAML 往返、SkillResult",
        "- Skill Registry：注册/注销/检索（id/名称/能力域/标签/层级）、依赖检查、重复注册、元数据文件加载",
        "- Skill Executor：输入校验、异常归一、验证失败状态、依赖检查、上下文日志",
        "- Mock Adapter：关节读写、关节/笛卡尔运动、夹爪、轨迹、急停、结果来源标记",
        "- Common 数学几何：归一化（含批量）、点变换（含单点/批量）、插值、旋转矩阵/四元数转换、"
        "变换分解、坐标变换、SE(3) 组合/求逆/转换、6 个数值验证技能",
        "- Common 运动学：FK 数值验证、IK-FK 回代、Jacobian 有限差分对照、限位检查、可达性",
        "- 统一错误码：7 类错误码映射、SkillResult 结构化错误、MCP 工具级错误对象",
        "- 报告生成器：分类状态动态判定、数量一致性、原始异常保留、退出码",
        "",
        f"### 集成测试（tests/integration，{integ_count} 个）",
        "",
        "- 五大能力域技能：Perception/Decision/Planning/Execution/Feedback 各技能可运行",
        f"- 全量注册完整性：{skill_count} 个技能注册、依赖齐全、无依赖环",
        "- 复合技能：Cube Lift、Pick-and-Place、Cube Stack",
        "- 跨能力域调用验证：steps 记录证明复合技能实际调用底层注册技能",
        "- 失败处理：不可达目标诊断、缺失物体失败返回",
        "- Common 契约：24 个技能 agent_contract/full Metadata（公式/算法/异常/示例）完整性",
        "- MCP 检索与 Metadata：字段检索/相关性排序/category 筛选/top_k/空结果、"
        "compact 与 full 双模式、execute_skill 结构化错误码",
        "",
        f"### 仿真测试（tests/simulation，{sim_count} 个）",
        "",
        "- MuJoCoAdapter：source=simulation、场景物体与来源、FK 与仿真末端一致性、运动精度与时间戳",
        "- 抓取与释放：weld 附着、随末端移动、释放后落回桌面、远距离拒绝、急停与 reset",
        "- 复合任务：Pick-and-Place 多物体/多目标、不可达目标、能力边界拒绝",
        "- MCP 仿真模式：`--mode simulation` 后端上下文与 controller 技能 provenance",
        "- 说明：需要可选依赖 `mujoco`，缺失时整组自动 skip；平面臂简化仿真，非接触摩擦抓取",
        "",
        "### LLM-MCP 实验系统测试（llm_mcp_experiments）",
        "",
        "",
        "- 评价器：预期拒绝与非预期失败分离、多轮记录合并、A/B 组检查逻辑",
        "- 环境隔离：A/B 组变量白名单、密钥不泄露、SkillClient 配置隔离、超时",
        "- 调用追踪：9 个 MCP 工具在 _call_tool 层完整记录、六项调用验证、分层统计、源码版本",
        "",
        "## 三、原始测试输出",
        "",
    ])
    for category in categories:
        lines.extend([
            f"### {category.name}（状态：{category.stats.status}）",
            "",
            "```text",
            category.output.strip(),
            "```",
            "",
        ])
    lines.extend([
        "## 四、验证声明",
        "",
        "- 默认示例与集成测试使用 source=mock；`tests/simulation` 使用 `source=simulation`。",
        "- IK 解均通过 FK 回代验证；Jacobian 通过有限差分数值对照验证；"
        "SE(3) 组合/逆通过矩阵乘法与恒等往返对照验证。",
        "- MuJoCo 仿真仅为平面臂简化仿真（weld 抓取、连杆关闭碰撞、无垂直升降/相机/力控）；"
        "接触摩擦抓取、三维堆叠/抬升仿真与真实硬件验证尚未开展。",
        "- 宿主缺少 PyYAML 时测试通过仓库内置 `_yaml_shim` 注入导入，技能库算法未修改。"
        f"本次运行采用的 YAML 来源：{YAML_SOURCE}。",
        "- 分类状态由真实 TestResult 生成；原始输出未经过滤，保留 ImportError、"
        "ModuleNotFoundError、AssertionError 及其他异常堆栈。",
    ])
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None, *,
         collector: Callable[[], Sequence[CategoryReport]] | None = None,
         report_path: Path | str | None = None) -> int:
    """执行测试、写报告并返回真实退出码；报告生成失败返回非零。"""
    del argv  # 保持 __main__ 调用兼容；当前无命令行参数。
    try:
        categories = list((collector or collect_categories)())
        try:
            from examples._setup import ALL_CLASSES
            skill_count = len(ALL_CLASSES)
        except Exception:  # noqa: BLE001 - 报告生成不因描述性导入失败中断
            skill_count = 0
        text = render_report(
            categories, skill_count=skill_count,
            unimplemented=count_unimplemented(),
        )
        path = Path(report_path) if report_path is not None else REPORT_PATH
        path.write_text(text, encoding="utf-8")
    except Exception:  # noqa: BLE001 - 报告生成失败必须返回非零
        traceback.print_exc()
        print("测试报告生成失败", file=sys.stderr)
        return 1

    total = aggregate_stats(categories)
    print(f"测试报告已生成: {path}")
    print(
        f"总计 {total.executed} 个测试（发现 {total.discovered}），"
        f"通过 {total.passed}，失败 {total.failures}，错误 {total.errors}，"
        f"跳过 {total.skipped}，预期失败 {total.expected_failures}，"
        f"意外成功 {total.unexpected_successes}；总体状态：{total.status}"
    )
    return categories_exit_code(categories)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
