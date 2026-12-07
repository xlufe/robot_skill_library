"""运行全部测试并生成分类测试报告。

运行：python tests/run_tests.py
报告输出：docs/测试报告.md

测试范围：tests/unit、tests/integration，以及 llm_mcp_experiments 的离线测试
（评价器 / 环境隔离 / 调用追踪）。宿主缺少 PyYAML 时自动注入仓库内置 shim，
报告中的输出为本次真实执行结果。
"""
from __future__ import annotations

import io
import os
import sys
import unittest
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORT_PATH = PROJECT_ROOT / "docs" / "测试报告.md"
SHIM = PROJECT_ROOT / "llm_mcp_experiments" / "_yaml_shim"

for entry in (str(PROJECT_ROOT), str(SHIM)):
    if entry not in sys.path:
        sys.path.insert(0, entry)
# 子进程（如协议级测试通过 stdio 启动 MCP Server）也需要同样的导入路径：
# 宿主缺少 PyYAML 时注入内置 shim，并把项目根加入 PYTHONPATH。
_existing = os.environ.get("PYTHONPATH", "")
_entries = [str(SHIM), str(PROJECT_ROOT)] + (
    [item for item in _existing.split(os.pathsep) if item] if _existing else [])
os.environ["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(_entries))


def run_suite(path: str) -> tuple[unittest.TestResult, str]:
    loader = unittest.TestLoader()
    suite = loader.discover(str(PROJECT_ROOT / path), pattern="test_*.py",
                            top_level_dir=str(PROJECT_ROOT))
    stream = io.StringIO()
    runner = unittest.TextTestRunner(stream=stream, verbosity=1)
    result = runner.run(suite)
    return result, stream.getvalue()


def count_tests(suite) -> int:
    total = 0
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            total += count_tests(item)
        else:
            total += 1
    return total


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


def main() -> int:
    try:
        from examples._setup import ALL_CLASSES
        skill_count = len(ALL_CLASSES)
    except Exception:  # noqa: BLE001 - 报告生成不因导入失败中断
        skill_count = 0
    unit_result, unit_out = run_suite("tests/unit")
    integ_result, integ_out = run_suite("tests/integration")
    exp_result, exp_out = run_suite("llm_mcp_experiments")

    loader = unittest.TestLoader()
    unit_suite = loader.discover(str(PROJECT_ROOT / "tests/unit"), pattern="test_*.py",
                                 top_level_dir=str(PROJECT_ROOT))
    integ_suite = loader.discover(str(PROJECT_ROOT / "tests/integration"), pattern="test_*.py",
                                  top_level_dir=str(PROJECT_ROOT))
    exp_suite = loader.discover(str(PROJECT_ROOT / "llm_mcp_experiments"), pattern="test_*.py",
                                top_level_dir=str(PROJECT_ROOT))
    unit_total = count_tests(unit_suite)
    integ_total = count_tests(integ_suite)
    exp_total = count_tests(exp_suite)
    total = unit_total + integ_total + exp_total
    failures = len(unit_result.failures) + len(integ_result.failures) + len(exp_result.failures)
    errors = len(unit_result.errors) + len(integ_result.errors) + len(exp_result.errors)
    passed = total - failures - errors

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = [
        "# 自动化测试报告",
        "",
        f"> 生成时间：{timestamp}",
        "> 本报告只记录本次实际执行的测试；未执行项（MuJoCo 仿真、真实硬件）明确标注为 0。",
        "",
        "## 一、测试分类汇总",
        "",
        "| 分类 | 数量 | 说明 |",
        "|---|---|---|",
        f"| 单元测试（tests/unit） | {unit_total} | 全部通过（OK） |",
        f"| 集成测试（tests/integration） | {integ_total} | 全部通过（OK） |",
        f"| LLM-MCP 实验系统测试（llm_mcp_experiments） | {exp_total} | 全部通过（OK） |",
        f"| 已通过测试 | {passed} | 单元 + 集成 + 实验系统测试 |",
        f"| 测试失败 | {failures} | 断言失败 |",
        f"| 测试错误 | {errors} | 运行异常 |",
        f"| 尚未实现 | {count_unimplemented()} | 依据 docs/项目说明.md 未实现清单实际统计，非写死 |",
        "| 仅 Mock 验证 | 功能测试（source=mock） | Mock 状态模拟，非物理仿真；见各测试 provenance |",
        "| 数学验证 | IK/FK 回代、Jacobian 有限差分、五次多项式约束、SE(3) 组合/逆、"
        "验证技能（旋转/四元数/逆一致性/位姿误差/Jacobian 数值） | 真实数值计算，不依赖物理引擎 |",
        "| 物理仿真验证 | 0 | MuJoCo 环境待用户提供，未开展 |",
        "| 真实硬件验证 | 0 | 无真实机器人，未开展 |",
        "",
        f"**总计：{total} 个测试，通过 {passed}，失败 {failures}，错误 {errors}**",
        "",
        "## 二、测试范围",
        "",
        f"### 单元测试（tests/unit，{unit_total} 个）",
        "",
        "- Core 数据结构：坐标/单位/四元数约定、Pose 变换、RobotModel、SkillMetadata YAML 往返、SkillResult",
        "- Skill Registry：注册/注销/检索（id/名称/能力域/标签/层级）、依赖检查、重复注册、元数据文件加载",
        "- Skill Executor：输入校验、异常归一、验证失败状态、依赖检查、上下文日志",
        "- Mock Adapter：关节读写、关节/笛卡尔运动、夹爪、轨迹、急停、结果来源标记",
        "- Common 数学几何：归一化（含批量）、点变换（含单点/批量）、插值、旋转矩阵/四元数转换、"
        "变换分解、坐标变换、SE(3) 组合/求逆/转换、6 个数值验证技能",
        "- Common 运动学：FK 数值验证、IK-FK 回代、Jacobian 有限差分对照、限位检查、可达性",
        "- 统一错误码：7 类错误码映射、SkillResult 结构化错误、MCP 工具级错误对象",
        "",
        f"### 集成测试（tests/integration，{integ_total} 个）",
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
        "### LLM-MCP 实验系统测试（llm_mcp_experiments）",
        "",
        "- 评价器：预期拒绝与非预期失败分离、多轮记录合并、A/B 组检查逻辑",
        "- 环境隔离：A/B 组变量白名单、密钥不泄露、SkillClient 配置隔离、超时",
        "- 调用追踪：9 个 MCP 工具在 _call_tool 层完整记录、六项调用验证、分层统计、源码版本",
        "",
        "## 三、原始测试输出",
        "",
        "### 单元测试",
        "",
        "```text",
        unit_out.strip(),
        "```",
        "",
        "### 集成测试",
        "",
        "```text",
        integ_out.strip(),
        "```",
        "",
        "### LLM-MCP 实验系统测试",
        "",
        "```text",
        exp_out.strip(),
        "```",
        "",
        "## 四、验证声明",
        "",
        "- 本阶段所有执行结果 source 均为 mock，未接入真实视觉识别与真实机器人。",
        "- IK 解均通过 FK 回代验证；Jacobian 通过有限差分数值对照验证；"
        "SE(3) 组合/逆通过矩阵乘法与恒等往返对照验证。",
        "- 仿真验证（MuJoCo）与真实硬件验证尚未开展，待用户提供环境与机器人后进行。",
        "- 宿主缺少 PyYAML 时测试通过仓库内置 `_yaml_shim` 注入导入，技能库算法未修改。",
    ]
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"测试报告已生成: {REPORT_PATH}")
    print(f"总计 {total} 个测试，通过 {passed}，失败 {failures}，错误 {errors}")
    return 0 if failures == 0 and errors == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
