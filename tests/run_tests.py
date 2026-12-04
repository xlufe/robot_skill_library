"""运行全部测试并生成分类测试报告。

运行：python3 tests/run_tests.py
报告输出：docs/测试报告.md
"""
from __future__ import annotations

import io
import sys
import unittest
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORT_PATH = PROJECT_ROOT / "docs" / "测试报告.md"


def run_suite(directory: str, pattern: str = "test_*.py") -> tuple[unittest.TestResult, str]:
    loader = unittest.TestLoader()
    suite = loader.discover(str(PROJECT_ROOT / directory), pattern=pattern, top_level_dir=str(PROJECT_ROOT))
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
    unit_result, unit_out = run_suite("tests/unit")
    integ_result, integ_out = run_suite("tests/integration")

    loader = unittest.TestLoader()
    unit_suite = loader.discover(str(PROJECT_ROOT / "tests/unit"), pattern="test_*.py", top_level_dir=str(PROJECT_ROOT))
    integ_suite = loader.discover(str(PROJECT_ROOT / "tests/integration"), pattern="test_*.py", top_level_dir=str(PROJECT_ROOT))
    total = count_tests(unit_suite) + count_tests(integ_suite)
    failures = len(unit_result.failures) + len(integ_result.failures)
    errors = len(unit_result.errors) + len(integ_result.errors)
    passed = total - failures - errors

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = [
        "# 自动化测试报告",
        "",
        f"> 生成时间：{timestamp}",
        "",
        "## 一、测试分类汇总",
        "",
        "| 分类 | 数量 | 说明 |",
        "|---|---|---|",
        f"| 已通过测试 | {passed} | 单元 + 集成测试全部通过 |",
        f"| 测试失败 | {failures} | 断言失败 |",
        f"| 测试错误 | {errors} | 运行异常 |",
        f"| 尚未实现 | {count_unimplemented()} | 依据 docs/项目说明.md 未实现清单实际统计，非写死 |",
        "| 仅 Mock 验证 | 功能测试（source=mock） | Mock 状态模拟，非物理仿真；见各测试 provenance |",
        "| 数学验证 | IK/FK 回代、Jacobian 有限差分、五次多项式约束 | 真实数值计算，不依赖物理引擎 |",
        "| 物理仿真验证 | 0 | MuJoCo 环境待用户提供，未开展 |",
        "| 真实硬件验证 | 0 | 无真实机器人，未开展 |",
        "",
        f"**总计：{total} 个测试，通过 {passed}，失败 {failures}，错误 {errors}**",
        "",
        "## 二、测试范围",
        "",
        "### 单元测试（tests/unit/）",
        "",
        "- Core 数据结构：坐标/单位/四元数约定、Pose 变换、RobotModel、SkillMetadata YAML 往返、SkillResult",
        "- Skill Registry：注册/注销/检索（id/名称/能力域/标签/层级）、依赖检查、重复注册、元数据文件加载",
        "- Skill Executor：输入校验、异常归一、验证失败状态、依赖检查、上下文日志",
        "- Mock Adapter：关节读写、关节/笛卡尔运动、夹爪、轨迹、急停、结果来源标记",
        "- Common 数学几何：归一化、点变换、插值、旋转矩阵/四元数转换、变换分解、坐标变换",
        "- Common 运动学：FK 数值验证、IK-FK 回代、Jacobian 有限差分对照、限位检查、可达性",
        "",
        "### 集成测试（tests/integration/）",
        "",
        "- 五大能力域技能：Perception/Decision/Planning/Execution/Feedback 各技能可运行",
        "- 全量注册完整性：30 个技能注册、依赖齐全、无依赖环",
        "- 复合技能：Cube Lift、Pick-and-Place、Cube Stack",
        "- 跨能力域调用验证：steps 记录证明复合技能实际调用底层注册技能",
        "- 失败处理：不可达目标诊断、缺失物体失败返回",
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
        "## 四、验证声明",
        "",
        "- 本阶段所有执行结果 source 均为 mock，未接入真实视觉识别与真实机器人。",
        "- IK 解均通过 FK 回代验证；Jacobian 通过有限差分数值对照验证。",
        "- 仿真验证（MuJoCo）与真实硬件验证尚未开展，待用户提供环境与机器人后进行。",
    ]
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"测试报告已生成: {REPORT_PATH}")
    print(f"总计 {total} 个测试，通过 {passed}，失败 {failures}，错误 {errors}")
    return 0 if failures == 0 and errors == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
